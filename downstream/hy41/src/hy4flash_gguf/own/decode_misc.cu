// Strata's own small decode-side kernels for the Hy4-Flash GGUF engine: the rule E activation quantisers (plain and
// fused with SwiGLU), the weighted expert combine, the weight dequantiser to F32 and the BF16 matvec. Clean-room.
#include "strata/hy41/own_decode.hpp"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "own/act_quant.cuh"
#include "own/swiglu_math.hpp"

namespace strata::hy41_flash::own {
namespace {

constexpr int kThreads = 128;

unsigned grid_for(long long n, int threads = kThreads) { return (unsigned) std::max<long long>(1, (n + threads - 1) / threads); }

void need_stream(const char* who, const void* stream) {
    if (stream == nullptr) throw std::invalid_argument(std::string(who) + ": a non-null stream is required");
}

// ------------------------------------------------------------------ activation quantisers

template <bool VEC>
__global__ void quant_k(const float* x, char* out, long long n_blocks, int nb, int K, size_t row, size_t dsz) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    float v[32];
    load32<VEC>(x + i * 32, v);
    store_dec_block(out, i, nb, K, row, dsz, v);
}

// own_silu: the exponential shared with the CPU expert rows (own/swiglu_math.hpp), so that both quantise the same h
__device__ __forceinline__ float silu_dev(float g) { return own_silu(g); }

/// CLAMP: gate bounded above by `limit` only, up at both ends. MASKED: columns with mask[col] < 0 are skipped.
template <bool VEC, bool CLAMP, bool MASKED>
__global__ void swiglu_quant_k(const float* gate, const float* up, char* out, long long n_blocks, int blocks_per_col, int K, size_t row, size_t dsz,
                               float limit, const int32_t* mask) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    if (MASKED && mask[i / blocks_per_col] < 0) return;
    float g[32], u[32], h[32];
    load32<VEC>(gate + i * 32, g);
    load32<VEC>(up + i * 32, u);
#pragma unroll
    for (int e = 0; e < 32; ++e) {
        float ge = g[e], ue = u[e];
        if (CLAMP) {
            ge = fminf(ge, limit);
            ue = fminf(fmaxf(ue, -limit), limit);
        }
        h[e] = __fmul_rn(silu_dev(ge), ue);
    }
    store_dec_block(out, i, blocks_per_col, K, row, dsz, h);
}

bool aligned16(const void* a, const void* b = nullptr) {
    return ((reinterpret_cast<std::uintptr_t>(a) | (b ? reinterpret_cast<std::uintptr_t>(b) : 0)) & 15u) == 0;
}

template <bool CLAMP, bool MASKED>
void swiglu_launch(const char* who, const float* gate, const float* up, void* out, int n_in, int ncols, float limit,
                   const int32_t* mask, void* stream) {
    need_stream(who, stream);
    if (n_in <= 0 || n_in % 32 != 0 || ncols < 1) throw std::invalid_argument(std::string(who) + ": bad shape");
    const long long nb = (long long) ncols * (n_in / 32);
    const auto s = static_cast<cudaStream_t>(stream);
    auto* o = static_cast<char*>(out);
    const size_t row = act_row_size(n_in), dsz = row_dsz(n_in);
    if (aligned16(gate, up))
        swiglu_quant_k<true, CLAMP, MASKED><<<grid_for(nb), kThreads, 0, s>>>(gate, up, o, nb, n_in / 32, n_in, row, dsz, limit, mask);
    else
        swiglu_quant_k<false, CLAMP, MASKED><<<grid_for(nb), kThreads, 0, s>>>(gate, up, o, nb, n_in / 32, n_in, row, dsz, limit, mask);
}

// ------------------------------------------------------------------ expert combine

__global__ void combine_k(const float* parts, const float* weights, const float* shared, float* out, long long n_embd,
                          int k, long long total) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long t = i / n_embd, e = i - t * n_embd;
    const float* pr = parts + t * k * n_embd + e;
    const float* wr = weights + t * k;
    float acc = __fmul_rn(pr[0], wr[0]);
    for (int j = 1; j < k; ++j) acc = __fmaf_rn(pr[(long long) j * n_embd], wr[j], acc);
    if (shared != nullptr) acc = __fadd_rn(acc, shared[i]);
    out[i] = acc;
}

// ------------------------------------------------------------------ dequantisation to F32

__device__ __forceinline__ float half_bits(unsigned bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }

__global__ void dequant_k(int type, const unsigned char* blocks, long long row0, long long rows, long long cols, float* out) {
    const long long e = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= rows * cols) return;
    const long long r = row0 + e / cols;
    const int c = (int) (e % cols);
    float v;
    switch (type) {
        case kTypeQ8_0: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 34;
            const float d = half_bits(b[0] | (b[1] << 8));
            v = __fmul_rn(d, (float) (int) (signed char) b[2 + (c & 31)]);
            break;
        }
        case kTypeQ4_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 144;
            const int i = c & 255, g = i >> 6, hh = (i >> 5) & 1, l = i & 31, j = 2 * g + hh;
            const float d = half_bits(b[0] | (b[1] << 8)), dmin = half_bits(b[2] | (b[3] << 8));
            const unsigned char* sc = b + 4;
            int s, m;
            if (j < 4) {
                s = sc[j] & 63;
                m = sc[j + 4] & 63;
            } else {
                s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
                m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            }
            const unsigned char qb = b[16 + 32 * g + l];
            const int q = hh ? (qb >> 4) : (qb & 15);
            v = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) s), (float) q), __fmul_rn(dmin, (float) m));
            break;
        }
        case kTypeQ6_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 210;
            const int i = c & 255, n = i >> 7, p = (i >> 5) & 3, l = i & 31;
            const unsigned char qlb = b[64 * n + (p & 1) * 32 + l];
            const int low4 = (p >> 1) ? (qlb >> 4) : (qlb & 15);
            const int high2 = (b[128 + 32 * n + l] >> (2 * p)) & 3;
            const int q = low4 + 16 * high2 - 32;
            const int sc = (int) (signed char) b[192 + 8 * n + 2 * p + (l >> 4)];
            const float d = half_bits(b[208] | (b[209] << 8));
            v = __fmul_rn(__fmul_rn(d, (float) sc), (float) q);
            break;
        }
        case kTypeBF16: {
            const unsigned short* h = reinterpret_cast<const unsigned short*>(blocks) + r * cols + c;
            v = __uint_as_float(((unsigned) *h) << 16);
            break;
        }
        case kTypeF16: {
            const unsigned short* h = reinterpret_cast<const unsigned short*>(blocks) + r * cols + c;
            v = half_bits(*h);
            break;
        }
        default: {
            v = reinterpret_cast<const float*>(blocks)[r * cols + c];
            break;
        }
    }
    out[e] = v;
}

// ------------------------------------------------------------------ BF16 matvec

// Each warp owns 32 output rows and 16 tokens. Use two BF16 components
// of the FP32 activation, without an activation buffer or expanded weights.
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void split_pair(float2 v, unsigned& hi, unsigned& lo) {
    const auto a = __float22bfloat162_rn(v);
    const auto f = __bfloat1622float2(a);
    const auto b = __floats2bfloat162_rn(v.x - f.x, v.y - f.y);
    hi = __bfloat16_as_ushort(a.x) | (unsigned(__bfloat16_as_ushort(a.y)) << 16);
    lo = __bfloat16_as_ushort(b.x) | (unsigned(__bfloat16_as_ushort(b.y)) << 16);
}

__device__ __forceinline__ void accumulate(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

__global__ __launch_bounds__(128) void prompt_product(const float2* x, const unsigned* w, float* y,
                                                      int k, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x / 32, group = (threadIdx.x / 4) % 8, pair = threadIdx.x % 4;
    const int row = blockIdx.x * 64 + (warp % 2) * 32;
    const int col = blockIdx.y * 32 + (warp / 2) * 16;
    if (row >= rows || col >= tokens) return;
    const int stride = k / 2;
    x += size_t(blockIdx.z) * tokens * stride;
    w += size_t(blockIdx.z) * rows * stride;
    y += size_t(blockIdx.z) * tokens * rows;
    float sum[2][2][4] = {};
    #pragma unroll 2
    for (int p = pair; p < stride; p += 8) {
        unsigned a[2][4], hi[2][2], lo[2][2];
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const unsigned* r = w + (row + group + m * 16) * stride + p;
            a[m][0] = r[0];
            a[m][1] = r[8 * stride];
            a[m][2] = r[4];
            a[m][3] = r[8 * stride + 4];
            const int t = col + group + m * 8;
            const float2* v = x + (t < tokens ? t : 0) * stride + p;
            split_pair(v[0], hi[m][0], lo[m][0]);
            split_pair(v[4], hi[m][1], lo[m][1]);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                accumulate(sum[m][n], a[m], hi[n]);
                accumulate(sum[m][n], a[m], lo[n]);
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = col + 8 * n + 2 * pair + i % 2;
            const int r = row + group + 8 * (i / 2);
            if (t < tokens) {
                y[t * rows + r] = sum[0][n][i];
                y[t * rows + r + 16] = sum[1][n][i];
            }
        }
    }
#endif
}

/// Element i of a row belongs to lane (i >> 3) & 31; a lane adds its elements in increasing i with one fma chain a
/// column; the 32 partials are added by the xor butterfly 16, 8, 4, 2, 1.
template <int NC, bool VEC, bool XV>
__global__ void __launch_bounds__(128) bf16_k(const float* x, const unsigned short* w, float* y, long long n_in, long long n_out) {
    const int lane = threadIdx.x & 31;
    const long long row = (long long) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const unsigned short* wr = w + row * n_in;
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
    for (long long c = lane; c * 8 < n_in; c += 32) {
        unsigned short wv[8];
        if (VEC) {
            const uint4 t = __ldg(reinterpret_cast<const uint4*>(wr) + c);
            wv[0] = (unsigned short) t.x; wv[1] = (unsigned short) (t.x >> 16);
            wv[2] = (unsigned short) t.y; wv[3] = (unsigned short) (t.y >> 16);
            wv[4] = (unsigned short) t.z; wv[5] = (unsigned short) (t.z >> 16);
            wv[6] = (unsigned short) t.w; wv[7] = (unsigned short) (t.w >> 16);
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) wv[t] = (c * 8 + t < n_in) ? __ldg(wr + c * 8 + t) : (unsigned short) 0;
        }
        float xr[NC][8];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (XV) {   // 16-byte aligned activations: two vector loads a column
                const float4* xp = reinterpret_cast<const float4*>(x + (long long) j * n_in + c * 8);
                const float4 a = __ldg(xp), b = __ldg(xp + 1);
                xr[j][0] = a.x; xr[j][1] = a.y; xr[j][2] = a.z; xr[j][3] = a.w;
                xr[j][4] = b.x; xr[j][5] = b.y; xr[j][6] = b.z; xr[j][7] = b.w;
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t) xr[j][t] = (VEC || c * 8 + t < n_in) ? __ldg(x + (long long) j * n_in + c * 8 + t) : 0.0f;
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float wf = __uint_as_float(((unsigned) wv[t]) << 16);
            if (VEC || c * 8 + t < n_in) {
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[j] = __fmaf_rn(xr[j][t], wf, acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float v = acc[j];
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
        if (lane == 0) y[(long long) j * n_out + row] = v;
    }
}

template <int NC>
void bf16_launch(const float* x, const unsigned short* w, float* y, long long n_in, long long n_out, cudaStream_t s) {
    const unsigned grid = (unsigned) ((n_out + 3) / 4);
    if (n_in % 8 == 0 && aligned16(w)) {
        if (aligned16(x))   // the column stride n_in * 4 is then a multiple of 32 bytes too
            bf16_k<NC, true, true><<<grid, 128, 0, s>>>(x, w, y, n_in, n_out);
        else
            bf16_k<NC, true, false><<<grid, 128, 0, s>>>(x, w, y, n_in, n_out);
    } else {
        bf16_k<NC, false, false><<<grid, 128, 0, s>>>(x, w, y, n_in, n_out);
    }
}

}  // namespace

void quantize_act(const float* x, void* out, int n_in, int ncols, void* stream) {
    need_stream("quantize_act", stream);
    if (n_in <= 0 || n_in % 32 != 0 || ncols < 1) throw std::invalid_argument("quantize_act: n_in must be a positive multiple of 32");
    const long long nb = (long long) ncols * (n_in / 32);
    const auto s = static_cast<cudaStream_t>(stream);
    if (aligned16(x))
        quant_k<true><<<grid_for(nb), kThreads, 0, s>>>(x, static_cast<char*>(out), nb, n_in / 32, n_in, act_row_size(n_in), row_dsz(n_in));
    else
        quant_k<false><<<grid_for(nb), kThreads, 0, s>>>(x, static_cast<char*>(out), nb, n_in / 32, n_in, act_row_size(n_in), row_dsz(n_in));
}

void swiglu_quantize_act(const float* gate, const float* up, void* out, int n_in, int ncols, void* stream) {
    swiglu_launch<false, false>("swiglu_quantize_act", gate, up, out, n_in, ncols, 0.0f, nullptr, stream);
}

void swiglu_clamp_quantize_act(const float* gate, const float* up, void* out, int n_in, int ncols, float limit,
                               void* stream) {
    swiglu_launch<true, false>("swiglu_clamp_quantize_act", gate, up, out, n_in, ncols, limit, nullptr, stream);
}

void swiglu_clamp_quantize_act_masked(const float* gate, const float* up, void* out, int n_in, int ncols, float limit,
                                      const int32_t* mask, void* stream) {
    if (mask == nullptr) throw std::invalid_argument("swiglu_clamp_quantize_act_masked: the mask is required");
    swiglu_launch<true, true>("swiglu_clamp_quantize_act_masked", gate, up, out, n_in, ncols, limit, mask, stream);
}

void moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output, std::int64_t n_embd,
                       std::int64_t k, int n_tok, void* stream) {
    need_stream("moe_combine_multi", stream);
    if (n_embd < 1 || k < 1 || n_tok < 1) throw std::invalid_argument("moe_combine_multi: bad shape");
    const long long total = (long long) n_tok * n_embd;
    combine_k<<<grid_for(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(parts, weights, shared, output, n_embd,
                                                                                     (int) k, total);
}

bool dequant_f32(int type, const void* blocks, std::int64_t row0, std::int64_t rows, std::int64_t cols, float* out,
                 void* stream) {
    const bool known = type == kTypeQ8_0 || type == kTypeQ4_K || type == kTypeQ6_K || type == kTypeBF16 ||
                       type == kTypeF16 || type == kTypeF32;
    if (!known || stream == nullptr || rows < 1 || cols < 1) return false;
    if ((type == kTypeQ8_0 && cols % 32 != 0) || ((type == kTypeQ4_K || type == kTypeQ6_K) && cols % 256 != 0)) return false;
    const long long n = rows * cols;
    dequant_k<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        type, static_cast<const unsigned char*>(blocks), row0, rows, cols, out);
    return true;
}

bool bf16_prompt(const float* x, const void* w, float* y, int k, int rows, int heads, int tokens, void* stream) {
    if (tokens < 32 || tokens > 65536 || heads < 1 || heads > 65535 ||
        k < 16 || k > 32768 || k % 16 || rows < 32 || rows > 32768 || rows % 32 ||
        !aligned16(x) || !aligned16(w)) return false;
    const char* enabled = std::getenv("TUNDRA_HY41_BF16_PROMPT");
    if (!enabled || !*enabled) enabled = std::getenv("STRATA_HY41_BF16_PROMPT");
    if (enabled && enabled[0] == '0' && !enabled[1]) return false;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, prompt_product) != cudaSuccess || attr.ptxVersion < 80) return false;
    const dim3 grid((rows + 63) / 64, (tokens + 31) / 32, heads);
    prompt_product<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float2*>(x), static_cast<const unsigned*>(w), y, k, rows, tokens);
    return true;
}

void bf16_gemv(const float* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out, void* stream) {
    bf16_gemv_cols(x, w, y, n_in, n_out, 1, stream);
}

void bf16_gemv_cols(const float* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out, int ncols,
                    void* stream) {
    need_stream("bf16_gemv", stream);
    if (n_in < 2 || n_in % 2 != 0 || n_out < 1 || ncols < 1) throw std::invalid_argument("bf16_gemv: bad shape");
    if (ncols >= 32 && n_in <= 32768 && n_out <= 32768 &&
        bf16_prompt(x, w, y, int(n_in), int(n_out), 1, ncols, stream)) return;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* wv = reinterpret_cast<const unsigned short*>(w);
    for (int c0 = 0; c0 < ncols;) {
        const int left = ncols - c0;
        const float* xc = x + (std::int64_t) c0 * n_in;
        float* yc = y + (std::int64_t) c0 * n_out;
        if (left >= 8) { bf16_launch<8>(xc, wv, yc, n_in, n_out, s); c0 += 8; }
        else if (left >= 4) { bf16_launch<4>(xc, wv, yc, n_in, n_out, s); c0 += 4; }
        else if (left >= 2) { bf16_launch<2>(xc, wv, yc, n_in, n_out, s); c0 += 2; }
        else { bf16_launch<1>(xc, wv, yc, n_in, n_out, s); c0 += 1; }
    }
}

}  // namespace strata::hy41_flash::own
