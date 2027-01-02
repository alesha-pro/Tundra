#pragma once
#include "nc_kernels.cuh"
#include "../nc_kv_codec.cuh"
#include <type_traits>
#include <cuda_fp8.h>
#include <cfloat>

namespace strata::nemochonk::sm86 {
namespace mqa {
using B = __nv_bfloat16;
// Extended packed attention shares all 16 heads per CTA.
using nc_kv::attention;
using F = __nv_fp8_e4m3;
template <class D> __device__ __forceinline__ void load8(const D *p, float (&a)[8]) {
    using Pack = typename std::conditional<sizeof(D) == 2, uint4, uint2>::type;
    Pack b = *reinterpret_cast<const Pack *>(p);
#pragma unroll
    for (int i = 0; i < 8; i++)
        a[i] = float(reinterpret_cast<const D *>(&b)[i]);
}

// One lane consumes eight consecutive values of a 256-wide row. The
// 34/18-byte groups only guarantee 2-byte alignment after the scale:
// use four aligned pairs, never an unaligned uint2 or a read past the row.
template<NcKvType Format>
__device__ __forceinline__ void load8(const void* cache, int row, int lane, float (&a)[8]) {
    if constexpr (Format == NcKvType::FP8) {
        const uint2 bytes = static_cast<const uint2*>(cache)[size_t(row) * 32 + lane];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            a[j] = nc_kv::decode_fp8(uint8_t((j < 4 ? bytes.x : bytes.y) >> (8 * (j & 3))));
    } else {
        constexpr bool q8 = Format == NcKvType::Q8_0;
        const auto* group = static_cast<const uint16_t*>(cache) + (size_t(row) * 8 + lane / 4) * (q8 ? 17 : 9);
        const float scale = __half2float(__ushort_as_half(group[0]));
        const auto* pairs = group + 1 + (lane & (q8 ? 3 : 1)) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pair = pairs[j];
            if constexpr (q8) {
                a[2 * j] = scale * int8_t(pair);
                a[2 * j + 1] = scale * int8_t(pair >> 8);
            } else {
                const int nibbles = pair >> ((lane & 2) * 2);
                a[2 * j] = scale * ((nibbles & 15) - 8);
                a[2 * j + 1] = scale * (((nibbles >> 8) & 15) - 8);
            }
        }
    }
}
// Every warp streams disjoint KV rows, each row feeding G independent queries.
// With indices, grouping stays inside a token. Negative indices are padding.
template <int G, int W, class D, NcKvType Format = NcKvType::BF16>
static __global__ void split(const B *q, const D *k, const D *v, const int *idx, int top, float *o, float2 *ml,
                             int pos, int H, const int *live, B *dst = nullptr, float *fp = nullptr) {
    int l = threadIdx.x % 32, w = threadIdx.x / 32, S = gridDim.y;
    // Keep all G queries in a CTA inside the same token even when H % G != 0 (e.g. TP3 H=5,6).
    int hpb = (H + G - 1) / G;
    int t = (H % G == 0) ? ((blockIdx.x * G) / H) : (blockIdx.x / hpb);
    int h0 = (H % G == 0) ? ((blockIdx.x * G) % H) : ((blockIdx.x % hpb) * G);
    int b = t * H + h0;
    int start = (live ? *live : pos) + 1;
    int n = idx ? top : start + ((H % G == 0) ? ((b + G - 1) / H) : t);
    float Q[G == 4 ? G : 1][8], a[G][8] = {}, m[G], s[G] = {};
#pragma unroll
    for (int j = 0; j < G; j++) {
        if constexpr (G == 4) {
            if (h0 + j < H) load8(q + (b + j) * 256 + l * 8, Q[j]);
            else {
#pragma unroll
                for (int d = 0; d < 8; d++) Q[j][d] = 0.f;
            }
        }
        m[j] = -FLT_MAX;
    }
    for (int i = blockIdx.y * W + w; i < n; i += S * W) {
        int p = idx ? idx[t * top + i] : i;
        if (p < 0) continue;
        float K[8], V[8];
        if constexpr (Format == NcKvType::BF16) {
            load8(k + p * 256 + l * 8, K);
            load8(v + p * 256 + l * 8, V);
        } else {
            load8<Format>(k, p, l, K);
            load8<Format>(v, p, l, V);
        }
#pragma unroll
        for (int j = 0; j < G; j++) {
            if (H % G != 0 && h0 + j >= H) continue;
            float x = 0, qr[8];
            if constexpr (G > 4) {
                uint4 p;
                asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w)
                             : "l"(q + (b + j) * 256 + l * 8));
                load8(reinterpret_cast<B *>(&p), qr);
            }
#pragma unroll
            for (int d = 0; d < 8; d++)
                x = fmaf(G == 4 ? Q[j][d] : qr[d], K[d], x);
#pragma unroll
            for (int r = 16; r; r /= 2)
                x += __shfl_xor_sync(~0u, x, r);
            x *= .0625f;
            if (G > 4 && !idx && i >= start + (b + j) / H) continue;
            float u = fmaxf(m[j], x), r = __expf(m[j] - u), y = __expf(x - u);
            m[j] = u;
            s[j] = fmaf(s[j], r, y);
#pragma unroll
            for (int d = 0; d < 8; d++)
                a[j][d] = fmaf(a[j][d], r, y * V[d]);
        }
    }
    __shared__ float tmp[G][W][8][32];
    __shared__ float2 stats[G][W];
#pragma unroll
    for (int j = 0; j < G; j++) {
        if (l == 0) stats[j][w] = make_float2(m[j], s[j]);
#pragma unroll
        for (int d = 0; d < 8; d++)
            tmp[j][w][d][l] = a[j][d];
    }
    __syncthreads();
    for (int j = w; j < G; j += W) {
        if (H % G != 0 && h0 + j >= H) continue;
        float mx = -FLT_MAX, z = 0, val[8] = {};
#pragma unroll
        for (int u = 0; u < W; u++)
            mx = fmaxf(mx, stats[j][u].x);
#pragma unroll
        for (int u = 0; u < W; u++) {
            float r = __expf(stats[j][u].x - mx);
            z += stats[j][u].y * r;
#pragma unroll
            for (int d = 0; d < 8; d++)
                val[d] += tmp[j][u][d][l] * r;
        }
        int off = (b + j) * S + blockIdx.y;
        if (dst) {
#pragma unroll
            for (int d = 0; d < 8; d++) {
                int at = off * 256 + l * 8 + d;
                float v = z ? val[d] / z : 0;
                dst[at] = B(v);
                if (fp) fp[at] = v;
            }
            continue;
        }
        if (!l) ml[off] = make_float2(mx, z);
#pragma unroll
        for (int d = 0; d < 8; d++)
            o[off * 256 + l * 8 + d] = val[d];
    }
}

static __global__ void merge(const float *a, const float2 *ml, B *out, int S, float *fp) {
    int h = blockIdx.x, l = threadIdx.x % 32, d = threadIdx.x;
    float2 st = l < S ? ml[h * S + l] : make_float2(-FLT_MAX, 0);
    float mx = st.x;
    for (int r = 16; r; r /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, r));
    float u = __expf(st.x - mx), sum = st.y * u, x = 0;
    for (int r = 16; r; r /= 2)
        sum += __shfl_xor_sync(~0u, sum, r);
#pragma unroll 4
    for (int j = 0; j < S; j++)
        x += a[(h * S + j) * 256 + d] * __shfl_sync(~0u, u, j);
    x = sum ? x / sum : 0;
    out[h * 256 + d] = B(x);
    if (fp) fp[h * 256 + d] = x;
}

// A row pair per lane, four lanes per row. Keep the probability residual
// for the second PV MMA to avoid BF16 softmax truncation.
__device__ __forceinline__ void mma(float *x, const unsigned *a, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap(); // TP4 initialization rejects pre-Ampere devices.
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ unsigned pair(float x, float y) {
    return unsigned(__bfloat16_as_ushort(B(x))) | (unsigned(__bfloat16_as_ushort(B(y))) << 16);
}

// BF16 Tensor-Core tiled prefill for FP8-E4M3 KV cache (both VRAM and mapped host RAM).
// Shares each 16-token FP8 K/V load across 64 (token, head) queries (!Sparse) or all H<=16
// heads of a token (Sparse), cutting PCIe/VRAM K/V reads 4x-16x over scalar split<4,4>.
template <int W, bool Sparse>
static __global__ void tiled_fp8(const B *q, const void *k, const void *v, const int *idx, int top,
                                 B *o, int pos, int H, int T, const int *live, float *fp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap();
#else
    constexpr int stride = 264;
    __shared__ B sm[2][16][stride];
    const int id = threadIdx.x, w = id / 32, l = id % 32, r = l / 4, c = l % 4;
    const int base = Sparse ? blockIdx.x * H : blockIdx.x * W * 16;
    const int end = Sparse ? base + H : min(T * H, base + W * 16);
    const int first = base + w * 16, start = (live ? *live : pos) + 1;
    const int n = Sparse ? top : start + (end - 1) / H;

    float acc[32][4] = {}, m[2] = {-FLT_MAX, -FLT_MAX}, s[2] = {};
    for (int tile = 0; tile < n; tile += 16) {
        for (int j = id; j < 512; j += W * 32) {
            const int row16 = j >> 5;
            const int col32 = j & 31;
            const int i = tile + row16;
            const int p = i < n ? (Sparse ? idx[blockIdx.x * top + i] : i) : -1;
            B *dk = &sm[0][row16][col32 * 8];
            B *dv = &sm[1][row16][col32 * 8];
            if (p >= 0) {
                const uint2 kb = static_cast<const uint2 *>(k)[size_t(p) * 32 + col32];
                const uint2 vb = static_cast<const uint2 *>(v)[size_t(p) * 32 + col32];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    dk[u] = B(nc_kv::decode_fp8(uint8_t((u < 4 ? kb.x : kb.y) >> (8 * (u & 3)))));
                    dv[u] = B(nc_kv::decode_fp8(uint8_t((u < 4 ? vb.x : vb.y) >> (8 * (u & 3)))));
                }
            } else {
#pragma unroll
                for (int u = 0; u < 8; ++u) { dk[u] = B(0.f); dv[u] = B(0.f); }
            }
        }
        __syncthreads();
        float z[2][4] = {};
#pragma unroll 2
        for (int d = 0; d < 256; d += 16) {
            unsigned a[4];
#pragma unroll
            for (int j = 0; j < 4; j++)
                a[j] = *reinterpret_cast<const unsigned *>(q + min(first + r + j % 2 * 8, end - 1) * 256 + d +
                                                           2 * c + j / 2 * 8);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const unsigned *p = reinterpret_cast<const unsigned *>(&sm[0][r + j * 8][d + 2 * c]);
                mma(z[j], a, p[0], p[4]);
            }
        }
        unsigned hi[4], lo[4];
        float scale[2];
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int th = first + r + u * 8;
            float mx = m[u];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int p = tile + j / 2 * 8 + 2 * c + j % 2;
                float &x = z[j / 2][u * 2 + j % 2];
                const bool ok = Sparse ? (p < top && idx[blockIdx.x * top + p] >= 0) : p < start + th / H;
                x = ok ? x * .0625f : -FLT_MAX;
                mx = fmaxf(mx, x);
            }
            for (int i = 1; i <= 2; i *= 2)
                mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, i));
            scale[u] = __expf(m[u] - mx);
            m[u] = mx;
            float den = 0;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float x = z[j][u * 2], y = z[j][u * 2 + 1];
                x = x == -FLT_MAX ? 0 : __expf(x - mx);
                y = y == -FLT_MAX ? 0 : __expf(y - mx);
                den += x + y;
                hi[j * 2 + u] = pair(x, y);
                lo[j * 2 + u] = pair(x - float(B(x)), y - float(B(y)));
            }
            for (int i = 1; i <= 2; i *= 2)
                den += __shfl_xor_sync(~0u, den, i);
            s[u] = s[u] * scale[u] + den;
        }
#pragma unroll
        for (int j = 0; j < 32; j++) {
            unsigned v0, v1;
            unsigned addr = __cvta_generic_to_shared(&sm[1][l % 16][j * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
#pragma unroll
            for (int i = 0; i < 4; i++)
                acc[j][i] *= scale[i / 2];
            mma(acc[j], hi, v0, v1);
            mma(acc[j], lo, v0, v1);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 32; j++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int th = first + r + i / 2 * 8, d = th * 256 + j * 8 + c * 2 + i % 2;
            if (th < end) {
                const float y = s[i / 2] ? acc[j][i] / s[i / 2] : 0;
                o[d] = B(y);
                if (fp) fp[d] = y;
            }
        }
    }
#endif
}

// Quantized prefill must not use the BF16 cp.async tile or index a
// decode-sized split workspace with T > 6. For FP8 prefill, tiled_fp8
// decodes FP8 directly into shared memory and uses BF16 Tensor Cores.
template<NcKvType Format>
inline void packed(const B* q, const B* k, const B* v, const int* idx, int top, B* out,
                   float* a, float* ml, int pos, int T, int H, cudaStream_t stream,
                   const int* live, int splits) {
    if constexpr (Format == NcKvType::FP8) {
        if (T > 6) {
            if (idx && H <= 16) {
                tiled_fp8<1, true><<<T, 32, 0, stream>>>(q, k, v, idx, top, out, pos, H, T, live, nullptr);
                return;
            }
            if (!idx && T * H >= 64) {
                tiled_fp8<4, false><<<(T * H + 63) / 64, 128, 0, stream>>>(q, k, v, idx, top, out, pos, H, T, live, nullptr);
                return;
            }
        }
    }
    const int S = T > 6 ? 1 : splits;
    auto* stats = reinterpret_cast<float2*>(ml);
    const int gx = (H % 4 == 0) ? (T * H / 4) : (T * ((H + 3) / 4));
    split<4, 4, B, Format><<<dim3(gx, S), 128, 0, stream>>>(
        q, k, v, idx, top, a, stats, pos, H, live, S == 1 ? out : nullptr);
    if (S != 1) merge<<<T * H, 256, 0, stream>>>(a, stats, out, S, nullptr);
}
template <int W, bool Sparse>
static __global__ void tiled(const B *q, const B *k, const B *v, const int *idx, int top, B *o, int pos, int H,
                             int T, const int *live, float *fp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap(); // TP4 initialization rejects pre-Ampere devices.
#else
    constexpr int stride = 264;
    __shared__ B sm[2][2][16][stride];
    int id = threadIdx.x, w = id / 32, l = id % 32, r = l / 4, c = l % 4;
    int base = Sparse ? blockIdx.x * H : blockIdx.x * W * 16;
    int end = Sparse ? base + H : min(T * H, base + W * 16);
    int first = base + w * 16, start = (live ? *live : pos) + 1;
    int n = Sparse ? top : start + (end - 1) / H;
    auto stage = [&](int offset, int buf) {
        for (int j = id; j < 512; j += W * 32) {
            int i = offset + j / 32;
            int p = i < n ? (Sparse ? idx[blockIdx.x * top + i] : i) : -1;
#pragma unroll
            for (int b = 0; b < 2; b++) {
                unsigned addr = __cvta_generic_to_shared(&sm[buf][b][j / 32][j % 32 * 8]);
                const B *src = (b ? v : k) + max(p, 0) * 256 + j % 32 * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src),
                             "r"(p < 0 ? 0 : 16));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[32][4] = {}, m[2] = {-FLT_MAX, -FLT_MAX}, s[2] = {};
    stage(0, 0);
    for (int tile = 0; tile < n; tile += 16) {
        int b = (tile / 16) % 2;
        stage(tile + 16, b ^ 1);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        float z[2][4] = {};
#pragma unroll 2
        for (int d = 0; d < 256; d += 16) {
            unsigned a[4];
#pragma unroll
            for (int j = 0; j < 4; j++)
                a[j] = *reinterpret_cast<const unsigned *>(q + min(first + r + j % 2 * 8, end - 1) * 256 + d +
                                                           2 * c + j / 2 * 8);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const unsigned *p = reinterpret_cast<const unsigned *>(&sm[b][0][r + j * 8][d + 2 * c]);
                mma(z[j], a, p[0], p[4]);
            }
        }
        unsigned hi[4], lo[4];
        float scale[2];
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int th = first + r + u * 8;
            float mx = m[u];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int p = tile + j / 2 * 8 + 2 * c + j % 2;
                float &x = z[j / 2][u * 2 + j % 2];
                bool ok = Sparse ? (p < top && idx[blockIdx.x * top + p] >= 0) : p < start + th / H;
                x = ok ? x * .0625f : -FLT_MAX;
                mx = fmaxf(mx, x);
            }
            for (int i = 1; i <= 2; i *= 2)
                mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, i));
            scale[u] = __expf(m[u] - mx);
            m[u] = mx;
            float den = 0;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float x = z[j][u * 2], y = z[j][u * 2 + 1];
                x = x == -FLT_MAX ? 0 : __expf(x - mx);
                y = y == -FLT_MAX ? 0 : __expf(y - mx);
                den += x + y;
                hi[j * 2 + u] = pair(x, y);
                lo[j * 2 + u] = pair(x - float(B(x)), y - float(B(y)));
            }
            for (int i = 1; i <= 2; i *= 2)
                den += __shfl_xor_sync(~0u, den, i);
            s[u] = s[u] * scale[u] + den;
        }
#pragma unroll
        for (int j = 0; j < 32; j++) {
            unsigned v0, v1;
            unsigned addr = __cvta_generic_to_shared(&sm[b][1][l % 16][j * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
#pragma unroll
            for (int i = 0; i < 4; i++)
                acc[j][i] *= scale[i / 2];
            mma(acc[j], hi, v0, v1);
            mma(acc[j], lo, v0, v1);
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
    for (int j = 0; j < 32; j++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int th = first + r + i / 2 * 8, d = th * 256 + j * 8 + c * 2 + i % 2;
            if (th < end) {
                float y = s[i / 2] ? acc[j][i] / s[i / 2] : 0;
                o[d] = B(y);
                if (fp) fp[d] = y;
            }
        }
    }
#endif
}
} // namespace mqa

// Stock argument order. H=4/16, D=256. Allocate T*H*S*(256+2) floats
// across the two scratch arrays for decode. Prefill needs no scratch.
template <class KV = __nv_bfloat16>
inline void nc_mqa_fast_sm86(const __nv_bfloat16 *q, const KV *k, const KV *v, const int *idx, int top,
                             __nv_bfloat16 *out, float *a, float *ml, int pos, int T, int H, int D,
                             cudaStream_t stream, const int *live = nullptr, int S = 8, float *fp = nullptr,
                             bool wide = false) {
    using namespace mqa;
    if constexpr (sizeof(KV) == 2) {
        if (T > 6) {
            const int gx = (H % 4 == 0) ? (T * H / 4) : (T * ((H + 3) / 4));
            if ((idx && (H <= 6 || pos + T < 1024)) || T * H < 1024)
                split<4, 4>
                    <<<gx, 128, 0, stream>>>(q, k, v, idx, top, nullptr, nullptr, pos, H, live, out, fp);
            else if (idx)
                tiled<1, true><<<T, 32, 0, stream>>>(q, k, v, idx, top, out, pos, H, T, live, fp);
            else
                tiled<4, false>
                    <<<(T * H + 63) / 64, 128, 0, stream>>>(q, k, v, idx, top, out, pos, H, T, live, fp);
            return;
        }
    }
    auto stats = reinterpret_cast<float2 *>(ml);
    if (wide && (H == 16 || (!idx && T == 4 && H == 4)))
        split<16, 2><<<dim3(T * H / 16, S), 64, 0, stream>>>(q, k, v, idx, top, a, stats, pos, H, live);
    else {
        const int gx = (H % 4 == 0) ? (T * H / 4) : (T * ((H + 3) / 4));
        split<4, 4><<<dim3(gx, S), 128, 0, stream>>>(q, k, v, idx, top, a, stats, pos, H, live);
    }
    merge<<<T * H, 256, 0, stream>>>(a, stats, out, S, fp);
}
} // namespace strata::nemochonk::sm86
