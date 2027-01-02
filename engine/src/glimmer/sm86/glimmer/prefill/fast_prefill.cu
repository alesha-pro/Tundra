// SPDX-License-Identifier: MIT
// Adapted in part from bpx03/QEngine (MIT); see notices/QENGINE-BPX03-MIT.txt.
#include "glimmer/prefill/fast_prefill.hpp"
#include "glimmer/kernels/attn_mean.cuh"
#include "glimmer/kernels/float_norm.cuh"
#include "glimmer/kernels/gguf.cuh"
#include "glimmer/kernels/gguf_tile.cuh"
#include "strata/quant/frost.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace glimmer::prefill {
namespace {

using bf = linear::bf;
using U = unsigned;
using gguf::Codes;
using gguf::Direct;
using gguf::Header;
using gguf::Kind;
using gguf::copy16;
using gguf::dot4;
using gguf::fill;
using gguf::grid_bytes;
using gguf::kind;
using gguf::table_bytes;
using gguf::table_slot;
using gguf::tables;
using gguf::terms;
using gguf::tile_bytes;
using gguf::word;

#define FP_D __device__ __forceinline__

template <class F>
__host__ __device__ __forceinline__ bool dispatch_type(int type, F&& fn) {
#define FP_BLOCK(id) \
    case id:         \
        fn(std::integral_constant<int, id>{}); \
        return true
    switch (type) {
        FP_BLOCK(8);
        FP_BLOCK(10);
        FP_BLOCK(11);
        FP_BLOCK(12);
        FP_BLOCK(13);
        FP_BLOCK(14);
        FP_BLOCK(16);
        FP_BLOCK(17);
        FP_BLOCK(18);
        FP_BLOCK(19);
        FP_BLOCK(21);
        FP_BLOCK(22);
        FP_BLOCK(23);
        FP_BLOCK(29);
        FP_BLOCK(42);
    }
#undef FP_BLOCK
    return false;
}

void check_cuda(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(e));
    }
}

FP_D float bf_low(U x) { return __uint_as_float(x << 16); }
FP_D float bf_high(U x) { return __uint_as_float(x & 0xffff0000u); }
FP_D float bf_at(const uint4& v, int i) {
    U x = word(v, i / 2);
    return (i & 1) ? bf_high(x) : bf_low(x);
}

constexpr int kMagicBits = 0x4b400000;
constexpr float kMagicF = 12582912.0f;

FP_D float magic_to_f32(int d) {
    return __int_as_float(d) - kMagicF;
}

FP_D void mma8_acc(int (&d)[4], const uint4& a, const uint2& b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

FP_D void mma8_magic(int (&d)[4], const uint4& a, const uint2& b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(kMagicBits));
}

FP_D U smem_u32(const void* p) {
    return U(__cvta_generic_to_shared(p));
}

FP_D void cp16_cg_pred(U dst_smem, const void* src, bool ok) {
    const int bytes = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst_smem), "l"(src), "r"(bytes)
                 : "memory");
}

FP_D void copy16_ca_pred(void* dst, const void* src, bool ok) {
    const int bytes = ok ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes)
                 : "memory");
}

FP_D void copy16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_u32(dst)), "l"(src)
                 : "memory");
}

FP_D void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
FP_D void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

template <int BarId>
FP_D void bar_arrive_384() {
    asm volatile("bar.arrive %0, 384;\n" :: "n"(BarId) : "memory");
}

template <int BarId>
FP_D void bar_sync_384() {
    asm volatile("bar.sync %0, 384;\n" :: "n"(BarId) : "memory");
}

constexpr int max_code_abs(int F) {
    return F == 8  ? 128 :
           F == 10 ? 3   :
           F == 11 ? 4   :
           F == 12 ? 15  :
           F == 13 ? 31  :
           F == 14 ? 32  :
           (F == 16 || F == 17 || F == 22) ? 43 :
           F == 18 ? 62  :
           (F == 19 || F == 29) ? 9 :
           F == 21 ? 15  :
           F == 23 ? 127 :
           F == 42 ? 2   : 127;
}

// Dual-16-bit SIMD INT8 rescaling and PRMT byte packing for 8 signed codebook bytes.
template <int F>
FP_D uint2 simd_scale_pack_s8x8(const uint2& q, int m) {
    constexpr int kCmax = max_code_abs(F);
    const bool neg = (m < 0);
    const U ma = U(neg ? -m : m);
    const U xor_mask = neg ? 0x7f7f7f7fu : 0x80808080u;
    U bias16;
    U ux, uy;
    if constexpr (F == 8) {
        ux = q.x ^ xor_mask;
        uy = q.y ^ xor_mask;
        bias16 = 16448u - (neg ? 127u : 128u) * ma;
    } else {
        const U sub_mask = (neg ? U(127 - kCmax) : U(128 - kCmax)) * 0x01010101u;
        ux = (q.x ^ xor_mask) - sub_mask;
        uy = (q.y ^ xor_mask) - sub_mask;
        bias16 = 16448u - U(kCmax) * ma;
    }
    const U bias = bias16 * 0x00010001u;
    const U ex = ((ux & 0x00ff00ffu) * ma + bias) >> 7;
    const U ox = (((ux >> 8) & 0x00ff00ffu) * ma + bias) >> 7;
    const U ey = ((uy & 0x00ff00ffu) * ma + bias) >> 7;
    const U oy = (((uy >> 8) & 0x00ff00ffu) * ma + bias) >> 7;
    return {
        gguf::prmt(ex, ox, 0x6240u) ^ 0x80808080u,
        gguf::prmt(ey, oy, 0x6240u) ^ 0x80808080u,
    };
}

// Dual-16-bit SIMD INT8 affine rescaling and PRMT packing for 8 unsigned K-quant codes (Q2_K, Q4_K, Q5_K).
template <int F>
FP_D uint2 simd_affine_pack_u8x8(const uint2& q, int sc, int bi) {
    constexpr int kCmax = max_code_abs(F);
    constexpr U kFlipMask = U(kCmax) * 0x01010101u;
    const bool neg = (sc < 0);
    const U ma = U(neg ? -sc : sc);
    const U ux = neg ? (q.x ^ kFlipMask) : q.x;
    const U uy = neg ? (q.y ^ kFlipMask) : q.y;
    const U bias = U(neg ? (bi + kCmax * sc) : bi) * 0x00010001u;
    const U ex = ((ux & 0x00ff00ffu) * ma + bias) >> 7;
    const U ox = (((ux >> 8) & 0x00ff00ffu) * ma + bias) >> 7;
    const U ey = ((uy & 0x00ff00ffu) * ma + bias) >> 7;
    const U oy = (((uy >> 8) & 0x00ff00ffu) * ma + bias) >> 7;
    return {
        gguf::prmt(ex, ox, 0x6240u) ^ 0x80808080u,
        gguf::prmt(ey, oy, 0x6240u) ^ 0x80808080u,
    };
}

FP_D void mma8_quad(int (&d)[4], const uint4& a, const uint2& b, const uint4& mq) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
          "r"(mq.x), "r"(mq.y), "r"(mq.z), "r"(mq.w));
}

template <int ByteOff>
FP_D uint4 lds4_off(U base_smem) {
    uint4 v;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4 + %5];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(base_smem), "n"(ByteOff));
    return v;
}

FP_D U pack_meta_bf162(float d_val, float qz_val) {
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(d_val, qz_val);
    return *reinterpret_cast<const U*>(&b2);
}
// Initialize this TU's static codebook lookup tables identically to gguf.cu.
__global__ void fast_build_tables() {
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        auto put = [&](int type, int at, U value) {
            reinterpret_cast<U*>(tables[table_slot(type)])[at] = value;
        };
        auto levels = [&](uint64_t g) {
            U x = 0;
            for (int j = 0; j < 8; ++j) {
                x |= U((g >> (8 * j + 4)) & 3) << (4 * j);
            }
            return x;
        };
        auto signs = [&](int k) {
            U x = 0;
            for (int j = 0; j < 8; ++j) {
                x |= U((::ksigns64[k] >> (8 * j + 7)) & 1) << (4 * j + 2);
            }
            return x;
        };
        U g = ::iq1s_grid_gpu[i], x = 0;
        for (int j = 0; j < 8; ++j) {
            x |= ((g >> (8 * (j % 4) + 4 * (j / 4))) & 15) << (4 * j);
        }
        put(19, i, x);
        if (i < 1024) put(22, i, levels(::iq2s_grid[i]));
        if (i < 512) {
            put(17, i, levels(::iq2xs_grid[i]));
            put(21, i, ::iq3s_grid[i]);
        }
        if (i < 256) {
            put(16, i, levels(::iq2xxs_grid[i]));
            put(18, i, ::iq3xxs_grid[i]);
        }
        if (i < 128) {
            put(17, 512 + i, signs(i));
        }
        auto split = [](int v, int j, U& hi, U& lo) {
            int a = ((v + 64) & 127) - 64;
            lo |= U(a & 255) << (8 * j);
            hi |= U(((v - a) / 128) & 255) << (8 * j);
        };
        if (i < 16) {
            const int level[3] = {8, 25, 43};
            U z[4] = {};
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 2; ++k) {
                    split((k ? -1 : 1) * level[j] * (2 * i + 1), j, z[k], z[2 + k]);
                }
            }
            for (int type : {17, 22}) {
                for (int j = 0; j < 4; ++j) {
                    put(type, grid_bytes(type) / 4 + 4 * i + j, z[j]);
                }
            }
            U hi = 0, lo = 0;
            for (int j = 0; j < 3; ++j) {
                split((8 * (j - 1) + ((i & 8) ? -1 : 1)) * (2 * (i & 7) + 1), j, hi, lo);
            }
            put(29, grid_bytes(29) / 4 + 2 * i, hi);
            put(29, grid_bytes(29) / 4 + 2 * i + 1, lo);
        }
        if (i < 64) {
            for (int k = 0; k < 2; ++k) {
                U z = 0;
                for (int j = 0; j < 4; ++j) {
                    z |= U(((4 - j - 4 * k) * (i - 32)) & 255) << (8 * j);
                }
                put(11, 2 * i + k, z);
            }
        }
    }
}

struct StreamDirect {
    FP_D uint4 four(const uint8_t* p) {
        uint4 v;
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p));
        return v;
    }
    FP_D uint2 two(const uint8_t* p) {
        uint2 v;
        asm("ld.global.cs.v2.u32 {%0,%1}, [%2];"
            : "=r"(v.x), "=r"(v.y)
            : "l"(p));
        return v;
    }
    FP_D U one(const uint8_t* p) {
        U v;
        asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
        return v;
    }
    FP_D U half(const uint8_t* p) {
        U v;
        asm("{ .reg .u16 h; ld.global.cs.u16 h, [%1]; cvt.u32.u16 %0, h; }"
            : "=r"(v)
            : "l"(p));
        return v;
    }
};

FP_D void st_cs_v4(uint4* dst, const uint4& v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

FP_D void st_cs_b16x2(bf* dst, __nv_bfloat162 v) {
    const U bits = *reinterpret_cast<const U*>(&v);
    asm volatile("st.global.cs.u32 [%0], %1;\n"
                 :: "l"(dst), "r"(bits)
                 : "memory");
}

struct FastPanel {
    uint4* a;         // [panels, blocks, 8, 32] IMMA m16n8k32 fragments
    float* scale;     // [panels, blocks, 16] per-256-col activation scale
    float* asum;      // [panels, blocks, 16] per-256-col activation int8 sum
    float* row_scale; // [panels * 16] per-row activation scale (when per_row == true)
    bool per_row;
    static constexpr size_t head_bytes = 8192; // 2048 * sizeof(float)
    static constexpr size_t unit_bytes = 4096 + 64 + 64; // 4224 bytes per (panel16, block256)
};

FastPanel make_fast_panel(void* scratch, size_t units, size_t scratch_bytes, bool per_row = false) {
    const size_t needed = FastPanel::head_bytes + units * FastPanel::unit_bytes;
    if (needed > scratch_bytes) {
        throw std::runtime_error("FastPrefill panel workspace exceeded");
    }
    auto* base = static_cast<char*>(scratch) + FastPanel::head_bytes;
    FastPanel p;
    p.a = reinterpret_cast<uint4*>(base);
    p.scale = reinterpret_cast<float*>(base + units * 4096);
    p.asum = reinterpret_cast<float*>(base + units * 4160);
    p.row_scale = reinterpret_cast<float*>(scratch);
    p.per_row = per_row;
    return p;
}

// Coalesced 2-row pair quantizer helper for fused RMSNorm and gated attention epilogues:
// computes exact per-256-column INT8 scales/sums via warp shuffles (zero shared memory,
// zero syncthreads) and writes 16-byte coalesced uint4 IMMA fragments (zero 4-byte scatter).
FP_D void quantize_row_pair_per_block(const uint4& bits0, const uint4& bits1,
                                      int panel_id, int r0, FastPanel p, int blocks) {
    const int tid = int(threadIdx.x);
    const int g = tid >> 5;
    const int l = tid & 31;
    const int s = l >> 2;
    const int t = l & 3;

    float pk0 = 0.f, pk1 = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        pk0 = fmaxf(pk0, fabsf(bf_at(bits0, k)));
        pk1 = fmaxf(pk1, fabsf(bf_at(bits1, k)));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        pk0 = fmaxf(pk0, __shfl_xor_sync(~0u, pk0, d));
        pk1 = fmaxf(pk1, __shfl_xor_sync(~0u, pk1, d));
    }

    const float scale0 = (pk0 > 0.f) ? (pk0 * (1.f / 127.f)) : 0.f;
    const float inv0   = (pk0 > 0.f) ? __fdividef(127.f, pk0) : 0.f;
    const float scale1 = (pk1 > 0.f) ? (pk1 * (1.f / 127.f)) : 0.f;
    const float inv1   = (pk1 > 0.f) ? __fdividef(127.f, pk1) : 0.f;

    uint2 q0 = {0u, 0u};
    uint2 q1 = {0u, 0u};
    if (pk0 > 0.f) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            q0.x |= (U(__float2int_rn(bf_at(bits0, k) * inv0)) & 255u) << (8 * k);
            q0.y |= (U(__float2int_rn(bf_at(bits0, k + 4) * inv0)) & 255u) << (8 * k);
        }
    }
    if (pk1 > 0.f) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            q1.x |= (U(__float2int_rn(bf_at(bits1, k) * inv1)) & 255u) << (8 * k);
            q1.y |= (U(__float2int_rn(bf_at(bits1, k + 4) * inv1)) & 255u) << (8 * k);
        }
    }

    int sum0 = dot4(q0.y, 0x01010101u, dot4(q0.x, 0x01010101u, 0));
    int sum1 = dot4(q1.y, 0x01010101u, dot4(q1.x, 0x01010101u, 0));
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum0 += __shfl_xor_sync(~0u, sum0, d);
        sum1 += __shfl_xor_sync(~0u, sum1, d);
    }

    const size_t at = size_t(panel_id) * size_t(blocks) + size_t(g);
    p.a[at * 256 + s * 32 + r0 * 4 + t] = {q0.x, q1.x, q0.y, q1.y};
    if (l == 0) {
        p.scale[at * 16 + r0]     = scale0;
        p.scale[at * 16 + r0 + 8] = scale1;
        p.asum[at * 16 + r0]      = float(sum0);
        p.asum[at * 16 + r0 + 8]  = float(sum1);
    }
}

// Coalesced 16-row panel quantizer: stages a full (panel16, block256) IMMA fragment tile
// in 4 KB shared memory and writes 4 KB + 128 B in contiguous 128/64-byte transactions.
__global__ __launch_bounds__(512, 2)
void fast_panel_wide_kernel(const bf* __restrict__ x, int m, int k, int phase, FastPanel p, int blocks) {
    __shared__ alignas(16) U sh_a[256 * 4];
    __shared__ float sh_sc[16];
    __shared__ float sh_sum[16];

    const int panel_id = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int r16 = tid >> 5;
    const int l = tid & 31;
    const int s = l >> 2;
    const int t = l & 3;
    const int row = panel_id * 16 + r16;
    const int col = g * 256 + 8 * l - phase;

    uint4 v = {0u, 0u, 0u, 0u};
    if (row < m && col >= 0 && col < k) {
        v = *reinterpret_cast<const uint4*>(x + size_t(row) * size_t(k) + col);
    }

    float peak = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        peak = fmaxf(peak, fabsf(bf_at(v, i)));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
    }
    const float scale = (peak > 0.f) ? (peak * (1.f / 127.f)) : 0.f;
    const float inv = (peak > 0.f) ? __fdividef(127.f, peak) : 0.f;
    uint2 q = {0u, 0u};
    if (peak > 0.f) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q.x |= (U(__float2int_rn(bf_at(v, i) * inv)) & 255u) << (8 * i);
            q.y |= (U(__float2int_rn(bf_at(v, i + 4) * inv)) & 255u) << (8 * i);
        }
    }
    int block_sum = dot4(q.y, 0x01010101u, dot4(q.x, 0x01010101u, 0));
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        block_sum += __shfl_xor_sync(~0u, block_sum, d);
    }

    U* z = sh_a + (s * 32 + (r16 & 7) * 4 + t) * 4 + (r16 >> 3);
    z[0] = q.x;
    z[2] = q.y;
    if (l == 0) {
        sh_sc[r16] = scale;
        sh_sum[r16] = float(block_sum);
    }
    __syncthreads();

    const size_t at = size_t(panel_id) * size_t(blocks) + size_t(g);
    if (tid < 256) {
        p.a[at * 256 + tid] = reinterpret_cast<const uint4*>(sh_a)[tid];
    } else if (tid < 272) {
        const int idx = tid - 256;
        p.scale[at * 16 + idx] = sh_sc[idx];
        p.asum[at * 16 + idx] = sh_sum[idx];
    }
}

FP_D void quantize_row_pair_per_row(const uint4& bits0, const uint4& bits1,
                                    int panel_id, int r0, FastPanel p, int blocks) {
    __shared__ float sh_amax0[32];
    __shared__ float sh_amax1[32];

    const int tid = int(threadIdx.x);
    const int g = tid >> 5;
    const int l = tid & 31;
    const int s = l >> 2;
    const int t = l & 3;

    float pk0 = 0.f, pk1 = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        pk0 = fmaxf(pk0, fabsf(bf_at(bits0, k)));
        pk1 = fmaxf(pk1, fabsf(bf_at(bits1, k)));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        pk0 = fmaxf(pk0, __shfl_xor_sync(~0u, pk0, d));
        pk1 = fmaxf(pk1, __shfl_xor_sync(~0u, pk1, d));
    }
    if (l == 0) {
        sh_amax0[g] = pk0;
        sh_amax1[g] = pk1;
    }
    __syncthreads();

    float rmax0 = (l < blocks) ? sh_amax0[l] : 0.f;
    float rmax1 = (l < blocks) ? sh_amax1[l] : 0.f;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(~0u, rmax0, d));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(~0u, rmax1, d));
    }

    const float scale0 = (rmax0 > 0.f) ? (rmax0 * (1.f / 127.f)) : 0.f;
    const float inv0   = (rmax0 > 0.f) ? __fdividef(127.f, rmax0) : 0.f;
    const float scale1 = (rmax1 > 0.f) ? (rmax1 * (1.f / 127.f)) : 0.f;
    const float inv1   = (rmax1 > 0.f) ? __fdividef(127.f, rmax1) : 0.f;

    uint2 q0 = {0u, 0u};
    uint2 q1 = {0u, 0u};
    if (rmax0 > 0.f) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            q0.x |= (U(__float2int_rn(bf_at(bits0, k) * inv0)) & 255u) << (8 * k);
            q0.y |= (U(__float2int_rn(bf_at(bits0, k + 4) * inv0)) & 255u) << (8 * k);
        }
    }
    if (rmax1 > 0.f) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            q1.x |= (U(__float2int_rn(bf_at(bits1, k) * inv1)) & 255u) << (8 * k);
            q1.y |= (U(__float2int_rn(bf_at(bits1, k + 4) * inv1)) & 255u) << (8 * k);
        }
    }

    int sum0 = dot4(q0.y, 0x01010101u, dot4(q0.x, 0x01010101u, 0));
    int sum1 = dot4(q1.y, 0x01010101u, dot4(q1.x, 0x01010101u, 0));
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum0 += __shfl_xor_sync(~0u, sum0, d);
        sum1 += __shfl_xor_sync(~0u, sum1, d);
    }

    const size_t at = size_t(panel_id) * size_t(blocks) + size_t(g);
    p.a[at * 256 + s * 32 + r0 * 4 + t] = {q0.x, q1.x, q0.y, q1.y};
    if (l == 0) {
        p.scale[at * 16 + r0]     = scale0;
        p.scale[at * 16 + r0 + 8] = scale1;
        p.asum[at * 16 + r0]      = float(sum0);
        p.asum[at * 16 + r0 + 8]  = float(sum1);
    }
    if (tid == 0) {
        p.row_scale[panel_id * 16 + r0]     = scale0;
        p.row_scale[panel_id * 16 + r0 + 8] = scale1;
    }
}

template <bool PerRow>
__global__ void fast_norm_panel_pair_kernel(int m, bf* res, const bf* branch,
                                            const bf* post, const bf* pre,
                                            bf* out, bool final_norm,
                                            FastPanel p, int blocks) {
    const int panel_id = int(blockIdx.x) >> 3;
    const int r0 = int(blockIdx.x) & 7;
    const int row0 = panel_id * 16 + r0;
    const int row1 = row0 + 8;

    uint4 bits0 = {0u, 0u, 0u, 0u};
    if (row0 < m) {
        const size_t at0 = size_t(row0) * 6656 + 8 * size_t(threadIdx.x);
        bits0 = target::norm_word(reinterpret_cast<uint4*>(res + at0),
                                  branch ? reinterpret_cast<const uint4*>(branch + at0) : nullptr,
                                  post, pre, final_norm);
        if (out) *reinterpret_cast<uint4*>(out + at0) = bits0;
    }

    uint4 bits1 = {0u, 0u, 0u, 0u};
    if (row1 < m) {
        const size_t at1 = size_t(row1) * 6656 + 8 * size_t(threadIdx.x);
        bits1 = target::norm_word(reinterpret_cast<uint4*>(res + at1),
                                  branch ? reinterpret_cast<const uint4*>(branch + at1) : nullptr,
                                  post, pre, final_norm);
        if (out) *reinterpret_cast<uint4*>(out + at1) = bits1;
    }

    if constexpr (PerRow) {
        quantize_row_pair_per_row(bits0, bits1, panel_id, r0, p, blocks);
    } else {
        quantize_row_pair_per_block(bits0, bits1, panel_id, r0, p, blocks);
    }
}

template <bool PerRow>
__global__ void fast_attn_panel_pair_kernel(int base_panel, int sub_m,
                                            target::Means a, const bf* gate,
                                            bf* out_sub, FastPanel p, int blocks) {
    const int local_panel = int(blockIdx.x) >> 3;
    const int r0 = int(blockIdx.x) & 7;
    const int local_row0 = local_panel * 16 + r0;
    const int local_row1 = local_row0 + 8;
    const int i = int(threadIdx.x);
    const size_t cols = size_t(a.heads) * 128;

    uint4 v0 = {0u, 0u, 0u, 0u};
    if (local_row0 < sub_m) {
        v0 = target::gated_mean(a, size_t(local_row0) * size_t(a.heads) + size_t(i >> 4), (i & 15) * 8, gate);
        if (out_sub) reinterpret_cast<uint4*>(out_sub + size_t(local_row0) * cols)[i] = v0;
    }

    uint4 v1 = {0u, 0u, 0u, 0u};
    if (local_row1 < sub_m) {
        v1 = target::gated_mean(a, size_t(local_row1) * size_t(a.heads) + size_t(i >> 4), (i & 15) * 8, gate);
        if (out_sub) reinterpret_cast<uint4*>(out_sub + size_t(local_row1) * cols)[i] = v1;
    }

    if constexpr (PerRow) {
        quantize_row_pair_per_row(v0, v1, base_panel + local_panel, r0, p, blocks);
    } else {
        quantize_row_pair_per_block(v0, v1, base_panel + local_panel, r0, p, blocks);
    }
}

struct FastPart {
    const uint8_t* codes;
    int type;
    int first_tile; // starting 8-row tile index in the launch
    bf* out;
    float* wide;
    int ld;
};

struct FastPlan {
    FastPart part[4];
    int count;
    int blocks;
    int m;
    int panels;
    int tiles; // total 8-row tiles (or Gate/SwiGLU output tiles when FusedSwiglu)
    int num_n;
    bool single_silu;
    bool has_asym;
    FastPanel panel;
};

FP_D int choose_part(const FastPlan& p, int& tile) {
    int i = 0;
    while (i + 1 < p.count && tile >= p.part[i + 1].first_tile) {
        ++i;
    }
    tile -= p.part[i].first_tile;
    return i;
}

FP_D const uint8_t* locate_tile(const FastPart& w, int type_bytes, int blocks, int tile) {
    return w.codes + (size_t(tile >> 1) * size_t(blocks) * 2 + size_t(tile & 1)) * size_t(type_bytes);
}

FP_D void write_out(const FastPart& w, int m, int n, float x) {
    if (w.wide) {
        w.wide[size_t(m) * size_t(w.ld) + size_t(n)] = x;
    } else {
        w.out[size_t(m) * size_t(w.ld) + size_t(n)] = bf(x);
    }
}

static constexpr int kMixedRawTileMax = 1152;
static constexpr int kMixedLut0Bytes = 2816;
static constexpr int kMixedLut1Bytes = 2048;

FP_D void fill_runtime_lut(char* dst, int type, int max_bytes) {
    int tb = 0;
    int slot = 0;
    dispatch_type(type, [&](auto tag) {
        constexpr int F = decltype(tag)::value;
        tb = table_bytes(F);
        slot = table_slot(F);
    });
    if (tb > 0 && type != 11 && tb <= max_bytes) {
        for (int i = threadIdx.x; i < tb / 16; i += blockDim.x) {
            copy16(reinterpret_cast<uint4*>(dst) + i, &tables[slot][i]);
        }
    }
}

template <int T>
struct FastWsShared {
    static constexpr bool kHasSharedLut = (T > 0) && (T != 11) && (table_bytes(T) > 0);
    static constexpr bool kNeedAsum = (T == 0) || (terms(T) == 2);
    static constexpr bool kHasTypedRaw = (T > 0) && (T != 8);
    static constexpr int kRawTileBytes =
        (T == 0) ? kMixedRawTileMax : (kHasTypedRaw ? tile_bytes(T) : 16);
    static constexpr int kLutBytes =
        (T == 0) ? (kMixedLut0Bytes + kMixedLut1Bytes) : (kHasSharedLut ? table_bytes(T) : 16);

    alignas(16) uint4 sh_a_code[2][16][4][32];             // 64 KB: double-buffered K=128 activation panels (256 tokens)
    alignas(16) uint2 sh_w_code[2][8][4][32];              // 16 KB: double-buffered K=128 unpacked weight tiles (64 rows)
    alignas(16) float2 sh_w_meta[2][8][8];                 // 1 KB: double-buffered (w_scale, w_mid) per K=256 super-block
    alignas(16) float sh_a_asc[2][16][16];                 // 2 KB: double-buffered activation scales
    alignas(16) float sh_a_asum[kNeedAsum ? 2 : 1][kNeedAsum ? 16 : 1][16];
    alignas(16) uint8_t raw[2][4][kRawTileBytes];          // cp.async GGUF raw tile ping-pong buffer per producer warp
    const uint8_t* tile_raw_base[8];
    int tile_type_arr[8];
    int cta_m;
    int cta_n;
    int valid_panels;
    int has_asym;
    int lut_t0;
    int lut_t1;
    alignas(16) char lut[kLutBytes];
};

struct BlockQuantMeta {
    float scale;
    float mid;
    float inv_fp;
};

template <int F>
FP_D BlockQuantMeta compute_block_meta(const Header<F>& h, float2 f, int t) {
    if constexpr (terms(F) == 2) {
        constexpr float kCmax = float(max_code_abs(F));
        constexpr float kPeak = 126.5f;
        float w_min = 1e30f;
        float w_max = -1e30f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float a = f.x * float(h.weight(s, t >> 1));
            const float b = f.y * float(h.offset(s));
            const float v1 = fmaf(a, kCmax, b);
            w_min = fminf(w_min, fminf(b, v1));
            w_max = fmaxf(w_max, fmaxf(b, v1));
        }
        w_min = fminf(w_min, __shfl_xor_sync(~0u, w_min, 1));
        w_min = fminf(w_min, __shfl_xor_sync(~0u, w_min, 2));
        w_max = fmaxf(w_max, __shfl_xor_sync(~0u, w_max, 1));
        w_max = fmaxf(w_max, __shfl_xor_sync(~0u, w_max, 2));

        const float mid = 0.5f * (w_max + w_min);
        const float span = 0.5f * (w_max - w_min);
        const float scale = span * (1.f / kPeak);
        const float inv_fp = (span > 1e-30f && span < 1e38f) ? __fdividef(kPeak * 128.f, span) : 0.f;
        return {scale, mid, inv_fp};
    } else {
        constexpr float kCmax = float(max_code_abs(F));
        constexpr float kPeak = (F == 8) ? 126.f : 127.f;
        float max_a = 0.f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float a = (kind(F) == Kind::floats) ? h.factor(s) : (f.x * float(h.weight(s, t >> 1)));
            max_a = fmaxf(max_a, fabsf(a));
        }
        max_a = fmaxf(max_a, __shfl_xor_sync(~0u, max_a, 1));
        max_a = fmaxf(max_a, __shfl_xor_sync(~0u, max_a, 2));

        const float span = max_a * kCmax;
        const float scale = span * (1.f / kPeak);
        const float inv_fp = (span > 1e-30f && span < 1e38f) ? __fdividef(kPeak * 128.f, span) : 0.f;
        return {scale, 0.f, inv_fp};
    }
}

template <int F, int HalfIdx>
FP_D void decode_half_codes(const Codes<F>& c, const Header<F>& h, float2 f,
                            const BlockQuantMeta& qm, const char* lut,
                            uint2 (&dst_code)[4][32], int l, int t) {
    if constexpr (terms(F) == 2) {
        #pragma unroll
        for (int s_off = 0; s_off < 4; ++s_off) {
            const int s = HalfIdx * 4 + s_off;
            const uint2 q = c.step(s, lut, 0u);
            const float a = f.x * float(h.weight(s, t >> 1));
            const float b = f.y * float(h.offset(s));
            const int sc_int = __float2int_rn(a * qm.inv_fp);
            const int bi_rnd = __float2int_rn((b - qm.mid) * qm.inv_fp) + 16448;
            dst_code[s_off][l] = simd_affine_pack_u8x8<F>(q, sc_int, bi_rnd);
        }
    } else {
        #pragma unroll
        for (int s_off = 0; s_off < 4; ++s_off) {
            const int s = HalfIdx * 4 + s_off;
            const uint2 q = c.step(s, lut, h.delta(s));
            const float a = (kind(F) == Kind::floats) ? h.factor(s) : (f.x * float(h.weight(s, t >> 1)));
            const int m_int = __float2int_rn(a * qm.inv_fp);
            dst_code[s_off][l] = simd_scale_pack_s8x8<F>(q, m_int);
        }
    }
}

template <class Shared>
FP_D void zero_half_codes(Shared& shared, int buf, int slot, int l) {
    #pragma unroll
    for (int s_off = 0; s_off < 4; ++s_off) {
        shared.sh_w_code[buf][slot][s_off][l] = {0u, 0u};
    }
}

template <int F>
FP_D void fetch_raw_tile(uint8_t* dst, const uint8_t* bp, int g, int l) {
    if (bp) {
        constexpr int kB = tile_bytes(F);
        const uint8_t* src = bp + size_t(g) * 2 * size_t(kB);
        #pragma unroll
        for (int i = l; i < kB / 16; i += 32) {
            copy16_cg(reinterpret_cast<uint4*>(dst) + i, src + 16 * i);
        }
    }
}

struct ActCopyCursor {
    const uint4* a_base;
    const uint4* a_dummy;
    const float* asc_ptr;
    const float* asum_ptr;
    size_t panel_stride_u4;
    int valid_panels;
    bool meta_ok;

    FP_D void init(const FastPlan& p, int cta_m, int valid_p, int pw, int l, int p_tid) {
        const int base_panel = cta_m * 16;
        valid_panels = valid_p;
        panel_stride_u4 = size_t(p.blocks) * 256;
        a_dummy = p.panel.a;
        a_base = p.panel.a + size_t(base_panel) * panel_stride_u4 + pw * 32 + l;

        const int meta_panel = p_tid >> 2;
        meta_ok = (p_tid < 64) && (meta_panel < valid_panels);
        const size_t meta_off =
            size_t(meta_ok ? (base_panel + meta_panel) : 0) * size_t(p.blocks) * 16 + (p_tid & 3) * 4;
        asc_ptr = p.panel.scale + meta_off;
        asum_ptr = p.panel.asum + meta_off;
    }

    template <int HalfIdx, class Shared>
    FP_D void copy_half(Shared& shared, int g_buf, int pw, int l, int p_tid, bool load_asum) const {
        const uint4* cur = a_base + HalfIdx * 128;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const bool ok = (i < valid_panels);
            copy16_ca_pred(&shared.sh_a_code[HalfIdx][i][pw][l], ok ? cur : a_dummy, ok);
            cur += panel_stride_u4;
        }
        if constexpr (HalfIdx == 0) {
            if (p_tid < 64) {
                copy16_ca_pred(&shared.sh_a_asc[g_buf][p_tid >> 2][(p_tid & 3) * 4], asc_ptr, meta_ok);
                if constexpr (Shared::kNeedAsum) {
                    if (load_asum) {
                        copy16_ca_pred(&shared.sh_a_asum[g_buf][p_tid >> 2][(p_tid & 3) * 4], asum_ptr, meta_ok);
                    }
                }
            }
        }
    }

    FP_D void advance_g() {
        a_base += 256;
        asc_ptr += 16;
        asum_ptr += 16;
    }
};

template <class Shared>
FP_D void producer_loop_zero(const FastPlan& p, Shared& shared,
                             int pw, int p_tid, int l, int r, int t, bool load_asum) {
    const int slot0 = pw * 2;
    const int slot1 = pw * 2 + 1;
    ActCopyCursor act;
    act.init(p, shared.cta_m, shared.valid_panels, pw, l, p_tid);

    #pragma unroll 1
    for (int g = 0; g < p.blocks; ++g) {
        const int g_buf = g & 1;
        if (g > 0) {
            bar_sync_384<3>();
        }
        act.copy_half<0>(shared, g_buf, pw, l, p_tid, load_asum);
        cp_commit();
        zero_half_codes(shared, 0, slot0, l);
        zero_half_codes(shared, 0, slot1, l);
        cp_wait<0>();
        bar_arrive_384<1>();

        if (g > 0) {
            bar_sync_384<4>();
        }
        act.copy_half<1>(shared, g_buf, pw, l, p_tid, load_asum);
        cp_commit();
        if (t == 0) {
            shared.sh_w_meta[g_buf][slot0][r] = {0.f, 0.f};
            shared.sh_w_meta[g_buf][slot1][r] = {0.f, 0.f};
        }
        zero_half_codes(shared, 1, slot0, l);
        zero_half_codes(shared, 1, slot1, l);
        cp_wait<0>();
        bar_arrive_384<2>();

        act.advance_g();
    }
}

template <int F, bool UseSharedRaw, class Shared>
FP_D void producer_loop_typed(const FastPlan& p, Shared& shared, const char* lut,
                              int pw, int p_tid, int l, int r, int t, bool load_asum) {
    const int slot0 = pw * 2;
    const int slot1 = pw * 2 + 1;
    const uint8_t* bp0 = shared.tile_raw_base[slot0];
    const uint8_t* bp1 = shared.tile_raw_base[slot1];
    constexpr size_t kStepBytes = 2 * size_t(tile_bytes(F));

    ActCopyCursor act;
    act.init(p, shared.cta_m, shared.valid_panels, pw, l, p_tid);

    if constexpr (UseSharedRaw) {
        if (p.blocks > 0) {
            fetch_raw_tile<F>(shared.raw[0][pw], bp0, 0, l);
            cp_commit();
            fetch_raw_tile<F>(shared.raw[1][pw], bp1, 0, l);
            cp_commit();
        }
    }

    #pragma unroll 1
    for (int g = 0; g < p.blocks; ++g) {
        const int g_buf = g & 1;
        if (g > 0) {
            bar_sync_384<3>();
        }
        act.copy_half<0>(shared, g_buf, pw, l, p_tid, load_asum);
        cp_commit();

        Codes<F> c0, c1;
        Header<F> h0, h1;
        float2 f0 = {0.f, 0.f}, f1 = {0.f, 0.f};
        BlockQuantMeta qm0 = {0.f, 0.f, 0.f}, qm1 = {0.f, 0.f, 0.f};

        if constexpr (UseSharedRaw) {
            cp_wait<2>();
            __syncwarp();
            if (bp0) {
                Direct d;
                c0.load(d, shared.raw[0][pw], l);
                h0.load(d, shared.raw[0][pw], r, t >> 1);
                f0 = Header<F>::factors(d, shared.raw[0][pw], r);
                qm0 = compute_block_meta<F>(h0, f0, t);
                decode_half_codes<F, 0>(c0, h0, f0, qm0, lut, shared.sh_w_code[0][slot0], l, t);
            } else {
                zero_half_codes(shared, 0, slot0, l);
            }

            cp_wait<1>();
            __syncwarp();
            if (bp1) {
                Direct d;
                c1.load(d, shared.raw[1][pw], l);
                h1.load(d, shared.raw[1][pw], r, t >> 1);
                f1 = Header<F>::factors(d, shared.raw[1][pw], r);
                qm1 = compute_block_meta<F>(h1, f1, t);
                decode_half_codes<F, 0>(c1, h1, f1, qm1, lut, shared.sh_w_code[0][slot1], l, t);
            } else {
                zero_half_codes(shared, 0, slot1, l);
            }
        } else {
            StreamDirect sd;
            if (bp0) {
                const uint8_t* gp0 = bp0 + size_t(g) * kStepBytes;
                c0.load(sd, gp0, l);
                h0.load(sd, gp0, r, t >> 1);
                f0 = Header<F>::factors(sd, gp0, r);
                qm0 = compute_block_meta<F>(h0, f0, t);
                decode_half_codes<F, 0>(c0, h0, f0, qm0, lut, shared.sh_w_code[0][slot0], l, t);
            } else {
                zero_half_codes(shared, 0, slot0, l);
            }
            if (bp1) {
                const uint8_t* gp1 = bp1 + size_t(g) * kStepBytes;
                c1.load(sd, gp1, l);
                h1.load(sd, gp1, r, t >> 1);
                f1 = Header<F>::factors(sd, gp1, r);
                qm1 = compute_block_meta<F>(h1, f1, t);
                decode_half_codes<F, 0>(c1, h1, f1, qm1, lut, shared.sh_w_code[0][slot1], l, t);
            } else {
                zero_half_codes(shared, 0, slot1, l);
            }
        }

        cp_wait<0>();
        bar_arrive_384<1>();
        asm volatile("pmevent 0;" ::: "memory");

        if (g > 0) {
            bar_sync_384<4>();
        }
        act.copy_half<1>(shared, g_buf, pw, l, p_tid, load_asum);
        cp_commit();

        if (t == 0) {
            shared.sh_w_meta[g_buf][slot0][r] = {qm0.scale, qm0.mid};
            shared.sh_w_meta[g_buf][slot1][r] = {qm1.scale, qm1.mid};
        }
        if (bp0) {
            decode_half_codes<F, 1>(c0, h0, f0, qm0, lut, shared.sh_w_code[1][slot0], l, t);
        } else {
            zero_half_codes(shared, 1, slot0, l);
        }
        if (bp1) {
            decode_half_codes<F, 1>(c1, h1, f1, qm1, lut, shared.sh_w_code[1][slot1], l, t);
        } else {
            zero_half_codes(shared, 1, slot1, l);
        }

        cp_wait<0>();
        bar_arrive_384<2>();

        if constexpr (UseSharedRaw) {
            __syncwarp();
            if (g + 1 < p.blocks) {
                fetch_raw_tile<F>(shared.raw[0][pw], bp0, g + 1, l);
                cp_commit();
                fetch_raw_tile<F>(shared.raw[1][pw], bp1, g + 1, l);
                cp_commit();
            }
        }

        act.advance_g();
    }
}

template <int T, class Shared>
FP_D void run_producer(const FastPlan& p, Shared& shared, int tid) {
    const int p_tid = tid - 256;
    const int pw = p_tid >> 5;
    const int l = p_tid & 31;
    const int r = l >> 2;
    const int t = l & 3;
    const bool load_asum = (T > 0) ? (terms(T) == 2) : (shared.has_asym != 0);

    if (!shared.tile_raw_base[pw * 2]) {
        producer_loop_zero(p, shared, pw, p_tid, l, r, t, load_asum);
        return;
    }

    if constexpr (T > 0) {
        const char* lut = Shared::kHasSharedLut ? shared.lut : nullptr;
        producer_loop_typed<T, Shared::kHasTypedRaw>(p, shared, lut, pw, p_tid, l, r, t, load_asum);
    } else {
        const int ft = shared.tile_type_arr[pw * 2];
        dispatch_type(ft, [&](auto tag) {
            constexpr int F = decltype(tag)::value;
            constexpr bool kFitRaw = (tile_bytes(F) <= kMixedRawTileMax);
            const char* lut = nullptr;
            if constexpr (F != 11 && table_bytes(F) > 0) {
                if (ft == shared.lut_t0) {
                    lut = shared.lut;
                } else if (ft == shared.lut_t1) {
                    lut = shared.lut + kMixedLut0Bytes;
                } else {
                    lut = reinterpret_cast<const char*>(tables[table_slot(F)]);
                }
            }
            producer_loop_typed<F, kFitRaw>(p, shared, lut, pw, p_tid, l, r, t, load_asum);
        });
    }
}

template <int T, bool FusedSwiglu, class Shared>
FP_D void run_consumer(const FastPlan& p, Shared& shared, int tid) {
    const int warp = tid >> 5;
    const int l = tid & 31;
    const int warp_m = warp & 3;
    const int warp_n = warp >> 2;
    const int p_local_base = warp_m * 4;
    const bool warp_active = (p_local_base < shared.valid_panels);

    auto tile_slot = [&](int y) -> int {
        if constexpr (FusedSwiglu) {
            return (y < 2) ? (warp_n * 2 + y) : (4 + warp_n * 2 + (y - 2));
        } else {
            return warp_n * 4 + y;
        }
    };

    float acc[4][4][4] = {};

    #pragma unroll 1
    for (int g = 0; g < p.blocks; ++g) {
        const int g_buf = g & 1;
        int total[4][4][4];

        #pragma unroll 1
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            if (half_idx == 0) {
                bar_sync_384<1>();
            } else {
                bar_sync_384<2>();
            }

            if (warp_active) {
                uint2 vb[4];
                #pragma unroll
                for (int y = 0; y < 4; ++y) {
                    vb[y] = shared.sh_w_code[half_idx][tile_slot(y)][0][l];
                }
                #pragma unroll
                for (int s_off = 0; s_off < 4; ++s_off) {
                    uint2 nb[4];
                    if (s_off + 1 < 4) {
                        #pragma unroll
                        for (int y = 0; y < 4; ++y) {
                            nb[y] = shared.sh_w_code[half_idx][tile_slot(y)][s_off + 1][l];
                        }
                    }
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        const uint4 va = shared.sh_a_code[half_idx][p_local_base + x][s_off][l];
                        #pragma unroll
                        for (int y = 0; y < 4; ++y) {
                            if (half_idx == 0 && s_off == 0) {
                                mma8_magic(total[x][y], va, vb[y]);
                            } else {
                                mma8_acc(total[x][y], va, vb[y]);
                            }
                        }
                    }
                    if (s_off + 1 < 4) {
                        #pragma unroll
                        for (int y = 0; y < 4; ++y) {
                            vb[y] = nb[y];
                        }
                    }
                }
            }

            if (half_idx == 0 && g + 1 < p.blocks) {
                bar_arrive_384<3>();
            }
        }
        asm volatile("pmevent 0;" ::: "memory");

        if (warp_active) {
            const int r = l >> 2;
            const int t = l & 3;
            if constexpr (!Shared::kNeedAsum) {
                #pragma unroll
                for (int x = 0; x < 4; ++x) {
                    const float asc0 = shared.sh_a_asc[g_buf][p_local_base + x][r];
                    const float asc1 = shared.sh_a_asc[g_buf][p_local_base + x][r + 8];
                    #pragma unroll
                    for (int y = 0; y < 4; ++y) {
                        const int slot = tile_slot(y);
                        const float wsc0 = shared.sh_w_meta[g_buf][slot][2 * t].x;
                        const float wsc1 = shared.sh_w_meta[g_buf][slot][2 * t + 1].x;
                        acc[x][y][0] = fmaf(magic_to_f32(total[x][y][0]), asc0 * wsc0, acc[x][y][0]);
                        acc[x][y][1] = fmaf(magic_to_f32(total[x][y][1]), asc0 * wsc1, acc[x][y][1]);
                        acc[x][y][2] = fmaf(magic_to_f32(total[x][y][2]), asc1 * wsc0, acc[x][y][2]);
                        acc[x][y][3] = fmaf(magic_to_f32(total[x][y][3]), asc1 * wsc1, acc[x][y][3]);
                    }
                }
            } else {
                const bool asym = (T > 0) ? (terms(T) == 2) : (shared.has_asym != 0);
                if (!asym) {
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        const float asc0 = shared.sh_a_asc[g_buf][p_local_base + x][r];
                        const float asc1 = shared.sh_a_asc[g_buf][p_local_base + x][r + 8];
                        #pragma unroll
                        for (int y = 0; y < 4; ++y) {
                            const int slot = tile_slot(y);
                            const float wsc0 = shared.sh_w_meta[g_buf][slot][2 * t].x;
                            const float wsc1 = shared.sh_w_meta[g_buf][slot][2 * t + 1].x;
                            acc[x][y][0] = fmaf(magic_to_f32(total[x][y][0]), asc0 * wsc0, acc[x][y][0]);
                            acc[x][y][1] = fmaf(magic_to_f32(total[x][y][1]), asc0 * wsc1, acc[x][y][1]);
                            acc[x][y][2] = fmaf(magic_to_f32(total[x][y][2]), asc1 * wsc0, acc[x][y][2]);
                            acc[x][y][3] = fmaf(magic_to_f32(total[x][y][3]), asc1 * wsc1, acc[x][y][3]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        const float asc0 = shared.sh_a_asc[g_buf][p_local_base + x][r];
                        const float asc1 = shared.sh_a_asc[g_buf][p_local_base + x][r + 8];
                        const float asm0 = shared.sh_a_asum[g_buf][p_local_base + x][r];
                        const float asm1 = shared.sh_a_asum[g_buf][p_local_base + x][r + 8];
                        #pragma unroll
                        for (int y = 0; y < 4; ++y) {
                            const int slot = tile_slot(y);
                            const float2 wm0 = shared.sh_w_meta[g_buf][slot][2 * t];
                            const float2 wm1 = shared.sh_w_meta[g_buf][slot][2 * t + 1];
                            acc[x][y][0] = fmaf(asc0, fmaf(magic_to_f32(total[x][y][0]), wm0.x, asm0 * wm0.y), acc[x][y][0]);
                            acc[x][y][1] = fmaf(asc0, fmaf(magic_to_f32(total[x][y][1]), wm1.x, asm0 * wm1.y), acc[x][y][1]);
                            acc[x][y][2] = fmaf(asc1, fmaf(magic_to_f32(total[x][y][2]), wm0.x, asm1 * wm0.y), acc[x][y][2]);
                            acc[x][y][3] = fmaf(asc1, fmaf(magic_to_f32(total[x][y][3]), wm1.x, asm1 * wm1.y), acc[x][y][3]);
                        }
                    }
                }
            }
        }

        if (g + 1 < p.blocks) {
            bar_arrive_384<4>();
        }
    }

    if (!warp_active) {
        return;
    }

    const int r = l >> 2;
    const int t = l & 3;
    const int out_cta_m = shared.cta_m;
    const int out_cta_n = shared.cta_n;
    const int row_base = out_cta_m * 256 + warp_m * 64;
    if constexpr (FusedSwiglu) {
        const int base_tile = out_cta_n * 4 + warp_n * 2;
        const auto& out_part = p.part[0];
        #pragma unroll
        for (int x = 0; x < 4; ++x) {
            #pragma unroll
            for (int y = 0; y < 2; ++y) {
                const int tile_idx = base_tile + y;
                if (tile_idx < p.tiles) {
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const int m_row = row_base + 16 * x + r + 8 * (z >> 1);
                        if (m_row < p.m) {
                            const int n_col = tile_idx * 8 + 2 * t + (z & 1);
                            const float gv = acc[x][y][z];
                            const float uv = acc[x][y + 2][z];
                            float silu = gv * __fdividef(1.f, 1.f + __expf(-gv));
                            if (!p.single_silu) {
                                silu = float(bf(silu));
                            }
                            out_part.out[size_t(m_row) * size_t(out_part.ld) + size_t(n_col)] = bf(silu * uv);
                        }
                    }
                }
            }
        }
    } else {
        const int base_tile = out_cta_n * 8 + warp_n * 4;
        #pragma unroll
        for (int y = 0; y < 4; ++y) {
            int local_tile = base_tile + y;
            if (local_tile < p.tiles) {
                const int part_idx = choose_part(p, local_tile);
                const auto& w = p.part[part_idx];
                #pragma unroll
                for (int x = 0; x < 4; ++x) {
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const int m_row = row_base + 16 * x + r + 8 * (z >> 1);
                        if (m_row < p.m) {
                            const int n_col = local_tile * 8 + 2 * t + (z & 1);
                            write_out(w, m_row, n_col, acc[x][y][z]);
                        }
                    }
                }
            }
        }
    }
}

// Warp-specialized M256 x N64 CTA (384 threads = 8 Tensor Core consumer warps + 4 async cp.async/SIMD-2x16 GGUF decoder warps).
// Streams raw GGUF weight tiles via coalesced 16B cp.async into shared.raw behind 4,096 clocks of Tensor Core IMMAs, overlaps
// activation cp.async with dual-16-bit SIMD codebook unpacking, and pipelines LDS -> m16n8k32 across K=256 super-blocks.
template <int T, bool FusedSwiglu>
__global__ __launch_bounds__(384, 1) void fast_product_ws_m256n64(FastPlan p) {
    using Shared = FastWsShared<T>;
    extern __shared__ uint4 fast_ws_heap[];
    auto& shared = *reinterpret_cast<Shared*>(fast_ws_heap);

    const int tid = int(threadIdx.x);
    const int cta_id = int(blockIdx.x);
    const int cta_n = cta_id % p.num_n;
    const int cta_m = cta_id / p.num_n;

    if (tid < 8) {
        const uint8_t* w_base = nullptr;
        int w_type = T;
        if constexpr (FusedSwiglu) {
            const int part_idx = (tid < 4) ? 0 : 1;
            const int local_tile = cta_n * 4 + (tid & 3);
            if (local_tile < p.tiles) {
                w_type = (T > 0) ? T : p.part[part_idx].type;
                const int w_bytes = (T > 0) ? tile_bytes(T) : tile_bytes(w_type);
                w_base = locate_tile(p.part[part_idx], w_bytes, p.blocks, local_tile);
            }
        } else {
            int global_tile = cta_n * 8 + tid;
            if (global_tile < p.tiles) {
                const int part_idx = choose_part(p, global_tile);
                w_type = (T > 0) ? T : p.part[part_idx].type;
                const int w_bytes = (T > 0) ? tile_bytes(T) : tile_bytes(w_type);
                w_base = locate_tile(p.part[part_idx], w_bytes, p.blocks, global_tile);
            }
        }
        shared.tile_raw_base[tid] = w_base;
        shared.tile_type_arr[tid] = w_base ? w_type : 0;
    }
    if (tid == 0) {
        const int total_valid = (p.m + 15) >> 4;
        const int rem = total_valid - cta_m * 16;
        shared.cta_m = cta_m;
        shared.cta_n = cta_n;
        shared.valid_panels = rem > 16 ? 16 : (rem > 0 ? rem : 0);
        shared.has_asym = p.has_asym ? 1 : 0;
        shared.lut_t0 = 0;
        shared.lut_t1 = 0;
    }
    if constexpr (T == 0) {
        __syncthreads();
        int lut_t0 = 0, tb0 = 0;
        int lut_t1 = 0;
        #pragma unroll
        for (int pw = 0; pw < 4; ++pw) {
            const int pt = shared.tile_type_arr[pw * 2];
            if (pt > 0 && pt != 11) {
                int tb = 0;
                dispatch_type(pt, [&](auto tag) { tb = table_bytes(decltype(tag)::value); });
                if (tb > 0) {
                    if (lut_t0 == 0 && tb <= kMixedLut0Bytes) {
                        lut_t0 = pt;
                        tb0 = tb;
                    } else if (pt != lut_t0 && lut_t1 == 0) {
                        if (tb > tb0 && tb0 <= kMixedLut1Bytes && tb <= kMixedLut0Bytes) {
                            lut_t1 = lut_t0;
                            lut_t0 = pt;
                            tb0 = tb;
                        } else if (tb <= kMixedLut1Bytes) {
                            lut_t1 = pt;
                        }
                    }
                }
            }
        }
        if (lut_t0) fill_runtime_lut(shared.lut, lut_t0, kMixedLut0Bytes);
        if (lut_t1) fill_runtime_lut(shared.lut + kMixedLut0Bytes, lut_t1, kMixedLut1Bytes);
        if (tid == 0) {
            shared.lut_t0 = lut_t0;
            shared.lut_t1 = lut_t1;
        }
        if (lut_t0 || lut_t1) {
            asm volatile("cp.async.commit_group; cp.async.wait_all;" ::: "memory");
        }
    } else if constexpr (Shared::kHasSharedLut) {
        fill<T>(shared.lut);
        asm volatile("cp.async.commit_group; cp.async.wait_all;" ::: "memory");
    }
    __syncthreads();

    if (tid < 256) {
        run_consumer<T, FusedSwiglu>(p, shared, tid);
    } else {
        run_producer<T>(p, shared, tid);
    }
}

// -----------------------------------------------------------------------------
// Wide prefill (M = 257..2048):
//   1. Persistent mbarrier W4A8 (M128xN128, S=7 stages, 12 KB/stage, 0.50 LOP3
//      per IMMA) with K=256 zero-snapped BF16x2 affine 4-bit scales and 1.0x HBM
//      weight traversal for <= 5-bit GGUF formats (IQ1_*, IQ2_*, IQ3_*, IQ4_XS,
//      Q2_0, Q2_K, Q3_K, Q4_K, Q5_K).
//   2. Full 8-bit W8A8 (M128xN128, S=5 stages, plus M256xN64 fused WS for
//      compact KV projections) for higher-bit GGUF formats (Q6_K, Q8_0).
// -----------------------------------------------------------------------------

static constexpr size_t kMbarSlabSmallBytes = 136ULL << 20;  // 136 MiB fits full 39,936-row W4A8 gate_up in 1 launch
static constexpr size_t kMbarMetaSmallBytes = 6ULL << 20;    // 6 MiB metadata workspace
static constexpr size_t kMbarPartBytes = 8ULL << 20;         // 8 MiB dynamic split-K tail workspace
static constexpr size_t kW4CacheReserveBytes = 256ULL << 20; // Leave >= 256 MiB free VRAM untouched
static constexpr int kMbarGrid = 82;                         // SM86 RTX 3090 SM count (1 CTA/SM persistent)

constexpr bool is_w4_eligible(int F) {
    return F == 10 || F == 11 || F == 12 || F == 13 ||
           F == 16 || F == 17 || F == 18 || F == 19 ||
           F == 21 || F == 22 || F == 23 || F == 29 || F == 42;
}

constexpr bool is_w8_sum_pair_eligible(int F) {
    return F == 8 || F == 14;
}

template <int F>
FP_D float w4_step_scale(const Header<F>& h, float2 f, int s, int t) {
    if constexpr (kind(F) == Kind::floats) {
        return h.factor(s);
    } else {
        return f.x * float(h.weight(s, t >> 1));
    }
}

template <int F>
FP_D float w4_step_offset(const Header<F>& h, float2 f, int s) {
    if constexpr (terms(F) == 2) {
        return f.y * float(h.offset(s));
    } else {
        return 0.f;
    }
}

template <int F>
FP_D U quant_w4_pack4_u8(U word_q, float a, float b_minus_wmin, float inv_d) {
    U out = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int code;
        if constexpr (terms(F) == 2) {
            code = int((word_q >> (8 * j)) & 0xffu);
        } else {
            code = int(word_q << (24 - 8 * j)) >> 24;
        }
        const float val = fmaf(a, float(code), b_minus_wmin);
        const int qi = max(0, min(15, __float2int_rn(val * inv_d)));
        out |= U(qi) << (8 * j);
    }
    return out;
}

template <int F, bool IsHi>
FP_D void decode_one_tile_w4(const uint8_t* gp, const char* sh_lut,
                             uint4 (&nib)[4], U& meta_u32,
                             int l, int r, int t) {
    Direct d;
    Header<F> h;
    h.load(d, gp, r, t >> 1);
    const float2 f = Header<F>::factors(d, gp, r);

    uint2 q_arr[8];
    {
        Codes<F> c;
        c.load(d, gp, l);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const U sign = (terms(F) == 2) ? 0u : h.delta(s);
            q_arr[s] = c.step(s, sh_lut, sign);
        }
    }

    float w_min = 1e30f;
    float w_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint2 q = q_arr[s];
        const float a = w4_step_scale<F>(h, f, s, t);
        const float b = w4_step_offset<F>(h, f, s);
        int qmin = (terms(F) == 2) ? 255 : 127;
        int qmax = (terms(F) == 2) ? 0 : -128;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int b0, b1;
            if constexpr (terms(F) == 2) {
                b0 = int((q.x >> (8 * j)) & 0xffu);
                b1 = int((q.y >> (8 * j)) & 0xffu);
            } else {
                b0 = int(q.x << (24 - 8 * j)) >> 24;
                b1 = int(q.y << (24 - 8 * j)) >> 24;
            }
            qmin = min(qmin, min(b0, b1));
            qmax = max(qmax, max(b0, b1));
        }
        const float v0 = fmaf(a, float(qmin), b);
        const float v1 = fmaf(a, float(qmax), b);
        w_min = fminf(w_min, fminf(v0, v1));
        w_max = fmaxf(w_max, fmaxf(v0, v1));
    }
    w_min = fminf(w_min, __shfl_xor_sync(~0u, w_min, 1));
    w_min = fminf(w_min, __shfl_xor_sync(~0u, w_min, 2));
    w_max = fmaxf(w_max, __shfl_xor_sync(~0u, w_max, 1));
    w_max = fmaxf(w_max, __shfl_xor_sync(~0u, w_max, 2));

    const float span = w_max - w_min;
    float d_step = 0.f;
    float w_origin = 0.f;
    float qz = 0.f;
    if (span > 1e-30f && span < 1e38f) {
        if (w_min < 0.f && w_max > 0.f) {
            const int qz_i = max(1, min(14, __float2int_rn((-w_min * 15.f) / span)));
            qz = float(qz_i);
            d_step = float(bf(fmaxf(-w_min / qz, w_max / (15.f - qz))));
            w_origin = -qz * d_step;
        } else {
            d_step = float(bf(span * (1.f / 15.f)));
            qz = (d_step > 1e-30f) ? float(bf(-w_min / d_step)) : 0.f;
            w_origin = -qz * d_step;
        }
    } else if (w_min > -1e38f && w_min < 1e38f && fabsf(w_min) > 1e-30f) {
        d_step = float(bf(fabsf(w_min)));
        if (w_min > 0.f) {
            qz = 0.f;
            w_origin = 0.f;
        } else {
            qz = 1.f;
            w_origin = -d_step;
        }
    }
    const float inv_d = (d_step > 1e-30f) ? __fdividef(1.f, d_step) : 0.f;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int s0 = 2 * u;
        const int s1 = 2 * u + 1;
        const uint2 q0 = q_arr[s0];
        const uint2 q1 = q_arr[s1];
        const float a0 = w4_step_scale<F>(h, f, s0, t);
        const float a1 = w4_step_scale<F>(h, f, s1, t);
        const float bm0 = w4_step_offset<F>(h, f, s0) - w_origin;
        const float bm1 = w4_step_offset<F>(h, f, s1) - w_origin;
        const U p0x = quant_w4_pack4_u8<F>(q0.x, a0, bm0, inv_d);
        const U p0y = quant_w4_pack4_u8<F>(q0.y, a0, bm0, inv_d);
        const U p1x = quant_w4_pack4_u8<F>(q1.x, a1, bm1, inv_d);
        const U p1y = quant_w4_pack4_u8<F>(q1.y, a1, bm1, inv_d);
        if constexpr (IsHi) {
            nib[u].x |= (p0x << 4) ^ 0x80808080u;
            nib[u].y |= (p0y << 4) ^ 0x80808080u;
            nib[u].z |= (p1x << 4) ^ 0x80808080u;
            nib[u].w |= (p1y << 4) ^ 0x80808080u;
        } else {
            nib[u] = {p0x, p0y, p1x, p1y};
        }
    }

    if (d_step > 0.f) {
        if constexpr (IsHi) {
            meta_u32 = pack_meta_bf162(d_step * 0.0625f, 16.f * (qz - 8.f));
        } else {
            meta_u32 = pack_meta_bf162(d_step, qz);
        }
    } else {
        meta_u32 = 0u;
    }
}

template <int F>
__global__ __launch_bounds__(256, 2)
void unpack_w4_part_kernel(const uint8_t* __restrict__ codes,
                           int src_first_pair, int src_pair_count, int blocks,
                           uint4* __restrict__ w_slab, float2* __restrict__ w_meta,
                           int dst_pair_base, bool swiglu_interleave, int swiglu_is_up) {
    static constexpr bool kHasLut = (F != 11) && (table_bytes(F) > 0);
    __shared__ alignas(16) char sh_lut[kHasLut ? table_bytes(F) : 16];
    if constexpr (kHasLut) {
        fill<F>(sh_lut);
        asm volatile("cp.async.commit_group; cp.async.wait_all;" ::: "memory");
        __syncthreads();
    }

    auto* __restrict__ w_meta_u32 = reinterpret_cast<U*>(w_meta);
    const int warp_id = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
    const int l = int(threadIdx.x) & 31;
    const int r = l >> 2;
    const int t = l & 3;
    const int total_jobs = src_pair_count * blocks;
    const int stride = (int(gridDim.x) * int(blockDim.x)) >> 5;
    constexpr int kB = tile_bytes(F);

    for (int job = warp_id; job < total_jobs; job += stride) {
        const int i = job / blocks;
        const int g = job - i * blocks;
        const int p_src = src_first_pair + i;
        const int t0 = 2 * p_src;
        const int t1 = 2 * p_src + 1;
        const int dst_pair = swiglu_interleave ? (2 * i + swiglu_is_up) : (dst_pair_base + i);
        const size_t dst_job = size_t(dst_pair) * size_t(blocks) + size_t(g);

        const uint8_t* gp0 = codes +
            (size_t(t0 >> 1) * size_t(blocks) * 2 + size_t(t0 & 1) + size_t(g) * 2) * size_t(kB);
        const uint8_t* gp1 = codes +
            (size_t(t1 >> 1) * size_t(blocks) * 2 + size_t(t1 & 1) + size_t(g) * 2) * size_t(kB);

        uint4 nib[4];
        U m0, m1;
        decode_one_tile_w4<F, false>(gp0, sh_lut, nib, m0, l, r, t);
        if (t == 0) {
            w_meta_u32[dst_job * 16 + r] = m0;
        }
        decode_one_tile_w4<F, true>(gp1, sh_lut, nib, m1, l, r, t);
        if (t == 0) {
            w_meta_u32[dst_job * 16 + 8 + r] = m1;
        }

        uint4* dst = w_slab + dst_job * 128 + l;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            dst[u * 32] = nib[u];
        }
    }
}

template <class Fn>
bool dispatch_w4_type(int type, Fn&& fn) {
#define FP_W4_BLOCK(id) \
    case id:            \
        fn(std::integral_constant<int, id>{}); \
        return true
    switch (type) {
        FP_W4_BLOCK(10);
        FP_W4_BLOCK(11);
        FP_W4_BLOCK(12);
        FP_W4_BLOCK(13);
        FP_W4_BLOCK(16);
        FP_W4_BLOCK(17);
        FP_W4_BLOCK(18);
        FP_W4_BLOCK(19);
        FP_W4_BLOCK(21);
        FP_W4_BLOCK(22);
        FP_W4_BLOCK(23);
        FP_W4_BLOCK(29);
        FP_W4_BLOCK(42);
    }
#undef FP_W4_BLOCK
    return false;
}

template <int F>
FP_D void unpack_one_tile_block(const uint8_t* gp, const char* sh_lut,
                                uint4* dst_slab, float2* dst_meta,
                                int l, int r, int t) {
    Direct d;
    Codes<F> c;
    Header<F> h;
    c.load(d, gp, l);
    h.load(d, gp, r, t >> 1);
    const float2 f = Header<F>::factors(d, gp, r);
    const BlockQuantMeta qm = compute_block_meta<F>(h, f, t);
    if (t == 0) {
        dst_meta[r] = {qm.scale, qm.mid};
    }
    if constexpr (terms(F) == 2) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int s0 = 2 * u;
            const int s1 = 2 * u + 1;
            const uint2 q0 = c.step(s0, sh_lut, 0u);
            const uint2 q1 = c.step(s1, sh_lut, 0u);
            const int sc0 = __float2int_rn((f.x * float(h.weight(s0, t >> 1))) * qm.inv_fp);
            const int bi0 = __float2int_rn((f.y * float(h.offset(s0)) - qm.mid) * qm.inv_fp) + 16448;
            const int sc1 = __float2int_rn((f.x * float(h.weight(s1, t >> 1))) * qm.inv_fp);
            const int bi1 = __float2int_rn((f.y * float(h.offset(s1)) - qm.mid) * qm.inv_fp) + 16448;
            const uint2 p0 = simd_affine_pack_u8x8<F>(q0, sc0, bi0);
            const uint2 p1 = simd_affine_pack_u8x8<F>(q1, sc1, bi1);
            dst_slab[u * 32] = {p0.x, p0.y, p1.x, p1.y};
        }
    } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int s0 = 2 * u;
            const int s1 = 2 * u + 1;
            const uint2 q0 = c.step(s0, sh_lut, h.delta(s0));
            const uint2 q1 = c.step(s1, sh_lut, h.delta(s1));
            const float a0 = (kind(F) == Kind::floats) ? h.factor(s0) : (f.x * float(h.weight(s0, t >> 1)));
            const float a1 = (kind(F) == Kind::floats) ? h.factor(s1) : (f.x * float(h.weight(s1, t >> 1)));
            const int m0 = __float2int_rn(a0 * qm.inv_fp);
            const int m1 = __float2int_rn(a1 * qm.inv_fp);
            const uint2 p0 = simd_scale_pack_s8x8<F>(q0, m0);
            const uint2 p1 = simd_scale_pack_s8x8<F>(q1, m1);
            dst_slab[u * 32] = {p0.x, p0.y, p1.x, p1.y};
        }
    }
}

template <int F>
__global__ __launch_bounds__(256, (table_bytes(F) <= 4352) ? 6 : 4)
void unpack_part_kernel(const uint8_t* __restrict__ codes,
                        int src_first_tile, int src_tile_count, int blocks,
                        uint4* __restrict__ w_slab, float2* __restrict__ w_meta,
                        int dst_slot_base, bool swiglu_interleave, int swiglu_is_up) {
    static constexpr bool kHasLut = (F != 11) && (table_bytes(F) > 0);
    __shared__ alignas(16) char sh_lut[kHasLut ? table_bytes(F) : 16];
    if constexpr (kHasLut) {
        fill<F>(sh_lut);
        asm volatile("cp.async.commit_group; cp.async.wait_all;" ::: "memory");
        __syncthreads();
    }

    const int warp_id = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
    const int l = int(threadIdx.x) & 31;
    const int r = l >> 2;
    const int t = l & 3;
    const int total_jobs = src_tile_count * blocks;
    const int stride = (int(gridDim.x) * int(blockDim.x)) >> 5;
    constexpr int kB = tile_bytes(F);

    for (int job = warp_id; job < total_jobs; job += stride) {
        const int i = job / blocks;
        const int g = job - i * blocks;
        const int src_tile = src_first_tile + i;
        const int dst_slot = swiglu_interleave
            ? (((i >> 1) * 4) + (swiglu_is_up ? 2 : 0) + (i & 1))
            : (dst_slot_base + i);
        const size_t dst_job = size_t(dst_slot) * size_t(blocks) + size_t(g);
        const uint8_t* gp = codes +
            (size_t(src_tile >> 1) * size_t(blocks) * 2 + size_t(src_tile & 1) + size_t(g) * 2) * size_t(kB);
        unpack_one_tile_block<F>(gp, sh_lut, w_slab + dst_job * 128 + l, w_meta + dst_job * 8, l, r, t);
    }
}

template <int F>
__global__ __launch_bounds__(256, (table_bytes(F) <= 4352) ? 6 : 4)
void unpack_pair_kernel(const uint8_t* __restrict__ codes0,
                        const uint8_t* __restrict__ codes1,
                        int src_first_tile, int interleaved_tiles, int blocks,
                        uint4* __restrict__ w_slab, float2* __restrict__ w_meta) {
    static constexpr bool kHasLut = (F != 11) && (table_bytes(F) > 0);
    __shared__ alignas(16) char sh_lut[kHasLut ? table_bytes(F) : 16];
    if constexpr (kHasLut) {
        fill<F>(sh_lut);
        asm volatile("cp.async.commit_group; cp.async.wait_all;" ::: "memory");
        __syncthreads();
    }

    const int warp_id = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
    const int l = int(threadIdx.x) & 31;
    const int r = l >> 2;
    const int t = l & 3;
    const int total_jobs = interleaved_tiles * blocks;
    const int stride = (int(gridDim.x) * int(blockDim.x)) >> 5;
    constexpr int kB = tile_bytes(F);

    for (int job = warp_id; job < total_jobs; job += stride) {
        const int slot = job / blocks;
        const int g = job - slot * blocks;
        const bool is_up = (slot & 2) != 0;
        const uint8_t* codes = is_up ? codes1 : codes0;
        const int src_tile = src_first_tile + ((slot >> 2) * 2) + (slot & 1);
        const uint8_t* gp = codes +
            (size_t(src_tile >> 1) * size_t(blocks) * 2 + size_t(src_tile & 1) + size_t(g) * 2) * size_t(kB);
        unpack_one_tile_block<F>(gp, sh_lut, w_slab + size_t(job) * 128 + l, w_meta + size_t(job) * 8, l, r, t);
    }
}

struct FastMbarOutPart {
    int first_tile;
    bf* out;
    float* wide;
    int ld;
    bool sum_pair;
};

template <int F>
__global__ __launch_bounds__(256, 4)
void unpack_w8_sum_pair_kernel(const uint8_t* __restrict__ codes,
                               int src_first_tile, int src_tile_count, int blocks,
                               uint4* __restrict__ w_slab, float2* __restrict__ w_meta,
                               int dst_pair_base) {
    static_assert(F == 8 || F == 14, "sum_pair requires symmetric Q8_0 or Q6_K");
    auto* __restrict__ w_meta_u32 = reinterpret_cast<U*>(w_meta);
    const int warp_id = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
    const int l = int(threadIdx.x) & 31;
    const int r = l >> 2;
    const int t = l & 3;
    const int total_jobs = src_tile_count * blocks;
    const int stride = (int(gridDim.x) * int(blockDim.x)) >> 5;
    constexpr int kB = tile_bytes(F);

    for (int job = warp_id; job < total_jobs; job += stride) {
        const int i = job / blocks;
        const int g = job - i * blocks;
        const int src_tile = src_first_tile + i;
        const int dst_pair = dst_pair_base + i;
        const size_t dst_job = size_t(dst_pair) * size_t(blocks) + size_t(g);
        const uint8_t* gp = codes +
            (size_t(src_tile >> 1) * size_t(blocks) * 2 + size_t(src_tile & 1) + size_t(g) * 2) * size_t(kB);

        Direct d;
        Codes<F> c;
        Header<F> h;
        c.load(d, gp, l);
        h.load(d, gp, r, t >> 1);
        const float2 f = Header<F>::factors(d, gp, r);
        const BlockQuantMeta qm = compute_block_meta<F>(h, f, t);
        const float d_bf = float(bf(qm.scale));
        if (t == 0) {
            const U m_u32 = (d_bf > 0.f) ? pack_meta_bf162(d_bf, 0.f) : 0u;
            w_meta_u32[dst_job * 16 + r] = m_u32;
            w_meta_u32[dst_job * 16 + 8 + r] = m_u32;
        }
        uint4* dst = w_slab + dst_job * 128 + l;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int s0 = 2 * u;
            const int s1 = 2 * u + 1;
            const uint2 q0 = c.step(s0, nullptr, h.delta(s0));
            const uint2 q1 = c.step(s1, nullptr, h.delta(s1));
            const float a0 = (kind(F) == Kind::floats) ? h.factor(s0) : (f.x * float(h.weight(s0, t >> 1)));
            const float a1 = (kind(F) == Kind::floats) ? h.factor(s1) : (f.x * float(h.weight(s1, t >> 1)));
            const int m0 = __float2int_rn(a0 * qm.inv_fp);
            const int m1 = __float2int_rn(a1 * qm.inv_fp);
            const uint2 p0 = simd_scale_pack_s8x8<F>(q0, m0);
            const uint2 p1 = simd_scale_pack_s8x8<F>(q1, m1);
            dst[u * 32] = {p0.x, p0.y, p1.x, p1.y};
        }
    }
}

struct FastMbarOutSpec {
    FastMbarOutPart part[4];
    int count;
};

struct FastMbarPlan {
    int grid;
    int full;
    int parts;
    int total;
    int num_m;
    int num_n;
    int rgrp;
};

int choose_mbar_rgrp(int /*slab_tiles*/, int blocks, int /*m*/) {
    // For large-K `down` (blocks >= 52), hold 1 weight N-tile across all M-tiles so the 2.5 MB weight tile stays in L2.
    if (blocks >= 52) return 1;
    return 1;
}

FastMbarPlan make_mbar_plan(int m, int n_tiles, int blocks, int grid, int rgrp, size_t max_part_bytes) {
    const int num_m = (m + 127) / 128;
    const int num_n = (n_tiles + 15) / 16;
    const int units = num_m * num_n;
    const int rem = units % grid;
    const int eff_rgrp = std::max(1, std::min(rgrp, num_n));
    FastMbarPlan p{grid, units - rem, 1, units, num_m, num_n, eff_rgrp};
    if (rem > 0) {
        constexpr size_t kPartUnitBytes = 256 * 16 * sizeof(float4);
        double best = 1e30;
        for (int q = 1; q <= std::min(16, blocks); ++q) {
            if (q > 1 && size_t(rem) * size_t(q) * kPartUnitBytes > max_part_bytes) break;
            const int rounds = (rem * q + grid - 1) / grid;
            const double cost = double(rounds) * (double(blocks) / double(q) + (q > 1 ? 5.0 : 0.0));
            if (cost < 0.99 * best) {
                best = cost;
                p.parts = q;
            }
        }
        p.total = p.full + rem * p.parts;
    }
    return p;
}

template <bool HasAsym>
struct FastMbarShared {
    static constexpr int S = 5;
    alignas(16) uint4 sh_a[S][8][2][32];
    alignas(16) uint4 sh_w[S][16][32];
    alignas(16) float2 sh_w_meta[8][16][8];
    alignas(16) float sh_a_asc[8][8][16];
    alignas(16) float sh_a_asum[HasAsym ? 8 : 1][HasAsym ? 8 : 1][16];
    alignas(16) uint64_t mbar_full[S];
    alignas(16) uint64_t mbar_empty[S];
    int s_u;
    int s_next_u;
    int s_last;
};

struct MbarUnitDesc {
    int u_id, unit, piece, gb, ge, NK, cta_m, cta_n, base_panel, base_tile, npanel, ntile;
    bool whole, valid;
};

FP_D MbarUnitDesc decode_mbar_unit(int u_id, const FastMbarPlan& pl, int m, int n_tiles, int blocks) {
    MbarUnitDesc d{};
    d.u_id = u_id;
    d.valid = (u_id < pl.total);
    if (!d.valid) return d;
    d.whole = (u_id < pl.full) || (pl.parts == 1);
    d.piece = d.whole ? 0 : ((u_id - pl.full) % pl.parts);
    d.unit = d.whole ? u_id : (pl.full + (u_id - pl.full) / pl.parts);
    d.gb = d.whole ? 0 : ((d.piece * blocks) / pl.parts);
    d.ge = d.whole ? blocks : (((d.piece + 1) * blocks) / pl.parts);
    d.NK = (d.ge - d.gb) * 4;

    const int grp = d.unit / (pl.rgrp * pl.num_m);
    const int gsz = min(pl.rgrp, pl.num_n - grp * pl.rgrp);
    const int ix = d.unit - grp * pl.rgrp * pl.num_m;
    d.cta_n = grp * pl.rgrp + (ix % gsz);
    d.cta_m = ix / gsz;
    d.base_panel = d.cta_m * 8;
    d.base_tile = d.cta_n * 16;
    d.ntile = min(16, n_tiles - d.base_tile);
    d.npanel = min(8, ((m + 15) >> 4) - d.base_panel);
    return d;
}

template <bool FusedSwiglu, bool HasAsym>
__global__ __launch_bounds__(256, 1) void fast_gemm_mbar_m128n128(
    FastPanel panel,
    const uint4* __restrict__ w_slab, const float2* __restrict__ w_meta,
    FastMbarOutSpec out_spec, bf* __restrict__ swiglu_out, int swiglu_ld, int swiglu_col_base,
    int slab_first_tile, int m, int n_tiles, int blocks, bool single_silu,
    FastMbarPlan pl, U* __restrict__ ctr, float4* __restrict__ part_ws) {
    using Shared = FastMbarShared<HasAsym>;
    extern __shared__ __align__(128) char smem_raw[];
    auto& sh = *reinterpret_cast<Shared*>(smem_raw);
    constexpr int S = Shared::S;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int l = tid & 31;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;

    const U b_full0 = smem_u32(&sh.mbar_full[0]);
    const U b_empty0 = smem_u32(&sh.mbar_empty[0]);
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            asm volatile("mbarrier.init.shared.b64 [%0], 256;" :: "r"(b_full0 + i * 8) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], 256;" :: "r"(b_empty0 + i * 8) : "memory");
        }
        sh.s_u = int(atomicInc(ctr, U(pl.total + pl.grid - 1)));
    }
    auto wait_bar = [](U bar, U parity) {
        U ok;
        do {
            asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                         : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
        } while (!ok);
    };
    __syncthreads();

    int ii = 0, is = 0, ci = 0, cs = 0;
    int g_meta_prod = 0, g_meta_cons = 0;

    MbarUnitDesc cur = decode_mbar_unit(sh.s_u, pl, m, n_tiles, blocks);
    if (!cur.valid) return;

    bool aok = false, wok0 = false, wok1 = false;
    const uint4* ag0 = nullptr;
    const uint4* wg0 = nullptr;
    const uint4* wg1 = nullptr;

    auto bind_loader = [&](const MbarUnitDesc& d) {
        aok = warp < d.npanel;
        ag0 = panel.a + (size_t(d.base_panel + (aok ? warp : 0)) * size_t(blocks) + size_t(d.gb)) * 256 + l;
        wok0 = (warp * 2) < d.ntile;
        wok1 = (warp * 2 + 1) < d.ntile;
        wg0 = w_slab + (size_t(d.base_tile + (wok0 ? warp * 2 : 0)) * size_t(blocks) + size_t(d.gb)) * 128 + l;
        wg1 = w_slab + (size_t(d.base_tile + (wok1 ? warp * 2 + 1 : 0)) * size_t(blocks) + size_t(d.gb)) * 128 + l;
    };

    auto load_records = [&](const MbarUnitDesc& d, int gr, int rb) {
        if (tid < 32) {
            const int mp = tid >> 2;
            const int mc = (tid & 3) * 4;
            const bool ok = mp < d.npanel;
            cp16_cg_pred(smem_u32(&sh.sh_a_asc[rb][mp][mc]),
                         panel.scale + (size_t(d.base_panel + (ok ? mp : 0)) * size_t(blocks) + size_t(gr)) * 16 + mc,
                         ok);
        } else if (tid < 96) {
            const int t2 = tid - 32;
            const int ms = t2 >> 2;
            const int mc = (t2 & 3) * 2;
            const bool ok = ms < d.ntile;
            cp16_cg_pred(smem_u32(&sh.sh_w_meta[rb][ms][mc]),
                         w_meta + (size_t(d.base_tile + (ok ? ms : 0)) * size_t(blocks) + size_t(gr)) * 8 + mc,
                         ok);
        } else if constexpr (HasAsym) {
            if (tid < 128) {
                const int t3 = tid - 96;
                const int mp = t3 >> 2;
                const int mc = (t3 & 3) * 4;
                const bool ok = mp < d.npanel;
                cp16_cg_pred(smem_u32(&sh.sh_a_asum[rb][mp][mc]),
                             panel.asum + (size_t(d.base_panel + (ok ? mp : 0)) * size_t(blocks) + size_t(gr)) * 16 + mc,
                             ok);
            }
        }
    };

    auto issue_step = [&](const MbarUnitDesc& d, int k) {
        if (is) wait_bar(b_empty0 + ii * 8, U((is - 1) & 1));
        cp16_cg_pred(smem_u32(&sh.sh_a[ii][warp][0][l]), ag0,      aok);
        cp16_cg_pred(smem_u32(&sh.sh_a[ii][warp][1][l]), ag0 + 32, aok);
        ag0 += 64;
        cp16_cg_pred(smem_u32(&sh.sh_w[ii][warp * 2][l]),     wg0, wok0);
        cp16_cg_pred(smem_u32(&sh.sh_w[ii][warp * 2 + 1][l]), wg1, wok1);
        wg0 += 32;
        wg1 += 32;
        if ((k & 3) == 0) {
            load_records(d, d.gb + (k >> 2), g_meta_prod & 7);
            ++g_meta_prod;
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(b_full0 + ii * 8) : "memory");
        if (++ii == S) { ii = 0; ++is; }
    };

    bind_loader(cur);
    #pragma unroll 1
    for (int k = 0; k < S - 1 && k < cur.NK; ++k) {
        issue_step(cur, k);
    }

    for (;;) {
        __syncthreads();
        if (tid == 0) {
            sh.s_next_u = int(atomicInc(ctr, U(pl.total + pl.grid - 1)));
        }
        __syncthreads();
        const MbarUnitDesc nxt = decode_mbar_unit(sh.s_next_u, pl, m, n_tiles, blocks);
        int nxt_issued = 0;
        bool switched_to_nxt = false;

        float acc[4][4][4] = {};
        #pragma unroll 1
        for (int gr = cur.gb; gr < cur.ge; ++gr) {
            int total[4][4][4];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int k = (gr - cur.gb) * 4 + h;
                wait_bar(b_full0 + ci * 8, U(cs & 1));

                uint4 wp[4], va0[4], va1[4];
                #pragma unroll
                for (int y = 0; y < 4; ++y) wp[y] = sh.sh_w[ci][warp_n * 4 + y][l];
                #pragma unroll
                for (int x = 0; x < 4; ++x) va0[x] = sh.sh_a[ci][warp_m * 4 + x][0][l];
                #pragma unroll
                for (int x = 0; x < 4; ++x) va1[x] = sh.sh_a[ci][warp_m * 4 + x][1][l];

                #pragma unroll
                for (int x = 0; x < 4; ++x) {
                    #pragma unroll
                    for (int y = 0; y < 4; ++y) {
                        if (h == 0) mma8_magic(total[x][y], va0[x], {wp[y].x, wp[y].y});
                        else        mma8_acc  (total[x][y], va0[x], {wp[y].x, wp[y].y});
                    }
                }

                #pragma unroll
                for (int x = 0; x < 4; ++x) {
                    #pragma unroll
                    for (int y = 0; y < 4; ++y) {
                        mma8_acc(total[x][y], va1[x], {wp[y].z, wp[y].w});
                    }
                }

                __syncwarp();
                {
                    unsigned long long z;
                    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(z) : "r"(b_empty0 + ci * 8) : "memory");
                    (void)z;
                }
                if (++ci == S) { ci = 0; ++cs; }

                const int prod_k = k + S - 1;
                if (prod_k < cur.NK) {
                    issue_step(cur, prod_k);
                } else if (nxt.valid && nxt_issued < S - 1 && nxt_issued < nxt.NK) {
                    if (!switched_to_nxt) {
                        bind_loader(nxt);
                        switched_to_nxt = true;
                    }
                    issue_step(nxt, nxt_issued++);
                }
            }

            const int rb = g_meta_cons & 7;
            ++g_meta_cons;
            const int r = l >> 2;
            const int t = l & 3;
            if constexpr (!HasAsym) {
                #pragma unroll
                for (int x = 0; x < 4; ++x) {
                    const float asc0 = sh.sh_a_asc[rb][warp_m * 4 + x][r];
                    const float asc1 = sh.sh_a_asc[rb][warp_m * 4 + x][r + 8];
                    #pragma unroll
                    for (int y = 0; y < 4; ++y) {
                        const float wsc0 = sh.sh_w_meta[rb][warp_n * 4 + y][2 * t].x;
                        const float wsc1 = sh.sh_w_meta[rb][warp_n * 4 + y][2 * t + 1].x;
                        acc[x][y][0] = fmaf(magic_to_f32(total[x][y][0]), asc0 * wsc0, acc[x][y][0]);
                        acc[x][y][1] = fmaf(magic_to_f32(total[x][y][1]), asc0 * wsc1, acc[x][y][1]);
                        acc[x][y][2] = fmaf(magic_to_f32(total[x][y][2]), asc1 * wsc0, acc[x][y][2]);
                        acc[x][y][3] = fmaf(magic_to_f32(total[x][y][3]), asc1 * wsc1, acc[x][y][3]);
                    }
                }
            } else {
                #pragma unroll
                for (int x = 0; x < 4; ++x) {
                    const float asc0 = sh.sh_a_asc[rb][warp_m * 4 + x][r];
                    const float asc1 = sh.sh_a_asc[rb][warp_m * 4 + x][r + 8];
                    const float asm0 = sh.sh_a_asum[rb][warp_m * 4 + x][r];
                    const float asm1 = sh.sh_a_asum[rb][warp_m * 4 + x][r + 8];
                    #pragma unroll
                    for (int y = 0; y < 4; ++y) {
                        const float2 wm0 = sh.sh_w_meta[rb][warp_n * 4 + y][2 * t];
                        const float2 wm1 = sh.sh_w_meta[rb][warp_n * 4 + y][2 * t + 1];
                        acc[x][y][0] = fmaf(asc0, fmaf(magic_to_f32(total[x][y][0]), wm0.x, asm0 * wm0.y), acc[x][y][0]);
                        acc[x][y][1] = fmaf(asc0, fmaf(magic_to_f32(total[x][y][1]), wm1.x, asm0 * wm1.y), acc[x][y][1]);
                        acc[x][y][2] = fmaf(asc1, fmaf(magic_to_f32(total[x][y][2]), wm0.x, asm1 * wm0.y), acc[x][y][2]);
                        acc[x][y][3] = fmaf(asc1, fmaf(magic_to_f32(total[x][y][3]), wm1.x, asm1 * wm1.y), acc[x][y][3]);
                    }
                }
            }
        }

        bool emit = true;
        if (!cur.whole && pl.parts > 1) {
            const int j = cur.unit - pl.full;
            float4* dst = part_ws + (size_t(j * pl.parts + cur.piece) * 256 + size_t(tid)) * 16;
            #pragma unroll
            for (int x = 0; x < 4; ++x) {
                #pragma unroll
                for (int y = 0; y < 4; ++y) {
                    dst[x * 4 + y] = {acc[x][y][0], acc[x][y][1], acc[x][y][2], acc[x][y][3]};
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                sh.s_last = int(atomicInc(ctr + 1 + j, U(pl.parts - 1)));
                __threadfence();
            }
            __syncthreads();
            emit = (sh.s_last == pl.parts - 1);
            if (emit) {
                #pragma unroll
                for (int x = 0; x < 4; ++x) {
                    #pragma unroll
                    for (int y = 0; y < 4; ++y) {
                        acc[x][y][0] = 0.f;
                        acc[x][y][1] = 0.f;
                        acc[x][y][2] = 0.f;
                        acc[x][y][3] = 0.f;
                    }
                }
                for (int q = 0; q < pl.parts; ++q) {
                    const float4* src = part_ws + (size_t(j * pl.parts + q) * 256 + size_t(tid)) * 16;
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        #pragma unroll
                        for (int y = 0; y < 4; ++y) {
                            const float4 v = __ldcg(src + x * 4 + y);
                            acc[x][y][0] += v.x;
                            acc[x][y][1] += v.y;
                            acc[x][y][2] += v.z;
                            acc[x][y][3] += v.w;
                        }
                    }
                }
            }
        }

        if (emit) {
            const int r = l >> 2;
            const int t = l & 3;
            if constexpr (FusedSwiglu) {
                #pragma unroll
                for (int x = 0; x < 4; ++x) {
                    #pragma unroll
                    for (int y = 0; y < 2; ++y) {
                        const int slot_g = cur.base_tile + warp_n * 4 + y;
                        if (slot_g + 2 < n_tiles) {
                            const int out_tile = (cur.base_tile >> 1) + warp_n * 2 + y;
                            const int col = swiglu_col_base + out_tile * 8 + 2 * t;
                            #pragma unroll
                            for (int zh = 0; zh < 2; ++zh) {
                                const int row = cur.cta_m * 128 + warp_m * 64 + x * 16 + r + 8 * zh;
                                if (row < m) {
                                    const float gv0 = acc[x][y][zh * 2];
                                    const float gv1 = acc[x][y][zh * 2 + 1];
                                    const float uv0 = acc[x][y + 2][zh * 2];
                                    const float uv1 = acc[x][y + 2][zh * 2 + 1];
                                    float s0 = gv0 * __fdividef(1.f, 1.f + __expf(-gv0));
                                    float s1 = gv1 * __fdividef(1.f, 1.f + __expf(-gv1));
                                    if (!single_silu) {
                                        s0 = float(bf(s0));
                                        s1 = float(bf(s1));
                                    }
                                    *reinterpret_cast<__nv_bfloat162*>(swiglu_out + size_t(row) * size_t(swiglu_ld) + col) =
                                        __floats2bfloat162_rn(s0 * uv0, s1 * uv1);
                                }
                            }
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int y = 0; y < 4; ++y) {
                    const int slot = cur.base_tile + warp_n * 4 + y;
                    if (slot < n_tiles) {
                        int local_tile = slab_first_tile + slot;
                        int p_idx = 0;
                        while (p_idx + 1 < out_spec.count && local_tile >= out_spec.part[p_idx + 1].first_tile) {
                            ++p_idx;
                        }
                        local_tile -= out_spec.part[p_idx].first_tile;
                        const auto& wp_out = out_spec.part[p_idx];
                        const int col = local_tile * 8 + 2 * t;
                        #pragma unroll
                        for (int x = 0; x < 4; ++x) {
                            #pragma unroll
                            for (int zh = 0; zh < 2; ++zh) {
                                const int row = cur.cta_m * 128 + warp_m * 64 + x * 16 + r + 8 * zh;
                                if (row < m) {
                                    const float v0 = acc[x][y][zh * 2];
                                    const float v1 = acc[x][y][zh * 2 + 1];
                                    if (wp_out.wide) {
                                        wp_out.wide[size_t(row) * size_t(wp_out.ld) + col]     = v0;
                                        wp_out.wide[size_t(row) * size_t(wp_out.ld) + col + 1] = v1;
                                    } else {
                                        *reinterpret_cast<__nv_bfloat162*>(wp_out.out + size_t(row) * size_t(wp_out.ld) + col) =
                                            __floats2bfloat162_rn(v0, v1);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (!nxt.valid) break;
        if (!switched_to_nxt) bind_loader(nxt);
        while (nxt_issued < S - 1 && nxt_issued < nxt.NK) {
            issue_step(nxt, nxt_issued++);
        }
        cur = nxt;
    }
}

struct FastW4Plan {
    int grid;
    int full;
    int parts;
    int total;
    int num_m;
    int num_n;
    int stay_m;
    bool hold_m;
};

FastW4Plan make_w4_plan(int m, int n_pairs, int blocks, int grid, size_t max_part_bytes) {
    const int num_m = (m + 127) / 128;
    const int num_n = (n_pairs + 7) / 8;
    const int units = num_m * num_n;
    const int rem = units % grid;
    // Keep ~4.4 MB of M128 activation panels resident in SM86's 6 MB L2 cache
    // (stay_m = 8 for K = 4096 -> 2 passes, stay_m = 4 for K = 6656 -> 4 balanced passes);
    // for large-K `down` (K = 19968), stream all M tiles past each weight tile.
    constexpr size_t kStayBytes = 4400000;
    const size_t tile_m_bytes = size_t(std::max(1, blocks)) * 8 * (4096 + 128);
    const int fit_m = int(kStayBytes / tile_m_bytes);
    const bool hold_m = (fit_m >= 3);
    int eff_stay = 1;
    if (hold_m) {
        const int capped = std::max(1, std::min(fit_m, num_m));
        const int passes = (num_m + capped - 1) / capped;
        eff_stay = std::max(1, (num_m + passes - 1) / passes);
    }
    FastW4Plan p{grid, units - rem, 1, units, num_m, num_n, eff_stay, hold_m};
    if (rem > 0) {
        constexpr size_t kPartUnitBytes = 256 * 16 * sizeof(float4);
        double best = 1e30;
        for (int q = 1; q <= std::min(16, blocks); ++q) {
            if (q > 1 && size_t(rem) * size_t(q) * kPartUnitBytes > max_part_bytes) break;
            const int rounds = (rem * q + grid - 1) / grid;
            const double cost = double(rounds) * (double(blocks) / double(q) + (q > 1 ? 5.0 : 0.0));
            if (cost < 0.99 * best) {
                best = cost;
                p.parts = q;
            }
        }
        p.total = p.full + rem * p.parts;
    }
    return p;
}

struct FastW4MetaSlot {
    alignas(16) U w_meta[8][16];      // 512 B (warp 0)
    alignas(16) float a_asc[8][16];   // 512 B (warp 1)
    alignas(16) float a_sum[8][16];   // 512 B (warp 2)
    alignas(16) uint4 junk[5][32];    // 2560 B (warps 3..7 disjoint zero-byte cp.async sinks; total slot = 4096 B)
};

struct FastW4Shared {
    static constexpr int H = 3; // 3 half-groups of 2 steps (K=128) = 6 K=64 steps (72 KB + 8 KB meta = 80 KB)
    alignas(16) uint4 sh_a[H][2][8][2][32];
    alignas(16) uint4 sh_w[H][2][8][32];
    alignas(16) FastW4MetaSlot meta[4];
    int s_u;
    int s_next_u;
    int s_last;
};

struct W4UnitDesc {
    int u_id, unit, piece, gb, ge, NH, cta_m, cta_n, base_panel, base_pair, npanel, npair;
    bool whole, valid;
};

FP_D W4UnitDesc decode_w4_unit(int u_id, const FastW4Plan& pl, int m, int n_pairs, int blocks) {
    W4UnitDesc d{};
    d.u_id = u_id;
    d.valid = (u_id < pl.total);
    if (!d.valid) return d;
    d.whole = (u_id < pl.full) || (pl.parts == 1);
    d.piece = d.whole ? 0 : ((u_id - pl.full) % pl.parts);
    d.unit = d.whole ? u_id : (pl.full + (u_id - pl.full) / pl.parts);
    d.gb = d.whole ? 0 : ((d.piece * blocks) / pl.parts);
    d.ge = d.whole ? blocks : (((d.piece + 1) * blocks) / pl.parts);
    d.NH = (d.ge - d.gb) * 2;
    if (pl.hold_m) {
        const int grp = d.unit / (pl.stay_m * pl.num_n);
        const int gsz = min(pl.stay_m, pl.num_m - grp * pl.stay_m);
        const int ix = d.unit - grp * pl.stay_m * pl.num_n;
        d.cta_m = grp * pl.stay_m + (ix % gsz);
        d.cta_n = ix / gsz;
    } else {
        d.cta_n = d.unit / pl.num_m;
        d.cta_m = d.unit - d.cta_n * pl.num_m;
    }
    d.base_panel = d.cta_m * 8;
    d.base_pair = d.cta_n * 8;
    d.npair = min(8, n_pairs - d.base_pair);
    d.npanel = min(8, ((m + 15) >> 4) - d.base_panel);
    return d;
}

// Fused L2-hot epilogue quantizer for gate_up -> down_panel:
// Executed by the 4th (last) CTA completing a (cta_m=128 rows, g_down=256 cols)
// SwiGLU block while all 64 KB of BF16 outputs sit hot in L2 cache.
FP_D void quantize_swiglu_tile_to_down_panel(const bf* __restrict__ swiglu_out,
                                             int swiglu_ld, int m,
                                             int cta_m, int g_down,
                                             FastPanel down_panel, int down_blocks) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int l = tid & 31;
    const int s = l >> 2;
    const int t = l & 3;
    const int panel_id = cta_m * 8 + warp;
    const int col = g_down * 256 + 8 * l;
    const size_t at = size_t(panel_id) * size_t(down_blocks) + size_t(g_down);

    #pragma unroll 1
    for (int r0 = 0; r0 < 8; ++r0) {
        const int row0 = panel_id * 16 + r0;
        const int row1 = row0 + 8;
        const uint4 v0 = (row0 < m)
            ? __ldcg(reinterpret_cast<const uint4*>(swiglu_out + size_t(row0) * size_t(swiglu_ld) + col))
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 v1 = (row1 < m)
            ? __ldcg(reinterpret_cast<const uint4*>(swiglu_out + size_t(row1) * size_t(swiglu_ld) + col))
            : make_uint4(0u, 0u, 0u, 0u);

        float pk0 = 0.f, pk1 = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            pk0 = fmaxf(pk0, fabsf(bf_at(v0, k)));
            pk1 = fmaxf(pk1, fabsf(bf_at(v1, k)));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            pk0 = fmaxf(pk0, __shfl_xor_sync(~0u, pk0, d));
            pk1 = fmaxf(pk1, __shfl_xor_sync(~0u, pk1, d));
        }
        const float sc0  = (pk0 > 0.f) ? (pk0 * (1.f / 127.f)) : 0.f;
        const float inv0 = (pk0 > 0.f) ? __fdividef(127.f, pk0) : 0.f;
        const float sc1  = (pk1 > 0.f) ? (pk1 * (1.f / 127.f)) : 0.f;
        const float inv1 = (pk1 > 0.f) ? __fdividef(127.f, pk1) : 0.f;

        uint2 q0 = {0u, 0u};
        uint2 q1 = {0u, 0u};
        if (pk0 > 0.f) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                q0.x |= (U(__float2int_rn(bf_at(v0, k) * inv0)) & 255u) << (8 * k);
                q0.y |= (U(__float2int_rn(bf_at(v0, k + 4) * inv0)) & 255u) << (8 * k);
            }
        }
        if (pk1 > 0.f) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                q1.x |= (U(__float2int_rn(bf_at(v1, k) * inv1)) & 255u) << (8 * k);
                q1.y |= (U(__float2int_rn(bf_at(v1, k + 4) * inv1)) & 255u) << (8 * k);
            }
        }
        int sum0 = dot4(q0.y, 0x01010101u, dot4(q0.x, 0x01010101u, 0));
        int sum1 = dot4(q1.y, 0x01010101u, dot4(q1.x, 0x01010101u, 0));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            sum0 += __shfl_xor_sync(~0u, sum0, d);
            sum1 += __shfl_xor_sync(~0u, sum1, d);
        }

        st_cs_v4(&down_panel.a[at * 256 + s * 32 + r0 * 4 + t], {q0.x, q1.x, q0.y, q1.y});
        if (l == 0) {
            down_panel.scale[at * 16 + r0]     = sc0;
            down_panel.scale[at * 16 + r0 + 8] = sc1;
            down_panel.asum[at * 16 + r0]      = float(sum0);
            down_panel.asum[at * 16 + r0 + 8]  = float(sum1);
        }
    }
}

struct FastDownFuse {
    FastPanel panel{};
    int blocks = 0;
};

template <bool FusedSwiglu, bool PerRowScale>
__global__ __launch_bounds__(256, 1) void fast_gemm_w4a8_m128n128(
    FastPanel panel,
    const uint4* __restrict__ w_slab, const float2* __restrict__ w_meta,
    FastMbarOutSpec out_spec, bf* __restrict__ swiglu_out, int swiglu_ld, int swiglu_col_base,
    int slab_first_pair, int m, int n_pairs, int blocks, bool single_silu,
    FastW4Plan pl, U* __restrict__ ctr, float4* __restrict__ part_ws,
    FastDownFuse down_fuse) {
    extern __shared__ __align__(128) char smem_raw[];
    auto& sh = *reinterpret_cast<FastW4Shared*>(smem_raw);
    const auto* __restrict__ w_meta_u32 = reinterpret_cast<const U*>(w_meta);

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int l = tid & 31;
    const int r = l >> 2;
    const int t = l & 3;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;

    if (tid == 0) {
        sh.s_u = int(atomicInc(ctr, U(pl.total + pl.grid - 1)));
    }
    __syncthreads();

    W4UnitDesc cur = decode_w4_unit(sh.s_u, pl, m, n_pairs, blocks);
    if (!cur.valid) return;

    const uint4 mq = {U(kMagicBits), U(kMagicBits), U(kMagicBits), U(kMagicBits)};
    const U al0 = smem_u32(&sh.sh_a[0][0][warp_m * 4][0][l]);
    const U wl0 = smem_u32(&sh.sh_w[0][0][warp_n * 2][l]);
    const U sa_ld0 = smem_u32(&sh.sh_a[0][0][warp][0][l]);
    const U sw_ld0 = smem_u32(&sh.sh_w[0][0][warp][l]);
    const int rec_idx = l >> 2;
    const int rec_mc = (l & 3) * 4;
    const U meta_soff = (warp == 0) ? smem_u32(&sh.meta[0].w_meta[rec_idx][rec_mc]) :
                        (warp == 1) ? smem_u32(&sh.meta[0].a_asc[rec_idx][rec_mc]) :
                        (warp == 2) ? smem_u32(&sh.meta[0].a_sum[rec_idx][rec_mc]) :
                                      smem_u32(&sh.meta[0].junk[warp - 3][l]);

    auto next3 = [](U x) -> U { return (x == 2u) ? 0u : (x + 1u); };

    bool aok = false, wok = false, meta_ok = false;
    const uint4* ag0 = nullptr;
    const uint4* wg0 = nullptr;
    const char* meta_gptr = nullptr;

    auto bind_loader = [&](const W4UnitDesc& d) {
        aok = d.valid && (warp < d.npanel);
        ag0 = panel.a + (size_t(d.valid ? (d.base_panel + (aok ? warp : 0)) : 0) * size_t(blocks) + size_t(d.gb)) * 256 + l;
        wok = d.valid && (warp < d.npair);
        wg0 = w_slab + (size_t(d.valid ? (d.base_pair + (wok ? warp : 0)) : 0) * size_t(blocks) + size_t(d.gb)) * 128 + l;
        if (warp == 0) {
            meta_ok = d.valid && (rec_idx < d.npair);
            meta_gptr = reinterpret_cast<const char*>(
                w_meta_u32 + (size_t(d.valid ? (d.base_pair + (meta_ok ? rec_idx : 0)) : 0) * size_t(blocks) + size_t(d.gb)) * 16 + rec_mc);
        } else if (!PerRowScale && warp == 1) {
            meta_ok = d.valid && (rec_idx < d.npanel);
            meta_gptr = reinterpret_cast<const char*>(
                panel.scale + (size_t(d.valid ? (d.base_panel + (meta_ok ? rec_idx : 0)) : 0) * size_t(blocks) + size_t(d.gb)) * 16 + rec_mc);
        } else if (warp == 2) {
            meta_ok = d.valid && (rec_idx < d.npanel);
            meta_gptr = reinterpret_cast<const char*>(
                panel.asum + (size_t(d.valid ? (d.base_panel + (meta_ok ? rec_idx : 0)) : 0) * size_t(blocks) + size_t(d.gb)) * 16 + rec_mc);
        } else {
            meta_ok = false;
            meta_gptr = reinterpret_cast<const char*>(w_meta_u32);
        }
    };

    U g_meta_prod = 0u;
    U g_meta_cons = 0u;
    U cb = 0u;
    U ib = 2u;

    auto issue_half_a = [&](U buf) {
        const U sa = sa_ld0 + buf * 16384u;
        cp16_cg_pred(sa,         ag0,      aok);
        cp16_cg_pred(sa + 512u,  ag0 + 32, aok);
        cp16_cg_pred(sa + 8192u, ag0 + 64, aok);
        cp16_cg_pred(sa + 8704u, ag0 + 96, aok);
        ag0 += 128;
    };

    auto issue_half_w = [&](U buf) {
        const U sw = sw_ld0 + buf * 8192u;
        cp16_cg_pred(sw,         wg0,      wok);
        cp16_cg_pred(sw + 4096u, wg0 + 32, wok);
        wg0 += 64;
    };

    auto issue_next_record = [&]() {
        cp16_cg_pred(meta_soff + ((g_meta_prod & 3u) << 12), meta_gptr, meta_ok);
        meta_gptr += 64;
        ++g_meta_prod;
    };

    bind_loader(cur);
    issue_half_a(0u);
    issue_half_w(0u);
    issue_next_record();
    cp_commit();

    issue_half_a(1u);
    issue_half_w(1u);
    cp_commit();

    for (;;) {
        if (tid == 0) {
            sh.s_next_u = int(atomicInc(ctr, U(pl.total + pl.grid - 1)));
        }

        W4UnitDesc nxt{};
        float acc[4][4][4] = {};

        auto run_superblock = [&](auto last_tag) __attribute__((always_inline)) {
            constexpr bool kIsLast = decltype(last_tag)::value;
            int total[4][4][4];
            uint2 wm_lo[2], wm_hi[2];
            float asm0[4], asm1[4];
            [[maybe_unused]] float asc0[4], asc1[4];

            #pragma unroll
            for (int hg_sub = 0; hg_sub < 2; ++hg_sub) {
                cp_wait<1>();
                __syncthreads();

                if constexpr (kIsLast) {
                    if (hg_sub == 0) {
                        nxt = decode_w4_unit(sh.s_next_u, pl, m, n_pairs, blocks);
                        bind_loader(nxt);
                    }
                }

                const U wl = wl0 + cb * 8192u;
                const U al = al0 + cb * 16384u;
                const uint4 wp0[2] = {lds4_off<0>(wl),   lds4_off<512>(wl)};
                uint4 va0[4] = {lds4_off<0>(al),   lds4_off<1024>(al),
                                lds4_off<2048>(al), lds4_off<3072>(al)};
                uint4 va1[4] = {lds4_off<512>(al), lds4_off<1536>(al),
                                lds4_off<2560>(al), lds4_off<3584>(al)};

                #pragma unroll
                for (int y = 0; y < 2; ++y) {
                    const uint2 blo0 = {wp0[y].x & 0x0f0f0f0fu, wp0[y].y & 0x0f0f0f0fu};
                    const uint2 bhi0 = {wp0[y].x & 0xf0f0f0f0u, wp0[y].y & 0xf0f0f0f0u};
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        if (hg_sub == 0) {
                            mma8_quad(total[x][2 * y],     va0[x], blo0, mq);
                            mma8_quad(total[x][2 * y + 1], va0[x], bhi0, mq);
                        } else {
                            mma8_acc(total[x][2 * y],     va0[x], blo0);
                            mma8_acc(total[x][2 * y + 1], va0[x], bhi0);
                        }
                    }
                }

                const uint4 wp1[2] = {lds4_off<4096>(wl), lds4_off<4608>(wl)};
                va0[0] = lds4_off<8192>(al);  va0[1] = lds4_off<9216>(al);
                va0[2] = lds4_off<10240>(al); va0[3] = lds4_off<11264>(al);
                issue_half_a(ib);

                #pragma unroll
                for (int y = 0; y < 2; ++y) {
                    const uint2 blo1 = {wp0[y].z & 0x0f0f0f0fu, wp0[y].w & 0x0f0f0f0fu};
                    const uint2 bhi1 = {wp0[y].z & 0xf0f0f0f0u, wp0[y].w & 0xf0f0f0f0u};
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        mma8_acc(total[x][2 * y],     va1[x], blo1);
                        mma8_acc(total[x][2 * y + 1], va1[x], bhi1);
                    }
                }

                va1[0] = lds4_off<8704>(al);  va1[1] = lds4_off<9728>(al);
                va1[2] = lds4_off<10752>(al); va1[3] = lds4_off<11776>(al);
                issue_half_w(ib);
                if (hg_sub == 0) {
                    issue_next_record();
                }
                cp_commit();

                #pragma unroll
                for (int y = 0; y < 2; ++y) {
                    const uint2 blo0 = {wp1[y].x & 0x0f0f0f0fu, wp1[y].y & 0x0f0f0f0fu};
                    const uint2 bhi0 = {wp1[y].x & 0xf0f0f0f0u, wp1[y].y & 0xf0f0f0f0u};
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        mma8_acc(total[x][2 * y],     va0[x], blo0);
                        mma8_acc(total[x][2 * y + 1], va0[x], bhi0);
                    }
                }
                if (hg_sub == 1) {
                    const U rb = g_meta_cons & 3u;
                    ++g_meta_cons;
                    #pragma unroll
                    for (int y = 0; y < 2; ++y) {
                        const U* wm_ptr = &sh.meta[rb].w_meta[warp_n * 2 + y][0];
                        wm_lo[y] = *reinterpret_cast<const uint2*>(wm_ptr + 2 * t);
                        wm_hi[y] = *reinterpret_cast<const uint2*>(wm_ptr + 8 + 2 * t);
                    }
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        const int mp = warp_m * 4 + x;
                        if constexpr (!PerRowScale) {
                            asc0[x] = sh.meta[rb].a_asc[mp][r];
                            asc1[x] = sh.meta[rb].a_asc[mp][r + 8];
                        }
                        asm0[x] = sh.meta[rb].a_sum[mp][r];
                        asm1[x] = sh.meta[rb].a_sum[mp][r + 8];
                    }
                }

                #pragma unroll
                for (int y = 0; y < 2; ++y) {
                    const uint2 blo1 = {wp1[y].z & 0x0f0f0f0fu, wp1[y].w & 0x0f0f0f0fu};
                    const uint2 bhi1 = {wp1[y].z & 0xf0f0f0f0u, wp1[y].w & 0xf0f0f0f0u};
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        mma8_acc(total[x][2 * y],     va1[x], blo1);
                        mma8_acc(total[x][2 * y + 1], va1[x], bhi1);
                    }
                }

                cb = next3(cb);
                ib = next3(ib);
            }

            #pragma unroll
            for (int y = 0; y < 2; ++y) {
                const float d_lo0 = bf_low(wm_lo[y].x), qz_lo0 = bf_high(wm_lo[y].x);
                const float d_lo1 = bf_low(wm_lo[y].y), qz_lo1 = bf_high(wm_lo[y].y);
                const float d_hi0 = bf_low(wm_hi[y].x), qz_hi0 = bf_high(wm_hi[y].x);
                const float d_hi1 = bf_low(wm_hi[y].y), qz_hi1 = bf_high(wm_hi[y].y);

                #pragma unroll
                for (int x = 0; x < 4; ++x) {
                    if constexpr (PerRowScale) {
                        acc[x][2 * y][0]     = fmaf(fmaf(-qz_lo0, asm0[x], magic_to_f32(total[x][2 * y][0])),     d_lo0, acc[x][2 * y][0]);
                        acc[x][2 * y][1]     = fmaf(fmaf(-qz_lo1, asm0[x], magic_to_f32(total[x][2 * y][1])),     d_lo1, acc[x][2 * y][1]);
                        acc[x][2 * y][2]     = fmaf(fmaf(-qz_lo0, asm1[x], magic_to_f32(total[x][2 * y][2])),     d_lo0, acc[x][2 * y][2]);
                        acc[x][2 * y][3]     = fmaf(fmaf(-qz_lo1, asm1[x], magic_to_f32(total[x][2 * y][3])),     d_lo1, acc[x][2 * y][3]);
                        acc[x][2 * y + 1][0] = fmaf(fmaf(-qz_hi0, asm0[x], magic_to_f32(total[x][2 * y + 1][0])), d_hi0, acc[x][2 * y + 1][0]);
                        acc[x][2 * y + 1][1] = fmaf(fmaf(-qz_hi1, asm0[x], magic_to_f32(total[x][2 * y + 1][1])), d_hi1, acc[x][2 * y + 1][1]);
                        acc[x][2 * y + 1][2] = fmaf(fmaf(-qz_hi0, asm1[x], magic_to_f32(total[x][2 * y + 1][2])), d_hi0, acc[x][2 * y + 1][2]);
                        acc[x][2 * y + 1][3] = fmaf(fmaf(-qz_hi1, asm1[x], magic_to_f32(total[x][2 * y + 1][3])), d_hi1, acc[x][2 * y + 1][3]);
                    } else {
                        acc[x][2 * y][0]     = fmaf(fmaf(-qz_lo0, asm0[x], magic_to_f32(total[x][2 * y][0])),     asc0[x] * d_lo0, acc[x][2 * y][0]);
                        acc[x][2 * y][1]     = fmaf(fmaf(-qz_lo1, asm0[x], magic_to_f32(total[x][2 * y][1])),     asc0[x] * d_lo1, acc[x][2 * y][1]);
                        acc[x][2 * y][2]     = fmaf(fmaf(-qz_lo0, asm1[x], magic_to_f32(total[x][2 * y][2])),     asc1[x] * d_lo0, acc[x][2 * y][2]);
                        acc[x][2 * y][3]     = fmaf(fmaf(-qz_lo1, asm1[x], magic_to_f32(total[x][2 * y][3])),     asc1[x] * d_lo1, acc[x][2 * y][3]);
                        acc[x][2 * y + 1][0] = fmaf(fmaf(-qz_hi0, asm0[x], magic_to_f32(total[x][2 * y + 1][0])), asc0[x] * d_hi0, acc[x][2 * y + 1][0]);
                        acc[x][2 * y + 1][1] = fmaf(fmaf(-qz_hi1, asm0[x], magic_to_f32(total[x][2 * y + 1][1])), asc0[x] * d_hi1, acc[x][2 * y + 1][1]);
                        acc[x][2 * y + 1][2] = fmaf(fmaf(-qz_hi0, asm1[x], magic_to_f32(total[x][2 * y + 1][2])), asc1[x] * d_hi0, acc[x][2 * y + 1][2]);
                        acc[x][2 * y + 1][3] = fmaf(fmaf(-qz_hi1, asm1[x], magic_to_f32(total[x][2 * y + 1][3])), asc1[x] * d_hi1, acc[x][2 * y + 1][3]);
                    }
                }
            }
        };

        #pragma unroll 1
        for (int gr = cur.gb; gr < cur.ge - 1; ++gr) {
            run_superblock(std::false_type{});
        }
        run_superblock(std::true_type{});

        bool emit = true;
        if (!cur.whole && pl.parts > 1) {
            const int j = cur.unit - pl.full;
            float4* dst = part_ws + (size_t(j * pl.parts + cur.piece) * 256 + size_t(tid)) * 16;
            #pragma unroll
            for (int x = 0; x < 4; ++x) {
                #pragma unroll
                for (int y = 0; y < 4; ++y) {
                    dst[x * 4 + y] = {acc[x][y][0], acc[x][y][1], acc[x][y][2], acc[x][y][3]};
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                sh.s_last = int(atomicInc(ctr + 1 + j, U(pl.parts - 1)));
                __threadfence();
            }
            __syncthreads();
            emit = (sh.s_last == pl.parts - 1);
            if (emit) {
                #pragma unroll
                for (int x = 0; x < 4; ++x) {
                    #pragma unroll
                    for (int y = 0; y < 4; ++y) {
                        acc[x][y][0] = 0.f;
                        acc[x][y][1] = 0.f;
                        acc[x][y][2] = 0.f;
                        acc[x][y][3] = 0.f;
                    }
                }
                for (int q = 0; q < pl.parts; ++q) {
                    const float4* src = part_ws + (size_t(j * pl.parts + q) * 256 + size_t(tid)) * 16;
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        #pragma unroll
                        for (int y = 0; y < 4; ++y) {
                            const float4 v = __ldcg(src + x * 4 + y);
                            acc[x][y][0] += v.x;
                            acc[x][y][1] += v.y;
                            acc[x][y][2] += v.z;
                            acc[x][y][3] += v.w;
                        }
                    }
                }
            }
        }

        if (emit) {
            float rsc[4][2];
            if constexpr (PerRowScale) {
                #pragma unroll
                for (int x = 0; x < 4; ++x) {
                    const int base_row = cur.cta_m * 128 + warp_m * 64 + x * 16 + r;
                    rsc[x][0] = panel.row_scale[base_row];
                    rsc[x][1] = panel.row_scale[base_row + 8];
                }
            }
            if constexpr (FusedSwiglu) {
                const int pair_g = cur.base_pair + warp_n * 2;
                if (pair_g + 1 < n_pairs) {
                    const int out_pair = pair_g >> 1;
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        #pragma unroll
                        for (int hi = 0; hi < 2; ++hi) {
                            const int col = swiglu_col_base + (2 * out_pair + hi) * 8 + 2 * t;
                            #pragma unroll
                            for (int zh = 0; zh < 2; ++zh) {
                                const int row = cur.cta_m * 128 + warp_m * 64 + x * 16 + r + 8 * zh;
                                if (row < m) {
                                    float gv0 = acc[x][hi][zh * 2];
                                    float gv1 = acc[x][hi][zh * 2 + 1];
                                    float uv0 = acc[x][2 + hi][zh * 2];
                                    float uv1 = acc[x][2 + hi][zh * 2 + 1];
                                    if constexpr (PerRowScale) {
                                        const float rs = rsc[x][zh];
                                        gv0 *= rs;
                                        gv1 *= rs;
                                        uv0 *= rs;
                                        uv1 *= rs;
                                    }
                                    float s0 = gv0 * __fdividef(1.f, 1.f + __expf(-gv0));
                                    float s1 = gv1 * __fdividef(1.f, 1.f + __expf(-gv1));
                                    if (!single_silu) {
                                        s0 = float(bf(s0));
                                        s1 = float(bf(s1));
                                    }
                                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(s0 * uv0, s1 * uv1);
                                    if (down_fuse.panel.a != nullptr) {
                                        *reinterpret_cast<__nv_bfloat162*>(swiglu_out + size_t(row) * size_t(swiglu_ld) + col) = b2;
                                    } else {
                                        st_cs_b16x2(swiglu_out + size_t(row) * size_t(swiglu_ld) + col, b2);
                                    }
                                }
                            }
                        }
                    }
                }
                if (down_fuse.panel.a != nullptr) {
                    const int g_down = (swiglu_col_base >> 8) + (cur.cta_n >> 2);
                    __threadfence();
                    __syncthreads();
                    if (tid == 0) {
                        sh.s_last = int(atomicInc(ctr + 512 + cur.cta_m * 128 + g_down, 3u));
                    }
                    __syncthreads();
                    if (sh.s_last == 3) {
                        __threadfence();
                        quantize_swiglu_tile_to_down_panel(
                            swiglu_out, swiglu_ld, m, cur.cta_m, g_down, down_fuse.panel, down_fuse.blocks);
                    }
                }
            } else {
                #pragma unroll
                for (int y = 0; y < 2; ++y) {
                    const int pair_slot = cur.base_pair + warp_n * 2 + y;
                    if (pair_slot < n_pairs) {
                        const int vtile0 = 2 * (slab_first_pair + pair_slot);
                        int p_idx = 0;
                        while (p_idx + 1 < out_spec.count && vtile0 >= out_spec.part[p_idx + 1].first_tile) {
                            ++p_idx;
                        }
                        const auto& wp_out = out_spec.part[p_idx];
                        const int rel_vtile = vtile0 - wp_out.first_tile;
                        if (wp_out.sum_pair) {
                            const int col = (rel_vtile >> 1) * 8 + 2 * t;
                            #pragma unroll
                            for (int x = 0; x < 4; ++x) {
                                #pragma unroll
                                for (int zh = 0; zh < 2; ++zh) {
                                    const int row = cur.cta_m * 128 + warp_m * 64 + x * 16 + r + 8 * zh;
                                    if (row < m) {
                                        float v0 = acc[x][2 * y][zh * 2]     + acc[x][2 * y + 1][zh * 2];
                                        float v1 = acc[x][2 * y][zh * 2 + 1] + acc[x][2 * y + 1][zh * 2 + 1];
                                        if constexpr (PerRowScale) {
                                            const float rs = rsc[x][zh];
                                            v0 *= rs;
                                            v1 *= rs;
                                        }
                                        if (wp_out.wide) {
                                            wp_out.wide[size_t(row) * size_t(wp_out.ld) + col]     = v0;
                                            wp_out.wide[size_t(row) * size_t(wp_out.ld) + col + 1] = v1;
                                        } else {
                                            st_cs_b16x2(wp_out.out + size_t(row) * size_t(wp_out.ld) + col,
                                                        __floats2bfloat162_rn(v0, v1));
                                        }
                                    }
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int hi = 0; hi < 2; ++hi) {
                                const int col = (rel_vtile + hi) * 8 + 2 * t;
                                #pragma unroll
                                for (int x = 0; x < 4; ++x) {
                                    #pragma unroll
                                    for (int zh = 0; zh < 2; ++zh) {
                                        const int row = cur.cta_m * 128 + warp_m * 64 + x * 16 + r + 8 * zh;
                                        if (row < m) {
                                            float v0 = acc[x][2 * y + hi][zh * 2];
                                            float v1 = acc[x][2 * y + hi][zh * 2 + 1];
                                            if constexpr (PerRowScale) {
                                                const float rs = rsc[x][zh];
                                                v0 *= rs;
                                                v1 *= rs;
                                            }
                                            if (wp_out.wide) {
                                                wp_out.wide[size_t(row) * size_t(wp_out.ld) + col]     = v0;
                                                wp_out.wide[size_t(row) * size_t(wp_out.ld) + col + 1] = v1;
                                            } else {
                                                st_cs_b16x2(wp_out.out + size_t(row) * size_t(wp_out.ld) + col,
                                                            __floats2bfloat162_rn(v0, v1));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (!nxt.valid) {
            cp_wait<0>();
            break;
        }
        cur = nxt;
    }
}

void unpack_w4_range(const FastPart* parts, int count, bool swiglu,
                     int p0, int np, int blocks, const FastMbarOutSpec& out_spec, int total_tiles,
                     uint4* dst_slab, float2* dst_meta, cudaStream_t st) {
    if (swiglu) {
        const int src_p0 = p0 / 2;
        const int src_np = np / 2;
        const int ctas = std::min(492, std::max(1, (src_np * blocks + 7) / 8));
        dispatch_w4_type(parts[0].type, [&](auto tag) {
            constexpr int F = decltype(tag)::value;
            unpack_w4_part_kernel<F><<<ctas, 256, 0, st>>>(
                parts[0].codes, src_p0, src_np, blocks, dst_slab, dst_meta, 0, true, 0);
        });
        dispatch_w4_type(parts[1].type, [&](auto tag) {
            constexpr int F = decltype(tag)::value;
            unpack_w4_part_kernel<F><<<ctas, 256, 0, st>>>(
                parts[1].codes, src_p0, src_np, blocks, dst_slab, dst_meta, 0, true, 1);
        });
        return;
    }
    for (int i = 0; i < count; ++i) {
        const int p_begin = out_spec.part[i].first_tile / 2;
        const int p_end = ((i + 1 < count) ? out_spec.part[i + 1].first_tile : total_tiles) / 2;
        const int ov_begin = std::max(p0, p_begin);
        const int ov_end = std::min(p0 + np, p_end);
        if (ov_begin < ov_end) {
            const int src_first = ov_begin - p_begin;
            const int src_cnt = ov_end - ov_begin;
            const int dst_base = ov_begin - p0;
            const int ctas = std::min(492, std::max(1, (src_cnt * blocks + 7) / 8));
            if (out_spec.part[i].sum_pair) {
                if (parts[i].type == 8) {
                    unpack_w8_sum_pair_kernel<8><<<ctas, 256, 0, st>>>(
                        parts[i].codes, src_first, src_cnt, blocks, dst_slab, dst_meta, dst_base);
                } else {
                    unpack_w8_sum_pair_kernel<14><<<ctas, 256, 0, st>>>(
                        parts[i].codes, src_first, src_cnt, blocks, dst_slab, dst_meta, dst_base);
                }
            } else {
                dispatch_w4_type(parts[i].type, [&](auto tag) {
                    constexpr int F = decltype(tag)::value;
                    unpack_w4_part_kernel<F><<<ctas, 256, 0, st>>>(
                        parts[i].codes, src_first, src_cnt, blocks, dst_slab, dst_meta, dst_base, false, 0);
                });
            }
        }
    }
}

void project_fast_mbar(const FastPanel& panel, int m, int blocks,
                       const FastPart* parts, int count,
                       bool swiglu, bool single_silu,
                       uint4* w_slab, size_t slab_bytes,
                       float2* w_meta, size_t meta_bytes,
                       float4* part_ws, U* ctr,
                       cudaStream_t st) {
    const size_t max_jobs = std::min(slab_bytes / 2048, meta_bytes / 64);
    const int max_tiles = int(max_jobs / size_t(std::max(1, blocks)));
    if (max_tiles < 32) {
        throw std::runtime_error("FastPrefill slab workspace insufficient for K dimension");
    }

    if (swiglu) {
        if (count != 2 || parts[0].first_tile != parts[1].first_tile ||
            (parts[0].first_tile % 16) != 0 ||
            !tile_bytes(parts[0].type) || !tile_bytes(parts[1].type)) {
            throw std::invalid_argument("FastPrefill invalid SwiGLU geometry");
        }
        const int out_tiles = parts[0].first_tile / 8;
        const int interleaved_total = 2 * out_tiles;
        const int slab_tiles = std::min(interleaved_total, std::max(32, (max_tiles / 32) * 32));
        const bool asym = (terms(parts[0].type) == 2) || (terms(parts[1].type) == 2);
        const FastMbarOutSpec empty_spec{};

        for (int t0 = 0; t0 < interleaved_total; t0 += slab_tiles) {
            const int nt = std::min(slab_tiles, interleaved_total - t0);
            const int src_t0 = t0 / 2;
            const int src_nt = nt / 2;
            if (parts[0].type == parts[1].type) {
                const int unp_ctas = std::min(492, std::max(1, (nt * blocks + 7) / 8));
                dispatch_type(parts[0].type, [&](auto tag) {
                    constexpr int F = decltype(tag)::value;
                    unpack_pair_kernel<F><<<unp_ctas, 256, 0, st>>>(
                        parts[0].codes, parts[1].codes, src_t0, nt, blocks, w_slab, w_meta);
                });
            } else {
                const int unp_ctas = std::min(492, std::max(1, (src_nt * blocks + 7) / 8));
                dispatch_type(parts[0].type, [&](auto tag) {
                    constexpr int F = decltype(tag)::value;
                    unpack_part_kernel<F><<<unp_ctas, 256, 0, st>>>(
                        parts[0].codes, src_t0, src_nt, blocks, w_slab, w_meta, 0, true, 0);
                });
                dispatch_type(parts[1].type, [&](auto tag) {
                    constexpr int F = decltype(tag)::value;
                    unpack_part_kernel<F><<<unp_ctas, 256, 0, st>>>(
                        parts[1].codes, src_t0, src_nt, blocks, w_slab, w_meta, 0, true, 1);
                });
            }
            const int rgrp = choose_mbar_rgrp(nt, blocks, m);
            const auto pl = make_mbar_plan(m, nt, blocks, kMbarGrid, rgrp, kMbarPartBytes);
            if (asym) {
                fast_gemm_mbar_m128n128<true, true>
                    <<<kMbarGrid, 256, sizeof(FastMbarShared<true>), st>>>(
                        panel, w_slab, w_meta, empty_spec, parts[0].out, parts[0].ld, src_t0 * 8,
                        0, m, nt, blocks, single_silu, pl, ctr, part_ws);
            } else {
                fast_gemm_mbar_m128n128<true, false>
                    <<<kMbarGrid, 256, sizeof(FastMbarShared<false>), st>>>(
                        panel, w_slab, w_meta, empty_spec, parts[0].out, parts[0].ld, src_t0 * 8,
                        0, m, nt, blocks, single_silu, pl, ctr, part_ws);
            }
        }
        check_cuda(cudaGetLastError());
        return;
    }

    FastMbarOutSpec out_spec{};
    out_spec.count = count;
    int total_tiles = 0;
    bool asym = false;
    for (int i = 0; i < count; ++i) {
        if ((parts[i].first_tile % 16) != 0 || !tile_bytes(parts[i].type)) {
            throw std::invalid_argument("FastPrefill invalid tile count");
        }
        asym |= (terms(parts[i].type) == 2);
        out_spec.part[i] = {total_tiles, parts[i].out, parts[i].wide, parts[i].ld, false};
        total_tiles += parts[i].first_tile / 8;
    }
    const int slab_tiles = std::min(total_tiles, std::max(16, (max_tiles / 16) * 16));
    for (int t0 = 0; t0 < total_tiles; t0 += slab_tiles) {
        const int nt = std::min(slab_tiles, total_tiles - t0);
        for (int i = 0; i < count; ++i) {
            const int p_begin = out_spec.part[i].first_tile;
            const int p_end = (i + 1 < count) ? out_spec.part[i + 1].first_tile : total_tiles;
            const int ov_begin = std::max(t0, p_begin);
            const int ov_end = std::min(t0 + nt, p_end);
            if (ov_begin < ov_end) {
                const int src_first = ov_begin - p_begin;
                const int src_cnt = ov_end - ov_begin;
                const int dst_base = ov_begin - t0;
                const int unp_ctas = std::min(492, std::max(1, (src_cnt * blocks + 7) / 8));
                dispatch_type(parts[i].type, [&](auto tag) {
                    constexpr int F = decltype(tag)::value;
                    unpack_part_kernel<F><<<unp_ctas, 256, 0, st>>>(
                        parts[i].codes, src_first, src_cnt, blocks, w_slab, w_meta, dst_base, false, 0);
                });
            }
        }
        const int rgrp = choose_mbar_rgrp(nt, blocks, m);
        const auto pl = make_mbar_plan(m, nt, blocks, kMbarGrid, rgrp, kMbarPartBytes);
        if (asym) {
            fast_gemm_mbar_m128n128<false, true>
                <<<kMbarGrid, 256, sizeof(FastMbarShared<true>), st>>>(
                    panel, w_slab, w_meta, out_spec, nullptr, 0, 0,
                    t0, m, nt, blocks, false, pl, ctr, part_ws);
        } else {
            fast_gemm_mbar_m128n128<false, false>
                <<<kMbarGrid, 256, sizeof(FastMbarShared<false>), st>>>(
                    panel, w_slab, w_meta, out_spec, nullptr, 0, 0,
                    t0, m, nt, blocks, false, pl, ctr, part_ws);
        }
    }
    check_cuda(cudaGetLastError());
}

void project_fast_ws(const FastPanel& panel, int m, int blocks, int panels,
                     FastPart* parts, int count, bool swiglu, bool single_silu,
                     cudaStream_t st) {
    FastPlan plan{};
    plan.blocks = blocks;
    plan.m = m;
    plan.panels = panels;
    plan.single_silu = single_silu;
    plan.panel = panel;

    const int num_m = (m + 255) / 256;
    if (swiglu) {
        if (count != 2 || parts[0].first_tile != parts[1].first_tile ||
            (parts[0].first_tile % 16) != 0 ||
            !tile_bytes(parts[0].type) || !tile_bytes(parts[1].type)) {
            throw std::invalid_argument("FastPrefill invalid SwiGLU geometry");
        }
        plan.count = 2;
        plan.part[0] = parts[0];
        plan.part[0].first_tile = 0;
        plan.part[1] = parts[1];
        plan.part[1].first_tile = 0;
        plan.tiles = parts[0].first_tile / 8;
        plan.has_asym = (terms(parts[0].type) == 2) || (terms(parts[1].type) == 2);
        const int num_n = (plan.tiles + 3) / 4;
        plan.num_n = num_n;
        if (parts[0].type == parts[1].type) {
            dispatch_type(parts[0].type, [&](auto tag) {
                constexpr int T = decltype(tag)::value;
                fast_product_ws_m256n64<T, true>
                    <<<num_m * num_n, 384, sizeof(FastWsShared<T>), st>>>(plan);
            });
        } else {
            fast_product_ws_m256n64<0, true>
                <<<num_m * num_n, 384, sizeof(FastWsShared<0>), st>>>(plan);
        }
        check_cuda(cudaGetLastError());
        return;
    }

    bool mixed = false;
    bool asym = false;
    plan.count = count;
    plan.tiles = 0;
    for (int i = 0; i < count; ++i) {
        if ((parts[i].first_tile % 16) != 0 || !tile_bytes(parts[i].type)) {
            throw std::invalid_argument("FastPrefill invalid tile count");
        }
        mixed |= (parts[i].type != parts[0].type);
        asym |= (terms(parts[i].type) == 2);
        plan.part[i] = parts[i];
        plan.part[i].first_tile = plan.tiles;
        plan.tiles += parts[i].first_tile / 8;
    }
    plan.has_asym = asym;
    const int num_n = (plan.tiles + 7) / 8;
    plan.num_n = num_n;
    if (!mixed) {
        dispatch_type(parts[0].type, [&](auto tag) {
            constexpr int T = decltype(tag)::value;
            fast_product_ws_m256n64<T, false>
                <<<num_m * num_n, 384, sizeof(FastWsShared<T>), st>>>(plan);
        });
    } else {
        fast_product_ws_m256n64<0, false>
            <<<num_m * num_n, 384, sizeof(FastWsShared<0>), st>>>(plan);
    }
    check_cuda(cudaGetLastError());
}

#undef FP_D

} // namespace

FastPrefill::FastPrefill(cudaStream_t st) {
    check_cuda(cudaGetDevice(&device_));
    static_assert(sizeof(FastWsShared<0>) <= 99 * 1024, "FastWsShared<0> exceeds SM86 99 KB limit");
    static_assert(sizeof(FastMbarShared<false>) <= 99 * 1024, "FastMbarShared<false> exceeds SM86 99 KB limit");
    static_assert(sizeof(FastMbarShared<true>) <= 99 * 1024, "FastMbarShared<true> exceeds SM86 99 KB limit");
    static_assert(sizeof(FastW4Shared) <= 99 * 1024, "FastW4Shared exceeds SM86 99 KB limit");

    check_cuda(cudaFuncSetAttribute(
        fast_gemm_w4a8_m128n128<false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(sizeof(FastW4Shared))));
    check_cuda(cudaFuncSetAttribute(
        fast_gemm_w4a8_m128n128<false, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(sizeof(FastW4Shared))));
    check_cuda(cudaFuncSetAttribute(
        fast_gemm_w4a8_m128n128<true, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(sizeof(FastW4Shared))));
    check_cuda(cudaFuncSetAttribute(
        fast_gemm_w4a8_m128n128<true, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(sizeof(FastW4Shared))));

    check_cuda(cudaFuncSetAttribute(
        fast_gemm_mbar_m128n128<false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(sizeof(FastMbarShared<false>))));
    check_cuda(cudaFuncSetAttribute(
        fast_gemm_mbar_m128n128<false, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(sizeof(FastMbarShared<true>))));
    check_cuda(cudaFuncSetAttribute(
        fast_gemm_mbar_m128n128<true, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(sizeof(FastMbarShared<false>))));
    check_cuda(cudaFuncSetAttribute(
        fast_gemm_mbar_m128n128<true, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(sizeof(FastMbarShared<true>))));

    check_cuda(cudaFuncSetAttribute(
        fast_product_ws_m256n64<0, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(sizeof(FastWsShared<0>))));
    check_cuda(cudaFuncSetAttribute(
        fast_product_ws_m256n64<0, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(sizeof(FastWsShared<0>))));
    for (int type = 0; type < 64; ++type) {
        dispatch_type(type, [](auto tag) {
            constexpr int T = decltype(tag)::value;
            static_assert(sizeof(FastWsShared<T>) <= 99 * 1024, "FastWsShared<T> exceeds SM86 99 KB limit");
            check_cuda(cudaFuncSetAttribute(
                fast_product_ws_m256n64<T, false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                int(sizeof(FastWsShared<T>))));
            check_cuda(cudaFuncSetAttribute(
                fast_product_ws_m256n64<T, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                int(sizeof(FastWsShared<T>))));
        });
    }
    fast_build_tables<<<1, 256, 0, st>>>();
    check_cuda(cudaGetLastError());
    ensure_mbar_workspace(st);
}

FastPrefill::~FastPrefill() {
    int prev = 0;
    const bool restore = (cudaGetDevice(&prev) == cudaSuccess && prev != device_);
    if (restore) cudaSetDevice(device_);
    for (auto& e : w4_cache_) {
        if (e.slab) cudaFree(e.slab);
        if (e.meta) cudaFree(e.meta);
    }
    if (panel_buf_) cudaFree(panel_buf_);
    if (w_slab_) cudaFree(w_slab_);
    if (w_meta_) cudaFree(w_meta_);
    if (part_ws_) cudaFree(part_ws_);
    if (ctr_) cudaFree(ctr_);
    if (restore) cudaSetDevice(prev);
}

void FastPrefill::set_w4_cache_budget(size_t max_bytes) noexcept {
    has_w4_cache_limit_ = true;
    w4_cache_limit_ = max_bytes;
    if (w4_cache_probed_) {
        w4_cache_budget_ = std::min(w4_cache_budget_, max_bytes);
    } else {
        w4_cache_budget_ = max_bytes;
    }
    if (w4_cache_used_ > max_bytes && !w4_cache_.empty()) {
        int prev = 0;
        const bool restore = (cudaGetDevice(&prev) == cudaSuccess && prev != device_);
        if (restore) cudaSetDevice(device_);
        cudaDeviceSynchronize();
        while (!w4_cache_.empty() && w4_cache_used_ > max_bytes) {
            auto e = w4_cache_.back();
            w4_cache_.pop_back();
            if (e.slab) cudaFree(e.slab);
            if (e.meta) cudaFree(e.meta);
            w4_cache_used_ = (w4_cache_used_ >= e.bytes) ? (w4_cache_used_ - e.bytes) : 0;
        }
        if (w4_cache_.empty()) w4_cache_used_ = 0;
        if (restore) cudaSetDevice(prev);
    }
}

void* FastPrefill::ensure_panel_workspace(void* scratch, size_t scratch_bytes, size_t needed) {
    if (scratch && scratch_bytes >= needed) {
        return scratch;
    }
    if (panel_bytes_ < needed) {
        if (panel_buf_) {
            check_cuda(cudaFree(panel_buf_));
            panel_buf_ = nullptr;
            panel_bytes_ = 0;
        }
        check_cuda(cudaMalloc(&panel_buf_, needed));
        panel_bytes_ = needed;
    }
    return panel_buf_;
}

void FastPrefill::ensure_mbar_workspace(cudaStream_t st) {
    if (w_slab_) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        throw std::runtime_error("FastPrefill workspace must be allocated before CUDA Graph capture");
    }
    slab_bytes_ = kMbarSlabSmallBytes;
    meta_bytes_ = kMbarMetaSmallBytes;
    check_cuda(cudaMalloc(&w_slab_, slab_bytes_));
    check_cuda(cudaMalloc(&w_meta_, meta_bytes_));
    check_cuda(cudaMalloc(&part_ws_, kMbarPartBytes));
    check_cuda(cudaMalloc(&ctr_, 2560 * sizeof(unsigned)));
    check_cuda(cudaMemsetAsync(ctr_, 0, 2560 * sizeof(unsigned), st));
    if (!w4_cache_probed_) {
        w4_cache_probed_ = true;
        size_t fb = 0, tb = 0;
        size_t phys_budget = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb > kW4CacheReserveBytes) {
            phys_budget = fb - kW4CacheReserveBytes;
        }
        w4_cache_budget_ = has_w4_cache_limit_ ? std::min(phys_budget, w4_cache_limit_) : phys_budget;
    }
}

const FastPrefill::W4CacheEntry* FastPrefill::lookup_or_cache_w4(
    const void* parts_ptr, int count, int pairs, int blocks,
    const void* spec_ptr, int total_vtiles, bool swiglu, cudaStream_t st) {
    const auto* parts = static_cast<const FastPart*>(parts_ptr);
    const auto& spec = *static_cast<const FastMbarOutSpec*>(spec_ptr);
    if (count < 1 || count > 4) return nullptr;
    for (const auto& e : w4_cache_) {
        if (e.count != count || e.pairs != pairs || e.blocks != blocks || e.swiglu != swiglu) {
            continue;
        }
        bool same = true;
        for (int i = 0; i < count; ++i) {
            same &= (e.codes[i] == parts[i].codes) &&
                    (e.types[i] == parts[i].type) &&
                    (e.rows[i] == parts[i].first_tile);
        }
        if (same) return &e;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    const size_t sb = size_t(pairs) * size_t(blocks) * 2048;
    const size_t mb = size_t(pairs) * size_t(blocks) * 64;
    const auto align2m = [](size_t x) noexcept {
        constexpr size_t kPage = 2ULL << 20;
        return (x + kPage - 1) & ~(kPage - 1);
    };
    const size_t accounted = align2m(sb) + align2m(mb);
    const size_t effective_budget = has_w4_cache_limit_
        ? std::min(w4_cache_budget_, w4_cache_limit_)
        : w4_cache_budget_;
    if (w4_cache_used_ + align2m(panel_bytes_) + accounted > effective_budget) {
        return nullptr;
    }
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < sb + mb + kW4CacheReserveBytes) {
        w4_cache_budget_ = w4_cache_used_;
        return nullptr;
    }
    uint4* slab = nullptr;
    float2* meta = nullptr;
    if (cudaMalloc(&slab, sb) != cudaSuccess) {
        w4_cache_budget_ = w4_cache_used_;
        return nullptr;
    }
    if (cudaMalloc(&meta, mb) != cudaSuccess) {
        cudaFree(slab);
        w4_cache_budget_ = w4_cache_used_;
        return nullptr;
    }
    unpack_w4_range(parts, count, swiglu, 0, pairs, blocks, spec, total_vtiles, slab, meta, st);
    W4CacheEntry entry{};
    entry.count = count;
    entry.pairs = pairs;
    entry.blocks = blocks;
    entry.swiglu = swiglu;
    entry.bytes = accounted;
    entry.slab = slab;
    entry.meta = meta;
    for (int i = 0; i < count; ++i) {
        entry.codes[i] = parts[i].codes;
        entry.types[i] = parts[i].type;
        entry.rows[i] = parts[i].first_tile;
    }
    w4_cache_used_ += accounted;
    w4_cache_.push_back(entry);
    return &w4_cache_.back();
}

void FastPrefill::run_w4_linear(const void* panel_ptr, int m, int blocks,
                                const void* parts_ptr, int count, cudaStream_t st) {
    const auto& panel = *static_cast<const FastPanel*>(panel_ptr);
    const auto* parts = static_cast<const FastPart*>(parts_ptr);
    float2* w4_meta = w_meta_;
    const size_t max_jobs = std::min(slab_bytes_ / 2048, meta_bytes_ / 64);
    const int max_pairs = int(max_jobs / size_t(std::max(1, blocks)));

    FastMbarOutSpec out_spec{};
    out_spec.count = count;
    int total_vtiles = 0;
    for (int i = 0; i < count; ++i) {
        const bool sum_pair = is_w8_sum_pair_eligible(parts[i].type);
        out_spec.part[i] = {total_vtiles, parts[i].out, parts[i].wide, parts[i].ld, sum_pair};
        total_vtiles += sum_pair ? ((parts[i].first_tile / 8) * 2) : (parts[i].first_tile / 8);
    }
    const int total_pairs = total_vtiles / 2;
    const W4CacheEntry* ce = (total_pairs <= max_pairs)
        ? lookup_or_cache_w4(parts, count, total_pairs, blocks, &out_spec, total_vtiles, false, st)
        : nullptr;
    const FastDownFuse no_down{};
    auto launch_linear = [&](const uint4* slab, const float2* meta, int p0, int np, const FastW4Plan& pl) {
        if (panel.per_row) {
            fast_gemm_w4a8_m128n128<false, true><<<kMbarGrid, 256, sizeof(FastW4Shared), st>>>(
                panel, slab, meta, out_spec, nullptr, 0, 0,
                p0, m, np, blocks, false, pl, ctr_, part_ws_, no_down);
        } else {
            fast_gemm_w4a8_m128n128<false, false><<<kMbarGrid, 256, sizeof(FastW4Shared), st>>>(
                panel, slab, meta, out_spec, nullptr, 0, 0,
                p0, m, np, blocks, false, pl, ctr_, part_ws_, no_down);
        }
    };
    if (ce) {
        const auto pl = make_w4_plan(m, total_pairs, blocks, kMbarGrid, kMbarPartBytes);
        launch_linear(ce->slab, ce->meta, 0, total_pairs, pl);
    } else {
        const int slab_pairs = std::min(total_pairs, std::max(8, (max_pairs / 8) * 8));
        for (int p0 = 0; p0 < total_pairs; p0 += slab_pairs) {
            const int np = std::min(slab_pairs, total_pairs - p0);
            unpack_w4_range(parts, count, false, p0, np, blocks, out_spec, total_vtiles,
                            w_slab_, w4_meta, st);
            const auto pl = make_w4_plan(m, np, blocks, kMbarGrid, kMbarPartBytes);
            launch_linear(w_slab_, w4_meta, p0, np, pl);
        }
    }
    check_cuda(cudaGetLastError());
}

bool FastPrefill::can_run(const linear::Job& j) const noexcept {
    if (j.m <= 16 || j.m > kMaxRows || !j.x || j.a.a || j.head != linear::Head::none) {
        return false;
    }
    if (j.count < 1 || j.count > 4 || !j.w[0].l.ggml || j.w[0].l.ggml == 30) {
        return false;
    }
    const int groups = j.w[0].l.groups();
    for (int i = 0; i < j.count; ++i) {
        if (!j.w[i].codes || tundra::frost::known(j.w[i].l.ggml) ||
            !tile_bytes(j.w[i].l.ggml) ||
            (j.w[i].l.n % 16) != 0 || j.w[i].l.groups() != groups) {
            return false;
        }
    }
    if (j.swiglu) {
        if (j.count != 2 || !j.rounded ||
            j.w[0].l.n != j.w[1].l.n ||
            (j.w[0].l.n % 16) != 0) {
            return false;
        }
    }
    return true;
}

void FastPrefill::run(const linear::Job& j, void* scratch, size_t bytes, cudaStream_t st) {
    if (!j.x || j.m <= 16 || j.m > kMaxRows) {
        throw std::invalid_argument("FastPrefill invalid row count");
    }
    FastPart parts[4]{};
    int total_width = 0;
    for (int i = 0; i < j.count; ++i) {
        total_width += j.w[i].l.n;
    }
    int offset = 0;
    for (int i = 0; i < j.count; ++i) {
        const auto& w = j.w[i];
        const int rows = w.l.n;
        if (j.swiglu) {
            parts[i] = {w.codes, w.l.ggml, rows, j.rounded, nullptr, rows};
        } else if (j.direct[i]) {
            parts[i] = {w.codes, w.l.ggml, rows, j.direct[i], nullptr, rows};
        } else {
            parts[i] = {w.codes, w.l.ggml, rows,
                        j.rounded ? (j.rounded + offset) : nullptr,
                        j.out ? (j.out + offset) : nullptr,
                        total_width};
        }
        offset += rows;
    }

    const int blocks = j.w[0].l.groups();
    const int panels = ((j.m + 127) / 128) * 8;
    const size_t units = size_t(panels) * size_t(blocks);
    const size_t needed = FastPanel::head_bytes + units * FastPanel::unit_bytes;

    const bool prepared = (ready_ == j.x && rows_ == j.m && ready_blocks_ == blocks && j.w[0].l.phase == 0);
    const size_t in_offset = prepared ? ready_offset_ : 0;
    const bool in_per_row = prepared && ready_per_row_;
    forget();

    void* p_ws = ensure_panel_workspace(scratch, bytes, in_offset + needed);
    const size_t ws_cap = (p_ws == scratch) ? bytes : panel_bytes_;
    const FastPanel panel = make_fast_panel(
        static_cast<char*>(p_ws) + in_offset, units, ws_cap - in_offset, in_per_row);

    if (!prepared) {
        fast_panel_wide_kernel<<<dim3(U(panels), U(blocks)), 512, 0, st>>>(
            j.x, j.m, j.w[0].l.k, j.w[0].l.phase, panel, blocks);
    }

    if (j.m <= 256) {
        project_fast_ws(panel, j.m, blocks, panels, parts, j.count, j.swiglu, j.single_silu, st);
    } else {
        ensure_mbar_workspace(st);
        bool all_w4 = true;
        bool all_w4_or_sum = true;
        for (int i = 0; i < j.count; ++i) {
            const bool aligned16 = (parts[i].first_tile % 16) == 0;
            const bool w4 = is_w4_eligible(parts[i].type);
            all_w4 &= w4 && aligned16;
            all_w4_or_sum &= (w4 || is_w8_sum_pair_eligible(parts[i].type)) && aligned16;
        }
        if (j.swiglu && all_w4) {
            float2* w4_meta = w_meta_;
            const size_t max_jobs = std::min(slab_bytes_ / 2048, meta_bytes_ / 64);
            const int max_pairs = int(max_jobs / size_t(std::max(1, blocks)));
            const int out_pairs = parts[0].first_tile / 16;
            const int total_pairs = 2 * out_pairs;
            const FastMbarOutSpec empty_spec{};
            const W4CacheEntry* ce = (total_pairs <= max_pairs)
                ? lookup_or_cache_w4(parts, 2, total_pairs, blocks, &empty_spec, total_pairs * 2, true, st)
                : nullptr;

            FastDownFuse down_fuse{};
            size_t down_offset = 0;
            if ((total_pairs % 32) == 0 && total_pairs <= 4096 && in_offset == 0 && scratch) {
                const int d_blocks = total_pairs / 32;
                const size_t down_units = size_t(panels) * size_t(d_blocks);
                const size_t down_needed = FastPanel::head_bytes + down_units * FastPanel::unit_bytes;
                down_offset = (needed + 4095) & ~size_t(4095);
                if (bytes >= down_offset + down_needed && (ce || max_pairs >= 32)) {
                    down_fuse.panel = make_fast_panel(
                        static_cast<char*>(scratch) + down_offset, down_units, bytes - down_offset, false);
                    down_fuse.blocks = d_blocks;
                }
            }

            auto launch_swiglu = [&](const uint4* slab, const float2* meta, int col_base, int np, const FastW4Plan& pl) {
                if (panel.per_row) {
                    fast_gemm_w4a8_m128n128<true, true><<<kMbarGrid, 256, sizeof(FastW4Shared), st>>>(
                        panel, slab, meta, empty_spec, parts[0].out, parts[0].ld, col_base,
                        0, j.m, np, blocks, j.single_silu, pl, ctr_, part_ws_, down_fuse);
                } else {
                    fast_gemm_w4a8_m128n128<true, false><<<kMbarGrid, 256, sizeof(FastW4Shared), st>>>(
                        panel, slab, meta, empty_spec, parts[0].out, parts[0].ld, col_base,
                        0, j.m, np, blocks, j.single_silu, pl, ctr_, part_ws_, down_fuse);
                }
            };

            if (ce) {
                const auto pl = make_w4_plan(j.m, total_pairs, blocks, kMbarGrid, kMbarPartBytes);
                launch_swiglu(ce->slab, ce->meta, 0, total_pairs, pl);
            } else {
                const int align_p = (down_fuse.panel.a != nullptr) ? 32 : 16;
                const int slab_pairs = std::min(total_pairs, std::max(align_p, (max_pairs / align_p) * align_p));
                for (int p0 = 0; p0 < total_pairs; p0 += slab_pairs) {
                    const int np = std::min(slab_pairs, total_pairs - p0);
                    unpack_w4_range(parts, 2, true, p0, np, blocks, empty_spec, total_pairs * 2,
                                    w_slab_, w4_meta, st);
                    const auto pl = make_w4_plan(j.m, np, blocks, kMbarGrid, kMbarPartBytes);
                    launch_swiglu(w_slab_, w4_meta, (p0 / 2) * 16, np, pl);
                }
            }
            check_cuda(cudaGetLastError());
            if (down_fuse.panel.a != nullptr) {
                ready_ = parts[0].out;
                rows_ = j.m;
                ready_blocks_ = down_fuse.blocks;
                ready_offset_ = down_offset;
                ready_per_row_ = false;
            }
        } else if (!j.swiglu && (all_w4 || (all_w4_or_sum && total_width >= 2048))) {
            run_w4_linear(&panel, j.m, blocks, parts, j.count, st);
        } else {
            project_fast_mbar(panel, j.m, blocks, parts, j.count, j.swiglu, j.single_silu,
                              w_slab_, slab_bytes_, w_meta_, meta_bytes_, part_ws_, ctr_, st);
        }
    }
}

void FastPrefill::run_multi(const linear::bf* x, int m, const linear::Weight* w,
                            linear::bf* const* out, int count,
                            void* scratch, size_t bytes, cudaStream_t st) {
    if (!x || m <= 16 || m > kMaxRows || count < 1 || count > 10) {
        throw std::invalid_argument("FastPrefill invalid multi job");
    }
    ready_ = nullptr;
    rows_ = 0;
    const int blocks = w[0].l.groups();
    const int panels = ((m + 127) / 128) * 8;
    const size_t units = size_t(panels) * size_t(blocks);
    const size_t needed = FastPanel::head_bytes + units * FastPanel::unit_bytes;
    void* p_ws = ensure_panel_workspace(scratch, bytes, needed);
    const FastPanel panel = make_fast_panel(p_ws, units, std::max(bytes, panel_bytes_));

    fast_panel_wide_kernel<<<dim3(U(panels), U(blocks)), 512, 0, st>>>(
        x, m, w[0].l.k, w[0].l.phase, panel, blocks);

    for (int base = 0; base < count; base += 4) {
        const int chunk = std::min(4, count - base);
        FastPart parts[4]{};
        for (int i = 0; i < chunk; ++i) {
            const auto& wi = w[base + i];
            parts[i] = {wi.codes, wi.l.ggml, wi.l.n, out[base + i], nullptr, wi.l.n};
        }
        if (m <= 256) {
            project_fast_ws(panel, m, blocks, panels, parts, chunk, false, false, st);
        } else {
            ensure_mbar_workspace(st);
            project_fast_mbar(panel, m, blocks, parts, chunk, false, false,
                              w_slab_, slab_bytes_, w_meta_, meta_bytes_, part_ws_, ctr_, st);
        }
    }
}

void FastPrefill::norm(int m, linear::bf* res, const linear::bf* branch,
                       const linear::bf* post, const linear::bf* pre,
                       linear::bf* x, bool last,
                       void* scratch, size_t bytes, cudaStream_t st,
                       bool write_out) {
    if (m <= 16 || m > kMaxRows) {
        throw std::invalid_argument("FastPrefill norm requires 17..2048 rows");
    }
    constexpr int blocks = 6656 / 256;
    const int panels = ((m + 127) / 128) * 8;
    const size_t units = size_t(panels) * size_t(blocks);
    const size_t needed = FastPanel::head_bytes + units * FastPanel::unit_bytes;
    void* p_ws = ensure_panel_workspace(scratch, bytes, needed);
    const bool use_per_row = (m > 256);
    auto panel = make_fast_panel(p_ws, units, std::max(bytes, panel_bytes_), use_per_row);
    linear::bf* out_ptr = (write_out || last) ? x : nullptr;
    if (use_per_row) {
        fast_norm_panel_pair_kernel<true><<<panels * 8, 832, 0, st>>>(
            m, res, branch, post, pre, out_ptr, last, panel, blocks);
    } else {
        fast_norm_panel_pair_kernel<false><<<panels * 8, 832, 0, st>>>(
            m, res, branch, post, pre, out_ptr, last, panel, blocks);
    }
    check_cuda(cudaGetLastError());
    ready_ = x;
    rows_ = m;
    ready_blocks_ = blocks;
    ready_offset_ = 0;
    ready_per_row_ = use_per_row;
}

void FastPrefill::gather(int m, const target::Means& a, const linear::bf* gate,
                         linear::bf* x, void* scratch, size_t bytes, cudaStream_t st,
                         bool write_out) {
    gather_slice(m, 0, m, a, gate, x, write_out, scratch, bytes, st);
}

void FastPrefill::gather_slice(int total_m, int row_offset, int sub_m,
                               const target::Means& a, const linear::bf* gate,
                               linear::bf* x_sub, bool write_out,
                               void* scratch, size_t bytes, cudaStream_t st) {
    if (total_m <= 16 || total_m > kMaxRows || sub_m <= 0 ||
        row_offset < 0 || row_offset + sub_m > total_m ||
        (row_offset % 16) != 0 || ((a.heads * 128) % 256) != 0) {
        throw std::invalid_argument("FastPrefill gather geometry");
    }
    const bool is_tail = (row_offset + sub_m == total_m);
    if (!is_tail && (sub_m % 16) != 0) {
        throw std::invalid_argument("FastPrefill non-tail gather slice must align to 16 rows");
    }
    const int blocks = (a.heads * 128) / 256;
    const int total_panels = ((total_m + 127) / 128) * 8;
    const int base_panel = row_offset / 16;
    const int sub_panels = is_tail ? (total_panels - base_panel) : (sub_m / 16);
    const size_t units = size_t(total_panels) * size_t(blocks);
    const size_t needed = FastPanel::head_bytes + units * FastPanel::unit_bytes;
    const bool use_per_row = (total_m > 256);
    void* p_ws = ensure_panel_workspace(scratch, bytes, needed);
    auto panel = make_fast_panel(p_ws, units, std::max(bytes, panel_bytes_), use_per_row);
    if (use_per_row) {
        fast_attn_panel_pair_kernel<true><<<sub_panels * 8, a.heads * 16, 0, st>>>(
            base_panel, sub_m, a, gate, write_out ? x_sub : nullptr, panel, blocks);
    } else {
        fast_attn_panel_pair_kernel<false><<<sub_panels * 8, a.heads * 16, 0, st>>>(
            base_panel, sub_m, a, gate, write_out ? x_sub : nullptr, panel, blocks);
    }
    check_cuda(cudaGetLastError());
    if (is_tail) {
        ready_ = x_sub ? (x_sub - size_t(row_offset) * size_t(a.heads) * 128) : nullptr;
        rows_ = total_m;
        ready_blocks_ = blocks;
        ready_offset_ = 0;
        ready_per_row_ = use_per_row;
    } else {
        forget();
    }
}

} // namespace glimmer::prefill
