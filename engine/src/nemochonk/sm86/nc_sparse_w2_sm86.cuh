// SPDX-License-Identifier: MIT
// Unified sparse-column W2 (W2ColMXFP4 column-blocked layout + W2ColI8 for shared/dense W2)
// and compacted W4A8 INT8 Tensor Core routed-expert prefill kernels for Mistral 5 Nano on SM86.
// Sparse-column W2 and compacted W4A8 ideas adapted from QEngine (commit f5d940ad, MIT License, Copyright (c) 2026 Krzysztof Jagus).
#pragma once

#include "nc_mxfp4_tc_sm86.cuh"
#include "nc_gdp_i8_sm86.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::nemochonk::sm86::sparse_w2 {

// ============================================================================
// 1. Lossless W2ColMXFP4 block layout (exact same byte count as row-major W2!)
//    Original row-major W2 [L=768, I]:
//      w2_packed [768, I/2] + w2_scale [768, I/32] = 768 * I * 17 / 32 bytes.
//    W2ColBlockMXFP4 array [I/32][L/128] ([nb][6]):
//      each block covers 128 rows x 32 cols = 128 scale bytes + 32*64 nibble bytes = 2176 B.
//      Total bytes = (I/32) * 6 * 2176 = 768 * I * 17 / 32 bytes (0 bytes overhead!).
// ============================================================================
struct W2ColBlockMXFP4 {
    uint8_t scales[128];   // scales[r] = UE8M0 scale for (row = 128*nr + r, group = g)
    uint8_t cols[32][64];  // cols[c][p] = low nibble row 2*p, high nibble row 2*p+1 at col 32*g+c
};
static_assert(sizeof(W2ColBlockMXFP4) == 2176, "W2ColBlockMXFP4 must be 2176 bytes");

inline void pack_w2_mxfp4_row_to_col_cpu(const uint8_t* w2_p, const uint8_t* w2_s,
                                         uint8_t* dst_col, int L, int I) {
    const int nb = I / 32;
    const int nr_cnt = L / 128;
    const int row_p_stride = I / 2;
    const int row_s_stride = nb;
    auto* blocks = reinterpret_cast<W2ColBlockMXFP4*>(dst_col);
    for (int g = 0; g < nb; ++g) {
        for (int nr = 0; nr < nr_cnt; ++nr) {
            W2ColBlockMXFP4& blk = blocks[g * nr_cnt + nr];
            const int r_base = nr * 128;
            for (int r = 0; r < 128; ++r) {
                blk.scales[r] = w2_s[(r_base + r) * row_s_stride + g];
            }
            for (int p = 0; p < 64; ++p) {
                const uint8_t* p0 = w2_p + (r_base + 2 * p) * row_p_stride + g * 16;
                const uint8_t* p1 = w2_p + (r_base + 2 * p + 1) * row_p_stride + g * 16;
                for (int b = 0; b < 16; ++b) {
                    const uint8_t b0 = p0[b];
                    const uint8_t b1 = p1[b];
                    blk.cols[2 * b + 0][p] = static_cast<uint8_t>((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
                    blk.cols[2 * b + 1][p] = static_cast<uint8_t>((b0 >> 4) | (b1 & 0xF0u));
                }
            }
        }
    }
}

static __global__ void k_pack_w2_mxfp4_row_to_col(const uint8_t* __restrict__ w2_p,
                                           const uint8_t* __restrict__ w2_s,
                                           W2ColBlockMXFP4* __restrict__ dst,
                                           int L, int I) {
    const int nb = I / 32;
    const int nr_cnt = L / 128;
    const int blk_idx = blockIdx.x;
    const int g = blk_idx / nr_cnt;
    const int nr = blk_idx % nr_cnt;
    if (g >= nb) return;

    W2ColBlockMXFP4& out = dst[blk_idx];
    const int t = threadIdx.x;  // 0..127
    const int r_base = nr * 128;
    out.scales[t] = w2_s[(r_base + t) * nb + g];

    if (t < 64) {
        const int p = t;
        const uint8_t* p0 = w2_p + (r_base + 2 * p) * (I / 2) + g * 16;
        const uint8_t* p1 = w2_p + (r_base + 2 * p + 1) * (I / 2) + g * 16;
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            uint8_t b0 = p0[b];
            uint8_t b1 = p1[b];
            out.cols[2 * b + 0][p] = static_cast<uint8_t>((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
            out.cols[2 * b + 1][p] = static_cast<uint8_t>((b0 >> 4) | (b1 & 0xF0u));
        }
    }
}

inline void pack_w2_mxfp4_row_to_col_gpu(const uint8_t* w2_p, const uint8_t* w2_s,
                                         uint8_t* dst_col, int L, int I, cudaStream_t stream) {
    int n_blocks = (I / 32) * (L / 128);
    k_pack_w2_mxfp4_row_to_col<<<n_blocks, 128, 0, stream>>>(
        w2_p, w2_s, reinterpret_cast<W2ColBlockMXFP4*>(dst_col), L, I);
}

// ============================================================================
// Device helpers
// ============================================================================
__device__ __forceinline__ float ue8m0_half(uint8_t e) {
    return (e == 0u) ? 0.0f : (0.5f * __uint_as_float(static_cast<uint32_t>(e) << 23));
}

// Exact 2 * E2M1 value from 4-bit nibble in 3 register ops (zero constant cache).
__device__ __forceinline__ float e2m1_x2_f32(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    return __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28));
}

__device__ __forceinline__ uint8_t ldcs_u8(const uint8_t* p) {
    unsigned v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ uint4 ldcs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ char4 ldcs_c4(const void* p) {
    unsigned v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    char4 c;
    c.x = static_cast<signed char>(v & 0xFFu);
    c.y = static_cast<signed char>((v >> 8) & 0xFFu);
    c.z = static_cast<signed char>((v >> 16) & 0xFFu);
    c.w = static_cast<signed char>((v >> 24) & 0xFFu);
    return c;
}

__device__ __forceinline__ int raw4_mxfp4(unsigned x) {
    unsigned d;
    asm("{ .reg .b32 p,n,c,y,z; xor.b32 c,%1,0x8888;"
        "prmt.b32 p,0x03020100,0x0c080604,%1; prmt.b32 n,0x7d7e7f00,0x74787a7c,c;"
        "or.b32 y,p,n; shl.b32 z,y,1; lop3.b32 %0,y,z,0x80808080,0xf8; }"
        : "=r"(d) : "r"(x));
    return static_cast<int>(d);
}

// ============================================================================
// 2. Unified Routed Expert Decode (T = 1..6):
//    DP4A W1 + Sparse-Column W2ColMXFP4 (skips ~88-92% zero ReLU^2 columns!)
//    Supports:
//      - Contiguous pool (TP3/TP4, or 1x split via d_slot_map)
//      - Per-expert pointer table d_expert_ptrs[512] (TP2 VRAM + mapped host RAM!)
// ============================================================================
struct DecodeTile6 {
    int expert;
    int n;
    int slot[6];
};

static __global__ void k_coalesce_routes_v6(const int* __restrict__ ids,
                                     DecodeTile6* __restrict__ dst,
                                     const int* __restrict__ slot_map,  // optional: nullptr if direct expert id
                                     int N) {
    __shared__ int keys[64];
    int i = threadIdx.x;
    if (i < N) keys[i] = ids[i];
    __syncthreads();
    if (i >= N) return;

    int e = keys[i];
    int n = 0;
    for (int j = 0; j < N; ++j) {
        if (keys[j] != e) continue;
        if (j < i) { n = 0; break; }
        if (n < 6) dst[i].slot[n++] = j;
    }
    if (slot_map && n > 0) {
        int mapped = slot_map[e];
        if (mapped < 0) n = 0;
        else e = mapped;
    }
    dst[i].expert = e;
    dst[i].n = n;
}

template <bool UsePtrTable, int M_MAX>
__launch_bounds__(128, 4)
static __global__ void k_w1_dp4a_decode_sm86(const mx::Q8* __restrict__ x_q8,
                                      const float* __restrict__ x_sc,
                                      mx::Pool pool,
                                      const uint8_t* const* __restrict__ expert_ptrs,
                                      const DecodeTile6* __restrict__ tiles,
                                      __nv_bfloat16* __restrict__ inter,
                                      int I, float clamp) {
    const DecodeTile6& tile = tiles[blockIdx.y];
    const int cnt = tile.n;
    if (cnt == 0) return;

    const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    const int lane = threadIdx.x & 7;  // 8 lanes x 3 blocks of 32 = 24 blocks = 768
    if (row >= I) return;

    const uint8_t* base = nullptr;
    if constexpr (UsePtrTable) {
        base = expert_ptrs[tile.expert];
    } else {
        base = (tile.expert >= 512 && pool.borrowed)
                   ? (pool.borrowed + static_cast<size_t>(tile.expert - 512) * pool.stride)
                   : (pool.data + static_cast<size_t>(tile.expert) * pool.stride);
    }
    const uint4* w1_row = reinterpret_cast<const uint4*>(base) + static_cast<size_t>(row) * 24;
    const uint8_t* s1_row = base + pool.s1 + static_cast<size_t>(row) * 24;

    int slots[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        slots[m] = (m < cnt) ? tile.slot[m] : 0;
    }
    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int blk = 0; blk < 24; blk += 8) {
        const int bidx = blk + lane;
        const uint4 wv = ldcs_u4(w1_row + bidx);
        const float ws = ue8m0_half(s1_row[bidx]);
        int w_i8[8];
        w_i8[0] = raw4_mxfp4(wv.x);
        w_i8[1] = raw4_mxfp4(wv.x >> 16);
        w_i8[2] = raw4_mxfp4(wv.y);
        w_i8[3] = raw4_mxfp4(wv.y >> 16);
        w_i8[4] = raw4_mxfp4(wv.z);
        w_i8[5] = raw4_mxfp4(wv.z >> 16);
        w_i8[6] = raw4_mxfp4(wv.w);
        w_i8[7] = raw4_mxfp4(wv.w >> 16);

        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m >= cnt) break;
            const int tok = slots[m] / 10;
            const int xidx = tok * 24 + bidx;
            const mx::Q8& qv = x_q8[xidx];
            int d = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) d = __dp4a(w_i8[k], qv.q[k], d);
            acc[m] = fmaf(static_cast<float>(d), ws * x_sc[xidx], acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m >= cnt) break;
        float v = acc[m];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) {
            inter[static_cast<size_t>(slots[m]) * I + row] = mx::act(v, clamp);
        }
    }
}

// Sparse-column W2ColMXFP4 decode (split-K across 8 warps/CTA, 12 row-blocks/expert):
// Grid: dim3(12, 10 * T), Block: 256 threads (8 warps cooperatively cover nb = I/32 groups
// for 64 output rows = half of a 128-row W2ColBlockMXFP4, then reduce via 2 KB smem).
// Achieves 8x higher SM occupancy & 8x shorter serial loop than 2-warp unsplit decode!
template <bool UsePtrTable, int M_MAX>
__launch_bounds__(256, 2)
static __global__ void k_w2_sparse_col_decode_sm86(const __nv_bfloat16* __restrict__ inter,
                                            mx::Pool pool,
                                            const uint8_t* const* __restrict__ expert_ptrs,
                                            const DecodeTile6* __restrict__ tiles,
                                            const float* __restrict__ wt,
                                            float* __restrict__ partial,
                                            int I) {
    const DecodeTile6& tile = tiles[blockIdx.y];
    const int cnt = tile.n;
    if (cnt == 0) return;

    const int nr = blockIdx.x >> 1;     // 0..5 (6 x 128 = 768 rows)
    const int half = blockIdx.x & 1;    // 0..1 (64 rows per CTA)
    const int warp = threadIdx.x >> 5;  // 0..7 (8 warps split column groups g)
    const int lane = threadIdx.x & 31;  // 0..31 -> 2 rows per lane
    const int r0 = nr * 128 + half * 64 + lane * 2;
    const int r1 = r0 + 1;
    const int nb = I >> 5;

    const uint8_t* base = nullptr;
    if constexpr (UsePtrTable) {
        base = expert_ptrs[tile.expert];
    } else {
        base = (tile.expert >= 512 && pool.borrowed)
                   ? (pool.borrowed + static_cast<size_t>(tile.expert - 512) * pool.stride)
                   : (pool.data + static_cast<size_t>(tile.expert) * pool.stride);
    }
    const auto* w2_blocks = reinterpret_cast<const W2ColBlockMXFP4*>(base + pool.w2);

    float acc0[M_MAX], acc1[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int g = warp; g < nb; g += 8) {
        float x_val[M_MAX];
        bool nz = false;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < cnt) {
                float v = __bfloat162float(inter[static_cast<size_t>(tile.slot[m]) * I + g * 32 + lane]);
                x_val[m] = v;
                nz = nz || (v != 0.0f);
            } else {
                x_val[m] = 0.0f;
            }
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, nz);
        if (mask == 0u) continue;

        const W2ColBlockMXFP4& blk = w2_blocks[g * 6 + nr];
        const uint16_t s2 = reinterpret_cast<const uint16_t*>(blk.scales + half * 64)[lane];
        const float sc0 = ue8m0_half(static_cast<uint8_t>(s2 & 0xFFu));
        const float sc1 = ue8m0_half(static_cast<uint8_t>(s2 >> 8));

        float g0[M_MAX], g1[M_MAX];
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) { g0[m] = 0.0f; g1[m] = 0.0f; }

        while (mask != 0u) {
            const int c = __ffs(mask) - 1;
            mask &= mask - 1u;
            const uint8_t b = ldcs_u8(&blk.cols[c][half * 32 + lane]);
            const float w0 = e2m1_x2_f32(b & 0x0Fu);
            const float w1 = e2m1_x2_f32(b >> 4);
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m >= cnt) break;
                const float xv = __shfl_sync(0xFFFFFFFFu, x_val[m], c);
                g0[m] = fmaf(w0, xv, g0[m]);
                g1[m] = fmaf(w1, xv, g1[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m >= cnt) break;
            acc0[m] = fmaf(g0[m], sc0, acc0[m]);
            acc1[m] = fmaf(g1[m], sc1, acc1[m]);
        }
    }

    __shared__ float sm_red[8][64];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m >= cnt) break;
        sm_red[warp][lane * 2 + 0] = acc0[m];
        sm_red[warp][lane * 2 + 1] = acc1[m];
        __syncthreads();
        if (warp == 0) {
            float s0 = sm_red[0][lane * 2 + 0] + sm_red[1][lane * 2 + 0]
                     + sm_red[2][lane * 2 + 0] + sm_red[3][lane * 2 + 0]
                     + sm_red[4][lane * 2 + 0] + sm_red[5][lane * 2 + 0]
                     + sm_red[6][lane * 2 + 0] + sm_red[7][lane * 2 + 0];
            float s1 = sm_red[0][lane * 2 + 1] + sm_red[1][lane * 2 + 1]
                     + sm_red[2][lane * 2 + 1] + sm_red[3][lane * 2 + 1]
                     + sm_red[4][lane * 2 + 1] + sm_red[5][lane * 2 + 1]
                     + sm_red[6][lane * 2 + 1] + sm_red[7][lane * 2 + 1];
            const int s = tile.slot[m];
            const float rw = wt[s];
            partial[static_cast<size_t>(s) * 768 + r0] = s0 * rw;
            partial[static_cast<size_t>(s) * 768 + r1] = s1 * rw;
        }
        if constexpr (M_MAX > 1) __syncthreads();
    }
}

static __global__ void k_reduce_partial_768(const float* __restrict__ partial,
                                     float* __restrict__ y,
                                     int T) {
    const int d = blockIdx.x * 128 + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= 768) return;
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 10; ++j) {
        s += partial[static_cast<size_t>(t * 10 + j) * 768 + d];
    }
    y[static_cast<size_t>(t) * 768 + d] = s;
}

template <bool UsePtrTable>
inline void routed_decode_sparse_w2_sm86(const __nv_bfloat16* x,
                                         mx::Pool pool,
                                         const uint8_t* const* d_expert_ptrs,
                                         const int* d_slot_map,
                                         const int* ids,
                                         const float* wt,
                                         mx::Work work,
                                         float* y,
                                         int T, int I,
                                         float clamp,
                                         cudaStream_t stream,
                                         bool zero_partial = false) {
    const int N = T * 10;
    auto* tiles6 = reinterpret_cast<DecodeTile6*>(work.tiles);
    if (zero_partial) {
        cudaMemsetAsync(work.partial, 0, static_cast<size_t>(N) * 768 * sizeof(float), stream);
    }
    k_coalesce_routes_v6<<<1, 64, 0, stream>>>(ids, tiles6, d_slot_map, N);
    const int x_blocks = T * 24;
    mx::quant<<<(x_blocks + 3) / 4, 128, 0, stream>>>(x, work.q, work.scales, x_blocks);

    if (T == 1) {
        k_w1_dp4a_decode_sm86<UsePtrTable, 1><<<dim3(I / 16, N), 128, 0, stream>>>(
            work.q, work.scales, pool, d_expert_ptrs, tiles6, work.inter, I, clamp);
        k_w2_sparse_col_decode_sm86<UsePtrTable, 1><<<dim3(12, N), 256, 0, stream>>>(
            work.inter, pool, d_expert_ptrs, tiles6, wt, work.partial, I);
    } else if (T <= 4) {
        k_w1_dp4a_decode_sm86<UsePtrTable, 4><<<dim3(I / 16, N), 128, 0, stream>>>(
            work.q, work.scales, pool, d_expert_ptrs, tiles6, work.inter, I, clamp);
        k_w2_sparse_col_decode_sm86<UsePtrTable, 4><<<dim3(12, N), 256, 0, stream>>>(
            work.inter, pool, d_expert_ptrs, tiles6, wt, work.partial, I);
    } else {
        k_w1_dp4a_decode_sm86<UsePtrTable, 6><<<dim3(I / 16, N), 128, 0, stream>>>(
            work.q, work.scales, pool, d_expert_ptrs, tiles6, work.inter, I, clamp);
        k_w2_sparse_col_decode_sm86<UsePtrTable, 6><<<dim3(12, N), 256, 0, stream>>>(
            work.inter, pool, d_expert_ptrs, tiles6, wt, work.partial, I);
    }
    k_reduce_partial_768<<<dim3(6, T), 128, 0, stream>>>(work.partial, y, T);
}

// Fast 16-byte uint4 DP4A W2 decode for row-major MXFP4 with 1-cycle zero-block skip!
// Supports unified VRAM + mapped-host cold experts via d_expert_ptrs (TP2) and arbitrary I.
// Grid: dim3(96, 10 * T), Block: 128 threads (8 rows/CTA, 16 lanes/row).
template <bool UsePtrTable, int M_MAX>
__launch_bounds__(128, 4)
static __global__ void k_w2_dp4a_decode_sm86(const mx::Q8* __restrict__ inter_q8,
                                             const float* __restrict__ inter_sc,
                                             mx::Pool pool,
                                             const uint8_t* const* __restrict__ expert_ptrs,
                                             const DecodeTile6* __restrict__ tiles,
                                             const float* __restrict__ wt,
                                             float* __restrict__ partial,
                                             int I) {
    const DecodeTile6& tile = tiles[blockIdx.y];
    const int cnt = tile.n;
    if (cnt == 0) return;

    const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    const int lane = threadIdx.x & 15;
    if (row >= 768) return;
    const int nb = I >> 5;

    const uint8_t* base = nullptr;
    if constexpr (UsePtrTable) {
        base = expert_ptrs[tile.expert];
    } else {
        base = (tile.expert >= 512 && pool.borrowed)
                   ? (pool.borrowed + static_cast<size_t>(tile.expert - 512) * pool.stride)
                   : (pool.data + static_cast<size_t>(tile.expert) * pool.stride);
    }
    const uint4* w2_row = reinterpret_cast<const uint4*>(base + pool.w2) + static_cast<size_t>(row) * nb;
    const uint8_t* s2_row = base + pool.s2 + static_cast<size_t>(row) * nb;

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    for (int g = lane; g < nb; g += 16) {
        bool any = false;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < cnt && inter_sc[static_cast<size_t>(tile.slot[m]) * nb + g] != 0.0f) {
                any = true;
            }
        }
        if (!any) continue;

        const uint4 wv = ldcs_u4(w2_row + g);
        const float ws = ue8m0_half(s2_row[g]);
        int w_i8[8];
        w_i8[0] = raw4_mxfp4(wv.x);
        w_i8[1] = raw4_mxfp4(wv.x >> 16);
        w_i8[2] = raw4_mxfp4(wv.y);
        w_i8[3] = raw4_mxfp4(wv.y >> 16);
        w_i8[4] = raw4_mxfp4(wv.z);
        w_i8[5] = raw4_mxfp4(wv.z >> 16);
        w_i8[6] = raw4_mxfp4(wv.w);
        w_i8[7] = raw4_mxfp4(wv.w >> 16);

        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m >= cnt) break;
            const size_t xidx = static_cast<size_t>(tile.slot[m]) * nb + g;
            const float sx = inter_sc[xidx];
            if (sx == 0.0f) continue;
            const mx::Q8& qv = inter_q8[xidx];
            int d = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) d = __dp4a(w_i8[k], qv.q[k], d);
            acc[m] = fmaf(static_cast<float>(d), ws * sx, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m >= cnt) break;
        float v = acc[m];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) {
            const int s = tile.slot[m];
            partial[static_cast<size_t>(s) * 768 + row] = v * wt[s];
        }
    }
}

template <bool UsePtrTable>
inline void routed_decode_dp4a_ptr_sm86(const __nv_bfloat16* x,
                                        mx::Pool pool,
                                        const uint8_t* const* d_expert_ptrs,
                                        const int* d_slot_map,
                                        const int* ids,
                                        const float* wt,
                                        mx::Work work,
                                        float* y,
                                        int T, int I,
                                        float clamp,
                                        cudaStream_t stream,
                                        bool zero_partial = false) {
    const int N = T * 10;
    auto* tiles6 = reinterpret_cast<DecodeTile6*>(work.tiles);
    if (zero_partial) {
        cudaMemsetAsync(work.partial, 0, static_cast<size_t>(N) * 768 * sizeof(float), stream);
    }
    k_coalesce_routes_v6<<<1, 64, 0, stream>>>(ids, tiles6, d_slot_map, N);
    const int x_blocks = T * 24;
    const int inter_blocks = N * (I >> 5);
    mx::quant<<<(x_blocks + 3) / 4, 128, 0, stream>>>(x, work.q, work.scales, x_blocks);

    if (T == 1) {
        k_w1_dp4a_decode_sm86<UsePtrTable, 1><<<dim3(I / 16, N), 128, 0, stream>>>(
            work.q, work.scales, pool, d_expert_ptrs, tiles6, work.inter, I, clamp);
        mx::quant<<<(inter_blocks + 3) / 4, 128, 0, stream>>>(
            work.inter, work.q + x_blocks, work.scales + x_blocks, inter_blocks);
        k_w2_dp4a_decode_sm86<UsePtrTable, 1><<<dim3(96, N), 128, 0, stream>>>(
            work.q + x_blocks, work.scales + x_blocks, pool, d_expert_ptrs, tiles6, wt, work.partial, I);
    } else if (T <= 4) {
        k_w1_dp4a_decode_sm86<UsePtrTable, 4><<<dim3(I / 16, N), 128, 0, stream>>>(
            work.q, work.scales, pool, d_expert_ptrs, tiles6, work.inter, I, clamp);
        mx::quant<<<(inter_blocks + 3) / 4, 128, 0, stream>>>(
            work.inter, work.q + x_blocks, work.scales + x_blocks, inter_blocks);
        k_w2_dp4a_decode_sm86<UsePtrTable, 4><<<dim3(96, N), 128, 0, stream>>>(
            work.q + x_blocks, work.scales + x_blocks, pool, d_expert_ptrs, tiles6, wt, work.partial, I);
    } else {
        k_w1_dp4a_decode_sm86<UsePtrTable, 6><<<dim3(I / 16, N), 128, 0, stream>>>(
            work.q, work.scales, pool, d_expert_ptrs, tiles6, work.inter, I, clamp);
        mx::quant<<<(inter_blocks + 3) / 4, 128, 0, stream>>>(
            work.inter, work.q + x_blocks, work.scales + x_blocks, inter_blocks);
        k_w2_dp4a_decode_sm86<UsePtrTable, 6><<<dim3(96, N), 128, 0, stream>>>(
            work.q + x_blocks, work.scales + x_blocks, pool, d_expert_ptrs, tiles6, wt, work.partial, I);
    }
    k_reduce_partial_768<<<dim3(6, T), 128, 0, stream>>>(work.partial, y, T);
}

// ============================================================================
// 3. Compacted W4A8 INT8 Tensor Core Prefill (M > 6) for BOTH W1 & W2ColMXFP4
//    Emits ONLY non-empty active tiles with compact inter_off!
//    Zero wasted CTAs on partial slabs and small inter_scratch footprint!
// ============================================================================
struct CompactTile {
    int expert;      // mapped slot (or expert id if UsePtrTable)
    int n;           // 1..16
    int inter_off;   // compact row offset into inter / inter_q8
    int slot[16];    // original route indices 0 .. 10*T-1
};

static __global__ void k_compact_tiles_from_map(const int* __restrict__ ids,
                                         const int* __restrict__ slot_map,   // nullptr -> identity
                                         CompactTile* __restrict__ tiles,
                                         int* __restrict__ d_counts,         // [0]=total_tiles, [1]=total_pairs
                                         int N, int max_tiles) {
    __shared__ int hist[512];
    __shared__ int tile_off[512];
    __shared__ int w_tile_sums[16];
    __shared__ int w_pair_sums[16];

    const int i = threadIdx.x;  // 0..511
    const int l = i & 31;
    const int w = i >> 5;
    hist[i] = 0;
    __syncthreads();

    for (int j = i; j < N; j += 512) {
        int e = ids[j];
        if (!slot_map || slot_map[e] >= 0) {
            atomicAdd(&hist[e], 1);
        }
    }
    __syncthreads();

    const int cnt = hist[i];
    const int nt = (cnt + 15) >> 4;

    int ts = nt;
    int ps = cnt;
    #pragma unroll
    for (int r = 1; r < 32; r <<= 1) {
        int xt = __shfl_up_sync(0xFFFFFFFFu, ts, r);
        int xp = __shfl_up_sync(0xFFFFFFFFu, ps, r);
        if (l >= r) { ts += xt; ps += xp; }
    }
    if (l == 31) { w_tile_sums[w] = ts; w_pair_sums[w] = ps; }
    __syncthreads();

    int t_pref = ts - nt;
    int p_pref = ps - cnt;
    for (int u = 0; u < w; ++u) {
        t_pref += w_tile_sums[u];
        p_pref += w_pair_sums[u];
    }
    tile_off[i] = t_pref;

    if (i == 511) {
        d_counts[0] = t_pref + nt;
        d_counts[1] = p_pref + cnt;
    }

    const int mapped = slot_map ? slot_map[i] : i;
    for (int j = 0; j < nt; ++j) {
        int tidx = t_pref + j;
        if (tidx < max_tiles) {
            CompactTile& ct = tiles[tidx];
            ct.expert = mapped;
            ct.n = min(16, cnt - 16 * j);
            ct.inter_off = p_pref + 16 * j;
        }
    }
    hist[i] = 0;
    __syncthreads();

    for (int j = i; j < N; j += 512) {
        int e = ids[j];
        if (slot_map && slot_map[e] < 0) continue;
        int u = atomicAdd(&hist[e], 1);
        int tidx = tile_off[e] + (u >> 4);
        if (tidx < max_tiles) {
            tiles[tidx].slot[u & 15] = j;
        }
    }
}

static __global__ void k_compact_tiles_from_slab(const int* __restrict__ ids,
                                          mx::SlabMap map,
                                          CompactTile* __restrict__ tiles,
                                          int* __restrict__ d_counts,
                                          int N, int max_tiles) {
    __shared__ int hist[512];
    __shared__ int tile_off[512];
    __shared__ int w_tile_sums[16];
    __shared__ int w_pair_sums[16];

    const int i = threadIdx.x;
    const int l = i & 31;
    const int w = i >> 5;
    hist[i] = 0;
    __syncthreads();

    for (int j = i; j < N; j += 512) {
        int e = ids[j];
        if (map.slot[e] >= 0) atomicAdd(&hist[e], 1);
    }
    __syncthreads();

    const int cnt = hist[i];
    const int nt = (cnt + 15) >> 4;
    int ts = nt, ps = cnt;
    #pragma unroll
    for (int r = 1; r < 32; r <<= 1) {
        int xt = __shfl_up_sync(0xFFFFFFFFu, ts, r);
        int xp = __shfl_up_sync(0xFFFFFFFFu, ps, r);
        if (l >= r) { ts += xt; ps += xp; }
    }
    if (l == 31) { w_tile_sums[w] = ts; w_pair_sums[w] = ps; }
    __syncthreads();

    int t_pref = ts - nt;
    int p_pref = ps - cnt;
    for (int u = 0; u < w; ++u) {
        t_pref += w_tile_sums[u];
        p_pref += w_pair_sums[u];
    }
    tile_off[i] = t_pref;

    if (i == 511) {
        d_counts[0] = t_pref + nt;
        d_counts[1] = p_pref + cnt;
    }

    const int mapped = static_cast<int>(map.slot[i]);
    for (int j = 0; j < nt; ++j) {
        int tidx = t_pref + j;
        if (tidx < max_tiles) {
            CompactTile& ct = tiles[tidx];
            ct.expert = mapped;
            ct.n = min(16, cnt - 16 * j);
            ct.inter_off = p_pref + 16 * j;
        }
    }
    hist[i] = 0;
    __syncthreads();

    for (int j = i; j < N; j += 512) {
        int e = ids[j];
        if (map.slot[e] < 0) continue;
        int u = atomicAdd(&hist[e], 1);
        int tidx = tile_off[e] + (u >> 4);
        if (tidx < max_tiles) {
            tiles[tidx].slot[u & 15] = j;
        }
    }
}

// Compacted W1 W4A8 INT8 TC (m16n8k32):
// Writes clamped ReLU^2 BF16 directly into compact inter[(tile.inter_off + m) * I + row].
template <bool UsePtrTable>
__launch_bounds__(128, 4)
static __global__ void k_w1_prefill_w4a8_sm86(const mx::Q8* __restrict__ x_q8,
                                       const float* __restrict__ x_sc,
                                       mx::Pool pool,
                                       const uint8_t* const* __restrict__ expert_ptrs,
                                       const CompactTile* __restrict__ tiles,
                                       const int* __restrict__ d_counts,
                                       __nv_bfloat16* __restrict__ inter,
                                       int I, float clamp) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (blockIdx.y >= static_cast<unsigned>(d_counts[0])) return;
    const CompactTile& t = tiles[blockIdx.y];
    const int count = t.n;
    if (count == 0) return;

    const int id = threadIdx.x;
    const int l = id & 31;
    const int r = l >> 2;
    const int c = l & 3;
    const int w = id >> 5;
    const int first = blockIdx.x * 64;

    const uint8_t* base = nullptr;
    if constexpr (UsePtrTable) {
        base = expert_ptrs[t.expert];
    } else {
        base = (t.expert >= 512 && pool.borrowed)
                   ? (pool.borrowed + static_cast<size_t>(t.expert - 512) * pool.stride)
                   : (pool.data + static_cast<size_t>(t.expert) * pool.stride);
    }
    const uint4* W = reinterpret_cast<const uint4*>(base) + static_cast<size_t>(first) * 24;
    const uint8_t* sc = base + pool.s1 + static_cast<size_t>(first) * 24;

    __shared__ __align__(16) uint4 weights[2][64];
    __shared__ __align__(16) int a_smem[2][16][8];

    const int j = (id & 63) >> 2;
    const int tok_j = t.slot[min(j, count - 1)] / 10;

    auto stage = [&](int i) {
        if constexpr (UsePtrTable) {
            if (id < 64) {
                weights[i & 1][id] = ldcs_u4(W + id * 24 + i);
            } else if ((id & 3) < 2) {
                const int seg = (id & 3) * 4;
                *reinterpret_cast<uint4*>(&a_smem[i & 1][j][seg]) =
                    *reinterpret_cast<const uint4*>(x_q8[tok_j * 24 + i].q + seg);
            }
        } else {
            if (id < 64) {
                gdp_i8::cp_async_cg_16(&weights[i & 1][id], W + id * 24 + i, 16);
            } else if ((id & 3) < 2) {
                const int seg = (id & 3) * 4;
                gdp_i8::cp_async_cg_16(&a_smem[i & 1][j][seg], x_q8[tok_j * 24 + i].q + seg, 16);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    };

    float acc[2][4] = {};
    stage(0);
    for (int i = 0; i < 24; ++i) {
        if constexpr (UsePtrTable) {
            __syncthreads();
        } else {
            if (i + 1 < 24) stage(i + 1);
            else asm volatile("cp.async.commit_group;" ::: "memory");
        }

        const int row = w * 16 + r;
        const float s0 = ue8m0_half(sc[row * 24 + i]);
        const float s1 = ue8m0_half(sc[(row + 8) * 24 + i]);
        if constexpr (!UsePtrTable) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
        }

        int u[4];
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            u[d] = raw4_mxfp4(reinterpret_cast<const unsigned short*>(&weights[i & 1][row + (d & 1) * 8])[c + (d >> 1) * 4]);
        }
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
            if (d == 1 && count <= 8) break;
            const int* b = &a_smem[i & 1][r + 8 * d][0];
            int val[4];
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                         : "=r"(val[0]), "=r"(val[1]), "=r"(val[2]), "=r"(val[3])
                         : "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(u[3]), "r"(b[c]), "r"(b[c + 4]), "r"(0));
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m_idx = min(count - 1, d * 8 + 2 * c + (e & 1));
                const int tok = t.slot[m_idx] / 10;
                const float sx = x_sc[tok * 24 + i];
                acc[d][e] = fmaf(static_cast<float>(val[e]), sx * (e < 2 ? s0 : s1), acc[d][e]);
            }
        }
        __syncthreads();
        if constexpr (UsePtrTable) {
            if (i + 1 < 24) stage(i + 1);
        }
    }
    if constexpr (!UsePtrTable) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }

    #pragma unroll
    for (int d = 0; d < 2; ++d) {
        if (d == 1 && count <= 8) break;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m = d * 8 + c * 2 + (e & 1);
            if (m < count) {
                const int row = first + w * 16 + r + (e >> 1) * 8;
                inter[static_cast<size_t>(t.inter_off + m) * I + row] = mx::act(acc[d][e], clamp);
            }
        }
    }
#else
    (void)x_q8; (void)x_sc; (void)pool; (void)expert_ptrs; (void)tiles; (void)d_counts; (void)inter; (void)I; (void)clamp;
#endif
}

// Quantize compact inter [0 .. d_counts[1]-1, I] into Q8_0 per-32 blocks.
static __global__ void k_quant_compact_inter(const __nv_bfloat16* __restrict__ inter,
                                      mx::Q8* __restrict__ q_out,
                                      float* __restrict__ s_out,
                                      const int* __restrict__ d_counts,
                                      int I) {
    const int total_blocks = d_counts[1] * (I / 32);
    const int i = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int l = threadIdx.x & 31;
    if (i >= total_blocks) return;

    const float a = __bfloat162float(inter[static_cast<size_t>(i) * 32 + l]);
    float am = fabsf(a);
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, j));
    if (l == 0) s_out[i] = am * (1.0f / 127.0f);
    int v = (am > 0.0f) ? __float2int_rn(a * (127.0f / am)) : 0;
    reinterpret_cast<signed char*>(&q_out[i])[l] = static_cast<signed char>(v);
}

// Compacted W2 W4A8 INT8 TC (m16n8k32):
// Supports BOTH W2ColBlockMXFP4 (ColW2=true) and row-major MXFP4 (ColW2=false)!
template <bool UsePtrTable, bool ColW2>
__launch_bounds__(128, 4)
static __global__ void k_w2_prefill_w4a8_sm86(const mx::Q8* __restrict__ inter_q8,
                                       const float* __restrict__ inter_sc,
                                       mx::Pool pool,
                                       const uint8_t* const* __restrict__ expert_ptrs,
                                       const CompactTile* __restrict__ tiles,
                                       const int* __restrict__ d_counts,
                                       const float* __restrict__ wt,
                                       float* __restrict__ partial,
                                       int I) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (blockIdx.y >= static_cast<unsigned>(d_counts[0])) return;
    const CompactTile& t = tiles[blockIdx.y];
    const int count = t.n;
    if (count == 0) return;

    const int id = threadIdx.x;
    const int l = id & 31;
    const int r = l >> 2;
    const int c = l & 3;
    const int w = id >> 5;
    const int first = blockIdx.x * 64;   // 0..704 (12 CTAs = 768 rows)
    const int nb = I / 32;

    const uint8_t* base = nullptr;
    if constexpr (UsePtrTable) {
        base = expert_ptrs[t.expert];
    } else {
        base = (t.expert >= 512 && pool.borrowed)
                   ? (pool.borrowed + static_cast<size_t>(t.expert - 512) * pool.stride)
                   : (pool.data + static_cast<size_t>(t.expert) * pool.stride);
    }

    // For ColW2: 32 cols x 32 bytes (64 rows), padded stride 48B (16-byte aligned for cp.async.cg, 0 bank conflicts).
    // For RowW2: 64 rows x 16 bytes -> 1024B per buffer.
    __shared__ __align__(16) uint8_t w_smem_col[2][32][48];
    __shared__ __align__(16) uint4 w_smem_row[2][64];
    __shared__ __align__(16) int a_smem[2][16][8];

    const int j = (id & 63) >> 2;
    const int row_j = t.inter_off + min(j, count - 1);

    const int nr = first >> 7;        // 0..5
    const int half = (first & 64) ? 32 : 0;
    const auto* w2_col_blks = reinterpret_cast<const W2ColBlockMXFP4*>(base + pool.w2);
    const uint4* w2_row_p = reinterpret_cast<const uint4*>(base + pool.w2) + static_cast<size_t>(first) * nb;
    const uint8_t* w2_row_s = base + pool.s2 + static_cast<size_t>(first) * nb;

    auto stage = [&](int i) {
        if constexpr (UsePtrTable) {
            if (id < 64) {
                if constexpr (ColW2) {
                    const int col = id >> 1;          // 0..31
                    const int seg = (id & 1) * 16;    // 0 or 16
                    *reinterpret_cast<uint4*>(&w_smem_col[i & 1][col][seg]) =
                        ldcs_u4(reinterpret_cast<const uint4*>(&w2_col_blks[i * 6 + nr].cols[col][half + seg]));
                } else {
                    w_smem_row[i & 1][id] = ldcs_u4(w2_row_p + id * nb + i);
                }
            } else if ((id & 3) < 2) {
                const int seg = (id & 3) * 4;
                *reinterpret_cast<uint4*>(&a_smem[i & 1][j][seg]) =
                    *reinterpret_cast<const uint4*>(inter_q8[static_cast<size_t>(row_j) * nb + i].q + seg);
            }
        } else {
            if (id < 64) {
                if constexpr (ColW2) {
                    const int col = id >> 1;          // 0..31
                    const int seg = (id & 1) * 16;    // 0 or 16
                    gdp_i8::cp_async_cg_16(&w_smem_col[i & 1][col][seg],
                                           &w2_col_blks[i * 6 + nr].cols[col][half + seg], 16);
                } else {
                    gdp_i8::cp_async_cg_16(&w_smem_row[i & 1][id], w2_row_p + id * nb + i, 16);
                }
            } else if ((id & 3) < 2) {
                const int seg = (id & 3) * 4;
                gdp_i8::cp_async_cg_16(&a_smem[i & 1][j][seg],
                                       inter_q8[static_cast<size_t>(row_j) * nb + i].q + seg, 16);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    };

    float acc[2][4] = {};
    stage(0);
    for (int i = 0; i < nb; ++i) {
        if constexpr (UsePtrTable) {
            __syncthreads();
        } else {
            if (i + 1 < nb) stage(i + 1);
            else asm volatile("cp.async.commit_group;" ::: "memory");
        }

        const int row = w * 16 + r;
        float s0, s1;
        if constexpr (ColW2) {
            const uint8_t* sb = w2_col_blks[i * 6 + nr].scales + (first & 64);
            s0 = ue8m0_half(sb[row]);
            s1 = ue8m0_half(sb[row + 8]);
        } else {
            s0 = ue8m0_half(w2_row_s[row * nb + i]);
            s1 = ue8m0_half(w2_row_s[(row + 8) * nb + i]);
        }
        if constexpr (!UsePtrTable) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
        }

        int u[4];
        if constexpr (ColW2) {
            const int bi0 = row >> 1;
            const int sh0 = (row & 1) * 4;
            const int bi1 = (row + 8) >> 1;
            const int sh1 = ((row + 8) & 1) * 4;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k0 = c * 4 + h * 16;
                uint32_t nib0 = ((w_smem_col[i & 1][k0 + 0][bi0] >> sh0) & 0xFu)
                              | (((w_smem_col[i & 1][k0 + 1][bi0] >> sh0) & 0xFu) << 4)
                              | (((w_smem_col[i & 1][k0 + 2][bi0] >> sh0) & 0xFu) << 8)
                              | (((w_smem_col[i & 1][k0 + 3][bi0] >> sh0) & 0xFu) << 12);
                uint32_t nib1 = ((w_smem_col[i & 1][k0 + 0][bi1] >> sh1) & 0xFu)
                              | (((w_smem_col[i & 1][k0 + 1][bi1] >> sh1) & 0xFu) << 4)
                              | (((w_smem_col[i & 1][k0 + 2][bi1] >> sh1) & 0xFu) << 8)
                              | (((w_smem_col[i & 1][k0 + 3][bi1] >> sh1) & 0xFu) << 12);
                u[h * 2 + 0] = raw4_mxfp4(nib0);
                u[h * 2 + 1] = raw4_mxfp4(nib1);
            }
        } else {
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                u[d] = raw4_mxfp4(reinterpret_cast<const unsigned short*>(&w_smem_row[i & 1][row + (d & 1) * 8])[c + (d >> 1) * 4]);
            }
        }

        #pragma unroll
        for (int d = 0; d < 2; ++d) {
            if (d == 1 && count <= 8) break;
            const int* b = &a_smem[i & 1][r + 8 * d][0];
            int val[4];
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                         : "=r"(val[0]), "=r"(val[1]), "=r"(val[2]), "=r"(val[3])
                         : "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(u[3]), "r"(b[c]), "r"(b[c + 4]), "r"(0));
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m_idx = min(count - 1, d * 8 + 2 * c + (e & 1));
                const float sx = inter_sc[static_cast<size_t>(t.inter_off + m_idx) * nb + i];
                acc[d][e] = fmaf(static_cast<float>(val[e]), sx * (e < 2 ? s0 : s1), acc[d][e]);
            }
        }
        __syncthreads();
        if constexpr (UsePtrTable) {
            if (i + 1 < nb) stage(i + 1);
        }
    }
    if constexpr (!UsePtrTable) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }

    #pragma unroll
    for (int d = 0; d < 2; ++d) {
        if (d == 1 && count <= 8) break;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m = d * 8 + c * 2 + (e & 1);
            if (m < count) {
                const int slot = t.slot[m];
                const int row = first + w * 16 + r + (e >> 1) * 8;
                partial[static_cast<size_t>(slot) * 768 + row] = acc[d][e] * wt[slot];
            }
        }
    }
#else
    (void)inter_q8; (void)inter_sc; (void)pool; (void)expert_ptrs; (void)tiles; (void)d_counts; (void)wt; (void)partial; (void)I;
#endif
}

template <bool UsePtrTable, bool ColW2>
inline void routed_prefill_w4a8_sm86(const __nv_bfloat16* x,
                                     mx::Pool pool,
                                     const uint8_t* const* d_expert_ptrs,
                                     const int* d_slot_map,
                                     const int* ids,
                                     const float* wt,
                                     mx::Work work,
                                     int* d_counts,
                                     int T, int I,
                                     int max_tiles_launch,
                                     int max_pairs_launch,
                                     float clamp,
                                     cudaStream_t stream,
                                     const mx::SlabMap* slab_map = nullptr) {
    const int N = T * 10;
    auto* ctiles = reinterpret_cast<CompactTile*>(work.tiles);
    if (slab_map) {
        k_compact_tiles_from_slab<<<1, 512, 0, stream>>>(ids, *slab_map, ctiles, d_counts, N, max_tiles_launch);
    } else {
        k_compact_tiles_from_map<<<1, 512, 0, stream>>>(ids, d_slot_map, ctiles, d_counts, N, max_tiles_launch);
    }
    const int x_blocks = T * 24;
    mx::quant<<<(x_blocks + 3) / 4, 128, 0, stream>>>(x, work.q, work.scales, x_blocks);

    k_w1_prefill_w4a8_sm86<UsePtrTable><<<dim3(I / 64, max_tiles_launch), 128, 0, stream>>>(
        work.q, work.scales, pool, d_expert_ptrs, ctiles, d_counts, work.inter, I, clamp);

    const int q_off = x_blocks;
    const int max_inter_blocks = max_pairs_launch * (I / 32);
    k_quant_compact_inter<<<(max_inter_blocks + 3) / 4, 128, 0, stream>>>(
        work.inter, work.q + q_off, work.scales + q_off, d_counts, I);

    k_w2_prefill_w4a8_sm86<UsePtrTable, ColW2><<<dim3(12, max_tiles_launch), 128, 0, stream>>>(
        work.q + q_off, work.scales + q_off, pool, d_expert_ptrs, ctiles, d_counts, wt, work.partial, I);
}

// ============================================================================
// 4. Sparse-Column INT8 (W2ColI8) for shared_w2 & dense.w2 ([N=3072, I=12288/tp])
//    Stored transposed as:
//      w2_col_q: [I, N]     signed int8_t
//      w2_col_s: [I/128, N] float (group-128 along I)
//    Decode (M <= 6): skips ~90% zero ReLU^2 columns -> 10x less bandwidth!
//    Prefill (M > 6): 1D linear dequant to [I, N] BF16 + cuBLAS OP_N x OP_N (0 transpose!).
// ============================================================================
static __global__ void k_quant_bf16_to_w2col_i8(const __nv_bfloat16* __restrict__ src,
                                         int8_t* __restrict__ dst_q,
                                         float* __restrict__ dst_s,
                                         int N, int I) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int g = blockIdx.y;  // 0 .. I/128 - 1
    if (row >= N) return;

    const size_t src_base = static_cast<size_t>(row) * I + static_cast<size_t>(g) * 128;
    uint2 u = reinterpret_cast<const uint2*>(src + src_base)[lane];
    float v[4];
    v[0] = __uint_as_float(u.x << 16);
    v[1] = __uint_as_float(u.x & 0xFFFF0000u);
    v[2] = __uint_as_float(u.y << 16);
    v[3] = __uint_as_float(u.y & 0xFFFF0000u);

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float sc = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int col0 = g * 128 + lane * 4;
    dst_q[static_cast<size_t>(col0 + 0) * N + row] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[0] * inv))));
    dst_q[static_cast<size_t>(col0 + 1) * N + row] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[1] * inv))));
    dst_q[static_cast<size_t>(col0 + 2) * N + row] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[2] * inv))));
    dst_q[static_cast<size_t>(col0 + 3) * N + row] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[3] * inv))));
    if (lane == 0) dst_s[static_cast<size_t>(g) * N + row] = sc;
}

static __global__ void k_quant_fp8_to_w2col_i8(const uint8_t* __restrict__ src_fp8,
                                        const uint8_t* __restrict__ src_e8m0,
                                        int8_t* __restrict__ dst_q,
                                        float* __restrict__ dst_s,
                                        int N, int I) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int g = blockIdx.y;
    if (row >= N) return;

    const size_t src_base = static_cast<size_t>(row) * I + static_cast<size_t>(g) * 128;
    const int sb = lane >> 3;
    const float es = gdp_i8::ue8m0_to_f32(src_e8m0[static_cast<size_t>(row) * (I / 32) + g * 4 + sb]);
    const uint32_t raw = reinterpret_cast<const uint32_t*>(src_fp8 + src_base)[lane];

    float v[4];
    v[0] = gdp_i8::fp8_e4m3fn_to_f32(static_cast<uint8_t>(raw & 0xFFu)) * es;
    v[1] = gdp_i8::fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw >> 8) & 0xFFu)) * es;
    v[2] = gdp_i8::fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw >> 16) & 0xFFu)) * es;
    v[3] = gdp_i8::fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw >> 24) & 0xFFu)) * es;

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float sc = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int col0 = g * 128 + lane * 4;
    dst_q[static_cast<size_t>(col0 + 0) * N + row] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[0] * inv))));
    dst_q[static_cast<size_t>(col0 + 1) * N + row] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[1] * inv))));
    dst_q[static_cast<size_t>(col0 + 2) * N + row] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[2] * inv))));
    dst_q[static_cast<size_t>(col0 + 3) * N + row] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[3] * inv))));
    if (lane == 0) dst_s[static_cast<size_t>(g) * N + row] = sc;
}

inline void quant_bf16_to_w2col_i8(const __nv_bfloat16* src, int8_t* dst_q, float* dst_s,
                                   int N, int I, cudaStream_t stream) {
    k_quant_bf16_to_w2col_i8<<<dim3((N + 3) / 4, I / 128), 128, 0, stream>>>(src, dst_q, dst_s, N, I);
}

inline void quant_fp8_to_w2col_i8(const uint8_t* src_fp8, const uint8_t* src_e8m0,
                                  int8_t* dst_q, float* dst_s, int N, int I, cudaStream_t stream) {
    k_quant_fp8_to_w2col_i8<<<dim3((N + 3) / 4, I / 128), 128, 0, stream>>>(src_fp8, src_e8m0, dst_q, dst_s, N, I);
}

// Sparse-column W2ColI8 decode: 4 deterministic K-splits x (N/128) row warps -> 96 warps for N=3072.
template <int M_ROWS>
__launch_bounds__(32, 16)
static __global__ void k_w2col_i8_sparse_decode(const __nv_bfloat16* __restrict__ A,
                                         const int8_t* __restrict__ W_q,
                                         const float* __restrict__ W_s,
                                         float* __restrict__ split_out,  // [K_SPLITS, M_ROWS, N]
                                         int N, int I, int k_splits) {
    const int nr = blockIdx.x;          // 0 .. N/128 - 1
    const int sp = blockIdx.y;          // 0 .. k_splits - 1
    const int lane = threadIdx.x;       // 0..31 -> 4 contiguous rows (char4 = 128B/warp)
    const int r0 = nr * 128 + lane * 4;
    const int n_chunks = I / 32;
    const int c_per = (n_chunks + k_splits - 1) / k_splits;
    const int g_beg = sp * c_per;
    const int g_end = min(n_chunks, g_beg + c_per);

    float acc0[M_ROWS], acc1[M_ROWS], acc2[M_ROWS], acc3[M_ROWS];
    #pragma unroll
    for (int m = 0; m < M_ROWS; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    for (int g = g_beg; g < g_end; ++g) {
        float xv[M_ROWS];
        bool nz = false;
        #pragma unroll
        for (int m = 0; m < M_ROWS; ++m) {
            float v = __bfloat162float(A[static_cast<size_t>(m) * I + g * 32 + lane]);
            xv[m] = v;
            nz = nz || (v != 0.0f);
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, nz);
        if (mask == 0u) continue;

        const float4 sc = reinterpret_cast<const float4*>(W_s + static_cast<size_t>(g >> 2) * N)[nr * 32 + lane];
        float t0[M_ROWS], t1[M_ROWS], t2[M_ROWS], t3[M_ROWS];
        #pragma unroll
        for (int m = 0; m < M_ROWS; ++m) { t0[m] = 0.0f; t1[m] = 0.0f; t2[m] = 0.0f; t3[m] = 0.0f; }

        while (mask != 0u) {
            const int c = __ffs(mask) - 1;
            mask &= mask - 1u;
            const char4 w = ldcs_c4(W_q + static_cast<size_t>(g * 32 + c) * N + r0);
            const float fw0 = static_cast<float>(w.x);
            const float fw1 = static_cast<float>(w.y);
            const float fw2 = static_cast<float>(w.z);
            const float fw3 = static_cast<float>(w.w);
            #pragma unroll
            for (int m = 0; m < M_ROWS; ++m) {
                const float x = __shfl_sync(0xFFFFFFFFu, xv[m], c);
                t0[m] = fmaf(fw0, x, t0[m]);
                t1[m] = fmaf(fw1, x, t1[m]);
                t2[m] = fmaf(fw2, x, t2[m]);
                t3[m] = fmaf(fw3, x, t3[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M_ROWS; ++m) {
            acc0[m] = fmaf(t0[m], sc.x, acc0[m]);
            acc1[m] = fmaf(t1[m], sc.y, acc1[m]);
            acc2[m] = fmaf(t2[m], sc.z, acc2[m]);
            acc3[m] = fmaf(t3[m], sc.w, acc3[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_ROWS; ++m) {
        float* dst = split_out + static_cast<size_t>(sp * M_ROWS + m) * N + r0;
        dst[0] = acc0[m]; dst[1] = acc1[m]; dst[2] = acc2[m]; dst[3] = acc3[m];
    }
}

template <typename OutT>
static __global__ void k_w2col_reduce_splits(const float* __restrict__ split_out,
                                      OutT* __restrict__ C,
                                      int M, int N, int k_splits) {
    const int r = blockIdx.x * 128 + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || r >= N) return;
    float s = 0.0f;
    for (int sp = 0; sp < k_splits; ++sp) {
        s += split_out[static_cast<size_t>(sp * M + m) * N + r];
    }
    if constexpr (sizeof(OutT) == 2) {
        C[static_cast<size_t>(m) * N + r] = __float2bfloat16(s);
    } else {
        C[static_cast<size_t>(m) * N + r] = s;
    }
}

// 1D coalesced dequant [I, N] INT8 -> [I, N] BF16 (no transpose; directly fed to cuBLAS OP_N x OP_N).
static __global__ void k_dequant_w2col_i8_to_bf16(const int8_t* __restrict__ W_q,
                                           const float* __restrict__ W_s,
                                           __nv_bfloat16* __restrict__ W_bf16,
                                           int N, int I) {
    const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total4 = static_cast<int64_t>(I) * (N / 4);
    if (idx4 >= total4) return;
    const int col = static_cast<int>(idx4 / (N / 4));
    const int r4 = static_cast<int>(idx4 % (N / 4));
    const char4 q = reinterpret_cast<const char4*>(W_q)[idx4];
    const float4 s = reinterpret_cast<const float4*>(W_s + static_cast<size_t>(col >> 7) * N)[r4];
    __nv_bfloat162 b01 = __floats2bfloat162_rn(static_cast<float>(q.x) * s.x, static_cast<float>(q.y) * s.y);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(static_cast<float>(q.z) * s.z, static_cast<float>(q.w) * s.w);
    uint2 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&b01);
    out_v.y = *reinterpret_cast<const uint32_t*>(&b23);
    reinterpret_cast<uint2*>(W_bf16)[idx4] = out_v;
}

template <typename OutT>
inline void linear_w2col_i8_sm86(cublasHandle_t handle,
                                 const __nv_bfloat16* A,
                                 const int8_t* W_q,
                                 const float* W_s,
                                 OutT* C,
                                 int M, int N, int I,
                                 void* scratch,
                                 cudaStream_t stream) {
    if (M <= 6) {
        constexpr int K_SPLITS = 4;
        float* split_buf = static_cast<float*>(scratch);
        dim3 grid(N / 128, K_SPLITS);
        switch (M) {
            case 1: k_w2col_i8_sparse_decode<1><<<grid, 32, 0, stream>>>(A, W_q, W_s, split_buf, N, I, K_SPLITS); break;
            case 2: k_w2col_i8_sparse_decode<2><<<grid, 32, 0, stream>>>(A, W_q, W_s, split_buf, N, I, K_SPLITS); break;
            case 3: k_w2col_i8_sparse_decode<3><<<grid, 32, 0, stream>>>(A, W_q, W_s, split_buf, N, I, K_SPLITS); break;
            case 4: k_w2col_i8_sparse_decode<4><<<grid, 32, 0, stream>>>(A, W_q, W_s, split_buf, N, I, K_SPLITS); break;
            case 5: k_w2col_i8_sparse_decode<5><<<grid, 32, 0, stream>>>(A, W_q, W_s, split_buf, N, I, K_SPLITS); break;
            case 6: k_w2col_i8_sparse_decode<6><<<grid, 32, 0, stream>>>(A, W_q, W_s, split_buf, N, I, K_SPLITS); break;
        }
        k_w2col_reduce_splits<OutT><<<dim3((N + 127) / 128, M), 128, 0, stream>>>(split_buf, C, M, N, K_SPLITS);
        return;
    }

    auto* W_bf16 = static_cast<__nv_bfloat16*>(scratch);
    const int64_t total4 = static_cast<int64_t>(I) * (N / 4);
    k_dequant_w2col_i8_to_bf16<<<static_cast<int>((total4 + 255) / 256), 256, 0, stream>>>(W_q, W_s, W_bf16, N, I);

    // W_bf16 is row-major [I, N] == col-major [N, I]. A is row-major [M, I] == col-major [I, M].
    // C_cm[N, M] = W_cm[N, I] * A_cm[I, M] -> OP_N, OP_N!
    const float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    cudaDataType_t out_type = (sizeof(OutT) == 2) ? CUDA_R_16BF : CUDA_R_32F;
    cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                 N, M, I,
                 &alpha,
                 W_bf16, CUDA_R_16BF, N,
                 A, CUDA_R_16BF, I,
                 &beta,
                 C, out_type, N,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

}  // namespace strata::nemochonk::sm86::sparse_w2
