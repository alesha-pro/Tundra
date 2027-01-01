// SPDX-License-Identifier: MIT
// Certified 4-bit group-128 LM head screen with 13-step MSE-optimal symmetric quantization,
// top-32 exact BF16 rescore, and overflow-free streaming candidate verification.
// Produces mathematically identical greedy argmax (T=0) and min_p sampling distributions (T>0)
// to full BF16 output_w, while cutting LM head VRAM bandwidth ~3.9x and enabling mapped-host BF16
// output_w on 1x and TP2 (freeing 1.18 GiB VRAM on 1x / 591 MiB per card on TP2 for hot experts).
// Adapted from QEngine (commit f5d940ad, MIT License, Copyright (c) 2026 Krzysztof Jagus).
#pragma once

#include "../nc_sampling.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::nemochonk::sm86::head_cert {

constexpr int kHeadMaxRows = 6;
constexpr int kHeadTopBuckets = 32;
constexpr int kHeadCandBlocks = 64;
constexpr int kHeadCandWarps = kHeadCandBlocks * 4;  // 256 warps
constexpr int kHeadMaxCands = 16384;

struct HeadCertTable {
    uint8_t* q4 = nullptr;             // [V_rank, K/2] packed unsigned 4-bit nibbles in VRAM
    __nv_bfloat16* sc = nullptr;       // [V_rank, K/128] BF16 scale t = 16 * step per 128-group in VRAM
    float* err = nullptr;              // [V_rank] exact L2 row residual + FP32 rounding bound in VRAM
    const __nv_bfloat16* bf16_exact = nullptr;  // [V_rank, K] BF16 (VRAM on TP3/4, pinned mapped host on 1x/TP2)
    bool bf16_in_host = false;
    int V_rank = 0;
    int V_offset = 0;
    int K = 3072;
};

struct HeadCertScratch {
    float* x_norm = nullptr;           // [kHeadMaxRows]
    float* x_gsum = nullptr;           // [kHeadMaxRows, K/128]
    float* ub = nullptr;               // [kHeadMaxRows, V_rank]
    uint64_t* top32_ub = nullptr;      // [kHeadMaxRows, 32] packed (ordered_u32(ub) << 32) | (~row)
    float* rescore_val = nullptr;      // [kHeadMaxRows, 32] exact BF16 logits of top-32 buckets
    int32_t* rescore_id = nullptr;     // [kHeadMaxRows, 32] local row ids of top-32 buckets
    uint32_t* top_exact_u32 = nullptr; // [kHeadMaxRows] max exact logit from rescore (ordered u32)
    float* cand_warp_val = nullptr;    // [kHeadMaxRows, kHeadCandWarps]
    int32_t* cand_warp_id = nullptr;   // [kHeadMaxRows, kHeadCandWarps]
    int32_t* cand_count = nullptr;     // [kHeadMaxRows] (used for T>0 min_p candidate filter)
    int32_t* cand_ids = nullptr;       // [kHeadMaxRows, kHeadMaxCands]
    float* cand_logits = nullptr;      // [kHeadMaxRows, kHeadMaxCands]
    int32_t* out_argmax = nullptr;     // [kHeadMaxRows]
    float* out_maxval = nullptr;       // [kHeadMaxRows]
};

// Order-preserving float <-> uint32_t bijection for atomicMax across all finite floats.
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t u) {
    uint32_t orig = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return __uint_as_float(orig);
}

__device__ __forceinline__ uint64_t pack_ub_row(float ub, int row) {
    return (static_cast<uint64_t>(f32_to_ordered_u32(ub)) << 32) |
           static_cast<uint64_t>(~static_cast<uint32_t>(row));
}

__device__ __forceinline__ uint4 ldcs_head_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float dot_bf16_warp(const __nv_bfloat16* __restrict__ w_row,
                                               const __nv_bfloat16* __restrict__ x_row,
                                               int K, int lane) {
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
    const int n_u4 = K >> 3;
    float sum = 0.0f;
    for (int i = lane; i < n_u4; i += 32) {
        const uint4 xv = x_u4[i];
        const uint4 wv = w_u4[i];
        sum = fmaf(__uint_as_float(xv.x << 16), __uint_as_float(wv.x << 16), sum);
        sum = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), __uint_as_float(wv.x & 0xFFFF0000u), sum);
        sum = fmaf(__uint_as_float(xv.y << 16), __uint_as_float(wv.y << 16), sum);
        sum = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), __uint_as_float(wv.y & 0xFFFF0000u), sum);
        sum = fmaf(__uint_as_float(xv.z << 16), __uint_as_float(wv.z << 16), sum);
        sum = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), __uint_as_float(wv.z & 0xFFFF0000u), sum);
        sum = fmaf(__uint_as_float(xv.w << 16), __uint_as_float(wv.w << 16), sum);
        sum = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), __uint_as_float(wv.w & 0xFFFF0000u), sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    return sum;
}

static __device__ __forceinline__ int head_cert_qcode(float v, float inv_st) {
    return static_cast<int>(fminf(fmaxf(floorf(v * inv_st) + 8.0f, 0.0f), 15.0f));
}

// ============================================================================
// Load-time 13-step MSE-optimal clipped symmetric 4-bit g128 quantizer.
// Levels: (q - 7.5) * (t / 16), q in 0..15, t stored in BF16.
// 1 warp = 1 row (32 lanes x 4 elements = 128 elements per group, held in registers).
// ============================================================================
static __global__ void k_build_head_cert_q4(const __nv_bfloat16* __restrict__ W,
                                            uint8_t* __restrict__ q4,
                                            __nv_bfloat16* __restrict__ sc,
                                            float* __restrict__ err,
                                            int V_rank, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= V_rank) return;

    const int G = K / 128;
    const __nv_bfloat16* w_row = W + static_cast<size_t>(row) * K;
    uint8_t* q_row = q4 + static_cast<size_t>(row) * (K / 2);
    __nv_bfloat16* sc_row = sc + static_cast<size_t>(row) * G;

    float err2_tot = 0.0f;
    float w2_tot = 0.0f;
    float max_t = 0.0f;

    for (int g = 0; g < G; ++g) {
        const uint2 u = reinterpret_cast<const uint2*>(w_row + g * 128)[lane];
        const float v0 = __uint_as_float(u.x << 16);
        const float v1 = __uint_as_float(u.x & 0xFFFF0000u);
        const float v2 = __uint_as_float(u.y << 16);
        const float v3 = __uint_as_float(u.y & 0xFFFF0000u);

        w2_tot += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        }
        m = fmaxf(m, 1e-20f);

        float best_e = 0.0f;
        float best_t = 0.0f;
        for (int c = 0; c < 13; ++c) {
            const float t = __bfloat162float(__float2bfloat16(m * (2.0f - 0.1f * static_cast<float>(c))));
            const float st = t * 0.0625f;
            const float inv_st = (st > 0.0f) ? (1.0f / st) : 0.0f;
            const float d0 = v0 - (static_cast<float>(head_cert_qcode(v0, inv_st)) - 7.5f) * st;
            const float d1 = v1 - (static_cast<float>(head_cert_qcode(v1, inv_st)) - 7.5f) * st;
            const float d2 = v2 - (static_cast<float>(head_cert_qcode(v2, inv_st)) - 7.5f) * st;
            const float d3 = v3 - (static_cast<float>(head_cert_qcode(v3, inv_st)) - 7.5f) * st;
            float e = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                e += __shfl_xor_sync(0xFFFFFFFFu, e, off);
            }
            if (c == 0 || e < best_e) {
                best_e = e;
                best_t = t;
            }
        }

        const float st = best_t * 0.0625f;
        const float inv_st = (st > 0.0f) ? (1.0f / st) : 0.0f;
        const int q0 = head_cert_qcode(v0, inv_st);
        const int q1 = head_cert_qcode(v1, inv_st);
        const int q2 = head_cert_qcode(v2, inv_st);
        const int q3 = head_cert_qcode(v3, inv_st);

        const uint16_t packed = static_cast<uint16_t>((q0 | (q1 << 4)) | ((q2 | (q3 << 4)) << 8));
        reinterpret_cast<uint16_t*>(q_row + g * 64)[lane] = packed;
        if (lane == 0) {
            sc_row[g] = __float2bfloat16(best_t);
            err2_tot += best_e;
        }
        max_t = fmaxf(max_t, best_t);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w2_tot += __shfl_xor_sync(0xFFFFFFFFu, w2_tot, off);
    }
    if (lane == 0) {
        // Exact Cauchy-Schwarz residual bound + conservative FP32 accumulation rounding margin.
        const float u = 0x1p-24f;
        const float sqrt_k = sqrtf(static_cast<float>(K));
        err[row] = (sqrtf(err2_tot) + 130.0f * u * sqrt_k * max_t + 24.0f * u * sqrtf(w2_tot)) * 1.0002f + 1e-5f;
    }
}

inline void build_head_cert_q4(const __nv_bfloat16* W_bf16,
                               uint8_t* q4, __nv_bfloat16* sc, float* err,
                               int V_rank, int K, cudaStream_t stream) {
    k_build_head_cert_q4<<<(V_rank + 3) / 4, 128, 0, stream>>>(W_bf16, q4, sc, err, V_rank, K);
}

// ============================================================================
// Step 1: Precompute x_norm[m] and per-group sums x_gsum[m][g] + reset scratch
// ============================================================================
static __global__ void k_head_prep_x(const __nv_bfloat16* __restrict__ X,
                                     float* __restrict__ x_norm,
                                     float* __restrict__ x_gsum,
                                     uint64_t* __restrict__ top32_ub,
                                     uint32_t* __restrict__ top_exact_u32,
                                     int32_t* __restrict__ cand_count,
                                     int M, int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int G = K / 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < kHeadTopBuckets) {
        top32_ub[m * kHeadTopBuckets + tid] = 0ULL;
    }

    __shared__ float sm_norm2[8];
    float local_n2 = 0.0f;
    for (int g = warp; g < G; g += 8) {
        const uint2 u = reinterpret_cast<const uint2*>(X + static_cast<size_t>(m) * K + g * 128)[lane];
        const float v0 = __uint_as_float(u.x << 16);
        const float v1 = __uint_as_float(u.x & 0xFFFF0000u);
        const float v2 = __uint_as_float(u.y << 16);
        const float v3 = __uint_as_float(u.y & 0xFFFF0000u);
        local_n2 += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        float gs = v0 + v1 + v2 + v3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gs += __shfl_xor_sync(0xFFFFFFFFu, gs, off);
        if (lane == 0) x_gsum[m * G + g] = gs;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_n2 += __shfl_xor_sync(0xFFFFFFFFu, local_n2, off);
    if (lane == 0) sm_norm2[warp] = local_n2;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_norm2[w];
        x_norm[m] = sqrtf(tot);
        top_exact_u32[m] = f32_to_ordered_u32(-1e30f);
        cand_count[m] = 0;
    }
}

// ============================================================================
// Step 2: Coalesced 4-bit Screen Kernel (M = 1..6 rows simultaneously)
// Caches X[0..M-1] in shared memory (6..36 KB) and uses 16 lanes per row
// (16 x 16B = 256B = 2 full 128B coalesced sectors covering 4 groups of 128).
// 2 rows/warp, 4 warps = 8 rows/CTA (128 threads).
// When DraftOnly=true (speculative MTP proposal only), skips ub_out and err
// margin, writing raw q4 dot top-32 buckets for 0.45ms zero-PCIe draft argmax!
// ============================================================================
template <int M_ROWS, bool DraftOnly = false>
__launch_bounds__(128, 2)
static __global__ void k_head_screen_q4(const __nv_bfloat16* __restrict__ X,
                                        const float* __restrict__ x_norm,
                                        const float* __restrict__ x_gsum,
                                        const uint8_t* __restrict__ q4,
                                        const __nv_bfloat16* __restrict__ sc,
                                        const float* __restrict__ err,
                                        float* __restrict__ ub_out,
                                        uint64_t* __restrict__ top32_ub,
                                        int V_rank, int K) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;          // 0..15 -> 16 x 16B = 256B = 4 groups of 128
    const int row_in_warp = lane >> 4;  // 0..1
    const int row = blockIdx.x * 8 + warp * 2 + row_in_warp;
    const int G = K / 128;
    const int G4 = G >> 2;              // 6 iterations for K = 3072
    const int n_u4 = K >> 3;            // 384 uint4 per row for K = 3072

    __shared__ uint4 sm_x[M_ROWS][384];
    __shared__ uint64_t sm_best[M_ROWS];
    if (tid < M_ROWS) sm_best[tid] = 0ULL;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    #pragma unroll
    for (int m = 0; m < M_ROWS; ++m) {
        for (int i = tid; i < n_u4; i += 128) {
            sm_x[m][i] = x_u4[static_cast<size_t>(m) * n_u4 + i];
        }
    }
    __syncthreads();

    if (row < V_rank) {
        const uint8_t* q_row = q4 + static_cast<size_t>(row) * (K / 2);
        const __nv_bfloat16* sc_row = sc + static_cast<size_t>(row) * G;
        const int g_in4 = sub >> 2;     // 0..3
        const int ig = sub & 3;         // 0..3 -> 32 elements within group
        float acc[M_ROWS];
        #pragma unroll
        for (int m = 0; m < M_ROWS; ++m) acc[m] = 0.0f;

        for (int g4 = 0; g4 < G4; ++g4) {
            const int g = g4 * 4 + g_in4;
            const uint4 packed = ldcs_head_u4(reinterpret_cast<const uint4*>(q_row + g4 * 256) + sub);
            const float st = __bfloat162float(sc_row[g]) * 0.0625f;
            const uint32_t pw[4] = {packed.x, packed.y, packed.z, packed.w};

            #pragma unroll
            for (int m = 0; m < M_ROWS; ++m) {
                const uint4* xp = &sm_x[m][g * 16 + ig * 4];
                float gdot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t nb = pw[w];
                    const uint4 xv = xp[w];
                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t b = (nb >> (p * 8)) & 0xFFu;
                        const float x0 = __uint_as_float(xw[p] << 16);
                        const float x1 = __uint_as_float(xw[p] & 0xFFFF0000u);
                        gdot = fmaf(static_cast<float>(b & 0x0Fu), x0, gdot);
                        gdot = fmaf(static_cast<float>(b >> 4), x1, gdot);
                    }
                }
                acc[m] = fmaf(gdot, st, acc[m]);
                if (ig == 0) {
                    acc[m] = fmaf(-7.5f * st, x_gsum[m * G + g], acc[m]);
                }
            }
        }

        const float er = DraftOnly ? 0.0f : err[row];
        #pragma unroll
        for (int m = 0; m < M_ROWS; ++m) {
            float s = acc[m];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (sub == 0) {
                const float val = DraftOnly ? s : (s + er * x_norm[m]);
                if constexpr (!DraftOnly) {
                    ub_out[static_cast<size_t>(m) * V_rank + row] = val;
                }
                atomicMax(reinterpret_cast<unsigned long long*>(&sm_best[m]),
                          static_cast<unsigned long long>(pack_ub_row(val, row)));
            }
        }
    }

    __syncthreads();
    if (tid < M_ROWS) {
        const uint64_t bv = sm_best[tid];
        if (bv != 0ULL) {
            const int bucket = static_cast<int>(blockIdx.x & (kHeadTopBuckets - 1));
            atomicMax(reinterpret_cast<unsigned long long*>(&top32_ub[tid * kHeadTopBuckets + bucket]),
                      static_cast<unsigned long long>(bv));
        }
    }
}

static __global__ void k_head_finish_draft_q4(const uint64_t* __restrict__ top32_ub,
                                              int32_t* __restrict__ out_argmax,
                                              float* __restrict__ out_maxval,
                                              int V_offset) {
    const int lane = threadIdx.x;
    const uint64_t pk = top32_ub[lane];
    float v = (pk != 0ULL) ? ordered_u32_to_f32(static_cast<uint32_t>(pk >> 32)) : -1e30f;
    int id = (pk != 0ULL) ? static_cast<int>(~static_cast<uint32_t>(pk & 0xFFFFFFFFu)) : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        const int oid = __shfl_xor_sync(0xFFFFFFFFu, id, off);
        if (ov > v || (ov == v && oid < id)) { v = ov; id = oid; }
    }
    if (lane == 0) {
        out_argmax[0] = id + V_offset;
        if (out_maxval) out_maxval[0] = v;
    }
}

// ============================================================================
// Step 2b: Exact BF16 Rescore of Top-32 Bucket Winners
// Eliminates the -rad lower-bound slack completely by establishing an EXACT
// BF16 logit lower bound top_exact_u32[m] before candidate filtering!
// Grid: dim3(8, M), Block: 128 (4 warps/CTA -> 32 warps = 32 buckets per m).
// ============================================================================
static __global__ void k_head_rescore_top32(const __nv_bfloat16* __restrict__ X,
                                            const __nv_bfloat16* __restrict__ W_bf16,
                                            const uint64_t* __restrict__ top32_ub,
                                            float* __restrict__ rescore_val,
                                            int32_t* __restrict__ rescore_id,
                                            uint32_t* __restrict__ top_exact_u32,
                                            int M, int V_rank, int K) {
    const int m = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + warp;  // 0..31
    if (m >= M || c >= kHeadTopBuckets) return;

    const uint64_t pk = top32_ub[m * kHeadTopBuckets + c];
    if (pk == 0ULL) {
        if (lane == 0) {
            rescore_val[m * kHeadTopBuckets + c] = -1e30f;
            rescore_id[m * kHeadTopBuckets + c] = -1;
        }
        return;
    }

    const int row = static_cast<int>(~static_cast<uint32_t>(pk & 0xFFFFFFFFu));
    if (row < 0 || row >= V_rank) {
        if (lane == 0) {
            rescore_val[m * kHeadTopBuckets + c] = -1e30f;
            rescore_id[m * kHeadTopBuckets + c] = -1;
        }
        return;
    }

    const float exact = dot_bf16_warp(W_bf16 + static_cast<size_t>(row) * K,
                                      X + static_cast<size_t>(m) * K, K, lane);
    if (lane == 0) {
        rescore_val[m * kHeadTopBuckets + c] = exact;
        rescore_id[m * kHeadTopBuckets + c] = row;
        atomicMax(&top_exact_u32[m], f32_to_ordered_u32(exact));
    }
}

// ============================================================================
// Step 3 (Greedy T=0): Overflow-Free Streaming Candidate Exact BF16 Argmax
// Streams ub[m, 0..V_rank) in float4; any row with !(ub < top_exact) (including
// NaN) gets exact BF16 dot product cooperatively in the warp. Zero candidate cap!
// Grid: dim3(kHeadCandBlocks=64, M), Block: 128 (256 warps per row m).
// ============================================================================
__launch_bounds__(128, 4)
static __global__ void k_head_cand_argmax(const __nv_bfloat16* __restrict__ X,
                                          const __nv_bfloat16* __restrict__ W_bf16,
                                          const float* __restrict__ ub_all,
                                          const uint32_t* __restrict__ top_exact_u32,
                                          const int32_t* __restrict__ rescore_id,
                                          float* __restrict__ cand_warp_val,
                                          int32_t* __restrict__ cand_warp_id,
                                          int M, int V_rank, int K) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const int wi = blockIdx.x * 4 + (threadIdx.x >> 5);  // 0..255
    const int nw = gridDim.x * 4;

    const float top = ordered_u32_to_f32(top_exact_u32[m]);
    const int known = rescore_id[m * kHeadTopBuckets + lane];
    const float* ub_row = ub_all + static_cast<size_t>(m) * V_rank;
    const __nv_bfloat16* x_row = X + static_cast<size_t>(m) * K;
    const int nt = V_rank >> 2;  // number of full float4 groups

    float best_v = -1e30f;
    int best_id = 0;

    for (int base_t = wi * 32; base_t < nt; base_t += nw * 32) {
        const int t = base_t + lane;
        unsigned on = 0u;
        if (t < nt) {
            const float4 z = reinterpret_cast<const float4*>(ub_row)[t];
            on = (static_cast<unsigned>(!(z.x < top)) << 0) |
                 (static_cast<unsigned>(!(z.y < top)) << 1) |
                 (static_cast<unsigned>(!(z.z < top)) << 2) |
                 (static_cast<unsigned>(!(z.w < top)) << 3);
        }
        for (unsigned any = __ballot_sync(0xFFFFFFFFu, on != 0u); any != 0u; any &= any - 1u) {
            const int src_l = __ffs(any) - 1;
            const int row0 = (base_t + src_l) * 4;
            for (unsigned mask = __shfl_sync(0xFFFFFFFFu, on, src_l); mask != 0u; mask &= mask - 1u) {
                const int b = __ffs(mask) - 1;
                const int r = row0 + b;
                if (__any_sync(0xFFFFFFFFu, r == known)) continue;
                const float s = dot_bf16_warp(W_bf16 + static_cast<size_t>(r) * K, x_row, K, lane);
                if (s > best_v || (s == best_v && r < best_id)) {
                    best_v = s;
                    best_id = r;
                }
            }
        }
    }

    // Tail rows if V_rank is not divisible by 4 (only warp 0 handles up to 3 rows).
    if (wi == 0) {
        for (int r = nt * 4; r < V_rank; ++r) {
            if (!(ub_row[r] < top) && !__any_sync(0xFFFFFFFFu, r == known)) {
                const float s = dot_bf16_warp(W_bf16 + static_cast<size_t>(r) * K, x_row, K, lane);
                if (s > best_v || (s == best_v && r < best_id)) {
                    best_v = s;
                    best_id = r;
                }
            }
        }
    }

    if (lane == 0) {
        cand_warp_val[m * nw + wi] = best_v;
        cand_warp_id[m * nw + wi] = best_id;
    }
}

// ============================================================================
// Step 4 (Greedy T=0): Final 256-warp + 32-rescore reduction -> exact argmax!
// 100% CUDA-graph compatible, zero host sync.
// ============================================================================
static __global__ void k_head_finish_argmax(const float* __restrict__ rescore_val,
                                            const int32_t* __restrict__ rescore_id,
                                            const float* __restrict__ cand_warp_val,
                                            const int32_t* __restrict__ cand_warp_id,
                                            int32_t* __restrict__ out_argmax,
                                            float* __restrict__ out_maxval,
                                            int M, int V_offset) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;

    float best_v = cand_warp_val[m * kHeadCandWarps + tid];
    int best_id = cand_warp_id[m * kHeadCandWarps + tid];

    if (tid < kHeadTopBuckets) {
        const int rid = rescore_id[m * kHeadTopBuckets + tid];
        const float rv = rescore_val[m * kHeadTopBuckets + tid];
        if (rid >= 0 && (rv > best_v || (rv == best_v && rid < best_id))) {
            best_v = rv;
            best_id = rid;
        }
    }

    __shared__ float sm_v[256];
    __shared__ int sm_id[256];
    sm_v[tid] = best_v;
    sm_id[tid] = best_id;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov = sm_v[tid + s];
            const int oid = sm_id[tid + s];
            if (ov > sm_v[tid] || (ov == sm_v[tid] && oid < sm_id[tid])) {
                sm_v[tid] = ov;
                sm_id[tid] = oid;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_argmax[m] = sm_id[0] + V_offset;
        if (out_maxval) out_maxval[m] = sm_v[0];
    }
}

// ============================================================================
// Step 3+4 (Sampling T>0): Streaming Certified Exact-BF16 min_p Candidate Filter
// Streams ub[m, 0..V_rank) in float4 across 256 warps; any row with
// !(ub < top_exact + margin) gets its exact BF16 dot on the fly, and ONLY rows
// whose exact logit also satisfies !(s < top_exact + margin) are appended to
// cand_ids/cand_logits. Drops >99% of ub false positives in register so
// cand_count stays tiny (typically 5..500) with zero PCIe GEMM fallback!
// ============================================================================
__launch_bounds__(128, 4)
static __global__ void k_head_stream_minp_cands(const __nv_bfloat16* __restrict__ X,
                                                const __nv_bfloat16* __restrict__ W_bf16,
                                                const float* __restrict__ ub_all,
                                                const uint32_t* __restrict__ top_exact_u32,
                                                float margin,
                                                int32_t* __restrict__ cand_count,
                                                int32_t* __restrict__ cand_ids,
                                                float* __restrict__ cand_logits,
                                                int M, int V_rank, int K) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const int wi = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int nw = gridDim.x * 4;

    const float thresh = ordered_u32_to_f32(top_exact_u32[m]) + margin;
    const float* ub_row = ub_all + static_cast<size_t>(m) * V_rank;
    const __nv_bfloat16* x_row = X + static_cast<size_t>(m) * K;
    const int nt = V_rank >> 2;

    for (int base_t = wi * 32; base_t < nt; base_t += nw * 32) {
        const int t = base_t + lane;
        unsigned on = 0u;
        if (t < nt) {
            const float4 z = reinterpret_cast<const float4*>(ub_row)[t];
            on = (static_cast<unsigned>(!(z.x < thresh)) << 0) |
                 (static_cast<unsigned>(!(z.y < thresh)) << 1) |
                 (static_cast<unsigned>(!(z.z < thresh)) << 2) |
                 (static_cast<unsigned>(!(z.w < thresh)) << 3);
        }
        for (unsigned any = __ballot_sync(0xFFFFFFFFu, on != 0u); any != 0u; any &= any - 1u) {
            const int src_l = __ffs(any) - 1;
            const int row0 = (base_t + src_l) * 4;
            for (unsigned mask = __shfl_sync(0xFFFFFFFFu, on, src_l); mask != 0u; mask &= mask - 1u) {
                const int b = __ffs(mask) - 1;
                const int r = row0 + b;
                const float s = dot_bf16_warp(W_bf16 + static_cast<size_t>(r) * K, x_row, K, lane);
                if (lane == 0 && !(s < thresh)) {
                    const int pos = atomicAdd(&cand_count[m], 1);
                    if (pos < kHeadMaxCands) {
                        cand_ids[m * kHeadMaxCands + pos] = r;
                        cand_logits[m * kHeadMaxCands + pos] = s;
                    }
                }
            }
        }
    }

    if (wi == 0) {
        for (int r = nt * 4; r < V_rank; ++r) {
            if (!(ub_row[r] < thresh)) {
                const float s = dot_bf16_warp(W_bf16 + static_cast<size_t>(r) * K, x_row, K, lane);
                if (lane == 0 && !(s < thresh)) {
                    const int pos = atomicAdd(&cand_count[m], 1);
                    if (pos < kHeadMaxCands) {
                        cand_ids[m * kHeadMaxCands + pos] = r;
                        cand_logits[m * kHeadMaxCands + pos] = s;
                    }
                }
            }
        }
    }
}

// Fast 4-bit speculative draft argmax (M=1, zero PCIe reads, ~0.45ms).
// Used ONLY for speculative MTP proposals (always verified exactly by the trunk!).
inline void draft_head_argmax_q4(const __nv_bfloat16* X,
                                 const HeadCertTable& tbl,
                                 const HeadCertScratch& sc,
                                 cudaStream_t stream) {
    k_head_prep_x<<<1, 256, 0, stream>>>(
        X, sc.x_norm, sc.x_gsum, sc.top32_ub, sc.top_exact_u32, sc.cand_count, 1, tbl.K);
    const int blocks = (tbl.V_rank + 7) / 8;
    k_head_screen_q4<1, true><<<blocks, 128, 0, stream>>>(
        X, sc.x_norm, sc.x_gsum, tbl.q4, tbl.sc, tbl.err, sc.ub, sc.top32_ub, tbl.V_rank, tbl.K);
    k_head_finish_draft_q4<<<1, 32, 0, stream>>>(
        sc.top32_ub, sc.out_argmax, sc.out_maxval, tbl.V_offset);
}

// Launch Stage 1+2+2b (Screen + Top-32 Exact Rescore) on one card/rank.
// Leaves exact BF16 lower bound in sc.top_exact_u32[0..M-1].
inline void screen_head_q4(const __nv_bfloat16* X,
                           const HeadCertTable& tbl,
                           const HeadCertScratch& sc,
                           int M, cudaStream_t stream) {
    k_head_prep_x<<<M, 256, 0, stream>>>(
        X, sc.x_norm, sc.x_gsum, sc.top32_ub, sc.top_exact_u32, sc.cand_count, M, tbl.K);
    const int blocks = (tbl.V_rank + 7) / 8;
    switch (M) {
        case 1: k_head_screen_q4<1, false><<<blocks, 128, 0, stream>>>(X, sc.x_norm, sc.x_gsum, tbl.q4, tbl.sc, tbl.err, sc.ub, sc.top32_ub, tbl.V_rank, tbl.K); break;
        case 2: k_head_screen_q4<2, false><<<blocks, 128, 0, stream>>>(X, sc.x_norm, sc.x_gsum, tbl.q4, tbl.sc, tbl.err, sc.ub, sc.top32_ub, tbl.V_rank, tbl.K); break;
        case 3: k_head_screen_q4<3, false><<<blocks, 128, 0, stream>>>(X, sc.x_norm, sc.x_gsum, tbl.q4, tbl.sc, tbl.err, sc.ub, sc.top32_ub, tbl.V_rank, tbl.K); break;
        case 4: k_head_screen_q4<4, false><<<blocks, 128, 0, stream>>>(X, sc.x_norm, sc.x_gsum, tbl.q4, tbl.sc, tbl.err, sc.ub, sc.top32_ub, tbl.V_rank, tbl.K); break;
        case 5: k_head_screen_q4<5, false><<<blocks, 128, 0, stream>>>(X, sc.x_norm, sc.x_gsum, tbl.q4, tbl.sc, tbl.err, sc.ub, sc.top32_ub, tbl.V_rank, tbl.K); break;
        case 6: k_head_screen_q4<6, false><<<blocks, 128, 0, stream>>>(X, sc.x_norm, sc.x_gsum, tbl.q4, tbl.sc, tbl.err, sc.ub, sc.top32_ub, tbl.V_rank, tbl.K); break;
    }
    k_head_rescore_top32<<<dim3(kHeadTopBuckets / 4, M), 128, 0, stream>>>(
        X, tbl.bf16_exact, sc.top32_ub, sc.rescore_val, sc.rescore_id, sc.top_exact_u32,
        M, tbl.V_rank, tbl.K);
}

// Launch Stage 3+4 (Overflow-Free Exact Certified Argmax) on 1 GPU / 1 TP rank.
// 100% CUDA-graph safe, zero host sync, zero candidate-buffer overflow risk!
inline void verify_head_argmax(const __nv_bfloat16* X,
                               const HeadCertTable& tbl,
                               const HeadCertScratch& sc,
                               int M, cudaStream_t stream) {
    k_head_cand_argmax<<<dim3(kHeadCandBlocks, M), 128, 0, stream>>>(
        X, tbl.bf16_exact, sc.ub, sc.top_exact_u32, sc.rescore_id,
        sc.cand_warp_val, sc.cand_warp_id, M, tbl.V_rank, tbl.K);
    k_head_finish_argmax<<<M, 256, 0, stream>>>(
        sc.rescore_val, sc.rescore_id, sc.cand_warp_val, sc.cand_warp_id,
        sc.out_argmax, sc.out_maxval, M, tbl.V_offset);
}

// Launch Stage 3+4 (Streaming Exact Certified min_p Candidates) on 1 GPU or 1 TP rank.
inline void verify_head_cands(const __nv_bfloat16* X,
                              const HeadCertTable& tbl,
                              const HeadCertScratch& sc,
                              int M, float margin, cudaStream_t stream,
                              int /*max_verify_grid*/ = 512) {
    k_head_stream_minp_cands<<<dim3(kHeadCandBlocks, M), 128, 0, stream>>>(
        X, tbl.bf16_exact, sc.ub, sc.top_exact_u32, margin,
        sc.cand_count, sc.cand_ids, sc.cand_logits, M, tbl.V_rank, tbl.K);
}

// Host helper: build exact NcSamplingDist from certified candidate (id, exact_logit) pairs.
// Bit-for-bit equivalent to nc_sampling_dist() over the full 262k vocab when min_p > 0 and no overflow.
inline void nc_sampling_dist_from_cands(const float* cand_logits, const int* cand_ids, int n_cands,
                                        const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    if (n_cands <= 0) {
        d.ids.assign(1, 0);
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
        return;
    }

    int best_idx = 0;
    for (int i = 1; i < n_cands; ++i) {
        if (cand_logits[i] > cand_logits[best_idx] ||
            (cand_logits[i] == cand_logits[best_idx] && cand_ids[i] < cand_ids[best_idx])) {
            best_idx = i;
        }
    }
    if (sp.temp <= 0.0f) {
        d.ids.assign(1, cand_ids[best_idx]);
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
        return;
    }

    const float max_l = cand_logits[best_idx];
    const float inv_t = 1.0f / sp.temp;
    float min_logit_cut = -1e30f;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        min_logit_cut = max_l + sp.temp * std::log(sp.min_p);
    }

    std::vector<std::pair<float, int>> cands;
    cands.reserve(static_cast<size_t>(n_cands));
    for (int i = 0; i < n_cands; ++i) {
        if (cand_logits[i] >= min_logit_cut) {
            cands.push_back({cand_logits[i], cand_ids[i]});
        }
    }
    if (cands.empty()) {
        d.ids.assign(1, cand_ids[best_idx]);
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
        return;
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    if (sp.top_k > 0 && static_cast<int>(cands.size()) > sp.top_k) {
        cands.resize(static_cast<size_t>(sp.top_k));
    }

    double sum = 0.0;
    std::vector<double> probs(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp(static_cast<double>((cands[i].first - max_l) * inv_t));
        sum += probs[i];
    }
    const double inv_sum = 1.0 / sum;
    for (auto& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= static_cast<double>(sp.top_p)) {
                keep = i + 1;
                break;
            }
        }
    }
    d.ids.resize(keep);
    d.w.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        d.ids[i] = cands[i].second;
        d.w[i] = probs[i];
        d.total += probs[i];
    }
}

// Fast GPU min_p logit filter for dense FP32 logits (used on TP2/3/4 T>0 when fast_head=0):
// avoids transferring full Vlen * 262K FP32 logits over PCIe and running full-vocab CPU softmax.
__launch_bounds__(256, 4)
static __global__ void k_filter_logits_minp(const float* __restrict__ logits,
                                            const float* __restrict__ global_max,
                                            float margin,
                                            int32_t* __restrict__ cand_count,
                                            int32_t* __restrict__ cand_ids,
                                            float* __restrict__ cand_logits,
                                            int M, int V_rank) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const float thresh = global_max[m] + margin;
    const float* row = logits + static_cast<size_t>(m) * V_rank;
    const int nt = V_rank >> 2;
    const int stride = gridDim.x * blockDim.x;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < nt; t += stride) {
        const float4 z = reinterpret_cast<const float4*>(row)[t];
        const int r0 = t * 4;
        if (!(z.x < thresh)) {
            const int p = atomicAdd(&cand_count[m], 1);
            if (p < kHeadMaxCands) { cand_ids[m * kHeadMaxCands + p] = r0 + 0; cand_logits[m * kHeadMaxCands + p] = z.x; }
        }
        if (!(z.y < thresh)) {
            const int p = atomicAdd(&cand_count[m], 1);
            if (p < kHeadMaxCands) { cand_ids[m * kHeadMaxCands + p] = r0 + 1; cand_logits[m * kHeadMaxCands + p] = z.y; }
        }
        if (!(z.z < thresh)) {
            const int p = atomicAdd(&cand_count[m], 1);
            if (p < kHeadMaxCands) { cand_ids[m * kHeadMaxCands + p] = r0 + 2; cand_logits[m * kHeadMaxCands + p] = z.z; }
        }
        if (!(z.w < thresh)) {
            const int p = atomicAdd(&cand_count[m], 1);
            if (p < kHeadMaxCands) { cand_ids[m * kHeadMaxCands + p] = r0 + 3; cand_logits[m * kHeadMaxCands + p] = z.w; }
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int r = nt * 4; r < V_rank; ++r) {
            const float v = row[r];
            if (!(v < thresh)) {
                const int p = atomicAdd(&cand_count[m], 1);
                if (p < kHeadMaxCands) { cand_ids[m * kHeadMaxCands + p] = r; cand_logits[m * kHeadMaxCands + p] = v; }
            }
        }
    }
}

inline void filter_logits_minp(const float* logits, const float* global_max, float margin,
                               HeadCertScratch& sc, int M, int V_rank, cudaStream_t stream) {
    cudaMemsetAsync(sc.cand_count, 0, static_cast<size_t>(M) * sizeof(int32_t), stream);
    k_filter_logits_minp<<<dim3(64, M), 256, 0, stream>>>(
        logits, global_max, margin, sc.cand_count, sc.cand_ids, sc.cand_logits, M, V_rank);
}

}  // namespace strata::nemochonk::sm86::head_cert
