// SPDX-License-Identifier: MIT
// engine/src/inkling2/cuda/ink_prefill_w4a8.cuh
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Opt-in (--fast-prefill) Ampere/Ada (sm_80..sm_89) W4A8 / W8A8 INT8 Tensor Core Prefill Engine:
//   1. Fused Block-32 W8A8 INT8 TC Dense GEMM (mma.m16n8k32.s32.s8.s8.s32) for planar Q8_0P & BF16 QKV/WO.
//   2. Single-launch SMEM-pipelined Grouped W4A8 / IQx-A8 INT8 TC MoE Prefill (all GSQ-RCO IQ/Q + NVFP4).
//   3. Fast INT8 TC Loop Controller cache (for FMT_F32 controllers) + pre-transposed FP16 rel_proj_T.
//   4. 12-warp GQA-3 FlashAttention-2 Prefill kernel (on-the-fly MMA rel-pos bias, zero d_rel_table traffic).
//
// Concise MIT attribution:
//   GQA-grouped 12-warp prefill FlashAttention-2 tiling and grouped MoE work-unit scheduling concepts
//   are adapted from bpx03/QEngine (MIT License); see notices/QENGINE-BPX03-MIT.txt.
#pragma once

#include "ink_attn.cuh"
#include "ink_cuda.cuh"
#include "ink_iq_grids.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::ink::fastpf {

// ============================================================================
// 0. Low-level helpers (branchless int8 sign/LUT, cp.async, ldmatrix, ex2)
// ============================================================================
__device__ __forceinline__ uint32_t ld2_a2(const uint8_t* p) {
    return (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p));
}
__device__ __forceinline__ uint32_t ld4_a2(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(q) | ((uint32_t)__ldg(q + 1) << 16);
}
__device__ __forceinline__ uint32_t iq_signs8(uint32_t s7) {
    return s7 | ((uint32_t)(__popc(s7) & 1) << 7);
}
// Branchless byte-wise negation of 4 unsigned magnitudes (0..62) by 4 sign bits s4 (bit k negates byte k).
__device__ __forceinline__ uint32_t apply_signs4(uint32_t u, uint32_t s4) {
    const uint32_t sb = (s4 & 1u) | ((s4 & 2u) << 7) | ((s4 & 4u) << 14) | ((s4 & 8u) << 21);
    const uint32_t m  = sb * 0xFFu;
    const uint32_t neg = __vsub4(0u, u);
    return (u & ~m) | (neg & m);
}
// IQ4_NL signed int8 lookup for 4 bytes (low or high nibble of each byte).
__device__ __forceinline__ uint32_t iq4nl_lut4_i8(uint32_t w, bool hi) {
    const uint32_t t = (hi ? (w >> 4) : w) & 0x0F0F0F0Fu;
    const uint32_t x = t | (t >> 4);
    const uint32_t sel = (x & 0xFFu) | ((x >> 8) & 0xFF00u);
    const uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;
    const uint32_t lo = __byte_perm(T0, T1, sel & 0x7777u);
    const uint32_t hv = __byte_perm(T2, T3, sel & 0x7777u);
    const uint32_t m  = ((t >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~m) | (hv & m);
}
// NVFP4 (e2m1 * 2 -> exact signed int8 in {-12..+12}) for 2 bytes = 4 nibbles (lo0, hi0, lo1, hi1).
__device__ __forceinline__ uint32_t sf4_2b_to_i8x4(uint32_t b2) {
    // Unpack 4 nibbles into 4 bytes: n0=b2[3:0], n1=b2[7:4], n2=b2[11:8], n3=b2[15:12]
    const uint32_t n4 = ((b2 & 0x000Fu))
                      | ((b2 & 0x00F0u) << 4)
                      | ((b2 & 0x0F00u) << 8)
                      | ((b2 & 0xF000u) << 12);
    const uint32_t mag = n4 & 0x07070707u;
    const uint32_t sel = (mag & 0x07u) | ((mag >> 4) & 0x0070u) | ((mag >> 8) & 0x0700u) | ((mag >> 12) & 0x7000u);
    const uint32_t mag_b = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t sb = ((n4 >> 3) & 0x01010101u);
    const uint32_t m  = sb * 0xFFu;
    return (mag_b & ~m) | (__vsub4(0u, mag_b) & m);
}
// IQ1_S / IQ1_M: 4 signed grid bytes in {-1,0,+1} -> 8*g + delta_i in {-9..+9}.
__device__ __forceinline__ uint32_t iq1_scale8_add(uint32_t g4, uint32_t delta4) {
    // Multiply each signed byte by 8 (left shift by 3, mask byte boundaries) and add delta_i (+1 or -1).
    const uint32_t g8 = (g4 << 3) & 0xF8F8F8F8u;
    return __vadd4(g8, delta4);
}
// Q2_0: 1 byte = 4 x 2-bit codes {0,1,2,3} -> 4 signed int8 in {-1,0,+1,+2}.
__device__ __forceinline__ uint32_t q2_0_1b_to_i8x4(uint32_t b) {
    const uint32_t c4 = (b & 3u) | (((b >> 2) & 3u) << 8) | (((b >> 4) & 3u) << 16) | (((b >> 6) & 3u) << 24);
    return __vsub4(c4, 0x01010101u);
}
__device__ __forceinline__ float iq1m_d_u2(uint32_t sc01, uint32_t sc23) {
    const uint16_t db = (uint16_t)(((sc01 >> 12) & 0xFu) | ((sc01 >> 24) & 0xF0u) |
                                   ((sc23 >> 4) & 0xF00u) | ((sc23 >> 16) & 0xF000u));
    return f16_to_f32(db);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cpa16_cg(void* s, const void* g, int src_bytes) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa), "l"(g), "r"(src_bytes));
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void ldm4_b16(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldm4t_b16(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
#endif

// ============================================================================
// 1. Block-32 Quantizers (Activations F32 -> Q8_B32, Weights BF16 -> Q8_0P, Ctrl F32 -> Q8ROW)
// ============================================================================
// 1 warp = 32 elements (1 quant block); 8 warps = 256 threads/CTA.
__global__ void __launch_bounds__(256) k_pf_quant_x_b32(
    const float* __restrict__ X,
    int8_t* __restrict__ xq,
    float* __restrict__ xsc,
    int M, int K) {
    const int nblk = K >> 5;
    const size_t blk = (size_t)blockIdx.x * 8u + (size_t)(threadIdx.x >> 5);
    const size_t total = (size_t)M * (size_t)nblk;
    if (blk >= total) return;
    const int lane = threadIdx.x & 31;
    const float v = X[blk * 32u + (size_t)lane];
    float am = warp_max(fabsf(v));
    const float sc  = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    if (lane == 0) xsc[blk] = sc;
    int qi = __float2int_rn(v * inv);
    qi = max(-127, min(127, qi));
    xq[blk * 32u + (size_t)lane] = (int8_t)qi;
}

// Quantize BF16 weight matrix [N, K] into planar Q8_0P (int8_t q[N, K] + uint16_t d[N, K/32]).
__global__ void __launch_bounds__(256) k_pf_quant_bf16_to_q8p(
    const __nv_bfloat16* __restrict__ W,
    int8_t* __restrict__ wq,
    uint16_t* __restrict__ wd,
    int N, int K) {
    const int nblk = K >> 5;
    const size_t blk = (size_t)blockIdx.x * 8u + (size_t)(threadIdx.x >> 5);
    const size_t total = (size_t)N * (size_t)nblk;
    if (blk >= total) return;
    const int lane = threadIdx.x & 31;
    const float v = __bfloat162float(W[blk * 32u + (size_t)lane]);
    float am = warp_max(fabsf(v));
    const float sc  = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    if (lane == 0) {
        const __half h = __float2half_rn(sc);
        wd[blk] = *reinterpret_cast<const uint16_t*>(&h);
    }
    int qi = __float2int_rn(v * inv);
    qi = max(-127, min(127, qi));
    wq[blk * 32u + (size_t)lane] = (int8_t)qi;
}

// Quantize F32 matrix [N, K] to FMT_Q8ROW ([N] float scales followed by [N, K] int8_t).
__global__ void __launch_bounds__(256) k_pf_quant_f32_to_q8row(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const float* sr = src + (size_t)row * K;
    float am = 0.0f;
    for (int i = tid; i < K; i += 256) am = fmaxf(am, fabsf(sr[i]));
    am = warp_max(am);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = am;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 8) ? sm[tid] : 0.0f;
        m = warp_max(m);
        if (tid == 0) sm[0] = m;
    }
    __syncthreads();
    const float amax = sm[0];
    const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) reinterpret_cast<float*>(dst)[row] = sc;
    int8_t* qr = reinterpret_cast<int8_t*>(dst + (size_t)N * sizeof(float)) + (size_t)row * K;
    for (int i = tid; i < K; i += 256) {
        int qi = __float2int_rn(sr[i] * inv);
        qr[i] = (int8_t)max(-127, min(127, qi));
    }
}

// Quantize BF16 matrix [N, K] to FMT_Q8ROW ([N] float scales followed by [N, K] int8_t).
__global__ void __launch_bounds__(256) k_pf_quant_bf16_to_q8row(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* sr = src + (size_t)row * K;
    float am = 0.0f;
    for (int i = tid; i < K; i += 256) am = fmaxf(am, fabsf(__bfloat162float(sr[i])));
    am = warp_max(am);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = am;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 8) ? sm[tid] : 0.0f;
        m = warp_max(m);
        if (tid == 0) sm[0] = m;
    }
    __syncthreads();
    const float amax = sm[0];
    const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) reinterpret_cast<float*>(dst)[row] = sc;
    int8_t* qr = reinterpret_cast<int8_t*>(dst + (size_t)N * sizeof(float)) + (size_t)row * K;
    for (int i = tid; i < K; i += 256) {
        int qi = __float2int_rn(__bfloat162float(sr[i]) * inv);
        qr[i] = (int8_t)max(-127, min(127, qi));
    }
}

// Transpose [16, 1024] F32 rel_logits_proj.proj -> [1024, 16] FP16 for on-the-fly MMA rel-pos bias.
__global__ void __launch_bounds__(256) k_pf_transpose_rel_proj_f16(
    const float* __restrict__ src,  // [16, 1024]
    __half* __restrict__ dst) {     // [1024, 16]
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= kInkRelExtent * kInkDRel) return;
    const int d = idx >> 4;
    const int c = idx & 15;
    dst[idx] = __float2half_rn(src[(size_t)c * kInkRelExtent + d]);
}

// Fast vectorized F32 -> FP16 conversion for FP16 TC MoE prefill activations.
__global__ void __launch_bounds__(256) k_pf_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t n_elems) {
    const size_t i = ((size_t)blockIdx.x * 256u + threadIdx.x) * 4u;
    if (i + 3u < n_elems) {
        const float4 v = *reinterpret_cast<const float4*>(src + i);
        *reinterpret_cast<__half2*>(dst + i + 0u) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(dst + i + 2u) = __floats2half2_rn(v.z, v.w);
    } else {
        for (size_t k = i; k < n_elems; ++k) dst[k] = __float2half_rn(src[k]);
    }
}

// Fast INT8 Tensor Core Loop-Controller Apply+Blend (BM=64 dims x BN=64 tokens, K=64 -> 16x fewer CTAs than tile16!).
// Computes gain/forget = gate_q8 @ W_g/f^T via mma.m16n8k32.s32.s8.s8.s32 and fuses residual blend in registers.
template <int N_CTRL>
__global__ void __launch_bounds__(256, 2) k_pf_ctrl_apply_q8_tc(
    const float* __restrict__ cur_in,      // [N_CTRL, M, D]
    const float* __restrict__ msg_in,      // [N_CTRL, M, D]
    const int32_t* __restrict__ gate_i32,  // [N_CTRL, M_pad, 64]
    const uint8_t* wd0, const uint8_t* wd1, const uint8_t* wd2,
    const float* __restrict__ x_sc,        // [N_CTRL, M]
    const uint8_t* wg0, const uint8_t* wg1, const uint8_t* wg2,
    const uint8_t* wf0, const uint8_t* wf1, const uint8_t* wf2,
    float* out0, float* out1, float* out2,
    int M, int M_pad, int D) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int c  = blockIdx.z;
    if (c >= N_CTRL) return;
    const int d0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..3 (16 dims/warp)
    const int wn   = warp & 1;   // 0..1 (32 tokens/warp)
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const uint8_t* wd_u = (c == 0) ? wd0 : ((c == 1) ? wd1 : wd2);
    const uint8_t* wg_u = (c == 0) ? wg0 : ((c == 1) ? wg1 : wg2);
    const uint8_t* wf_u = (c == 0) ? wf0 : ((c == 1) ? wf1 : wf2);
    float*         out  = (c == 0) ? out0 : ((c == 1) ? out1 : out2);
    const float*   wd_sc = reinterpret_cast<const float*>(wd_u);

    __shared__ alignas(16) int8_t s_wg[64][kInkGateRank];
    __shared__ alignas(16) int8_t s_wf[64][kInkGateRank];
    __shared__ alignas(16) int8_t s_gq[64][kInkGateRank];
    __shared__ float s_scg[64], s_scf[64], s_gsc[64];

    // 1. Load 64x64 bytes of wg & wf (256 threads x 16B = 4096B -> 1 uint4 each!)
    {
        const int r  = tid >> 2;        // 0..63
        const int q  = (tid & 3) * 16;  // 0, 16, 32, 48
        const int gd = d0 + r;
        if (gd < D) {
            *reinterpret_cast<uint4*>(&s_wg[r][q]) =
                __ldg(reinterpret_cast<const uint4*>(wg_u + (size_t)D * 4u + (size_t)gd * kInkGateRank + q));
            *reinterpret_cast<uint4*>(&s_wf[r][q]) =
                __ldg(reinterpret_cast<const uint4*>(wf_u + (size_t)D * 4u + (size_t)gd * kInkGateRank + q));
        } else {
            *reinterpret_cast<uint4*>(&s_wg[r][q]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_wf[r][q]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64) {
            s_scg[tid] = (d0 + tid < D) ? __ldg(reinterpret_cast<const float*>(wg_u) + d0 + tid) : 0.0f;
            s_scf[tid] = (d0 + tid < D) ? __ldg(reinterpret_cast<const float*>(wf_u) + d0 + tid) : 0.0f;
        }
    }

    // 2. Quantize 64 rows of gate_i32[c, m0..m0+63, 0..63] to int8 (4 threads/row x 16 elems/thread)
    // Run warp shuffles uniformly across all 32 lanes BEFORE any row-validity branch (prevents M % 8 != 0 deadlock).
    {
        const int r = tid >> 2;        // 0..63
        const int q = tid & 3;         // 0..3
        const int m = m0 + r;
        float fv[16];
        float am = 0.0f;
        if (m < M) {
            const int32_t* gp = gate_i32 + ((size_t)c * M_pad + m) * kInkGateRank + q * 16;
            const float*   ws = wd_sc + q * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                fv[i] = (float)gp[i] * ws[i];
                am = fmaxf(am, fabsf(fv[i]));
            }
        }
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
        if (m < M) {
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            int8_t* dst_q = &s_gq[r][q * 16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                dst_q[i] = (int8_t)max(-127, min(127, __float2int_rn(fv[i] * inv)));
            }
            if (q == 0) s_gsc[r] = (am > 0.0f) ? (am * (1.0f / 127.0f) * x_sc[(size_t)c * M + m]) : 0.0f;
        } else {
            *reinterpret_cast<uint4*>(&s_gq[r][q * 16]) = make_uint4(0u, 0u, 0u, 0u);
            if (q == 0) s_gsc[r] = 0.0f;
        }
    }
    __syncthreads();

    // 3. INT8 Tensor Core GEMM (2 k32 steps cover full K=64!)
    int32_t ag[4][4] = {}, af[4][4] = {};
    const int rm0 = wm * 16 + g;
    const int rm1 = rm0 + 8;
#pragma unroll
    for (int k32 = 0; k32 < 2; ++k32) {
        const int ko = k32 * 32;
        const uint32_t ag0 = *reinterpret_cast<const uint32_t*>(&s_wg[rm0][ko + t * 4]);
        const uint32_t ag1 = *reinterpret_cast<const uint32_t*>(&s_wg[rm1][ko + t * 4]);
        const uint32_t ag2 = *reinterpret_cast<const uint32_t*>(&s_wg[rm0][ko + 16 + t * 4]);
        const uint32_t ag3 = *reinterpret_cast<const uint32_t*>(&s_wg[rm1][ko + 16 + t * 4]);
        const uint32_t af0 = *reinterpret_cast<const uint32_t*>(&s_wf[rm0][ko + t * 4]);
        const uint32_t af1 = *reinterpret_cast<const uint32_t*>(&s_wf[rm1][ko + t * 4]);
        const uint32_t af2 = *reinterpret_cast<const uint32_t*>(&s_wf[rm0][ko + 16 + t * 4]);
        const uint32_t af3 = *reinterpret_cast<const uint32_t*>(&s_wf[rm1][ko + 16 + t * 4]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nr = wn * 32 + nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_gq[nr][ko + t * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_gq[nr][ko + 16 + t * 4]);
            mma_m16n8k32_s8(ag[nt], ag0, ag1, ag2, ag3, b0, b1);
            mma_m16n8k32_s8(af[nt], af0, af1, af2, af3, b0, b1);
        }
    }

    // 4. Epilogue: fused blend directly to out[m, d]
    const int r0 = d0 + rm0;
    const int r1 = d0 + rm1;
    const float sg0 = s_scg[rm0], sg1 = s_scg[rm1];
    const float sf0 = s_scf[rm0], sf1 = s_scf[rm1];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int rloc = wn * 32 + nt * 8 + 2 * t + q;
            const int m = m0 + rloc;
            if (m < M) {
                const float gs = s_gsc[rloc];
                const size_t idx_c = ((size_t)c * M + m) * D;
                const size_t idx_o = (size_t)m * D;
                if (r0 < D) {
                    out[idx_o + r0] = (1.0f - tanhf((float)af[nt][q] * sf0 * gs)) * cur_in[idx_c + r0]
                                    + tanhf((float)ag[nt][q] * sg0 * gs) * msg_in[idx_c + r0];
                }
                if (r1 < D) {
                    out[idx_o + r1] = (1.0f - tanhf((float)af[nt][2 + q] * sf1 * gs)) * cur_in[idx_c + r1]
                                    + tanhf((float)ag[nt][2 + q] * sg1 * gs) * msg_in[idx_c + r1];
                }
            }
        }
    }
#else
    (void)cur_in; (void)msg_in; (void)gate_i32; (void)wd0; (void)wd1; (void)wd2; (void)x_sc;
    (void)wg0; (void)wg1; (void)wg2; (void)wf0; (void)wf1; (void)wf2;
    (void)out0; (void)out1; (void)out2; (void)M; (void)M_pad; (void)D;
#endif
}

// ============================================================================
// 2. Fused Block-32 W8A8 INT8 Tensor Core Dense GEMM (284 TOPS on RTX 3090!)
//    Tile: BM=128 x BN=64 x BK=64 (2-stage cp.async pipeline, XOR-swizzled SMEM)
//    MODE 0: single output Y[M, N] (WO, K, V, or single slice)
//    MODE 1: fused QKV output (Q[3072], R[384], Gate[3072], K[1024], V[1024], Sink[24])
// ============================================================================
struct QkvOutPtrs {
    float* out_q;
    float* out_r;
    float* out_gate;
    float* out_k;
    float* out_v;
    float* out_sink;
    int n_total;
};

template <bool FUSED_QKV>
__global__ void __launch_bounds__(256, 2) k_pf_w8a8_q8p_gemm(
    const int8_t* __restrict__ wq,    // [N_total, K]
    const uint16_t* __restrict__ wd,  // [N_total, K/32]
    const int8_t* __restrict__ xq,    // [M, K]
    const float* __restrict__ xsc,    // [M, K/32]
    float* __restrict__ Y,            // MODE 0: [M, N]
    QkvOutPtrs qkv,                   // MODE 1: QKV split outputs
    int N, int M, int K, int row_off) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;

    __shared__ alignas(16) int8_t   s_w[2][BM][BK];
    __shared__ alignas(16) int8_t   s_x[2][BN][BK];
    __shared__ alignas(16) uint16_t s_dw[2][BM][2];
    __shared__ alignas(16) float    s_dx[2][BN][2];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;   // 0..3 -> 32 weight rows/warp (2 m16 tiles)
    const int wn   = warp & 1;    // 0..1 -> 32 tokens/warp (4 n8 tiles)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    const int m_blk = blockIdx.x * BM;
    const int n_blk = blockIdx.y * BN;
    const int n_kb  = K >> 5;
    const int n_st  = K >> 6;

    const int8_t*   wq_b = wq + (size_t)(row_off + m_blk) * K;
    const uint16_t* wd_b = wd + (size_t)(row_off + m_blk) * n_kb;

    auto issue_stage = [&](int st_idx, int buf) {
        const int k0  = st_idx * BK;
        const int kb0 = st_idx * 2;
        // 128 rows x 64B = 512 x 16B chunks -> 2 chunks/thread
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int q  = tid + i * 256;
            const int r  = q >> 2;
            const int c  = q & 3;   // 16B chunk 0..3
            const int sc = c ^ (r & 3);
            const bool ok = (m_blk + r) < N;
            cpa16_cg(&s_w[buf][r][sc * 16], wq_b + (size_t)(ok ? r : 0) * K + k0 + c * 16, ok ? 16 : 0);
        }
        // 64 tokens x 64B = 256 x 16B chunks -> 1 chunk/thread
        {
            const int r  = tid >> 2;
            const int c  = tid & 3;
            const int sc = c ^ (r & 3);
            const bool ok = (n_blk + r) < M;
            cpa16_cg(&s_x[buf][r][sc * 16], xq + (size_t)(ok ? (n_blk + r) : 0) * K + k0 + c * 16, ok ? 16 : 0);
        }
        if (tid < BM) {
            const bool ok = (m_blk + tid) < N;
            const uint32_t pair = ok ? *reinterpret_cast<const uint32_t*>(wd_b + (size_t)tid * n_kb + kb0) : 0u;
            s_dw[buf][tid][0] = (uint16_t)(pair & 0xFFFFu);
            s_dw[buf][tid][1] = (uint16_t)(pair >> 16);
        }
        if (tid < BN) {
            const bool ok = (n_blk + tid) < M;
            if (ok) {
                const float2 fp = *reinterpret_cast<const float2*>(xsc + (size_t)(n_blk + tid) * n_kb + kb0);
                s_dx[buf][tid][0] = fp.x;
                s_dx[buf][tid][1] = fp.y;
            } else {
                s_dx[buf][tid][0] = 0.0f;
                s_dx[buf][tid][1] = 0.0f;
            }
        }
        cpa_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.0f;

    if (n_st > 0) issue_stage(0, 0);

    for (int st_idx = 0; st_idx < n_st; ++st_idx) {
        const int cur = st_idx & 1;
        if (st_idx + 1 < n_st) {
            issue_stage(st_idx + 1, cur ^ 1);
            cpa_wait<1>();
        } else {
            cpa_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int c0 = kh * 2;
            const int c1 = kh * 2 + 1;
            uint32_t a[2][4];
            float dw0[2], dw1[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r0 = wm * 32 + mt * 16 + g;
                const int r1 = r0 + 8;
                const int s0a = (c0 ^ (r0 & 3)) * 16 + t * 4;
                const int s0b = (c1 ^ (r0 & 3)) * 16 + t * 4;
                const int s1a = (c0 ^ (r1 & 3)) * 16 + t * 4;
                const int s1b = (c1 ^ (r1 & 3)) * 16 + t * 4;
                a[mt][0] = *reinterpret_cast<const uint32_t*>(&s_w[cur][r0][s0a]);
                a[mt][1] = *reinterpret_cast<const uint32_t*>(&s_w[cur][r1][s1a]);
                a[mt][2] = *reinterpret_cast<const uint32_t*>(&s_w[cur][r0][s0b]);
                a[mt][3] = *reinterpret_cast<const uint32_t*>(&s_w[cur][r1][s1b]);
                dw0[mt] = f16_to_f32(s_dw[cur][r0][kh]);
                dw1[mt] = f16_to_f32(s_dw[cur][r1][kh]);
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nr = wn * 32 + nt * 8 + g;
                const int sxa = (c0 ^ (nr & 3)) * 16 + t * 4;
                const int sxb = (c1 ^ (nr & 3)) * 16 + t * 4;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][nr][sxa]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][nr][sxb]);
                const float dx0 = s_dx[cur][wn * 32 + nt * 8 + 2 * t + 0][kh];
                const float dx1 = s_dx[cur][wn * 32 + nt * 8 + 2 * t + 1][kh];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int32_t id[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(id, a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1);
                    acc[mt][nt][0] = fmaf(dw0[mt] * dx0, (float)id[0], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(dw0[mt] * dx1, (float)id[1], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(dw1[mt] * dx0, (float)id[2], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(dw1[mt] * dx1, (float)id[3], acc[mt][nt][3]);
                }
            }
        }
        if (st_idx + 1 < n_st) __syncthreads();
    }

    auto store_val = [&](int row_local, int tok, float val) {
        if (tok >= M || row_local >= N) return;
        if constexpr (!FUSED_QKV) {
            Y[(size_t)tok * N + row_local] = val;
        } else {
            const int gr = row_off + row_local;
            if (gr < 3072) {
                qkv.out_q[(size_t)tok * 3072 + gr] = val;
            } else if (gr < 3456) {
                qkv.out_r[(size_t)tok * 384 + (gr - 3072)] = val;
            } else if (gr < 6528) {
                qkv.out_gate[(size_t)tok * 3072 + (gr - 3456)] = val;
            } else if (gr < 7552) {
                qkv.out_k[(size_t)tok * 1024 + (gr - 6528)] = val;
            } else if (gr < 8576) {
                qkv.out_v[(size_t)tok * 1024 + (gr - 7552)] = val;
            } else if (gr < qkv.n_total && qkv.out_sink) {
                qkv.out_sink[(size_t)tok * 24 + (gr - 8576)] = val;
            }
        }
    };

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = m_blk + wm * 32 + mt * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int t0 = n_blk + wn * 32 + nt * 8 + 2 * t;
            store_val(r0, t0 + 0, acc[mt][nt][0]);
            store_val(r0, t0 + 1, acc[mt][nt][1]);
            store_val(r1, t0 + 0, acc[mt][nt][2]);
            store_val(r1, t0 + 1, acc[mt][nt][3]);
        }
    }
#else
    (void)wq; (void)wd; (void)xq; (void)xsc; (void)Y; (void)qkv; (void)N; (void)M; (void)K; (void)row_off;
#endif
}

inline void launch_w8a8_q8p_linear_preq(
    cudaStream_t st,
    const int8_t* wq, const uint16_t* wd,
    int N_out, int K,
    const int8_t* xq, const float* xsc,
    float* Y, int M) {
    QkvOutPtrs dummy{};
    dim3 gr((N_out + 127) / 128, (M + 63) / 64);
    k_pf_w8a8_q8p_gemm<false><<<gr, 256, 0, st>>>(wq, wd, xq, xsc, Y, dummy, N_out, M, K, 0);
}

inline void launch_w8a8_q8p_linear(
    cudaStream_t st,
    const int8_t* wq, const uint16_t* wd,
    int N_out, int K,
    const float* X, float* Y, int M,
    void* scratch_x) {
    int8_t* xq = reinterpret_cast<int8_t*>(scratch_x);
    const size_t xq_bytes = (((size_t)M * K) + 255u) & ~size_t(255u);
    float* xsc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch_x) + xq_bytes);
    const size_t nblk = (size_t)M * (size_t)(K >> 5);
    k_pf_quant_x_b32<<<(unsigned)((nblk + 7u) / 8u), 256, 0, st>>>(X, xq, xsc, M, K);
    launch_w8a8_q8p_linear_preq(st, wq, wd, N_out, K, xq, xsc, Y, M);
}

inline void launch_w8a8_bf16_linear_preq(
    cudaStream_t st,
    const __nv_bfloat16* W_bf16,
    int N_out, int K,
    const int8_t* xq, const float* xsc,
    float* Y, int M,
    void* scratch_w) {
    int8_t* wq = reinterpret_cast<int8_t*>(scratch_w);
    const size_t wq_bytes = (((size_t)N_out * K) + 255u) & ~size_t(255u);
    uint16_t* wd = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(scratch_w) + wq_bytes);
    const size_t wnblk = (size_t)N_out * (size_t)(K >> 5);
    k_pf_quant_bf16_to_q8p<<<(unsigned)((wnblk + 7u) / 8u), 256, 0, st>>>(W_bf16, wq, wd, N_out, K);
    launch_w8a8_q8p_linear_preq(st, wq, wd, N_out, K, xq, xsc, Y, M);
}

inline void launch_w8a8_bf16_linear(
    cudaStream_t st,
    const __nv_bfloat16* W_bf16,
    int N_out, int K,
    const float* X, float* Y, int M,
    void* scratch_x, void* scratch_w) {
    int8_t* xq = reinterpret_cast<int8_t*>(scratch_x);
    const size_t xq_bytes = (((size_t)M * K) + 255u) & ~size_t(255u);
    float* xsc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch_x) + xq_bytes);
    const size_t nblk = (size_t)M * (size_t)(K >> 5);
    k_pf_quant_x_b32<<<(unsigned)((nblk + 7u) / 8u), 256, 0, st>>>(X, xq, xsc, M, K);
    launch_w8a8_bf16_linear_preq(st, W_bf16, N_out, K, xq, xsc, Y, M, scratch_w);
}

inline void launch_w8a8_bf16_qkv(
    cudaStream_t st,
    const __nv_bfloat16* wq_w, const __nv_bfloat16* wr_w, const __nv_bfloat16* wgate_w,
    const __nv_bfloat16* wk_w, const __nv_bfloat16* wv_w,
    int n_q, int n_r, int n_kv, int K,
    const float* in_q, const float* in_k, const float* in_v, bool share_qkv,
    float* out_q, float* out_r, float* out_gate, float* out_k, float* out_v,
    int M, void* scratch_x, void* scratch_w) {
    int8_t* xq = reinterpret_cast<int8_t*>(scratch_x);
    const size_t xq_bytes = (((size_t)M * K) + 255u) & ~size_t(255u);
    float* xsc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch_x) + xq_bytes);
    const size_t nblk = (size_t)M * (size_t)(K >> 5);
    k_pf_quant_x_b32<<<(unsigned)((nblk + 7u) / 8u), 256, 0, st>>>(in_q, xq, xsc, M, K);
    launch_w8a8_bf16_linear_preq(st, wq_w,    n_q,  K, xq, xsc, out_q,    M, scratch_w);
    launch_w8a8_bf16_linear_preq(st, wr_w,    n_r,  K, xq, xsc, out_r,    M, scratch_w);
    launch_w8a8_bf16_linear_preq(st, wgate_w, n_q,  K, xq, xsc, out_gate, M, scratch_w);
    if (!share_qkv) {
        k_pf_quant_x_b32<<<(unsigned)((nblk + 7u) / 8u), 256, 0, st>>>(in_k, xq, xsc, M, K);
    }
    launch_w8a8_bf16_linear_preq(st, wk_w, n_kv, K, xq, xsc, out_k, M, scratch_w);
    if (!share_qkv) {
        k_pf_quant_x_b32<<<(unsigned)((nblk + 7u) / 8u), 256, 0, st>>>(in_v, xq, xsc, M, K);
    }
    launch_w8a8_bf16_linear_preq(st, wv_w, n_kv, K, xq, xsc, out_v, M, scratch_w);
}

inline int launch_w8a8_q8p_qkv(
    cudaStream_t st,
    const uint8_t* W, int N_pad, int K,
    const float* in_q, const float* in_k, const float* in_v, bool share_qkv,
    float* out_q, float* out_r, float* out_gate,
    float* out_k, float* out_v, float* out_sink,
    int M, void* scratch_x) {
    const bool has_q8_sink = (N_pad > 8576);
    const int n_q8_valid = has_q8_sink ? 8600 : 8576;
    const int8_t* wq = reinterpret_cast<const int8_t*>(W);
    const uint16_t* wd = reinterpret_cast<const uint16_t*>(W + (size_t)N_pad * K);

    int8_t* xq = reinterpret_cast<int8_t*>(scratch_x);
    const size_t xq_bytes = (((size_t)M * K) + 255u) & ~size_t(255u);
    float* xsc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch_x) + xq_bytes);
    const size_t nblk = (size_t)M * (size_t)(K >> 5);
    QkvOutPtrs qkv{out_q, out_r, out_gate, out_k, out_v, out_sink, n_q8_valid};

    k_pf_quant_x_b32<<<(unsigned)((nblk + 7u) / 8u), 256, 0, st>>>(in_q, xq, xsc, M, K);
    if (share_qkv) {
        dim3 gr((n_q8_valid + 127) / 128, (M + 63) / 64);
        k_pf_w8a8_q8p_gemm<true><<<gr, 256, 0, st>>>(wq, wd, xq, xsc, nullptr, qkv, n_q8_valid, M, K, 0);
    } else {
        // Q(3072) + R(384) + Gate(3072) = 6528 rows using in_q
        dim3 gr_q((6528 + 127) / 128, (M + 63) / 64);
        k_pf_w8a8_q8p_gemm<true><<<gr_q, 256, 0, st>>>(wq, wd, xq, xsc, nullptr, qkv, 6528, M, K, 0);
        if (has_q8_sink) {
            dim3 gr_s(1, (M + 63) / 64);
            k_pf_w8a8_q8p_gemm<true><<<gr_s, 256, 0, st>>>(wq, wd, xq, xsc, nullptr, qkv, 24, M, K, 8576);
        }
        // K(1024) using in_k
        k_pf_quant_x_b32<<<(unsigned)((nblk + 7u) / 8u), 256, 0, st>>>(in_k, xq, xsc, M, K);
        dim3 gr_k((1024 + 127) / 128, (M + 63) / 64);
        k_pf_w8a8_q8p_gemm<false><<<gr_k, 256, 0, st>>>(wq, wd, xq, xsc, out_k, qkv, 1024, M, K, 6528);
        // V(1024) using in_v
        k_pf_quant_x_b32<<<(unsigned)((nblk + 7u) / 8u), 256, 0, st>>>(in_v, xq, xsc, M, K);
        k_pf_w8a8_q8p_gemm<false><<<gr_k, 256, 0, st>>>(wq, wd, xq, xsc, out_v, qkv, 1024, M, K, 7552);
    }
    return has_q8_sink ? 1 : 0;
}

// ============================================================================
// 3. Single-Launch SMEM-Pipelined Grouped W4A8 / IQx-A8 INT8 TC MoE Prefill
//    Supports ALL GSQ-RCO GGUF types (16,17,18,19,20,21,22,23,29,42,8) & NVFP4 (FMT_SF4)!
//    Zero CPU syncs, zero decoded-weight VRAM staging, exact int8 weight mantissas!
// ============================================================================
template <int GT>
__device__ __forceinline__ void decode16_gguf_i8(
    const uint8_t* __restrict__ base,
    int phys_row, int K, int k32, int half,
    uint4& out_q16, float& out_sc) {
    if constexpr (GT == 22) {
        // IQ2_S: 82B/256, 2 scales per 32 elems (exact dual-half!)
        const int sb = k32 >> 3, sub = k32 & 7;
        const uint8_t* b = base + ((size_t)phys_row * (K >> 8) + (size_t)sb) * 82u;
        const float d = f16_to_f32((uint16_t)ld2_a2(b));
        const uint32_t sc = __ldg(b + 74 + sub);
        out_sc = d * (0.5f + (float)((sc >> (half * 4)) & 0xFu)) * 0.25f;
        const uint32_t qh = __ldg(b + 66 + sub);
        const int l0 = half * 2, l1 = l0 + 1;
        const uint32_t q0 = __ldg(b + 2 + 4 * sub + l0), sg0 = __ldg(b + 34 + 4 * sub + l0);
        const uint32_t q1 = __ldg(b + 2 + 4 * sub + l1), sg1 = __ldg(b + 34 + 4 * sub + l1);
        const uint64_t g0 = __ldg(kInkIq2SGrid + (q0 | ((qh << (8 - 2 * l0)) & 0x300u)));
        const uint64_t g1 = __ldg(kInkIq2SGrid + (q1 | ((qh << (8 - 2 * l1)) & 0x300u)));
        out_q16 = make_uint4(
            apply_signs4((uint32_t)g0, sg0 & 0xFu),
            apply_signs4((uint32_t)(g0 >> 32), sg0 >> 4),
            apply_signs4((uint32_t)g1, sg1 & 0xFu),
            apply_signs4((uint32_t)(g1 >> 32), sg1 >> 4));
    } else if constexpr (GT == 17) {
        // IQ2_XS: 74B/256, 2 scales per 32 elems
        const int sb = k32 >> 3, sub = k32 & 7;
        const uint8_t* b = base + ((size_t)phys_row * (K >> 8) + (size_t)sb) * 74u;
        const float d = f16_to_f32((uint16_t)ld2_a2(b));
        const uint32_t sc = __ldg(b + 66 + sub);
        out_sc = d * (0.5f + (float)((sc >> (half * 4)) & 0xFu)) * 0.25f;
        const int l0 = half * 2, l1 = l0 + 1;
        const uint32_t q0 = ld2_a2(b + 2 + 8 * sub + 2 * l0);
        const uint32_t q1 = ld2_a2(b + 2 + 8 * sub + 2 * l1);
        const uint64_t g0 = __ldg(kInkIq2XsGrid + (q0 & 511u));
        const uint64_t g1 = __ldg(kInkIq2XsGrid + (q1 & 511u));
        const uint32_t sg0 = iq_signs8(q0 >> 9), sg1 = iq_signs8(q1 >> 9);
        out_q16 = make_uint4(
            apply_signs4((uint32_t)g0, sg0 & 0xFu),
            apply_signs4((uint32_t)(g0 >> 32), sg0 >> 4),
            apply_signs4((uint32_t)g1, sg1 & 0xFu),
            apply_signs4((uint32_t)(g1 >> 32), sg1 >> 4));
    } else if constexpr (GT == 16) {
        // IQ2_XXS: 66B/256, 1 scale per 32 elems
        const int sb = k32 >> 3, sub = k32 & 7;
        const uint8_t* b = base + ((size_t)phys_row * (K >> 8) + (size_t)sb) * 66u;
        const float d = f16_to_f32((uint16_t)ld2_a2(b));
        const uint32_t aux = ld4_a2(b + 6 + 8 * sub);
        out_sc = d * (0.5f + (float)(aux >> 28)) * 0.25f;
        const int l0 = half * 2, l1 = l0 + 1;
        const uint64_t g0 = __ldg(kInkIq2XxsGrid + __ldg(b + 2 + 8 * sub + l0));
        const uint64_t g1 = __ldg(kInkIq2XxsGrid + __ldg(b + 2 + 8 * sub + l1));
        const uint32_t sg0 = iq_signs8((aux >> (7 * l0)) & 127u);
        const uint32_t sg1 = iq_signs8((aux >> (7 * l1)) & 127u);
        out_q16 = make_uint4(
            apply_signs4((uint32_t)g0, sg0 & 0xFu),
            apply_signs4((uint32_t)(g0 >> 32), sg0 >> 4),
            apply_signs4((uint32_t)g1, sg1 & 0xFu),
            apply_signs4((uint32_t)(g1 >> 32), sg1 >> 4));
    } else if constexpr (GT == 18) {
        // IQ3_XXS: 98B/256, 1 scale per 32 elems
        const int sb = k32 >> 3, sub = k32 & 7;
        const uint8_t* b = base + ((size_t)phys_row * (K >> 8) + (size_t)sb) * 98u;
        const float d = f16_to_f32((uint16_t)ld2_a2(b));
        const uint32_t aux = ld4_a2(b + 66 + 4 * sub);
        out_sc = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        const int l0 = half * 2, l1 = l0 + 1;
        const uint32_t q0 = ld2_a2(b + 2 + 8 * sub + 2 * l0);
        const uint32_t q1 = ld2_a2(b + 2 + 8 * sub + 2 * l1);
        const uint32_t sg0 = iq_signs8((aux >> (7 * l0)) & 127u);
        const uint32_t sg1 = iq_signs8((aux >> (7 * l1)) & 127u);
        out_q16 = make_uint4(
            apply_signs4(__ldg(kInkIq3XxsGrid + (q0 & 0xFFu)), sg0 & 0xFu),
            apply_signs4(__ldg(kInkIq3XxsGrid + (q0 >> 8)),    sg0 >> 4),
            apply_signs4(__ldg(kInkIq3XxsGrid + (q1 & 0xFFu)), sg1 & 0xFu),
            apply_signs4(__ldg(kInkIq3XxsGrid + (q1 >> 8)),    sg1 >> 4));
    } else if constexpr (GT == 21) {
        // IQ3_S: 110B/256, 1 scale per 32 elems
        const int sb = k32 >> 3, sub = k32 & 7;
        const uint8_t* b = base + ((size_t)phys_row * (K >> 8) + (size_t)sb) * 110u;
        const float d = f16_to_f32((uint16_t)ld2_a2(b));
        const uint32_t sc = (__ldg(b + 106 + (sub >> 1)) >> (4 * (sub & 1))) & 0xFu;
        out_sc = d * (float)(1 + 2 * (int)sc);
        const uint32_t qh = __ldg(b + 66 + sub);
        const int l0 = half * 2, l1 = l0 + 1;
        const uint32_t q0 = ld2_a2(b + 2 + 8 * sub + 2 * l0), sg0 = __ldg(b + 74 + 4 * sub + l0);
        const uint32_t q1 = ld2_a2(b + 2 + 8 * sub + 2 * l1), sg1 = __ldg(b + 74 + 4 * sub + l1);
        out_q16 = make_uint4(
            apply_signs4(__ldg(kInkIq3SGrid + ((q0 & 0xFFu) | ((qh << (8 - 2 * l0)) & 256u))), sg0 & 0xFu),
            apply_signs4(__ldg(kInkIq3SGrid + ((q0 >> 8)    | ((qh << (7 - 2 * l0)) & 256u))), sg0 >> 4),
            apply_signs4(__ldg(kInkIq3SGrid + ((q1 & 0xFFu) | ((qh << (8 - 2 * l1)) & 256u))), sg1 & 0xFu),
            apply_signs4(__ldg(kInkIq3SGrid + ((q1 >> 8)    | ((qh << (7 - 2 * l1)) & 256u))), sg1 >> 4));
    } else if constexpr (GT == 19) {
        // IQ1_S: 50B/256, 1 scale per 32 elems (8*(g + delta) in {-9..+9}, scale *= 0.125)
        const int sb = k32 >> 3, sub = k32 & 7;
        const uint8_t* b = base + ((size_t)phys_row * (K >> 8) + (size_t)sb) * 50u;
        const float d = f16_to_f32((uint16_t)ld2_a2(b));
        const uint32_t h = ld2_a2(b + 34 + 2 * sub);
        out_sc = d * (float)(2 * (int)((h >> 12) & 7u) + 1) * 0.125f;
        const uint32_t d4 = (h & 0x8000u) ? 0xFFFFFFFFu : 0x01010101u;
        const int l0 = half * 2, l1 = l0 + 1;
        const uint64_t g0 = __ldg(kInkIq1SGrid + (__ldg(b + 2 + 4 * sub + l0) | (((h >> (3 * l0)) & 7u) << 8)));
        const uint64_t g1 = __ldg(kInkIq1SGrid + (__ldg(b + 2 + 4 * sub + l1) | (((h >> (3 * l1)) & 7u) << 8)));
        out_q16 = make_uint4(
            iq1_scale8_add((uint32_t)g0, d4), iq1_scale8_add((uint32_t)(g0 >> 32), d4),
            iq1_scale8_add((uint32_t)g1, d4), iq1_scale8_add((uint32_t)(g1 >> 32), d4));
    } else if constexpr (GT == 29) {
        // IQ1_M: 56B/256, 2 scales per 32 elems
        const int sb = k32 >> 3, sub = k32 & 7;
        const uint8_t* b = base + ((size_t)phys_row * (K >> 8) + (size_t)sb) * 56u;
        const uint32_t sc01 = ld4_a2(b + 48), sc23 = ld4_a2(b + 52);
        const float d = iq1m_d_u2(sc01, sc23);
        const int sh = 16 * ((sub >> 1) & 1) + 6 * (sub & 1) + half * 3;
        out_sc = d * (float)(2 * (int)((((sub & 4) ? sc23 : sc01) >> sh) & 7u) + 1) * 0.125f;
        const uint32_t h16 = ld2_a2(b + 32 + 2 * sub);
        const int l0 = half * 2, l1 = l0 + 1;
        const uint32_t hn0 = (h16 >> (4 * l0)) & 0xFu, hn1 = (h16 >> (4 * l1)) & 0xFu;
        const uint32_t d40 = (hn0 & 8u) ? 0xFFFFFFFFu : 0x01010101u;
        const uint32_t d41 = (hn1 & 8u) ? 0xFFFFFFFFu : 0x01010101u;
        const uint64_t g0 = __ldg(kInkIq1SGrid + (__ldg(b + 4 * sub + l0) | ((hn0 & 7u) << 8)));
        const uint64_t g1 = __ldg(kInkIq1SGrid + (__ldg(b + 4 * sub + l1) | ((hn1 & 7u) << 8)));
        out_q16 = make_uint4(
            iq1_scale8_add((uint32_t)g0, d40), iq1_scale8_add((uint32_t)(g0 >> 32), d40),
            iq1_scale8_add((uint32_t)g1, d41), iq1_scale8_add((uint32_t)(g1 >> 32), d41));
    } else if constexpr (GT == 23) {
        // IQ4_XS: 136B/256, 1 scale per 32 elems
        const int sb = k32 >> 3, sub = k32 & 7;
        const uint8_t* b = base + ((size_t)phys_row * (K >> 8) + (size_t)sb) * 136u;
        const uint32_t h = ld4_a2(b), sl = ld4_a2(b + 4);
        const float d = f16_to_f32((uint16_t)(h & 0xFFFFu));
        const int ls = (int)((sl >> (4 * sub)) & 0xFu) | (int)(((h >> (16 + 2 * sub)) & 3u) << 4);
        out_sc = d * (float)(ls - 32);
        const bool hi = (half == 1);
        const uint8_t* qp = b + 8 + 16 * sub;
        out_q16 = make_uint4(
            iq4nl_lut4_i8(ld4_a2(qp + 0), hi),  iq4nl_lut4_i8(ld4_a2(qp + 4), hi),
            iq4nl_lut4_i8(ld4_a2(qp + 8), hi),  iq4nl_lut4_i8(ld4_a2(qp + 12), hi));
    } else if constexpr (GT == 20) {
        // IQ4_NL: 18B/32, 1 scale per 32 elems
        const uint8_t* b = base + ((size_t)phys_row * (K >> 5) + (size_t)k32) * 18u;
        out_sc = f16_to_f32((uint16_t)ld2_a2(b));
        const bool hi = (half == 1);
        out_q16 = make_uint4(
            iq4nl_lut4_i8(ld4_a2(b + 2),  hi), iq4nl_lut4_i8(ld4_a2(b + 6),  hi),
            iq4nl_lut4_i8(ld4_a2(b + 10), hi), iq4nl_lut4_i8(ld4_a2(b + 14), hi));
    } else if constexpr (GT == 42) {
        // Q2_0: 18B/64, 1 scale per 64 elems
        const uint8_t* b = base + ((size_t)phys_row * (K >> 6) + (size_t)(k32 >> 1)) * 18u;
        out_sc = f16_to_f32((uint16_t)ld2_a2(b));
        const uint32_t q4 = ld4_a2(b + 2 + (k32 & 1) * 8 + half * 4);
        out_q16 = make_uint4(
            q2_0_1b_to_i8x4(q4 & 0xFFu),
            q2_0_1b_to_i8x4((q4 >> 8) & 0xFFu),
            q2_0_1b_to_i8x4((q4 >> 16) & 0xFFu),
            q2_0_1b_to_i8x4(q4 >> 24));
    } else if constexpr (GT == 8) {
        // Q8_0: 34B/32, 1 scale per 32 elems
        const uint8_t* b = base + ((size_t)phys_row * (K >> 5) + (size_t)k32) * 34u;
        out_sc = f16_to_f32((uint16_t)ld2_a2(b));
        const uint8_t* qp = b + 2 + half * 16;
        out_q16 = make_uint4(ld4_a2(qp), ld4_a2(qp + 4), ld4_a2(qp + 8), ld4_a2(qp + 12));
    }
}

// Grouped W4A8 / IQx-A8 INT8 TC MoE kernel for GGUF experts (tile_rows = 64, BM = 128, BK = 32, 2-stage SMEM).
// GU=true: s_w[0..63] = Gate rows fb*64..+63, s_w[64..127] = Up rows 1152+fb*64..+63 -> zero-shuffle SITU epilogue!
// GU=false: s_w[0..127] = Down rows fb*128..+127 -> direct weighted scatter to y_pair! (BN=128, cp.async X + SB cache!)
template <bool GU, int GT>
__global__ void __launch_bounds__(256, 2) k_pf_moe_w4a8_gguf(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const int8_t* __restrict__ act_q,   // GU: [M, 2304]; DN: [P, 1152]
    const float* __restrict__ act_sc,   // GU: [M, 72];   DN: [P, 36]
    const float* __restrict__ topk_w,   // DN only
    float* __restrict__ out_buf) {      // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM   = 128;
    constexpr int BN   = 128;
    constexpr int K    = GU ? kInkHidden : kInkInter;
    constexpr int N32  = K >> 5;
    constexpr bool DUAL = (GT == 17 || GT == 22 || GT == 29);

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *tb.n_tiles) return;
    const int2 tl   = tb.tiles[tile_idx];
    const int e     = tl.x;
    const int row0  = tl.y;
    const int fb    = blockIdx.x;
    const InkExpertDev ex = experts[e];
    if (ex.tier > 1) return;
    const int nrows = min(BN, tb.off[e + 1] - row0);
    if (nrows <= 0) return;

    __shared__ alignas(16) int8_t  s_w[2][BM][48];
    __shared__ alignas(16) int8_t  s_x[2][BN][48];
    __shared__ alignas(16) float   s_wsc[2][BM][DUAL ? 2 : 1];
    __shared__ alignas(16) float   s_xsc[2][BN];
    __shared__ int32_t             s_row[BN];
    __shared__ float               s_rw[BN];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..3
    const int wn   = warp & 1;   // 0..1
    const int g    = lane >> 2;
    const int t    = lane & 3;

    if (tid < BN) {
        if (tid < nrows) {
            s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
            if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
        } else {
            s_row[tid] = -1;
            if constexpr (!GU) s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    const uint8_t* base = body + (GU ? sizeof(InkGgufExpertHeader) : (size_t)ex.dn_off);

    const int row_s = tid >> 1;   // 0..127
    const int half  = tid & 1;    // 0..1 (16 elems)
    const int phys_row = GU
        ? ((row_s < 64) ? (fb * 64 + row_s) : (kInkInter + fb * 64 + (row_s - 64)))
        : (fb * 128 + row_s);

    // Precompute activation pointers for cp.async (256 threads x 16B = 128 rows x 32B -> 1 cp.async/thread!)
    const int sr_x = s_row[row_s];
    const int8_t* xq_ptr  = (sr_x >= 0) ? (act_q + (size_t)sr_x * K + half * 16) : nullptr;
    const float*  xsc_ptr = (sr_x >= 0) ? (act_sc + (size_t)sr_x * N32) : nullptr;
    const int     x_src_b = (sr_x >= 0) ? 16 : 0;

    auto issue_x = [&](int k32, int buf) {
        cpa16_cg(&s_x[buf][row_s][half * 16], (sr_x >= 0) ? (xq_ptr + k32 * 32) : act_q, x_src_b);
        cpa_commit();
        if (half == 0) s_xsc[buf][row_s] = (sr_x >= 0) ? __ldg(xsc_ptr + k32) : 0.0f;
    };

    // Per-superblock register cache (eliminates 8x redundant global header loads for IQ1_S / IQ2_S!)
    float sb_d = 0.0f;
    uint32_t sb_qh0 = 0u, sb_qh1 = 0u, sb_sc0 = 0u, sb_sc1 = 0u;

    auto decode_w = [&](int k32, int buf) {
        uint4 w16;
        float wsc;
        if constexpr (GT == 19) {
            const int sb = k32 >> 3, sub = k32 & 7;
            const uint8_t* b = base + ((size_t)phys_row * (K >> 8) + (size_t)sb) * 50u;
            if (sub == 0) sb_d = f16_to_f32((uint16_t)ld2_a2(b));
            const uint32_t h = ld2_a2(b + 34 + 2 * sub);
            wsc = sb_d * (float)(2 * (int)((h >> 12) & 7u) + 1) * 0.125f;
            const uint32_t d4 = (h & 0x8000u) ? 0xFFFFFFFFu : 0x01010101u;
            const int l0 = half * 2, l1 = l0 + 1;
            const uint64_t g0 = __ldg(kInkIq1SGrid + (__ldg(b + 2 + 4 * sub + l0) | (((h >> (3 * l0)) & 7u) << 8)));
            const uint64_t g1 = __ldg(kInkIq1SGrid + (__ldg(b + 2 + 4 * sub + l1) | (((h >> (3 * l1)) & 7u) << 8)));
            w16 = make_uint4(
                iq1_scale8_add((uint32_t)g0, d4), iq1_scale8_add((uint32_t)(g0 >> 32), d4),
                iq1_scale8_add((uint32_t)g1, d4), iq1_scale8_add((uint32_t)(g1 >> 32), d4));
        } else if constexpr (GT == 22) {
            const int sb = k32 >> 3, sub = k32 & 7;
            const uint8_t* b = base + ((size_t)phys_row * (K >> 8) + (size_t)sb) * 82u;
            if (sub == 0) {
                sb_d   = f16_to_f32((uint16_t)ld2_a2(b));
                sb_qh0 = ld4_a2(b + 66); sb_qh1 = ld4_a2(b + 70);
                sb_sc0 = ld4_a2(b + 74); sb_sc1 = ld4_a2(b + 78);
            }
            const uint32_t sc = (((sub < 4) ? sb_sc0 : sb_sc1) >> ((sub & 3) * 8)) & 0xFFu;
            wsc = sb_d * (0.5f + (float)((sc >> (half * 4)) & 0xFu)) * 0.25f;
            const uint32_t qh = (((sub < 4) ? sb_qh0 : sb_qh1) >> ((sub & 3) * 8)) & 0xFFu;
            const int l0 = half * 2, l1 = l0 + 1;
            const uint32_t q0 = __ldg(b + 2 + 4 * sub + l0), sg0 = __ldg(b + 34 + 4 * sub + l0);
            const uint32_t q1 = __ldg(b + 2 + 4 * sub + l1), sg1 = __ldg(b + 34 + 4 * sub + l1);
            const uint64_t g0 = __ldg(kInkIq2SGrid + (q0 | ((qh << (8 - 2 * l0)) & 0x300u)));
            const uint64_t g1 = __ldg(kInkIq2SGrid + (q1 | ((qh << (8 - 2 * l1)) & 0x300u)));
            w16 = make_uint4(
                apply_signs4((uint32_t)g0, sg0 & 0xFu),
                apply_signs4((uint32_t)(g0 >> 32), sg0 >> 4),
                apply_signs4((uint32_t)g1, sg1 & 0xFu),
                apply_signs4((uint32_t)(g1 >> 32), sg1 >> 4));
        } else {
            decode16_gguf_i8<GT>(base, phys_row, K, k32, half, w16, wsc);
        }
        *reinterpret_cast<uint4*>(&s_w[buf][row_s][half * 16]) = w16;
        if constexpr (DUAL) {
            s_wsc[buf][row_s][half] = wsc;
        } else {
            if (half == 0) s_wsc[buf][row_s][0] = wsc;
        }
    };

    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.0f;

    const int n_live = nrows - wn * 64;
    const int n_nt   = (n_live <= 0) ? 0 : min(8, (n_live + 7) >> 3);

    // Prologue: stage 0
    issue_x(0, 0);
    decode_w(0, 0);
    cpa_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int k32 = 0; k32 < N32; ++k32) {
        const int cur = k32 & 1;
        // Start async DMA of next s_x tile BEFORE computing 16 MMAs!
        if (k32 + 1 < N32) issue_x(k32 + 1, cur ^ 1);

        if (n_nt > 0) {
            uint32_t a[2][4];
            float ws0_0[2], ws1_0[2], ws0_1[2], ws1_1[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r0 = GU ? (mt * 64 + wm * 16 + g) : (wm * 32 + mt * 16 + g);
                const int r1 = r0 + 8;
                a[mt][0] = *reinterpret_cast<const uint32_t*>(&s_w[cur][r0][t * 4]);
                a[mt][1] = *reinterpret_cast<const uint32_t*>(&s_w[cur][r1][t * 4]);
                a[mt][2] = *reinterpret_cast<const uint32_t*>(&s_w[cur][r0][16 + t * 4]);
                a[mt][3] = *reinterpret_cast<const uint32_t*>(&s_w[cur][r1][16 + t * 4]);
                ws0_0[mt] = s_wsc[cur][r0][0];
                ws1_0[mt] = s_wsc[cur][r1][0];
                if constexpr (DUAL) {
                    ws0_1[mt] = s_wsc[cur][r0][1];
                    ws1_1[mt] = s_wsc[cur][r1][1];
                }
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt >= n_nt) break;
                const int nr = wn * 64 + nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][nr][t * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][nr][16 + t * 4]);
                const float xs0 = s_xsc[cur][wn * 64 + nt * 8 + 2 * t + 0];
                const float xs1 = s_xsc[cur][wn * 64 + nt * 8 + 2 * t + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if constexpr (DUAL) {
                        int32_t lo[4] = {0, 0, 0, 0};
                        int32_t hi[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(lo, a[mt][0], a[mt][1], 0u, 0u, b0, 0u);
                        mma_m16n8k32_s8(hi, 0u, 0u, a[mt][2], a[mt][3], 0u, b1);
                        acc[mt][nt][0] = fmaf(xs0, fmaf(ws0_0[mt], (float)lo[0], ws0_1[mt] * (float)hi[0]), acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(xs1, fmaf(ws0_0[mt], (float)lo[1], ws0_1[mt] * (float)hi[1]), acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(xs0, fmaf(ws1_0[mt], (float)lo[2], ws1_1[mt] * (float)hi[2]), acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(xs1, fmaf(ws1_0[mt], (float)lo[3], ws1_1[mt] * (float)hi[3]), acc[mt][nt][3]);
                    } else {
                        int32_t id[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(id, a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1);
                        acc[mt][nt][0] = fmaf(ws0_0[mt] * xs0, (float)id[0], acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(ws0_0[mt] * xs1, (float)id[1], acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(ws1_0[mt] * xs0, (float)id[2], acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(ws1_0[mt] * xs1, (float)id[3], acc[mt][nt][3]);
                    }
                }
            }
        }
        if (k32 + 1 < N32) {
            decode_w(k32 + 1, cur ^ 1);
            cpa_wait<0>();
            __syncthreads();
        }
    }

    if (n_nt == 0) return;

    if constexpr (GU) {
        const float gs = hdr->gate_scale;
        const float us = hdr->up_scale;
        const int f0 = fb * 64 + wm * 16 + g;
        const int f1 = f0 + 8;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt >= n_nt) break;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int r = wn * 64 + nt * 8 + 2 * t + c;
                if (r < nrows) {
                    float* dst = out_buf + (size_t)(row0 + r) * kInkInter;
                    dst[f0] = situ_f32(acc[0][nt][c] * gs,     acc[1][nt][c] * us);
                    dst[f1] = situ_f32(acc[0][nt][2 + c] * gs, acc[1][nt][2 + c] * us);
                }
            }
        }
    } else {
        const float ds = hdr->dn_scale;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = fb * 128 + wm * 32 + mt * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt >= n_nt) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = wn * 64 + nt * 8 + 2 * t + c;
                    if (r < nrows) {
                        const float sc = ds * s_rw[r];
                        float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
                        dst[r0] = acc[mt][nt][c] * sc;
                        dst[r1] = acc[mt][nt][2 + c] * sc;
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_q; (void)act_sc; (void)topk_w; (void)out_buf;
#endif
}

// Grouped 3-stage cp.async FP16 Tensor Core MoE kernel for NVFP4 (FMT_ID=0) & MXFP8 (FMT_ID=1) experts!
// Adapted from bpx03/QEngine k_xg (MIT License): BM=128 x BN=128 x BK=64, 3-stage cp.async, exact FP16 MMA (0 loss!).
__device__ __forceinline__ uint32_t pf_hmul2u(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t pf_fp4h2(uint32_t b) {
    const uint32_t u = (b & 0xFu) | ((b & 0xF0u) << 12);
    return ((u & 0x00070007u) << 9) | ((u & 0x00080008u) << 12);
}
__device__ __forceinline__ uint32_t pf_fp8h2(uint32_t b) {
    const uint32_t u = __byte_perm(b, 0u, 0x7170);
    return ((u & 0x007f007fu) << 7) | ((u & 0x00800080u) << 8);
}
__device__ __forceinline__ uint32_t pf_mxs2(uint32_t s) {
    const uint32_t h = (s >= 101u && s <= 130u) ? ((s - 100u) << 10) : 0u;  // 2^(s - 115) in FP16
    return h | (h << 16);
}
__device__ __forceinline__ void cpa4_ca(void* s, const void* g) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(s));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sa), "l"(g));
}

template <int FMT_ID>
constexpr int pf_xg_stage_bytes() {
    // FMT_ID=0 (NVFP4): 128*32 code + 128*4 scale + 128*64*2 X = 20,992 B (3 stages = 62,976 B)
    // FMT_ID=1 (MXFP8): 128*64 code + 0 scale + 128*64*2 X = 24,576 B (3 stages = 73,728 B)
    return 128 * (FMT_ID ? 64 : 32) + (FMT_ID ? 0 : 128 * 4) + 128 * 64 * 2;
}

template <int FMT_ID, bool GU>
__global__ void __launch_bounds__(256, 1) k_pf_moe_fp16_sf4_mx8(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const __half* __restrict__ X,        // GU: [M, 2304] FP16; DN: [P, 1152] FP16
    const float* __restrict__ topk_w,    // DN only
    __half* __restrict__ h_out,          // GU: [P, 1152] FP16
    float* __restrict__ y_out) {         // DN: [P, 2304] FP32
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM  = 128;
    constexpr int BN  = 128;
    constexpr int BK  = 64;
    constexpr int NST = 3;
    constexpr int CB  = FMT_ID ? 64 : 32;
    constexpr int SB  = pf_xg_stage_bytes<FMT_ID>();
    constexpr int K   = GU ? kInkHidden : kInkInter;
    constexpr int N_ROWS = GU ? (2 * kInkInter) : kInkHidden;
    constexpr int NK  = K / BK;

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *tb.n_tiles) return;
    const int2 tl  = tb.tiles[tile_idx];
    const int e    = tl.x;
    const int row0 = tl.y;
    const int rb   = blockIdx.x * BM;
    const InkExpertDev ex = experts[e];
    const int want_fmt = FMT_ID ? FMT_MX8 : FMT_SF4;
    if (ex.tier > 1 || (GU ? (int)ex.gu_code : (int)ex.dn_code) != want_fmt) return;
    const int nrows = min(BN, tb.off[e + 1] - row0);
    if (nrows <= 0) return;

    extern __shared__ __align__(16) uint8_t xsm[];
    __shared__ int32_t s_pent[GU ? 1 : BN];
    __shared__ float   s_pw[GU ? 1 : BN];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp & 3;   // 0..3 (32 rows/warp)
    const int wn   = warp >> 2;  // 0..1 (64 tokens/warp)
    const int g    = lane >> 2;
    const int t    = lane & 3;

    if constexpr (!GU) {
        if (tid < BN && tid < nrows) {
            const int pe = __ldg(tb.pairs + row0 + tid);
            s_pent[tid] = pe;
            s_pw[tid]   = __ldg(topk_w + pe);
        }
    }

    const uint8_t* body = sec4_base + ex.body_off;
    float w_outer = 0.0625f;  // MXFP8: 2^-4
    if constexpr (FMT_ID == 0) {
        float hdr[4];
        memcpy(hdr, body, 16);
        w_outer = (GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3])) * 128.0f;  // 2^7 * global_scale
    }
    const size_t rbytes = FMT_ID ? (size_t)K : (size_t)(K / 2);
    const size_t sbytes = FMT_ID ? (size_t)(K / 32) : (size_t)(K / 16);
    const uint8_t* base_p = GU ? (FMT_ID ? body : (body + 16)) : (body + ex.dn_off);
    const uint8_t* base_s = base_p + (size_t)N_ROWS * rbytes;
    const uint8_t* cbase  = base_p + (size_t)rb * rbytes;
    const uint8_t* sbase  = base_s + (size_t)rb * sbytes;

    // Precompute X row pointers for 4 cp.async.cg loads per thread (256 threads x 4 x 16B = 128x64 FP16!)
    const int ch = tid & 7;
    const __half* xsrc[4];
    int xok[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = (tid >> 3) + 32 * i;
        xok[i] = (r < nrows) ? 16 : 0;
        const int src_r = (r < nrows) ? (GU ? __ldg(tb.tok_idx + row0 + r) : (row0 + r)) : 0;
        xsrc[i] = X + (size_t)src_r * K + ch * 8;
    }

    uint32_t mxc[2][2] = {}, mxn[2][2] = {};
    auto mxload = [&](int ks, uint32_t (&d)[2][2]) {
        if constexpr (FMT_ID == 1) {
            if (ks < NK) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        d[mt][h] = __ldg(reinterpret_cast<const uint16_t*>(
                            sbase + (size_t)(wm * 32 + mt * 16 + h * 8 + g) * sbytes + ks * 2));
                    }
                }
            }
        }
    };
    if constexpr (FMT_ID == 1) mxload(0, mxc);

    auto issue = [&](int ks) {
        if (ks < NK) {
            uint8_t* sw = xsm + (ks % NST) * SB;
            const int k0 = ks * BK;
            if constexpr (FMT_ID == 1) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int q = tid + 256 * i;
                    const int row = q >> 2, c = q & 3;
                    cpa16_cg(sw + row * CB + c * 16, cbase + (size_t)row * rbytes + k0 + c * 16, 16);
                }
            } else {
                const int row = tid >> 1, c = tid & 1;
                cpa16_cg(sw + row * CB + c * 16, cbase + (size_t)row * rbytes + (k0 >> 1) + c * 16, 16);
                if (tid < BM) cpa4_ca(sw + BM * CB + tid * 4, sbase + (size_t)tid * sbytes + (k0 >> 4));
            }
            uint8_t* sx = sw + BM * CB + (FMT_ID ? 0 : BM * 4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = (tid >> 3) + 32 * i;
                cpa16_cg(sx + r * 128 + ((ch ^ (r & 7)) << 4), xsrc[i] + k0, xok[i]);
            }
        }
        cpa_commit();
    };

#pragma unroll
    for (int s = 0; s < NST - 1; ++s) issue(s);

    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.0f;

    const int n_live = nrows - wn * 64;
    const int n_pairs = (n_live <= 0) ? 0 : min(4, (n_live + 15) >> 4);
    const __half2 k15 = __float2half2_rn(32768.0f);

#pragma unroll 1
    for (int ks = 0; ks < NK; ++ks) {
        cpa_wait<NST - 2>();
        __syncthreads();
        issue(ks + NST - 1);
        if constexpr (FMT_ID == 1) {
            if (ks > 0) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) { mxc[mt][0] = mxn[mt][0]; mxc[mt][1] = mxn[mt][1]; }
            }
            mxload(ks + 1, mxn);
        }
        if (n_pairs == 0) continue;

        const uint8_t* sw = xsm + (ks % NST) * SB;
        const uint8_t* sx = sw + BM * CB + (FMT_ID ? 0 : BM * 4);
        uint32_t scp[2][2][2];
        if constexpr (FMT_ID == 0) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t scw = *reinterpret_cast<const uint32_t*>(
                        sw + BM * CB + (wm * 32 + mt * 16 + h * 8 + g) * 4);
                    scp[mt][h][0] = pf_hmul2u(pf_fp8h2(scw),        *reinterpret_cast<const uint32_t*>(&k15));
                    scp[mt][h][1] = pf_hmul2u(pf_fp8h2(scw >> 16),  *reinterpret_cast<const uint32_t*>(&k15));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t af[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r0 = wm * 32 + mt * 16 + g;
                const int r1 = r0 + 8;
                if constexpr (FMT_ID == 0) {
                    const uint2 wa = *reinterpret_cast<const uint2*>(sw + r0 * CB + j * 8);
                    const uint2 wb = *reinterpret_cast<const uint2*>(sw + r1 * CB + j * 8);
                    const uint32_t s2a = __byte_perm(scp[mt][0][j >> 1], 0u, (j & 1) ? 0x3232 : 0x1010);
                    const uint32_t s2b = __byte_perm(scp[mt][1][j >> 1], 0u, (j & 1) ? 0x3232 : 0x1010);
                    af[mt][0] = pf_hmul2u(pf_fp4h2((wa.x >> (t * 8)) & 0xFFu), s2a);
                    af[mt][1] = pf_hmul2u(pf_fp4h2((wb.x >> (t * 8)) & 0xFFu), s2b);
                    af[mt][2] = pf_hmul2u(pf_fp4h2((wa.y >> (t * 8)) & 0xFFu), s2a);
                    af[mt][3] = pf_hmul2u(pf_fp4h2((wb.y >> (t * 8)) & 0xFFu), s2b);
                } else {
                    const uint32_t a0w = *reinterpret_cast<const uint16_t*>(sw + r0 * CB + j * 16 + 2 * t);
                    const uint32_t a1w = *reinterpret_cast<const uint16_t*>(sw + r1 * CB + j * 16 + 2 * t);
                    const uint32_t a2w = *reinterpret_cast<const uint16_t*>(sw + r0 * CB + j * 16 + 8 + 2 * t);
                    const uint32_t a3w = *reinterpret_cast<const uint16_t*>(sw + r1 * CB + j * 16 + 8 + 2 * t);
                    const uint32_t s2a = pf_mxs2((mxc[mt][0] >> ((j >> 1) * 8)) & 0xFFu);
                    const uint32_t s2b = pf_mxs2((mxc[mt][1] >> ((j >> 1) * 8)) & 0xFFu);
                    af[mt][0] = pf_hmul2u(pf_fp8h2(a0w), s2a);
                    af[mt][1] = pf_hmul2u(pf_fp8h2(a1w), s2b);
                    af[mt][2] = pf_hmul2u(pf_fp8h2(a2w), s2a);
                    af[mt][3] = pf_hmul2u(pf_fp8h2(a3w), s2b);
                }
            }
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) {
                if (pp >= n_pairs) break;
                const int mm = lane >> 3;
                const int r  = wn * 64 + 16 * pp + (mm >> 1) * 8 + (lane & 7);
                const int c  = (2 * j + (mm & 1)) ^ (r & 7);
                uint32_t b0, b1, b2, b3;
                ldm4_b16(b0, b1, b2, b3, sx + r * 128 + (c << 4));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_m16n8k16_f16(acc[mt][2 * pp],     af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1);
                    mma_m16n8k16_f16(acc[mt][2 * pp + 1], af[mt][0], af[mt][1], af[mt][2], af[mt][3], b2, b3);
                }
            }
        }
    }

    if (n_pairs == 0) return;

    if constexpr (GU) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int f0 = (rb + wm * 32 + mt * 16 + g) >> 1;
            const int f1 = f0 + 4;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt >= n_pairs * 2) break;
                const float u0 = __shfl_down_sync(0xFFFFFFFFu, acc[mt][nt][0], 4);
                const float u1 = __shfl_down_sync(0xFFFFFFFFu, acc[mt][nt][1], 4);
                const float u2 = __shfl_down_sync(0xFFFFFFFFu, acc[mt][nt][2], 4);
                const float u3 = __shfl_down_sync(0xFFFFFFFFu, acc[mt][nt][3], 4);
                if ((g & 1) == 0) {
                    const int rA = wn * 64 + nt * 8 + 2 * t;
                    const int rB = rA + 1;
                    if (rA < nrows) {
                        __half* dst = h_out + (size_t)(row0 + rA) * kInkInter;
                        dst[f0] = __float2half_rn(situ_f32(acc[mt][nt][0] * w_outer, u0 * w_outer));
                        dst[f1] = __float2half_rn(situ_f32(acc[mt][nt][2] * w_outer, u2 * w_outer));
                    }
                    if (rB < nrows) {
                        __half* dst = h_out + (size_t)(row0 + rB) * kInkInter;
                        dst[f0] = __float2half_rn(situ_f32(acc[mt][nt][1] * w_outer, u1 * w_outer));
                        dst[f1] = __float2half_rn(situ_f32(acc[mt][nt][3] * w_outer, u3 * w_outer));
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = rb + wm * 32 + mt * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt >= n_pairs * 2) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = wn * 64 + nt * 8 + 2 * t + c;
                    if (r < nrows) {
                        const float sc = w_outer * s_pw[r];
                        float* dst = y_out + (size_t)s_pent[r] * kInkHidden;
                        dst[r0] = acc[mt][nt][c] * sc;
                        dst[r1] = acc[mt][nt][2 + c] * sc;
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)X; (void)topk_w; (void)h_out; (void)y_out;
#endif
}

template <int FMT_ID, bool GU>
inline void launch_pf_moe_fp16_sf4_mx8(
    dim3 gr, cudaStream_t st,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const __half* X, const float* topk_w, __half* h_out, float* y_out) {
    constexpr int kSmem = 3 * pf_xg_stage_bytes<FMT_ID>();
    static bool smem_set[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int di = (dev >= 0 && dev < 8) ? dev : 0;
    if (!smem_set[di]) {
        cudaFuncSetAttribute(k_pf_moe_fp16_sf4_mx8<FMT_ID, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        smem_set[di] = true;
    }
    k_pf_moe_fp16_sf4_mx8<FMT_ID, GU><<<gr, 256, kSmem, st>>>(sec4_base, experts, tb, X, topk_w, h_out, y_out);
}

inline bool w4a8_gguf_type_ok(uint32_t t) {
    switch (t) {
        case 8: case 16: case 17: case 18: case 19:
        case 20: case 21: case 22: case 23: case 29: case 42:
            return true;
        default:
            return false;
    }
}

template <bool GU>
inline bool launch_moe_w4a8_gguf_one(
    dim3 gr, cudaStream_t st, uint32_t t,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const int8_t* act_q, const float* act_sc, const float* topk_w, float* out_buf) {
    switch (t) {
        case 16: k_pf_moe_w4a8_gguf<GU, 16><<<gr, 256, 0, st>>>(sec4_base, experts, tb, act_q, act_sc, topk_w, out_buf); return true;
        case 17: k_pf_moe_w4a8_gguf<GU, 17><<<gr, 256, 0, st>>>(sec4_base, experts, tb, act_q, act_sc, topk_w, out_buf); return true;
        case 18: k_pf_moe_w4a8_gguf<GU, 18><<<gr, 256, 0, st>>>(sec4_base, experts, tb, act_q, act_sc, topk_w, out_buf); return true;
        case 19: k_pf_moe_w4a8_gguf<GU, 19><<<gr, 256, 0, st>>>(sec4_base, experts, tb, act_q, act_sc, topk_w, out_buf); return true;
        case 20: k_pf_moe_w4a8_gguf<GU, 20><<<gr, 256, 0, st>>>(sec4_base, experts, tb, act_q, act_sc, topk_w, out_buf); return true;
        case 21: k_pf_moe_w4a8_gguf<GU, 21><<<gr, 256, 0, st>>>(sec4_base, experts, tb, act_q, act_sc, topk_w, out_buf); return true;
        case 22: k_pf_moe_w4a8_gguf<GU, 22><<<gr, 256, 0, st>>>(sec4_base, experts, tb, act_q, act_sc, topk_w, out_buf); return true;
        case 23: k_pf_moe_w4a8_gguf<GU, 23><<<gr, 256, 0, st>>>(sec4_base, experts, tb, act_q, act_sc, topk_w, out_buf); return true;
        case 29: k_pf_moe_w4a8_gguf<GU, 29><<<gr, 256, 0, st>>>(sec4_base, experts, tb, act_q, act_sc, topk_w, out_buf); return true;
        case 42: k_pf_moe_w4a8_gguf<GU, 42><<<gr, 256, 0, st>>>(sec4_base, experts, tb, act_q, act_sc, topk_w, out_buf); return true;
        case 8:  k_pf_moe_w4a8_gguf<GU, 8> <<<gr, 256, 0, st>>>(sec4_base, experts, tb, act_q, act_sc, topk_w, out_buf); return true;
        default: return false;
    }
}

// ============================================================================
// 4. 12-Warp GQA-3 FlashAttention-2 Prefill Kernel (adapted from QEngine k_pattn, MIT)
//    1 CTA = 1 KV head x 64 query rows x 3 Q heads (3x less KV loads than 1-Q-head CTA!)
//    Computes rel-pos bias G = R @ projT on-the-fly in Tensor Cores (zero d_rel_table DRAM!).
// ============================================================================
constexpr int kPaKt  = 32;
constexpr int kPaLd  = kInkHeadDim + 8;   // 136
constexpr int kPaGw  = 48;                // 16 + 32 distances per warp
constexpr int kPaSmemBytes = 2 * 2 * kPaKt * kPaLd * 2 + 12 * 16 * kPaGw * 4;  // 71,680 B

template <bool IS_SWA, bool HAS_HOST = false>
__global__ void __launch_bounds__(384, 1) k_pf_attn_gqa3(
    const float* __restrict__ q,           // [M, 24, 128]
    const float* __restrict__ r,           // [M, 24, 16]
    const __half* __restrict__ projT,      // [1024, 16] FP16
    const float* __restrict__ sinks,       // [M, 24]
    const float* __restrict__ gate_attn,   // [M, 24, 128]
    InkKvVisitDesc kv,
    int slot0, int p0, int M,
    int kv_head_off,                       // 0 on 1-card, 4 on TP2 rank 1 (for Q/R/sinks/gate slicing)
    int n_q_heads_local,                   // 24 on 1-card, 12 on TP2
    float* __restrict__ out) {             // [M, n_q_heads_local, 128]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ __align__(16) uint8_t pasm[];
    __half* kvs = reinterpret_cast<__half*>(pasm);   // [2][2][32][136]
    float*  Gs  = reinterpret_cast<float*>(pasm + 2 * 2 * kPaKt * kPaLd * 2);

    const int qb  = (int)gridDim.x - 1 - (int)blockIdx.x;  // longest causal tiles first
    const int kvh = (int)blockIdx.y;                       // local KV head index (0..7 or 0..3)
    const int tid = threadIdx.x;
    const int w   = tid >> 5;                              // 0..11
    const int lane = tid & 31;
    const int g   = lane >> 2;                             // 0..7
    const int t   = lane & 3;                              // 0..3
    const int hq  = kvh * 3 + (w >> 2);                    // local Q head (0..n_q_heads_local-1)
    const int rq  = qb * 64 + (w & 3) * 16;
    float* G = Gs + w * 16 * kPaGw;

    constexpr float kL2e = 1.4426950408889634f;
    constexpr float kQsc = 0.08838834764831845f * kL2e;
    auto h2pack = [](float a, float b) -> uint32_t {
        const __half2 v = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&v);
    };

    uint32_t qa[8][4];
    {
        const int tA0 = rq + g, tB0 = tA0 + 8;
        const bool vA0 = (tA0 < M), vB0 = (tB0 < M);
        const float* qA = q + ((size_t)(vA0 ? tA0 : 0) * n_q_heads_local + hq) * kInkHeadDim;
        const float* qB = q + ((size_t)(vB0 ? tB0 : 0) * n_q_heads_local + hq) * kInkHeadDim;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int c = 16 * s + 2 * t;
            qa[s][0] = vA0 ? h2pack(qA[c] * kQsc,     qA[c + 1] * kQsc) : 0u;
            qa[s][1] = vB0 ? h2pack(qB[c] * kQsc,     qB[c + 1] * kQsc) : 0u;
            qa[s][2] = vA0 ? h2pack(qA[c + 8] * kQsc, qA[c + 9] * kQsc) : 0u;
            qa[s][3] = vB0 ? h2pack(qB[c + 8] * kQsc, qB[c + 9] * kQsc) : 0u;
        }
    }

    const int P0    = p0 + qb * 64;
    const int qlast = min(p0 + M - 1, P0 + 63);
    const int kbeg  = IS_SWA ? max(0, P0 - (kInkSwaWin - 1)) : 0;
    const int ntile = (qlast - kbeg) / kPaKt + 1;

    // Load 32 keys x 128 dims of K and V into buffer `buf` (1024 x 4-elem chunks across 384 threads -> 3 iters/thread).
    // Notice: 32 keys x 32 lanes (4 elems each) = 1024 chunks for K + 1024 for V -> each thread loads up to 3 (key, lane) pairs!
    auto load_kv_tile = [&](int it, int buf) {
        const int K0 = kbeg + it * kPaKt;
        __half* ks = kvs + (buf * 2 + 0) * kPaKt * kPaLd;
        __half* vs = kvs + (buf * 2 + 1) * kPaKt * kPaLd;
        const int n_kvh_kv  = (int)gridDim.y;
        const int kv_stride = HAS_HOST ? kv.dev_cap : kv.cap_pos;
#pragma unroll 1
        for (int j = 0; j < 3; ++j) {
            const int idx = tid + 384 * j;
            if (idx < 1024) {
                const int key_off = idx >> 5;   // 0..31
                const int klane   = idx & 31;   // 0..31 -> dims klane*4 .. +3
                const int kp = K0 + key_off;
                if (kp <= qlast) {
                    const int p_idx = IS_SWA ? (kp % kv.cap_pos) : kp;
                    const bool in_host = (HAS_HOST && !IS_SWA && kv.host_cap > 0 && p_idx >= kv.dev_cap);
                    if constexpr (HAS_HOST && !IS_SWA) {
                        if (in_host) {
                            const int p_loc = p_idx - kv.dev_cap;
                            const size_t hb = ((size_t)slot0 * kv.host_cap + (size_t)p_loc) * (size_t)n_kvh_kv + (size_t)kvh;
                            const size_t b4 = hb * kInkHeadDim + (size_t)klane * 4u;
                            if (kv.kv_fmt == 1) {
                                const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(kv.h_k_f8 + b4));
                                const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(kv.h_v_f8 + b4));
                                const float ksc = __ldg(kv.h_k_sc + hb);
                                const float vsc = __ldg(kv.h_v_sc + hb);
                                const float2 kf0 = e4m3x2_to_f32x2((uint16_t)(k4 & 0xFFFFu));
                                const float2 kf1 = e4m3x2_to_f32x2((uint16_t)(k4 >> 16));
                                const float2 vf0 = e4m3x2_to_f32x2((uint16_t)(v4 & 0xFFFFu));
                                const float2 vf1 = e4m3x2_to_f32x2((uint16_t)(v4 >> 16));
                                *reinterpret_cast<__half2*>(ks + key_off * kPaLd + klane * 4 + 0) = __floats2half2_rn(kf0.x * ksc, kf0.y * ksc);
                                *reinterpret_cast<__half2*>(ks + key_off * kPaLd + klane * 4 + 2) = __floats2half2_rn(kf1.x * ksc, kf1.y * ksc);
                                *reinterpret_cast<__half2*>(vs + key_off * kPaLd + klane * 4 + 0) = __floats2half2_rn(vf0.x * vsc, vf0.y * vsc);
                                *reinterpret_cast<__half2*>(vs + key_off * kPaLd + klane * 4 + 2) = __floats2half2_rn(vf1.x * vsc, vf1.y * vsc);
                            } else {
                                *reinterpret_cast<uint2*>(ks + key_off * kPaLd + klane * 4) =
                                    __ldg(reinterpret_cast<const uint2*>(kv.h_k_f16 + b4));
                                *reinterpret_cast<uint2*>(vs + key_off * kPaLd + klane * 4) =
                                    __ldg(reinterpret_cast<const uint2*>(kv.h_v_f16 + b4));
                            }
                            continue;
                        }
                    }
                    const size_t hb = ((size_t)slot0 * kv_stride + (size_t)p_idx) * (size_t)n_kvh_kv + (size_t)kvh;
                    const size_t b4 = hb * kInkHeadDim + (size_t)klane * 4u;
                    if (kv.kv_fmt == 1) {
                        const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(kv.k_f8 + b4));
                        const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(kv.v_f8 + b4));
                        const float ksc = __ldg(kv.k_sc + hb);
                        const float vsc = __ldg(kv.v_sc + hb);
                        const float2 kf0 = e4m3x2_to_f32x2((uint16_t)(k4 & 0xFFFFu));
                        const float2 kf1 = e4m3x2_to_f32x2((uint16_t)(k4 >> 16));
                        const float2 vf0 = e4m3x2_to_f32x2((uint16_t)(v4 & 0xFFFFu));
                        const float2 vf1 = e4m3x2_to_f32x2((uint16_t)(v4 >> 16));
                        *reinterpret_cast<__half2*>(ks + key_off * kPaLd + klane * 4 + 0) = __floats2half2_rn(kf0.x * ksc, kf0.y * ksc);
                        *reinterpret_cast<__half2*>(ks + key_off * kPaLd + klane * 4 + 2) = __floats2half2_rn(kf1.x * ksc, kf1.y * ksc);
                        *reinterpret_cast<__half2*>(vs + key_off * kPaLd + klane * 4 + 0) = __floats2half2_rn(vf0.x * vsc, vf0.y * vsc);
                        *reinterpret_cast<__half2*>(vs + key_off * kPaLd + klane * 4 + 2) = __floats2half2_rn(vf1.x * vsc, vf1.y * vsc);
                    } else {
                        *reinterpret_cast<uint2*>(ks + key_off * kPaLd + klane * 4) =
                            __ldg(reinterpret_cast<const uint2*>(kv.k_f16 + b4));
                        *reinterpret_cast<uint2*>(vs + key_off * kPaLd + klane * 4) =
                            __ldg(reinterpret_cast<const uint2*>(kv.v_f16 + b4));
                    }
                } else {
                    *reinterpret_cast<uint2*>(ks + key_off * kPaLd + klane * 4) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(vs + key_off * kPaLd + klane * 4) = make_uint2(0u, 0u);
                }
            }
        }
    };

    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;

    load_kv_tile(0, 0);
    __syncthreads();

    for (int it = 0; it < ntile; ++it) {
        const int buf = it & 1;
        const int K0  = kbeg + it * kPaKt;
        const int wq0 = p0 + rq;
        const int wq1 = min(wq0 + 15, p0 + M - 1);
        const bool live = (wq0 <= wq1) && (K0 <= wq1) && (!IS_SWA || (K0 + kPaKt - 1 >= wq0 - (kInkSwaWin - 1)));
        if (live) {
            const __half* ks = kvs + (buf * 2 + 0) * kPaKt * kPaLd;
            const __half* vs = kvs + (buf * 2 + 1) * kPaKt * kPaLd;
            float sc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
#pragma unroll
                for (int pp = 0; pp < 2; ++pp) {
                    const int mm  = lane >> 3;
                    const int key = (2 * pp + (mm >> 1)) * 8 + (lane & 7);
                    const int cc  = 2 * s + (mm & 1);
                    uint32_t b0, b1, b2, b3;
                    ldm4_b16(b0, b1, b2, b3, ks + key * kPaLd + cc * 8);
                    mma_m16n8k16_f16(sc[2 * pp],     qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0, b1);
                    mma_m16n8k16_f16(sc[2 * pp + 1], qa[s][0], qa[s][1], qa[s][2], qa[s][3], b2, b3);
                }
            }

            const int dlo = wq0 - K0 - (kPaKt - 1);
            const bool need_bias = (dlo < kInkRelExtent);
            if (need_bias) {
                const int tA0 = rq + g, tB0 = tA0 + 8;
                const bool vA0 = (tA0 < M), vB0 = (tB0 < M);
                const float* rA = r + ((size_t)(vA0 ? tA0 : 0) * n_q_heads_local + hq) * kInkDRel;
                const float* rB = r + ((size_t)(vB0 ? tB0 : 0) * n_q_heads_local + hq) * kInkDRel;
                const uint32_t ra0 = vA0 ? h2pack(rA[2 * t] * kL2e,     rA[2 * t + 1] * kL2e) : 0u;
                const uint32_t ra1 = vB0 ? h2pack(rB[2 * t] * kL2e,     rB[2 * t + 1] * kL2e) : 0u;
                const uint32_t ra2 = vA0 ? h2pack(rA[8 + 2 * t] * kL2e, rA[9 + 2 * t] * kL2e) : 0u;
                const uint32_t ra3 = vB0 ? h2pack(rB[8 + 2 * t] * kL2e, rB[9 + 2 * t] * kL2e) : 0u;
#pragma unroll
                for (int jt = 0; jt < kPaGw / 8; ++jt) {
                    const int d = dlo + jt * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (d >= 0 && d < kInkRelExtent) {
                        b0 = *reinterpret_cast<const uint32_t*>(projT + d * kInkDRel + 2 * t);
                        b1 = *reinterpret_cast<const uint32_t*>(projT + d * kInkDRel + 8 + 2 * t);
                    }
                    float gc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_m16n8k16_f16(gc, ra0, ra1, ra2, ra3, b0, b1);
                    G[g * kPaGw + jt * 8 + 2 * t]           = gc[0];
                    G[g * kPaGw + jt * 8 + 2 * t + 1]       = gc[1];
                    G[(g + 8) * kPaGw + jt * 8 + 2 * t]     = gc[2];
                    G[(g + 8) * kPaGw + jt * 8 + 2 * t + 1] = gc[3];
                }
                __syncwarp();
            }

            const bool nomask = (rq + 15 < M) && (K0 + kPaKt - 1 <= wq0) && (!IS_SWA || (K0 >= wq0 + 15 - (kInkSwaWin - 1)));
            float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r_loc = (e >> 1) ? (g + 8) : g;
                    const int c_loc = nt * 8 + 2 * t + (e & 1);
                    float v = sc[nt][e];
                    if (need_bias) v += G[r_loc * kPaGw + r_loc - c_loc + (kPaKt - 1)];
                    if (!nomask) {
                        const int tr = rq + g + ((e >> 1) ? 8 : 0);
                        const int qp = p0 + tr;
                        const int key = K0 + c_loc;
                        const bool ok = (tr < M) && (key <= qp) && (!IS_SWA || (key >= qp - (kInkSwaWin - 1)));
                        v = ok ? v : -INFINITY;
                    }
                    sc[nt][e] = v;
                    mx[e >> 1] = fmaxf(mx[e >> 1], v);
                }
            }
            if (need_bias) __syncwarp();
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xFFFFFFFFu, mx[h], 1));
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xFFFFFFFFu, mx[h], 2));
            }
            float cf[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float mn = fmaxf(m[h], mx[h]);
                cf[h] = (mn == -INFINITY) ? 1.0f : ex2_approx(m[h] - mn);
                m[h]  = mn;
            }
            float ps[2] = {0.0f, 0.0f};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float mr = (m[e >> 1] == -INFINITY) ? 0.0f : m[e >> 1];
                    const float pv = ex2_approx(sc[nt][e] - mr);
                    sc[nt][e] = pv;
                    ps[e >> 1] += pv;
                }
            }
            l[0] = l[0] * cf[0] + ps[0];
            l[1] = l[1] * cf[1] + ps[1];
            if (!nomask || __any_sync(0xFFFFFFFFu, cf[0] != 1.0f || cf[1] != 1.0f)) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    o[j][0] *= cf[0]; o[j][1] *= cf[0];
                    o[j][2] *= cf[1]; o[j][3] *= cf[1];
                }
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t pa[4];
                pa[0] = h2pack(sc[2 * kk][0],     sc[2 * kk][1]);
                pa[1] = h2pack(sc[2 * kk][2],     sc[2 * kk][3]);
                pa[2] = h2pack(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
                pa[3] = h2pack(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
#pragma unroll
                for (int nd = 0; nd < 16; nd += 2) {
                    const int mm  = lane >> 3;
                    const int key = 16 * kk + (mm & 1) * 8 + (lane & 7);
                    const int dim = (nd + (mm >> 1)) * 8;
                    uint32_t b0, b1, b2, b3;
                    ldm4t_b16(b0, b1, b2, b3, vs + key * kPaLd + dim);
                    mma_m16n8k16_f16(o[nd],     pa[0], pa[1], pa[2], pa[3], b0, b1);
                    mma_m16n8k16_f16(o[nd + 1], pa[0], pa[1], pa[2], pa[3], b2, b3);
                }
            }
        }
        if (it + 1 < ntile) {
            load_kv_tile(it + 1, buf ^ 1);
            __syncthreads();
        }
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        l[h] += __shfl_xor_sync(0xFFFFFFFFu, l[h], 1);
        l[h] += __shfl_xor_sync(0xFFFFFFFFu, l[h], 2);
    }

    (void)kv_head_off;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int tt = rq + g + (h ? 8 : 0);
        if (tt >= M) continue;
        const float sink = sinks[(size_t)tt * n_q_heads_local + hq] * kL2e;
        const float Mf = fmaxf(m[h], sink);
        const float sc_ = (m[h] == -INFINITY) ? 0.0f : ex2_approx(m[h] - Mf);
        const float L  = l[h] * sc_ + ex2_approx(sink - Mf);
        const float f  = sc_ / L;
        const size_t ob = ((size_t)tt * n_q_heads_local + hq) * kInkHeadDim;
        const float* gp = gate_attn + ob;
        float* op = out + ob;
#pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            const int d = nd * 8 + 2 * t;
            const float o0 = o[nd][2 * h] * f;
            const float o1 = o[nd][2 * h + 1] * f;
            op[d + 0] = o0 / (1.0f + __expf(-gp[d + 0]));
            op[d + 1] = o1 / (1.0f + __expf(-gp[d + 1]));
        }
    }
#else
    (void)q; (void)r; (void)projT; (void)sinks; (void)gate_attn; (void)kv; (void)slot0;
    (void)p0; (void)M; (void)kv_head_off; (void)n_q_heads_local; (void)out;
#endif
}

inline void launch_pf_attn_gqa3(
    cudaStream_t st,
    bool is_swa,
    const float* q, const float* r, const __half* projT,
    const float* sinks, const float* gate_attn,
    InkKvVisitDesc kv, int slot0, int p0, int M,
    int kv_head_off, int n_q_heads_local,
    float* out) {
    static bool smem_set[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int di = (dev >= 0 && dev < 8) ? dev : 0;
    if (!smem_set[di]) {
        cudaFuncSetAttribute(k_pf_attn_gqa3<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kPaSmemBytes);
        cudaFuncSetAttribute(k_pf_attn_gqa3<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kPaSmemBytes);
        cudaFuncSetAttribute(k_pf_attn_gqa3<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kPaSmemBytes);
        smem_set[di] = true;
    }
    const int n_kvh = n_q_heads_local / 3;
    dim3 gr((M + 63) / 64, n_kvh);
    if (is_swa) {
        k_pf_attn_gqa3<true, false><<<gr, 384, kPaSmemBytes, st>>>(
            q, r, projT, sinks, gate_attn, kv, slot0, p0, M, kv_head_off, n_q_heads_local, out);
    } else if (kv.host_cap > 0) {
        k_pf_attn_gqa3<false, true><<<gr, 384, kPaSmemBytes, st>>>(
            q, r, projT, sinks, gate_attn, kv, slot0, p0, M, kv_head_off, n_q_heads_local, out);
    } else {
        k_pf_attn_gqa3<false, false><<<gr, 384, kPaSmemBytes, st>>>(
            q, r, projT, sinks, gate_attn, kv, slot0, p0, M, kv_head_off, n_q_heads_local, out);
    }
}

// ============================================================================
// 5. Fast Prefill Auxiliary Cache (rel_proj_T FP16 + Q8ROW Loop Controllers)
//    Only allocated when --fast-prefill is ON (~28 MiB total VRAM!).
// ============================================================================
struct InkFastPrefillCache {
    bool ready = false;
    __half*  d_rel_proj_T[24] = {};        // [1024, 16] FP16 per physical layer (768 KB total)
    uint8_t* d_ctrl_dn[12][4] = {};        // Q8ROW [64, 4608] for core layers 6..17 x {attn,k,v,mlp}
    uint8_t* d_ctrl_g[12][4]  = {};        // Q8ROW [2304, 64]
    uint8_t* d_ctrl_f[12][4]  = {};        // Q8ROW [2304, 64]
    bool     ctrl_q8_ready    = false;

    void free_all() {
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        for (int i = 0; i < 24; ++i) fr(d_rel_proj_T[i]);
        for (int c = 0; c < 12; ++c) {
            for (int k = 0; k < 4; ++k) {
                fr(d_ctrl_dn[c][k]); fr(d_ctrl_g[c][k]); fr(d_ctrl_f[c][k]);
            }
        }
        ctrl_q8_ready = false;
        ready = false;
    }
};

}  // namespace strata::ink::fastpf
