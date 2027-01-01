// SPDX-License-Identifier: MIT
// engine/src/inkling2/cuda/ink_tp2.cuh
// MIT License
// Copyright (c) 2026 Strata contributors
// 2-Card Tensor Parallel (TP2) Attention + QKV + WO Engine for Inkling-2-Mini.
// Shards 24 Q / 8 KV heads into 12 Q / 4 KV heads per GPU and column-shards wo_ud [2304, 1536]
// with FP32 AllReduce over P2P or pinned host-RAM fallback (TUNDRA_INK_TP_NO_P2P=1).
// TP2 collective and attention-sharding concepts adapted from bpx03/QEngine (MIT);
// see notices/QENGINE-BPX03-MIT.txt.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::ink::tp2 {

constexpr int kTp2QHeads  = kInkHeads / 2;     // 12
constexpr int kTp2KVHeads = kInkKVHeads / 2;   // 4
constexpr int kTp2QDim    = kTp2QHeads * kInkHeadDim;    // 1536
constexpr int kTp2KVDim   = kTp2KVHeads * kInkHeadDim;   // 512
constexpr int kTp2RDim    = kTp2QHeads * kInkDRel;       // 192
constexpr int kTp2QrgDim  = kTp2QDim + kTp2RDim + kTp2QDim; // 3264 (packed Q+R+Gate)
constexpr int kTp2SconvCh = 2 * kTp2KVDim;               // 1024 (K + V only; attn/mlp sconv stay on rank 0)

// ---- Vectorized BF16 <-> FP32 Transport & Packed Q/R/Gate Split ----
__global__ void __launch_bounds__(256) k_tp2_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = ((size_t)blockIdx.x * 256u + threadIdx.x) * 4u;
    if (i + 3u < n) {
        const uint2 b4 = *reinterpret_cast<const uint2*>(src + i);
        const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&b4.x);
        const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&b4.y);
        const float2 f0 = __bfloat1622float2(h0);
        const float2 f1 = __bfloat1622float2(h1);
        *reinterpret_cast<float4*>(dst + i) = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        for (size_t k = i; k < n; ++k) dst[k] = __bfloat162float(src[k]);
    }
}

__global__ void __launch_bounds__(256) k_tp2_add_bf16_to_f32(
    float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, size_t n) {
    const size_t i = ((size_t)blockIdx.x * 256u + threadIdx.x) * 4u;
    if (i + 3u < n) {
        const uint2 b4 = *reinterpret_cast<const uint2*>(src + i);
        const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&b4.x);
        const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&b4.y);
        const float2 f0 = __bfloat1622float2(h0);
        const float2 f1 = __bfloat1622float2(h1);
        float4 d = *reinterpret_cast<const float4*>(dst + i);
        d.x += f0.x; d.y += f0.y; d.z += f1.x; d.w += f1.y;
        *reinterpret_cast<float4*>(dst + i) = d;
    } else {
        for (size_t k = i; k < n; ++k) dst[k] += __bfloat162float(src[k]);
    }
}

__global__ void __launch_bounds__(256) k_tp2_dequant_i8_b32(
    const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    float* __restrict__ dst, size_t n_blocks) {
    const size_t blk = (size_t)blockIdx.x * 8u + (threadIdx.x >> 5);
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float sc = xsc[blk];
    dst[blk * 32u + lane] = (float)xq[blk * 32u + lane] * sc;
}

__global__ void __launch_bounds__(256) k_tp2_add_i8_b32_to_f32(
    float* __restrict__ dst, const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    size_t n_blocks) {
    const size_t blk = (size_t)blockIdx.x * 8u + (threadIdx.x >> 5);
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float sc = xsc[blk];
    dst[blk * 32u + lane] += (float)xq[blk * 32u + lane] * sc;
}

__global__ void __launch_bounds__(256) k_tp2_sconv_slot_copy(
    float* const* __restrict__ hk_pools,
    float* const* __restrict__ hv_pools,
    float* __restrict__ hk_snap,   // [48, 3, 512]
    float* __restrict__ hv_snap,   // [48, 3, 512]
    int slot, bool save) {
    const int v    = (int)blockIdx.x;
    const int is_v = (int)blockIdx.y;
    const int tid  = threadIdx.x;
    if (v >= kInkVisits || is_v >= 2) return;
    float* pool = (is_v ? hv_pools[v] : hk_pools[v]) + (size_t)slot * 3 * kTp2KVDim;
    float* snap = (is_v ? hv_snap : hk_snap) + (size_t)v * 3 * kTp2KVDim;
    for (int i = tid; i < 3 * kTp2KVDim; i += 256) {
        if (save) snap[i] = pool[i];
        else      pool[i] = snap[i];
    }
}

__global__ void __launch_bounds__(256) k_tp2_split_qrg(
    const float* __restrict__ qrg,
    float* __restrict__ q, float* __restrict__ r, float* __restrict__ g, int M) {
    const int m = (int)blockIdx.y;
    const int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (m >= M || idx >= kTp2QrgDim) return;
    const float v = qrg[(size_t)m * kTp2QrgDim + idx];
    if (idx < kTp2QDim)                 q[(size_t)m * kTp2QDim + idx] = v;
    else if (idx < kTp2QDim + kTp2RDim) r[(size_t)m * kTp2RDim + (idx - kTp2QDim)] = v;
    else                                g[(size_t)m * kTp2QDim + (idx - kTp2QDim - kTp2RDim)] = v;
}

// ---- 12-Head Relative Position Table [M, 12, 1025] ----
__global__ void __launch_bounds__(256) k_tp2_rel_table(
    const float* __restrict__ r,      // [M, 12, 16]
    const float* __restrict__ proj,   // [1024, 16]
    float* __restrict__ out,          // [M, 12, 1025]
    int M) {
    const int h = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= kTp2QHeads || m >= M) return;
    __shared__ float sr[kInkDRel];
    if (tid < kInkDRel) sr[tid] = r[((size_t)m * kTp2QHeads + h) * kInkDRel + tid];
    __syncthreads();
    float* dst = out + ((size_t)m * kTp2QHeads + h) * (kInkRelExtent + 1);
    for (int d = tid; d < kInkRelExtent; d += 256) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < kInkDRel; ++k) s = fmaf(sr[k], proj[(size_t)k * kInkRelExtent + d], s);
        dst[d] = s;
    }
    if (tid == 0) dst[kInkRelExtent] = 0.0f;
}

// ---- 12-Q / 4-KV Prefill Q/K/V/R Clip + Tau + KV Write (FP8 & FP16) ----
__global__ void __launch_bounds__(128) k_tp2_qkvr_clip_tau_kv(
    float* __restrict__ q,            // [M, 12, 128]
    const float* __restrict__ q_sc,   // [128] or [1536]
    int q_sc_elems,
    float* __restrict__ k_buf,        // [M, 4, 128] (post-sconv)
    float* __restrict__ v_buf,        // [M, 4, 128] (post-sconv)
    float* __restrict__ r,            // [M, 12, 16]
    const float* __restrict__ r_sc,   // [16] or [192]
    int r_sc_elems,
    const int32_t* __restrict__ pos_arr,
    int slot0,
    InkKvVisitDesc kv,
    bool is_global,
    int M) {
    const int blk = (int)blockIdx.x;  // 0..11=Q, 12..15=K, 16..19=V, 20..31=R
    const int m   = (int)blockIdx.y;
    const int tid = threadIdx.x;
    if (m >= M) return;
    __shared__ float sh[8];

    if (blk < 12) {
        const int h = blk;
        float* qp = q + ((size_t)m * kTp2QHeads + h) * kInkHeadDim;
        float val = qp[tid];
        if (q_sc) {
            const int si = (q_sc_elems == kInkHeadDim) ? tid : (h * kInkHeadDim + tid);
            val *= q_sc[si];
        }
        const float ss = block_sum(val * val, sh);
        float factor = fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f));
        if (is_global) {
            const float ratio = (float)(pos_arr[m] + 1) * (1.0f / (float)kInkLogFloor);
            factor *= (1.0f + kInkLogAlpha * logf(fmaxf(1.0f, ratio)));
        }
        qp[tid] = val * factor;
    } else if (blk < 20) {
        const bool is_k = (blk < 16);
        const int kh = is_k ? (blk - 12) : (blk - 16);
        float* p = (is_k ? k_buf : v_buf) + ((size_t)m * kTp2KVHeads + kh) * kInkHeadDim;
        float val = p[tid];
        const float ss = block_sum(val * val, sh);
        if (is_k) val *= fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f));
        else      val *= rsqrtf(ss * (1.0f / (float)kInkHeadDim) + kInkRmsEps);
        p[tid] = val;
        const int pos = pos_arr[m];
        if (pos >= 0 && (kv.is_swa || pos < kv.cap_pos)) {
            const int p_idx = kv.is_swa ? (pos % kv.cap_pos) : pos;
            const size_t hb = ((size_t)slot0 * kv.cap_pos + (size_t)p_idx) * kTp2KVHeads + (size_t)kh;
            const size_t off = hb * kInkHeadDim + (size_t)tid;
            if (kv.kv_fmt == 1) {
                __syncthreads();
                float am = fabsf(val);
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if ((tid & 31) == 0) sh[tid >> 5] = am;
                __syncthreads();
                am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
                const float sc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
                const __nv_fp8_e4m3 qv(fminf(fmaxf(val / sc, -448.0f), 448.0f));
                const uint8_t q8 = qv.__x;
                if (is_k) { kv.k_f8[off] = q8; if (tid == 0) kv.k_sc[hb] = sc; }
                else      { kv.v_f8[off] = q8; if (tid == 0) kv.v_sc[hb] = sc; }
            } else {
                const __half hv = __float2half_rn(val);
                if (is_k) kv.k_f16[off] = hv;
                else      kv.v_f16[off] = hv;
            }
        }
    } else if (blk < 32) {
        if (tid < kInkDRel) {
            const int h = blk - 20;
            float* rp = r + ((size_t)m * kTp2QHeads + h) * kInkDRel;
            float val = rp[tid];
            if (r_sc) {
                const int si = (r_sc_elems == kInkDRel) ? tid : (h * kInkDRel + tid);
                val *= r_sc[si];
            }
            float ss = val * val;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFu, ss, o);
            float factor = fminf(1.0f, kInkRelClip / (sqrtf(ss) + 1e-6f));
            if (is_global) {
                const float ratio = (float)(pos_arr[m] + 1) * (1.0f / (float)kInkLogFloor);
                factor *= (1.0f + kInkLogAlpha * logf(fmaxf(1.0f, ratio)));
            }
            rp[tid] = val * factor;
        }
    }
}

// Helper: store 128-dim KV vector into 4-KV-head InkKvVisitDesc (FP8 or FP16)
__device__ __forceinline__ void tp2_kv_store_128(
    const InkKvVisitDesc& kv, int sl, int p_idx, int kh, int tid, float val, bool is_k, float* sh) {
    const size_t hb = ((size_t)sl * kv.cap_pos + (size_t)p_idx) * kTp2KVHeads + (size_t)kh;
    const size_t off = hb * kInkHeadDim + (size_t)tid;
    if (kv.kv_fmt == 1) {
        __syncthreads();
        float am = fabsf(val);
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if ((tid & 31) == 0) sh[tid >> 5] = am;
        __syncthreads();
        am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
        const float sc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
        const __nv_fp8_e4m3 qv(fminf(fmaxf(val / sc, -448.0f), 448.0f));
        const uint8_t q8 = qv.__x;
        if (is_k) { kv.k_f8[off] = q8; if (tid == 0) kv.k_sc[hb] = sc; }
        else      { kv.v_f8[off] = q8; if (tid == 0) kv.v_sc[hb] = sc; }
    } else {
        const __half hv = __float2half_rn(val);
        if (is_k) kv.k_f16[off] = hv;
        else      kv.v_f16[off] = hv;
    }
}

// Helper: roundtree quantize value to match KV format (FP8 or FP16)
__device__ __forceinline__ float tp2_tree_kv_round(float val, int kv_fmt, int tid, float* sh) {
    if (kv_fmt == 1) {
        __syncthreads();
        float am = fabsf(val);
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if ((tid & 31) == 0) sh[tid >> 5] = am;
        __syncthreads();
        am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
        const float sc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
        const __nv_fp8_e4m3 qv(fminf(fmaxf(val / sc, -448.0f), 448.0f));
        return e4m3_to_f32(qv.__x) * sc;
    }
    return __half2float(__float2half_rn(val));
}

// ---- 12-Q / 4-KV Fused Post-QKV for mode 0 (M=1), mode 1 (batched), mode 2 (tree verify) ----
__global__ void __launch_bounds__(128) k_tp2_post_qkv_fused(
    float* __restrict__ q,
    const float* __restrict__ q_sc, int q_sc_elems,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ sw_k,
    const float* __restrict__ sw_v,
    const float* __restrict__ k_dyn,
    const float* __restrict__ v_dyn,
    float* __restrict__ hk_pool,   // [max_slots, 3, 512]
    float* __restrict__ hv_pool,   // [max_slots, 3, 512]
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ r,
    const float* __restrict__ r_sc, int r_sc_elems,
    const int32_t* __restrict__ slots, int slot0,
    const int32_t* __restrict__ pos_arr,
    const int8_t* __restrict__ lag_idx,
    float* __restrict__ stage_k,
    float* __restrict__ stage_v,
    float* __restrict__ stage_sconv,   // [tree_cap, 1024]
    InkKvVisitDesc kv,
    bool is_global, int mode, int M) {
    const int blk = (int)blockIdx.x;   // 0..11=Q, 12..15=K, 16..19=V, 20..31=R
    const int m   = (int)blockIdx.y;
    const int tid = threadIdx.x;
    if (m >= M) return;
    __shared__ float sh[8];

    if (blk < 12) {
        const int h = blk;
        float* qp = q + ((size_t)m * kTp2QHeads + h) * kInkHeadDim;
        float val = qp[tid];
        if (q_sc) {
            const int si = (q_sc_elems == kInkHeadDim) ? tid : (h * kInkHeadDim + tid);
            val *= q_sc[si];
        }
        const float ss = block_sum(val * val, sh);
        float factor = fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f));
        if (is_global) {
            const float ratio = (float)(pos_arr[m] + 1) * (1.0f / (float)kInkLogFloor);
            factor *= (1.0f + kInkLogAlpha * logf(fmaxf(1.0f, ratio)));
        }
        qp[tid] = val * factor;
    } else if (blk < 20) {
        const bool is_k = (blk < 16);
        const int kh = is_k ? (blk - 12) : (blk - 16);
        const int c  = kh * kInkHeadDim + tid;
        const int sl = (mode == 1 && slots) ? slots[m] : slot0;
        const float* raw = is_k ? k_raw : v_raw;
        const float* swp = is_k ? sw_k : sw_v;
        const float* dyn = is_k ? k_dyn : v_dyn;
        float* hist = (is_k ? hk_pool : hv_pool) + (size_t)sl * 3 * kTp2KVDim;

        const float cur = raw[(size_t)m * kTp2KVDim + c];
        float h0, h1, h2;
        if (mode == 2) {
            auto fetch = [&](int idx) -> float {
                return idx >= 0 ? raw[(size_t)idx * kTp2KVDim + c] : hist[(size_t)(3 + idx) * kTp2KVDim + c];
            };
            h2 = fetch((int)lag_idx[m * 3 + 0]);
            h1 = fetch((int)lag_idx[m * 3 + 1]);
            h0 = fetch((int)lag_idx[m * 3 + 2]);
            if (stage_sconv) stage_sconv[(size_t)m * kTp2SconvCh + (is_k ? 0 : kTp2KVDim) + c] = cur;
        } else {
            h0 = hist[0 * kTp2KVDim + c];
            h1 = hist[1 * kTp2KVDim + c];
            h2 = hist[2 * kTp2KVDim + c];
            hist[0 * kTp2KVDim + c] = h1;
            hist[1 * kTp2KVDim + c] = h2;
            hist[2 * kTp2KVDim + c] = cur;
        }
        const float4 sw = reinterpret_cast<const float4*>(swp)[c];
        float acc = __fmul_rn(h0, sw.x);
        acc = __fadd_rn(acc, __fmul_rn(h1, sw.y));
        acc = __fadd_rn(acc, __fmul_rn(h2, sw.z));
        acc = __fadd_rn(acc, __fmul_rn(cur, sw.w));
        const float sc_conv = dyn ? (1.0f / 3.0f) : 0.44721359549995793f;
        if (dyn) {
            const float4 dt = reinterpret_cast<const float4*>(dyn + ((size_t)m * kTp2KVHeads + kh) * 4)[0];
            float d = __fmul_rn(cur, dt.x);
            d = __fadd_rn(d, __fmul_rn(h2, dt.y));
            d = __fadd_rn(d, __fmul_rn(h1, dt.z));
            d = __fadd_rn(d, __fmul_rn(h0, dt.w));
            acc = __fadd_rn(acc, d);
        }
        float val = __fmul_rn(__fadd_rn(cur, acc), sc_conv);
        const float ss = block_sum(val * val, sh);
        if (is_k) val *= fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f));
        else      val *= rsqrtf(ss * (1.0f / (float)kInkHeadDim) + kInkRmsEps);

        if (mode == 2) {
            const float qv = tp2_tree_kv_round(val, kv.kv_fmt, tid, sh);
            (is_k ? k_out : v_out)[(size_t)m * kTp2KVDim + c] = qv;
            (is_k ? stage_k : stage_v)[(size_t)m * kTp2KVDim + c] = val;
        } else {
            const int p = pos_arr[m];
            if (p >= 0 && (kv.is_swa || p < kv.cap_pos)) {
                const int p_idx = kv.is_swa ? (p % kv.cap_pos) : p;
                tp2_kv_store_128(kv, sl, p_idx, kh, tid, val, is_k, sh);
            }
        }
    } else if (blk < 32) {
        if (tid < kInkDRel) {
            const int h = blk - 20;
            float* rp = r + ((size_t)m * kTp2QHeads + h) * kInkDRel;
            float val = rp[tid];
            if (r_sc) {
                const int si = (r_sc_elems == kInkDRel) ? tid : (h * kInkDRel + tid);
                val *= r_sc[si];
            }
            float ss = val * val;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFu, ss, o);
            float factor = fminf(1.0f, kInkRelClip / (sqrtf(ss) + 1e-6f));
            if (is_global) {
                const float ratio = (float)(pos_arr[m] + 1) * (1.0f / (float)kInkLogFloor);
                factor *= (1.0f + kInkLogAlpha * logf(fmaxf(1.0f, ratio)));
            }
            rp[tid] = val * factor;
        }
    }
}

// ---- 12-Q / 4-KV Multi-Chain Post-QKV for mode 3 (Multi-Slot DSpark!) ----
__global__ void __launch_bounds__(128) k_tp2_post_qkv_multichain(
    float* __restrict__ q,
    const float* __restrict__ q_sc, int q_sc_elems,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ sw_k,
    const float* __restrict__ sw_v,
    const float* __restrict__ k_dyn,
    const float* __restrict__ v_dyn,
    const float* __restrict__ hk_pool,
    const float* __restrict__ hv_pool,
    float* __restrict__ stage_sconv_f32,   // [B * K, 1024]
    float* __restrict__ r,
    const float* __restrict__ r_sc, int r_sc_elems,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ base_pos,
    InkKvVisitDesc kv,
    bool is_global, int B, int K) {
    const int blk = (int)blockIdx.x;   // 0..11=Q, 12..15=K, 16..19=V, 20..31=R
    const int b   = (int)blockIdx.y;
    const int tid = threadIdx.x;
    if (b >= B) return;
    const int sl = slot_ids[b];
    const int p0 = base_pos[b];
    __shared__ float sh[8];

    if (blk < 12) {
        const int h = blk;
        float qsc = 1.0f;
        if (q_sc) qsc = q_sc[(q_sc_elems == kInkHeadDim) ? tid : (h * kInkHeadDim + tid)];
        for (int k = 0; k < K; ++k) {
            const int m = b * K + k;
            float tau = 1.0f;
            if (is_global) {
                const float ratio = (float)(p0 + k + 1) * (1.0f / (float)kInkLogFloor);
                tau = 1.0f + kInkLogAlpha * logf(fmaxf(1.0f, ratio));
            }
            float* qp = q + ((size_t)m * kTp2QHeads + h) * kInkHeadDim;
            const float val = qp[tid] * qsc;
            const float ss = block_sum(val * val, sh);
            float factor = fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f));
            if (is_global) factor *= tau;
            qp[tid] = val * factor;
            __syncthreads();
        }
    } else if (blk < 20) {
        const bool is_k = (blk < 16);
        const int kh = is_k ? (blk - 12) : (blk - 16);
        const int c  = kh * kInkHeadDim + tid;
        const float* raw  = is_k ? k_raw : v_raw;
        const float* swp  = is_k ? sw_k : sw_v;
        const float* dyn  = is_k ? k_dyn : v_dyn;
        const int ch_off  = is_k ? 0 : kTp2KVDim;
        const float* hist = (is_k ? hk_pool : hv_pool) + (size_t)sl * 3 * kTp2KVDim;
        float h0 = hist[0 * kTp2KVDim + c];
        float h1 = hist[1 * kTp2KVDim + c];
        float h2 = hist[2 * kTp2KVDim + c];
        const float4 sw = reinterpret_cast<const float4*>(swp)[c];
        const float sc_conv = dyn ? (1.0f / 3.0f) : 0.44721359549995793f;
        for (int k = 0; k < K; ++k) {
            const int m = b * K + k;
            const float cur = raw[(size_t)m * kTp2KVDim + c];
            if (stage_sconv_f32) stage_sconv_f32[(size_t)m * kTp2SconvCh + ch_off + c] = cur;
            float acc = __fmul_rn(h0, sw.x);
            acc = __fadd_rn(acc, __fmul_rn(h1, sw.y));
            acc = __fadd_rn(acc, __fmul_rn(h2, sw.z));
            acc = __fadd_rn(acc, __fmul_rn(cur, sw.w));
            if (dyn) {
                const float4 dt = reinterpret_cast<const float4*>(dyn + ((size_t)m * kTp2KVHeads + kh) * 4)[0];
                float d = __fmul_rn(cur, dt.x);
                d = __fadd_rn(d, __fmul_rn(h2, dt.y));
                d = __fadd_rn(d, __fmul_rn(h1, dt.z));
                d = __fadd_rn(d, __fmul_rn(h0, dt.w));
                acc = __fadd_rn(acc, d);
            }
            float val = __fmul_rn(__fadd_rn(cur, acc), sc_conv);
            h0 = h1; h1 = h2; h2 = cur;
            const float ss = block_sum(val * val, sh);
            if (is_k) val *= fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f));
            else      val *= rsqrtf(ss * (1.0f / (float)kInkHeadDim) + kInkRmsEps);
            __syncthreads();
            const int p = p0 + k;
            if (p >= 0 && (kv.is_swa || p < kv.cap_pos)) {
                const int p_idx = kv.is_swa ? (p % kv.cap_pos) : p;
                tp2_kv_store_128(kv, sl, p_idx, kh, tid, val, is_k, sh);
                __syncthreads();
            }
        }
    } else if (blk < 32) {
        if (tid < kInkDRel) {
            const int h = blk - 20;
            float rsc = 1.0f;
            if (r_sc) rsc = r_sc[(r_sc_elems == kInkDRel) ? tid : (h * kInkDRel + tid)];
            for (int k = 0; k < K; ++k) {
                const int m = b * K + k;
                float* rp = r + ((size_t)m * kTp2QHeads + h) * kInkDRel;
                const float val = rp[tid] * rsc;
                float ss = val * val;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFu, ss, o);
                float factor = fminf(1.0f, kInkRelClip / (sqrtf(ss) + 1e-6f));
                if (is_global) {
                    const float ratio = (float)(p0 + k + 1) * (1.0f / (float)kInkLogFloor);
                    factor *= (1.0f + kInkLogAlpha * logf(fmaxf(1.0f, ratio)));
                }
                rp[tid] = val * factor;
            }
        }
    }
}

// ---- 12-Q / 4-KV Split-K Flash-GQA (FP8 & FP16 KV, modes 0/1/2/3, 0 spills!) ----
template <bool IS_FP8>
__global__ void __launch_bounds__(128) k_tp2_flash_gqa_splitk(
    const float* __restrict__ q,          // [M, 12, 128]
    const float* __restrict__ rel_table,  // [M, 12, 1025]
    const float* __restrict__ sinks,      // [M, 12]
    const void* __restrict__ k_buf,       // k_f8 (IS_FP8) or k_f16 (!IS_FP8)
    const void* __restrict__ v_buf,       // v_f8 (IS_FP8) or v_f16 (!IS_FP8)
    const float* __restrict__ k_sc,       // k_sc (IS_FP8) or nullptr
    const float* __restrict__ v_sc,       // v_sc (IS_FP8) or nullptr
    int kv_cap_pos, int kv_is_swa,
    const int32_t* __restrict__ slots, int slot0,
    const int32_t* __restrict__ pos_arr,
    const float* __restrict__ tree_k,     // [M, 4, 128] or nullptr
    const float* __restrict__ tree_v,     // [M, 4, 128] or nullptr
    const uint8_t* __restrict__ tree_anc,  // [M, 8] or nullptr
    const uint8_t* __restrict__ tree_dep, // [M] or nullptr
    float* __restrict__ part_m,           // [M, 12, n_splits]
    float* __restrict__ part_l,           // [M, 12, n_splits]
    float* __restrict__ part_o,           // [M, 12, n_splits, 128]
    int M, int n_splits) {
    const int kh = (int)blockIdx.x;   // 0..3
    const int sp = (int)blockIdx.y;   // 0..n_splits-1
    const int m  = (int)blockIdx.z;   // 0..M-1
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;        // 0..3
    const int lane = tid & 31;        // 0..31 -> 4 dims/lane
    if (kh >= kTp2KVHeads || sp >= n_splits || m >= M) return;

    const int sl      = slots ? slots[m] : slot0;
    const int pos     = pos_arr[m];
    const int p0_root = tree_anc ? pos_arr[0] : 0;
    const int start_p = kv_is_swa ? max(0, pos - kInkSwaWin + 1) : 0;
    const int hist_end = pos + 1;
    const int total_h = max(0, hist_end - start_p);
    const int chunk = (total_h + n_splits - 1) / n_splits;
    const int p_beg = start_p + sp * chunk;
    const int p_end = min(hist_end, p_beg + chunk);

    // Keep scaled Q in SMEM (1.5 KB) so qv[3][4] uses 0 registers -> 0 bytes local spills!
    __shared__ float sq[3][128];
    if (warp == 0) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const int h = kh * 3 + g;
            const float* qp = q + ((size_t)m * kTp2QHeads + h) * kInkHeadDim + lane * 4;
            const float4 q4 = *reinterpret_cast<const float4*>(qp);
            sq[g][lane * 4 + 0] = q4.x * 0.08838834764831845f;
            sq[g][lane * 4 + 1] = q4.y * 0.08838834764831845f;
            sq[g][lane * 4 + 2] = q4.z * 0.08838834764831845f;
            sq[g][lane * 4 + 3] = q4.w * 0.08838834764831845f;
        }
    }
    __syncthreads();

    float om[3], ol[3], oo[3][4];
    const float* rt_base = rel_table + ((size_t)m * kTp2QHeads + kh * 3) * (kInkRelExtent + 1);
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        om[g] = -1e30f;
        ol[g] = 0.0f;
        oo[g][0] = oo[g][1] = oo[g][2] = oo[g][3] = 0.0f;
    }

    if (sp == 0 && warp == 0) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            om[g] = sinks[(size_t)m * kTp2QHeads + kh * 3 + g];
            ol[g] = 1.0f;
        }
    }

    auto attend_kv = [&](int kp, float k0, float k1, float k2, float k3, float v0, float v1, float v2, float v3) {
        const int dist = pos - kp;
        const int rd = (dist >= 0 && dist < kInkRelExtent) ? dist : kInkRelExtent;
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const float4 q4 = *reinterpret_cast<const float4*>(&sq[g][lane * 4]);
            float dot = q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float sc = dot + __ldg(rt_base + (size_t)g * (kInkRelExtent + 1) + rd);
            const float nm = fmaxf(om[g], sc);
            const float a  = __expf(om[g] - nm);
            const float b  = __expf(sc - nm);
            ol[g] = ol[g] * a + b;
            oo[g][0] = oo[g][0] * a + b * v0;
            oo[g][1] = oo[g][1] * a + b * v1;
            oo[g][2] = oo[g][2] * a + b * v2;
            oo[g][3] = oo[g][3] * a + b * v3;
            om[g] = nm;
        }
    };

    for (int kp = p_beg + warp; kp < p_end; kp += 4) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (tree_anc && kp >= p0_root) {
            const int node = (int)tree_anc[m * kInkMaxTreeDepth + (kp - p0_root)];
            const size_t off = ((size_t)node * kTp2KVHeads + kh) * kInkHeadDim + lane * 4;
            const float4 k4 = *reinterpret_cast<const float4*>(tree_k + off);
            const float4 v4 = *reinterpret_cast<const float4*>(tree_v + off);
            k0 = k4.x; k1 = k4.y; k2 = k4.z; k3 = k4.w;
            v0 = v4.x; v1 = v4.y; v2 = v4.z; v3 = v4.w;
        } else {
            if (!kv_is_swa && (kp < 0 || kp >= kv_cap_pos)) continue;
            const int p_idx = kv_is_swa ? (kp % kv_cap_pos) : kp;
            const size_t hb = ((size_t)sl * kv_cap_pos + (size_t)p_idx) * kTp2KVHeads + (size_t)kh;
            const size_t b4 = hb * kInkHeadDim + (size_t)lane * 4u;
            if constexpr (IS_FP8) {
                const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(k_buf) + b4));
                const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(v_buf) + b4));
                const float ksc = __ldg(k_sc + hb);
                const float vsc = __ldg(v_sc + hb);
                const float2 kf0 = e4m3x2_to_f32x2((uint16_t)(k4 & 0xFFFFu));
                const float2 kf1 = e4m3x2_to_f32x2((uint16_t)(k4 >> 16));
                const float2 vf0 = e4m3x2_to_f32x2((uint16_t)(v4 & 0xFFFFu));
                const float2 vf1 = e4m3x2_to_f32x2((uint16_t)(v4 >> 16));
                k0 = kf0.x * ksc; k1 = kf0.y * ksc; k2 = kf1.x * ksc; k3 = kf1.y * ksc;
                v0 = vf0.x * vsc; v1 = vf0.y * vsc; v2 = vf1.x * vsc; v3 = vf1.y * vsc;
            } else {
                const __half2* kp2 = reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(k_buf) + b4);
                const __half2* vp2 = reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(v_buf) + b4);
                const float2 kf0 = __half22float2(__ldg(kp2));
                const float2 kf1 = __half22float2(__ldg(kp2 + 1));
                const float2 vf0 = __half22float2(__ldg(vp2));
                const float2 vf1 = __half22float2(__ldg(vp2 + 1));
                k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
                v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
            }
        }
        attend_kv(kp, k0, k1, k2, k3, v0, v1, v2, v3);
    }

    // Reduce across 4 warps in SMEM
    __shared__ float sm[3][4];
    __shared__ float sls[3][4];
    __shared__ float so[3][4][128];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (lane == 0) { sm[g][warp] = om[g]; sls[g][warp] = ol[g]; }
        so[g][warp][lane * 4 + 0] = oo[g][0];
        so[g][warp][lane * 4 + 1] = oo[g][1];
        so[g][warp][lane * 4 + 2] = oo[g][2];
        so[g][warp][lane * 4 + 3] = oo[g][3];
    }
    __syncthreads();
    if (warp < 3) {
        const int g = warp;
        const int h = kh * 3 + g;
        float gm = -1e30f;
        for (int w = 0; w < 4; ++w) if (sls[g][w] > 0.0f) gm = fmaxf(gm, sm[g][w]);
        float gl = 0.0f;
        float go[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < 4; ++w) {
            if (sls[g][w] > 0.0f) {
                const float sc = __expf(sm[g][w] - gm);
                gl += sls[g][w] * sc;
                go[0] += so[g][w][lane * 4 + 0] * sc;
                go[1] += so[g][w][lane * 4 + 1] * sc;
                go[2] += so[g][w][lane * 4 + 2] * sc;
                go[3] += so[g][w][lane * 4 + 3] * sc;
            }
        }
        const size_t idx = ((size_t)m * kTp2QHeads + h) * n_splits + sp;
        if (lane == 0) { part_m[idx] = gm; part_l[idx] = gl; }
        *reinterpret_cast<float4*>(part_o + idx * kInkHeadDim + lane * 4) = make_float4(go[0], go[1], go[2], go[3]);
    }
}

__global__ void __launch_bounds__(128) k_tp2_flash_gqa_merge(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int M, int n_splits) {
    const int h = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int d = threadIdx.x;
    if (h >= kTp2QHeads || m >= M || d >= kInkHeadDim) return;
    const size_t base = ((size_t)m * kTp2QHeads + h) * n_splits;
    float gm = -1e30f;
    for (int s = 0; s < n_splits; ++s) if (part_l[base + s] > 0.0f) gm = fmaxf(gm, part_m[base + s]);
    float gl = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float lv = part_l[base + s];
        if (lv > 0.0f) {
            const float sc = __expf(part_m[base + s] - gm);
            gl += lv * sc;
            acc = fmaf(part_o[(base + s) * kInkHeadDim + d], sc, acc);
        }
    }
    const size_t oi = ((size_t)m * kTp2QHeads + h) * kInkHeadDim + d;
    out[oi] = (acc / gl) * (1.0f / (1.0f + __expf(-gate[oi])));
}

// ---- Tree & Multi-Chain Commit Kernels for 4-KV-Head Rank ----
__global__ void __launch_bounds__(256) k_tp2_commit_sconv_tree(
    float* const* __restrict__ hk_pools,   // [48] each [max_slots, 3, 512]
    float* const* __restrict__ hv_pools,   // [48] each [max_slots, 3, 512]
    const float* __restrict__ stage,       // [48, tree_cap, 1024]
    const int32_t* __restrict__ acc_path,
    int n_acc, int slot0, int tree_cap) {
    const int v = (int)blockIdx.x;
    const int is_v = (int)blockIdx.y;      // 0=K, 1=V
    const int tid = threadIdx.x;
    if (v >= kInkVisits || is_v >= 2 || n_acc <= 0) return;
    float* hp = (is_v ? hv_pools[v] : hk_pools[v]) + (size_t)slot0 * 3 * kTp2KVDim;
    const float* stg = stage + (size_t)v * tree_cap * kTp2SconvCh + (is_v ? kTp2KVDim : 0);
    for (int c = tid; c < kTp2KVDim; c += 256) {
        const float o1 = hp[1 * kTp2KVDim + c];
        const float o2 = hp[2 * kTp2KVDim + c];
        float nh0, nh1, nh2;
        if (n_acc >= 3) {
            nh0 = stg[(size_t)acc_path[n_acc - 3] * kTp2SconvCh + c];
            nh1 = stg[(size_t)acc_path[n_acc - 2] * kTp2SconvCh + c];
            nh2 = stg[(size_t)acc_path[n_acc - 1] * kTp2SconvCh + c];
        } else if (n_acc == 2) {
            nh0 = o2;
            nh1 = stg[(size_t)acc_path[0] * kTp2SconvCh + c];
            nh2 = stg[(size_t)acc_path[1] * kTp2SconvCh + c];
        } else {
            nh0 = o1; nh1 = o2;
            nh2 = stg[(size_t)acc_path[0] * kTp2SconvCh + c];
        }
        hp[0 * kTp2KVDim + c] = nh0;
        hp[1 * kTp2KVDim + c] = nh1;
        hp[2 * kTp2KVDim + c] = nh2;
    }
}

__global__ void __launch_bounds__(128) k_tp2_commit_kv_tree(
    const InkKvVisitDesc* __restrict__ kvs, // [48]
    const float* __restrict__ stage_k,      // [48, tree_cap, 512]
    const float* __restrict__ stage_v,      // [48, tree_cap, 512]
    const int32_t* __restrict__ acc_path,
    int p0, int n_acc, int slot0, int tree_cap) {
    const int v   = (int)blockIdx.x;
    const int kh  = (int)blockIdx.y;        // 0..3
    const int tid = threadIdx.x;
    if (v >= kInkVisits || kh >= kTp2KVHeads) return;
    const InkKvVisitDesc kv = kvs[v];
    __shared__ float sh[8];
    for (int i = 0; i < n_acc; ++i) {
        const int node = acc_path[i];
        const int p = p0 + i;
        if (p < 0 || (!kv.is_swa && p >= kv.cap_pos)) continue;
        const int p_idx = kv.is_swa ? (p % kv.cap_pos) : p;
        const size_t soff = ((size_t)v * tree_cap + (size_t)node) * kTp2KVDim + (size_t)kh * kInkHeadDim + tid;
        tp2_kv_store_128(kv, slot0, p_idx, kh, tid, stage_k[soff], true,  sh);
        __syncthreads();
        tp2_kv_store_128(kv, slot0, p_idx, kh, tid, stage_v[soff], false, sh);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_tp2_commit_sconv_multichain(
    float* const* __restrict__ hk_pools,
    float* const* __restrict__ hv_pools,
    const float* __restrict__ stage_f32,   // [48, B, K, 1024]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ n_acc_arr,
    int B, int K) {
    const int v    = (int)blockIdx.x;
    const int is_v = (int)blockIdx.y;      // 0=K, 1=V
    const int b    = (int)blockIdx.z;
    const int tid  = threadIdx.x;
    if (v >= kInkVisits || is_v >= 2 || b >= B) return;
    const int na = n_acc_arr[b];
    if (na <= 0) return;
    const int sl = slot_ids[b];
    float* hp = (is_v ? hv_pools[v] : hk_pools[v]) + (size_t)sl * 3 * kTp2KVDim;
    const float* sb = stage_f32 + ((size_t)v * B + b) * (size_t)K * kTp2SconvCh + (is_v ? kTp2KVDim : 0);
    for (int c = tid; c < kTp2KVDim; c += 256) {
        const float o1 = hp[1 * kTp2KVDim + c];
        const float o2 = hp[2 * kTp2KVDim + c];
        float nh0, nh1, nh2;
        if (na >= 3) {
            nh0 = sb[(size_t)(na - 3) * kTp2SconvCh + c];
            nh1 = sb[(size_t)(na - 2) * kTp2SconvCh + c];
            nh2 = sb[(size_t)(na - 1) * kTp2SconvCh + c];
        } else if (na == 2) {
            nh0 = o2;
            nh1 = sb[0 * kTp2SconvCh + c];
            nh2 = sb[1 * kTp2SconvCh + c];
        } else {
            nh0 = o1; nh1 = o2;
            nh2 = sb[0 * kTp2SconvCh + c];
        }
        hp[0 * kTp2KVDim + c] = nh0;
        hp[1 * kTp2KVDim + c] = nh1;
        hp[2 * kTp2KVDim + c] = nh2;
    }
}

// ---- Per-Layer Sliced Attention Weights for One TP2 Rank ----
struct Tp2LayerWeights {
    int fmt_qkv = 0;   // kFmtQ8_0P or FMT_BF16
    int fmt_wo  = 0;   // kFmtQ8_0P or FMT_BF16
    int fmt_sink = 0;  // kFmtQ8_0P, FMT_BF16, or FMT_F32
    int fmt_dyn  = 0;  // FMT_BF16 or FMT_F32 (0 if SWA)
    // Q8_0P or BF16 contiguous buffers for this rank
    uint8_t* w_qrg  = nullptr;   // [3264, 2304] packed [w_q; w_r; w_gate]
    uint8_t* w_q    = nullptr;   // [1536, 2304] (unused when w_qrg is populated)
    uint8_t* w_r    = nullptr;   // [192,  2304]
    uint8_t* w_gate = nullptr;   // [1536, 2304]
    uint8_t* w_k    = nullptr;   // [512,  2304]
    uint8_t* w_v    = nullptr;   // [512,  2304]
    uint8_t* w_sink = nullptr;   // [12,   2304]
    uint8_t* w_wo   = nullptr;   // [2304, 1536]
    uint8_t* w_kd   = nullptr;   // [16,   2304] (global only)
    uint8_t* w_vd   = nullptr;   // [16,   2304] (global only)
    float*   sconv_k = nullptr;  // [512, 4]
    float*   sconv_v = nullptr;  // [512, 4]
    float*   q_clip  = nullptr;  // [128] or [1536]
    int      q_clip_elems = 0;
    float*   r_clip  = nullptr;  // [16] or [192]
    int      r_clip_elems = 0;
    float*   rel_proj   = nullptr; // [1024, 16] FP32
    __half*  rel_proj_T = nullptr; // [1024, 16] FP16
};

// ---- Full Per-Rank TP2 Attention State (Symmetric on GPU 0 and GPU 1!) ----
struct Tp2RankState {
    int gpu_id = -1;
    int rank   = 0;
    int sm_cc  = 0;
    int max_batch = 0;
    int max_slots = 0;
    int tree_cap  = 0;
    int kv_cap_glob = 0;
    InkKvDtype kv_dtype = InkKvDtype::FP8;

    cublasHandle_t cublas = nullptr;
    bool owns_cublas = false;
    Tp2LayerWeights L[24] = {};

    // 4-KV-head KV cache & ShortConv pools for all 48 visits
    InkKvVisitDesc kv_desc[kInkVisits] = {};
    InkKvVisitDesc* d_kv_desc_arr = nullptr;
    uint8_t* d_kv_slab = nullptr;
    float*   d_hk_pool[kInkVisits] = {};
    float*   d_hv_pool[kInkVisits] = {};
    float**  d_hk_pool_arr = nullptr;
    float**  d_hv_pool_arr = nullptr;
    float*   d_hk_snap = nullptr;       // [48, 3, 512] snapshot for rollback_slot
    float*   d_hv_snap = nullptr;       // [48, 3, 512]

    // Staging for mode 2 (tree) & mode 3 (multi-slot chain)
    float* d_stage_k = nullptr;         // [48, tree_cap, 512]
    float* d_stage_v = nullptr;         // [48, tree_cap, 512]
    float* d_stage_sconv = nullptr;     // [48, tree_cap, 1024]
    float* d_mc_stage_f32 = nullptr;    // [48, mc_cap, 1024]
    int    mc_cap = 0;

    // Scratch activations on this rank
    float*   d_in_q = nullptr;          // [MB, 2304] (used on rank 1; rank 0 uses runner's in_q directly)
    float*   d_in_k = nullptr;          // [MB, 2304]
    float*   d_in_v = nullptr;          // [MB, 2304]
    __nv_bfloat16* d_tx_q = nullptr;    // [MB, 2304] BF16 transport buffer
    __nv_bfloat16* d_tx_k = nullptr;    // [MB, 2304]
    __nv_bfloat16* d_tx_v = nullptr;    // [MB, 2304]
    __nv_bfloat16* d_tx_y = nullptr;    // [MB, 2304]
    float*   d_qrg = nullptr;           // [MB, 3264] packed Q+R+Gate output
    float*   d_q = nullptr;             // [MB, 1536]
    float*   d_r = nullptr;             // [MB, 192]
    float*   d_gate = nullptr;          // [MB, 1536]
    float*   d_k_raw = nullptr;         // [MB, 512]
    float*   d_v_raw = nullptr;         // [MB, 512]
    float*   d_k = nullptr;             // [MB, 512]
    float*   d_v = nullptr;             // [MB, 512]
    float*   d_sinks = nullptr;         // [MB, 12]
    float*   d_k_dyn = nullptr;         // [MB, 16]
    float*   d_v_dyn = nullptr;         // [MB, 16]
    float*   d_rel_table = nullptr;     // [MB, 12, 1025]
    float*   d_attn_out = nullptr;      // [MB, 1536]
    float*   d_wo_part = nullptr;       // [MB, 2304]
    float*   d_attn_pm = nullptr;       // [sp_cap, 12]
    float*   d_attn_pl = nullptr;       // [sp_cap, 12]
    float*   d_attn_po = nullptr;       // [sp_cap, 12, 128]
    uint16_t* d_x_bf16 = nullptr;       // [MB * 2304]
    uint16_t* d_w_scr  = nullptr;       // [2304 * 2304]

    // Metadata mirrors on rank 1
    int32_t* d_pos = nullptr;
    int32_t* d_slots = nullptr;
    uint8_t* d_tree_anc = nullptr;
    uint8_t* d_tree_dep = nullptr;
    int8_t*  d_sconv_lag = nullptr;
    int32_t* d_mc_slot_ids = nullptr;
    int32_t* d_mc_base_pos = nullptr;
    int32_t* d_acc_path = nullptr;
    int32_t* d_mc_n_acc = nullptr;

    void free_all() {
        if (gpu_id < 0) return;
        cudaSetDevice(gpu_id);
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        for (int il = 0; il < 24; ++il) {
            fr(L[il].w_qrg);
            fr(L[il].w_q); fr(L[il].w_r); fr(L[il].w_gate);
            fr(L[il].w_k); fr(L[il].w_v); fr(L[il].w_sink);
            fr(L[il].w_wo); fr(L[il].w_kd); fr(L[il].w_vd);
            fr(L[il].sconv_k); fr(L[il].sconv_v);
            fr(L[il].q_clip); fr(L[il].r_clip);
            fr(L[il].rel_proj); fr(L[il].rel_proj_T);
        }
        fr(d_kv_slab); fr(d_kv_desc_arr);
        for (int v = 0; v < kInkVisits; ++v) {
            if (!kv_desc[v].is_swa) {
                fr(kv_desc[v].k_f16); fr(kv_desc[v].v_f16);
                fr(kv_desc[v].k_f8);  fr(kv_desc[v].v_f8);
                fr(kv_desc[v].k_sc);  fr(kv_desc[v].v_sc);
            }
            fr(d_hk_pool[v]); fr(d_hv_pool[v]);
        }
        fr(d_hk_pool_arr); fr(d_hv_pool_arr);
        fr(d_hk_snap); fr(d_hv_snap);
        fr(d_stage_k); fr(d_stage_v); fr(d_stage_sconv); fr(d_mc_stage_f32);
        mc_cap = 0;
        fr(d_in_q); fr(d_in_k); fr(d_in_v);
        fr(d_tx_q); fr(d_tx_k); fr(d_tx_v); fr(d_tx_y);
        fr(d_qrg); fr(d_q); fr(d_r); fr(d_gate); fr(d_k_raw); fr(d_v_raw); fr(d_k); fr(d_v);
        fr(d_sinks); fr(d_k_dyn); fr(d_v_dyn); fr(d_rel_table); fr(d_attn_out); fr(d_wo_part);
        fr(d_attn_pm); fr(d_attn_pl); fr(d_attn_po); fr(d_x_bf16); fr(d_w_scr);
        fr(d_pos); fr(d_slots); fr(d_tree_anc); fr(d_tree_dep); fr(d_sconv_lag);
        fr(d_mc_slot_ids); fr(d_mc_base_pos); fr(d_acc_path); fr(d_mc_n_acc);
        if (owns_cublas && cublas) { cublasDestroy(cublas); cublas = nullptr; owns_cublas = false; }
        gpu_id = -1;
    }

    bool stage_mc_stage(int need_bk, float*& out_buf) {
        out_buf = nullptr;
        if (need_bk <= mc_cap && d_mc_stage_f32) return true;
        cudaSetDevice(gpu_id);
        const size_t bytes = (size_t)kInkVisits * (size_t)need_bk * kTp2SconvCh * sizeof(float);
        if (cudaMalloc(&out_buf, bytes) != cudaSuccess) { (void)cudaGetLastError(); out_buf = nullptr; return false; }
        return true;
    }

    void commit_mc_stage(int need_bk, float*& buf) {
        if (!buf) return;
        cudaSetDevice(gpu_id);
        if (d_mc_stage_f32) cudaFree(d_mc_stage_f32);
        d_mc_stage_f32 = buf;
        mc_cap = need_bk;
        buf = nullptr;
    }

    void abort_mc_stage(float*& buf) {
        if (!buf) return;
        cudaSetDevice(gpu_id);
        cudaFree(buf);
        buf = nullptr;
    }

    bool ensure_mc_stage(int need_bk) {
        float* staged = nullptr;
        if (!stage_mc_stage(need_bk, staged)) return false;
        commit_mc_stage(need_bk, staged);
        return true;
    }

    struct KvGrowStage {
        int      new_cap = 0;
        bool     active  = false;
        uint8_t* k_f8[kInkVisits]  = {};
        uint8_t* v_f8[kInkVisits]  = {};
        float*   k_sc[kInkVisits]  = {};
        float*   v_sc[kInkVisits]  = {};
        __half*  k_f16[kInkVisits] = {};
        __half*  v_f16[kInkVisits] = {};
    };

    void abort_grow_global_kv(KvGrowStage& stg) {
        if (gpu_id < 0) return;
        cudaSetDevice(gpu_id);
        for (int v = 0; v < kInkVisits; ++v) {
            if (stg.k_f8[v])  { cudaFree(stg.k_f8[v]);  stg.k_f8[v]  = nullptr; }
            if (stg.v_f8[v])  { cudaFree(stg.v_f8[v]);  stg.v_f8[v]  = nullptr; }
            if (stg.k_sc[v])  { cudaFree(stg.k_sc[v]);  stg.k_sc[v]  = nullptr; }
            if (stg.v_sc[v])  { cudaFree(stg.v_sc[v]);  stg.v_sc[v]  = nullptr; }
            if (stg.k_f16[v]) { cudaFree(stg.k_f16[v]); stg.k_f16[v] = nullptr; }
            if (stg.v_f16[v]) { cudaFree(stg.v_f16[v]); stg.v_f16[v] = nullptr; }
        }
        stg.active = false;
        stg.new_cap = 0;
    }

    bool stage_grow_global_kv(int new_cap, cudaStream_t st_r, KvGrowStage& stg) {
        stg = {};
        if (new_cap <= kv_cap_glob) return true;
        cudaSetDevice(gpu_id);
        INK_CK(cudaStreamSynchronize(st_r));
        const int old_cap = kv_cap_glob;
        const bool is_fp8 = (kv_dtype == InkKvDtype::FP8);
        for (int v = 0; v < kInkVisits; ++v) {
            if (kv_desc[v].is_swa) continue;
            const size_t old_el = (size_t)old_cap * kTp2KVHeads * kInkHeadDim;
            const size_t new_el = (size_t)new_cap * kTp2KVHeads * kInkHeadDim;
            if (is_fp8) {
                const size_t old_sc = (size_t)old_cap * kTp2KVHeads;
                const size_t new_sc = (size_t)new_cap * kTp2KVHeads;
                if (cudaMalloc(&stg.k_f8[v], (size_t)max_slots * new_el) != cudaSuccess ||
                    cudaMalloc(&stg.v_f8[v], (size_t)max_slots * new_el) != cudaSuccess ||
                    cudaMalloc(&stg.k_sc[v], (size_t)max_slots * new_sc * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&stg.v_sc[v], (size_t)max_slots * new_sc * sizeof(float)) != cudaSuccess) {
                    (void)cudaGetLastError();
                    abort_grow_global_kv(stg);
                    return false;
                }
                for (int sl = 0; sl < max_slots; ++sl) {
                    INK_CK(cudaMemcpyAsync(stg.k_f8[v] + (size_t)sl * new_el, kv_desc[v].k_f8 + (size_t)sl * old_el, old_el, cudaMemcpyDeviceToDevice, st_r));
                    INK_CK(cudaMemcpyAsync(stg.v_f8[v] + (size_t)sl * new_el, kv_desc[v].v_f8 + (size_t)sl * old_el, old_el, cudaMemcpyDeviceToDevice, st_r));
                    INK_CK(cudaMemcpyAsync(stg.k_sc[v] + (size_t)sl * new_sc, kv_desc[v].k_sc + (size_t)sl * old_sc, old_sc * sizeof(float), cudaMemcpyDeviceToDevice, st_r));
                    INK_CK(cudaMemcpyAsync(stg.v_sc[v] + (size_t)sl * new_sc, kv_desc[v].v_sc + (size_t)sl * old_sc, old_sc * sizeof(float), cudaMemcpyDeviceToDevice, st_r));
                }
            } else {
                if (cudaMalloc(&stg.k_f16[v], (size_t)max_slots * new_el * sizeof(__half)) != cudaSuccess ||
                    cudaMalloc(&stg.v_f16[v], (size_t)max_slots * new_el * sizeof(__half)) != cudaSuccess) {
                    (void)cudaGetLastError();
                    abort_grow_global_kv(stg);
                    return false;
                }
                for (int sl = 0; sl < max_slots; ++sl) {
                    INK_CK(cudaMemcpyAsync(stg.k_f16[v] + (size_t)sl * new_el, kv_desc[v].k_f16 + (size_t)sl * old_el, old_el * sizeof(__half), cudaMemcpyDeviceToDevice, st_r));
                    INK_CK(cudaMemcpyAsync(stg.v_f16[v] + (size_t)sl * new_el, kv_desc[v].v_f16 + (size_t)sl * old_el, old_el * sizeof(__half), cudaMemcpyDeviceToDevice, st_r));
                }
            }
        }
        INK_CK(cudaStreamSynchronize(st_r));
        stg.new_cap = new_cap;
        stg.active  = true;
        return true;
    }

    void commit_grow_global_kv(KvGrowStage& stg) {
        if (!stg.active) return;
        cudaSetDevice(gpu_id);
        const bool is_fp8 = (kv_dtype == InkKvDtype::FP8);
        for (int v = 0; v < kInkVisits; ++v) {
            if (kv_desc[v].is_swa) continue;
            if (is_fp8) {
                if (kv_desc[v].k_f8) cudaFree(kv_desc[v].k_f8);
                if (kv_desc[v].v_f8) cudaFree(kv_desc[v].v_f8);
                if (kv_desc[v].k_sc) cudaFree(kv_desc[v].k_sc);
                if (kv_desc[v].v_sc) cudaFree(kv_desc[v].v_sc);
                kv_desc[v].k_f8 = stg.k_f8[v]; stg.k_f8[v] = nullptr;
                kv_desc[v].v_f8 = stg.v_f8[v]; stg.v_f8[v] = nullptr;
                kv_desc[v].k_sc = stg.k_sc[v]; stg.k_sc[v] = nullptr;
                kv_desc[v].v_sc = stg.v_sc[v]; stg.v_sc[v] = nullptr;
            } else {
                if (kv_desc[v].k_f16) cudaFree(kv_desc[v].k_f16);
                if (kv_desc[v].v_f16) cudaFree(kv_desc[v].v_f16);
                kv_desc[v].k_f16 = stg.k_f16[v]; stg.k_f16[v] = nullptr;
                kv_desc[v].v_f16 = stg.v_f16[v]; stg.v_f16[v] = nullptr;
            }
            kv_desc[v].cap_pos = stg.new_cap;
            kv_desc[v].dev_cap = stg.new_cap;
        }
        kv_cap_glob = stg.new_cap;
        INK_CK(cudaMemcpy(d_kv_desc_arr, kv_desc, sizeof(kv_desc), cudaMemcpyHostToDevice));
        stg.active  = false;
        stg.new_cap = 0;
    }

    bool grow_global_kv(int new_cap, cudaStream_t st_r) {
        KvGrowStage stg{};
        if (!stage_grow_global_kv(new_cap, st_r, stg)) return false;
        commit_grow_global_kv(stg);
        return true;
    }
};

// ---- Host Helper: Upload Row-Sliced & Column-Sliced Q8_0P / BF16 / F32 Weights ----
inline uint8_t* tp2_upload_row_slice(int dst_gpu, const uint8_t* src_host_or_dev, bool src_is_dev,
                                     int src_gpu, int fmt, int N_total, int K, int r0, int nr) {
    const size_t row_bytes = (fmt == kFmtQ8_0P) ? (size_t)K
                           : (fmt == FMT_BF16) ? ((size_t)K * 2u)
                           : ((size_t)K * 4u);
    const size_t sc_bytes  = (fmt == kFmtQ8_0P) ? ((size_t)(K >> 5) * 2u) : 0u;
    const size_t dst_bytes = (size_t)nr * (row_bytes + sc_bytes);

    std::vector<uint8_t> hbuf(dst_bytes);
    if (src_is_dev) {
        cudaSetDevice(src_gpu);
        INK_CK(cudaMemcpy(hbuf.data(), src_host_or_dev + (size_t)r0 * row_bytes, (size_t)nr * row_bytes, cudaMemcpyDeviceToHost));
        if (fmt == kFmtQ8_0P) {
            const uint8_t* d_src = src_host_or_dev + (size_t)N_total * K + (size_t)r0 * sc_bytes;
            INK_CK(cudaMemcpy(hbuf.data() + (size_t)nr * row_bytes, d_src, (size_t)nr * sc_bytes, cudaMemcpyDeviceToHost));
        }
    } else {
        std::memcpy(hbuf.data(), src_host_or_dev + (size_t)r0 * row_bytes, (size_t)nr * row_bytes);
        if (fmt == kFmtQ8_0P) {
            std::memcpy(hbuf.data() + (size_t)nr * row_bytes,
                        src_host_or_dev + (size_t)N_total * K + (size_t)r0 * sc_bytes,
                        (size_t)nr * sc_bytes);
        }
    }
    cudaSetDevice(dst_gpu);
    uint8_t* dptr = nullptr;
    INK_CK(cudaMalloc(&dptr, std::max<size_t>(256u, dst_bytes)));
    INK_CK(cudaMemcpy(dptr, hbuf.data(), dst_bytes, cudaMemcpyHostToDevice));
    return dptr;
}

// Pack 3 row-slices (w_q, w_r, w_gate) into one contiguous Q8_0P or BF16 matrix [nr0+nr1+nr2, K]
inline uint8_t* tp2_upload_row_slice3(
    int dst_gpu, int src_gpu, int fmt, int K,
    const uint8_t* s0, int N0, int r0, int nr0,
    const uint8_t* s1, int N1, int r1, int nr1,
    const uint8_t* s2, int N2, int r2, int nr2) {
    const int ntot = nr0 + nr1 + nr2;
    const size_t rb = (fmt == kFmtQ8_0P) ? (size_t)K : ((size_t)K * 2u);
    const size_t sb = (fmt == kFmtQ8_0P) ? ((size_t)(K >> 5) * 2u) : 0u;
    const size_t q_tot = (size_t)ntot * rb;
    std::vector<uint8_t> hbuf(q_tot + (size_t)ntot * sb);
    const uint8_t* srcs[3] = { s0, s1, s2 };
    const int Ns[3]  = { N0, N1, N2 };
    const int rs[3]  = { r0, r1, r2 };
    const int nrs[3] = { nr0, nr1, nr2 };
    cudaSetDevice(src_gpu);
    size_t row_off = 0;
    for (int i = 0; i < 3; ++i) {
        INK_CK(cudaMemcpy(hbuf.data() + row_off * rb, srcs[i] + (size_t)rs[i] * rb, (size_t)nrs[i] * rb, cudaMemcpyDeviceToHost));
        if (fmt == kFmtQ8_0P) {
            const uint8_t* d_src = srcs[i] + (size_t)Ns[i] * K + (size_t)rs[i] * sb;
            INK_CK(cudaMemcpy(hbuf.data() + q_tot + row_off * sb, d_src, (size_t)nrs[i] * sb, cudaMemcpyDeviceToHost));
        }
        row_off += (size_t)nrs[i];
    }
    cudaSetDevice(dst_gpu);
    uint8_t* dptr = nullptr;
    INK_CK(cudaMalloc(&dptr, std::max<size_t>(256u, hbuf.size())));
    INK_CK(cudaMemcpy(dptr, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice));
    return dptr;
}

inline uint8_t* tp2_upload_col_slice_wo(int dst_gpu, const uint8_t* src_dev, int src_gpu,
                                        int fmt, int N_rows, int K_total, int c0, int K_sub) {
    cudaSetDevice(src_gpu);
    if (fmt == kFmtQ8_0P) {
        const size_t src_q_bytes = (size_t)N_rows * K_total;
        const size_t src_d_bytes = (size_t)N_rows * (K_total >> 5) * 2u;
        std::vector<uint8_t> hsrc(src_q_bytes + src_d_bytes);
        INK_CK(cudaMemcpy(hsrc.data(), src_dev, hsrc.size(), cudaMemcpyDeviceToHost));
        const size_t dst_q_bytes = (size_t)N_rows * K_sub;
        const size_t dst_d_bytes = (size_t)N_rows * (K_sub >> 5) * 2u;
        std::vector<uint8_t> hdst(dst_q_bytes + dst_d_bytes);
        for (int r = 0; r < N_rows; ++r) {
            std::memcpy(hdst.data() + (size_t)r * K_sub,
                        hsrc.data() + (size_t)r * K_total + c0, (size_t)K_sub);
            std::memcpy(hdst.data() + dst_q_bytes + (size_t)r * (K_sub >> 5) * 2u,
                        hsrc.data() + src_q_bytes + (size_t)r * (K_total >> 5) * 2u + (size_t)(c0 >> 5) * 2u,
                        (size_t)(K_sub >> 5) * 2u);
        }
        cudaSetDevice(dst_gpu);
        uint8_t* dptr = nullptr;
        INK_CK(cudaMalloc(&dptr, hdst.size()));
        INK_CK(cudaMemcpy(dptr, hdst.data(), hdst.size(), cudaMemcpyHostToDevice));
        return dptr;
    } else {
        // FMT_BF16
        std::vector<uint16_t> hsrc((size_t)N_rows * K_total);
        INK_CK(cudaMemcpy(hsrc.data(), src_dev, hsrc.size() * 2u, cudaMemcpyDeviceToHost));
        std::vector<uint16_t> hdst((size_t)N_rows * K_sub);
        for (int r = 0; r < N_rows; ++r) {
            std::memcpy(hdst.data() + (size_t)r * K_sub,
                        hsrc.data() + (size_t)r * K_total + c0, (size_t)K_sub * 2u);
        }
        cudaSetDevice(dst_gpu);
        uint8_t* dptr = nullptr;
        INK_CK(cudaMalloc(&dptr, hdst.size() * 2u));
        INK_CK(cudaMemcpy(dptr, hdst.data(), hdst.size() * 2u, cudaMemcpyHostToDevice));
        return dptr;
    }
}

// ---- Linear Helper on a Single TP2 Rank (Supports Q8_0P, BF16, F32 + Fast-Prefill W8A8!) ----
inline void tp2_linear(
    Tp2RankState& R, cudaStream_t st,
    const uint8_t* W, int fmt, int N, int K,
    const float* X, float* Y, int M,
    bool fast_prefill, bool exact_x, bool batch_invar = false) {
    const float alpha = 1.0f, beta = 0.0f;
    if (fmt == kFmtQ8_0P) {
        const int8_t*   wq = reinterpret_cast<const int8_t*>(W);
        const uint16_t* wd = reinterpret_cast<const uint16_t*>(W + (size_t)N * K);
        if (fast_prefill && !exact_x && R.sm_cc >= 80 && M >= 64 && (N % 16 == 0) && (K % 32 == 0)) {
            fastpf::launch_w8a8_q8p_linear(st, wq, wd, N, K, X, Y, M, R.d_x_bf16);
            return;
        }
        if (M <= 16 || (exact_x && M <= 64) || (N < 16)) {
            k_q8p_mv_m1<4><<<dim3((N + 7) / 8, M), 128, 0, st>>>(wq, wd, N, K, X, Y, nullptr, nullptr, nullptr, 0.0f);
            return;
        }
        const size_t x4 = ((size_t)M * K) >> 2;
        __half* x16 = reinterpret_cast<__half*>(R.d_x_bf16);
        k_q8p_f32_to_f16_vec4<<<(unsigned)((x4 + 255u) / 256u), 256, 0, st>>>(X, x16, x4);
        const size_t n8 = ((size_t)N * K) >> 3;
        __half* w16 = reinterpret_cast<__half*>(R.d_w_scr);
        k_q8p_decode_f16_vec8<<<(unsigned)((n8 + 255u) / 256u), 256, 0, st>>>(wq, wd, n8, w16);
        INK_CUBLAS_CK(cublasGemmEx(
            R.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
            w16, CUDA_R_16F, K, x16, CUDA_R_16F, K,
            &beta, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (fmt == FMT_BF16) {
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(W);
        if (fast_prefill && !exact_x && R.sm_cc >= 80 && M >= 64 && (N % 16 == 0) && (K % 32 == 0)) {
            fastpf::launch_w8a8_bf16_linear(st, wb, N, K, X, Y, M, R.d_x_bf16, R.d_w_scr);
            return;
        }
        if (M <= 16 || (exact_x && M <= 64)) {
            const int g = (N + 7) / 8;
            for (int m0 = 0; m0 < M; m0 += 16) {
                const int mc = (M - m0 < 16) ? (M - m0) : 16;
                InkMultiProj mp{};
                mp.count = 1; mp.W[0] = W; mp.Y[0] = Y + (size_t)m0 * N; mp.N[0] = N; mp.cumN[0] = 0; mp.cumN[1] = N;
                const float* xp = X + (size_t)m0 * K;
                if (mc == 1 && !batch_invar) k_ink_gemv_multi_bf16<1, false><<<g, 128, 0, st>>>(mp, xp, mc, K);
                else if (mc <= 4)            k_ink_gemv_multi_bf16<4, false><<<g, 128, 0, st>>>(mp, xp, mc, K);
                else if (mc <= 8) k_ink_gemv_multi_bf16<8, false><<<g, 128, 0, st>>>(mp, xp, mc, K);
                else              k_ink_gemv_multi_bf16<16, false><<<g, 128, 0, st>>>(mp, xp, mc, K);
            }
            return;
        }
        const size_t n_x = (size_t)M * K;
        k_ink_f32_to_bf16<<<((n_x + 3) / 4 + 255) / 256, 256, 0, st>>>(X, reinterpret_cast<__nv_bfloat16*>(R.d_x_bf16), n_x);
        INK_CUBLAS_CK(cublasGemmEx(
            R.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
            wb, CUDA_R_16BF, K, R.d_x_bf16, CUDA_R_16BF, K,
            &beta, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // FMT_F32 (tiny sink / dyn sconv projections): exact GEMV for M<=16 (bit-identical across M=1..16!)
        if (M <= 16 || (exact_x && M <= 64)) {
            const int grid = (N + 7) / 8;
            for (int m0 = 0; m0 < M; m0 += 16) {
                const int mc = (M - m0 < 16) ? (M - m0) : 16;
                const float* xp = X + (size_t)m0 * K;
                float* yp = Y + (size_t)m0 * N;
                if (mc == 1 && !batch_invar) k_ink_gemv_f32<1><<<grid, 256, 0, st>>>(reinterpret_cast<const float*>(W), xp, yp, mc, N, K);
                else if (mc <= 4)            k_ink_gemv_f32<4><<<grid, 256, 0, st>>>(reinterpret_cast<const float*>(W), xp, yp, mc, N, K);
                else if (mc <= 8) k_ink_gemv_f32<8><<<grid, 256, 0, st>>>(reinterpret_cast<const float*>(W), xp, yp, mc, N, K);
                else              k_ink_gemv_f32<16><<<grid, 256, 0, st>>>(reinterpret_cast<const float*>(W), xp, yp, mc, N, K);
            }
            return;
        }
        INK_CUBLAS_CK(cublasGemmEx(
            R.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
            W, CUDA_R_32F, K, X, CUDA_R_32F, K,
            &beta, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
}

// ---- Execute Full Sharded Attention Sublayer (QKV -> PostQKV -> Attn -> WO) on ONE TP2 Rank ----
inline void tp2_run_attn_rank(
    Tp2RankState& R, cudaStream_t st,
    int visit, int ip, bool is_swa,
    const float* in_q, const float* in_k, const float* in_v,
    int M, int mode, int slot0, int p0_val,
    int mc_B, int mc_K,
    const int32_t* d_pos, const int32_t* d_slots,
    const uint8_t* d_tree_anc, const uint8_t* d_tree_dep, const int8_t* d_sconv_lag,
    const int32_t* d_mc_slot_ids, const int32_t* d_mc_base_pos,
    float* wo_out, bool fast_prefill, bool exact_x,
    cudaEvent_t ev_k_rx = nullptr, cudaEvent_t ev_v_rx = nullptr,
    const uint8_t* in_k_i8 = nullptr, const uint8_t* in_v_i8 = nullptr,
    float* in_k_dst = nullptr, float* in_v_dst = nullptr,
    bool batch_invar = false) {
    const Tp2LayerWeights& LW = R.L[ip];
    const size_t n_hid = (size_t)M * kInkHidden;
    const size_t n_blk = (size_t)M * (kInkHidden >> 5);

    // 1. Q+R+Gate (packed single GEMM!) + Sink using in_q FIRST (overlaps with K/V P2P copy on rank 1!)
    if (LW.w_qrg) {
        tp2_linear(R, st, LW.w_qrg, LW.fmt_qkv, kTp2QrgDim, kInkHidden, in_q, R.d_qrg, M, fast_prefill, exact_x, batch_invar);
        k_tp2_split_qrg<<<dim3((kTp2QrgDim + 255) / 256, M), 256, 0, st>>>(R.d_qrg, R.d_q, R.d_r, R.d_gate, M);
    } else {
        tp2_linear(R, st, LW.w_q,    LW.fmt_qkv,  kTp2QDim,  kInkHidden, in_q, R.d_q,     M, fast_prefill, exact_x, batch_invar);
        tp2_linear(R, st, LW.w_r,    LW.fmt_qkv,  kTp2RDim,  kInkHidden, in_q, R.d_r,     M, fast_prefill, exact_x, batch_invar);
        tp2_linear(R, st, LW.w_gate, LW.fmt_qkv,  kTp2QDim,  kInkHidden, in_q, R.d_gate,  M, fast_prefill, exact_x, batch_invar);
    }
    tp2_linear(R, st, LW.w_sink, LW.fmt_sink, kTp2QHeads, kInkHidden, in_q, R.d_sinks, M, false, exact_x, batch_invar);

    // Wait for K input if overlapped copy is active on rank 1
    if (ev_k_rx) {
        INK_CK(cudaStreamWaitEvent(st, ev_k_rx, 0));
        if (in_k_i8 && in_k_dst) {
            k_tp2_dequant_i8_b32<<<(unsigned)((n_blk + 7u) / 8u), 256, 0, st>>>(
                reinterpret_cast<const int8_t*>(in_k_i8),
                reinterpret_cast<const float*>(in_k_i8 + n_hid), in_k_dst, n_blk);
            in_k = in_k_dst;
        }
    }
    tp2_linear(R, st, LW.w_k, LW.fmt_qkv, kTp2KVDim, kInkHidden, in_k, R.d_k_raw, M, fast_prefill, exact_x, batch_invar);
    const float* kd_ptr = nullptr;
    const float* vd_ptr = nullptr;
    if (!is_swa && LW.w_kd) {
        tp2_linear(R, st, LW.w_kd, LW.fmt_dyn, kTp2KVHeads * 4, kInkHidden, in_k, R.d_k_dyn, M, false, exact_x, batch_invar);
        kd_ptr = R.d_k_dyn;
    }

    // Wait for V input if overlapped copy is active on rank 1
    if (ev_v_rx) {
        INK_CK(cudaStreamWaitEvent(st, ev_v_rx, 0));
        if (in_v_i8 && in_v_dst) {
            k_tp2_dequant_i8_b32<<<(unsigned)((n_blk + 7u) / 8u), 256, 0, st>>>(
                reinterpret_cast<const int8_t*>(in_v_i8),
                reinterpret_cast<const float*>(in_v_i8 + n_hid), in_v_dst, n_blk);
            in_v = in_v_dst;
        }
    }
    tp2_linear(R, st, LW.w_v, LW.fmt_qkv, kTp2KVDim, kInkHidden, in_v, R.d_v_raw, M, fast_prefill, exact_x, batch_invar);
    if (!is_swa && LW.w_vd) {
        tp2_linear(R, st, LW.w_vd, LW.fmt_dyn, kTp2KVHeads * 4, kInkHidden, in_v, R.d_v_dyn, M, false, exact_x, batch_invar);
        vd_ptr = R.d_v_dyn;
    }

    // 2. Post-QKV: K/V ShortConv4 + Q/K/V/R Clip + V RMSNorm + Global Tau + KV Write/Stage
    if ((mode == 0 && M == 1) || mode == 1 || mode == 2) {
        k_tp2_post_qkv_fused<<<dim3(32, M), 128, 0, st>>>(
            R.d_q, LW.q_clip, LW.q_clip_elems,
            R.d_k_raw, R.d_v_raw, LW.sconv_k, LW.sconv_v,
            kd_ptr, vd_ptr, R.d_hk_pool[visit], R.d_hv_pool[visit],
            R.d_k, R.d_v, R.d_r, LW.r_clip, LW.r_clip_elems,
            (mode == 1) ? d_slots : nullptr, slot0, d_pos,
            (mode == 2) ? d_sconv_lag : nullptr,
            (mode == 2) ? (R.d_stage_k + (size_t)visit * R.tree_cap * kTp2KVDim) : nullptr,
            (mode == 2) ? (R.d_stage_v + (size_t)visit * R.tree_cap * kTp2KVDim) : nullptr,
            (mode == 2) ? (R.d_stage_sconv + (size_t)visit * R.tree_cap * kTp2SconvCh) : nullptr,
            R.kv_desc[visit], !is_swa, mode, M);
    } else if (mode == 3) {
        float* stg_f32 = R.d_mc_stage_f32 ? (R.d_mc_stage_f32 + (size_t)visit * mc_B * mc_K * kTp2SconvCh) : nullptr;
        k_tp2_post_qkv_multichain<<<dim3(32, mc_B), 128, 0, st>>>(
            R.d_q, LW.q_clip, LW.q_clip_elems,
            R.d_k_raw, R.d_v_raw, LW.sconv_k, LW.sconv_v,
            kd_ptr, vd_ptr, R.d_hk_pool[visit], R.d_hv_pool[visit],
            stg_f32, R.d_r, LW.r_clip, LW.r_clip_elems,
            d_mc_slot_ids, d_mc_base_pos, R.kv_desc[visit], !is_swa, mc_B, mc_K);
    } else {
        // mode == 0, M >= 2 (prefill or short multi-token window)
        float* hk_slot = R.d_hk_pool[visit] + (size_t)slot0 * 3 * kTp2KVDim;
        float* hv_slot = R.d_hv_pool[visit] + (size_t)slot0 * 3 * kTp2KVDim;
        if (M > 16) {
            dim3 gs((kTp2KVDim + 255) / 256, (M + 15) / 16);
            k_ink_sconv4_seq_par<<<gs, 256, 0, st>>>(R.d_k_raw, LW.sconv_k, kd_ptr, hk_slot, R.d_k, M, kTp2KVDim, kTp2KVHeads, false);
            k_ink_sconv4_save_hist<<<(kTp2KVDim + 255) / 256, 256, 0, st>>>(R.d_k_raw, hk_slot, M, kTp2KVDim);
            k_ink_sconv4_seq_par<<<gs, 256, 0, st>>>(R.d_v_raw, LW.sconv_v, vd_ptr, hv_slot, R.d_v, M, kTp2KVDim, kTp2KVHeads, false);
            k_ink_sconv4_save_hist<<<(kTp2KVDim + 255) / 256, 256, 0, st>>>(R.d_v_raw, hv_slot, M, kTp2KVDim);
        } else {
            k_ink_sconv4_seq<<<(kTp2KVDim + 255) / 256, 256, 0, st>>>(R.d_k_raw, LW.sconv_k, kd_ptr, hk_slot, R.d_k, M, kTp2KVDim, kTp2KVHeads, true, false);
            k_ink_sconv4_seq<<<(kTp2KVDim + 255) / 256, 256, 0, st>>>(R.d_v_raw, LW.sconv_v, vd_ptr, hv_slot, R.d_v, M, kTp2KVDim, kTp2KVHeads, true, false);
        }
        k_tp2_qkvr_clip_tau_kv<<<dim3(32, M), 128, 0, st>>>(
            R.d_q, LW.q_clip, LW.q_clip_elems,
            R.d_k, R.d_v, R.d_r, LW.r_clip, LW.r_clip_elems,
            d_pos, slot0, R.kv_desc[visit], !is_swa, M);
    }

    // 3. Attention (12 Q / 4 KV heads!)
    if (mode == 0 && M >= 32 && R.sm_cc >= 80) {
        fastpf::launch_pf_attn_gqa3(
            st, is_swa, R.d_q, R.d_r, LW.rel_proj_T,
            R.d_sinks, R.d_gate, R.kv_desc[visit], slot0, p0_val, M,
            0, kTp2QHeads, R.d_attn_out);
    } else {
        k_tp2_rel_table<<<dim3(kTp2QHeads, M), 256, 0, st>>>(R.d_r, LW.rel_proj, R.d_rel_table, M);
        const int n_sp = ((mode == 0 && M == 1) || mode == 2) ? (is_swa ? 16 : kInkAttnMaxSplits) : kInkAttnSplits;
        const InkKvVisitDesc& kd = R.kv_desc[visit];
        if (kd.kv_fmt == 1) {
            k_tp2_flash_gqa_splitk<true><<<dim3(kTp2KVHeads, n_sp, M), 128, 0, st>>>(
                R.d_q, R.d_rel_table, R.d_sinks, kd.k_f8, kd.v_f8, kd.k_sc, kd.v_sc, kd.cap_pos, kd.is_swa,
                (mode == 1 || mode == 3) ? d_slots : nullptr, slot0, d_pos,
                (mode == 2) ? R.d_k : nullptr, (mode == 2) ? R.d_v : nullptr,
                (mode == 2) ? d_tree_anc : nullptr, (mode == 2) ? d_tree_dep : nullptr,
                R.d_attn_pm, R.d_attn_pl, R.d_attn_po, M, n_sp);
        } else {
            k_tp2_flash_gqa_splitk<false><<<dim3(kTp2KVHeads, n_sp, M), 128, 0, st>>>(
                R.d_q, R.d_rel_table, R.d_sinks, kd.k_f16, kd.v_f16, nullptr, nullptr, kd.cap_pos, kd.is_swa,
                (mode == 1 || mode == 3) ? d_slots : nullptr, slot0, d_pos,
                (mode == 2) ? R.d_k : nullptr, (mode == 2) ? R.d_v : nullptr,
                (mode == 2) ? d_tree_anc : nullptr, (mode == 2) ? d_tree_dep : nullptr,
                R.d_attn_pm, R.d_attn_pl, R.d_attn_po, M, n_sp);
        }
        k_tp2_flash_gqa_merge<<<dim3(kTp2QHeads, M), 128, 0, st>>>(
            R.d_attn_pm, R.d_attn_pl, R.d_attn_po, R.d_gate, R.d_attn_out, M, n_sp);
    }

    // 4. Column-Sharded Output Projection wo [2304, 1536] -> partial [M, 2304] FP32
    tp2_linear(R, st, LW.w_wo, LW.fmt_wo, kInkHidden, kTp2QDim, R.d_attn_out, wo_out, M, fast_prefill, exact_x, batch_invar);
}

// ---- Coordinator for Both TP2 Ranks (P2P + Pinned Host-RAM Fallback) ----
struct InkTp2Engine {
    bool ready = false;
    bool p2p   = false;
    Tp2RankState rk[2];

    bool grow_global_kv_atomic(int new_cap, cudaStream_t st0, cudaStream_t st1, int primary_gpu) {
        if (new_cap <= rk[0].kv_cap_glob && new_cap <= rk[1].kv_cap_glob) return true;
        Tp2RankState::KvGrowStage s0{}, s1{};
        const bool ok0 = rk[0].stage_grow_global_kv(new_cap, st0, s0);
        const bool ok1 = ok0 && rk[1].stage_grow_global_kv(new_cap, st1, s1);
        if (!ok0 || !ok1) {
            rk[0].abort_grow_global_kv(s0);
            rk[1].abort_grow_global_kv(s1);
            cudaSetDevice(primary_gpu);
            return false;
        }
        rk[0].commit_grow_global_kv(s0);
        rk[1].commit_grow_global_kv(s1);
        cudaSetDevice(primary_gpu);
        return true;
    }
    cudaStream_t peer_copy_st   = nullptr;
    cudaEvent_t  ev_attn_ready  = nullptr;
    cudaEvent_t  ev_q_ready     = nullptr;
    cudaEvent_t  ev_k_ready     = nullptr;
    cudaEvent_t  ev_v_ready     = nullptr;
    cudaEvent_t  ev_q_rx        = nullptr;
    cudaEvent_t  ev_k_rx        = nullptr;
    cudaEvent_t  ev_v_rx        = nullptr;
    cudaEvent_t  ev_moe_x_ready = nullptr;
    cudaEvent_t  ev_moe_x_rx    = nullptr;
    // Pinned host bounce buffers for non-P2P fallback (TUNDRA_INK_TP_NO_P2P=1)
    float*   h_in_q = nullptr;
    float*   h_in_k = nullptr;
    float*   h_in_v = nullptr;
    int32_t* h_meta = nullptr;

    void free_all() {
        auto de0 = [&](cudaEvent_t& e) {
            if (e && rk[0].gpu_id >= 0) { cudaSetDevice(rk[0].gpu_id); cudaEventDestroy(e); e = nullptr; }
        };
        auto de1 = [&](cudaEvent_t& e) {
            if (e && rk[1].gpu_id >= 0) { cudaSetDevice(rk[1].gpu_id); cudaEventDestroy(e); e = nullptr; }
        };
        de0(ev_attn_ready); de0(ev_q_ready); de0(ev_k_ready); de0(ev_v_ready); de0(ev_moe_x_ready);
        de1(ev_q_rx); de1(ev_k_rx); de1(ev_v_rx); de1(ev_moe_x_rx);
        if (peer_copy_st && rk[1].gpu_id >= 0) {
            cudaSetDevice(rk[1].gpu_id);
            cudaStreamDestroy(peer_copy_st);
            peer_copy_st = nullptr;
        }
        if (h_in_q) { cudaFreeHost(h_in_q); h_in_q = nullptr; }
        if (h_in_k) { cudaFreeHost(h_in_k); h_in_k = nullptr; }
        if (h_in_v) { cudaFreeHost(h_in_v); h_in_v = nullptr; }
        if (h_meta) { cudaFreeHost(h_meta); h_meta = nullptr; }
        rk[0].free_all();
        rk[1].free_all();
        ready = false;
        p2p   = false;
    }
};

}  // namespace strata::ink::tp2
