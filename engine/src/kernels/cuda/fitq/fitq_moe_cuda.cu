// SPDX-License-Identifier: MIT
// src/kernels/cuda/fitq/fitq_moe_cuda.cu - High-throughput model-agnostic FITQ CUDA grouped MoE engine.
//
// Features:
//   - Lane-invariant PrecomputedV4Lane decoding covering all fq2p5..fq6 (0 spills on sm_86).
//   - Dedicated V4-only fast path (zero generic fallback bloat in inner loop -> <= 64 regs, max SM occupancy)
//     plus general path supporting all 15 FITQ 2.0 codes and plain8.
//   - 4-stage cp.async ring pipelining for decode (M=1 direct; M=2..16 deduplicated via shared-memory parallel planner).
//   - 2x2 warp-tiled (BN=32, BM=64) Ampere INT8 Tensor Core (mma.sync.aligned.m16n8k32) grouped prefill with
//     cooperative weight decoding, 16-byte uint4 activation loads, and double-buffered smem (1 barrier per 32 cols).
#include "strata/kernels/fitq_cuda.hpp"
#include "fitq_dev_codes.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace strata::kernels::fitq {

namespace {

inline bool cuda_check(cudaError_t rc, const char* what, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(rc);
    return false;
}

__device__ __forceinline__ int dp4a_s8(uint32_t a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(static_cast<int>(a), b, c);
#else
    int acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int8_t qa = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
        const int8_t qb = static_cast<int8_t>((static_cast<uint32_t>(b) >> (8 * i)) & 0xFFu);
        acc += static_cast<int>(qa) * static_cast<int>(qb);
    }
    return acc;
#endif
}

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_PENDING>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_PENDING) : "memory");
#endif
}

// In-register 1-warp (32 lanes x 4 floats = 128 floats) Sylvester FWHT for any power-of-2 rot in [1, 128].
__device__ __forceinline__ void warp_fwht128_r4_scaled(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane, uint32_t rot, float extra_scale) {
    if (rot <= 1u) {
        v0 *= extra_scale; v1 *= extra_scale; v2 *= extra_scale; v3 *= extra_scale;
        return;
    }
    if (rot == 128u) {
        {
            const float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
            v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3;
        }
        #pragma unroll
        for (int s = 0; s < 5; ++s) {
            const int xb = 1 << s;
            const bool hi = (lane & static_cast<uint32_t>(xb)) != 0u;
            const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, xb);
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, xb);
            const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, xb);
            const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, xb);
            v0 = hi ? (o0 - v0) : (v0 + o0);
            v1 = hi ? (o1 - v1) : (v1 + o1);
            v2 = hi ? (o2 - v2) : (v2 + o2);
            v3 = hi ? (o3 - v3) : (v3 + o3);
        }
        const float sc = 0.08838834764831845f * extra_scale;  // 1/sqrt(128) * extra_scale
        v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
        return;
    }
    if (rot >= 2u) {
        const float a0 = v0 + v1, a1 = v0 - v1;
        const float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    if (rot >= 4u) {
        const float a0 = v0 + v2, a2 = v0 - v2;
        const float a1 = v1 + v3, a3 = v1 - v3;
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    for (uint32_t h = 4u, xb = 1u; h < rot; h <<= 1, xb <<= 1) {
        const bool hi = (lane & xb) != 0u;
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, static_cast<int>(xb));
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, static_cast<int>(xb));
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, static_cast<int>(xb));
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, static_cast<int>(xb));
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    const float sc = rsqrtf(static_cast<float>(rot)) * extra_scale;
    v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
}

__device__ __forceinline__ void warp_fwht128_r4(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane, uint32_t rot) {
    warp_fwht128_r4_scaled(v0, v1, v2, v3, lane, rot, 1.0f);
}

__device__ __forceinline__ void apply_output_mask4(
    float& v0, float& v1, float& v2, float& v3,
    const uint32_t* __restrict__ mask, uint32_t gc) {
    if (mask != nullptr) {
        const uint32_t mw = __ldg(mask + (gc >> 5));
        const uint32_t m4 = (mw >> (gc & 31u)) & 15u;
        if ((m4 & 1u) == 0u) v0 = 0.0f;
        if ((m4 & 2u) == 0u) v1 = 0.0f;
        if ((m4 & 4u) == 0u) v2 = 0.0f;
        if ((m4 & 8u) == 0u) v3 = 0.0f;
    }
}

__device__ __forceinline__ float fitq_clamped_relu2_f32(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    const float c = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(x * inv_clamp)) : x;
    return (c > 0.0f) ? (c * c) : 0.0f;
}

// ---- GPU-side expert deduplication / prefill tile-work planner ----
struct FitqMoEPlanView {
    int32_t* n_work;
    int32_t* work_eid;
    int32_t* work_off;
    int32_t* work_cnt;
    int32_t* sorted_slot;
    int32_t* sorted_tok;
    int32_t* exp_cnt;
    int32_t* exp_off;
};

inline FitqMoEPlanView carve_plan(int32_t* base, uint32_t n_experts, uint32_t slots) noexcept {
    const uint32_t max_work = n_experts + slots + 16u;
    FitqMoEPlanView p{};
    int32_t* cur = base;
    p.n_work      = cur; cur += 16u;
    p.work_eid    = cur; cur += max_work;
    p.work_off    = cur; cur += max_work;
    p.work_cnt    = cur; cur += max_work;
    p.sorted_slot = cur; cur += slots;
    p.sorted_tok  = cur; cur += slots;
    p.exp_cnt     = cur; cur += n_experts;
    p.exp_off     = cur;
    return p;
}

__global__ void __launch_bounds__(256, 1)
fitq_moe_plan_smem_kernel(
    const int32_t* __restrict__ expert_ids,
    uint32_t n_experts,
    uint32_t slots,
    uint32_t top_k,
    uint32_t tile_m,
    int32_t* __restrict__ d_n_work,
    int32_t* __restrict__ d_work_eid,
    int32_t* __restrict__ d_work_off,
    int32_t* __restrict__ d_work_cnt,
    int32_t* __restrict__ d_sorted_slot,
    int32_t* __restrict__ d_sorted_tok) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_wcnt[512];
    __shared__ int32_t s_woff[512];
    __shared__ int32_t s_warp_sum[16];
    __shared__ int32_t s_warp_wsum[16];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (uint32_t e = tid; e < 512u; e += 256u) { s_cnt[e] = 0; s_wcnt[e] = 0; }
    __syncthreads();

    for (uint32_t s = tid; s < slots; s += 256u) {
        const int32_t eid = expert_ids[s];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();

    const int n_chunks = (n_experts <= 256u) ? 1 : 2;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const uint32_t e = static_cast<uint32_t>(ch * 256) + tid;
        const int32_t c = (e < n_experts) ? s_cnt[e] : 0;
        const int32_t wc = (c > 0) ? ((tile_m == 0u) ? 1 : ((c + static_cast<int32_t>(tile_m) - 1) / static_cast<int32_t>(tile_m))) : 0;
        s_wcnt[e] = wc;

        int32_t pc = c, pwc = wc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t nc = __shfl_up_sync(0xFFFFFFFFu, pc, off);
            const int32_t nwc = __shfl_up_sync(0xFFFFFFFFu, pwc, off);
            if (lane >= static_cast<uint32_t>(off)) { pc += nc; pwc += nwc; }
        }
        s_off[e] = pc - c;
        s_woff[e] = pwc - wc;
        if (lane == 31u) {
            s_warp_sum[ch * 8 + warp] = pc;
            s_warp_wsum[ch * 8 + warp] = pwc;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const int nw = n_chunks * 8;
        int32_t ws = (static_cast<int>(lane) < nw) ? s_warp_sum[lane] : 0;
        int32_t wws = (static_cast<int>(lane) < nw) ? s_warp_wsum[lane] : 0;
        const int32_t ws_orig = ws, wws_orig = wws;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int32_t n1 = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            const int32_t n2 = __shfl_up_sync(0xFFFFFFFFu, wws, off);
            if (lane >= static_cast<uint32_t>(off)) { ws += n1; wws += n2; }
        }
        if (static_cast<int>(lane) < nw) {
            s_warp_sum[lane] = ws - ws_orig;
            s_warp_wsum[lane] = wws - wws_orig;
        }
        if (static_cast<int>(lane) == nw - 1) *d_n_work = wws;
    }
    __syncthreads();

    for (int ch = 0; ch < n_chunks; ++ch) {
        const uint32_t e = static_cast<uint32_t>(ch * 256) + tid;
        if (e < n_experts) {
            const int32_t c = s_cnt[e];
            const int32_t base_off = s_off[e] + s_warp_sum[ch * 8 + warp];
            const int32_t base_woff = s_woff[e] + s_warp_wsum[ch * 8 + warp];
            s_off[e] = base_off;
            s_cnt[e] = 0;
            if (c > 0) {
                if (tile_m == 0u) {
                    d_work_eid[base_woff] = static_cast<int32_t>(e);
                    d_work_off[base_woff] = base_off;
                    d_work_cnt[base_woff] = c;
                } else {
                    const int32_t wc = s_wcnt[e];
                    for (int32_t t = 0; t < wc; ++t) {
                        const int32_t pos = t * static_cast<int32_t>(tile_m);
                        const int32_t rem = c - pos;
                        d_work_eid[base_woff + t] = static_cast<int32_t>(e);
                        d_work_off[base_woff + t] = base_off + pos;
                        d_work_cnt[base_woff + t] = (rem < static_cast<int32_t>(tile_m)) ? rem : static_cast<int32_t>(tile_m);
                    }
                }
            }
        }
    }
    __syncthreads();

    for (uint32_t s = tid; s < slots; s += 256u) {
        const int32_t eid = expert_ids[s];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
            const int32_t pos = s_off[eid] + atomicAdd(&s_cnt[eid], 1);
            d_sorted_slot[pos] = static_cast<int32_t>(s);
            d_sorted_tok[pos] = static_cast<int32_t>(s / top_k);
        }
    }
}

__global__ void __launch_bounds__(256, 1)
fitq_moe_plan_global_kernel(
    const int32_t* __restrict__ expert_ids,
    uint32_t n_experts,
    uint32_t slots,
    uint32_t top_k,
    uint32_t tile_m,
    int32_t* __restrict__ d_n_work,
    int32_t* __restrict__ d_work_eid,
    int32_t* __restrict__ d_work_off,
    int32_t* __restrict__ d_work_cnt,
    int32_t* __restrict__ d_sorted_slot,
    int32_t* __restrict__ d_sorted_tok,
    int32_t* __restrict__ d_exp_cnt,
    int32_t* __restrict__ d_exp_off) {
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) d_exp_cnt[e] = 0;
    __syncthreads();
    for (uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
        const int32_t eid = expert_ids[s];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) atomicAdd(&d_exp_cnt[eid], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        int32_t off = 0, nw = 0;
        for (uint32_t e = 0; e < n_experts; ++e) {
            const int32_t cnt = d_exp_cnt[e];
            d_exp_off[e] = off;
            d_exp_cnt[e] = 0;
            if (cnt > 0) {
                if (tile_m == 0u) {
                    d_work_eid[nw] = static_cast<int32_t>(e);
                    d_work_off[nw] = off;
                    d_work_cnt[nw] = cnt;
                    ++nw;
                } else {
                    for (int32_t pos = 0; pos < cnt; pos += static_cast<int32_t>(tile_m)) {
                        const int32_t rem = cnt - pos;
                        d_work_eid[nw] = static_cast<int32_t>(e);
                        d_work_off[nw] = off + pos;
                        d_work_cnt[nw] = (rem < static_cast<int32_t>(tile_m)) ? rem : static_cast<int32_t>(tile_m);
                        ++nw;
                    }
                }
                off += cnt;
            }
        }
        d_exp_off[n_experts] = off;
        *d_n_work = nw;
    }
    __syncthreads();
    for (uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
        const int32_t eid = expert_ids[s];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
            const int32_t pos = d_exp_off[eid] + atomicAdd(&d_exp_cnt[eid], 1);
            d_sorted_slot[pos] = static_cast<int32_t>(s);
            d_sorted_tok[pos] = static_cast<int32_t>(s / top_k);
        }
    }
}

// Multi-block parallel planner for large prefill batches (slots > 2048, n_experts <= 512):
// distributes histogram & scatter across 32 CTAs instead of serializing 32K slots on 1 SM.
__global__ void __launch_bounds__(256, 2)
fitq_moe_plan_hist_kernel(
    const int32_t* __restrict__ expert_ids,
    uint32_t n_experts,
    uint32_t slots,
    int32_t* __restrict__ d_exp_cnt) {
    __shared__ int32_t s_cnt[512];
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < n_experts; e += 256u) s_cnt[e] = 0;
    __syncthreads();
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t s = blockIdx.x * 256u + tid; s < slots; s += stride) {
        const int32_t eid = expert_ids[s];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();
    for (uint32_t e = tid; e < n_experts; e += 256u) {
        const int32_t c = s_cnt[e];
        if (c > 0) atomicAdd(&d_exp_cnt[e], c);
    }
}

__global__ void __launch_bounds__(256, 1)
fitq_moe_plan_prefix_kernel(
    uint32_t n_experts,
    uint32_t tile_m,
    int32_t* __restrict__ d_exp_cnt,
    int32_t* __restrict__ d_exp_off,
    int32_t* __restrict__ d_n_work,
    int32_t* __restrict__ d_work_eid,
    int32_t* __restrict__ d_work_off,
    int32_t* __restrict__ d_work_cnt) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_wcnt[512];
    __shared__ int32_t s_woff[512];
    __shared__ int32_t s_warp_sum[16];
    __shared__ int32_t s_warp_wsum[16];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int n_chunks = (n_experts <= 256u) ? 1 : 2;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const uint32_t e = static_cast<uint32_t>(ch * 256) + tid;
        const int32_t c = (e < n_experts) ? d_exp_cnt[e] : 0;
        const int32_t wc = (c > 0) ? ((tile_m == 0u) ? 1 : ((c + static_cast<int32_t>(tile_m) - 1) / static_cast<int32_t>(tile_m))) : 0;
        if (e < 512u) { s_cnt[e] = c; s_wcnt[e] = wc; }
        int32_t pc = c, pwc = wc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t nc = __shfl_up_sync(0xFFFFFFFFu, pc, off);
            const int32_t nwc = __shfl_up_sync(0xFFFFFFFFu, pwc, off);
            if (lane >= static_cast<uint32_t>(off)) { pc += nc; pwc += nwc; }
        }
        if (e < 512u) { s_off[e] = pc - c; s_woff[e] = pwc - wc; }
        if (lane == 31u) {
            s_warp_sum[ch * 8 + warp] = pc;
            s_warp_wsum[ch * 8 + warp] = pwc;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const int nw = n_chunks * 8;
        int32_t ws = (static_cast<int>(lane) < nw) ? s_warp_sum[lane] : 0;
        int32_t wws = (static_cast<int>(lane) < nw) ? s_warp_wsum[lane] : 0;
        const int32_t ws_orig = ws, wws_orig = wws;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int32_t n1 = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            const int32_t n2 = __shfl_up_sync(0xFFFFFFFFu, wws, off);
            if (lane >= static_cast<uint32_t>(off)) { ws += n1; wws += n2; }
        }
        if (static_cast<int>(lane) < nw) {
            s_warp_sum[lane] = ws - ws_orig;
            s_warp_wsum[lane] = wws - wws_orig;
        }
        if (static_cast<int>(lane) == nw - 1) {
            *d_n_work = wws;
            d_exp_off[n_experts] = ws;
        }
    }
    __syncthreads();

    for (int ch = 0; ch < n_chunks; ++ch) {
        const uint32_t e = static_cast<uint32_t>(ch * 256) + tid;
        if (e < n_experts) {
            const int32_t c = s_cnt[e];
            const int32_t base_off = s_off[e] + s_warp_sum[ch * 8 + warp];
            const int32_t base_woff = s_woff[e] + s_warp_wsum[ch * 8 + warp];
            d_exp_off[e] = base_off;
            d_exp_cnt[e] = base_off;  // scatter write cursor
            if (c > 0) {
                if (tile_m == 0u) {
                    d_work_eid[base_woff] = static_cast<int32_t>(e);
                    d_work_off[base_woff] = base_off;
                    d_work_cnt[base_woff] = c;
                } else {
                    const int32_t wc = s_wcnt[e];
                    for (int32_t t = 0; t < wc; ++t) {
                        const int32_t pos = t * static_cast<int32_t>(tile_m);
                        const int32_t rem = c - pos;
                        d_work_eid[base_woff + t] = static_cast<int32_t>(e);
                        d_work_off[base_woff + t] = base_off + pos;
                        d_work_cnt[base_woff + t] = (rem < static_cast<int32_t>(tile_m)) ? rem : static_cast<int32_t>(tile_m);
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
fitq_moe_plan_scatter_kernel(
    const int32_t* __restrict__ expert_ids,
    uint32_t n_experts,
    uint32_t slots,
    uint32_t top_k,
    int32_t* __restrict__ d_exp_cursor,
    int32_t* __restrict__ d_sorted_slot,
    int32_t* __restrict__ d_sorted_tok) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t s = blockIdx.x * 256u + threadIdx.x; s < slots; s += stride) {
        const int32_t eid = expert_ids[s];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
            const int32_t pos = atomicAdd(&d_exp_cursor[eid], 1);
            d_sorted_slot[pos] = static_cast<int32_t>(s);
            d_sorted_tok[pos] = static_cast<int32_t>(s / top_k);
        }
    }
}

// ---- Decode dot loop: 4-stage cp.async ring + V4_ONLY specialization (<= 64 regs, 0 spills, max SM occupancy!) ----
template <int T_CNT, int STAGES, bool V4_ONLY>
__device__ __forceinline__ void moe_dot_fast(
    const FitqDeviceExpertDesc& ex,
    uint32_t ti,
    uint32_t row,
    uint32_t K,
    uint32_t kt,
    uint32_t n_blocks,
    uint32_t tiles_per_blk,
    int row_in_tile,
    int half,
    uint32_t lane,
    uint32_t (* __restrict__ sw)[48],
    const int8_t* __restrict__ x_q_base,
    const float* __restrict__ x_sc_base,
    const int32_t* __restrict__ x_sum_base,
    const uint32_t (&idx)[T_CNT],
    float (&sdot)[T_CNT],
    float (&ssum)[T_CNT]) {
    const auto* w32 = static_cast<const uint32_t*>(ex.d_weights);
    const dev::PrecomputedV4Lane p = dev::precompute_v4_lane(ex.code, row_in_tile, half);

    if (V4_ONLY || p.valid) {
        const uint32_t ww = p.w_words;
        const uint32_t n_vec4 = ww >> 2;
        const uint32_t* row_tiles = w32 + static_cast<size_t>(ti) * kt * static_cast<size_t>(ww);

        #pragma unroll
        for (uint32_t pr = 0; pr < static_cast<uint32_t>(STAGES - 1); ++pr) {
            if (pr < kt && lane < n_vec4) {
                cp_async_16(sw[pr] + lane * 4u, row_tiles + static_cast<size_t>(pr) * ww + lane * 4u);
            }
            cp_async_commit();
        }

        for (uint32_t b = 0; b < n_blocks; ++b) {
            int32_t acc[T_CNT];
            #pragma unroll
            for (int c = 0; c < T_CNT; ++c) acc[c] = 0;

            const uint32_t tj0 = b * tiles_per_blk;
            for (uint32_t dt = 0; dt < tiles_per_blk; ++dt) {
                const uint32_t tj = tj0 + dt;
                const uint32_t cur = tj & static_cast<uint32_t>(STAGES - 1);
                const uint32_t pf = tj + static_cast<uint32_t>(STAGES - 1);
                if (pf < kt && lane < n_vec4) {
                    const uint32_t dst_st = pf & static_cast<uint32_t>(STAGES - 1);
                    cp_async_16(sw[dst_st] + lane * 4u, row_tiles + static_cast<size_t>(pf) * ww + lane * 4u);
                }
                cp_async_commit();
                cp_async_wait<STAGES - 1>();
                __syncwarp();

                uint32_t q0 = 0u, q1 = 0u;
                dev::decode_half_row_precomputed(p, sw[cur], q0, q1);
                __syncwarp();
                const uint32_t col = (tj << 4) + static_cast<uint32_t>(half << 3);
                #pragma unroll
                for (int c = 0; c < T_CNT; ++c) {
                    const int2 x2 = *reinterpret_cast<const int2*>(x_q_base + static_cast<size_t>(idx[c]) * K + col);
                    acc[c] = dp4a_s8(q0, x2.x, acc[c]);
                    acc[c] = dp4a_s8(q1, x2.y, acc[c]);
                }
            }
            #pragma unroll
            for (int c = 0; c < T_CNT; ++c) {
                acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 1);
                if (half == 0) {
                    const size_t bi = static_cast<size_t>(idx[c]) * n_blocks + b;
                    const float sc = x_sc_base[bi];
                    sdot[c] += sc * static_cast<float>(acc[c]);
                    ssum[c] += sc * static_cast<float>(x_sum_base[bi]);
                }
            }
        }
        cp_async_wait<0>();
        return;
    }

    if constexpr (!V4_ONLY) {
        const bool is_plain8 = (ex.code == static_cast<uint8_t>(FitqCode::Plain8));
        const dev::HoistedCode hc = is_plain8 ? dev::HoistedCode{} : dev::hoist_code(ex.code);
        const uint32_t xor_mask = ex.needs_s8_bias ? 0x80808080u : 0u;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            int32_t acc[T_CNT];
            #pragma unroll
            for (int c = 0; c < T_CNT; ++c) acc[c] = 0;

            const uint32_t tj0 = b * tiles_per_blk;
            for (uint32_t dt = 0; dt < tiles_per_blk; ++dt) {
                const uint32_t tj = tj0 + dt;
                const uint32_t col = (tj << 4) + static_cast<uint32_t>(half << 3);
                uint32_t q0 = 0u, q1 = 0u;
                if (is_plain8) {
                    const uint8_t* ptr = static_cast<const uint8_t*>(ex.d_weights) + static_cast<size_t>(row) * K + col;
                    memcpy(&q0, ptr, 4); memcpy(&q1, ptr + 4, 4);
                } else {
                    const uint32_t* src = w32 + (static_cast<size_t>(ti) * kt + tj) * static_cast<size_t>(hc.w_words);
                    dev::load_tile_smem(src, sw[0], hc.w_words, lane);
                    dev::decode_half_row_hoisted(hc, sw[0], row_in_tile, half, q0, q1);
                    __syncwarp();
                }
                q0 ^= xor_mask; q1 ^= xor_mask;
                #pragma unroll
                for (int c = 0; c < T_CNT; ++c) {
                    const int2 x2 = *reinterpret_cast<const int2*>(x_q_base + static_cast<size_t>(idx[c]) * K + col);
                    acc[c] = dp4a_s8(q0, x2.x, acc[c]);
                    acc[c] = dp4a_s8(q1, x2.y, acc[c]);
                }
            }
            #pragma unroll
            for (int c = 0; c < T_CNT; ++c) {
                acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 1);
                if (half == 0) {
                    const size_t bi = static_cast<size_t>(idx[c]) * n_blocks + b;
                    const float sc = x_sc_base[bi];
                    sdot[c] += sc * static_cast<float>(acc[c]);
                    ssum[c] += sc * static_cast<float>(x_sum_base[bi]);
                }
            }
        }
    }
}

// ---- Decode M == 1 Direct gate_up ----
template <bool V4_ONLY>
__global__ void __launch_bounds__(64, 8)
fitq_moe_m1_gate_up_kernel(
    const FitqDeviceExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ expert_ids,
    uint32_t n_experts,
    uint32_t top_k,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    float* __restrict__ y_out,
    uint32_t y_stride,
    uint32_t y_col_offset,
    int skip_sc0) {
    __shared__ uint32_t smem_tiles[2][4][48];

    const uint32_t slot = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nt = N >> 4;
    const uint32_t ti = blockIdx.y * 2u + warp;
    if (slot >= top_k || ti >= nt) return;

    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const FitqDeviceExpertDesc& ex = experts[eid];
    if (skip_sc0 && ex.w_words <= 36u &&
        (ex.code == static_cast<uint8_t>(FitqCode::Fq2p5) || ex.code == static_cast<uint8_t>(FitqCode::Fq3) ||
         ex.code == static_cast<uint8_t>(FitqCode::Fq3p5) || ex.code == static_cast<uint8_t>(FitqCode::Fq4) ||
         ex.code == static_cast<uint8_t>(FitqCode::Fq4p5))) return;

    const uint32_t lane = threadIdx.x & 31u;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);

    const uint32_t idx[1] = {0u};
    float sd[1] = {0.0f}, ss[1] = {0.0f};
    moe_dot_fast<1, 4, V4_ONLY>(ex, ti, row, K, K >> 4, n_blocks, a8_blk >> 4, row_in_tile, half, lane,
                                smem_tiles[warp], x_q, x_scale, x_sum, idx, sd, ss);
    if (half == 0) {
        const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;
        y_out[static_cast<size_t>(slot) * y_stride + y_col_offset + row] =
            (ex.d_srow[row] * ex.unit) * (sd[0] - eff_centre * ss[0]);
    }
}

// ---- Decode M = 2..16 Deduplicated gate_up (V4_ONLY -> <= 64 regs, 0 spills, 16 CTAs/SM!) ----
template <bool V4_ONLY>
__global__ void __launch_bounds__(64, 8)
fitq_moe_dedup_gate_up_kernel(
    const FitqDeviceExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ d_n_work,
    const int32_t* __restrict__ d_work_eid,
    const int32_t* __restrict__ d_work_off,
    const int32_t* __restrict__ d_work_cnt,
    const int32_t* __restrict__ d_sorted_slot,
    const int32_t* __restrict__ d_sorted_tok,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    float* __restrict__ y_out,
    uint32_t y_stride,
    uint32_t y_col_offset,
    int skip_sc0) {
    __shared__ uint32_t smem_tiles[2][4][48];

    const int32_t wi = static_cast<int32_t>(blockIdx.x);
    if (wi >= *d_n_work) return;

    const uint32_t nt = N >> 4;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t ti = blockIdx.y * 2u + warp;
    if (ti >= nt) return;

    const int32_t eid = d_work_eid[wi];
    const FitqDeviceExpertDesc& ex = experts[eid];
    if (skip_sc0 && ex.w_words <= 36u &&
        (ex.code == static_cast<uint8_t>(FitqCode::Fq2p5) || ex.code == static_cast<uint8_t>(FitqCode::Fq3) ||
         ex.code == static_cast<uint8_t>(FitqCode::Fq3p5) || ex.code == static_cast<uint8_t>(FitqCode::Fq4) ||
         ex.code == static_cast<uint8_t>(FitqCode::Fq4p5))) return;

    const uint32_t kt = K >> 4;
    const uint32_t lane = threadIdx.x & 31u;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);
    const uint32_t tiles_per_blk = a8_blk >> 4;

    const int32_t off = d_work_off[wi];
    const int32_t cnt = d_work_cnt[wi];

    for (int32_t c0 = 0; c0 < cnt; c0 += 4) {
        const int32_t rem = cnt - c0;
        const int32_t active = (rem < 4) ? rem : 4;
        uint32_t idx[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) idx[j] = static_cast<uint32_t>(d_sorted_tok[off + c0 + ((j < active) ? j : 0)]);
        float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        moe_dot_fast<4, 4, V4_ONLY>(ex, ti, row, K, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane,
                                    smem_tiles[warp], x_q, x_scale, x_sum, idx, sd, ss);
        if (half == 0) {
            const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;
            const float rsc = ex.d_srow[row] * ex.unit;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < active) {
                    const uint32_t sl = static_cast<uint32_t>(d_sorted_slot[off + c0 + j]);
                    y_out[static_cast<size_t>(sl) * y_stride + y_col_offset + row] = rsc * (sd[j] - eff_centre * ss[j]);
                }
            }
        }
    }
}

// ---- Fused Mid-Epilogue (Decode & Prefill): gate_up unrot_out + SwiGLU + down rot_in + block-A8 ----
__device__ __forceinline__ void smem_fwht_range(
    float* __restrict__ buf, uint32_t len, uint32_t rot, const uint32_t* __restrict__ signs,
    uint32_t sign_bit_off, bool pre_sign) {
    if (rot <= 1u) return;
    if (pre_sign && signs != nullptr) {
        for (uint32_t i = threadIdx.x; i < len; i += blockDim.x) {
            const uint32_t gi = sign_bit_off + i;
            if ((signs[gi >> 5] >> (gi & 31u)) & 1u) buf[i] = -buf[i];
        }
        __syncthreads();
    }
    const uint32_t n_blks = len / rot;
    const uint32_t half_r = rot >> 1;
    const uint32_t total_pairs = n_blks * half_r;
    for (uint32_t h = 1u; h < rot; h <<= 1) {
        const uint32_t h_mask = h - 1u;
        for (uint32_t p = threadIdx.x; p < total_pairs; p += blockDim.x) {
            const uint32_t rb = p / half_r;
            const uint32_t rp = p - rb * half_r;
            const uint32_t grp = rp & ~h_mask;
            const uint32_t j = rp & h_mask;
            const uint32_t i0 = rb * rot + (grp << 1) + j;
            const uint32_t i1 = i0 + h;
            const float a = buf[i0];
            const float b = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }
        __syncthreads();
    }
    const float inv_sqrt = rsqrtf(static_cast<float>(rot));
    for (uint32_t i = threadIdx.x; i < len; i += blockDim.x) {
        float v = buf[i] * inv_sqrt;
        if (!pre_sign && signs != nullptr) {
            const uint32_t gi = sign_bit_off + i;
            if ((signs[gi >> 5] >> (gi & 31u)) & 1u) v = -v;
        }
        buf[i] = v;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256, 2)
fitq_moe_mid_epilogue_kernel(
    const FitqDeviceExpertDesc* __restrict__ gu_experts,
    const FitqDeviceExpertDesc* __restrict__ gate_experts,
    const FitqDeviceExpertDesc* __restrict__ up_experts,
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ sorted_slot,   // optional: when non-null, blockIdx.x indexes contiguous sorted order
    uint32_t n_experts,
    uint32_t slots,
    uint32_t inter_dim,
    uint32_t a8_blk,
    uint32_t n_blocks,
    int interleaved,
    int is_relu2,
    float clamp_scale,
    float inv_clamp,
    const float* __restrict__ mid_in,
    int8_t* __restrict__ act_q_out,
    float* __restrict__ act_scale_out,
    int32_t* __restrict__ act_sum_out) {
    extern __shared__ float smem[];

    const uint32_t slot = blockIdx.x;
    if (slot >= slots) return;
    const uint32_t orig_slot = (sorted_slot != nullptr) ? static_cast<uint32_t>(sorted_slot[slot]) : slot;
    const int32_t eid = expert_ids[orig_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const uint32_t gu_out_dim = is_relu2 ? inter_dim : (2u * inter_dim);
    const float* row_in = mid_in + static_cast<size_t>(slot) * static_cast<size_t>(gu_out_dim);
    // Register-only 1-warp-per-128-block FWHT fast path eliminates 7 shared-memory barriers on gate_up unrotation!
    if (gu_experts != nullptr && gu_experts[eid].rot_out == 128u && (gu_out_dim % 128u) == 0u) {
        const FitqDeviceExpertDesc& gu = gu_experts[eid];
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t n_gu_blks = gu_out_dim >> 7;
        for (uint32_t b = warp; b < n_gu_blks; b += 8u) {
            const uint32_t base = b * 128u + lane * 4u;
            const float4 vf = *reinterpret_cast<const float4*>(row_in + base);
            float v0 = vf.x, v1 = vf.y, v2 = vf.z, v3 = vf.w;
            warp_fwht128_r4(v0, v1, v2, v3, lane, 128u);
            if (gu.d_sign_out != nullptr) {
                const uint32_t sw = gu.d_sign_out[base >> 5];
                const uint32_t sh = base & 31u;
                if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
                if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
                if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
                if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
            }
            apply_output_mask4(v0, v1, v2, v3, gu.d_output_mask, base);
            smem[base + 0u] = v0; smem[base + 1u] = v1; smem[base + 2u] = v2; smem[base + 3u] = v3;
        }
        __syncthreads();
    } else {
        for (uint32_t i = threadIdx.x; i < gu_out_dim; i += blockDim.x) smem[i] = row_in[i];
        __syncthreads();

        if (gu_experts != nullptr) {
            const FitqDeviceExpertDesc& gu = gu_experts[eid];
            if (gu.rot_out > 1u) smem_fwht_range(smem, gu_out_dim, gu.rot_out, gu.d_sign_out, 0u, false);
            if (gu.d_output_mask != nullptr) {
                for (uint32_t i = threadIdx.x; i < gu_out_dim; i += blockDim.x) {
                    if (((gu.d_output_mask[i >> 5] >> (i & 31u)) & 1u) == 0u) smem[i] = 0.0f;
                }
                __syncthreads();
            }
        } else if (gate_experts != nullptr && up_experts != nullptr) {
            const FitqDeviceExpertDesc& ge = gate_experts[eid];
            const FitqDeviceExpertDesc& ue = up_experts[eid];
            if (ge.rot_out > 1u) smem_fwht_range(smem, inter_dim, ge.rot_out, ge.d_sign_out, 0u, false);
            if (ue.rot_out > 1u) smem_fwht_range(smem + inter_dim, inter_dim, ue.rot_out, ue.d_sign_out, 0u, false);
            if (ge.d_output_mask != nullptr || ue.d_output_mask != nullptr) {
                for (uint32_t i = threadIdx.x; i < inter_dim; i += blockDim.x) {
                    if (ge.d_output_mask != nullptr && (((ge.d_output_mask[i >> 5] >> (i & 31u)) & 1u) == 0u)) {
                        smem[i] = 0.0f;
                    }
                    if (ue.d_output_mask != nullptr && (((ue.d_output_mask[i >> 5] >> (i & 31u)) & 1u) == 0u)) {
                        smem[inter_dim + i] = 0.0f;
                    }
                }
                __syncthreads();
            }
        }
    }

    const FitqDeviceExpertDesc& dn = down_experts[eid];
    const uint32_t dn_rot = dn.rot_in;
    const uint32_t* dn_signs = dn.d_sign_in;
    if (is_relu2) {
        for (uint32_t i = threadIdx.x; i < inter_dim; i += blockDim.x) {
            float v = fitq_clamped_relu2_f32(smem[i], clamp_scale, inv_clamp);
            if (dn_rot > 1u && dn_signs != nullptr && ((dn_signs[i >> 5] >> (i & 31u)) & 1u)) v = -v;
            smem[i] = v;
        }
    } else if (interleaved) {
        for (uint32_t i = threadIdx.x; i < inter_dim; i += blockDim.x) {
            const float g = smem[2u * i];
            const float u = smem[2u * i + 1u];
            float v = (g / (1.0f + expf(-g))) * u;
            if (dn_rot > 1u && dn_signs != nullptr && ((dn_signs[i >> 5] >> (i & 31u)) & 1u)) v = -v;
            smem[2u * inter_dim + i] = v;
        }
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < inter_dim; i += blockDim.x) smem[i] = smem[2u * inter_dim + i];
    } else {
        for (uint32_t i = threadIdx.x; i < inter_dim; i += blockDim.x) {
            const float g = smem[i];
            const float u = smem[inter_dim + i];
            float v = (g / (1.0f + expf(-g))) * u;
            if (dn_rot > 1u && dn_signs != nullptr && ((dn_signs[i >> 5] >> (i & 31u)) & 1u)) v = -v;
            smem[i] = v;
        }
    }
    __syncthreads();

    int8_t* dst_q = act_q_out + static_cast<size_t>(slot) * static_cast<size_t>(inter_dim);
    float* dst_sc = act_scale_out + static_cast<size_t>(slot) * static_cast<size_t>(n_blocks);
    int32_t* dst_sum = act_sum_out + static_cast<size_t>(slot) * static_cast<size_t>(n_blocks);

    if (a8_blk == 128u && (dn_rot == 1u || dn_rot == 128u)) {
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        for (uint32_t b = warp; b < n_blocks; b += 8u) {
            const uint32_t base = b * 128u + lane * 4u;
            float v0 = smem[base + 0u], v1 = smem[base + 1u], v2 = smem[base + 2u], v3 = smem[base + 3u];
            if (dn_rot == 128u) warp_fwht128_r4(v0, v1, v2, v3, lane, 128u);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int xb = 16; xb >= 1; xb >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, xb));
            if (amax < 1e-8f) amax = 1e-8f;
            const float s_inv = 127.0f / amax;
            auto qclamp = [s_inv](float x) -> int32_t {
                float r = rintf(x * s_inv);
                if (r < -127.0f) r = -127.0f;
                if (r > 127.0f) r = 127.0f;
                return static_cast<int32_t>(r);
            };
            const int32_t q0 = qclamp(v0), q1 = qclamp(v1), q2 = qclamp(v2), q3 = qclamp(v3);
            const uint32_t packed =
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
            *reinterpret_cast<uint32_t*>(dst_q + base) = packed;
            int32_t s = q0 + q1 + q2 + q3;
            #pragma unroll
            for (int xb = 16; xb >= 1; xb >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, xb);
            if (lane == 0u) { dst_sc[b] = amax / 127.0f; dst_sum[b] = s; }
        }
        return;
    }

    if (dn_rot > 1u) smem_fwht_range(smem, inter_dim, dn_rot, nullptr, 0u, false);

    __shared__ float s_max[8];
    __shared__ int32_t s_sum[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint32_t base = b * a8_blk;
        float lm = 0.0f;
        for (uint32_t i = threadIdx.x; i < a8_blk; i += blockDim.x) lm = fmaxf(lm, fabsf(smem[base + i]));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, off));
        if (lane == 0u) s_max[warp] = lm;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float m = s_max[0];
            for (int w = 1; w < 8; ++w) if (s_max[w] > m) m = s_max[w];
            if (m < 1e-8f) m = 1e-8f;
            s_max[0] = m;
            dst_sc[b] = m / 127.0f;
        }
        __syncthreads();
        const float s_inv = 127.0f / s_max[0];
        int32_t ls = 0;
        for (uint32_t i = threadIdx.x; i < a8_blk; i += blockDim.x) {
            float r = rintf(smem[base + i] * s_inv);
            if (r < -127.0f) r = -127.0f;
            if (r > 127.0f) r = 127.0f;
            const int8_t qi = static_cast<int8_t>(static_cast<int>(r));
            dst_q[base + i] = qi;
            ls += static_cast<int32_t>(qi);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) ls += __shfl_xor_sync(0xFFFFFFFFu, ls, off);
        if (lane == 0u) s_sum[warp] = ls;
        __syncthreads();
        if (threadIdx.x == 0u) {
            int32_t s = 0;
            for (int w = 0; w < 8; ++w) s += s_sum[w];
            dst_sum[b] = s;
        }
        __syncthreads();
    }
}

// Zero-shared-memory 1-warp-per-128-block mid epilogue when gate_up already unrotated its output (rot_out <= 128)
// and a8_blk == 128, dn_rot in {1, 128}, inter_dim % 128 == 0. Handles both interleaved and split gate/up.
template <bool INTERLEAVED>
__global__ void __launch_bounds__(128, 8)
fitq_moe_mid_preunrot128_kernel(
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ sorted_slot,
    uint32_t n_experts,
    uint32_t slots,
    uint32_t inter_dim,
    const float* __restrict__ mid,
    int8_t* __restrict__ act_q_out,
    float* __restrict__ act_scale_out,
    int32_t* __restrict__ act_sum_out) {
    const uint32_t n_blocks = inter_dim >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gblk = blockIdx.x * 4u + warp;
    if (gblk >= slots * n_blocks) return;

    const uint32_t slot = gblk / n_blocks;
    const uint32_t b = gblk - slot * n_blocks;
    const uint32_t orig_slot = (sorted_slot != nullptr) ? static_cast<uint32_t>(sorted_slot[slot]) : slot;
    const int32_t eid = expert_ids[orig_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const uint32_t col0 = b * 128u + lane * 4u;
    const float* row_in = mid + static_cast<size_t>(slot) * static_cast<size_t>(2u * inter_dim);

    float v0, v1, v2, v3;
    if constexpr (INTERLEAVED) {
        const float4 p0 = *reinterpret_cast<const float4*>(row_in + 2u * col0);
        const float4 p1 = *reinterpret_cast<const float4*>(row_in + 2u * col0 + 4u);
        v0 = (p0.x / (1.0f + expf(-p0.x))) * p0.y;
        v1 = (p0.z / (1.0f + expf(-p0.z))) * p0.w;
        v2 = (p1.x / (1.0f + expf(-p1.x))) * p1.y;
        v3 = (p1.z / (1.0f + expf(-p1.z))) * p1.w;
    } else {
        const float4 gv = *reinterpret_cast<const float4*>(row_in + col0);
        const float4 uv = *reinterpret_cast<const float4*>(row_in + inter_dim + col0);
        v0 = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
        v1 = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
        v2 = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
        v3 = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
    }

    const FitqDeviceExpertDesc& dn = down_experts[eid];
    if (dn.rot_in > 1u) {
        if (dn.d_sign_in != nullptr) {
            const uint32_t sw = dn.d_sign_in[col0 >> 5];
            const uint32_t sh = col0 & 31u;
            if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
            if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
            if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
            if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
        }
        warp_fwht128_r4(v0, v1, v2, v3, lane, dn.rot_in);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, xb));
    if (amax < 1e-8f) amax = 1e-8f;
    const float s_inv = 127.0f / amax;
    auto qclamp = [s_inv](float x) -> int32_t {
        float r = rintf(x * s_inv);
        if (r < -127.0f) r = -127.0f;
        if (r > 127.0f) r = 127.0f;
        return static_cast<int32_t>(r);
    };
    const int32_t q0 = qclamp(v0), q1 = qclamp(v1), q2 = qclamp(v2), q3 = qclamp(v3);
    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    *reinterpret_cast<uint32_t*>(act_q_out + static_cast<size_t>(slot) * inter_dim + col0) = packed;
    int32_t s = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, xb);
    if (lane == 0u) {
        act_scale_out[static_cast<size_t>(slot) * n_blocks + b] = amax / 127.0f;
        act_sum_out[static_cast<size_t>(slot) * n_blocks + b] = s;
    }
}

// FP16-input variant of fitq_moe_mid_preunrot128_kernel: halves mid DRAM bandwidth (67 MB vs 134 MB at M=4096).
template <bool INTERLEAVED>
__global__ void __launch_bounds__(128, 8)
fitq_moe_mid_preunrot128_f16_kernel(
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ sorted_slot,
    uint32_t n_experts,
    uint32_t slots,
    uint32_t inter_dim,
    const __half* __restrict__ mid_f16,
    int8_t* __restrict__ act_q_out,
    float* __restrict__ act_scale_out,
    int32_t* __restrict__ act_sum_out) {
    const uint32_t n_blocks = inter_dim >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gblk = blockIdx.x * 4u + warp;
    if (gblk >= slots * n_blocks) return;

    const uint32_t slot = gblk / n_blocks;
    const uint32_t b = gblk - slot * n_blocks;
    const uint32_t orig_slot = (sorted_slot != nullptr) ? static_cast<uint32_t>(sorted_slot[slot]) : slot;
    const int32_t eid = expert_ids[orig_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const uint32_t col0 = b * 128u + lane * 4u;
    const __half* row_in = mid_f16 + static_cast<size_t>(slot) * static_cast<size_t>(2u * inter_dim);

    float v0, v1, v2, v3;
    if constexpr (INTERLEAVED) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_in + 2u * col0);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        v0 = (p0.x / (1.0f + expf(-p0.x))) * p0.y;
        v1 = (p1.x / (1.0f + expf(-p1.x))) * p1.y;
        v2 = (p2.x / (1.0f + expf(-p2.x))) * p2.y;
        v3 = (p3.x / (1.0f + expf(-p3.x))) * p3.y;
    } else {
        const uint2 rg = *reinterpret_cast<const uint2*>(row_in + col0);
        const uint2 ru = *reinterpret_cast<const uint2*>(row_in + inter_dim + col0);
        const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&rg.x));
        const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&rg.y));
        const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&ru.x));
        const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&ru.y));
        v0 = (g0.x / (1.0f + expf(-g0.x))) * u0.x;
        v1 = (g0.y / (1.0f + expf(-g0.y))) * u0.y;
        v2 = (g1.x / (1.0f + expf(-g1.x))) * u1.x;
        v3 = (g1.y / (1.0f + expf(-g1.y))) * u1.y;
    }

    const FitqDeviceExpertDesc& dn = down_experts[eid];
    if (dn.rot_in > 1u) {
        if (dn.d_sign_in != nullptr) {
            const uint32_t sw = dn.d_sign_in[col0 >> 5];
            const uint32_t sh = col0 & 31u;
            if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
            if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
            if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
            if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
        }
        warp_fwht128_r4(v0, v1, v2, v3, lane, dn.rot_in);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, xb));
    if (amax < 1e-8f) amax = 1e-8f;
    const float s_inv = 127.0f / amax;
    auto qclamp = [s_inv](float x) -> int32_t {
        float r = rintf(x * s_inv);
        if (r < -127.0f) r = -127.0f;
        if (r > 127.0f) r = 127.0f;
        return static_cast<int32_t>(r);
    };
    const int32_t q0 = qclamp(v0), q1 = qclamp(v1), q2 = qclamp(v2), q3 = qclamp(v3);
    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    *reinterpret_cast<uint32_t*>(act_q_out + static_cast<size_t>(slot) * inter_dim + col0) = packed;
    int32_t s = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, xb);
    if (lane == 0u) {
        act_scale_out[static_cast<size_t>(slot) * n_blocks + b] = amax / 127.0f;
        act_sum_out[static_cast<size_t>(slot) * n_blocks + b] = s;
    }
}

// ---- Decode M == 1 Direct down_proj + in-CTA register FWHT -> per-slot deterministic staging ----
template <bool V4_ONLY>
__global__ void __launch_bounds__(256, 2)
fitq_moe_m1_down_epilogue_kernel(
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    uint32_t n_experts,
    uint32_t top_k,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ act_q,
    const float* __restrict__ act_scale,
    const int32_t* __restrict__ act_sum,
    float* __restrict__ y_out,
    int skip_sc0) {
    __shared__ uint32_t smem_tiles[8][4][48];
    __shared__ float s_out[128];

    const uint32_t slot = blockIdx.x;
    const uint32_t col0 = blockIdx.y * 128u;
    if (slot >= top_k || col0 >= hidden_dim) return;
    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const FitqDeviceExpertDesc& ex = down_experts[eid];
    if (skip_sc0 && ex.w_words <= 36u &&
        (ex.code == static_cast<uint8_t>(FitqCode::Fq2p5) || ex.code == static_cast<uint8_t>(FitqCode::Fq3) ||
         ex.code == static_cast<uint8_t>(FitqCode::Fq3p5) || ex.code == static_cast<uint8_t>(FitqCode::Fq4) ||
         ex.code == static_cast<uint8_t>(FitqCode::Fq4p5))) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ti = blockIdx.y * 8u + warp;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t local_row = (warp << 4) + static_cast<uint32_t>(row_in_tile);
    const uint32_t row = col0 + local_row;
    const uint32_t idx[1] = {slot};
    float sd[1] = {0.0f}, ss[1] = {0.0f};
    moe_dot_fast<1, 4, V4_ONLY>(ex, ti, row, inter_dim, inter_dim >> 4, n_blocks, a8_blk >> 4, row_in_tile, half, lane,
                                smem_tiles[warp], act_q, act_scale, act_sum, idx, sd, ss);
    if (half == 0) {
        const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;
        s_out[local_row] = (ex.d_srow[row] * ex.unit) * (sd[0] - eff_centre * ss[0]);
    }
    __syncthreads();

    if (warp == 0u) {
        const float wt = expert_weights[slot];
        const uint32_t l4 = lane * 4u;
        float v0 = s_out[l4 + 0u], v1 = s_out[l4 + 1u], v2 = s_out[l4 + 2u], v3 = s_out[l4 + 3u];
        if (ex.rot_out > 1u) {
            warp_fwht128_r4(v0, v1, v2, v3, lane, ex.rot_out);
            if (ex.d_sign_out != nullptr) {
                const uint32_t gc = col0 + l4;
                const uint32_t sw = ex.d_sign_out[gc >> 5];
                const uint32_t sh = gc & 31u;
                if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
                if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
                if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
                if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
            }
        }
        apply_output_mask4(v0, v1, v2, v3, ex.d_output_mask, col0 + l4);
        float* dst = y_out + static_cast<size_t>(slot) * hidden_dim + col0 + l4;
        *reinterpret_cast<float4*>(dst) = make_float4(wt * v0, wt * v1, wt * v2, wt * v3);
    }
}

// ---- Decode M = 2..16 Deduplicated down_proj (V4_ONLY -> <= 72 regs, 0 spills, per-slot deterministic staging!) ----
template <bool V4_ONLY>
__global__ void __launch_bounds__(256, 2)
fitq_moe_dedup_down_epilogue_kernel(
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ d_n_work,
    const int32_t* __restrict__ d_work_eid,
    const int32_t* __restrict__ d_work_off,
    const int32_t* __restrict__ d_work_cnt,
    const int32_t* __restrict__ d_sorted_slot,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ expert_weights,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ act_q,
    const float* __restrict__ act_scale,
    const int32_t* __restrict__ act_sum,
    float* __restrict__ y_out,
    int skip_sc0) {
    (void)d_sorted_tok;
    __shared__ uint32_t smem_tiles[8][4][48];
    __shared__ float s_out[4][128];

    const int32_t wi = static_cast<int32_t>(blockIdx.x);
    if (wi >= *d_n_work) return;

    const uint32_t col0 = blockIdx.y * 128u;
    if (col0 >= hidden_dim) return;

    const int32_t eid = d_work_eid[wi];
    const FitqDeviceExpertDesc& ex = down_experts[eid];
    if (skip_sc0 && ex.w_words <= 36u &&
        (ex.code == static_cast<uint8_t>(FitqCode::Fq2p5) || ex.code == static_cast<uint8_t>(FitqCode::Fq3) ||
         ex.code == static_cast<uint8_t>(FitqCode::Fq3p5) || ex.code == static_cast<uint8_t>(FitqCode::Fq4) ||
         ex.code == static_cast<uint8_t>(FitqCode::Fq4p5))) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ti = blockIdx.y * 8u + warp;
    const uint32_t kt = inter_dim >> 4;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t local_row = (warp << 4) + static_cast<uint32_t>(row_in_tile);
    const uint32_t row = col0 + local_row;
    const uint32_t tiles_per_blk = a8_blk >> 4;

    const int32_t off = d_work_off[wi];
    const int32_t cnt = d_work_cnt[wi];

    for (int32_t c0 = 0; c0 < cnt; c0 += 4) {
        const int32_t rem = cnt - c0;
        const int32_t active = (rem < 4) ? rem : 4;
        uint32_t idx[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) idx[j] = static_cast<uint32_t>(d_sorted_slot[off + c0 + ((j < active) ? j : 0)]);
        float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        moe_dot_fast<4, 4, V4_ONLY>(ex, ti, row, inter_dim, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane,
                                    smem_tiles[warp], act_q, act_scale, act_sum, idx, sd, ss);
        if (half == 0) {
            const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;
            const float rsc = ex.d_srow[row] * ex.unit;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < active) s_out[j][local_row] = rsc * (sd[j] - eff_centre * ss[j]);
            }
        }
        __syncthreads();

        if (static_cast<int32_t>(warp) < active) {
            const int32_t pos = off + c0 + static_cast<int32_t>(warp);
            const uint32_t slot = static_cast<uint32_t>(d_sorted_slot[pos]);
            const float wt = expert_weights[slot];
            const uint32_t l4 = lane * 4u;
            float v0 = s_out[warp][l4 + 0u], v1 = s_out[warp][l4 + 1u];
            float v2 = s_out[warp][l4 + 2u], v3 = s_out[warp][l4 + 3u];
            if (ex.rot_out > 1u) {
                warp_fwht128_r4(v0, v1, v2, v3, lane, ex.rot_out);
                if (ex.d_sign_out != nullptr) {
                    const uint32_t gc = col0 + l4;
                    const uint32_t sw = ex.d_sign_out[gc >> 5];
                    const uint32_t sh = gc & 31u;
                    if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
                    if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
                    if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
                    if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
                }
            }
            apply_output_mask4(v0, v1, v2, v3, ex.d_output_mask, col0 + l4);
            float* dst = y_out + static_cast<size_t>(slot) * hidden_dim + col0 + l4;
            *reinterpret_cast<float4*>(dst) = make_float4(wt * v0, wt * v1, wt * v2, wt * v3);
        }
        if (c0 + 4 < cnt) __syncthreads();
    }
}

// ---- Prefill Ampere INT8 Tensor Core Grouped MoE: 2x2 Warp-Tiled (BN=32, BM=64), 1 Barrier/Step ----
__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    (void)d0; (void)d1; (void)d2; (void)d3;
#endif
}

__device__ __forceinline__ void pack_tile_to_mma_a(
    uint32_t q0, uint32_t q1, uint32_t lane, uint32_t& a_lo, uint32_t& a_hi) {
    const uint32_t src_lo = ((lane >> 2) << 1) | ((lane >> 1) & 1u);
    const uint32_t src_hi = src_lo + 16u;
    const uint32_t lo0 = __shfl_sync(0xFFFFFFFFu, q0, static_cast<int>(src_lo));
    const uint32_t lo1 = __shfl_sync(0xFFFFFFFFu, q1, static_cast<int>(src_lo));
    const uint32_t hi0 = __shfl_sync(0xFFFFFFFFu, q0, static_cast<int>(src_hi));
    const uint32_t hi1 = __shfl_sync(0xFFFFFFFFu, q1, static_cast<int>(src_hi));
    a_lo = (lane & 1u) ? lo1 : lo0;
    a_hi = (lane & 1u) ? hi1 : hi0;
}

// 2x2 warp-tiled grouped INT8 Tensor Core kernel:
//   - 4 warps = (wy in {0,1} -> 32 output rows) x (wx in {0,1} -> 64 tokens, 32 per warp).
//   - Warp (wy, 0) decodes even FITQ tile 2*gstep and warp (wy, 1) decodes odd tile 2*gstep+1 into smem_a,
//     cutting both weight VRAM reads and trellis decode ALU ops by 2x per token!
//   - Double-buffered smem_x[2][64][48] (16-byte uint4 loads), smem_a[2], smem_sc[2] -> 1 barrier per 32 cols!
// Grid: (max_tiles, ceil(N / 32)), Block: 128 (4 warps).
template <bool SHARED_IN, bool V4_ONLY>
__global__ void __launch_bounds__(128, 4)
fitq_moe_tc_prefill_bm64_kernel(
    const FitqDeviceExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ d_n_work,
    const int32_t* __restrict__ d_work_eid,
    const int32_t* __restrict__ d_work_off,
    const int32_t* __restrict__ d_work_cnt,
    const int32_t* __restrict__ d_sorted_slot,
    const int32_t* __restrict__ d_sorted_tok,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    float* __restrict__ y_out,
    uint32_t y_stride,
    uint32_t y_col_offset) {
    __shared__ alignas(16) int8_t   smem_x[2][64][48];         // 6144 B (16B aligned rows for uint4)
    __shared__ alignas(16) uint32_t smem_w[4][2][48];          // 1536 B (1 tile/warp x 2 stages)
    __shared__ alignas(16) uint32_t smem_a[2][2][2][32][2];    // 2048 B [stage][wy][even/odd][lane][lo/hi]
    __shared__ uint32_t smem_in_idx[64];
    __shared__ uint32_t smem_slot[64];
    __shared__ float    smem_sc[2][64];
    __shared__ float    smem_sum_a[64];

    const int32_t wi = static_cast<int32_t>(blockIdx.x);
    if (wi >= *d_n_work) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wy = warp >> 1;   // 0..1 (row tile)
    const uint32_t wx = warp & 1u;   // 0..1 (token half: 0..31 or 32..63; also even/odd FITQ tile!)
    const uint32_t nt = N >> 4;
    const uint32_t ti = blockIdx.y * 2u + wy;
    const int32_t off = d_work_off[wi];
    const int32_t m_cnt = d_work_cnt[wi];
    const int32_t eid = d_work_eid[wi];

    if (threadIdx.x < 64u) {
        const int32_t m = static_cast<int32_t>(threadIdx.x);
        const int32_t clamped = (m < m_cnt) ? m : 0;
        const uint32_t pos = static_cast<uint32_t>(off + clamped);
        if constexpr (SHARED_IN) {
            smem_in_idx[m] = static_cast<uint32_t>(d_sorted_tok[pos]);
            smem_slot[m] = pos;  // contiguous sorted output for mid_epilogue & down_proj
        } else {
            smem_in_idx[m] = pos;  // contiguous sorted input from mid_epilogue
            smem_slot[m] = static_cast<uint32_t>(d_sorted_slot[pos]);
        }
        smem_sum_a[m] = 0.0f;
    }
    __syncthreads();

    const FitqDeviceExpertDesc& ex = experts[eid];
    const uint32_t kt = K >> 4;
    const uint32_t total_steps = K >> 5;
    const uint32_t steps_per_blk = a8_blk >> 5;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t row_dec = (ti << 4) + static_cast<uint32_t>(row_in_tile);

    const dev::PrecomputedV4Lane p = dev::precompute_v4_lane(ex.code, row_in_tile, half);
    const bool use_v4 = V4_ONLY || (p.valid != 0u);
    const bool is_plain8 = (!V4_ONLY) && (ex.code == static_cast<uint8_t>(FitqCode::Plain8));
    const dev::HoistedCode hc = (!V4_ONLY && !use_v4 && !is_plain8) ? dev::hoist_code(ex.code) : dev::HoistedCode{};
    const auto* w32 = static_cast<const uint32_t*>(ex.d_weights);
    const uint32_t ww = use_v4 ? static_cast<uint32_t>(p.w_words) : static_cast<uint32_t>(hc.w_words);
    const uint32_t n_vec4 = ww >> 2;
    const uint32_t* row_tiles = w32 + static_cast<size_t>(ti) * kt * static_cast<size_t>(ww);

    float acc[4][4];
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
    }

    // 128 threads load 64 x 32 bytes = 16 bytes (uint4) per thread!
    const uint32_t lx_m = threadIdx.x >> 1;          // 0..63
    const uint32_t lx_k = (threadIdx.x & 1u) << 4;   // 0 or 16

    // Prologue: prefetch first tile (0 for wx=0, 1 for wx=1) into stage 0
    if (use_v4 && ti < nt) {
        const uint32_t* s0 = row_tiles + static_cast<size_t>(wx) * static_cast<size_t>(ww);
        if (lane < n_vec4) cp_async_16(smem_w[warp][0] + lane * 4u, s0 + lane * 4u);
        cp_async_commit();
    }

    const uint32_t m_off_warp = wx * 32u;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint32_t bs = b & 1u;
        if (threadIdx.x < 64u) {
            const uint32_t idx = smem_in_idx[threadIdx.x];
            const size_t bi = static_cast<size_t>(idx) * n_blocks + b;
            const float sc = x_scale[bi];
            smem_sc[bs][threadIdx.x] = sc;
            smem_sum_a[threadIdx.x] += sc * static_cast<float>(x_sum[bi]);
        }
        int32_t c[4][4];
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            c[ng][0] = 0; c[ng][1] = 0; c[ng][2] = 0; c[ng][3] = 0;
        }
        const uint32_t step0 = b * steps_per_blk;
        for (uint32_t s = 0; s < steps_per_blk; ++s) {
            const uint32_t gstep = step0 + s;
            const uint32_t cur = gstep & 1u;
            const uint32_t nxt = cur ^ 1u;
            const uint32_t k0 = gstep << 5;

            // 1. Load 64 x 32 INT8 activations via vectorized uint4 into smem_x[cur]
            if (static_cast<int32_t>(lx_m) < m_cnt) {
                const uint32_t idx = smem_in_idx[lx_m];
                const uint4 v = *reinterpret_cast<const uint4*>(x_q + static_cast<size_t>(idx) * K + k0 + lx_k);
                *reinterpret_cast<uint4*>(&smem_x[cur][lx_m][lx_k]) = v;
            } else {
                *reinterpret_cast<uint4*>(&smem_x[cur][lx_m][lx_k]) = make_uint4(0u, 0u, 0u, 0u);
            }

            // 2. Cooperatively decode ONE FITQ tile per warp into smem_a[cur][wy][wx]
            if (ti < nt) {
                uint32_t alo = 0u, ahi = 0u;
                if (use_v4) {
                    if (gstep + 1u < total_steps) {
                        const uint32_t* ns = row_tiles + static_cast<size_t>(((gstep + 1u) << 1) + wx) * static_cast<size_t>(ww);
                        if (lane < n_vec4) cp_async_16(smem_w[warp][nxt] + lane * 4u, ns + lane * 4u);
                    }
                    cp_async_commit();
                    cp_async_wait<1>();
                    __syncwarp();
                    uint32_t q0 = 0u, q1 = 0u;
                    dev::decode_half_row_precomputed(p, smem_w[warp][cur], q0, q1);
                    pack_tile_to_mma_a(q0, q1, lane, alo, ahi);
                } else if constexpr (!V4_ONLY) {
                    const uint32_t xor_m = ex.needs_s8_bias ? 0x80808080u : 0u;
                    uint32_t q0 = 0u, q1 = 0u;
                    if (is_plain8) {
                        const uint8_t* ptr = static_cast<const uint8_t*>(ex.d_weights) +
                                             static_cast<size_t>(row_dec) * K + k0 + (wx << 4) + (half << 3);
                        memcpy(&q0, ptr, 4); memcpy(&q1, ptr + 4, 4);
                    } else {
                        const uint32_t* src = row_tiles + static_cast<size_t>((gstep << 1) + wx) * static_cast<size_t>(ww);
                        dev::load_tile_smem(src, smem_w[warp][0], hc.w_words, lane);
                        dev::decode_half_row_hoisted(hc, smem_w[warp][0], row_in_tile, half, q0, q1);
                    }
                    pack_tile_to_mma_a(q0 ^ xor_m, q1 ^ xor_m, lane, alo, ahi);
                }
                smem_a[cur][wy][wx][lane][0] = alo;
                smem_a[cur][wy][wx][lane][1] = ahi;
            }
            // Single barrier per 32-col step synchronizes both smem_x[cur] and smem_a[cur]!
            __syncthreads();

            if (ti < nt) {
                const uint32_t a0 = smem_a[cur][wy][0][lane][0];
                const uint32_t a1 = smem_a[cur][wy][0][lane][1];
                const uint32_t a2 = smem_a[cur][wy][1][lane][0];
                const uint32_t a3 = smem_a[cur][wy][1][lane][1];
                #pragma unroll
                for (int ng = 0; ng < 4; ++ng) {
                    const uint32_t bm = m_off_warp + static_cast<uint32_t>(ng * 8) + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_x[cur][bm][t << 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_x[cur][bm][16u + (t << 2)]);
                    mma_m16n8k32_s8(c[ng][0], c[ng][1], c[ng][2], c[ng][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        if (ti < nt) {
            #pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                const uint32_t m0 = m_off_warp + static_cast<uint32_t>(ng * 8) + (t << 1);
                const float sc0 = smem_sc[bs][m0];
                const float sc1 = smem_sc[bs][m0 + 1u];
                acc[ng][0] += sc0 * static_cast<float>(c[ng][0]);
                acc[ng][1] += sc1 * static_cast<float>(c[ng][1]);
                acc[ng][2] += sc0 * static_cast<float>(c[ng][2]);
                acc[ng][3] += sc1 * static_cast<float>(c[ng][3]);
            }
        }
    }
    if (use_v4 && ti < nt) cp_async_wait<0>();
    __syncthreads();

    if (ti < nt) {
        const uint32_t r0 = (ti << 4) + g;
        const uint32_t r1 = r0 + 8u;
        const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;
        const float sr0 = ex.d_srow[r0] * ex.unit;
        const float sr1 = ex.d_srow[r1] * ex.unit;
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            const int32_t m0 = static_cast<int32_t>(m_off_warp) + ng * 8 + static_cast<int32_t>(t << 1);
            const int32_t m1 = m0 + 1;
            if (m0 < m_cnt) {
                const float sa0 = smem_sum_a[m0];
                const size_t base0 = static_cast<size_t>(smem_slot[m0]) * y_stride + y_col_offset;
                y_out[base0 + r0] = sr0 * (acc[ng][0] - eff_centre * sa0);
                y_out[base0 + r1] = sr1 * (acc[ng][2] - eff_centre * sa0);
            }
            if (m1 < m_cnt) {
                const float sa1 = smem_sum_a[m1];
                const size_t base1 = static_cast<size_t>(smem_slot[m1]) * y_stride + y_col_offset;
                y_out[base1 + r0] = sr0 * (acc[ng][1] - eff_centre * sa1);
                y_out[base1 + r1] = sr1 * (acc[ng][3] - eff_centre * sa1);
            }
        }
    }
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

// Reuse shared compact specialized decoders from fitq_dev_codes.cuh.
using dev::FastLaneK8;
using dev::make_fast_k8;
using dev::decode_fast_k8;
using dev::FastLaneFq3p5;
using dev::make_fast_fq3p5;
using dev::decode_fast_fq3p5;
using dev::FastLaneK10;
using dev::make_fast_k10;
using dev::decode_fast_k10;

// Maps any V4 FITQ 2.0 code to its compact L1-I-cache-resident prefill CMODE bucket (0..4):
//   0: Fq3p5 (ww=28), 1: Fq4 (ww=32), 2: Fq3 (ww=24),
//   3: Fq2p5/Fq4p5 (ksc=10, ww=20/36), 4: Other V4 (Fq5..Fq6, ww<=48).
__host__ __device__ __forceinline__ int fitq_v4_cmode(uint8_t code_u8) {
    switch (static_cast<FitqCode>(code_u8)) {
        case FitqCode::Fq3p5:
            return 0;
        case FitqCode::Fq4:
            return 1;
        case FitqCode::Fq3:
            return 2;
        case FitqCode::Fq2p5:
        case FitqCode::Fq4p5:
            return 3;
        default:
            return 4;
    }
}

// Groups prefill work tiles contiguously by fitq_v4_cmode (0..4) into d_work_* using already-computed d_exp_off[0..E].
// Writes d_n_work[0]=total, d_n_work[1..5]=cm_off[0..4], d_n_work[6..10]=cm_cnt[0..4] (zero extra allocations!).
__global__ void __launch_bounds__(256, 1)
fitq_moe_bucket_work_kernel(
    const FitqDeviceExpertDesc* __restrict__ experts,
    uint32_t n_experts,
    uint32_t tile_m,
    const int32_t* __restrict__ d_exp_off,
    int32_t* __restrict__ d_n_work,
    int32_t* __restrict__ d_work_eid,
    int32_t* __restrict__ d_work_off,
    int32_t* __restrict__ d_work_cnt) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_wcnt[512];
    __shared__ uint8_t s_cm[512];
    __shared__ int32_t s_woff[512];
    __shared__ int32_t s_warp_wsum[16];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int n_chunks = (n_experts <= 256u) ? 1 : 2;
    const int nw = n_chunks * 8;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const uint32_t e = static_cast<uint32_t>(ch * 256) + tid;
        if (e < n_experts) {
            const int32_t o0 = d_exp_off[e];
            const int32_t c = d_exp_off[e + 1u] - o0;
            s_off[e] = o0;
            s_cnt[e] = c;
            s_wcnt[e] = (c > 0) ? ((c + static_cast<int32_t>(tile_m) - 1) / static_cast<int32_t>(tile_m)) : 0;
            s_cm[e] = static_cast<uint8_t>(fitq_v4_cmode(experts[e].code));
        } else if (e < 512u) {
            s_cnt[e] = 0; s_wcnt[e] = 0; s_cm[e] = 255u;
        }
    }
    __syncthreads();

    int32_t running_w = 0;
    for (int b = 0; b < 5; ++b) {
        for (int ch = 0; ch < n_chunks; ++ch) {
            const uint32_t e = static_cast<uint32_t>(ch * 256) + tid;
            const int32_t wc = (e < n_experts && s_cm[e] == static_cast<uint8_t>(b)) ? s_wcnt[e] : 0;
            int32_t pwc = wc;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int32_t nwc = __shfl_up_sync(0xFFFFFFFFu, pwc, off);
                if (lane >= static_cast<uint32_t>(off)) pwc += nwc;
            }
            if (e < 512u) s_woff[e] = pwc - wc;
            if (lane == 31u) s_warp_wsum[ch * 8 + warp] = pwc;
        }
        __syncthreads();

        if (warp == 0u) {
            int32_t wws = (static_cast<int>(lane) < nw) ? s_warp_wsum[lane] : 0;
            const int32_t wws_orig = wws;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int32_t n2 = __shfl_up_sync(0xFFFFFFFFu, wws, off);
                if (lane >= static_cast<uint32_t>(off)) wws += n2;
            }
            if (static_cast<int>(lane) < nw) s_warp_wsum[lane] = wws - wws_orig;
            if (static_cast<int>(lane) == nw - 1) {
                d_n_work[1 + b] = running_w;
                d_n_work[6 + b] = wws;
            }
        }
        __syncthreads();

        const int32_t tot_b = d_n_work[6 + b];
        if (tot_b > 0) {
            for (int ch = 0; ch < n_chunks; ++ch) {
                const uint32_t e = static_cast<uint32_t>(ch * 256) + tid;
                if (e < n_experts && s_cm[e] == static_cast<uint8_t>(b) && s_wcnt[e] > 0) {
                    const int32_t c = s_cnt[e];
                    const int32_t base_off = s_off[e];
                    const int32_t base_woff = running_w + s_woff[e] + s_warp_wsum[ch * 8 + warp];
                    const int32_t wc = s_wcnt[e];
                    for (int32_t t = 0; t < wc; ++t) {
                        const int32_t pos = t * static_cast<int32_t>(tile_m);
                        const int32_t rem = c - pos;
                        d_work_eid[base_woff + t] = static_cast<int32_t>(e);
                        d_work_off[base_woff + t] = base_off + pos;
                        d_work_cnt[base_woff + t] = (rem < static_cast<int32_t>(tile_m)) ? rem : static_cast<int32_t>(tile_m);
                    }
                }
            }
            running_w += tot_b;
        }
        __syncthreads();
    }
    if (tid == 0u) d_n_work[0] = running_w;
}

template <uint32_t W_MAX_WORDS>
struct Fitq4wSmemLayout {
    union {
        struct {
            alignas(16) int8_t   x[2][64][128];              // 16,384 B (2-stage K=128 block, swizzled 16B chunks)
            alignas(16) uint32_t w[2][4][8u * W_MAX_WORDS];  //  6,144..12,288 B
            alignas(16) int8_t   a[4][16][32];               //  2,048 B (warp-private decoded A)
        } main;
        alignas(16) float  ep[32][132];                      // 16,896 B (mode 0/1/2: 32x128 FP32 + in-CTA FWHT)
        alignas(16) __half ep_h[64][136];                    // 17,408 B (mode 3: single-pass 16B-aligned FP16 write)
    } u;
    uint32_t in_idx[64];
    uint32_t out_idx[64];  // sorted row (mode 0/2/3 shared_in) or slot (mode 3 !shared_in) or tok (mode 1)
    float    wt[64];       // expert_weights[slot] (mode 1)
    float    sc[2][64];
    float    sum_a[64];
    float    srow[128];
    int32_t  cur_wi;
    int32_t  cur_wend;
    int32_t  cur_mcnt;
    int32_t  cur_eid;
};

// Per-CMODE 4-warp (128 threads, ~18 KB L1-I-cache-resident SASS, 0 spills) BN=128, BM=64, K_STEP=128
// Ampere INT8 Tensor Core grouped MoE prefill kernel:
//   - CMODE 0: Fq3p5 (3 CTAs/SM, 168 regs), CMODE 1: Fq4 (3 CTAs/SM, 168 regs),
//     CMODE 2: Fq3 (3 CTAs/SM, 168 regs), CMODE 3: Fq2p5/Fq4p5 (2 CTAs/SM, 0 spills),
//     CMODE 4: Other V4 (Fq5..Fq6, 2 CTAs/SM, 0 spills).
//   - EPILOGUE_MODE 0: fused rot_out<=128 FWHT + sign_out + coalesced float4 FP32 write (whole-token A8 gate_up -> mid).
//   - EPILOGUE_MODE 1: fused rot_out<=128 FWHT + sign_out + 128B-coalesced atomicAdd (whole-token A8 down -> y_out).
//   - EPILOGUE_MODE 3: single-pass coalesced 128B FP16 write (no in-CTA FWHT, no atomics; rot_out fused into mid/reduce).
template <bool SHARED_IN, int CMODE, int EPILOGUE_MODE>
__global__ void __launch_bounds__(128, (CMODE < 3 && EPILOGUE_MODE == 3) ? 3 : 2)
fitq_moe_tc_prefill_4w_k128_kernel(
    const FitqDeviceExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ d_n_work,
    const int32_t* __restrict__ d_work_eid,
    const int32_t* __restrict__ d_work_off,
    const int32_t* __restrict__ d_work_cnt,
    const int32_t* __restrict__ d_sorted_slot,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ expert_weights,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    void* __restrict__ y_out,
    uint32_t y_stride,
    uint32_t y_col_offset,
    int cm_bucketed) {
    constexpr uint32_t W_MAX_WORDS =
        (CMODE == 0) ? 28u : (CMODE == 1) ? 32u : (CMODE == 2) ? 24u : (CMODE == 3) ? 36u : 48u;
    using SmemT = Fitq4wSmemLayout<W_MAX_WORDS>;
    extern __shared__ uint8_t smem_raw[];
    SmemT& S = *reinterpret_cast<SmemT*>(smem_raw);

    if (threadIdx.x == 0u) {
        const int32_t wb = cm_bucketed ? d_n_work[1 + CMODE] : 0;
        const int32_t we = cm_bucketed ? (wb + d_n_work[6 + CMODE]) : d_n_work[0];
        S.cur_wi = wb + static_cast<int32_t>(blockIdx.y);
        S.cur_wend = we;
    }
    __syncthreads();

    for (;;) {
    const int32_t wi = S.cur_wi;
    if (wi >= S.cur_wend) break;
    const int32_t eid = d_work_eid[wi];
    const FitqDeviceExpertDesc& ex = experts[eid];
    if (!cm_bucketed && fitq_v4_cmode(ex.code) != CMODE) {
        __syncthreads();
        if (threadIdx.x == 0u) S.cur_wi = wi + static_cast<int32_t>(gridDim.y);
        __syncthreads();
        continue;
    }

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col0 = blockIdx.x * 128u;
    const uint32_t ti0 = blockIdx.x * 8u + warp * 2u;
    const int32_t off = d_work_off[wi];
    const int32_t m_cnt = d_work_cnt[wi];

    if (threadIdx.x == 0u) {
        S.cur_mcnt = m_cnt;
        S.cur_eid = eid;
    }
    if (threadIdx.x < 64u) {
        const int32_t m = static_cast<int32_t>(threadIdx.x);
        const int32_t clamped = (m < m_cnt) ? m : 0;
        const uint32_t pos = static_cast<uint32_t>(off + clamped);
        if constexpr (SHARED_IN) {
            S.in_idx[m] = static_cast<uint32_t>(d_sorted_tok[pos]);
            S.out_idx[m] = pos;
        } else if constexpr (EPILOGUE_MODE == 1) {
            S.in_idx[m] = pos;
            S.out_idx[m] = static_cast<uint32_t>(d_sorted_tok[pos]);
            S.wt[m] = expert_weights[static_cast<uint32_t>(d_sorted_slot[pos])];
        } else {
            S.in_idx[m] = pos;
            S.out_idx[m] = static_cast<uint32_t>(d_sorted_slot[pos]);
        }
        S.sum_a[m] = 0.0f;
    }
    S.srow[threadIdx.x] = ex.d_srow[col0 + threadIdx.x] * ex.unit;
    __syncthreads();

    const uint32_t kt = K >> 4;
    const uint32_t n_k128 = K >> 7;
    const uint32_t a8_k128 = a8_blk >> 7;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t dec_off0 = (((0u ^ ((static_cast<uint32_t>(row_in_tile) >> 2) & 1u)) << 4) + (static_cast<uint32_t>(half) << 3));
    const uint32_t dec_off1 = (((1u ^ ((static_cast<uint32_t>(row_in_tile) >> 2) & 1u)) << 4) + (static_cast<uint32_t>(half) << 3));
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t a_row = lane & 15u;
    const uint32_t a_c_swiz = (lane >> 4) ^ ((a_row >> 2) & 1u);
    const uint32_t b_row_local = ((lane >> 4) << 3) | (lane & 7u);
    const uint32_t lx_r0 = threadIdx.x >> 3;
    const uint32_t lx_c = threadIdx.x & 7u;

    constexpr uint32_t CONST_WW = (CMODE == 0) ? 28u : (CMODE == 1) ? 32u : (CMODE == 2) ? 24u : 0u;
    constexpr uint32_t CONST_VEC4 = (CONST_WW * 8u) >> 2;
    const FastLaneFq3p5 f35 = (CMODE == 0) ? make_fast_fq3p5(row_in_tile, half) : FastLaneFq3p5{};
    const FastLaneK8 fk8 = (CMODE == 1) ? make_fast_k8(row_in_tile, half, 2)
                         : (CMODE == 2) ? make_fast_k8(row_in_tile, half, 1) : FastLaneK8{};
    const FastLaneK10 fk10 = (CMODE == 3) ? make_fast_k10(row_in_tile, half) : FastLaneK10{};
    const bool k10_fb2 = (CMODE == 3) && (ex.code == static_cast<uint8_t>(FitqCode::Fq4p5));
    const dev::PrecomputedV4Lane p_gen = (CMODE == 4) ? dev::precompute_v4_lane(ex.code, row_in_tile, half) : dev::PrecomputedV4Lane{};

    const uint32_t ww = (CMODE < 3) ? CONST_WW
                      : (CMODE == 3) ? (k10_fb2 ? 36u : 20u)
                                     : static_cast<uint32_t>(p_gen.w_words);
    const uint32_t w_vec4 = (CMODE < 3) ? CONST_VEC4 : ((ww * 8u) >> 2);
    const size_t row_stride = static_cast<size_t>(kt) * ww;
    const uint32_t* w_row0 = static_cast<const uint32_t*>(ex.d_weights) + static_cast<size_t>(ti0) * row_stride;

    float acc[2][8][4];
    #pragma unroll
    for (int nl = 0; nl < 2; ++nl) {
        #pragma unroll
        for (int ng = 0; ng < 8; ++ng) {
            acc[nl][ng][0] = 0.0f; acc[nl][ng][1] = 0.0f; acc[nl][ng][2] = 0.0f; acc[nl][ng][3] = 0.0f;
        }
    }

    auto prefetch_x = [&](uint32_t kblk, uint32_t stage) {
        if (kblk < n_k128) {
            const size_t k_off = static_cast<size_t>(kblk) << 7;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t r = lx_r0 + static_cast<uint32_t>(j) * 16u;
                const uint32_t c_swiz = lx_c ^ (r & 7u);
                if (static_cast<int32_t>(r) < S.cur_mcnt) {
                    const int8_t* gp = x_q + static_cast<size_t>(S.in_idx[r]) * K + k_off + (lx_c << 4);
                    cp_async_16(&S.u.main.x[stage][r][c_swiz << 4], gp);
                } else {
                    *reinterpret_cast<uint4*>(&S.u.main.x[stage][r][c_swiz << 4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        cp_async_commit();
    };

    auto prefetch_w = [&](uint32_t kblk, int nl, uint32_t stage) {
        if (kblk < n_k128) {
            const uint32_t* src = w_row0 + (nl ? row_stride : 0u) + static_cast<size_t>(kblk * 8u) * ww;
            uint32_t* dst = S.u.main.w[stage][warp];
            cp_async_16(dst + lane * 4u, src + lane * 4u);
            if (lane + 32u < w_vec4) cp_async_16(dst + (lane + 32u) * 4u, src + (lane + 32u) * 4u);
            if constexpr (CMODE >= 3) {
                if (lane + 64u < w_vec4) cp_async_16(dst + (lane + 64u) * 4u, src + (lane + 64u) * 4u);
            }
        }
        cp_async_commit();
    };

    auto decode_one = [&](const uint32_t* sw, uint32_t& q0, uint32_t& q1) {
        if constexpr (CMODE == 0)      decode_fast_fq3p5(f35, half, sw, q0, q1);
        else if constexpr (CMODE == 1) decode_fast_k8<true, 2>(fk8, half, sw, q0, q1);
        else if constexpr (CMODE == 2) decode_fast_k8<false, 1>(fk8, half, sw, q0, q1);
        else if constexpr (CMODE == 3) decode_fast_k10(fk10, half, k10_fb2, sw, q0, q1);
        else                           dev::decode_half_row_precomputed(p_gen, sw, q0, q1);
    };

    auto load_meta = [&](uint32_t kblk, uint32_t stage) {
        if (threadIdx.x < 64u) {
            const uint32_t idx = S.in_idx[threadIdx.x];
            const uint32_t a8_b = (a8_k128 == 1u) ? kblk : (kblk / a8_k128);
            const size_t bi = static_cast<size_t>(idx) * n_blocks + a8_b;
            const float sc = x_scale[bi];
            S.sc[stage][threadIdx.x] = sc;
            if (a8_k128 == 1u || (kblk - a8_b * a8_k128) == 0u) {
                S.sum_a[threadIdx.x] += sc * static_cast<float>(x_sum[bi]);
            }
        }
    };

    prefetch_x(0u, 0u);
    prefetch_w(0u, 0, 0u);
    load_meta(0u, 0u);
    cp_async_wait<0>();
    __syncthreads();

    for (uint32_t kblk = 0; kblk < n_k128; ++kblk) {
        const uint32_t xs = kblk & 1u;
        prefetch_w(kblk, 1, 1u);
        prefetch_x(kblk + 1u, xs ^ 1u);

        #pragma unroll
        for (int nl = 0; nl < 2; ++nl) {
            if (nl == 1) {
                cp_async_wait<1>();
                __syncwarp();
                prefetch_w(kblk + 1u, 0, 0u);
            }
            const uint32_t* wptr = S.u.main.w[nl][warp];
            int32_t c[8][4];
            #pragma unroll
            for (int ng = 0; ng < 8; ++ng) {
                c[ng][0] = 0; c[ng][1] = 0; c[ng][2] = 0; c[ng][3] = 0;
            }

            uint32_t a0, a1, a2, a3;
            {
                uint32_t q0 = 0u, q1 = 0u;
                decode_one(wptr, q0, q1); wptr += ww;
                *reinterpret_cast<uint2*>(&S.u.main.a[warp][row_in_tile][dec_off0]) = make_uint2(q0, q1);
                decode_one(wptr, q0, q1); wptr += ww;
                *reinterpret_cast<uint2*>(&S.u.main.a[warp][row_in_tile][dec_off1]) = make_uint2(q0, q1);
                __syncwarp();
                ldmatrix_x4(a0, a1, a2, a3, &S.u.main.a[warp][a_row][a_c_swiz << 4]);
                __syncwarp();
            }

            #pragma unroll
            for (uint32_t ks = 0; ks < 4u; ++ks) {
                const uint32_t base_c = (ks << 1) | ((lane >> 3) & 1u);
                uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;

                const uint32_t r0 = b_row_local;
                const uint32_t r1 = 16u + b_row_local;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &S.u.main.x[xs][r0][(base_c ^ (r0 & 7u)) << 4]);
                ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &S.u.main.x[xs][r1][(base_c ^ (r1 & 7u)) << 4]);

                mma_m16n8k32_s8(c[0][0], c[0][1], c[0][2], c[0][3], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k32_s8(c[1][0], c[1][1], c[1][2], c[1][3], a0, a1, a2, a3, b0_1, b1_1);

                if (ks < 3u) {
                    uint32_t nq0 = 0u, nq1 = 0u;
                    decode_one(wptr, nq0, nq1); wptr += ww;
                    *reinterpret_cast<uint2*>(&S.u.main.a[warp][row_in_tile][dec_off0]) = make_uint2(nq0, nq1);
                }

                mma_m16n8k32_s8(c[2][0], c[2][1], c[2][2], c[2][3], a0, a1, a2, a3, b0_2, b1_2);
                mma_m16n8k32_s8(c[3][0], c[3][1], c[3][2], c[3][3], a0, a1, a2, a3, b0_3, b1_3);

                if (ks < 3u) {
                    uint32_t nq0 = 0u, nq1 = 0u;
                    decode_one(wptr, nq0, nq1); wptr += ww;
                    *reinterpret_cast<uint2*>(&S.u.main.a[warp][row_in_tile][dec_off1]) = make_uint2(nq0, nq1);
                }

                const uint32_t r2 = 32u + b_row_local;
                const uint32_t r3 = 48u + b_row_local;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &S.u.main.x[xs][r2][(base_c ^ (r2 & 7u)) << 4]);
                ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &S.u.main.x[xs][r3][(base_c ^ (r3 & 7u)) << 4]);
                mma_m16n8k32_s8(c[4][0], c[4][1], c[4][2], c[4][3], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k32_s8(c[5][0], c[5][1], c[5][2], c[5][3], a0, a1, a2, a3, b0_1, b1_1);
                mma_m16n8k32_s8(c[6][0], c[6][1], c[6][2], c[6][3], a0, a1, a2, a3, b0_2, b1_2);
                mma_m16n8k32_s8(c[7][0], c[7][1], c[7][2], c[7][3], a0, a1, a2, a3, b0_3, b1_3);

                if (ks < 3u) {
                    __syncwarp();
                    ldmatrix_x4(a0, a1, a2, a3, &S.u.main.a[warp][a_row][a_c_swiz << 4]);
                    __syncwarp();
                }
            }

            #pragma unroll
            for (int ng = 0; ng < 8; ++ng) {
                const float2 sc = *reinterpret_cast<const float2*>(&S.sc[xs][static_cast<uint32_t>(ng * 8) + (t << 1)]);
                acc[nl][ng][0] += sc.x * static_cast<float>(c[ng][0]);
                acc[nl][ng][1] += sc.y * static_cast<float>(c[ng][1]);
                acc[nl][ng][2] += sc.x * static_cast<float>(c[ng][2]);
                acc[nl][ng][3] += sc.y * static_cast<float>(c[ng][3]);
            }
        }

        if (kblk + 1u < n_k128) load_meta(kblk + 1u, xs ^ 1u);
        cp_async_wait<0>();
        __syncthreads();
    }

    const FitqDeviceExpertDesc& ex_ep = experts[S.cur_eid];
    const int32_t ep_mcnt = S.cur_mcnt;
    const float eff_centre = ex_ep.needs_s8_bias ? (ex_ep.centre - 128.0f) : ex_ep.centre;
    if constexpr (EPILOGUE_MODE == 3) {
        auto to_h = [](float x) -> __half {
            return __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, x)));
        };
        #pragma unroll
        for (int nl = 0; nl < 2; ++nl) {
            const uint32_t r0 = warp * 32u + static_cast<uint32_t>(nl) * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const float sr0 = S.srow[r0];
            const float sr1 = S.srow[r1];
            #pragma unroll
            for (int ng = 0; ng < 8; ++ng) {
                const uint32_t m0 = static_cast<uint32_t>(ng * 8) + (t << 1);
                const float2 sa = *reinterpret_cast<const float2*>(&S.sum_a[m0]);
                S.u.ep_h[m0][r0]      = to_h(sr0 * (acc[nl][ng][0] - eff_centre * sa.x));
                S.u.ep_h[m0][r1]      = to_h(sr1 * (acc[nl][ng][2] - eff_centre * sa.x));
                S.u.ep_h[m0 + 1u][r0] = to_h(sr0 * (acc[nl][ng][1] - eff_centre * sa.y));
                S.u.ep_h[m0 + 1u][r1] = to_h(sr1 * (acc[nl][ng][3] - eff_centre * sa.y));
            }
        }
        __syncthreads();
        const uint32_t tm = threadIdx.x >> 4;  // 0..7
        const uint32_t tc = threadIdx.x & 15u; // 0..15 (16 x 8 half = 128 half = 256 B)
        for (int32_t r = static_cast<int32_t>(tm); r < ep_mcnt; r += 8) {
            const uint32_t out_row = S.out_idx[r];
            *reinterpret_cast<uint4*>(
                static_cast<__half*>(y_out) + static_cast<size_t>(out_row) * y_stride + y_col_offset + col0 + tc * 8u) =
                *reinterpret_cast<const uint4*>(&S.u.ep_h[r][tc * 8u]);
        }
        if (threadIdx.x == 0u) S.cur_wi = S.cur_wi + static_cast<int32_t>(gridDim.y);
        __syncthreads();
        continue;
    }

    const bool do_hi32 = (ep_mcnt > 32);
    const uint32_t l4 = lane * 4u;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1 && !do_hi32) break;
        const int32_t pass_base = pass * 32;
        const int32_t pass_cnt = ((ep_mcnt - pass_base) < 32) ? (ep_mcnt - pass_base) : 32;
        #pragma unroll
        for (int nl = 0; nl < 2; ++nl) {
            const uint32_t r0 = warp * 32u + static_cast<uint32_t>(nl) * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const float sr0 = S.srow[r0];
            const float sr1 = S.srow[r1];
            #pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                const int ag = pass * 4 + ng;
                const int32_t ml0 = ng * 8 + static_cast<int32_t>(t << 1);
                const int32_t ml1 = ml0 + 1;
                if (ml0 < pass_cnt) {
                    const float sa0 = S.sum_a[pass_base + ml0];
                    S.u.ep[ml0][r0] = sr0 * (acc[nl][ag][0] - eff_centre * sa0);
                    S.u.ep[ml0][r1] = sr1 * (acc[nl][ag][2] - eff_centre * sa0);
                }
                if (ml1 < pass_cnt) {
                    const float sa1 = S.sum_a[pass_base + ml1];
                    S.u.ep[ml1][r0] = sr0 * (acc[nl][ag][1] - eff_centre * sa1);
                    S.u.ep[ml1][r1] = sr1 * (acc[nl][ag][3] - eff_centre * sa1);
                }
            }
        }
        __syncthreads();

        for (int32_t r = static_cast<int32_t>(warp); r < pass_cnt; r += 4) {
            const float4 vf = *reinterpret_cast<const float4*>(&S.u.ep[r][l4]);
            float v0 = vf.x, v1 = vf.y, v2 = vf.z, v3 = vf.w;
            auto apply_sign_out = [&]() {
                if (ex_ep.d_sign_out != nullptr) {
                    const uint32_t gc = col0 + l4;
                    const uint32_t sw = __ldg(ex_ep.d_sign_out + (gc >> 5));
                    const uint32_t s4 = (sw >> (gc & 31u)) & 15u;
                    if (s4) {
                        v0 = __int_as_float(__float_as_int(v0) ^ static_cast<int>((s4 & 1u) << 31));
                        v1 = __int_as_float(__float_as_int(v1) ^ static_cast<int>((s4 & 2u) << 30));
                        v2 = __int_as_float(__float_as_int(v2) ^ static_cast<int>((s4 & 4u) << 29));
                        v3 = __int_as_float(__float_as_int(v3) ^ static_cast<int>((s4 & 8u) << 28));
                    }
                }
            };
            if constexpr (EPILOGUE_MODE == 1) {
                const float wt = S.wt[pass_base + r];
                warp_fwht128_r4_scaled(v0, v1, v2, v3, lane, ex_ep.rot_out, wt);
                if (ex_ep.rot_out > 1u) apply_sign_out();
                apply_output_mask4(v0, v1, v2, v3, ex_ep.d_output_mask, col0 + l4);
                *reinterpret_cast<float4*>(&S.u.ep[r][l4]) = make_float4(v0, v1, v2, v3);
                __syncwarp();
                const uint32_t tok = S.out_idx[pass_base + r];
                float* dst = static_cast<float*>(y_out) + static_cast<size_t>(tok) * y_stride + col0;
                atomicAdd(dst + lane +  0u, S.u.ep[r][lane +  0u]);
                atomicAdd(dst + lane + 32u, S.u.ep[r][lane + 32u]);
                atomicAdd(dst + lane + 64u, S.u.ep[r][lane + 64u]);
                atomicAdd(dst + lane + 96u, S.u.ep[r][lane + 96u]);
            } else {
                if (ex_ep.rot_out > 1u) {
                    warp_fwht128_r4(v0, v1, v2, v3, lane, ex_ep.rot_out);
                    apply_sign_out();
                }
                apply_output_mask4(v0, v1, v2, v3, ex_ep.d_output_mask, col0 + l4);
                const uint32_t out_row = S.out_idx[pass_base + r];
                *reinterpret_cast<float4*>(
                    static_cast<float*>(y_out) + static_cast<size_t>(out_row) * y_stride + y_col_offset + col0 + l4) =
                    make_float4(v0, v1, v2, v3);
            }
        }
        if (pass == 0 && do_hi32) __syncthreads();
    }
    if (threadIdx.x == 0u) S.cur_wi = S.cur_wi + static_cast<int32_t>(gridDim.y);
    __syncthreads();
    }
}

// ---- Fused Decode Plan + FWHT-128 Block-A8 Quantize (1 launch for M=2..16, n_experts<=512) ----
__global__ void __launch_bounds__(256, 2)
fitq_moe_plan_rot_a8_kernel(
    const int32_t* __restrict__ expert_ids,
    uint32_t n_experts,
    uint32_t slots,
    uint32_t top_k,
    int32_t* __restrict__ d_n_work,
    int32_t* __restrict__ d_work_eid,
    int32_t* __restrict__ d_work_off,
    int32_t* __restrict__ d_work_cnt,
    int32_t* __restrict__ d_sorted_slot,
    int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ x_in,
    uint32_t M,
    uint32_t K,
    uint32_t rot_in,
    const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum) {
    if (blockIdx.x == 0u) {
        __shared__ int32_t s_cnt[512];
        __shared__ int32_t s_off[512];
        __shared__ int32_t s_woff[512];
        __shared__ int32_t s_warp_sum[16];
        __shared__ int32_t s_warp_wsum[16];

        const uint32_t tid = threadIdx.x;
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;

        for (uint32_t e = tid; e < 512u; e += 256u) s_cnt[e] = 0;
        __syncthreads();

        for (uint32_t s = tid; s < slots; s += 256u) {
            const int32_t eid = expert_ids[s];
            if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) atomicAdd(&s_cnt[eid], 1);
        }
        __syncthreads();

        const int n_chunks = (n_experts <= 256u) ? 1 : 2;
        for (int ch = 0; ch < n_chunks; ++ch) {
            const uint32_t e = static_cast<uint32_t>(ch * 256) + tid;
            const int32_t c = (e < n_experts) ? s_cnt[e] : 0;
            const int32_t wc = (c > 0) ? 1 : 0;
            int32_t pc = c, pwc = wc;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int32_t nc = __shfl_up_sync(0xFFFFFFFFu, pc, off);
                const int32_t nwc = __shfl_up_sync(0xFFFFFFFFu, pwc, off);
                if (lane >= static_cast<uint32_t>(off)) { pc += nc; pwc += nwc; }
            }
            s_off[e] = pc - c;
            s_woff[e] = pwc - wc;
            if (lane == 31u) {
                s_warp_sum[ch * 8 + warp] = pc;
                s_warp_wsum[ch * 8 + warp] = pwc;
            }
        }
        __syncthreads();

        if (warp == 0u) {
            const int nw = n_chunks * 8;
            int32_t ws = (static_cast<int>(lane) < nw) ? s_warp_sum[lane] : 0;
            int32_t wws = (static_cast<int>(lane) < nw) ? s_warp_wsum[lane] : 0;
            const int32_t ws_orig = ws, wws_orig = wws;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int32_t n1 = __shfl_up_sync(0xFFFFFFFFu, ws, off);
                const int32_t n2 = __shfl_up_sync(0xFFFFFFFFu, wws, off);
                if (lane >= static_cast<uint32_t>(off)) { ws += n1; wws += n2; }
            }
            if (static_cast<int>(lane) < nw) {
                s_warp_sum[lane] = ws - ws_orig;
                s_warp_wsum[lane] = wws - wws_orig;
            }
            if (static_cast<int>(lane) == nw - 1) *d_n_work = wws;
        }
        __syncthreads();

        for (int ch = 0; ch < n_chunks; ++ch) {
            const uint32_t e = static_cast<uint32_t>(ch * 256) + tid;
            if (e < n_experts) {
                const int32_t c = s_cnt[e];
                const int32_t base_off = s_off[e] + s_warp_sum[ch * 8 + warp];
                const int32_t base_woff = s_woff[e] + s_warp_wsum[ch * 8 + warp];
                s_off[e] = base_off;
                s_cnt[e] = 0;
                if (c > 0) {
                    d_work_eid[base_woff] = static_cast<int32_t>(e);
                    d_work_off[base_woff] = base_off;
                    d_work_cnt[base_woff] = c;
                }
            }
        }
        __syncthreads();

        for (uint32_t s = tid; s < slots; s += 256u) {
            const int32_t eid = expert_ids[s];
            if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
                const int32_t pos = s_off[eid] + atomicAdd(&s_cnt[eid], 1);
                d_sorted_slot[pos] = static_cast<int32_t>(s);
                d_sorted_tok[pos] = static_cast<int32_t>(s / top_k);
            }
        }
        return;
    }

    const uint32_t n_blocks = K >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gblk = (blockIdx.x - 1u) * 8u + warp;
    if (gblk >= M * n_blocks) return;

    const uint32_t m = gblk / n_blocks;
    const uint32_t b = gblk - m * n_blocks;
    const uint32_t col0 = b * 128u + lane * 4u;
    const float4 vf = *reinterpret_cast<const float4*>(x_in + static_cast<size_t>(m) * K + col0);
    float v0 = vf.x, v1 = vf.y, v2 = vf.z, v3 = vf.w;
    if (rot_in > 1u) {
        if (sign_in != nullptr) {
            const uint32_t sw = sign_in[col0 >> 5];
            const uint32_t sh = col0 & 31u;
            if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
            if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
            if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
            if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
        }
        warp_fwht128_r4(v0, v1, v2, v3, lane, rot_in);
    }
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, xb));
    if (amax < 1e-8f) amax = 1e-8f;
    const float s_inv = 127.0f / amax;
    auto qclamp = [s_inv](float x) -> int32_t {
        float r = rintf(x * s_inv);
        if (r < -127.0f) r = -127.0f;
        if (r > 127.0f) r = 127.0f;
        return static_cast<int32_t>(r);
    };
    const int32_t q0 = qclamp(v0), q1 = qclamp(v1), q2 = qclamp(v2), q3 = qclamp(v3);
    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    *reinterpret_cast<uint32_t*>(x_q + static_cast<size_t>(m) * K + col0) = packed;
    int32_t s = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, xb);
    if (lane == 0u) {
        const size_t bi = static_cast<size_t>(m) * n_blocks + b;
        x_scale[bi] = amax / 127.0f;
        x_sum[bi] = s;
    }
}

// ---- Zero-smem 1-warp-per-128-block mid epilogue with fused gate_up rot_out<=128 FWHT + SwiGLU + down rot_in + A8 ----
// Handles both FP32 decode (IS_F16=false) and FP16 prefill (IS_F16=true), both interleaved and split gate/up,
// and both fused gate_up and separate gate+up experts. Zero shared memory, zero CTA barriers.
template <bool IS_F16, bool INTERLEAVED>
__global__ void __launch_bounds__(128, 8)
fitq_moe_mid_unrot128_kernel(
    const FitqDeviceExpertDesc* __restrict__ gu_experts,
    const FitqDeviceExpertDesc* __restrict__ gate_experts,
    const FitqDeviceExpertDesc* __restrict__ up_experts,
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ sorted_slot,
    uint32_t n_experts,
    uint32_t slots,
    uint32_t inter_dim,
    const void* __restrict__ mid_in,
    int8_t* __restrict__ act_q_out,
    float* __restrict__ act_scale_out,
    int32_t* __restrict__ act_sum_out) {
    const uint32_t n_blocks = inter_dim >> 7;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gblk = blockIdx.x * warps_per_cta + warp;
    if (gblk >= slots * n_blocks) return;

    const uint32_t slot = gblk / n_blocks;
    const uint32_t b = gblk - slot * n_blocks;
    const uint32_t orig_slot = (sorted_slot != nullptr) ? static_cast<uint32_t>(sorted_slot[slot]) : slot;
    const int32_t eid = expert_ids[orig_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const uint32_t col_a = INTERLEAVED ? (b * 256u + lane * 4u) : (b * 128u + lane * 4u);
    const uint32_t col_b = INTERLEAVED ? (b * 256u + 128u + lane * 4u) : (inter_dim + b * 128u + lane * 4u);

    float a0, a1, a2, a3, b0, b1, b2, b3;
    if constexpr (IS_F16) {
        const __half* row_in = static_cast<const __half*>(mid_in) + static_cast<size_t>(slot) * static_cast<size_t>(2u * inter_dim);
        const uint2 ra = *reinterpret_cast<const uint2*>(row_in + col_a);
        const uint2 rb = *reinterpret_cast<const uint2*>(row_in + col_b);
        const float2 fa0 = __half22float2(*reinterpret_cast<const __half2*>(&ra.x));
        const float2 fa1 = __half22float2(*reinterpret_cast<const __half2*>(&ra.y));
        const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&rb.x));
        const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&rb.y));
        a0 = fa0.x; a1 = fa0.y; a2 = fa1.x; a3 = fa1.y;
        b0 = fb0.x; b1 = fb0.y; b2 = fb1.x; b3 = fb1.y;
    } else {
        const float* row_in = static_cast<const float*>(mid_in) + static_cast<size_t>(slot) * static_cast<size_t>(2u * inter_dim);
        const float4 fa = *reinterpret_cast<const float4*>(row_in + col_a);
        const float4 fb = *reinterpret_cast<const float4*>(row_in + col_b);
        a0 = fa.x; a1 = fa.y; a2 = fa.z; a3 = fa.w;
        b0 = fb.x; b1 = fb.y; b2 = fb.z; b3 = fb.w;
    }

    auto apply_rot_sign = [&](float& x0, float& x1, float& x2, float& x3,
                              uint32_t rot, const uint32_t* sign_out,
                              const uint32_t* output_mask, uint32_t gc) {
        if (rot > 1u) {
            warp_fwht128_r4(x0, x1, x2, x3, lane, rot);
            if (sign_out != nullptr) {
                const uint32_t sw = __ldg(sign_out + (gc >> 5));
                const uint32_t sh = gc & 31u;
                if ((sw >> (sh + 0u)) & 1u) x0 = -x0;
                if ((sw >> (sh + 1u)) & 1u) x1 = -x1;
                if ((sw >> (sh + 2u)) & 1u) x2 = -x2;
                if ((sw >> (sh + 3u)) & 1u) x3 = -x3;
            }
        }
        apply_output_mask4(x0, x1, x2, x3, output_mask, gc);
    };

    if (gu_experts != nullptr) {
        const FitqDeviceExpertDesc& gu = gu_experts[eid];
        apply_rot_sign(a0, a1, a2, a3, gu.rot_out, gu.d_sign_out, gu.d_output_mask, col_a);
        apply_rot_sign(b0, b1, b2, b3, gu.rot_out, gu.d_sign_out, gu.d_output_mask, col_b);
    } else if (gate_experts != nullptr && up_experts != nullptr) {
        const FitqDeviceExpertDesc& ge = gate_experts[eid];
        const FitqDeviceExpertDesc& ue = up_experts[eid];
        apply_rot_sign(a0, a1, a2, a3, ge.rot_out, ge.d_sign_out, ge.d_output_mask, b * 128u + lane * 4u);
        apply_rot_sign(b0, b1, b2, b3, ue.rot_out, ue.d_sign_out, ue.d_output_mask, b * 128u + lane * 4u);
    }

    auto silu_mul = [](float g, float u) -> float {
        return g * __frcp_rn(1.0f + __expf(-g)) * u;
    };
    float v0, v1, v2, v3;
    if constexpr (INTERLEAVED) {
        const float p0 = silu_mul(a0, a1);
        const float p1 = silu_mul(a2, a3);
        const float q0 = silu_mul(b0, b1);
        const float q1 = silu_mul(b2, b3);
        const int src0 = static_cast<int>((lane & 15u) << 1);
        const int src1 = src0 + 1;
        const float p0_0 = __shfl_sync(0xFFFFFFFFu, p0, src0);
        const float p1_0 = __shfl_sync(0xFFFFFFFFu, p1, src0);
        const float p0_1 = __shfl_sync(0xFFFFFFFFu, p0, src1);
        const float p1_1 = __shfl_sync(0xFFFFFFFFu, p1, src1);
        const float q0_0 = __shfl_sync(0xFFFFFFFFu, q0, src0);
        const float q1_0 = __shfl_sync(0xFFFFFFFFu, q1, src0);
        const float q0_1 = __shfl_sync(0xFFFFFFFFu, q0, src1);
        const float q1_1 = __shfl_sync(0xFFFFFFFFu, q1, src1);
        v0 = (lane < 16u) ? p0_0 : q0_0;
        v1 = (lane < 16u) ? p1_0 : q1_0;
        v2 = (lane < 16u) ? p0_1 : q0_1;
        v3 = (lane < 16u) ? p1_1 : q1_1;
    } else {
        v0 = silu_mul(a0, b0);
        v1 = silu_mul(a1, b1);
        v2 = silu_mul(a2, b2);
        v3 = silu_mul(a3, b3);
    }

    const uint32_t col0 = b * 128u + lane * 4u;
    const FitqDeviceExpertDesc& dn = down_experts[eid];
    if (dn.rot_in > 1u) {
        if (dn.d_sign_in != nullptr) {
            const uint32_t sw = __ldg(dn.d_sign_in + (col0 >> 5));
            const uint32_t sh = col0 & 31u;
            if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
            if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
            if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
            if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
        }
        warp_fwht128_r4(v0, v1, v2, v3, lane, dn.rot_in);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, xb));
    if (amax < 1e-8f) amax = 1e-8f;
    const float s_inv = 127.0f / amax;
    auto qclamp = [s_inv](float x) -> int32_t {
        float r = rintf(x * s_inv);
        if (r < -127.0f) r = -127.0f;
        if (r > 127.0f) r = 127.0f;
        return static_cast<int32_t>(r);
    };
    const int32_t q0 = qclamp(v0), q1 = qclamp(v1), q2 = qclamp(v2), q3 = qclamp(v3);
    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    *reinterpret_cast<uint32_t*>(act_q_out + static_cast<size_t>(slot) * inter_dim + col0) = packed;
    int32_t s = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, xb);
    if (lane == 0u) {
        act_scale_out[static_cast<size_t>(slot) * n_blocks + b] = amax / 127.0f;
        act_sum_out[static_cast<size_t>(slot) * n_blocks + b] = s;
    }
}

// ---- Zero-smem 1-warp-per-128-block mid epilogue for Relu2 MoE ----
// Fused w1 rot_out<=128 FWHT + sign_out + output_mask + (clamped) ReLU^2 + down rot_in + block-128 A8.
template <bool IS_F16>
__global__ void __launch_bounds__(128, 4)
fitq_moe_mid_relu2_unrot128_kernel(
    const FitqDeviceExpertDesc* __restrict__ w1_experts,
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ sorted_slot,
    uint32_t n_experts,
    uint32_t slots,
    uint32_t inter_dim,
    float clamp_scale,
    float inv_clamp,
    const void* __restrict__ mid_in,
    int8_t* __restrict__ act_q_out,
    float* __restrict__ act_scale_out,
    int32_t* __restrict__ act_sum_out) {
    const uint32_t n_blocks = inter_dim >> 7;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gblk = blockIdx.x * warps_per_cta + warp;
    if (gblk >= slots * n_blocks) return;

    const uint32_t slot = gblk / n_blocks;
    const uint32_t b = gblk - slot * n_blocks;
    const uint32_t orig_slot = (sorted_slot != nullptr) ? static_cast<uint32_t>(sorted_slot[slot]) : slot;
    const int32_t eid = expert_ids[orig_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const uint32_t col0 = b * 128u + lane * 4u;
    float v0, v1, v2, v3;
    if constexpr (IS_F16) {
        const __half* row_in = static_cast<const __half*>(mid_in) + static_cast<size_t>(slot) * inter_dim;
        const uint2 raw = *reinterpret_cast<const uint2*>(row_in + col0);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
    } else {
        const float* row_in = static_cast<const float*>(mid_in) + static_cast<size_t>(slot) * inter_dim;
        const float4 f = *reinterpret_cast<const float4*>(row_in + col0);
        v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
    }

    if (w1_experts != nullptr) {
        const FitqDeviceExpertDesc& w1 = w1_experts[eid];
        if (w1.rot_out > 1u) {
            warp_fwht128_r4(v0, v1, v2, v3, lane, w1.rot_out);
            if (w1.d_sign_out != nullptr) {
                const uint32_t sw = __ldg(w1.d_sign_out + (col0 >> 5));
                const uint32_t sh = col0 & 31u;
                if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
                if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
                if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
                if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
            }
        }
        apply_output_mask4(v0, v1, v2, v3, w1.d_output_mask, col0);
    }

    v0 = fitq_clamped_relu2_f32(v0, clamp_scale, inv_clamp);
    v1 = fitq_clamped_relu2_f32(v1, clamp_scale, inv_clamp);
    v2 = fitq_clamped_relu2_f32(v2, clamp_scale, inv_clamp);
    v3 = fitq_clamped_relu2_f32(v3, clamp_scale, inv_clamp);

    const FitqDeviceExpertDesc& dn = down_experts[eid];
    if (dn.rot_in > 1u) {
        if (dn.d_sign_in != nullptr) {
            const uint32_t sw = __ldg(dn.d_sign_in + (col0 >> 5));
            const uint32_t sh = col0 & 31u;
            if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
            if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
            if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
            if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
        }
        warp_fwht128_r4(v0, v1, v2, v3, lane, dn.rot_in);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, xb));
    if (amax < 1e-8f) amax = 1e-8f;
    const float s_inv = 127.0f / amax;
    auto qclamp = [s_inv](float x) -> int32_t {
        float r = rintf(x * s_inv);
        if (r < -127.0f) r = -127.0f;
        if (r > 127.0f) r = 127.0f;
        return static_cast<int32_t>(r);
    };
    const int32_t q0 = qclamp(v0), q1 = qclamp(v1), q2 = qclamp(v2), q3 = qclamp(v3);
    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    *reinterpret_cast<uint32_t*>(act_q_out + static_cast<size_t>(slot) * inter_dim + col0) = packed;
    int32_t s = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, xb);
    if (lane == 0u) {
        act_scale_out[static_cast<size_t>(slot) * n_blocks + b] = amax / 127.0f;
        act_sum_out[static_cast<size_t>(slot) * n_blocks + b] = s;
    }
}

// ---- Ultra-Fast 4-Tile Coalesced cp.async Decode Inner Loop (compile-time CMODE, 0 inner branches, 0 spills) ----
template <int T_CNT, int CMODE>
__device__ __forceinline__ void moe_dot_sc0_4tile_slice(
    const FitqDeviceExpertDesc& ex,
    uint32_t ti,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    uint32_t c_begin,
    uint32_t c_end,
    bool emit_sum_for_shared_blk,
    int row_in_tile,
    int half,
    uint32_t lane,
    uint32_t (* __restrict__ sw)[144],
    const int8_t* __restrict__ x_q_base,
    const float* __restrict__ x_sc_base,
    const int32_t* __restrict__ x_sum_base,
    const uint32_t (&idx)[T_CNT],
    float (&sdot)[T_CNT],
    float (&ssum)[T_CNT]) {
    if (c_begin >= c_end) return;

    const FastLaneFq3p5 f35 = (CMODE == 0) ? make_fast_fq3p5(row_in_tile, half) : FastLaneFq3p5{};
    const FastLaneK8 fk8 = (CMODE == 1) ? make_fast_k8(row_in_tile, half, 2)
                         : (CMODE == 2) ? make_fast_k8(row_in_tile, half, 1) : FastLaneK8{};
    const FastLaneK10 fk10 = (CMODE == 3) ? make_fast_k10(row_in_tile, half) : FastLaneK10{};
    const bool k10_fb2 = (CMODE == 3) && (ex.code == static_cast<uint8_t>(FitqCode::Fq4p5));
    const uint32_t ww = (CMODE == 0) ? 28u
                      : (CMODE == 1) ? 32u
                      : (CMODE == 2) ? 24u
                                     : (k10_fb2 ? 36u : 20u);
    const uint32_t chunk_words = ww << 2;
    const uint32_t n_vec4 = ww;
    const uint32_t kt = K >> 4;
    const uint32_t* row_tiles = static_cast<const uint32_t*>(ex.d_weights) +
                                static_cast<size_t>(ti) * kt * static_cast<size_t>(ww);

    auto issue_chunk = [&](uint32_t ch, uint32_t st) {
        if (ch < c_end) {
            const uint32_t* src = row_tiles + static_cast<size_t>(ch) * chunk_words;
            if (lane < n_vec4) cp_async_16(sw[st] + lane * 4u, src + lane * 4u);
            if constexpr (CMODE == 3) {
                if (lane + 32u < n_vec4) cp_async_16(sw[st] + (lane + 32u) * 4u, src + (lane + 32u) * 4u);
            }
        }
        cp_async_commit();
    };

    const uint32_t chunks_per_blk = a8_blk >> 6;
    issue_chunk(c_begin, 0u);

    int32_t acc[T_CNT];
    #pragma unroll
    for (int c = 0; c < T_CNT; ++c) acc[c] = 0;

    for (uint32_t ch = c_begin; ch < c_end; ++ch) {
        const uint32_t cur = (ch - c_begin) & 1u;
        const uint32_t nxt = cur ^ 1u;
        issue_chunk(ch + 1u, nxt);
        cp_async_wait<1>();
        __syncwarp();

        const uint32_t* wp = sw[cur];
        const uint32_t col_base = (ch << 6) + static_cast<uint32_t>(half << 3);
        #pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) {
            uint32_t q0 = 0u, q1 = 0u;
            if constexpr (CMODE == 0)      decode_fast_fq3p5(f35, half, wp, q0, q1);
            else if constexpr (CMODE == 1) decode_fast_k8<true, 2>(fk8, half, wp, q0, q1);
            else if constexpr (CMODE == 2) decode_fast_k8<false, 1>(fk8, half, wp, q0, q1);
            else                           decode_fast_k10(fk10, half, k10_fb2, wp, q0, q1);
            wp += ww;
            const uint32_t col = col_base + (t << 4);
            #pragma unroll
            for (int c = 0; c < T_CNT; ++c) {
                const int2 x2 = *reinterpret_cast<const int2*>(x_q_base + static_cast<size_t>(idx[c]) * K + col);
                acc[c] = dp4a_s8(q0, x2.x, acc[c]);
                acc[c] = dp4a_s8(q1, x2.y, acc[c]);
            }
        }
        __syncwarp();

        const bool at_blk_end = ((ch + 1u) % chunks_per_blk == 0u) || (ch + 1u == c_end);
        if (at_blk_end) {
            const uint32_t b = ch / chunks_per_blk;
            // Exactly one K-slice owns chunk (b * chunks_per_blk), so x_sum[b] is counted once for any K/a8_blk/k_splits.
            const bool add_sum = (c_begin <= b * chunks_per_blk);
            (void)emit_sum_for_shared_blk;
            #pragma unroll
            for (int c = 0; c < T_CNT; ++c) {
                acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 1);
                if (half == 0) {
                    const size_t bi = static_cast<size_t>(idx[c]) * n_blocks + b;
                    const float sc = x_sc_base[bi];
                    sdot[c] += sc * static_cast<float>(acc[c]);
                    if (add_sum) ssum[c] += sc * static_cast<float>(x_sum_base[bi]);
                }
                acc[c] = 0;
            }
        }
    }
    cp_async_wait<0>();
}

template <int T_CNT>
__device__ __forceinline__ void moe_dot_sc0_dispatch(
    const FitqDeviceExpertDesc& ex,
    uint32_t ti,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    uint32_t c_begin,
    uint32_t c_end,
    bool emit_sum_for_shared_blk,
    int row_in_tile,
    int half,
    uint32_t lane,
    uint32_t (* __restrict__ sw)[144],
    const int8_t* __restrict__ x_q_base,
    const float* __restrict__ x_sc_base,
    const int32_t* __restrict__ x_sum_base,
    const uint32_t (&idx)[T_CNT],
    float (&sdot)[T_CNT],
    float (&ssum)[T_CNT]) {
    const int cm = fitq_v4_cmode(ex.code);
    if (cm == 0) {
        moe_dot_sc0_4tile_slice<T_CNT, 0>(ex, ti, K, a8_blk, n_blocks, c_begin, c_end, emit_sum_for_shared_blk,
                                          row_in_tile, half, lane, sw, x_q_base, x_sc_base, x_sum_base, idx, sdot, ssum);
    } else if (cm == 1) {
        moe_dot_sc0_4tile_slice<T_CNT, 1>(ex, ti, K, a8_blk, n_blocks, c_begin, c_end, emit_sum_for_shared_blk,
                                          row_in_tile, half, lane, sw, x_q_base, x_sc_base, x_sum_base, idx, sdot, ssum);
    } else if (cm == 2) {
        moe_dot_sc0_4tile_slice<T_CNT, 2>(ex, ti, K, a8_blk, n_blocks, c_begin, c_end, emit_sum_for_shared_blk,
                                          row_in_tile, half, lane, sw, x_q_base, x_sc_base, x_sum_base, idx, sdot, ssum);
    } else {
        moe_dot_sc0_4tile_slice<T_CNT, 3>(ex, ti, K, a8_blk, n_blocks, c_begin, c_end, emit_sum_for_shared_blk,
                                          row_in_tile, half, lane, sw, x_q_base, x_sc_base, x_sum_base, idx, sdot, ssum);
    }
}

// ---- M == 1 Ultra-Fast Split-K gate_up (4 warps split K per 16-row tile, 0 atomics, 6 CTAs/SM) ----
__global__ void __launch_bounds__(128, 6)
fitq_moe_m1_gu_sc0_kernel(
    const FitqDeviceExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ expert_ids,
    uint32_t n_experts,
    uint32_t top_k,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    float* __restrict__ y_out,
    uint32_t y_stride,
    uint32_t y_col_offset) {
    __shared__ uint32_t sw[4][2][144];
    __shared__ float s_sd[4][16];
    __shared__ float s_ss[4][16];

    const uint32_t ti = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    if (slot >= top_k || ti >= (N >> 4)) return;
    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;
    const FitqDeviceExpertDesc& ex = experts[eid];
    if (fitq_v4_cmode(ex.code) >= 4) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);

    const uint32_t n_chunks = K >> 6;
    const uint32_t c_per_w = (n_chunks + 3u) >> 2;
    const uint32_t c0 = warp * c_per_w;
    const uint32_t c1 = (c0 + c_per_w < n_chunks) ? (c0 + c_per_w) : n_chunks;

    const uint32_t idx[1] = {0u};
    float sd[1] = {0.0f}, ss[1] = {0.0f};
    moe_dot_sc0_dispatch<1>(ex, ti, K, a8_blk, n_blocks, c0, c1, warp == 0u,
                            row_in_tile, half, lane, sw[warp], x_q, x_scale, x_sum, idx, sd, ss);
    if (half == 0) {
        s_sd[warp][row_in_tile] = sd[0];
        s_ss[warp][row_in_tile] = ss[0];
    }
    __syncthreads();

    if (warp == 0u && half == 0) {
        const float tot_sd = s_sd[0][row_in_tile] + s_sd[1][row_in_tile] + s_sd[2][row_in_tile] + s_sd[3][row_in_tile];
        const float tot_ss = s_ss[0][row_in_tile] + s_ss[1][row_in_tile] + s_ss[2][row_in_tile] + s_ss[3][row_in_tile];
        const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);
        const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;
        y_out[static_cast<size_t>(slot) * y_stride + y_col_offset + row] =
            (ex.d_srow[row] * ex.unit) * (tot_sd - eff_centre * tot_ss);
    }
}

// ---- M = 2..16 Ultra-Fast Deduplicated Split-K gate_up (4 warps split K/tile, 5 CTAs/SM <= 96 regs, 0 spills!) ----
__global__ void __launch_bounds__(128, 5)
fitq_moe_dedup_gu_sc0_kernel(
    const FitqDeviceExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ d_n_work,
    const int32_t* __restrict__ d_work_eid,
    const int32_t* __restrict__ d_work_off,
    const int32_t* __restrict__ d_work_cnt,
    const int32_t* __restrict__ d_sorted_slot,
    const int32_t* __restrict__ d_sorted_tok,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    float* __restrict__ y_out,
    uint32_t y_stride,
    uint32_t y_col_offset) {
    __shared__ uint32_t sw[4][2][144];
    __shared__ float s_sd[4][4][16];
    __shared__ float s_ss[4][4][16];

    const int32_t wi = static_cast<int32_t>(blockIdx.y);
    if (wi >= *d_n_work) return;
    const uint32_t ti = blockIdx.x;
    if (ti >= (N >> 4)) return;

    const int32_t eid = d_work_eid[wi];
    const FitqDeviceExpertDesc& ex = experts[eid];
    if (fitq_v4_cmode(ex.code) >= 4) return;
    const int32_t off = d_work_off[wi];
    const int32_t cnt = d_work_cnt[wi];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);

    const uint32_t n_chunks = K >> 6;
    const uint32_t c_per_w = (n_chunks + 3u) >> 2;
    const uint32_t c0 = warp * c_per_w;
    const uint32_t c1 = (c0 + c_per_w < n_chunks) ? (c0 + c_per_w) : n_chunks;
    const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;
    const float rsc = (half == 0) ? (ex.d_srow[row] * ex.unit) : 0.0f;

    for (int32_t p = 0; p < cnt; p += 4) {
        const int32_t rem = cnt - p;
        const int32_t active = (rem < 4) ? rem : 4;
        if (active == 1) {
            const uint32_t idx[1] = {static_cast<uint32_t>(d_sorted_tok[off + p])};
            float sd[1] = {0.0f}, ss[1] = {0.0f};
            moe_dot_sc0_dispatch<1>(ex, ti, K, a8_blk, n_blocks, c0, c1, warp == 0u,
                                    row_in_tile, half, lane, sw[warp], x_q, x_scale, x_sum, idx, sd, ss);
            if (half == 0) {
                s_sd[warp][0][row_in_tile] = sd[0];
                s_ss[warp][0][row_in_tile] = ss[0];
            }
            __syncthreads();
            if (warp == 0u && half == 0) {
                const uint32_t sl = static_cast<uint32_t>(d_sorted_slot[off + p]);
                const float tot_sd = s_sd[0][0][row_in_tile] + s_sd[1][0][row_in_tile] +
                                     s_sd[2][0][row_in_tile] + s_sd[3][0][row_in_tile];
                const float tot_ss = s_ss[0][0][row_in_tile] + s_ss[1][0][row_in_tile] +
                                     s_ss[2][0][row_in_tile] + s_ss[3][0][row_in_tile];
                y_out[static_cast<size_t>(sl) * y_stride + y_col_offset + row] = rsc * (tot_sd - eff_centre * tot_ss);
            }
        } else {
            uint32_t idx[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                idx[j] = static_cast<uint32_t>(d_sorted_tok[off + p + ((j < active) ? j : 0)]);
            }
            float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            moe_dot_sc0_dispatch<4>(ex, ti, K, a8_blk, n_blocks, c0, c1, warp == 0u,
                                    row_in_tile, half, lane, sw[warp], x_q, x_scale, x_sum, idx, sd, ss);
            if (half == 0) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s_sd[warp][j][row_in_tile] = sd[j];
                    s_ss[warp][j][row_in_tile] = ss[j];
                }
            }
            __syncthreads();
            if (static_cast<int32_t>(warp) < active && half == 0) {
                const uint32_t sl = static_cast<uint32_t>(d_sorted_slot[off + p + static_cast<int32_t>(warp)]);
                const float tot_sd = s_sd[0][warp][row_in_tile] + s_sd[1][warp][row_in_tile] +
                                     s_sd[2][warp][row_in_tile] + s_sd[3][warp][row_in_tile];
                const float tot_ss = s_ss[0][warp][row_in_tile] + s_ss[1][warp][row_in_tile] +
                                     s_ss[2][warp][row_in_tile] + s_ss[3][warp][row_in_tile];
                y_out[static_cast<size_t>(sl) * y_stride + y_col_offset + row] = rsc * (tot_sd - eff_centre * tot_ss);
            }
        }
        if (p + 4 < cnt) __syncthreads();
    }
}

// ---- M == 1 Ultra-Fast K-Split down_proj + exact linear FWHT-128 + weighted atomicAdd ----
__global__ void __launch_bounds__(256, 4)
fitq_moe_m1_down_sc0_kernel(
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    uint32_t n_experts,
    uint32_t top_k,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ act_q,
    const float* __restrict__ act_scale,
    const int32_t* __restrict__ act_sum,
    float* __restrict__ y_out) {
    __shared__ uint32_t sw[8][2][144];
    __shared__ float s_out[128];

    const uint32_t col0 = blockIdx.x * 128u;
    const uint32_t slot = blockIdx.y;
    const uint32_t ks = blockIdx.z;
    const uint32_t k_splits = gridDim.z;
    if (slot >= top_k || col0 >= hidden_dim) return;
    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;
    const FitqDeviceExpertDesc& ex = down_experts[eid];
    if (fitq_v4_cmode(ex.code) >= 4) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ti = blockIdx.x * 8u + warp;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t local_row = (warp << 4) + static_cast<uint32_t>(row_in_tile);
    const uint32_t row = col0 + local_row;

    const uint32_t n_chunks = inter_dim >> 6;
    const uint32_t c_per = (n_chunks + k_splits - 1u) / k_splits;
    const uint32_t c0 = ks * c_per;
    const uint32_t c1 = (c0 + c_per < n_chunks) ? (c0 + c_per) : n_chunks;
    const uint32_t idx[1] = {slot};
    float sd[1] = {0.0f}, ss[1] = {0.0f};
    moe_dot_sc0_dispatch<1>(ex, ti, inter_dim, a8_blk, n_blocks, c0, c1, ks == 0u,
                            row_in_tile, half, lane, sw[warp], act_q, act_scale, act_sum, idx, sd, ss);
    if (half == 0) {
        const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;
        s_out[local_row] = (ex.d_srow[row] * ex.unit) * (sd[0] - eff_centre * ss[0]);
    }
    __syncthreads();

    if (warp == 0u) {
        const float wt = expert_weights[slot];
        const uint32_t l4 = lane * 4u;
        float v0 = s_out[l4 + 0u], v1 = s_out[l4 + 1u], v2 = s_out[l4 + 2u], v3 = s_out[l4 + 3u];
        warp_fwht128_r4_scaled(v0, v1, v2, v3, lane, ex.rot_out, wt);
        if (ex.rot_out > 1u && ex.d_sign_out != nullptr) {
            const uint32_t gc = col0 + l4;
            const uint32_t sg = __ldg(ex.d_sign_out + (gc >> 5));
            const uint32_t sh = gc & 31u;
            if ((sg >> (sh + 0u)) & 1u) v0 = -v0;
            if ((sg >> (sh + 1u)) & 1u) v1 = -v1;
            if ((sg >> (sh + 2u)) & 1u) v2 = -v2;
            if ((sg >> (sh + 3u)) & 1u) v3 = -v3;
        }
        apply_output_mask4(v0, v1, v2, v3, ex.d_output_mask, col0 + l4);
        float* dst = y_out + (static_cast<size_t>(ks) * top_k + slot) * hidden_dim + col0 + l4;
        *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
    }
}

// ---- M = 2..16 Ultra-Fast Deduplicated down_proj (4-tile cp.async, per-slot deterministic staging, 3 CTAs/SM <= 80 regs!) ----
__global__ void __launch_bounds__(256, 3)
fitq_moe_dedup_down_sc0_kernel(
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ d_n_work,
    const int32_t* __restrict__ d_work_eid,
    const int32_t* __restrict__ d_work_off,
    const int32_t* __restrict__ d_work_cnt,
    const int32_t* __restrict__ d_sorted_slot,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ expert_weights,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ act_q,
    const float* __restrict__ act_scale,
    const int32_t* __restrict__ act_sum,
    float* __restrict__ y_out) {
    (void)d_sorted_tok;
    __shared__ uint32_t sw[8][2][144];
    __shared__ float s_out[4][128];

    const int32_t wi = static_cast<int32_t>(blockIdx.y);
    if (wi >= *d_n_work) return;
    const uint32_t col0 = blockIdx.x * 128u;
    if (col0 >= hidden_dim) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ti = blockIdx.x * 8u + warp;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t local_row = (warp << 4) + static_cast<uint32_t>(row_in_tile);
    const uint32_t row = col0 + local_row;

    const int32_t eid = d_work_eid[wi];
    const FitqDeviceExpertDesc& ex = down_experts[eid];
    if (fitq_v4_cmode(ex.code) >= 4) return;
    const int32_t off = d_work_off[wi];
    const int32_t cnt = d_work_cnt[wi];
    const uint32_t n_chunks = inter_dim >> 6;
    const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;
    const float rsc = (half == 0) ? (ex.d_srow[row] * ex.unit) : 0.0f;

    auto epilogue_emit = [&](int32_t pos, int slot_buf) {
        const uint32_t slot = static_cast<uint32_t>(d_sorted_slot[pos]);
        const float wt = expert_weights[slot];
        const uint32_t l4 = lane * 4u;
        float v0 = s_out[slot_buf][l4 + 0u], v1 = s_out[slot_buf][l4 + 1u];
        float v2 = s_out[slot_buf][l4 + 2u], v3 = s_out[slot_buf][l4 + 3u];
        warp_fwht128_r4_scaled(v0, v1, v2, v3, lane, ex.rot_out, wt);
        if (ex.rot_out > 1u && ex.d_sign_out != nullptr) {
            const uint32_t gc = col0 + l4;
            const uint32_t sg = __ldg(ex.d_sign_out + (gc >> 5));
            const uint32_t sh = gc & 31u;
            if ((sg >> (sh + 0u)) & 1u) v0 = -v0;
            if ((sg >> (sh + 1u)) & 1u) v1 = -v1;
            if ((sg >> (sh + 2u)) & 1u) v2 = -v2;
            if ((sg >> (sh + 3u)) & 1u) v3 = -v3;
        }
        apply_output_mask4(v0, v1, v2, v3, ex.d_output_mask, col0 + l4);
        float* dst = y_out + static_cast<size_t>(slot) * hidden_dim + col0 + l4;
        *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
    };

    for (int32_t p = 0; p < cnt; p += 4) {
        const int32_t rem = cnt - p;
        const int32_t active = (rem < 4) ? rem : 4;
        if (active == 1) {
            const uint32_t idx[1] = {static_cast<uint32_t>(d_sorted_slot[off + p])};
            float sd[1] = {0.0f}, ss[1] = {0.0f};
            moe_dot_sc0_dispatch<1>(ex, ti, inter_dim, a8_blk, n_blocks, 0u, n_chunks, true,
                                    row_in_tile, half, lane, sw[warp], act_q, act_scale, act_sum, idx, sd, ss);
            if (half == 0) s_out[0][local_row] = rsc * (sd[0] - eff_centre * ss[0]);
            __syncthreads();
            if (warp == 0u) epilogue_emit(off + p, 0);
        } else {
            uint32_t idx[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                idx[j] = static_cast<uint32_t>(d_sorted_slot[off + p + ((j < active) ? j : 0)]);
            }
            float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            moe_dot_sc0_dispatch<4>(ex, ti, inter_dim, a8_blk, n_blocks, 0u, n_chunks, true,
                                    row_in_tile, half, lane, sw[warp], act_q, act_scale, act_sum, idx, sd, ss);
            if (half == 0) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) s_out[j][local_row] = rsc * (sd[j] - eff_centre * ss[j]);
            }
            __syncthreads();
            if (static_cast<int32_t>(warp) < active) epilogue_emit(off + p + static_cast<int32_t>(warp), static_cast<int>(warp));
        }
        if (p + 4 < cnt) __syncthreads();
    }
}

// ---- Coalesced FP16 -> FP32 Unrotate-128 + Top-K Weighted Reduction (+ optional fused gated shared expert!) ----
__global__ void __launch_bounds__(128, 8)
fitq_moe_unrot128_reduce_f16_kernel(
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const __half* __restrict__ slot_out_f16,
    const float* __restrict__ d_shared,
    const float* __restrict__ d_sg,
    uint32_t n_experts,
    uint32_t M,
    uint32_t top_k,
    uint32_t hidden_dim,
    int accumulate,
    float* __restrict__ y_out) {
    const uint32_t n_blks = hidden_dim >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gblk = blockIdx.x * 4u + warp;
    if (gblk >= M * n_blks) return;

    const uint32_t m = gblk / n_blks;
    const uint32_t b = gblk - m * n_blks;
    const uint32_t col0 = b * 128u + lane * 4u;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
        const uint32_t slot = m * top_k + k;
        const int32_t eid = expert_ids[slot];
        if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) continue;
        const FitqDeviceExpertDesc& dn = down_experts[eid];
        const float wt = expert_weights[slot];
        const uint2 raw = *reinterpret_cast<const uint2*>(
            slot_out_f16 + static_cast<size_t>(slot) * hidden_dim + col0);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float v0 = p0.x, v1 = p0.y, v2 = p1.x, v3 = p1.y;
        warp_fwht128_r4_scaled(v0, v1, v2, v3, lane, dn.rot_out, wt);
        if (dn.rot_out > 1u && dn.d_sign_out != nullptr) {
            const uint32_t sw = __ldg(dn.d_sign_out + (col0 >> 5));
            const uint32_t sh = col0 & 31u;
            if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
            if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
            if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
            if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
        }
        apply_output_mask4(v0, v1, v2, v3, dn.d_output_mask, col0);
        s0 += v0; s1 += v1; s2 += v2; s3 += v3;
    }

    const size_t off = static_cast<size_t>(m) * hidden_dim + col0;
    if (d_shared != nullptr) {
        const float g = (d_sg != nullptr) ? (1.0f / (1.0f + expf(-d_sg[m]))) : 1.0f;
        const float4 sv = *reinterpret_cast<const float4*>(d_shared + off);
        s0 += sv.x * g; s1 += sv.y * g; s2 += sv.z * g; s3 += sv.w * g;
    }
    float* dst = y_out + off;
    if (accumulate) {
        const float4 cur = *reinterpret_cast<const float4*>(dst);
        s0 += cur.x; s1 += cur.y; s2 += cur.z; s3 += cur.w;
    }
    *reinterpret_cast<float4*>(dst) = make_float4(s0, s1, s2, s3);
}

template <bool SHARED_IN, int CMODE, int EPILOGUE_MODE>
static void launch_4w_k128_one(
    const dim3& grid,
    cudaStream_t stream,
    const FitqDeviceExpertDesc* experts,
    const int32_t* d_n_work,
    const int32_t* d_work_eid,
    const int32_t* d_work_off,
    const int32_t* d_work_cnt,
    const int32_t* d_sorted_slot,
    const int32_t* d_sorted_tok,
    const float* expert_weights,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* x_q,
    const float* x_scale,
    const int32_t* x_sum,
    void* y_out,
    uint32_t y_stride,
    uint32_t y_col_offset,
    int cm_bucketed) {
    constexpr uint32_t W_MAX_WORDS =
        (CMODE == 0) ? 28u : (CMODE == 1) ? 32u : (CMODE == 2) ? 24u : (CMODE == 3) ? 36u : 48u;
    constexpr size_t kSmemBytes = sizeof(Fitq4wSmemLayout<W_MAX_WORDS>);
    static bool s_attr_init = false;
    if (!s_attr_init) {
        (void)cudaFuncSetAttribute(
            fitq_moe_tc_prefill_4w_k128_kernel<SHARED_IN, CMODE, EPILOGUE_MODE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        (void)cudaFuncSetAttribute(
            fitq_moe_tc_prefill_4w_k128_kernel<SHARED_IN, CMODE, EPILOGUE_MODE>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaGetLastError();
        s_attr_init = true;
    }
    fitq_moe_tc_prefill_4w_k128_kernel<SHARED_IN, CMODE, EPILOGUE_MODE><<<grid, 128, kSmemBytes, stream>>>(
        experts, d_n_work, d_work_eid, d_work_off, d_work_cnt,
        d_sorted_slot, d_sorted_tok, expert_weights,
        N, K, a8_blk, n_blocks, x_q, x_scale, x_sum, y_out, y_stride, y_col_offset, cm_bucketed);
}

template <bool SHARED_IN, int EPILOGUE_MODE>
static bool launch_4w_k128_mask(
    FitqWorkspace& ws,
    uint32_t cmode_mask,
    const uint32_t (&cm_exp_cnt)[5],
    uint32_t max_work,
    int cm_bucketed,
    cudaStream_t stream,
    const FitqDeviceExpertDesc* experts,
    const int32_t* d_n_work,
    const int32_t* d_work_eid,
    const int32_t* d_work_off,
    const int32_t* d_work_cnt,
    const int32_t* d_sorted_slot,
    const int32_t* d_sorted_tok,
    const float* expert_weights,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* x_q,
    const float* x_scale,
    const int32_t* x_sum,
    void* y_out,
    uint32_t y_stride,
    uint32_t y_col_offset,
    std::string& err) {
    int active_modes[5];
    int n_active = 0;
    for (int m = 0; m < 5; ++m) {
        if (cmode_mask & (1u << m)) active_modes[n_active++] = m;
    }
    if (n_active == 0) return true;

    const uint32_t gx = N >> 7;
    auto dispatch_mode = [&](int m, cudaStream_t s) {
        // When work tiles are compacted per CMODE, launch a lean persistent grid sized to that bucket's expert count
        // (eliminating tens of thousands of wasted early-exit CTAs while allowing true multi-stream co-execution).
        uint32_t gy = max_work;
        if (cm_bucketed) {
            const uint32_t cap = (gx >= 16u) ? 192u : 256u;
            const uint32_t est = std::max<uint32_t>(16u, cm_exp_cnt[m] * 3u);
            gy = std::min<uint32_t>(max_work, std::min<uint32_t>(est, cap));
        }
        const dim3 grid(gx, gy);
        if (m == 0)
            launch_4w_k128_one<SHARED_IN, 0, EPILOGUE_MODE>(grid, s, experts, d_n_work, d_work_eid, d_work_off, d_work_cnt,
                d_sorted_slot, d_sorted_tok, expert_weights, N, K, a8_blk, n_blocks, x_q, x_scale, x_sum, y_out, y_stride, y_col_offset, cm_bucketed);
        else if (m == 1)
            launch_4w_k128_one<SHARED_IN, 1, EPILOGUE_MODE>(grid, s, experts, d_n_work, d_work_eid, d_work_off, d_work_cnt,
                d_sorted_slot, d_sorted_tok, expert_weights, N, K, a8_blk, n_blocks, x_q, x_scale, x_sum, y_out, y_stride, y_col_offset, cm_bucketed);
        else if (m == 2)
            launch_4w_k128_one<SHARED_IN, 2, EPILOGUE_MODE>(grid, s, experts, d_n_work, d_work_eid, d_work_off, d_work_cnt,
                d_sorted_slot, d_sorted_tok, expert_weights, N, K, a8_blk, n_blocks, x_q, x_scale, x_sum, y_out, y_stride, y_col_offset, cm_bucketed);
        else if (m == 3)
            launch_4w_k128_one<SHARED_IN, 3, EPILOGUE_MODE>(grid, s, experts, d_n_work, d_work_eid, d_work_off, d_work_cnt,
                d_sorted_slot, d_sorted_tok, expert_weights, N, K, a8_blk, n_blocks, x_q, x_scale, x_sum, y_out, y_stride, y_col_offset, cm_bucketed);
        else
            launch_4w_k128_one<SHARED_IN, 4, EPILOGUE_MODE>(grid, s, experts, d_n_work, d_work_eid, d_work_off, d_work_cnt,
                d_sorted_slot, d_sorted_tok, expert_weights, N, K, a8_blk, n_blocks, x_q, x_scale, x_sum, y_out, y_stride, y_col_offset, cm_bucketed);
    };

    if (n_active == 1) {
        dispatch_mode(active_modes[0], stream);
        return true;
    }

    // Launch all active CMODE buckets concurrently across cached aux streams to eliminate wave-drain tails.
    if (!ws.ensure_aux_streams(err)) return false;
    if (!cuda_check(cudaEventRecord(ws.ev_fork(), stream), "fitq ev_fork", err)) return false;
    dispatch_mode(active_modes[0], stream);
    for (int i = 1; i < n_active; ++i) {
        const int ai = i - 1;
        cudaStream_t as = ws.aux_stream(ai);
        if (!cuda_check(cudaStreamWaitEvent(as, ws.ev_fork(), 0), "fitq wait fork", err)) return false;
        dispatch_mode(active_modes[i], as);
        if (!cuda_check(cudaEventRecord(ws.ev_join(ai), as), "fitq ev_join", err)) return false;
    }
    for (int i = 1; i < n_active; ++i) {
        if (!cuda_check(cudaStreamWaitEvent(stream, ws.ev_join(i - 1), 0), "fitq wait join", err)) return false;
    }
    return true;
}

__global__ void __launch_bounds__(128, 8)
fitq_moe_unrot128_reduce_kernel(
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ slot_out,
    uint32_t n_experts,
    uint32_t M,
    uint32_t top_k,
    uint32_t hidden_dim,
    int accumulate,
    float* __restrict__ y_out) {
    const uint32_t n_blks = hidden_dim >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gblk = blockIdx.x * 4u + warp;
    if (gblk >= M * n_blks) return;

    const uint32_t m = gblk / n_blks;
    const uint32_t blk = gblk - m * n_blks;
    const uint32_t col0 = blk * 128u;
    const uint32_t l4 = lane * 4u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
        const size_t slot = static_cast<size_t>(m) * top_k + k;
        const int32_t eid = expert_ids[slot];
        if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) continue;
        const float wt = expert_weights[slot];
        const float4 vf = *reinterpret_cast<const float4*>(slot_out + slot * hidden_dim + col0 + l4);
        float v0 = vf.x, v1 = vf.y, v2 = vf.z, v3 = vf.w;
        const FitqDeviceExpertDesc& ex = down_experts[eid];
        if (ex.rot_out > 1u) {
            warp_fwht128_r4(v0, v1, v2, v3, lane, ex.rot_out);
            if (ex.d_sign_out != nullptr) {
                const uint32_t gc = col0 + l4;
                const uint32_t sw = ex.d_sign_out[gc >> 5];
                const uint32_t sh = gc & 31u;
                if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
                if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
                if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
                if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
            }
        }
        apply_output_mask4(v0, v1, v2, v3, ex.d_output_mask, col0 + l4);
        a0 += wt * v0; a1 += wt * v1; a2 += wt * v2; a3 += wt * v3;
    }

    float* dst = y_out + static_cast<size_t>(m) * hidden_dim + col0 + l4;
    if (accumulate) {
        const float4 cur = *reinterpret_cast<const float4*>(dst);
        *reinterpret_cast<float4*>(dst) = make_float4(cur.x + a0, cur.y + a1, cur.z + a2, cur.w + a3);
    } else {
        *reinterpret_cast<float4*>(dst) = make_float4(a0, a1, a2, a3);
    }
}

// ---- Fallback kernels (rot_in == 1, inter_dim > 4096, or rot_out > 128) ----
__global__ void __launch_bounds__(256, 2)
fitq_moe_swiglu_kernel(
    const float* __restrict__ mid,
    float* __restrict__ act,
    uint32_t slots,
    uint32_t inter_dim,
    int interleaved) {
    const size_t total = static_cast<size_t>(slots) * static_cast<size_t>(inter_dim);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t slot = static_cast<uint32_t>(idx / inter_dim);
    const uint32_t i = static_cast<uint32_t>(idx - static_cast<size_t>(slot) * inter_dim);
    const float* row = mid + static_cast<size_t>(slot) * static_cast<size_t>(2u * inter_dim);
    const float g = interleaved ? row[2u * i] : row[i];
    const float u = interleaved ? row[2u * i + 1u] : row[inter_dim + i];
    act[idx] = (g / (1.0f + expf(-g))) * u;
}

__global__ void __launch_bounds__(256, 2)
fitq_moe_relu2_kernel(
    const float* __restrict__ mid,
    float* __restrict__ act,
    uint32_t slots,
    uint32_t inter_dim,
    float clamp_scale,
    float inv_clamp) {
    const size_t total = static_cast<size_t>(slots) * static_cast<size_t>(inter_dim);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    act[idx] = fitq_clamped_relu2_f32(mid[idx], clamp_scale, inv_clamp);
}

__global__ void __launch_bounds__(256, 2)
fitq_moe_unrotate_slots_kernel(
    const FitqDeviceExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ expert_ids,
    uint32_t n_experts,
    uint32_t slots,
    uint32_t len,
    uint32_t stride,
    uint32_t col_offset,
    uint32_t tile_w,
    float* __restrict__ buf) {
    extern __shared__ float smem[];

    const uint32_t slot = blockIdx.x;
    const uint32_t tb = blockIdx.y;
    const uint32_t col0 = tb * tile_w;
    if (slot >= slots || col0 >= len) return;
    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const FitqDeviceExpertDesc& ex = experts[eid];
    const uint32_t rot_out = ex.rot_out;
    const bool has_mask = (ex.d_output_mask != nullptr);
    if ((rot_out <= 1u && !has_mask) || rot_out > tile_w) return;

    float* row = buf + static_cast<size_t>(slot) * static_cast<size_t>(stride) + col_offset + col0;
    for (uint32_t i = threadIdx.x; i < tile_w; i += blockDim.x) smem[i] = row[i];
    __syncthreads();

    if (rot_out > 1u) {
        smem_fwht_range(smem, tile_w, rot_out, ex.d_sign_out, col0, false);
    }
    if (has_mask) {
        for (uint32_t i = threadIdx.x; i < tile_w; i += blockDim.x) {
            const uint32_t gi = col0 + i;
            if (((ex.d_output_mask[gi >> 5] >> (gi & 31u)) & 1u) == 0u) smem[i] = 0.0f;
        }
        __syncthreads();
    }

    for (uint32_t i = threadIdx.x; i < tile_w; i += blockDim.x) row[i] = smem[i];
}

__global__ void __launch_bounds__(64, 8)
fitq_moe_fallback_down_kernel(
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    uint32_t n_experts,
    uint32_t slots,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ act_q,
    const float* __restrict__ act_scale,
    const int32_t* __restrict__ act_sum,
    const float* __restrict__ act_f32,
    float* __restrict__ slot_out) {
    __shared__ uint32_t smem_tiles[2][4][48];

    const uint32_t nt = hidden_dim >> 4;
    const uint32_t kt = inter_dim >> 4;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slot = blockIdx.x;
    const uint32_t ti = blockIdx.y * 2u + warp;
    if (ti >= nt || slot >= slots) return;

    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const FitqDeviceExpertDesc& ex = down_experts[eid];
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);
    const bool is_plain8 = (ex.code == static_cast<uint8_t>(FitqCode::Plain8));

    if (ex.rot_in == 1u) {
        const float* xf = act_f32 + static_cast<size_t>(slot) * inter_dim;
        float acc = 0.0f;
        for (uint32_t tj = 0; tj < kt; ++tj) {
            const uint32_t col = (tj << 4) + static_cast<uint32_t>(half << 3);
            uint32_t q0 = 0u, q1 = 0u;
            if (is_plain8) {
                const uint8_t* ptr = static_cast<const uint8_t*>(ex.d_weights) + static_cast<size_t>(row) * inter_dim + col;
                memcpy(&q0, ptr, 4); memcpy(&q1, ptr + 4, 4);
            } else {
                const uint32_t* src = static_cast<const uint32_t*>(ex.d_weights) +
                                      (static_cast<size_t>(ti) * kt + tj) * static_cast<size_t>(ex.w_words);
                for (int i = static_cast<int>(lane); i < static_cast<int>(ex.w_words); i += 32) smem_tiles[warp][0][i] = src[i];
                __syncwarp();
                dev::decode_half_row_smem(ex.code, smem_tiles[warp][0], row_in_tile, half, q0, q1);
                __syncwarp();
            }
            const float* xp = xf + col;
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc += (static_cast<float>((q0 >> (8 * e)) & 0xFFu) - ex.centre) * xp[e];
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc += (static_cast<float>((q1 >> (8 * e)) & 0xFFu) - ex.centre) * xp[4 + e];
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (half == 0) slot_out[static_cast<size_t>(slot) * hidden_dim + row] = (acc * ex.unit) * ex.d_srow[row];
        return;
    }

    const uint32_t idx[1] = {slot};
    float sd[1] = {0.0f}, ss[1] = {0.0f};
    moe_dot_fast<1, 4, false>(ex, ti, row, inter_dim, kt, n_blocks, a8_blk >> 4, row_in_tile, half, lane,
                              smem_tiles[warp], act_q, act_scale, act_sum, idx, sd, ss);
    if (half == 0) {
        const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;
        slot_out[static_cast<size_t>(slot) * hidden_dim + row] =
            (ex.d_srow[row] * ex.unit) * (sd[0] - eff_centre * ss[0]);
    }
}

__global__ void __launch_bounds__(256, 2)
fitq_moe_weighted_reduce_kernel(
    const float* __restrict__ slot_out,
    const float* __restrict__ weights,
    uint32_t M,
    uint32_t top_k,
    uint32_t hidden_dim,
    int accumulate,
    float* __restrict__ y_out) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(hidden_dim);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t m = static_cast<uint32_t>(idx / hidden_dim);
    const uint32_t h = static_cast<uint32_t>(idx - static_cast<size_t>(m) * hidden_dim);
    float acc = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
        const size_t slot = static_cast<size_t>(m) * top_k + k;
        acc += weights[slot] * slot_out[slot * hidden_dim + h];
    }
    if (accumulate) y_out[idx] += acc;
    else y_out[idx] = acc;
}

__global__ void __launch_bounds__(256, 4)
fitq_init_gated_shared_f32_kernel(
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    float* __restrict__ bo,
    uint32_t M,
    uint32_t N,
    int accumulate) {
    const uint32_t m = blockIdx.y;
    if (m >= M) return;
    const float g = (sg != nullptr) ? (1.0f / (1.0f + expf(-sg[m]))) : 1.0f;
    const uint32_t c4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (c4 + 4u <= N) {
        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(N) + c4;
        const float4 sv = *reinterpret_cast<const float4*>(shared + base);
        if (accumulate) {
            const float4 bv = *reinterpret_cast<const float4*>(bo + base);
            *reinterpret_cast<float4*>(bo + base) =
                make_float4(bv.x + sv.x * g, bv.y + sv.y * g, bv.z + sv.z * g, bv.w + sv.w * g);
        } else {
            *reinterpret_cast<float4*>(bo + base) = make_float4(sv.x * g, sv.y * g, sv.z * g, sv.w * g);
        }
    } else {
        for (uint32_t c = c4; c < N; ++c) {
            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + c;
            const float val = shared[idx] * g;
            if (accumulate) bo[idx] += val;
            else bo[idx] = val;
        }
    }
}

// ---- Deterministic Zero-Atomic Top-K Reduction + Optional Fused Gated Shared Expert (M = 1..16 decode) ----
// 1 warp (32 threads) per 128-float tile -> 16 CTAs per token for hidden_dim=2048 (saturates SMs at M=1..8).
// m1_split2_mode: 0 = single staging row per slot, 1 = mixed SC0/non-SC0 split2, 2 = all experts SC0 split2 (zero desc reads).
__global__ void __launch_bounds__(32, 16)
fitq_moe_det_reduce_f32_kernel(
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ slot_out,
    const float* __restrict__ d_shared,
    const float* __restrict__ d_sg,
    uint32_t n_experts,
    uint32_t M,
    uint32_t top_k,
    uint32_t hidden_dim,
    int m1_split2_mode,
    int accumulate,
    float* __restrict__ y_out) {
    const uint32_t n4 = hidden_dim >> 2;
    const uint32_t i4 = blockIdx.x * 32u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || i4 >= n4) return;
    const uint32_t col = i4 << 2;
    const uint32_t slot_base = m * top_k;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if ((n4 & 31u) == 0u && top_k <= 32u) {
        int32_t my_eid = -1;
        int my_sp2 = 0;
        if (threadIdx.x < top_k) {
            my_eid = __ldg(expert_ids + slot_base + threadIdx.x);
            if (m1_split2_mode == 2) {
                my_sp2 = 1;
            } else if (m1_split2_mode == 1 && my_eid >= 0 && static_cast<uint32_t>(my_eid) < n_experts) {
                my_sp2 = (fitq_v4_cmode(down_experts[my_eid].code) < 4) ? 1 : 0;
            }
        }
        for (uint32_t k = 0; k < top_k; ++k) {
            const int32_t eid = __shfl_sync(0xFFFFFFFFu, my_eid, static_cast<int>(k));
            if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) continue;
            const uint32_t slot = slot_base + k;
            const float4 v = __ldg(reinterpret_cast<const float4*>(
                slot_out + static_cast<size_t>(slot) * hidden_dim + col));
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
            if (m1_split2_mode != 0) {
                const int sp2 = __shfl_sync(0xFFFFFFFFu, my_sp2, static_cast<int>(k));
                if (sp2) {
                    const float4 v2 = __ldg(reinterpret_cast<const float4*>(
                        slot_out + static_cast<size_t>(top_k + slot) * hidden_dim + col));
                    s0 += v2.x; s1 += v2.y; s2 += v2.z; s3 += v2.w;
                }
            }
        }
    } else {
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t slot = slot_base + k;
            const int32_t eid = __ldg(expert_ids + slot);
            if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) continue;
            const float4 v = __ldg(reinterpret_cast<const float4*>(
                slot_out + static_cast<size_t>(slot) * hidden_dim + col));
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
            if (m1_split2_mode == 2 ||
                (m1_split2_mode == 1 && fitq_v4_cmode(down_experts[eid].code) < 4)) {
                const float4 v2 = __ldg(reinterpret_cast<const float4*>(
                    slot_out + static_cast<size_t>(top_k + slot) * hidden_dim + col));
                s0 += v2.x; s1 += v2.y; s2 += v2.z; s3 += v2.w;
            }
        }
    }
    const size_t off = static_cast<size_t>(m) * hidden_dim + col;
    if (d_shared != nullptr) {
        const float g = (d_sg != nullptr) ? (1.0f / (1.0f + expf(-__ldg(d_sg + m)))) : 1.0f;
        const float4 sv = __ldg(reinterpret_cast<const float4*>(d_shared + off));
        s0 += sv.x * g; s1 += sv.y * g; s2 += sv.z * g; s3 += sv.w * g;
    }
    float* dst = y_out + off;
    if (accumulate) {
        const float4 cur = *reinterpret_cast<const float4*>(dst);
        s0 += cur.x; s1 += cur.y; s2 += cur.z; s3 += cur.w;
    }
    *reinterpret_cast<float4*>(dst) = make_float4(s0, s1, s2, s3);
}

static bool fitq_moe_forward_chunk_f32(
    const FitqMoeLayerDevice& layer,
    FitqWorkspace& ws,
    const float* d_x_in,
    const int32_t* d_expert_ids,
    const float* d_expert_weights,
    float* d_y_out,
    uint32_t M,
    uint32_t top_k,
    bool accumulate,
    cudaStream_t stream,
    std::string& err,
    const float* d_shared = nullptr,
    const float* d_sg = nullptr,
    cudaEvent_t bo_ready_event = nullptr) {
    const uint32_t slots = M * top_k;
    const uint32_t gu_blk = static_cast<uint32_t>(
        strata::quant::fitq::effective_a8_block_size(layer.hidden_dim, layer.a8_block_size));
    const uint32_t dn_blk = static_cast<uint32_t>(
        strata::quant::fitq::effective_a8_block_size(layer.inter_dim, layer.a8_block_size));
    const uint32_t gu_nblk = layer.hidden_dim / gu_blk;
    const uint32_t dn_nblk = layer.inter_dim / dn_blk;

    const bool is_relu2 = (layer.activation == FitqMoeActivation::Relu2);
    const uint32_t gu_out_dim = is_relu2 ? layer.inter_dim : (2u * layer.inter_dim);
    const float relu2_clamp = (is_relu2 && layer.relu2_clamp_scale > 0.0f) ? layer.relu2_clamp_scale : 0.0f;
    const float relu2_inv_clamp = (relu2_clamp > 0.0f) ? (1.0f / relu2_clamp) : 0.0f;

    uint32_t max_gu_rot_out = 1u;
    bool any_gu_mask = false;
    bool all_gu_v4 = true;
    uint32_t gu_cm_mask = 0u, gate_cm_mask = 0u, up_cm_mask = 0u;
    uint32_t gu_cm_cnt[5] = {}, gate_cm_cnt[5] = {}, up_cm_cnt[5] = {};
    if (layer.fused_gate_up) {
        all_gu_v4 = !layer.h_gate_up.empty();
        for (const auto& m : layer.h_gate_up) {
            if (m.rot_out > max_gu_rot_out) max_gu_rot_out = m.rot_out;
            if (m.d_output_mask != nullptr) any_gu_mask = true;
            const uint8_t cu = static_cast<uint8_t>(m.code);
            if (!dev::is_precomputed_v4_code(cu)) all_gu_v4 = false;
            else { const int cm = fitq_v4_cmode(cu); gu_cm_mask |= (1u << cm); ++gu_cm_cnt[cm]; }
        }
    } else {
        all_gu_v4 = !layer.h_gate.empty() && !layer.h_up.empty();
        for (const auto& m : layer.h_gate) {
            if (m.rot_out > max_gu_rot_out) max_gu_rot_out = m.rot_out;
            if (m.d_output_mask != nullptr) any_gu_mask = true;
            const uint8_t cu = static_cast<uint8_t>(m.code);
            if (!dev::is_precomputed_v4_code(cu)) all_gu_v4 = false;
            else { const int cm = fitq_v4_cmode(cu); gate_cm_mask |= (1u << cm); ++gate_cm_cnt[cm]; }
        }
        for (const auto& m : layer.h_up) {
            if (m.rot_out > max_gu_rot_out) max_gu_rot_out = m.rot_out;
            if (m.d_output_mask != nullptr) any_gu_mask = true;
            const uint8_t cu = static_cast<uint8_t>(m.code);
            if (!dev::is_precomputed_v4_code(cu)) all_gu_v4 = false;
            else { const int cm = fitq_v4_cmode(cu); up_cm_mask |= (1u << cm); ++up_cm_cnt[cm]; }
        }
    }

    uint32_t max_dn_rot_out = 1u;
    bool any_dn_mask = false;
    bool all_dn_rot_in_gt1 = !layer.h_down.empty();
    bool all_dn_rot_in_le128 = !layer.h_down.empty();
    bool all_dn_v4 = !layer.h_down.empty();
    uint32_t dn_cm_mask = 0u;
    uint32_t dn_cm_cnt[5] = {};
    bool dn_same_cm_as_gu = (layer.fused_gate_up && layer.h_gate_up.size() == layer.h_down.size());
    for (size_t e = 0; e < layer.h_down.size(); ++e) {
        const auto& m = layer.h_down[e];
        if (m.rot_out > max_dn_rot_out) max_dn_rot_out = m.rot_out;
        if (m.d_output_mask != nullptr) any_dn_mask = true;
        if (m.rot_in <= 1u) all_dn_rot_in_gt1 = false;
        if (m.rot_in > 128u) all_dn_rot_in_le128 = false;
        const uint8_t cu = static_cast<uint8_t>(m.code);
        if (!dev::is_precomputed_v4_code(cu)) all_dn_v4 = false;
        else {
            const int cm = fitq_v4_cmode(cu);
            dn_cm_mask |= (1u << cm);
            ++dn_cm_cnt[cm];
            if (dn_same_cm_as_gu && fitq_v4_cmode(static_cast<uint8_t>(layer.h_gate_up[e].code)) != cm) {
                dn_same_cm_as_gu = false;
            }
        }
    }

    const bool can_fused_gu =
        (layer.shared_gu_rot_in > 1u && layer.d_shared_gu_sign_in != nullptr &&
         ((layer.fused_gate_up && layer.d_gate_up != nullptr) ||
          (!layer.fused_gate_up && layer.d_gate != nullptr && layer.d_up != nullptr)));
    const bool can_fused_mid =
        (layer.d_down != nullptr && layer.inter_dim <= 4096u && all_dn_rot_in_gt1 &&
         ((layer.fused_gate_up && layer.d_gate_up != nullptr) ||
          (!layer.fused_gate_up && layer.d_gate != nullptr && layer.d_up != nullptr)));
    const bool can_fused_down =
        (layer.d_down != nullptr && all_dn_rot_in_gt1 && max_dn_rot_out <= 128u &&
         (layer.hidden_dim % 128u) == 0u && can_fused_mid);

    static int s_cc_major = -1;
    if (s_cc_major < 0) {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            s_cc_major = maj;
        } else {
            (void)cudaGetLastError();
            s_cc_major = 0;
        }
    }
    const bool use_tc_prefill =
        (s_cc_major >= 8 && M > 16u && can_fused_gu &&
         (layer.hidden_dim % 32u) == 0u && (layer.inter_dim % 32u) == 0u &&
         (gu_blk >= 32u && (gu_blk % 32u) == 0u) && (dn_blk >= 32u && (dn_blk % 32u) == 0u) &&
         ((layer.fused_gate_up ? gu_out_dim : layer.inter_dim) % 32u) == 0u);

    // High-reuse 4-warp K=128 BN=128, BM=64 TC path (3 CTAs/SM, 1 barrier/128 cols, fused in-CTA rot_out<=128 epilogue):
    // handles all V4 experts (Fq2p5..Fq6) with 0 spills and eliminates d_moe_out + unrot128_reduce completely!
    // Layers containing rare non-V4 codes (Fq0p5..Fq2, Plain8) use the zero-spill bm64 fallback.
    const bool use_tc_bn128 =
        (use_tc_prefill && can_fused_mid && can_fused_down && all_gu_v4 && all_dn_v4 &&
         (layer.hidden_dim % 128u) == 0u && (layer.inter_dim % 128u) == 0u &&
         (gu_blk >= 128u && (gu_blk % 128u) == 0u) && (dn_blk >= 128u && (dn_blk % 128u) == 0u) &&
         max_gu_rot_out <= 128u && max_dn_rot_out <= 128u);
    // Per-code 18 KB 4w_k128 with single-pass coalesced FP16 staging + zero-atomic reduce (with fused gated shared).
    const bool use_tc_bn128_f16 = (use_tc_bn128 && dn_blk == 128u && all_dn_rot_in_le128);

    const bool use_det_decode_reduce = (!use_tc_prefill && can_fused_mid && can_fused_down);
    const bool alias_mid_to_out =
        (use_tc_prefill && !use_tc_bn128 && can_fused_down && layer.hidden_dim >= gu_out_dim);
    if (use_tc_bn128_f16) {
        // Single aliased FP16 staging buffer holds both mid_f16 [slots, gu_out_dim] and slot_out_f16 [slots, H].
        const size_t mid_f32_per_slot = std::max<size_t>(gu_out_dim >> 1, layer.hidden_dim >> 1);
        const size_t f32_equiv_inter = (mid_f32_per_slot + 1u) >> 1;
        if (!ws.ensure_moe_tmp(M, top_k, f32_equiv_inter, 0u, err)) return false;
    } else if (use_tc_bn128) {
        if (!ws.ensure_moe_tmp(M, top_k, (gu_out_dim + 1u) >> 1, 0u, err)) return false;
    } else if (alias_mid_to_out) {
        if (!ws.ensure_moe_tmp(M, top_k, 0u, layer.hidden_dim, err)) return false;
    } else {
        const bool need_d_moe_out = (!can_fused_down || use_tc_prefill || use_det_decode_reduce);
        const uint32_t tmp_m = (use_det_decode_reduce && M == 1u && layer.inter_dim >= 512u) ? 2u : M;
        if (!ws.ensure_moe_tmp(tmp_m, top_k, layer.inter_dim, need_d_moe_out ? layer.hidden_dim : 0u, err)) return false;
    }
    float* d_mid_buf = alias_mid_to_out ? ws.d_moe_out : ws.d_moe_mid;

    const bool need_x_rot =
        !(can_fused_gu && gu_blk == 128u && (layer.hidden_dim % 128u) == 0u &&
          (layer.shared_gu_rot_in == 1u || layer.shared_gu_rot_in == 128u));
    if (!ws.ensure_moe_act(M, slots, layer.hidden_dim, layer.inter_dim, gu_blk, dn_blk, need_x_rot, err)) {
        return false;
    }

    const bool tc_sorted_mid = (use_tc_prefill && can_fused_mid && can_fused_down);

    // If caller asked to fuse gated shared expert, and we are NOT taking a fused reduce path,
    // wait on bo_ready_event (if any) and emit gated shared into d_y_out upfront.
    const bool fuse_shared_in_reduce = (d_shared != nullptr && (use_tc_bn128_f16 || use_det_decode_reduce));
    if (d_shared != nullptr && !fuse_shared_in_reduce) {
        if (bo_ready_event != nullptr) {
            if (!cuda_check(cudaStreamWaitEvent(stream, bo_ready_event, 0), "wait bo_ready_event (shared)", err)) {
                return false;
            }
            bo_ready_event = nullptr;
        }
        if (!fitq_init_gated_shared_f32(d_shared, d_sg, d_y_out, M, layer.hidden_dim, stream, err, accumulate)) {
            return false;
        }
        accumulate = true;
    }

    const bool need_plan = (M > 1u) && (can_fused_gu || can_fused_down);
    const bool fused_decode_plan_rot =
        (need_plan && !use_tc_prefill && can_fused_gu && layer.n_experts <= 512u && slots <= 2048u &&
         gu_blk == 128u && (layer.hidden_dim % 128u) == 0u &&
         (layer.shared_gu_rot_in == 1u || layer.shared_gu_rot_in == 128u));
    FitqMoEPlanView plan{};
    uint32_t max_work = 0u;
    if (need_plan) {
        if (!ws.ensure_moe_plan(layer.n_experts, slots, err)) return false;
        plan = carve_plan(ws.d_moe_plan, layer.n_experts, slots);
        const uint32_t plan_tile_m = use_tc_prefill ? 64u : 0u;
        max_work = use_tc_prefill
            ? (layer.n_experts + (slots + plan_tile_m - 1u) / plan_tile_m)
            : std::min<uint32_t>(slots, layer.n_experts);
        if (fused_decode_plan_rot) {
            const uint32_t total_blks = M * (layer.hidden_dim >> 7);
            const uint32_t grid_pr = 1u + ((total_blks + 7u) >> 3);
            fitq_moe_plan_rot_a8_kernel<<<grid_pr, 256, 0, stream>>>(
                d_expert_ids, layer.n_experts, slots, top_k,
                plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                plan.sorted_slot, plan.sorted_tok,
                d_x_in, M, layer.hidden_dim, layer.shared_gu_rot_in, layer.d_shared_gu_sign_in,
                ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_plan_rot_a8_kernel", err)) return false;
        } else if (layer.n_experts <= 512u && slots > 2048u) {
            if (!cuda_check(cudaMemsetAsync(plan.exp_cnt, 0, layer.n_experts * sizeof(int32_t), stream),
                            "zero plan.exp_cnt", err)) {
                return false;
            }
            const uint32_t grid_p = std::min<uint32_t>(32u, (slots + 255u) / 256u);
            fitq_moe_plan_hist_kernel<<<grid_p, 256, 0, stream>>>(
                d_expert_ids, layer.n_experts, slots, plan.exp_cnt);
            fitq_moe_plan_prefix_kernel<<<1, 256, 0, stream>>>(
                layer.n_experts, plan_tile_m, plan.exp_cnt, plan.exp_off,
                plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt);
            fitq_moe_plan_scatter_kernel<<<grid_p, 256, 0, stream>>>(
                d_expert_ids, layer.n_experts, slots, top_k, plan.exp_cnt,
                plan.sorted_slot, plan.sorted_tok);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_plan_kernel", err)) return false;
        } else if (layer.n_experts <= 512u) {
            fitq_moe_plan_smem_kernel<<<1, 256, 0, stream>>>(
                d_expert_ids, layer.n_experts, slots, top_k, plan_tile_m,
                plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                plan.sorted_slot, plan.sorted_tok);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_plan_kernel", err)) return false;
        } else {
            fitq_moe_plan_global_kernel<<<1, 256, 0, stream>>>(
                d_expert_ids, layer.n_experts, slots, top_k, plan_tile_m,
                plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                plan.sorted_slot, plan.sorted_tok, plan.exp_cnt, plan.exp_off);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_plan_kernel", err)) return false;
        }
    }

    const bool use_cm_bucket = (use_tc_bn128 && layer.n_experts <= 512u && slots > 2048u);
    const bool can_sc0_decode_gu =
        (all_gu_v4 && (layer.hidden_dim >= 256u) && (layer.hidden_dim % 128u) == 0u && (gu_blk % 64u) == 0u);
    const bool can_sc0_decode_dn =
        (all_dn_v4 && (layer.inter_dim % 64u) == 0u && (dn_blk % 64u) == 0u);

    // 1. gate_up projection
    if (can_fused_gu) {
        if (!fused_decode_plan_rot) {
            if (!fitq_rotate_quantize_a8_f32(
                    d_x_in, M, layer.hidden_dim, layer.shared_gu_rot_in, layer.d_shared_gu_sign_in,
                    layer.a8_block_size, ws.d_x_rot, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, stream, err)) {
                return false;
            }
        }
        if (use_tc_prefill) {
            auto launch_tc_gu = [&](const FitqDeviceExpertDesc* desc, uint32_t N_out, uint32_t col_off,
                                    uint32_t cm_mask, const uint32_t (&cm_cnt)[5]) -> bool {
                if (use_tc_bn128) {
                    const int bucketed = use_cm_bucket ? 1 : 0;
                    if (bucketed) {
                        fitq_moe_bucket_work_kernel<<<1, 256, 0, stream>>>(
                            desc, layer.n_experts, 64u, plan.exp_off,
                            plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt);
                    }
                    if (use_tc_bn128_f16) {
                        return launch_4w_k128_mask<true, 3>(ws, cm_mask, cm_cnt, max_work, bucketed, stream, desc,
                            plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                            plan.sorted_slot, plan.sorted_tok, nullptr, N_out, layer.hidden_dim, gu_blk, gu_nblk,
                            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, gu_out_dim, col_off, err);
                    } else {
                        return launch_4w_k128_mask<true, 0>(ws, cm_mask, cm_cnt, max_work, bucketed, stream, desc,
                            plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                            plan.sorted_slot, plan.sorted_tok, nullptr, N_out, layer.hidden_dim, gu_blk, gu_nblk,
                            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, gu_out_dim, col_off, err);
                    }
                } else {
                    const dim3 grid(max_work, (N_out + 31u) / 32u);
                    if (all_gu_v4) {
                        fitq_moe_tc_prefill_bm64_kernel<true, true><<<grid, 128, 0, stream>>>(
                            desc, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                            plan.sorted_slot, plan.sorted_tok,
                            N_out, layer.hidden_dim, gu_blk, gu_nblk,
                            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, gu_out_dim, col_off);
                    } else {
                        fitq_moe_tc_prefill_bm64_kernel<true, false><<<grid, 128, 0, stream>>>(
                            desc, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                            plan.sorted_slot, plan.sorted_tok,
                            N_out, layer.hidden_dim, gu_blk, gu_nblk,
                            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, gu_out_dim, col_off);
                    }
                    return true;
                }
            };
            if (layer.fused_gate_up) {
                if (!launch_tc_gu(layer.d_gate_up, gu_out_dim, 0u, gu_cm_mask, gu_cm_cnt)) return false;
            } else {
                if (!launch_tc_gu(layer.d_gate, layer.inter_dim, 0u, gate_cm_mask, gate_cm_cnt)) return false;
                if (!launch_tc_gu(layer.d_up, layer.inter_dim, layer.inter_dim, up_cm_mask, up_cm_cnt)) return false;
            }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_tc_prefill_kernel (gu)", err)) return false;
        } else if (M == 1u) {
            auto launch_m1_gu = [&](const FitqDeviceExpertDesc* desc, uint32_t N_out, uint32_t col_off, uint32_t cm_mask) {
                const uint32_t nt = N_out >> 4;
                const bool has_sc0 = can_sc0_decode_gu && ((cm_mask & 0x0Fu) != 0u);
                const bool need_gen = !has_sc0 || ((cm_mask & 0x10u) != 0u);
                if (has_sc0) {
                    const dim3 grid(nt, top_k);
                    fitq_moe_m1_gu_sc0_kernel<<<grid, 128, 0, stream>>>(
                        desc, d_expert_ids, layer.n_experts, top_k,
                        N_out, layer.hidden_dim, gu_blk, gu_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, gu_out_dim, col_off);
                }
                if (need_gen) {
                    const dim3 grid(top_k, (nt + 1u) >> 1);
                    if (all_gu_v4) {
                        fitq_moe_m1_gate_up_kernel<true><<<grid, 64, 0, stream>>>(
                            desc, d_expert_ids, layer.n_experts, top_k,
                            N_out, layer.hidden_dim, gu_blk, gu_nblk,
                            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, gu_out_dim, col_off, has_sc0 ? 1 : 0);
                    } else {
                        fitq_moe_m1_gate_up_kernel<false><<<grid, 64, 0, stream>>>(
                            desc, d_expert_ids, layer.n_experts, top_k,
                            N_out, layer.hidden_dim, gu_blk, gu_nblk,
                            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, gu_out_dim, col_off, 0);
                    }
                }
            };
            if (layer.fused_gate_up) launch_m1_gu(layer.d_gate_up, gu_out_dim, 0u, gu_cm_mask);
            else { launch_m1_gu(layer.d_gate, layer.inter_dim, 0u, gate_cm_mask); launch_m1_gu(layer.d_up, layer.inter_dim, layer.inter_dim, up_cm_mask); }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_m1_gate_up_kernel", err)) return false;
        } else {
            auto launch_dedup_gu = [&](const FitqDeviceExpertDesc* desc, uint32_t N_out, uint32_t col_off, uint32_t cm_mask) {
                const uint32_t nt = N_out >> 4;
                const bool has_sc0 = can_sc0_decode_gu && ((cm_mask & 0x0Fu) != 0u);
                const bool need_gen = !has_sc0 || ((cm_mask & 0x10u) != 0u);
                if (has_sc0) {
                    const dim3 grid(nt, max_work);
                    fitq_moe_dedup_gu_sc0_kernel<<<grid, 128, 0, stream>>>(
                        desc, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                        plan.sorted_slot, plan.sorted_tok,
                        N_out, layer.hidden_dim, gu_blk, gu_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, gu_out_dim, col_off);
                }
                if (need_gen) {
                    const dim3 grid(max_work, (nt + 1u) >> 1);
                    if (all_gu_v4) {
                        fitq_moe_dedup_gate_up_kernel<true><<<grid, 64, 0, stream>>>(
                            desc, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                            plan.sorted_slot, plan.sorted_tok,
                            N_out, layer.hidden_dim, gu_blk, gu_nblk,
                            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, gu_out_dim, col_off, has_sc0 ? 1 : 0);
                    } else {
                        fitq_moe_dedup_gate_up_kernel<false><<<grid, 64, 0, stream>>>(
                            desc, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                            plan.sorted_slot, plan.sorted_tok,
                            N_out, layer.hidden_dim, gu_blk, gu_nblk,
                            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, gu_out_dim, col_off, 0);
                    }
                }
            };
            if (layer.fused_gate_up) launch_dedup_gu(layer.d_gate_up, gu_out_dim, 0u, gu_cm_mask);
            else { launch_dedup_gu(layer.d_gate, layer.inter_dim, 0u, gate_cm_mask); launch_dedup_gu(layer.d_up, layer.inter_dim, layer.inter_dim, up_cm_mask); }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_dedup_gate_up_kernel", err)) return false;
        }
    } else {
        std::vector<int32_t> h_ids(slots);
        if (!cuda_check(cudaMemcpyAsync(h_ids.data(), d_expert_ids, slots * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream), "copy expert ids", err) ||
            !cuda_check(cudaStreamSynchronize(stream), "sync expert ids", err)) {
            return false;
        }
        for (uint32_t s = 0; s < slots; ++s) {
            const uint32_t m = s / top_k;
            const int32_t eid = h_ids[s];
            if (eid < 0 || static_cast<uint32_t>(eid) >= layer.n_experts) continue;
            const float* xm = d_x_in + static_cast<size_t>(m) * layer.hidden_dim;
            float* ym = d_mid_buf + static_cast<size_t>(s) * gu_out_dim;
            if (layer.fused_gate_up) {
                if (!fitq_linear_forward_f32(layer.h_gate_up[eid], ws, xm, ym, 1u, false, false, stream, err)) return false;
            } else {
                if (!fitq_linear_forward_f32(layer.h_gate[eid], ws, xm, ym, 1u, false, false, stream, err)) return false;
                if (!fitq_linear_forward_f32(layer.h_up[eid], ws, xm, ym + layer.inter_dim, 1u, false, false, stream, err)) return false;
            }
        }
        max_gu_rot_out = 1u;
        any_gu_mask = false;
    }

    // 2. Mid-epilogue + 3. down_proj + 4. weighted reduction
    if (can_fused_mid && can_fused_down) {
        const bool is_interleaved = (!is_relu2 && layer.fused_gate_up && layer.interleaved_gate_up);
        const bool can_reg_mid128 =
            (dn_blk == 128u && all_dn_rot_in_le128 && max_gu_rot_out <= 128u && (layer.inter_dim % 128u) == 0u);
        const bool gu_epilogue_pending = can_fused_gu && (!use_tc_bn128 || use_tc_bn128_f16);
        const FitqDeviceExpertDesc* gu_p = (gu_epilogue_pending && layer.fused_gate_up) ? layer.d_gate_up : nullptr;
        const FitqDeviceExpertDesc* g_p  = (gu_epilogue_pending && !layer.fused_gate_up) ? layer.d_gate : nullptr;
        const FitqDeviceExpertDesc* u_p  = (gu_epilogue_pending && !layer.fused_gate_up) ? layer.d_up : nullptr;
        if (use_tc_bn128_f16) {
            const uint32_t total_warps = slots * (layer.inter_dim >> 7);
            const uint32_t grid_m = (total_warps + 3u) >> 2;
            if (is_relu2) {
                fitq_moe_mid_relu2_unrot128_kernel<true><<<grid_m, 128, 0, stream>>>(
                    gu_p, layer.d_down, d_expert_ids, plan.sorted_slot, layer.n_experts, slots,
                    layer.inter_dim, relu2_clamp, relu2_inv_clamp, d_mid_buf, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
                if (!cuda_check(cudaGetLastError(), "fitq_moe_mid_relu2_unrot128_kernel (f16)", err)) return false;
            } else {
                if (is_interleaved) {
                    fitq_moe_mid_unrot128_kernel<true, true><<<grid_m, 128, 0, stream>>>(
                        gu_p, g_p, u_p, layer.d_down, d_expert_ids, plan.sorted_slot, layer.n_experts, slots,
                        layer.inter_dim, d_mid_buf, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
                } else {
                    fitq_moe_mid_unrot128_kernel<true, false><<<grid_m, 128, 0, stream>>>(
                        gu_p, g_p, u_p, layer.d_down, d_expert_ids, plan.sorted_slot, layer.n_experts, slots,
                        layer.inter_dim, d_mid_buf, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
                }
                if (!cuda_check(cudaGetLastError(), "fitq_moe_mid_unrot128_kernel (f16)", err)) return false;
            }
        } else if (!use_tc_bn128 && can_reg_mid128) {
            const uint32_t total_warps = slots * (layer.inter_dim >> 7);
            // Small decode batches use 2 warps/CTA (64 threads -> up to 32 warps/SM on sm_86 without hitting CTA/SM cap).
            const uint32_t blk_m = (total_warps <= 256u) ? 64u : 128u;
            const uint32_t grid_m = (blk_m == 64u) ? ((total_warps + 1u) >> 1) : ((total_warps + 3u) >> 2);
            if (is_relu2) {
                fitq_moe_mid_relu2_unrot128_kernel<false><<<grid_m, blk_m, 0, stream>>>(
                    gu_p, layer.d_down, d_expert_ids, tc_sorted_mid ? plan.sorted_slot : nullptr,
                    layer.n_experts, slots, layer.inter_dim, relu2_clamp, relu2_inv_clamp,
                    d_mid_buf, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
                if (!cuda_check(cudaGetLastError(), "fitq_moe_mid_relu2_unrot128_kernel (f32)", err)) return false;
            } else {
                if (is_interleaved) {
                    fitq_moe_mid_unrot128_kernel<false, true><<<grid_m, blk_m, 0, stream>>>(
                        gu_p, g_p, u_p, layer.d_down, d_expert_ids, tc_sorted_mid ? plan.sorted_slot : nullptr,
                        layer.n_experts, slots, layer.inter_dim, d_mid_buf, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
                } else {
                    fitq_moe_mid_unrot128_kernel<false, false><<<grid_m, blk_m, 0, stream>>>(
                        gu_p, g_p, u_p, layer.d_down, d_expert_ids, tc_sorted_mid ? plan.sorted_slot : nullptr,
                        layer.n_experts, slots, layer.inter_dim, d_mid_buf, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
                }
                if (!cuda_check(cudaGetLastError(), "fitq_moe_mid_unrot128_kernel (f32)", err)) return false;
            }
        } else {
            const size_t smem_b =
                static_cast<size_t>(is_relu2 ? layer.inter_dim : ((is_interleaved ? 3u : 2u) * layer.inter_dim)) *
                sizeof(float);
            fitq_moe_mid_epilogue_kernel<<<slots, 256, smem_b, stream>>>(
                gu_p, g_p, u_p,
                layer.d_down,
                d_expert_ids, tc_sorted_mid ? plan.sorted_slot : nullptr,
                layer.n_experts, slots, layer.inter_dim, dn_blk, dn_nblk,
                is_interleaved ? 1 : 0, is_relu2 ? 1 : 0, relu2_clamp, relu2_inv_clamp,
                d_mid_buf, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_mid_epilogue_kernel", err)) return false;
        }

        if (use_tc_bn128_f16) {
            const int bucketed = use_cm_bucket ? 1 : 0;
            if (bucketed && !dn_same_cm_as_gu) {
                fitq_moe_bucket_work_kernel<<<1, 256, 0, stream>>>(
                    layer.d_down, layer.n_experts, 64u, plan.exp_off,
                    plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt);
            }
            auto* slot_out_h = reinterpret_cast<__half*>(d_mid_buf);
            if (!launch_4w_k128_mask<false, 3>(ws, dn_cm_mask, dn_cm_cnt, max_work, bucketed, stream, layer.d_down,
                plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                plan.sorted_slot, plan.sorted_tok, nullptr, layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                ws.d_x_q, ws.d_x_scale, ws.d_x_sum, slot_out_h, layer.hidden_dim, 0u, err)) {
                return false;
            }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_tc_prefill_4w_k128_kernel (down f16)", err)) return false;

            if (bo_ready_event != nullptr) {
                if (!cuda_check(cudaStreamWaitEvent(stream, bo_ready_event, 0), "wait bo_ready_event", err)) return false;
            }
            const uint32_t total_blks = M * (layer.hidden_dim >> 7);
            fitq_moe_unrot128_reduce_f16_kernel<<<(total_blks + 3u) >> 2, 128, 0, stream>>>(
                layer.d_down, d_expert_ids, d_expert_weights, slot_out_h,
                fuse_shared_in_reduce ? d_shared : nullptr,
                fuse_shared_in_reduce ? d_sg : nullptr,
                layer.n_experts, M, top_k, layer.hidden_dim, accumulate ? 1 : 0, d_y_out);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_unrot128_reduce_f16_kernel", err)) return false;
            return true;
        }

        if (use_tc_bn128) {
            const int bucketed = use_cm_bucket ? 1 : 0;
            if (bucketed && !dn_same_cm_as_gu) {
                fitq_moe_bucket_work_kernel<<<1, 256, 0, stream>>>(
                    layer.d_down, layer.n_experts, 64u, plan.exp_off,
                    plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt);
            }
            if (bo_ready_event != nullptr) {
                if (!cuda_check(cudaStreamWaitEvent(stream, bo_ready_event, 0), "wait bo_ready_event", err)) return false;
            }
            if (!accumulate) {
                if (!cuda_check(cudaMemsetAsync(d_y_out, 0, static_cast<size_t>(M) * layer.hidden_dim * sizeof(float), stream),
                                "zero d_y_out (bn128)", err)) {
                    return false;
                }
            }
            if (!launch_4w_k128_mask<false, 1>(ws, dn_cm_mask, dn_cm_cnt, max_work, bucketed, stream, layer.d_down,
                plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                plan.sorted_slot, plan.sorted_tok, d_expert_weights, layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_y_out, layer.hidden_dim, 0u, err)) {
                return false;
            }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_tc_prefill_4w_k128_kernel (down)", err)) return false;
            return true;
        }

        if (use_tc_prefill) {
            const dim3 dgrid(max_work, (layer.hidden_dim + 31u) / 32u);
            if (all_dn_v4) {
                fitq_moe_tc_prefill_bm64_kernel<false, true><<<dgrid, 128, 0, stream>>>(
                    layer.d_down, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                    plan.sorted_slot, plan.sorted_tok,
                    layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                    ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_out, layer.hidden_dim, 0u);
            } else {
                fitq_moe_tc_prefill_bm64_kernel<false, false><<<dgrid, 128, 0, stream>>>(
                    layer.d_down, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                    plan.sorted_slot, plan.sorted_tok,
                    layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                    ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_out, layer.hidden_dim, 0u);
            }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_tc_prefill_kernel (down)", err)) return false;

            if (bo_ready_event != nullptr) {
                if (!cuda_check(cudaStreamWaitEvent(stream, bo_ready_event, 0), "wait bo_ready_event", err)) return false;
            }
            const uint32_t total_blks = M * (layer.hidden_dim >> 7);
            fitq_moe_unrot128_reduce_kernel<<<(total_blks + 3u) >> 2, 128, 0, stream>>>(
                layer.d_down, d_expert_ids, d_expert_weights, ws.d_moe_out,
                layer.n_experts, M, top_k, layer.hidden_dim, accumulate ? 1 : 0, d_y_out);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_unrot128_reduce_kernel", err)) return false;
            return true;
        }

        const bool has_sc0_dn = can_sc0_decode_dn && ((dn_cm_mask & 0x0Fu) != 0u);
        const bool need_gen_dn = !has_sc0_dn || ((dn_cm_mask & 0x10u) != 0u);
        int m1_split2_mode = 0;
        if (M == 1u) {
            if (has_sc0_dn) {
                const uint32_t k_splits = (layer.inter_dim >= 512u) ? 2u : 1u;
                if (k_splits == 2u) {
                    m1_split2_mode = need_gen_dn ? 1 : 2;
                }
                const dim3 dgrid(layer.hidden_dim >> 7, top_k, k_splits);
                fitq_moe_m1_down_sc0_kernel<<<dgrid, 256, 0, stream>>>(
                    layer.d_down, d_expert_ids, d_expert_weights, layer.n_experts, top_k,
                    layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                    ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_out);
            }
            if (need_gen_dn) {
                const dim3 dgrid(top_k, layer.hidden_dim / 128u);
                if (all_dn_v4) {
                    fitq_moe_m1_down_epilogue_kernel<true><<<dgrid, 256, 0, stream>>>(
                        layer.d_down, d_expert_ids, d_expert_weights, layer.n_experts, top_k,
                        layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_out, has_sc0_dn ? 1 : 0);
                } else {
                    fitq_moe_m1_down_epilogue_kernel<false><<<dgrid, 256, 0, stream>>>(
                        layer.d_down, d_expert_ids, d_expert_weights, layer.n_experts, top_k,
                        layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_out, 0);
                }
            }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_m1_down_epilogue_kernel", err)) return false;
        } else {
            if (has_sc0_dn) {
                const dim3 dgrid(layer.hidden_dim >> 7, max_work);
                fitq_moe_dedup_down_sc0_kernel<<<dgrid, 256, 0, stream>>>(
                    layer.d_down, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                    plan.sorted_slot, plan.sorted_tok, d_expert_weights,
                    layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                    ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_out);
            }
            if (need_gen_dn) {
                const dim3 dgrid(max_work, layer.hidden_dim / 128u);
                if (all_dn_v4) {
                    fitq_moe_dedup_down_epilogue_kernel<true><<<dgrid, 256, 0, stream>>>(
                        layer.d_down, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                        plan.sorted_slot, plan.sorted_tok, d_expert_weights,
                        layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_out, has_sc0_dn ? 1 : 0);
                } else {
                    fitq_moe_dedup_down_epilogue_kernel<false><<<dgrid, 256, 0, stream>>>(
                        layer.d_down, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                        plan.sorted_slot, plan.sorted_tok, d_expert_weights,
                        layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_out, 0);
                }
            }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_dedup_down_epilogue_kernel", err)) return false;
        }
        if (bo_ready_event != nullptr) {
            if (!cuda_check(cudaStreamWaitEvent(stream, bo_ready_event, 0), "wait bo_ready_event", err)) return false;
        }
        const uint32_t n4 = layer.hidden_dim >> 2;
        const dim3 rgrid((n4 + 31u) >> 5, M);
        fitq_moe_det_reduce_f32_kernel<<<rgrid, 32, 0, stream>>>(
            layer.d_down, d_expert_ids, ws.d_moe_out,
            fuse_shared_in_reduce ? d_shared : nullptr,
            fuse_shared_in_reduce ? d_sg : nullptr,
            layer.n_experts, M, top_k, layer.hidden_dim,
            m1_split2_mode, accumulate ? 1 : 0, d_y_out);
        if (!cuda_check(cudaGetLastError(), "fitq_moe_det_reduce_f32_kernel", err)) return false;
        return true;
    }

    // Generic fallback path (rot_in == 1, rot_out > 128, inter_dim > 4096, hidden_dim % 128 != 0).
    if (!ws.ensure_moe_tmp(M, top_k, layer.inter_dim, layer.hidden_dim, err)) return false;
    if (can_fused_gu && (max_gu_rot_out > 1u || any_gu_mask)) {
        const uint32_t tile_w = std::max<uint32_t>(max_gu_rot_out, 16u);
        const uint32_t blk = std::min<uint32_t>(256u, std::max<uint32_t>(32u, tile_w >> 1));
        const size_t smem_b = static_cast<size_t>(tile_w) * sizeof(float);
        if (layer.fused_gate_up) {
            const dim3 ugrid(slots, gu_out_dim / tile_w);
            fitq_moe_unrotate_slots_kernel<<<ugrid, blk, smem_b, stream>>>(
                layer.d_gate_up, d_expert_ids, layer.n_experts, slots,
                gu_out_dim, gu_out_dim, 0u, tile_w, d_mid_buf);
        } else {
            const dim3 ugrid(slots, layer.inter_dim / tile_w);
            fitq_moe_unrotate_slots_kernel<<<ugrid, blk, smem_b, stream>>>(
                layer.d_gate, d_expert_ids, layer.n_experts, slots,
                layer.inter_dim, 2u * layer.inter_dim, 0u, tile_w, d_mid_buf);
            fitq_moe_unrotate_slots_kernel<<<ugrid, blk, smem_b, stream>>>(
                layer.d_up, d_expert_ids, layer.n_experts, slots,
                layer.inter_dim, 2u * layer.inter_dim, layer.inter_dim, tile_w, d_mid_buf);
        }
        if (!cuda_check(cudaGetLastError(), "fitq_moe_unrotate_slots_kernel (gu)", err)) return false;
    }

    {
        const size_t total = static_cast<size_t>(slots) * layer.inter_dim;
        if (is_relu2) {
            fitq_moe_relu2_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256, 0, stream>>>(
                d_mid_buf, ws.d_moe_act, slots, layer.inter_dim, relu2_clamp, relu2_inv_clamp);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_relu2_kernel", err)) return false;
        } else {
            fitq_moe_swiglu_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256, 0, stream>>>(
                d_mid_buf, ws.d_moe_act, slots, layer.inter_dim,
                (layer.fused_gate_up && layer.interleaved_gate_up) ? 1 : 0);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_swiglu_kernel", err)) return false;
        }
    }

    if (layer.d_down != nullptr && !all_dn_rot_in_gt1 && max_dn_rot_out <= 1u && !any_dn_mask) {
        const uint32_t nt = layer.hidden_dim >> 4;
        const dim3 dgrid(slots, (nt + 1u) >> 1);
        fitq_moe_fallback_down_kernel<<<dgrid, 64, 0, stream>>>(
            layer.d_down, d_expert_ids, layer.n_experts, slots, layer.hidden_dim, layer.inter_dim,
            dn_blk, dn_nblk, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_act, ws.d_moe_out);
        if (!cuda_check(cudaGetLastError(), "fitq_moe_fallback_down_kernel", err)) return false;
    } else {
        std::vector<int32_t> h_ids(slots);
        if (!cuda_check(cudaMemcpyAsync(h_ids.data(), d_expert_ids, slots * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream), "copy down ids", err) ||
            !cuda_check(cudaStreamSynchronize(stream), "sync down ids", err)) {
            return false;
        }
        for (uint32_t s = 0; s < slots; ++s) {
            const int32_t eid = h_ids[s];
            if (eid < 0 || static_cast<uint32_t>(eid) >= layer.n_experts) continue;
            if (!fitq_linear_forward_f32(
                    layer.h_down[eid], ws,
                    ws.d_moe_act + static_cast<size_t>(s) * layer.inter_dim,
                    ws.d_moe_out + static_cast<size_t>(s) * layer.hidden_dim,
                    1u, false, false, stream, err)) {
                return false;
            }
        }
    }

    {
        if (bo_ready_event != nullptr) {
            if (!cuda_check(cudaStreamWaitEvent(stream, bo_ready_event, 0), "wait bo_ready_event", err)) return false;
        }
        const size_t total = static_cast<size_t>(M) * layer.hidden_dim;
        fitq_moe_weighted_reduce_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256, 0, stream>>>(
            ws.d_moe_out, d_expert_weights, M, top_k, layer.hidden_dim, accumulate ? 1 : 0, d_y_out);
        if (!cuda_check(cudaGetLastError(), "fitq_moe_weighted_reduce_kernel", err)) return false;
    }
    return true;
}

}  // namespace

bool fitq_moe_forward_f32(
    const FitqMoeLayerDevice& layer,
    FitqWorkspace& ws,
    const float* d_x_in,
    const int32_t* d_expert_ids,
    const float* d_expert_weights,
    float* d_y_out,
    uint32_t M,
    uint32_t top_k,
    bool accumulate,
    cudaStream_t stream,
    std::string& err,
    const float* d_shared,
    const float* d_sg,
    cudaEvent_t bo_ready_event) {
    if (M == 0 || top_k == 0) return true;
    if (layer.n_experts == 0 || layer.hidden_dim == 0 || layer.inter_dim == 0 ||
        d_x_in == nullptr || d_expert_ids == nullptr || d_expert_weights == nullptr || d_y_out == nullptr) {
        err = "fitq_moe_forward_f32: invalid layer or null buffer";
        return false;
    }
    const bool is_relu2 = (layer.activation == FitqMoeActivation::Relu2);
    if (is_relu2 && !layer.fused_gate_up) {
        err = "fitq_moe_forward_f32: Relu2 activation requires fused_gate_up=true";
        return false;
    }
    const size_t gu_out_dim = is_relu2 ? static_cast<size_t>(layer.inter_dim) : (2u * static_cast<size_t>(layer.inter_dim));
    // Keep default chunk scratch within ~192 MiB (preserving 2048/4096 for smaller inter_dim while preventing
    // large inter_dim x top_k prefill scratch spikes on tight-VRAM GPUs).
    const size_t bytes_per_tok = static_cast<size_t>(top_k) *
        (std::max<size_t>(gu_out_dim, layer.hidden_dim) * 2u + layer.inter_dim);
    uint32_t max_chunk = 2048u;
    if (bytes_per_tok > 0u) {
        const size_t budget_toks = (192ull << 20) / bytes_per_tok;
        if (budget_toks < max_chunk) {
            max_chunk = std::max<uint32_t>(256u, static_cast<uint32_t>(budget_toks & ~63ull));
        }
    }
    // Prefer 4096-token chunks when workspace already holds it or free VRAM fits the staging buffer
    // (avoiding synchronous cudaMemGetInfo after layer 0).
    if (M > 2048u && max_chunk == 2048u) {
        const size_t need_4k_elems = static_cast<size_t>(4096u) * top_k *
                                     std::max<size_t>(gu_out_dim >> 1, layer.hidden_dim >> 1);
        if (ws.moe_mid_cap() >= need_4k_elems || ws.moe_out_cap() >= need_4k_elems) {
            max_chunk = 4096u;
        } else {
            const size_t need_4k_bytes = need_4k_elems * sizeof(float);
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > need_4k_bytes + (192ull << 20)) {
                max_chunk = 4096u;
            } else {
                (void)cudaGetLastError();
            }
        }
    }
    for (uint32_t m0 = 0; m0 < M; m0 += max_chunk) {
        const uint32_t mc = std::min<uint32_t>(max_chunk, M - m0);
        if (!fitq_moe_forward_chunk_f32(
                layer, ws,
                d_x_in + static_cast<size_t>(m0) * layer.hidden_dim,
                d_expert_ids + static_cast<size_t>(m0) * top_k,
                d_expert_weights + static_cast<size_t>(m0) * top_k,
                d_y_out + static_cast<size_t>(m0) * layer.hidden_dim,
                mc, top_k, accumulate, stream, err,
                (d_shared != nullptr) ? (d_shared + static_cast<size_t>(m0) * layer.hidden_dim) : nullptr,
                (d_sg != nullptr) ? (d_sg + m0) : nullptr,
                (m0 == 0u) ? bo_ready_event : nullptr)) {
            return false;
        }
    }
    return true;
}

bool fitq_init_gated_shared_f32(
    const float* d_shared,
    const float* d_sg,
    float* d_bo,
    uint32_t M,
    uint32_t N,
    cudaStream_t stream,
    std::string& err,
    bool accumulate) {
    if (M == 0 || N == 0) return true;
    const uint32_t n4 = (N + 3u) >> 2;
    const dim3 grid((n4 + 255u) >> 8, M);
    fitq_init_gated_shared_f32_kernel<<<grid, 256, 0, stream>>>(
        d_shared, d_sg, d_bo, M, N, accumulate ? 1 : 0);
    return cuda_check(cudaGetLastError(), "fitq_init_gated_shared_f32_kernel", err);
}

}  // namespace strata::kernels::fitq
