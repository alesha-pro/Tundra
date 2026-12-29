// SPDX-License-Identifier: MIT
// src/kernels/cuda/fitq/fitq_moe_cuda.cu - High-throughput model-agnostic FITQ CUDA grouped MoE engine.
//
// Features:
//   - Lane-invariant PrecomputedV4Lane decoding covering all fq2p5..fq6 + deprecated v1 t3p5..t6 (0 spills on sm_86).
//   - Dedicated V4-only fast path (zero generic fallback bloat in inner loop -> <= 64 regs, max SM occupancy)
//     plus general path supporting all 15 FITQ 2.0 codes, plain8, and all 7 deprecated FITQ 1.0 codes.
//   - 4-stage cp.async ring pipelining for decode (M=1 direct; M=2..16 deduplicated via shared-memory parallel planner).
//   - 2x2 warp-tiled (BN=32, BM=64) Ampere INT8 Tensor Core (mma.sync.aligned.m16n8k32) grouped prefill with
//     cooperative weight decoding, 16-byte uint4 activation loads, and double-buffered smem (1 barrier per 32 cols).
#include "strata/kernels/fitq_cuda.hpp"
#include "fitq_dev_codes.cuh"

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
__device__ __forceinline__ void warp_fwht128_r4(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane, uint32_t rot) {
    if (rot <= 1u) return;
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
    const float inv_s = rsqrtf(static_cast<float>(rot));
    v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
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
    uint32_t y_col_offset) {
    __shared__ uint32_t smem_tiles[2][4][48];

    const uint32_t slot = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nt = N >> 4;
    const uint32_t ti = blockIdx.y * 2u + warp;
    if (slot >= top_k || ti >= nt) return;

    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const uint32_t lane = threadIdx.x & 31u;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);
    const FitqDeviceExpertDesc& ex = experts[eid];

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
    uint32_t y_col_offset) {
    __shared__ uint32_t smem_tiles[2][4][48];

    const int32_t wi = static_cast<int32_t>(blockIdx.x);
    if (wi >= *d_n_work) return;

    const uint32_t nt = N >> 4;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t ti = blockIdx.y * 2u + warp;
    if (ti >= nt) return;

    const uint32_t kt = K >> 4;
    const uint32_t lane = threadIdx.x & 31u;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);
    const uint32_t tiles_per_blk = a8_blk >> 4;

    const int32_t eid = d_work_eid[wi];
    const int32_t off = d_work_off[wi];
    const int32_t cnt = d_work_cnt[wi];
    const FitqDeviceExpertDesc& ex = experts[eid];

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

    const float* row_in = mid_in + static_cast<size_t>(slot) * static_cast<size_t>(2u * inter_dim);
    // Register-only 1-warp-per-128-block FWHT fast path eliminates 7 shared-memory barriers on gate_up unrotation!
    if (gu_experts != nullptr && gu_experts[eid].rot_out == 128u && ((2u * inter_dim) % 128u) == 0u) {
        const FitqDeviceExpertDesc& gu = gu_experts[eid];
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t n_gu_blks = (2u * inter_dim) >> 7;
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
            smem[base + 0u] = v0; smem[base + 1u] = v1; smem[base + 2u] = v2; smem[base + 3u] = v3;
        }
        __syncthreads();
    } else {
        for (uint32_t i = threadIdx.x; i < 2u * inter_dim; i += blockDim.x) smem[i] = row_in[i];
        __syncthreads();

        if (gu_experts != nullptr) {
            const FitqDeviceExpertDesc& gu = gu_experts[eid];
            if (gu.rot_out > 1u) smem_fwht_range(smem, 2u * inter_dim, gu.rot_out, gu.d_sign_out, 0u, false);
        } else {
            const FitqDeviceExpertDesc& ge = gate_experts[eid];
            const FitqDeviceExpertDesc& ue = up_experts[eid];
            if (ge.rot_out > 1u) smem_fwht_range(smem, inter_dim, ge.rot_out, ge.d_sign_out, 0u, false);
            if (ue.rot_out > 1u) smem_fwht_range(smem + inter_dim, inter_dim, ue.rot_out, ue.d_sign_out, 0u, false);
        }
    }

    const FitqDeviceExpertDesc& dn = down_experts[eid];
    const uint32_t dn_rot = dn.rot_in;
    const uint32_t* dn_signs = dn.d_sign_in;
    if (interleaved) {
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

// ---- Decode M == 1 Direct down_proj + in-CTA register FWHT + weighted atomicAdd ----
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
    float* __restrict__ y_out) {
    __shared__ uint32_t smem_tiles[8][4][48];
    __shared__ float s_out[128];

    const uint32_t slot = blockIdx.x;
    const uint32_t col0 = blockIdx.y * 128u;
    if (slot >= top_k || col0 >= hidden_dim) return;
    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ti = blockIdx.y * 8u + warp;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t local_row = (warp << 4) + static_cast<uint32_t>(row_in_tile);
    const uint32_t row = col0 + local_row;

    const FitqDeviceExpertDesc& ex = down_experts[eid];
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
        float* dst = y_out + col0 + l4;
        atomicAdd(dst + 0u, wt * v0);
        atomicAdd(dst + 1u, wt * v1);
        atomicAdd(dst + 2u, wt * v2);
        atomicAdd(dst + 3u, wt * v3);
    }
}

// ---- Decode M = 2..16 Deduplicated down_proj (V4_ONLY -> <= 72 regs, 0 spills!) ----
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
    float* __restrict__ y_out) {
    __shared__ uint32_t smem_tiles[8][4][48];
    __shared__ float s_out[4][128];

    const int32_t wi = static_cast<int32_t>(blockIdx.x);
    if (wi >= *d_n_work) return;

    const uint32_t col0 = blockIdx.y * 128u;
    if (col0 >= hidden_dim) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ti = blockIdx.y * 8u + warp;
    const uint32_t kt = inter_dim >> 4;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t local_row = (warp << 4) + static_cast<uint32_t>(row_in_tile);
    const uint32_t row = col0 + local_row;
    const uint32_t tiles_per_blk = a8_blk >> 4;

    const int32_t eid = d_work_eid[wi];
    const int32_t off = d_work_off[wi];
    const int32_t cnt = d_work_cnt[wi];
    const FitqDeviceExpertDesc& ex = down_experts[eid];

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
            const uint32_t tok = static_cast<uint32_t>(d_sorted_tok[pos]);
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
            float* dst = y_out + static_cast<size_t>(tok) * hidden_dim + col0 + l4;
            atomicAdd(dst + 0u, wt * v0);
            atomicAdd(dst + 1u, wt * v1);
            atomicAdd(dst + 2u, wt * v2);
            atomicAdd(dst + 3u, wt * v3);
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

// 2x4 warp-tiled grouped INT8 Tensor Core kernel for large prefill chunks (BM=128, BN=32, 64-col super-step):
//   - 8 warps (256 threads, 2 CTAs/SM) = (wy in {0,1} -> 32 output rows) x (wx in {0,1,2,3} -> 128 tokens).
//   - Cuts trellis decode ALU by 2x, barriers by 2x, and weight reads by 2x at M=4096 (1 pass over weights!)
//   - Contiguous sorted layout for mid & act eliminates all random slot scatter in mid_epilogue and down_proj!
// Grid: (max_tiles, ceil(N / 32)), Block: 256 (8 warps).
template <bool SHARED_IN, bool V4_ONLY>
__global__ void __launch_bounds__(256, 2)
fitq_moe_tc_prefill_bm128_kernel(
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
    __shared__ alignas(16) int8_t   smem_x[2][128][80];         // 20480 B (16B-aligned rows for uint4)
    __shared__ alignas(16) uint32_t smem_w[8][2][48];           //  3072 B (1 tile/warp x 2 cp.async stages)
    __shared__ alignas(16) uint32_t smem_a[2][2][4][32][2];     //  4096 B [stage][wy][tile0..3][lane][lo/hi]
    __shared__ uint32_t smem_in_idx[128];
    __shared__ uint32_t smem_out_idx[128];
    __shared__ float    smem_sc[2][128];
    __shared__ float    smem_sum_a[128];

    const int32_t wi = static_cast<int32_t>(blockIdx.x);
    if (wi >= *d_n_work) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wy = warp >> 2;   // 0..1 (output tile)
    const uint32_t wx = warp & 3u;   // 0..3 (token quarter 0..31..96..127 & FITQ tile 0..3 in 64-col super-step)
    const uint32_t nt = N >> 4;
    const uint32_t ti = blockIdx.y * 2u + wy;
    const int32_t off = d_work_off[wi];
    const int32_t m_cnt = d_work_cnt[wi];
    const int32_t eid = d_work_eid[wi];

    if (threadIdx.x < 128u) {
        const int32_t m = static_cast<int32_t>(threadIdx.x);
        const int32_t clamped = (m < m_cnt) ? m : 0;
        const uint32_t pos = static_cast<uint32_t>(off + clamped);
        if constexpr (SHARED_IN) {
            smem_in_idx[m] = static_cast<uint32_t>(d_sorted_tok[pos]);
            smem_out_idx[m] = pos;  // contiguous sorted output for mid_epilogue & down_proj!
        } else {
            smem_in_idx[m] = pos;   // contiguous sorted input from mid_epilogue!
            smem_out_idx[m] = static_cast<uint32_t>(d_sorted_slot[pos]);
        }
        smem_sum_a[m] = 0.0f;
    }
    __syncthreads();

    const FitqDeviceExpertDesc& ex = experts[eid];
    const uint32_t kt = K >> 4;
    const uint32_t total_super = K >> 6;
    const uint32_t super_per_blk = a8_blk >> 6;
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

    const uint32_t lx_m = threadIdx.x >> 1;          // 0..127
    const uint32_t lx_k = (threadIdx.x & 1u) << 5;   // 0 or 32

    if (use_v4 && ti < nt) {
        const uint32_t* s0 = row_tiles + static_cast<size_t>(wx) * static_cast<size_t>(ww);
        if (lane < n_vec4) cp_async_16(smem_w[warp][0] + lane * 4u, s0 + lane * 4u);
        cp_async_commit();
    }

    const uint32_t m_off_warp = wx * 32u;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint32_t bs = b & 1u;
        if (threadIdx.x < 128u) {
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
        const uint32_t s0_blk = b * super_per_blk;
        for (uint32_t s = 0; s < super_per_blk; ++s) {
            const uint32_t gs = s0_blk + s;
            const uint32_t cur = gs & 1u;
            const uint32_t nxt = cur ^ 1u;
            const uint32_t k0 = gs << 6;

            if (static_cast<int32_t>(lx_m) < m_cnt) {
                const uint32_t idx = smem_in_idx[lx_m];
                const int8_t* gp = x_q + static_cast<size_t>(idx) * K + k0 + lx_k;
                *reinterpret_cast<uint4*>(&smem_x[cur][lx_m][lx_k + 0u])  = *reinterpret_cast<const uint4*>(gp + 0u);
                *reinterpret_cast<uint4*>(&smem_x[cur][lx_m][lx_k + 16u]) = *reinterpret_cast<const uint4*>(gp + 16u);
            } else {
                *reinterpret_cast<uint4*>(&smem_x[cur][lx_m][lx_k + 0u])  = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem_x[cur][lx_m][lx_k + 16u]) = make_uint4(0u, 0u, 0u, 0u);
            }

            if (ti < nt) {
                uint32_t alo = 0u, ahi = 0u;
                if (use_v4) {
                    if (gs + 1u < total_super) {
                        const uint32_t* ns = row_tiles + static_cast<size_t>(((gs + 1u) << 2) + wx) * static_cast<size_t>(ww);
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
                        const uint32_t* src = row_tiles + static_cast<size_t>((gs << 2) + wx) * static_cast<size_t>(ww);
                        dev::load_tile_smem(src, smem_w[warp][0], hc.w_words, lane);
                        dev::decode_half_row_hoisted(hc, smem_w[warp][0], row_in_tile, half, q0, q1);
                    }
                    pack_tile_to_mma_a(q0 ^ xor_m, q1 ^ xor_m, lane, alo, ahi);
                }
                smem_a[cur][wy][wx][lane][0] = alo;
                smem_a[cur][wy][wx][lane][1] = ahi;
            }
            __syncthreads();

            if (ti < nt) {
                {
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
                {
                    const uint32_t a0 = smem_a[cur][wy][2][lane][0];
                    const uint32_t a1 = smem_a[cur][wy][2][lane][1];
                    const uint32_t a2 = smem_a[cur][wy][3][lane][0];
                    const uint32_t a3 = smem_a[cur][wy][3][lane][1];
                    #pragma unroll
                    for (int ng = 0; ng < 4; ++ng) {
                        const uint32_t bm = m_off_warp + static_cast<uint32_t>(ng * 8) + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_x[cur][bm][32u + (t << 2)]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_x[cur][bm][48u + (t << 2)]);
                        mma_m16n8k32_s8(c[ng][0], c[ng][1], c[ng][2], c[ng][3], a0, a1, a2, a3, b0, b1);
                    }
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
                const size_t base0 = static_cast<size_t>(smem_out_idx[m0]) * y_stride + y_col_offset;
                y_out[base0 + r0] = sr0 * (acc[ng][0] - eff_centre * sa0);
                y_out[base0 + r1] = sr1 * (acc[ng][2] - eff_centre * sa0);
            }
            if (m1 < m_cnt) {
                const float sa1 = smem_sum_a[m1];
                const size_t base1 = static_cast<size_t>(smem_out_idx[m1]) * y_stride + y_col_offset;
                y_out[base1 + r0] = sr0 * (acc[ng][1] - eff_centre * sa1);
                y_out[base1 + r1] = sr1 * (acc[ng][3] - eff_centre * sa1);
            }
        }
    }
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
    if (rot_out <= 1u || rot_out > tile_w) return;

    float* row = buf + static_cast<size_t>(slot) * static_cast<size_t>(stride) + col_offset + col0;
    for (uint32_t i = threadIdx.x; i < tile_w; i += blockDim.x) smem[i] = row[i];
    __syncthreads();

    smem_fwht_range(smem, tile_w, rot_out, ex.d_sign_out, col0, false);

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

__global__ void __launch_bounds__(256, 2)
fitq_init_gated_shared_f32_kernel(
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    float* __restrict__ bo,
    uint32_t M,
    uint32_t N,
    int accumulate) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t m = static_cast<uint32_t>(idx / N);
    const float g = (sg != nullptr) ? (1.0f / (1.0f + expf(-sg[m]))) : 1.0f;
    const float val = shared[idx] * g;
    if (accumulate) bo[idx] += val;
    else bo[idx] = val;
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
    std::string& err) {
    const uint32_t slots = M * top_k;
    const uint32_t gu_blk = static_cast<uint32_t>(
        strata::quant::fitq::effective_a8_block_size(layer.hidden_dim, layer.a8_block_size));
    const uint32_t dn_blk = static_cast<uint32_t>(
        strata::quant::fitq::effective_a8_block_size(layer.inter_dim, layer.a8_block_size));
    const uint32_t gu_nblk = layer.hidden_dim / gu_blk;
    const uint32_t dn_nblk = layer.inter_dim / dn_blk;

    uint32_t max_gu_rot_out = 1u;
    bool all_gu_v4 = true;
    if (layer.fused_gate_up) {
        all_gu_v4 = !layer.h_gate_up.empty();
        for (const auto& m : layer.h_gate_up) {
            if (m.rot_out > max_gu_rot_out) max_gu_rot_out = m.rot_out;
            if (!dev::is_precomputed_v4_code(static_cast<uint8_t>(m.code))) all_gu_v4 = false;
        }
    } else {
        all_gu_v4 = !layer.h_gate.empty() && !layer.h_up.empty();
        for (const auto& m : layer.h_gate) {
            if (m.rot_out > max_gu_rot_out) max_gu_rot_out = m.rot_out;
            if (!dev::is_precomputed_v4_code(static_cast<uint8_t>(m.code))) all_gu_v4 = false;
        }
        for (const auto& m : layer.h_up) {
            if (m.rot_out > max_gu_rot_out) max_gu_rot_out = m.rot_out;
            if (!dev::is_precomputed_v4_code(static_cast<uint8_t>(m.code))) all_gu_v4 = false;
        }
    }

    uint32_t max_dn_rot_out = 1u;
    bool all_dn_rot_in_gt1 = !layer.h_down.empty();
    bool all_dn_v4 = !layer.h_down.empty();
    for (const auto& m : layer.h_down) {
        if (m.rot_out > max_dn_rot_out) max_dn_rot_out = m.rot_out;
        if (m.rot_in <= 1u) all_dn_rot_in_gt1 = false;
        if (!dev::is_precomputed_v4_code(static_cast<uint8_t>(m.code))) all_dn_v4 = false;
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
         ((layer.fused_gate_up ? (2u * layer.inter_dim) : layer.inter_dim) % 32u) == 0u);

    // Alias d_moe_mid onto d_moe_out during TC prefill (when H >= 2*I) to cut scratch VRAM by 33%.
    const bool alias_mid_to_out = (use_tc_prefill && can_fused_down && layer.hidden_dim >= 2u * layer.inter_dim);
    if (alias_mid_to_out) {
        if (!ws.ensure_moe_tmp(M, top_k, 0u, layer.hidden_dim, err)) return false;
    } else {
        const bool need_d_moe_out = (!can_fused_down || use_tc_prefill);
        if (!ws.ensure_moe_tmp(M, top_k, layer.inter_dim, need_d_moe_out ? layer.hidden_dim : 0u, err)) return false;
    }
    float* d_mid_buf = alias_mid_to_out ? ws.d_moe_out : ws.d_moe_mid;

    if (!ws.ensure_act(std::max<size_t>(M, slots), std::max<size_t>(layer.hidden_dim, layer.inter_dim),
                       std::min<size_t>(gu_blk, dn_blk), err)) {
        return false;
    }

    // Use 2x4 BM=128 64-col super-step when avg tokens/expert >= 96 (e.g. M=4096 -> 128 tok/expert);
    // otherwise use 2x2 BM=64 (optimal for M=512..2048). Both use contiguous sorted mid/act layout!
    const bool use_tc_bm128 =
        (use_tc_prefill && can_fused_mid && can_fused_down &&
         slots >= layer.n_experts * 96u &&
         (layer.hidden_dim % 64u) == 0u && (layer.inter_dim % 64u) == 0u &&
         (gu_blk >= 64u && (gu_blk % 64u) == 0u) && (dn_blk >= 64u && (dn_blk % 64u) == 0u));
    const bool tc_sorted_mid = (use_tc_prefill && can_fused_mid && can_fused_down);

    const bool need_plan = (M > 1u) && (can_fused_gu || can_fused_down);
    FitqMoEPlanView plan{};
    uint32_t max_work = 0u;
    if (need_plan) {
        if (!ws.ensure_moe_plan(layer.n_experts, slots, err)) return false;
        plan = carve_plan(ws.d_moe_plan, layer.n_experts, slots);
        const uint32_t plan_tile_m = use_tc_prefill ? (use_tc_bm128 ? 128u : 64u) : 0u;
        max_work = use_tc_prefill
            ? (layer.n_experts + (slots + plan_tile_m - 1u) / plan_tile_m)
            : std::min<uint32_t>(slots, layer.n_experts);
        if (layer.n_experts <= 512u) {
            fitq_moe_plan_smem_kernel<<<1, 256, 0, stream>>>(
                d_expert_ids, layer.n_experts, slots, top_k, plan_tile_m,
                plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                plan.sorted_slot, plan.sorted_tok);
        } else {
            fitq_moe_plan_global_kernel<<<1, 256, 0, stream>>>(
                d_expert_ids, layer.n_experts, slots, top_k, plan_tile_m,
                plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                plan.sorted_slot, plan.sorted_tok, plan.exp_cnt, plan.exp_off);
        }
        if (!cuda_check(cudaGetLastError(), "fitq_moe_plan_kernel", err)) return false;
    }

    // 1. gate_up projection
    if (can_fused_gu) {
        if (!fitq_rotate_quantize_a8_f32(
                d_x_in, M, layer.hidden_dim, layer.shared_gu_rot_in, layer.d_shared_gu_sign_in,
                layer.a8_block_size, ws.d_x_rot, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, stream, err)) {
            return false;
        }
        if (use_tc_prefill) {
            auto launch_tc_gu = [&](const FitqDeviceExpertDesc* desc, uint32_t N_out, uint32_t col_off) {
                const dim3 grid(max_work, (N_out + 31u) / 32u);
                if (use_tc_bm128) {
                    if (all_gu_v4) {
                        fitq_moe_tc_prefill_bm128_kernel<true, true><<<grid, 256, 0, stream>>>(
                            desc, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                            plan.sorted_slot, plan.sorted_tok,
                            N_out, layer.hidden_dim, gu_blk, gu_nblk,
                            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, 2u * layer.inter_dim, col_off);
                    } else {
                        fitq_moe_tc_prefill_bm128_kernel<true, false><<<grid, 256, 0, stream>>>(
                            desc, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                            plan.sorted_slot, plan.sorted_tok,
                            N_out, layer.hidden_dim, gu_blk, gu_nblk,
                            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, 2u * layer.inter_dim, col_off);
                    }
                } else if (all_gu_v4) {
                    fitq_moe_tc_prefill_bm64_kernel<true, true><<<grid, 128, 0, stream>>>(
                        desc, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                        plan.sorted_slot, plan.sorted_tok,
                        N_out, layer.hidden_dim, gu_blk, gu_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, 2u * layer.inter_dim, col_off);
                } else {
                    fitq_moe_tc_prefill_bm64_kernel<true, false><<<grid, 128, 0, stream>>>(
                        desc, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                        plan.sorted_slot, plan.sorted_tok,
                        N_out, layer.hidden_dim, gu_blk, gu_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, 2u * layer.inter_dim, col_off);
                }
            };
            if (layer.fused_gate_up) {
                launch_tc_gu(layer.d_gate_up, 2u * layer.inter_dim, 0u);
            } else {
                launch_tc_gu(layer.d_gate, layer.inter_dim, 0u);
                launch_tc_gu(layer.d_up, layer.inter_dim, layer.inter_dim);
            }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_tc_prefill_bm64_kernel (gu)", err)) return false;
        } else if (M == 1u) {
            auto launch_m1_gu = [&](const FitqDeviceExpertDesc* desc, uint32_t N_out, uint32_t col_off) {
                const uint32_t nt = N_out >> 4;
                const dim3 grid(top_k, (nt + 1u) >> 1);
                if (all_gu_v4) {
                    fitq_moe_m1_gate_up_kernel<true><<<grid, 64, 0, stream>>>(
                        desc, d_expert_ids, layer.n_experts, top_k,
                        N_out, layer.hidden_dim, gu_blk, gu_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, 2u * layer.inter_dim, col_off);
                } else {
                    fitq_moe_m1_gate_up_kernel<false><<<grid, 64, 0, stream>>>(
                        desc, d_expert_ids, layer.n_experts, top_k,
                        N_out, layer.hidden_dim, gu_blk, gu_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, 2u * layer.inter_dim, col_off);
                }
            };
            if (layer.fused_gate_up) launch_m1_gu(layer.d_gate_up, 2u * layer.inter_dim, 0u);
            else { launch_m1_gu(layer.d_gate, layer.inter_dim, 0u); launch_m1_gu(layer.d_up, layer.inter_dim, layer.inter_dim); }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_m1_gate_up_kernel", err)) return false;
        } else {
            auto launch_dedup_gu = [&](const FitqDeviceExpertDesc* desc, uint32_t N_out, uint32_t col_off) {
                const uint32_t nt = N_out >> 4;
                const dim3 grid(max_work, (nt + 1u) >> 1);
                if (all_gu_v4) {
                    fitq_moe_dedup_gate_up_kernel<true><<<grid, 64, 0, stream>>>(
                        desc, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                        plan.sorted_slot, plan.sorted_tok,
                        N_out, layer.hidden_dim, gu_blk, gu_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, 2u * layer.inter_dim, col_off);
                } else {
                    fitq_moe_dedup_gate_up_kernel<false><<<grid, 64, 0, stream>>>(
                        desc, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                        plan.sorted_slot, plan.sorted_tok,
                        N_out, layer.hidden_dim, gu_blk, gu_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_mid_buf, 2u * layer.inter_dim, col_off);
                }
            };
            if (layer.fused_gate_up) launch_dedup_gu(layer.d_gate_up, 2u * layer.inter_dim, 0u);
            else { launch_dedup_gu(layer.d_gate, layer.inter_dim, 0u); launch_dedup_gu(layer.d_up, layer.inter_dim, layer.inter_dim); }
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
            float* ym = d_mid_buf + static_cast<size_t>(s) * (2u * layer.inter_dim);
            if (layer.fused_gate_up) {
                if (!fitq_linear_forward_f32(layer.h_gate_up[eid], ws, xm, ym, 1u, false, false, stream, err)) return false;
            } else {
                if (!fitq_linear_forward_f32(layer.h_gate[eid], ws, xm, ym, 1u, false, false, stream, err)) return false;
                if (!fitq_linear_forward_f32(layer.h_up[eid], ws, xm, ym + layer.inter_dim, 1u, false, false, stream, err)) return false;
            }
        }
        max_gu_rot_out = 1u;
    }

    // 2. Mid-epilogue + 3. down_proj + 4. weighted reduction
    if (can_fused_mid && can_fused_down) {
        const bool is_interleaved = (layer.fused_gate_up && layer.interleaved_gate_up);
        const size_t smem_b = static_cast<size_t>((is_interleaved ? 3u : 2u) * layer.inter_dim) * sizeof(float);
        fitq_moe_mid_epilogue_kernel<<<slots, 256, smem_b, stream>>>(
            layer.fused_gate_up ? layer.d_gate_up : nullptr,
            layer.fused_gate_up ? nullptr : layer.d_gate,
            layer.fused_gate_up ? nullptr : layer.d_up,
            layer.d_down,
            d_expert_ids, tc_sorted_mid ? plan.sorted_slot : nullptr,
            layer.n_experts, slots, layer.inter_dim, dn_blk, dn_nblk,
            is_interleaved ? 1 : 0,
            d_mid_buf, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
        if (!cuda_check(cudaGetLastError(), "fitq_moe_mid_epilogue_kernel", err)) return false;

        if (use_tc_prefill) {
            const dim3 dgrid(max_work, (layer.hidden_dim + 31u) / 32u);
            if (use_tc_bm128) {
                if (all_dn_v4) {
                    fitq_moe_tc_prefill_bm128_kernel<false, true><<<dgrid, 256, 0, stream>>>(
                        layer.d_down, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                        plan.sorted_slot, plan.sorted_tok,
                        layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_out, layer.hidden_dim, 0u);
                } else {
                    fitq_moe_tc_prefill_bm128_kernel<false, false><<<dgrid, 256, 0, stream>>>(
                        layer.d_down, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                        plan.sorted_slot, plan.sorted_tok,
                        layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                        ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_out, layer.hidden_dim, 0u);
                }
            } else if (all_dn_v4) {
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

            const uint32_t total_blks = M * (layer.hidden_dim >> 7);
            fitq_moe_unrot128_reduce_kernel<<<(total_blks + 3u) >> 2, 128, 0, stream>>>(
                layer.d_down, d_expert_ids, d_expert_weights, ws.d_moe_out,
                layer.n_experts, M, top_k, layer.hidden_dim, accumulate ? 1 : 0, d_y_out);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_unrot128_reduce_kernel", err)) return false;
            return true;
        }

        if (!accumulate) {
            if (!cuda_check(cudaMemsetAsync(d_y_out, 0, static_cast<size_t>(M) * layer.hidden_dim * sizeof(float), stream),
                            "zero d_y_out", err)) {
                return false;
            }
        }
        if (M == 1u) {
            const dim3 dgrid(top_k, layer.hidden_dim / 128u);
            if (all_dn_v4) {
                fitq_moe_m1_down_epilogue_kernel<true><<<dgrid, 256, 0, stream>>>(
                    layer.d_down, d_expert_ids, d_expert_weights, layer.n_experts, top_k,
                    layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                    ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_y_out);
            } else {
                fitq_moe_m1_down_epilogue_kernel<false><<<dgrid, 256, 0, stream>>>(
                    layer.d_down, d_expert_ids, d_expert_weights, layer.n_experts, top_k,
                    layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                    ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_y_out);
            }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_m1_down_epilogue_kernel", err)) return false;
        } else {
            const dim3 dgrid(max_work, layer.hidden_dim / 128u);
            if (all_dn_v4) {
                fitq_moe_dedup_down_epilogue_kernel<true><<<dgrid, 256, 0, stream>>>(
                    layer.d_down, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                    plan.sorted_slot, plan.sorted_tok, d_expert_weights,
                    layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                    ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_y_out);
            } else {
                fitq_moe_dedup_down_epilogue_kernel<false><<<dgrid, 256, 0, stream>>>(
                    layer.d_down, plan.n_work, plan.work_eid, plan.work_off, plan.work_cnt,
                    plan.sorted_slot, plan.sorted_tok, d_expert_weights,
                    layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
                    ws.d_x_q, ws.d_x_scale, ws.d_x_sum, d_y_out);
            }
            if (!cuda_check(cudaGetLastError(), "fitq_moe_dedup_down_epilogue_kernel", err)) return false;
        }
        return true;
    }

    // Generic fallback path (rot_in == 1, rot_out > 128, inter_dim > 4096, hidden_dim % 128 != 0).
    if (!ws.ensure_moe_tmp(M, top_k, layer.inter_dim, layer.hidden_dim, err)) return false;
    if (can_fused_gu && max_gu_rot_out > 1u) {
        const uint32_t tile_w = max_gu_rot_out;
        const uint32_t blk = std::min<uint32_t>(256u, std::max<uint32_t>(32u, tile_w >> 1));
        const size_t smem_b = static_cast<size_t>(tile_w) * sizeof(float);
        if (layer.fused_gate_up) {
            const dim3 ugrid(slots, (2u * layer.inter_dim) / tile_w);
            fitq_moe_unrotate_slots_kernel<<<ugrid, blk, smem_b, stream>>>(
                layer.d_gate_up, d_expert_ids, layer.n_experts, slots,
                2u * layer.inter_dim, 2u * layer.inter_dim, 0u, tile_w, d_mid_buf);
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
        fitq_moe_swiglu_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256, 0, stream>>>(
            d_mid_buf, ws.d_moe_act, slots, layer.inter_dim,
            (layer.fused_gate_up && layer.interleaved_gate_up) ? 1 : 0);
        if (!cuda_check(cudaGetLastError(), "fitq_moe_swiglu_kernel", err)) return false;
    }

    if (layer.d_down != nullptr && !all_dn_rot_in_gt1 && max_dn_rot_out <= 1u) {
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
    std::string& err) {
    if (M == 0 || top_k == 0) return true;
    if (layer.n_experts == 0 || layer.hidden_dim == 0 || layer.inter_dim == 0 ||
        d_x_in == nullptr || d_expert_ids == nullptr || d_expert_weights == nullptr || d_y_out == nullptr) {
        err = "fitq_moe_forward_f32: invalid layer or null buffer";
        return false;
    }
    // Prefer 4096-token chunks when free VRAM comfortably fits the 256 MiB aliased scratch
    // (1 single weight pass at --prefill 4096 with BM=128!), else fall back cleanly to 2048-token chunks.
    uint32_t max_chunk = 2048u;
    if (M > 2048u) {
        const size_t need_4k = static_cast<size_t>(4096u) * top_k * std::max<size_t>(layer.hidden_dim, 2u * layer.inter_dim) * sizeof(float);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > need_4k + (256ull << 20)) {
            max_chunk = 4096u;
        } else {
            (void)cudaGetLastError();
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
                mc, top_k, accumulate, stream, err)) {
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
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    fitq_init_gated_shared_f32_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256, 0, stream>>>(
        d_shared, d_sg, d_bo, M, N, accumulate ? 1 : 0);
    return cuda_check(cudaGetLastError(), "fitq_init_gated_shared_f32_kernel", err);
}

}  // namespace strata::kernels::fitq
