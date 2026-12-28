// SPDX-License-Identifier: MIT
// src/kernels/cuda/fitq/fitq_moe_cuda.cu - Model-agnostic FITQ CUDA grouped MoE forward (mixed codes per expert).
//
// Works for any (n_experts, top_k, hidden_dim, inter_dim), fused or separate gate/up, stacked or interleaved
// gate_up rows, shared or per-expert input rotations, block-128 or whole-token A8, and all 15 FITQ 2.0 codes
// + plain8 + deprecated FITQ 1.0 codes (behind TUNDRA_FITQ_V1), with zero register spills on sm_86.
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
        const int8_t va = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
        const int8_t vb = static_cast<int8_t>((b >> (8 * i)) & 0xFFu);
        acc += static_cast<int>(va) * static_cast<int>(vb);
    }
    return acc;
#endif
}

// Fast specialized inner K-loop for any FITQ code with zero per-tile branching.
template <int KIND, int WC, int KSC, int L, int FB, uint32_t SC, uint32_t DELTA, int W_WORDS, uint32_t XOR_MASK>
__device__ __forceinline__ void moe_dot_const_loop(
    const uint32_t* __restrict__ w_base,
    uint32_t ti,
    uint32_t kt,
    uint32_t n_blocks,
    uint32_t tiles_per_blk,
    int row_in_tile,
    int half,
    uint32_t lane,
    uint32_t* __restrict__ sw,
    const int8_t* __restrict__ xm_q,
    const float* __restrict__ xm_sc,
    const int32_t* __restrict__ xm_sum,
    float& scaled_dot,
    float& scaled_sum_a) {
    const uint32_t* row_tiles = w_base + static_cast<size_t>(ti) * kt * static_cast<size_t>(W_WORDS);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        int32_t b_acc = 0;
        const uint32_t tj0 = b * tiles_per_blk;
        for (uint32_t dt = 0; dt < tiles_per_blk; ++dt) {
            const uint32_t tj = tj0 + dt;
            const uint32_t col = (tj << 4) + static_cast<uint32_t>(half << 3);
            const uint32_t* src = row_tiles + static_cast<size_t>(tj) * static_cast<size_t>(W_WORDS);
            if constexpr ((W_WORDS & 3) == 0) {
                if (lane < static_cast<uint32_t>(W_WORDS >> 2)) {
                    reinterpret_cast<uint4*>(sw)[lane] = reinterpret_cast<const uint4*>(src)[lane];
                }
            } else {
                for (int i = static_cast<int>(lane); i < W_WORDS; i += 32) sw[i] = src[i];
            }
            __syncwarp();
            uint32_t q0 = 0u, q1 = 0u;
            dev::decode_half_row_const<KIND, WC, KSC, L, FB, SC, DELTA, W_WORDS>(sw, row_in_tile, half, q0, q1);
            if constexpr (XOR_MASK != 0u) {
                q0 ^= XOR_MASK;
                q1 ^= XOR_MASK;
            }
            const int2 a2 = *reinterpret_cast<const int2*>(xm_q + col);
            b_acc = dp4a_s8(q0, a2.x, b_acc);
            b_acc = dp4a_s8(q1, a2.y, b_acc);
        }
        b_acc += __shfl_xor_sync(0xFFFFFFFFu, b_acc, 1);
        if (half == 0) {
            const float sc = xm_sc[b];
            scaled_dot += sc * static_cast<float>(b_acc);
            scaled_sum_a += sc * static_cast<float>(xm_sum[b]);
        }
    }
}

__device__ __forceinline__ void moe_dot_dispatch(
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
    uint32_t* __restrict__ sw,
    const int8_t* __restrict__ xm_q,
    const float* __restrict__ xm_sc,
    const int32_t* __restrict__ xm_sum,
    float& scaled_dot,
    float& scaled_sum_a) {
    const auto* w32 = static_cast<const uint32_t*>(ex.d_weights);
    switch (static_cast<FitqCode>(ex.code)) {
        case FitqCode::Fq2p5:
            moe_dot_const_loop<5, 20, 10, 32, 0, 1u, 0u, 20, 0u>(w32, ti, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane, sw, xm_q, xm_sc, xm_sum, scaled_dot, scaled_sum_a);
            return;
        case FitqCode::Fq3:
            moe_dot_const_loop<4, 16, 8, 32, 1, 1u, 8u, 24, 0u>(w32, ti, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane, sw, xm_q, xm_sc, xm_sum, scaled_dot, scaled_sum_a);
            return;
        case FitqCode::Fq3p5:
            moe_dot_const_loop<4, 12, 6, 24, 2, 1u, 4u, 28, 0u>(w32, ti, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane, sw, xm_q, xm_sc, xm_sum, scaled_dot, scaled_sum_a);
            return;
        case FitqCode::Fq4:
            moe_dot_const_loop<5, 16, 8, 32, 2, 1u, 4u, 32, 0u>(w32, ti, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane, sw, xm_q, xm_sc, xm_sum, scaled_dot, scaled_sum_a);
            return;
        case FitqCode::Fq4p5:
            moe_dot_const_loop<5, 20, 10, 32, 2, 1u, 4u, 36, 0u>(w32, ti, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane, sw, xm_q, xm_sc, xm_sum, scaled_dot, scaled_sum_a);
            return;
        case FitqCode::Fq5:
            moe_dot_const_loop<5, 16, 8, 32, 3, 4u, 7u, 40, 0x80808080u>(w32, ti, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane, sw, xm_q, xm_sc, xm_sum, scaled_dot, scaled_sum_a);
            return;
        case FitqCode::Fq6:
            moe_dot_const_loop<6, 16, 8, 32, 4, 3u, 4u, 48, 0x80808080u>(w32, ti, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane, sw, xm_q, xm_sc, xm_sum, scaled_dot, scaled_sum_a);
            return;
#ifdef TUNDRA_FITQ_V1
        case FitqCode::V1_T3p5:
            moe_dot_const_loop<8, 12, 6, 24, 2, 1u, 4u, 28, 0u>(w32, ti, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane, sw, xm_q, xm_sc, xm_sum, scaled_dot, scaled_sum_a);
            return;
        case FitqCode::V1_T4:
            moe_dot_const_loop<9, 16, 8, 32, 2, 1u, 4u, 32, 0u>(w32, ti, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane, sw, xm_q, xm_sc, xm_sum, scaled_dot, scaled_sum_a);
            return;
        case FitqCode::V1_T5:
            moe_dot_const_loop<9, 16, 8, 32, 3, 4u, 7u, 40, 0x80808080u>(w32, ti, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane, sw, xm_q, xm_sc, xm_sum, scaled_dot, scaled_sum_a);
            return;
#endif
        default:
            break;
    }

    // Generic fallback covering all remaining FITQ 2.0 codes (fq0p5..fq2, fq5p5), plain8, and deprecated v1 t2..t3, t6.
    const bool is_plain8 = (ex.code == static_cast<uint8_t>(FitqCode::Plain8));
    const dev::HoistedCode hc = is_plain8 ? dev::HoistedCode{} : dev::hoist_code(ex.code);
    const uint32_t xor_mask = ex.needs_s8_bias ? 0x80808080u : 0u;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        int32_t b_acc = 0;
        const uint32_t tj0 = b * tiles_per_blk;
        for (uint32_t dt = 0; dt < tiles_per_blk; ++dt) {
            const uint32_t tj = tj0 + dt;
            const uint32_t col = (tj << 4) + static_cast<uint32_t>(half << 3);
            uint32_t q0 = 0u, q1 = 0u;
            if (is_plain8) {
                const uint8_t* p = static_cast<const uint8_t*>(ex.d_weights) + static_cast<size_t>(row) * K + col;
                memcpy(&q0, p, 4);
                memcpy(&q1, p + 4, 4);
            } else {
                const uint32_t* src = w32 + (static_cast<size_t>(ti) * kt + tj) * static_cast<size_t>(hc.w_words);
                dev::load_tile_smem(src, sw, hc.w_words, lane);
                dev::decode_half_row_hoisted(hc, sw, row_in_tile, half, q0, q1);
            }
            q0 ^= xor_mask;
            q1 ^= xor_mask;
            const int2 a2 = *reinterpret_cast<const int2*>(xm_q + col);
            b_acc = dp4a_s8(q0, a2.x, b_acc);
            b_acc = dp4a_s8(q1, a2.y, b_acc);
        }
        b_acc += __shfl_xor_sync(0xFFFFFFFFu, b_acc, 1);
        if (half == 0) {
            const float sc = xm_sc[b];
            scaled_dot += sc * static_cast<float>(b_acc);
            scaled_sum_a += sc * static_cast<float>(xm_sum[b]);
        }
    }
}

// Grouped decode kernel for routed experts when inputs share a pre-quantized A8 activation buffer
// (gate_up [2*I, H] or gate [I, H] / up [I, H]).
// Grid: (M * top_k, ceil(nt / 2)), Block: 64 (2 warps = 32 rows/CTA for high SM occupancy at M=1..8).
__global__ void __launch_bounds__(64, 8)
fitq_moe_grouped_shared_in_kernel(
    const FitqDeviceExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ expert_ids,
    uint32_t n_experts,
    uint32_t M,
    uint32_t top_k,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    float* __restrict__ y_out,       // [M * top_k, N]
    uint32_t y_stride,
    uint32_t y_col_offset) {
    __shared__ uint32_t smem_tiles[2][48];

    const uint32_t nt = N >> 4;
    const uint32_t kt = K >> 4;
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slot = blockIdx.x;
    const uint32_t ti = blockIdx.y * 2u + warp_in_blk;
    if (ti >= nt || slot >= M * top_k) return;

    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const FitqDeviceExpertDesc& ex = experts[eid];
    const uint32_t m = slot / top_k;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);
    const uint32_t tiles_per_blk = a8_blk >> 4;
    const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;

    const int8_t* xm_q = x_q + static_cast<size_t>(m) * static_cast<size_t>(K);
    const float* xm_sc = x_scale + static_cast<size_t>(m) * static_cast<size_t>(n_blocks);
    const int32_t* xm_sum = x_sum + static_cast<size_t>(m) * static_cast<size_t>(n_blocks);

    float scaled_dot = 0.0f;
    float scaled_sum_a = 0.0f;
    moe_dot_dispatch(ex, ti, row, K, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane,
                     smem_tiles[warp_in_blk], xm_q, xm_sc, xm_sum, scaled_dot, scaled_sum_a);

    if (half == 0) {
        const float val = (ex.d_srow[row] * ex.unit) * (scaled_dot - eff_centre * scaled_sum_a);
        y_out[static_cast<size_t>(slot) * static_cast<size_t>(y_stride) + y_col_offset + row] = val;
    }
}

// SwiGLU activation: act[slot, i] = silu(gate) * up for stacked or interleaved gate_up output.
__global__ void __launch_bounds__(256, 2)
fitq_moe_swiglu_kernel(
    const float* __restrict__ mid,   // [slots, 2 * inter_dim]
    float* __restrict__ act,         // [slots, inter_dim]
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
    const float silu_g = g / (1.0f + expf(-g));
    act[idx] = silu_g * u;
}

// Per-slot FWHT + block-A8 quantization for down_proj (each routed expert can have its own rot_in and sign_in).
// One CTA handles one slot's full inter_dim vector (supports inter_dim <= 8192).
__global__ void __launch_bounds__(256, 2)
fitq_moe_down_rot_quant_kernel(
    const FitqDeviceExpertDesc* __restrict__ down_experts,
    const int32_t* __restrict__ expert_ids,
    uint32_t n_experts,
    uint32_t slots,
    uint32_t inter_dim,
    uint32_t a8_blk,
    uint32_t n_blocks,
    const float* __restrict__ act_in,    // [slots, inter_dim]
    int8_t* __restrict__ act_q_out,      // [slots, inter_dim]
    float* __restrict__ act_scale_out,   // [slots, n_blocks]
    int32_t* __restrict__ act_sum_out) { // [slots, n_blocks]
    extern __shared__ float smem[];

    const uint32_t slot = blockIdx.x;
    if (slot >= slots) return;
    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const FitqDeviceExpertDesc& ex = down_experts[eid];
    const uint32_t rot_in = ex.rot_in;
    const uint32_t* signs = ex.d_sign_in;
    const float* src = act_in + static_cast<size_t>(slot) * static_cast<size_t>(inter_dim);

    for (uint32_t i = threadIdx.x; i < inter_dim; i += blockDim.x) {
        float v = src[i];
        if (rot_in > 1u && signs != nullptr) {
            if ((signs[i >> 5] >> (i & 31u)) & 1u) v = -v;
        }
        smem[i] = v;
    }
    __syncthreads();

    if (rot_in > 1u) {
        const uint32_t n_rot_blks = inter_dim / rot_in;
        const uint32_t half_r = rot_in >> 1;
        const uint32_t total_pairs = n_rot_blks * half_r;
        for (uint32_t h = 1u; h < rot_in; h <<= 1) {
            const uint32_t h_mask = h - 1u;
            for (uint32_t p = threadIdx.x; p < total_pairs; p += blockDim.x) {
                const uint32_t rb = p / half_r;
                const uint32_t rp = p - rb * half_r;
                const uint32_t grp = rp & ~h_mask;
                const uint32_t j = rp & h_mask;
                const uint32_t i0 = rb * rot_in + (grp << 1) + j;
                const uint32_t i1 = i0 + h;
                const float a = smem[i0];
                const float b = smem[i1];
                smem[i0] = a + b;
                smem[i1] = a - b;
            }
            __syncthreads();
        }
        const float inv_sqrt = rsqrtf(static_cast<float>(rot_in));
        for (uint32_t i = threadIdx.x; i < inter_dim; i += blockDim.x) {
            smem[i] *= inv_sqrt;
        }
        __syncthreads();
    }

    // Block-A8 quantization per block b in [0, n_blocks)
    int8_t* dst_q = act_q_out + static_cast<size_t>(slot) * static_cast<size_t>(inter_dim);
    float* dst_sc = act_scale_out + static_cast<size_t>(slot) * static_cast<size_t>(n_blocks);
    int32_t* dst_sum = act_sum_out + static_cast<size_t>(slot) * static_cast<size_t>(n_blocks);

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint32_t b0 = b * a8_blk;
        float lmax = 0.0f;
        for (uint32_t i = threadIdx.x; i < a8_blk; i += blockDim.x) {
            const float av = fabsf(smem[b0 + i]);
            if (av > lmax) lmax = av;
        }
        // Block-wide max reduction using shared scratch at end of smem? Use warp reduce + smem[inter_dim..inter_dim+7]
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
            if (o > lmax) lmax = o;
        }
        float* rmax = smem + inter_dim;
        if (lane == 0u) rmax[warp] = lmax;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float m = 0.0f;
            const uint32_t nwarps = blockDim.x >> 5;
            for (uint32_t w = 0; w < nwarps; ++w) {
                if (rmax[w] > m) m = rmax[w];
            }
            if (m < 1e-8f) m = 1e-8f;
            rmax[0] = m;
            dst_sc[b] = m / 127.0f;
        }
        __syncthreads();

        const float s_inv = 127.0f / rmax[0];
        int32_t lsum = 0;
        for (uint32_t i = threadIdx.x; i < a8_blk; i += blockDim.x) {
            float r = rintf(smem[b0 + i] * s_inv);
            if (r < -127.0f) r = -127.0f;
            if (r > 127.0f) r = 127.0f;
            const int8_t qi = static_cast<int8_t>(static_cast<int>(r));
            dst_q[b0 + i] = qi;
            lsum += static_cast<int32_t>(qi);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
        }
        int32_t* rsum = reinterpret_cast<int32_t*>(smem + inter_dim);
        __syncthreads();
        if (lane == 0u) rsum[warp] = lsum;
        __syncthreads();
        if (threadIdx.x == 0u) {
            int32_t s = 0;
            const uint32_t nwarps = blockDim.x >> 5;
            for (uint32_t w = 0; w < nwarps; ++w) s += rsum[w];
            dst_sum[b] = s;
        }
        __syncthreads();
    }
}

// Grouped down_proj kernel where each slot has its own quantized activation row [slot, inter_dim].
// Writes [slot, hidden_dim] (before optional per-expert rot_out or weighted reduction across top_k).
__global__ void __launch_bounds__(64, 8)
fitq_moe_grouped_down_kernel(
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
    const float* __restrict__ act_f32,     // fallback when an expert has rot_in == 1
    float* __restrict__ slot_out) {        // [slots, hidden_dim]
    __shared__ uint32_t smem_tiles[2][48];

    const uint32_t nt = hidden_dim >> 4;
    const uint32_t kt = inter_dim >> 4;
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slot = blockIdx.x;
    const uint32_t ti = blockIdx.y * 2u + warp_in_blk;
    if (ti >= nt || slot >= slots) return;

    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) return;

    const FitqDeviceExpertDesc& ex = down_experts[eid];
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);
    const bool is_plain8 = (ex.code == static_cast<uint8_t>(FitqCode::Plain8));
    uint32_t* sw = smem_tiles[warp_in_blk];

    if (ex.rot_in == 1u) {
        const float* xf = act_f32 + static_cast<size_t>(slot) * static_cast<size_t>(inter_dim);
        float acc = 0.0f;
        for (uint32_t tj = 0; tj < kt; ++tj) {
            const uint32_t col = (tj << 4) + static_cast<uint32_t>(half << 3);
            uint32_t q0 = 0u, q1 = 0u;
            if (is_plain8) {
                const uint8_t* p = static_cast<const uint8_t*>(ex.d_weights) + static_cast<size_t>(row) * inter_dim + col;
                memcpy(&q0, p, 4);
                memcpy(&q1, p + 4, 4);
            } else {
                const uint32_t* src = static_cast<const uint32_t*>(ex.d_weights) +
                                      (static_cast<size_t>(ti) * kt + tj) * static_cast<size_t>(ex.w_words);
                for (int i = static_cast<int>(lane); i < static_cast<int>(ex.w_words); i += 32) sw[i] = src[i];
                __syncwarp();
                dev::decode_half_row_smem(ex.code, sw, row_in_tile, half, q0, q1);
            }
            const float* xp = xf + col;
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc += (static_cast<float>((q0 >> (8 * e)) & 0xFFu) - ex.centre) * xp[e];
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc += (static_cast<float>((q1 >> (8 * e)) & 0xFFu) - ex.centre) * xp[4 + e];
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (half == 0) {
            slot_out[static_cast<size_t>(slot) * hidden_dim + row] = (acc * ex.unit) * ex.d_srow[row];
        }
        return;
    }

    const uint32_t tiles_per_blk = a8_blk >> 4;
    const float eff_centre = ex.needs_s8_bias ? (ex.centre - 128.0f) : ex.centre;
    const int8_t* xq = act_q + static_cast<size_t>(slot) * static_cast<size_t>(inter_dim);
    const float* xsc = act_scale + static_cast<size_t>(slot) * static_cast<size_t>(n_blocks);
    const int32_t* xsum = act_sum + static_cast<size_t>(slot) * static_cast<size_t>(n_blocks);

    float scaled_dot = 0.0f;
    float scaled_sum_a = 0.0f;
    moe_dot_dispatch(ex, ti, row, inter_dim, kt, n_blocks, tiles_per_blk, row_in_tile, half, lane,
                     sw, xq, xsc, xsum, scaled_dot, scaled_sum_a);

    if (half == 0) {
        slot_out[static_cast<size_t>(slot) * hidden_dim + row] =
            (ex.d_srow[row] * ex.unit) * (scaled_dot - eff_centre * scaled_sum_a);
    }
}

// Weighted top_k reduction: y_out[m, h] (+)= sum_k weights[m, k] * slot_out[m * top_k + k, h].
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

}  // namespace

// Optional per-slot output FWHT unrotation when any routed expert has rot_out > 1.
// Launches one CTA per (slot, block_idx) of fixed tile width `blk_w` (equal to max rot_out across experts),
// lifting any hidden/inter_dim shared-memory cap and saturating SMs even at M=1.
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

    const uint32_t n_blks = tile_w / rot_out;
    const uint32_t half_r = rot_out >> 1;
    const uint32_t total_pairs = n_blks * half_r;
    for (uint32_t h = 1u; h < rot_out; h <<= 1) {
        const uint32_t h_mask = h - 1u;
        for (uint32_t p = threadIdx.x; p < total_pairs; p += blockDim.x) {
            const uint32_t rb = p / half_r;
            const uint32_t rp = p - rb * half_r;
            const uint32_t grp = rp & ~h_mask;
            const uint32_t j = rp & h_mask;
            const uint32_t i0 = rb * rot_out + (grp << 1) + j;
            const uint32_t i1 = i0 + h;
            const float a = smem[i0];
            const float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }

    const float inv_sqrt = rsqrtf(static_cast<float>(rot_out));
    const uint32_t* signs = ex.d_sign_out;
    for (uint32_t i = threadIdx.x; i < tile_w; i += blockDim.x) {
        const uint32_t gcol = col0 + i;
        float v = smem[i] * inv_sqrt;
        if (signs != nullptr && ((signs[gcol >> 5] >> (gcol & 31u)) & 1u)) v = -v;
        row[i] = v;
    }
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
    if (!ws.ensure_moe_tmp(M, top_k, layer.inter_dim, layer.hidden_dim, err)) return false;

    const uint32_t gu_blk = static_cast<uint32_t>(
        strata::quant::fitq::effective_a8_block_size(layer.hidden_dim, layer.a8_block_size));
    const uint32_t dn_blk = static_cast<uint32_t>(
        strata::quant::fitq::effective_a8_block_size(layer.inter_dim, layer.a8_block_size));
    const uint32_t gu_nblk = layer.hidden_dim / gu_blk;
    const uint32_t dn_nblk = layer.inter_dim / dn_blk;

    // 1. Input rotation + A8 quantization for gate/up (shared input rotation across experts).
    uint32_t max_gu_rot_out = 1u;
    if (layer.fused_gate_up) {
        for (const auto& m : layer.h_gate_up) if (m.rot_out > max_gu_rot_out) max_gu_rot_out = m.rot_out;
    } else {
        for (const auto& m : layer.h_gate) if (m.rot_out > max_gu_rot_out) max_gu_rot_out = m.rot_out;
        for (const auto& m : layer.h_up) if (m.rot_out > max_gu_rot_out) max_gu_rot_out = m.rot_out;
    }

    if (layer.shared_gu_rot_in > 1u && layer.d_shared_gu_sign_in != nullptr &&
        ((layer.fused_gate_up && layer.d_gate_up != nullptr) ||
         (!layer.fused_gate_up && layer.d_gate != nullptr && layer.d_up != nullptr))) {
        if (!ws.ensure_act(M, layer.hidden_dim, gu_blk, err)) return false;
        if (!fitq_rotate_quantize_a8_f32(
                d_x_in, M, layer.hidden_dim, layer.shared_gu_rot_in, layer.d_shared_gu_sign_in,
                layer.a8_block_size, ws.d_x_rot, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, stream, err)) {
            return false;
        }

        if (layer.fused_gate_up) {
            const uint32_t N_gu = 2u * layer.inter_dim;
            const dim3 grid(slots, ((N_gu >> 4) + 1u) / 2u, 1u);
            fitq_moe_grouped_shared_in_kernel<<<grid, 64, 0, stream>>>(
                layer.d_gate_up, d_expert_ids, layer.n_experts, M, top_k,
                N_gu, layer.hidden_dim, gu_blk, gu_nblk,
                ws.d_x_q, ws.d_x_scale, ws.d_x_sum,
                ws.d_moe_mid, N_gu, 0u);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_grouped_shared_in_kernel (fused)", err)) return false;
            if (max_gu_rot_out > 1u && max_gu_rot_out <= 8192u) {
                const dim3 ugrid(slots, N_gu / max_gu_rot_out, 1u);
                const uint32_t uthr = std::min<uint32_t>(256u, std::max<uint32_t>(32u, max_gu_rot_out >> 1));
                fitq_moe_unrotate_slots_kernel<<<ugrid, uthr, static_cast<size_t>(max_gu_rot_out) * sizeof(float), stream>>>(
                    layer.d_gate_up, d_expert_ids, layer.n_experts, slots, N_gu, N_gu, 0u, max_gu_rot_out, ws.d_moe_mid);
                if (!cuda_check(cudaGetLastError(), "fitq_moe_unrotate_slots_kernel (fused)", err)) return false;
            }
        } else {
            const uint32_t N_g = layer.inter_dim;
            const dim3 grid(slots, ((N_g >> 4) + 1u) / 2u, 1u);
            fitq_moe_grouped_shared_in_kernel<<<grid, 64, 0, stream>>>(
                layer.d_gate, d_expert_ids, layer.n_experts, M, top_k,
                N_g, layer.hidden_dim, gu_blk, gu_nblk,
                ws.d_x_q, ws.d_x_scale, ws.d_x_sum,
                ws.d_moe_mid, 2u * N_g, 0u);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_grouped_shared_in_kernel (gate)", err)) return false;
            fitq_moe_grouped_shared_in_kernel<<<grid, 64, 0, stream>>>(
                layer.d_up, d_expert_ids, layer.n_experts, M, top_k,
                N_g, layer.hidden_dim, gu_blk, gu_nblk,
                ws.d_x_q, ws.d_x_scale, ws.d_x_sum,
                ws.d_moe_mid, 2u * N_g, N_g);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_grouped_shared_in_kernel (up)", err)) return false;
            if (max_gu_rot_out > 1u && max_gu_rot_out <= 8192u) {
                const dim3 ugrid(slots, N_g / max_gu_rot_out, 1u);
                const uint32_t uthr = std::min<uint32_t>(256u, std::max<uint32_t>(32u, max_gu_rot_out >> 1));
                fitq_moe_unrotate_slots_kernel<<<ugrid, uthr, static_cast<size_t>(max_gu_rot_out) * sizeof(float), stream>>>(
                    layer.d_gate, d_expert_ids, layer.n_experts, slots, N_g, 2u * N_g, 0u, max_gu_rot_out, ws.d_moe_mid);
                if (!cuda_check(cudaGetLastError(), "fitq_moe_unrotate_slots_kernel (gate)", err)) return false;
                fitq_moe_unrotate_slots_kernel<<<ugrid, uthr, static_cast<size_t>(max_gu_rot_out) * sizeof(float), stream>>>(
                    layer.d_up, d_expert_ids, layer.n_experts, slots, N_g, 2u * N_g, N_g, max_gu_rot_out, ws.d_moe_mid);
                if (!cuda_check(cudaGetLastError(), "fitq_moe_unrotate_slots_kernel (up)", err)) return false;
            }
        }
    } else {
        std::vector<int32_t> h_ids(slots);
        if (!cuda_check(cudaMemcpyAsync(h_ids.data(), d_expert_ids, slots * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream),
                        "fitq_moe copy expert_ids", err)) return false;
        if (!cuda_check(cudaStreamSynchronize(stream), "fitq_moe sync ids", err)) return false;

        for (uint32_t s = 0; s < slots; ++s) {
            const int32_t eid = h_ids[s];
            if (eid < 0 || static_cast<uint32_t>(eid) >= layer.n_experts) continue;
            const uint32_t m = s / top_k;
            const float* xm = d_x_in + static_cast<size_t>(m) * layer.hidden_dim;
            float* dst_mid = ws.d_moe_mid + static_cast<size_t>(s) * (2u * layer.inter_dim);
            if (layer.fused_gate_up) {
                if (!fitq_linear_forward_f32(layer.h_gate_up[static_cast<size_t>(eid)], ws, xm, dst_mid,
                                             1u, false, false, stream, err)) return false;
            } else {
                if (!fitq_linear_forward_f32(layer.h_gate[static_cast<size_t>(eid)], ws, xm, dst_mid,
                                             1u, false, false, stream, err)) return false;
                if (!fitq_linear_forward_f32(layer.h_up[static_cast<size_t>(eid)], ws, xm,
                                             dst_mid + layer.inter_dim, 1u, false, false, stream, err)) return false;
            }
        }
    }

    // 2. SwiGLU activation: mid [slots, 2*I] -> act [slots, I]
    {
        const size_t total = static_cast<size_t>(slots) * static_cast<size_t>(layer.inter_dim);
        fitq_moe_swiglu_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256, 0, stream>>>(
            ws.d_moe_mid, ws.d_moe_act, slots, layer.inter_dim,
            (layer.fused_gate_up && layer.interleaved_gate_up) ? 1 : 0);
        if (!cuda_check(cudaGetLastError(), "fitq_moe_swiglu_kernel", err)) return false;
    }

    // 3. Per-slot down_proj input rotation + A8 quantization + grouped down_proj
    uint32_t max_dn_rot_out = 1u;
    for (const auto& m : layer.h_down) if (m.rot_out > max_dn_rot_out) max_dn_rot_out = m.rot_out;

    if (layer.d_down != nullptr && layer.inter_dim <= 8192u) {
        if (!ws.ensure_act(slots, layer.inter_dim, dn_blk, err)) return false;
        const size_t smem_bytes = (static_cast<size_t>(layer.inter_dim) + 8u) * sizeof(float);
        fitq_moe_down_rot_quant_kernel<<<slots, 256, smem_bytes, stream>>>(
            layer.d_down, d_expert_ids, layer.n_experts, slots, layer.inter_dim, dn_blk, dn_nblk,
            ws.d_moe_act, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
        if (!cuda_check(cudaGetLastError(), "fitq_moe_down_rot_quant_kernel", err)) return false;

        const dim3 grid(slots, ((layer.hidden_dim >> 4) + 1u) / 2u, 1u);
        fitq_moe_grouped_down_kernel<<<grid, 64, 0, stream>>>(
            layer.d_down, d_expert_ids, layer.n_experts, slots,
            layer.hidden_dim, layer.inter_dim, dn_blk, dn_nblk,
            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, ws.d_moe_act, ws.d_moe_out);
        if (!cuda_check(cudaGetLastError(), "fitq_moe_grouped_down_kernel", err)) return false;

        if (max_dn_rot_out > 1u && max_dn_rot_out <= 8192u) {
            const dim3 ugrid(slots, layer.hidden_dim / max_dn_rot_out, 1u);
            const uint32_t uthr = std::min<uint32_t>(256u, std::max<uint32_t>(32u, max_dn_rot_out >> 1));
            fitq_moe_unrotate_slots_kernel<<<ugrid, uthr, static_cast<size_t>(max_dn_rot_out) * sizeof(float), stream>>>(
                layer.d_down, d_expert_ids, layer.n_experts, slots,
                layer.hidden_dim, layer.hidden_dim, 0u, max_dn_rot_out, ws.d_moe_out);
            if (!cuda_check(cudaGetLastError(), "fitq_moe_unrotate_slots_kernel (down)", err)) return false;
        }
    } else {
        std::vector<int32_t> h_ids(slots);
        if (!cuda_check(cudaMemcpyAsync(h_ids.data(), d_expert_ids, slots * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream),
                        "fitq_moe down copy ids", err)) return false;
        if (!cuda_check(cudaStreamSynchronize(stream), "fitq_moe down sync ids", err)) return false;
        for (uint32_t s = 0; s < slots; ++s) {
            const int32_t eid = h_ids[s];
            if (eid < 0 || static_cast<uint32_t>(eid) >= layer.n_experts) continue;
            const float* act_s = ws.d_moe_act + static_cast<size_t>(s) * layer.inter_dim;
            float* out_s = ws.d_moe_out + static_cast<size_t>(s) * layer.hidden_dim;
            if (!fitq_linear_forward_f32(layer.h_down[static_cast<size_t>(eid)], ws, act_s, out_s,
                                         1u, false, false, stream, err)) return false;
        }
    }

    // 4. Weighted top_k reduction -> d_y_out [M, hidden_dim]
    {
        const size_t total = static_cast<size_t>(M) * static_cast<size_t>(layer.hidden_dim);
        fitq_moe_weighted_reduce_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256, 0, stream>>>(
            ws.d_moe_out, d_expert_weights, M, top_k, layer.hidden_dim, accumulate ? 1 : 0, d_y_out);
        if (!cuda_check(cudaGetLastError(), "fitq_moe_weighted_reduce_kernel", err)) return false;
    }
    return true;
}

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
    constexpr uint32_t kMaxChunkTokens = 256u;
    for (uint32_t m0 = 0; m0 < M; m0 += kMaxChunkTokens) {
        const uint32_t mc = std::min<uint32_t>(kMaxChunkTokens, M - m0);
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

__global__ void __launch_bounds__(256, 2)
fitq_init_gated_shared_f32_kernel(
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    float* __restrict__ bo,
    uint32_t M,
    uint32_t N) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t m = static_cast<uint32_t>(idx / N);
    const float g = 1.0f / (1.0f + expf(-sg[m]));
    bo[idx] = shared[idx] * g;
}

bool fitq_init_gated_shared_f32(
    const float* d_shared,
    const float* d_sg,
    float* d_bo,
    uint32_t M,
    uint32_t N,
    cudaStream_t stream,
    std::string& err) {
    if (M == 0 || N == 0) return true;
    if (!d_shared || !d_sg || !d_bo) {
        err = "fitq_init_gated_shared_f32: null pointer";
        return false;
    }
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    fitq_init_gated_shared_f32_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256, 0, stream>>>(
        d_shared, d_sg, d_bo, M, N);
    return cuda_check(cudaGetLastError(), "fitq_init_gated_shared_f32_kernel", err);
}

}  // namespace strata::kernels::fitq
