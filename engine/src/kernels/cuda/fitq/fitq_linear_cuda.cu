// SPDX-License-Identifier: MIT
// src/kernels/cuda/fitq/fitq_linear_cuda.cu - Model-agnostic FITQ CUDA dense linear forward (decode + prefill).
//
// Zero hardcoded model shapes. Zero register spills on Ampere (sm_86 / sm_80) under SpillGate:
//   - rot_in == 1 (unrotated): exact A16/FP32 dot product per FORMAT.md section 4.
//   - M <= 32 (decode / verify): fused warp-tile on-the-fly decode + dp4a + dynamic Split-K,
//     handling both block-128 A8 and whole-token A8 (a8_block_size == 0) with exact factored centre.
//   - M > 32 (prefill): chunked tile unpack to int8 (q ^ 0x80 when needs_s8_bias) + cublasGemmEx INT8 TC
//     at full Ampere INT8 Tensor Core throughput + fused block-A8 factored-centre epilogue.
#include "strata/kernels/fitq_cuda.hpp"
#include "fitq_dev_codes.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstring>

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

// Unrotated (rot_in == 1) exact FP32 dot kernel for packed and plain8 matrices.
// 4 warps/CTA; each warp computes 16 output rows for one token m across all K/16 tiles.
__global__ void __launch_bounds__(128, 4)
fitq_linear_unrotated_f32_kernel(
    uint8_t code_u8,
    int w_words,
    const void* __restrict__ weights,
    const float* __restrict__ s_row,
    float unit,
    float centre,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    int accumulate) {
    __shared__ uint32_t smem_tiles[4][48];

    const uint32_t nt = N >> 4;
    const uint32_t kt = K >> 4;
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ti = blockIdx.y * 4u + warp_in_blk;
    const uint32_t m = blockIdx.x;
    if (ti >= nt || m >= M) return;

    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);
    const float* xm = x_in + static_cast<size_t>(m) * static_cast<size_t>(K);
    const bool is_plain8 = (code_u8 == static_cast<uint8_t>(FitqCode::Plain8));
    uint32_t* sw = smem_tiles[warp_in_blk];

    float acc = 0.0f;
    for (uint32_t tj = 0; tj < kt; ++tj) {
        const uint32_t col = (tj << 4) + static_cast<uint32_t>(half << 3);
        uint32_t q0 = 0u, q1 = 0u;
        if (is_plain8) {
            const uint8_t* p = static_cast<const uint8_t*>(weights) + static_cast<size_t>(row) * K + col;
            memcpy(&q0, p, 4);
            memcpy(&q1, p + 4, 4);
        } else {
            const uint32_t* src = static_cast<const uint32_t*>(weights) +
                                  (static_cast<size_t>(ti) * kt + tj) * static_cast<size_t>(w_words);
            for (int i = static_cast<int>(lane); i < w_words; i += 32) sw[i] = src[i];
            __syncwarp();
            dev::decode_half_row_smem(code_u8, sw, row_in_tile, half, q0, q1);
            __syncwarp();
        }

        const float* xp = xm + col;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float qv = static_cast<float>((q0 >> (8 * e)) & 0xFFu);
            acc += (qv - centre) * xp[e];
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float qv = static_cast<float>((q1 >> (8 * e)) & 0xFFu);
            acc += (qv - centre) * xp[4 + e];
        }
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (half == 0) {
        const float val = (acc * unit) * s_row[row];
        const size_t out_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + row;
        if (accumulate) y_out[out_idx] += val;
        else y_out[out_idx] = val;
    }
}

// Fused zero-spill decode kernel (M <= 32, supports deterministic Split-K aligned to A8 block boundaries).
// Grid: (ceil(nt / 4), nks, M) where each warp computes 16 output rows for token m over K-blocks [b_start, b_end).
// When nks == 1: writes exact final value directly to y_out.
// When nks > 1: writes split partial to y_out[ks * M * N + m * N + row] for deterministic reduction (zero atomicAdd).
__global__ void __launch_bounds__(128, 4)
fitq_linear_decode_a8_kernel(
    uint8_t code_u8,
    int w_words,
    uint32_t xor_mask,       // 0x80808080u if needs_s8_bias, else 0u
    const void* __restrict__ weights,
    const float* __restrict__ s_row,
    float unit,
    float eff_centre,        // centre - 128.0f if needs_s8_bias, else centre
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,         // effective A8 block size (multiple of 16)
    uint32_t n_blocks,       // K / a8_blk
    uint32_t nks,            // split-K count (1..n_blocks)
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    float* __restrict__ y_out,
    int accumulate) {
    __shared__ uint32_t smem_tiles[4][48];

    const uint32_t nt = N >> 4;
    const uint32_t kt = K >> 4;
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ti = blockIdx.x * 4u + warp_in_blk;
    const uint32_t ks = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (ti >= nt || ks >= nks || m >= M) return;

    const uint32_t b_start = (ks * n_blocks) / nks;
    const uint32_t b_end   = ((ks + 1u) * n_blocks) / nks;

    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);
    const uint32_t tiles_per_blk = a8_blk >> 4;
    const bool is_plain8 = (code_u8 == static_cast<uint8_t>(FitqCode::Plain8));
    uint32_t* sw = smem_tiles[warp_in_blk];

    const int8_t* xm_q = x_q + static_cast<size_t>(m) * static_cast<size_t>(K);
    const float* xm_sc = x_scale + static_cast<size_t>(m) * static_cast<size_t>(n_blocks);
    const int32_t* xm_sum = x_sum + static_cast<size_t>(m) * static_cast<size_t>(n_blocks);

    float scaled_dot = 0.0f;
    float scaled_sum_a = 0.0f;

    for (uint32_t b = b_start; b < b_end; ++b) {
        int32_t b_acc = 0;
        const uint32_t tj0 = b * tiles_per_blk;
        for (uint32_t dt = 0; dt < tiles_per_blk; ++dt) {
            const uint32_t tj = tj0 + dt;
            const uint32_t col = (tj << 4) + static_cast<uint32_t>(half << 3);

            uint32_t q0 = 0u, q1 = 0u;
            if (is_plain8) {
                const uint8_t* p = static_cast<const uint8_t*>(weights) + static_cast<size_t>(row) * K + col;
                memcpy(&q0, p, 4);
                memcpy(&q1, p + 4, 4);
            } else {
                const uint32_t* src = static_cast<const uint32_t*>(weights) +
                                      (static_cast<size_t>(ti) * kt + tj) * static_cast<size_t>(w_words);
                for (int i = static_cast<int>(lane); i < w_words; i += 32) sw[i] = src[i];
                __syncwarp();
                dev::decode_half_row_smem(code_u8, sw, row_in_tile, half, q0, q1);
                __syncwarp();
            }

            q0 ^= xor_mask;
            q1 ^= xor_mask;

            int a0 = 0, a1 = 0;
            memcpy(&a0, xm_q + col, 4);
            memcpy(&a1, xm_q + col + 4, 4);
            b_acc = dp4a_s8(q0, a0, b_acc);
            b_acc = dp4a_s8(q1, a1, b_acc);
        }

        // Sum the two halves of the 16-column row
        b_acc += __shfl_xor_sync(0xFFFFFFFFu, b_acc, 1);
        if (half == 0) {
            const float sc = xm_sc[b];
            scaled_dot += sc * static_cast<float>(b_acc);
            scaled_sum_a += sc * static_cast<float>(xm_sum[b]);
        }
    }

    if (half == 0) {
        const float val = (s_row[row] * unit) * (scaled_dot - eff_centre * scaled_sum_a);
        const size_t out_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + row;
        if (nks > 1u) {
            const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
            y_out[static_cast<size_t>(ks) * total + out_idx] = val;
        } else if (accumulate) {
            y_out[out_idx] += val;
        } else {
            y_out[out_idx] = val;
        }
    }
}

// Deterministic Split-K reduction: sums partials[ks * total + idx] in strict ks = 0..nks-1 order (zero atomicAdd).
__global__ void __launch_bounds__(256, 4)
fitq_splitk_reduce_f32_kernel(
    const float* __restrict__ partials,
    float* __restrict__ y_out,
    size_t total,
    uint32_t nks,
    int accumulate) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float sum = 0.0f;
    for (uint32_t ks = 0u; ks < nks; ++ks) {
        sum += partials[static_cast<size_t>(ks) * total + idx];
    }
    if (accumulate) y_out[idx] += sum;
    else y_out[idx] = sum;
}

// Unpack a row chunk [row_begin, row_begin + chunk_n) of a packed or plain8 FITQ matrix
// into row-major signed int8 [chunk_n, K] (applying xor_mask = 0x80808080 when needs_s8_bias).
__global__ void __launch_bounds__(128, 4)
fitq_unpack_chunk_to_i8_kernel(
    uint8_t code_u8,
    int w_words,
    uint32_t xor_mask,
    const void* __restrict__ weights,
    uint32_t row_begin,
    uint32_t chunk_n,
    uint32_t K,
    int8_t* __restrict__ out_i8) {
    __shared__ alignas(16) uint32_t smem_tiles[4][48];

    const uint32_t nt_chunk = chunk_n >> 4;
    const uint32_t kt = K >> 4;
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gtile = blockIdx.x * 4u + warp_in_blk;
    if (gtile >= nt_chunk * kt) return;

    const uint32_t ti_local = gtile / kt;
    const uint32_t tj = gtile - ti_local * kt;
    const uint32_t ti_global = (row_begin >> 4) + ti_local;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t col = (tj << 4) + static_cast<uint32_t>(half << 3);

    uint32_t q0 = 0u, q1 = 0u;
    if (code_u8 == static_cast<uint8_t>(FitqCode::Plain8)) {
        const uint32_t row_g = row_begin + (ti_local << 4) + static_cast<uint32_t>(row_in_tile);
        const uint8_t* p = static_cast<const uint8_t*>(weights) + static_cast<size_t>(row_g) * K + col;
        memcpy(&q0, p, 4);
        memcpy(&q1, p + 4, 4);
    } else {
        const uint32_t* src = static_cast<const uint32_t*>(weights) +
                              (static_cast<size_t>(ti_global) * kt + tj) * static_cast<size_t>(w_words);
        uint32_t* sw = smem_tiles[warp_in_blk];
        dev::load_tile_smem(src, sw, w_words, lane);
        dev::decode_half_row_smem(code_u8, sw, row_in_tile, half, q0, q1);
    }

    q0 ^= xor_mask;
    q1 ^= xor_mask;

    const uint32_t row_l = (ti_local << 4) + static_cast<uint32_t>(row_in_tile);
    int8_t* dst = out_i8 + static_cast<size_t>(row_l) * static_cast<size_t>(K) + col;
    *reinterpret_cast<uint2*>(dst) = make_uint2(q0, q1);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void dense_cp_async_16(void* dst, const void* src) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src) : "memory");
}
__device__ __forceinline__ void dense_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void dense_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void dense_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void dense_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
#endif

__device__ __forceinline__ void dense_cp_async_16_compat(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    dense_cp_async_16(dst, src);
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void dense_cp_async_commit_compat() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    dense_cp_async_commit();
#endif
}

template <int N>
__device__ __forceinline__ void dense_cp_async_wait_compat() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    dense_cp_async_wait<N>();
#endif
}

// High-occupancy 8-warp (256 threads/CTA) coalesced double-buffered dense decode kernel (M <= 32).
// Each CTA computes 1 tile-row (16 output rows) for up to T_CNT tokens, splitting K across all 8 warps
// (zero atomicAdd when nks == 1, full SM saturation on large N and Split-K fallback on small N).
// DMODE:
//   0: Fq2 (8-tile chunks = 128 words = 512 B, requires K % 128 == 0 && a8_blk % 128 == 0)
//   1: Fq4 (4-tile chunks = 128 words = 512 B)
//   2: Fq3p5 (4-tile chunks = 112 words = 448 B)
//   3: Fq3 (4-tile chunks = 96 words = 384 B)
//   4: Fq2p5 / Fq4p5 (4-tile chunks = 80 / 144 words)
//   5: Fq6 (4-tile chunks = 192 words, branchless FastLaneK8 Q4 + fb4 + baked xor80)
//   6: Low-bit V16/V8/V4 codes (Fq0p5..Fq1p75, or Fq2 with a8_blk == 64; 4-tile chunks <= 64 words)
//   7: Fq5p5 (4-tile chunks = 176 words, 1-register branchless Q3 + fb4 + baked xor80)
//   8: Fq5 (4-tile chunks = 160 words, branchless FastLaneK8 Q3 + shuffle-fb3 + baked xor80)
template <int T_CNT, int DMODE>
__global__ void __launch_bounds__(256, 2)
fitq_linear_decode_a8_fast_kernel(
    uint8_t code_u8,
    const uint32_t* __restrict__ weights,
    const float* __restrict__ s_row,
    float unit,
    float eff_centre,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    uint32_t nks,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    float* __restrict__ y_out,
    int accumulate) {
    constexpr uint32_t TILES_PER_CHUNK = (DMODE == 0) ? 8u : 4u;
    constexpr uint32_t MAX_CHUNK_WORDS =
        (DMODE == 0) ? 128u : (DMODE == 1) ? 128u : (DMODE == 2) ? 112u :
        (DMODE == 3) ? 96u  : (DMODE == 4) ? 144u : (DMODE == 5) ? 192u :
        (DMODE == 7) ? 176u : (DMODE == 8) ? 160u : 64u;
    __shared__ alignas(16) uint32_t sw[8][2][MAX_CHUNK_WORDS];
    __shared__ float s_sd[8][T_CNT][16];
    __shared__ float s_ss[8][T_CNT][16];

    const uint32_t nt = N >> 4;
    const uint32_t ti = blockIdx.x;
    const uint32_t ks = blockIdx.y;
    const uint32_t m0 = blockIdx.z * static_cast<uint32_t>(T_CNT);
    if (ti >= nt || ks >= nks || m0 >= M) return;

    const uint32_t active = (M - m0 < static_cast<uint32_t>(T_CNT)) ? (M - m0) : static_cast<uint32_t>(T_CNT);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);

    const uint32_t n_chunks = K / (TILES_PER_CHUNK << 4);
    const uint32_t total_warps = nks * 8u;
    const uint32_t g_warp = ks * 8u + warp;
    const uint32_t c_begin = (g_warp * n_chunks) / total_warps;
    const uint32_t c_end   = ((g_warp + 1u) * n_chunks) / total_warps;

    float sd[T_CNT];
    float ss[T_CNT];
    #pragma unroll
    for (int c = 0; c < T_CNT; ++c) {
        sd[c] = 0.0f;
        ss[c] = 0.0f;
    }

    if (c_begin < c_end) {
        const dev::FastLaneK8 fk8 = (DMODE == 0) ? dev::make_fast_k8(row_in_tile, half, 0)
                                  : (DMODE == 1) ? dev::make_fast_k8(row_in_tile, half, 2)
                                  : (DMODE == 3) ? dev::make_fast_k8(row_in_tile, half, 1)
                                  : (DMODE == 5) ? dev::make_fast_k8_fq6(row_in_tile, half)
                                  : (DMODE == 8) ? dev::make_fast_k8_fq5(row_in_tile, half) : dev::FastLaneK8{};
        const dev::FastLaneFq3p5 f35 = (DMODE == 2) ? dev::make_fast_fq3p5(row_in_tile, half) : dev::FastLaneFq3p5{};
        const uint32_t f55_pk = (DMODE == 7) ? dev::make_fast_fq5p5_pk(row_in_tile, half) : 0u;
        const dev::FastLaneK10 fk10 = (DMODE == 4) ? dev::make_fast_k10(row_in_tile, half) : dev::FastLaneK10{};
        const bool k10_fb2 = (DMODE == 4) && (code_u8 == static_cast<uint8_t>(FitqCode::Fq4p5));
        const dev::HoistedCode hc = (DMODE == 6) ? dev::hoist_code(code_u8) : dev::HoistedCode{};

        const uint32_t ww = (DMODE == 0) ? 16u
                          : (DMODE == 1) ? 32u
                          : (DMODE == 2) ? 28u
                          : (DMODE == 3) ? 24u
                          : (DMODE == 4) ? (k10_fb2 ? 36u : 20u)
                          : (DMODE == 5) ? 48u
                          : (DMODE == 7) ? 44u
                          : (DMODE == 8) ? 40u
                                         : static_cast<uint32_t>(hc.w_words);
        const uint32_t chunk_words = ww * TILES_PER_CHUNK;
        const uint32_t n_vec4 = chunk_words >> 2;
        const uint32_t kt = K >> 4;
        const uint32_t* row_tiles = weights + static_cast<size_t>(ti) * kt * static_cast<size_t>(ww);
        const uint32_t chunks_per_blk = a8_blk / (TILES_PER_CHUNK << 4);

        auto tok_m = [&](int c) -> uint32_t {
            return m0 + ((static_cast<uint32_t>(c) < active) ? static_cast<uint32_t>(c) : 0u);
        };

        auto issue_chunk = [&](uint32_t ch, uint32_t st) {
            if (ch < c_end) {
                const uint32_t* src = row_tiles + static_cast<size_t>(ch) * chunk_words;
                uint32_t* dst = sw[warp][st];
                if constexpr (MAX_CHUNK_WORDS <= 128u) {
                    if (lane < n_vec4) dense_cp_async_16_compat(dst + lane * 4u, src + lane * 4u);
                } else if constexpr (MAX_CHUNK_WORDS <= 256u) {
                    if (lane < n_vec4) dense_cp_async_16_compat(dst + lane * 4u, src + lane * 4u);
                    if (lane + 32u < n_vec4) {
                        dense_cp_async_16_compat(dst + (lane + 32u) * 4u, src + (lane + 32u) * 4u);
                    }
                } else {
                    for (uint32_t v = lane; v < n_vec4; v += 32u) {
                        dense_cp_async_16_compat(dst + v * 4u, src + v * 4u);
                    }
                }
            }
            dense_cp_async_commit_compat();
        };

        issue_chunk(c_begin, 0u);

        int32_t acc[T_CNT];
        #pragma unroll
        for (int c = 0; c < T_CNT; ++c) acc[c] = 0;

        uint32_t cur_blk = c_begin / chunks_per_blk;
        uint32_t c_in_blk = c_begin - cur_blk * chunks_per_blk;

        for (uint32_t ch = c_begin; ch < c_end; ++ch) {
            const uint32_t cur = (ch - c_begin) & 1u;
            const uint32_t nxt = cur ^ 1u;
            issue_chunk(ch + 1u, nxt);
            dense_cp_async_wait_compat<1>();
            __syncwarp();

            const uint32_t* wp = sw[warp][cur];
            const uint32_t col_base = ch * (TILES_PER_CHUNK << 4) + static_cast<uint32_t>(half << 3);
            #pragma unroll (T_CNT == 1 ? 8 : (T_CNT <= 4 ? 2 : 1))
            for (uint32_t t = 0u; t < TILES_PER_CHUNK; ++t) {
                uint32_t q0 = 0u, q1 = 0u;
                if constexpr (DMODE == 0)      dev::decode_fast_k8<true, 0>(fk8, half, wp, q0, q1);
                else if constexpr (DMODE == 1) dev::decode_fast_k8<true, 2>(fk8, half, wp, q0, q1);
                else if constexpr (DMODE == 2) dev::decode_fast_fq3p5(f35, half, wp, q0, q1);
                else if constexpr (DMODE == 3) dev::decode_fast_k8<false, 1>(fk8, half, wp, q0, q1);
                else if constexpr (DMODE == 4) dev::decode_fast_k10(fk10, half, k10_fb2, wp, q0, q1);
                else if constexpr (DMODE == 5) dev::decode_fast_fq6(fk8, half, wp, q0, q1);
                else if constexpr (DMODE == 7) dev::decode_fast_fq5p5(f55_pk, half, wp, q0, q1);
                else if constexpr (DMODE == 8) dev::decode_fast_fq5(fk8, half, wp, q0, q1);
                else                           dev::decode_half_row_hoisted(hc, wp, row_in_tile, half, q0, q1);
                wp += ww;
                const uint32_t col = col_base + (t << 4);
                #pragma unroll
                for (int c = 0; c < T_CNT; ++c) {
                    const int2 x2 = __ldg(reinterpret_cast<const int2*>(x_q + static_cast<size_t>(tok_m(c)) * K + col));
                    acc[c] = dp4a_s8(q0, x2.x, acc[c]);
                    acc[c] = dp4a_s8(q1, x2.y, acc[c]);
                }
            }
            __syncwarp();

            ++c_in_blk;
            if (c_in_blk == chunks_per_blk || ch + 1u == c_end) {
                const bool add_sum = (c_begin <= cur_blk * chunks_per_blk);
                #pragma unroll
                for (int c = 0; c < T_CNT; ++c) {
                    acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 1);
                    if (half == 0) {
                        const size_t bi = static_cast<size_t>(tok_m(c)) * n_blocks + cur_blk;
                        const float sc = x_scale[bi];
                        sd[c] += sc * static_cast<float>(acc[c]);
                        if (add_sum) ss[c] += sc * static_cast<float>(x_sum[bi]);
                    }
                    acc[c] = 0;
                }
                c_in_blk = 0u;
                ++cur_blk;
            }
        }
        dense_cp_async_wait_compat<0>();
    }

    if (half == 0) {
        #pragma unroll
        for (int c = 0; c < T_CNT; ++c) {
            s_sd[warp][c][row_in_tile] = sd[c];
            s_ss[warp][c][row_in_tile] = ss[c];
        }
    }
    __syncthreads();

    if (warp < active && half == 0) {
        float tot_sd = 0.0f;
        float tot_ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_sd += s_sd[w][warp][row_in_tile];
            tot_ss += s_ss[w][warp][row_in_tile];
        }
        const float val = (s_row[row] * unit) * (tot_sd - eff_centre * tot_ss);
        const size_t out_idx = static_cast<size_t>(m0 + warp) * static_cast<size_t>(N) + row;
        if (nks > 1u) {
            const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
            y_out[static_cast<size_t>(ks) * total + out_idx] = val;
        } else if (accumulate) {
            y_out[out_idx] += val;
        } else {
            y_out[out_idx] = val;
        }
    }
}

template <int T_CNT>
__global__ void __launch_bounds__(256, 2)
fitq_linear_decode_plain8_fast_kernel(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ s_row,
    float unit,
    float eff_centre,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t a8_blk,
    uint32_t n_blocks,
    uint32_t nks,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    float* __restrict__ y_out,
    int accumulate) {
    __shared__ float s_sd[8][T_CNT][16];
    __shared__ float s_ss[8][T_CNT][16];

    const uint32_t nt = N >> 4;
    const uint32_t ti = blockIdx.x;
    const uint32_t ks = blockIdx.y;
    const uint32_t m0 = blockIdx.z * static_cast<uint32_t>(T_CNT);
    if (ti >= nt || ks >= nks || m0 >= M) return;

    const uint32_t active = (M - m0 < static_cast<uint32_t>(T_CNT)) ? (M - m0) : static_cast<uint32_t>(T_CNT);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);

    const uint32_t n_chunks = K >> 6;  // 64-col chunks
    const uint32_t total_warps = nks * 8u;
    const uint32_t g_warp = ks * 8u + warp;
    const uint32_t c_begin = (g_warp * n_chunks) / total_warps;
    const uint32_t c_end   = ((g_warp + 1u) * n_chunks) / total_warps;

    float sd[T_CNT];
    float ss[T_CNT];
    #pragma unroll
    for (int c = 0; c < T_CNT; ++c) {
        sd[c] = 0.0f;
        ss[c] = 0.0f;
    }

    if (c_begin < c_end) {
        const uint32_t chunks_per_blk = a8_blk >> 6;
        auto tok_m = [&](int c) -> uint32_t {
            return m0 + ((static_cast<uint32_t>(c) < active) ? static_cast<uint32_t>(c) : 0u);
        };
        const uint8_t* w_row = weights + static_cast<size_t>(row) * static_cast<size_t>(K);
        int32_t acc[T_CNT];
        #pragma unroll
        for (int c = 0; c < T_CNT; ++c) acc[c] = 0;

        uint32_t cur_blk = c_begin / chunks_per_blk;
        uint32_t c_in_blk = c_begin - cur_blk * chunks_per_blk;

        for (uint32_t ch = c_begin; ch < c_end; ++ch) {
            const uint32_t col_base = (ch << 6) + static_cast<uint32_t>(half << 3);
            #pragma unroll (T_CNT <= 4 ? 4 : 1)
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint32_t col = col_base + (t << 4);
                const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(w_row + col));
                const uint32_t q0 = w2.x ^ 0x80808080u;
                const uint32_t q1 = w2.y ^ 0x80808080u;
                #pragma unroll
                for (int c = 0; c < T_CNT; ++c) {
                    const int2 x2 = __ldg(reinterpret_cast<const int2*>(x_q + static_cast<size_t>(tok_m(c)) * K + col));
                    acc[c] = dp4a_s8(q0, x2.x, acc[c]);
                    acc[c] = dp4a_s8(q1, x2.y, acc[c]);
                }
            }
            ++c_in_blk;
            if (c_in_blk == chunks_per_blk || ch + 1u == c_end) {
                const bool add_sum = (c_begin <= cur_blk * chunks_per_blk);
                #pragma unroll
                for (int c = 0; c < T_CNT; ++c) {
                    acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 1);
                    if (half == 0) {
                        const size_t bi = static_cast<size_t>(tok_m(c)) * n_blocks + cur_blk;
                        const float sc = x_scale[bi];
                        sd[c] += sc * static_cast<float>(acc[c]);
                        if (add_sum) ss[c] += sc * static_cast<float>(x_sum[bi]);
                    }
                    acc[c] = 0;
                }
                c_in_blk = 0u;
                ++cur_blk;
            }
        }
    }

    if (half == 0) {
        #pragma unroll
        for (int c = 0; c < T_CNT; ++c) {
            s_sd[warp][c][row_in_tile] = sd[c];
            s_ss[warp][c][row_in_tile] = ss[c];
        }
    }
    __syncthreads();

    if (warp < active && half == 0) {
        float tot_sd = 0.0f;
        float tot_ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_sd += s_sd[w][warp][row_in_tile];
            tot_ss += s_ss[w][warp][row_in_tile];
        }
        const float val = (s_row[row] * unit) * (tot_sd - eff_centre * tot_ss);
        const size_t out_idx = static_cast<size_t>(m0 + warp) * static_cast<size_t>(N) + row;
        if (nks > 1u) {
            const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
            y_out[static_cast<size_t>(ks) * total + out_idx] = val;
        } else if (accumulate) {
            y_out[out_idx] += val;
        } else {
            y_out[out_idx] = val;
        }
    }
}

template <int T_CNT>
bool launch_dense_decode_fast(
    const FitqDeviceMatrix& mat,
    float eff_centre,
    uint32_t M,
    uint32_t eff_blk,
    uint32_t n_blocks,
    FitqWorkspace& ws,
    float* y_rot_dst,
    bool inner_acc,
    cudaStream_t stream,
    std::string& err) {
    const uint32_t nt = mat.N >> 4;
    const uint32_t m_groups = (M + static_cast<uint32_t>(T_CNT) - 1u) / static_cast<uint32_t>(T_CNT);
    const bool fq2_8tile = (mat.code == FitqCode::Fq2) && ((mat.K & 127u) == 0u) && ((eff_blk & 127u) == 0u);
    const uint32_t n_chunks = fq2_8tile ? (mat.K >> 7) : (mat.K >> 6);

    uint32_t nks = 1u;
    if (nt * m_groups < 82u && n_chunks >= 16u) {
        const uint32_t want = (164u + nt * m_groups - 1u) / std::max<uint32_t>(1u, nt * m_groups);
        nks = std::min<uint32_t>(std::min<uint32_t>(want, 4u), n_chunks / 8u);
        if (nks == 0u) nks = 1u;
    }
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(mat.N);
    float* split_dst = y_rot_dst;
    if (nks > 1u) {
        if (!ws.ensure_gemm_i32(static_cast<size_t>(nks) * total, err)) return false;
        split_dst = reinterpret_cast<float*>(ws.d_acc_i32);
    }

    const dim3 grid(nt, nks, m_groups);
    const int acc_i = inner_acc ? 1 : 0;
    const uint8_t code_u8 = static_cast<uint8_t>(mat.code);

    if (mat.code == FitqCode::Plain8) {
        fitq_linear_decode_plain8_fast_kernel<T_CNT><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(mat.d_weights), mat.d_srow, mat.unit, eff_centre,
            M, mat.N, mat.K, eff_blk, n_blocks, nks, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, split_dst, acc_i);
        if (!cuda_check(cudaGetLastError(), "fitq_linear_decode_plain8_fast_kernel", err)) return false;
    } else {
        const auto* w32 = static_cast<const uint32_t*>(mat.d_weights);
        if (fq2_8tile) {
            fitq_linear_decode_a8_fast_kernel<T_CNT, 0><<<grid, 256, 0, stream>>>(
                code_u8, w32, mat.d_srow, mat.unit, eff_centre,
                M, mat.N, mat.K, eff_blk, n_blocks, nks, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, split_dst, acc_i);
        } else if (mat.code == FitqCode::Fq4) {
            fitq_linear_decode_a8_fast_kernel<T_CNT, 1><<<grid, 256, 0, stream>>>(
                code_u8, w32, mat.d_srow, mat.unit, eff_centre,
                M, mat.N, mat.K, eff_blk, n_blocks, nks, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, split_dst, acc_i);
        } else if (mat.code == FitqCode::Fq3p5) {
            fitq_linear_decode_a8_fast_kernel<T_CNT, 2><<<grid, 256, 0, stream>>>(
                code_u8, w32, mat.d_srow, mat.unit, eff_centre,
                M, mat.N, mat.K, eff_blk, n_blocks, nks, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, split_dst, acc_i);
        } else if (mat.code == FitqCode::Fq3) {
            fitq_linear_decode_a8_fast_kernel<T_CNT, 3><<<grid, 256, 0, stream>>>(
                code_u8, w32, mat.d_srow, mat.unit, eff_centre,
                M, mat.N, mat.K, eff_blk, n_blocks, nks, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, split_dst, acc_i);
        } else if (mat.code == FitqCode::Fq2p5 || mat.code == FitqCode::Fq4p5) {
            fitq_linear_decode_a8_fast_kernel<T_CNT, 4><<<grid, 256, 0, stream>>>(
                code_u8, w32, mat.d_srow, mat.unit, eff_centre,
                M, mat.N, mat.K, eff_blk, n_blocks, nks, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, split_dst, acc_i);
        } else if (mat.code == FitqCode::Fq6) {
            fitq_linear_decode_a8_fast_kernel<T_CNT, 5><<<grid, 256, 0, stream>>>(
                code_u8, w32, mat.d_srow, mat.unit, eff_centre,
                M, mat.N, mat.K, eff_blk, n_blocks, nks, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, split_dst, acc_i);
        } else if (mat.code == FitqCode::Fq5p5) {
            fitq_linear_decode_a8_fast_kernel<T_CNT, 7><<<grid, 256, 0, stream>>>(
                code_u8, w32, mat.d_srow, mat.unit, eff_centre,
                M, mat.N, mat.K, eff_blk, n_blocks, nks, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, split_dst, acc_i);
        } else if (mat.code == FitqCode::Fq5) {
            fitq_linear_decode_a8_fast_kernel<T_CNT, 8><<<grid, 256, 0, stream>>>(
                code_u8, w32, mat.d_srow, mat.unit, eff_centre,
                M, mat.N, mat.K, eff_blk, n_blocks, nks, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, split_dst, acc_i);
        } else {
            fitq_linear_decode_a8_fast_kernel<T_CNT, 6><<<grid, 256, 0, stream>>>(
                code_u8, w32, mat.d_srow, mat.unit, eff_centre,
                M, mat.N, mat.K, eff_blk, n_blocks, nks, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, split_dst, acc_i);
        }
        if (!cuda_check(cudaGetLastError(), "fitq_linear_decode_a8_fast_kernel", err)) return false;
    }
    if (nks > 1u) {
        fitq_splitk_reduce_f32_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256, 0, stream>>>(
            split_dst, y_rot_dst, total, nks, acc_i);
        return cuda_check(cudaGetLastError(), "fitq_splitk_reduce_f32_kernel", err);
    }
    return true;
}

__device__ __forceinline__ void dense_fwht128_warp(float& v0, float& v1, float& v2, float& v3) {
    const float a = v0 + v1, b = v0 - v1, c = v2 + v3, d = v2 - v3;
    v0 = a + c; v2 = a - c; v1 = b + d; v3 = b - d;
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, step);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, step);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, step);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, step);
        const bool hi = (threadIdx.x & step) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

// Fused FP16/BF16 -> optional sign_in + FWHT-128 -> normative block-128 A8 quantization (1 warp per 128-element block).
template <int IS_BF16>
__global__ void __launch_bounds__(128, 4)
fitq_rot128_a8_16_kernel(
    const uint16_t* __restrict__ x_in,
    const uint32_t* __restrict__ sign_in,
    uint32_t M,
    uint32_t K,
    uint32_t ldx,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum) {
    const uint32_t n_blk = K >> 7;
    const uint32_t bid = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (bid >= M * n_blk) return;
    const uint32_t m = bid / n_blk;
    const uint32_t b = bid - m * n_blk;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = (b << 7) + (lane << 2);

    const uint2 raw = *reinterpret_cast<const uint2*>(x_in + static_cast<size_t>(m) * ldx + col);
    float2 f01, f23;
    if constexpr (IS_BF16 != 0) {
        f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    } else {
        f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    }
    float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
    if (sign_in != nullptr) {
        const uint32_t sw = sign_in[col >> 5];
        const uint32_t sh = col & 31u;
        if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
        if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
        if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
        if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
    }
    dense_fwht128_warp(v0, v1, v2, v3);

    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
    if (mx < 1e-8f) mx = 1e-8f;
    const float sc = mx / 127.0f;
    const float inv = 127.0f / mx;

    int q0 = __float2int_rn(v0 * inv);
    int q1 = __float2int_rn(v1 * inv);
    int q2 = __float2int_rn(v2 * inv);
    int q3 = __float2int_rn(v3 * inv);
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));
    q2 = max(-127, min(127, q2));
    q3 = max(-127, min(127, q3));
    const uint32_t pk =
        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    *reinterpret_cast<uint32_t*>(x_q + static_cast<size_t>(m) * K + col) = pk;

    int32_t sm = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, s);
    if (lane == 0u) {
        x_scale[bid] = sc;
        x_sum[bid] = sm;
    }
}

// Convert FP16 or BF16 [M, ldx] to compact FP32 [M, K] (fallback for non-128 rot_in or whole-token A8).
template <int IS_BF16>
__global__ void __launch_bounds__(256, 2)
fitq_convert_16_to_f32_kernel(
    const uint16_t* __restrict__ x_in,
    float* __restrict__ x_out,
    uint32_t M,
    uint32_t K,
    uint32_t ldx) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t m = static_cast<uint32_t>(idx / K);
    const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * K);
    const uint16_t raw = x_in[static_cast<size_t>(m) * ldx + c];
    if constexpr (IS_BF16 != 0) {
        x_out[idx] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
    } else {
        x_out[idx] = __half2float(*reinterpret_cast<const __half*>(&raw));
    }
}

// Register-only fused FWHT-128 output unrotation + sign_out + optional output_mask -> FP16/BF16 [M, ldy].
// Eliminates the FP32 unrotate DRAM round-trip and separate FP32->FP16/BF16 conversion launch.
template <int IS_BF16>
__global__ void __launch_bounds__(128, 8)
fitq_unrot128_f32_to_16_kernel(
    const float* __restrict__ in,
    uint16_t* __restrict__ out,
    uint32_t M,
    uint32_t N,
    uint32_t ldy,
    uint32_t n_blocks,
    const uint32_t* __restrict__ signs,
    const uint32_t* __restrict__ output_mask,
    int accumulate) {
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gblk = blockIdx.x * 4u + warp_in_blk;
    if (gblk >= M * n_blocks) return;

    const uint32_t row = gblk / n_blocks;
    const uint32_t blk = gblk - row * n_blocks;
    const uint32_t col_base = blk * 128u;
    const uint32_t off = lane * 4u;
    const size_t src_idx = static_cast<size_t>(row) * static_cast<size_t>(N) + col_base + off;

    const float4 vf = *reinterpret_cast<const float4*>(in + src_idx);
    float v0 = vf.x, v1 = vf.y, v2 = vf.z, v3 = vf.w;
    dense_fwht128_warp(v0, v1, v2, v3);

    const uint32_t gc = col_base + off;
    if (signs != nullptr) {
        const uint32_t sw = signs[gc >> 5];
        const uint32_t sh = gc & 31u;
        if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
        if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
        if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
        if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
    }
    if (output_mask != nullptr) {
        const uint32_t mw = output_mask[gc >> 5];
        const uint32_t sh = gc & 31u;
        if (((mw >> (sh + 0u)) & 1u) == 0u) v0 = 0.0f;
        if (((mw >> (sh + 1u)) & 1u) == 0u) v1 = 0.0f;
        if (((mw >> (sh + 2u)) & 1u) == 0u) v2 = 0.0f;
        if (((mw >> (sh + 3u)) & 1u) == 0u) v3 = 0.0f;
    }

    uint2* dst = reinterpret_cast<uint2*>(out + static_cast<size_t>(row) * static_cast<size_t>(ldy) + gc);
    if constexpr (IS_BF16 != 0) {
        if (accumulate) {
            const uint2 prev = *dst;
            const float2 p01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&prev.x));
            const float2 p23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&prev.y));
            v0 += p01.x; v1 += p01.y; v2 += p23.x; v3 += p23.y;
        }
        const __nv_bfloat162 b01 = make_bfloat162(__float2bfloat16(v0), __float2bfloat16(v1));
        const __nv_bfloat162 b23 = make_bfloat162(__float2bfloat16(v2), __float2bfloat16(v3));
        uint2 pk;
        memcpy(&pk.x, &b01, 4);
        memcpy(&pk.y, &b23, 4);
        *dst = pk;
    } else {
        if (accumulate) {
            const uint2 prev = *dst;
            const float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&prev.x));
            const float2 p23 = __half22float2(*reinterpret_cast<const __half2*>(&prev.y));
            v0 += p01.x; v1 += p01.y; v2 += p23.x; v3 += p23.y;
        }
        const __half2 h01 = make_half2(__float2half_rn(v0), __float2half_rn(v1));
        const __half2 h23 = make_half2(__float2half_rn(v2), __float2half_rn(v3));
        uint2 pk;
        memcpy(&pk.x, &h01, 4);
        memcpy(&pk.y, &h23, 4);
        *dst = pk;
    }
}

// Convert compact FP32 [M, N] to FP16 or BF16 [M, ldy] (with optional accumulation).
template <int IS_BF16>
__global__ void __launch_bounds__(256, 2)
fitq_convert_f32_to_16_kernel(
    const float* __restrict__ y_in,
    uint16_t* __restrict__ y_out,
    uint32_t M,
    uint32_t N,
    uint32_t ldy,
    int accumulate) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t m = static_cast<uint32_t>(idx / N);
    const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * N);
    const size_t dst_idx = static_cast<size_t>(m) * ldy + c;
    float v = y_in[idx];
    if constexpr (IS_BF16 != 0) {
        if (accumulate) {
            const uint16_t prev = y_out[dst_idx];
            v += __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&prev));
        }
        const __nv_bfloat16 b = __float2bfloat16(v);
        uint16_t bits = 0;
        memcpy(&bits, &b, 2);
        y_out[dst_idx] = bits;
    } else {
        if (accumulate) {
            const uint16_t prev = y_out[dst_idx];
            v += __half2float(*reinterpret_cast<const __half*>(&prev));
        }
        const __half h = __float2half_rn(v);
        uint16_t bits = 0;
        memcpy(&bits, &h, 2);
        y_out[dst_idx] = bits;
    }
}

// 4-warp 2x2 BN=128 BM=64 4-stage K32 Ampere INT8 Tensor Core dense kernel.
// Zero spills, 3 CTAs/SM (25,856 B smem), exact block-128 (or whole-token) A8 rescaling in registers,
// and optional fused rot_out == 128 FWHT + sign_out in the shared-memory epilogue.
struct FitqDenseTcSmem {
    union {
        struct {
            alignas(16) int8_t a[4][128][32];  // 16,384 B
            alignas(16) int8_t x[4][64][32];   //  8,192 B
        } main;
        alignas(16) float ep[32][132];         // 16,896 B
    } u;
    float sc[2][64];
    float sum_a[64];
    float srow[128];
};

// OUT_FMT: 0 = FP32, 1 = FP16, 2 = BF16.
template <int FUSED_ROT_OUT, int OUT_FMT>
__global__ void __launch_bounds__(128, 3)
fitq_linear_prefill_i8_tc_kernel(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ s_row,
    float unit,
    float eff_centre,
    const uint32_t* __restrict__ sign_out,
    const uint32_t* __restrict__ output_mask,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t n_a8_blk,
    uint32_t ldy,
    int accumulate,
    void* __restrict__ y_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ uint8_t raw[];
    FitqDenseTcSmem& S = *reinterpret_cast<FitqDenseTcSmem*>(raw);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wn = warp >> 1;
    const uint32_t wm = warp & 1u;

    const uint32_t n_tiles = N >> 7;
    const uint32_t m_tiles = (M + 63u) >> 6;
    constexpr uint32_t kGrp = 8u;
    const uint32_t bid = blockIdx.x;
    const uint32_t tiles_per_grp = kGrp * m_tiles;
    const uint32_t grp = bid / tiles_per_grp;
    const uint32_t rem = bid - grp * tiles_per_grp;
    const uint32_t first_n = grp * kGrp;
    const uint32_t grp_w = (n_tiles - first_n < kGrp) ? (n_tiles - first_n) : kGrp;
    const uint32_t bn = first_n + (rem % grp_w);
    const uint32_t bm = rem / grp_w;

    const uint32_t col0 = bn * 128u;
    const uint32_t m0_blk = bm * 64u;
    if (m0_blk >= M || col0 >= N) return;
    const int m_cnt = (M - m0_blk < 64u) ? static_cast<int>(M - m0_blk) : 64;
    if (threadIdx.x < 64u) S.sum_a[threadIdx.x] = 0.0f;
    S.srow[threadIdx.x] = s_row[col0 + threadIdx.x] * unit;
    __syncthreads();

    const uint32_t n_k128 = K >> 7;
    const uint32_t n_k32 = K >> 5;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t a_row = lane & 15u;
    const uint32_t a_c = lane >> 4;
    const uint32_t b_rl = ((lane >> 4) << 3) | (lane & 7u);
    const uint32_t b_c = (lane >> 3) & 1u;
    const uint32_t lr = threadIdx.x >> 1;
    const uint32_t lc = threadIdx.x & 1u;
    const uint32_t lcs = lc ^ ((lr >> 2) & 1u);
    float acc[4][4][4] = {};

    auto pf = [&](uint32_t k32, uint32_t st) {
        if (k32 < n_k32) {
            const size_t ko = static_cast<size_t>(k32) << 5;
            dense_cp_async_16(&S.u.main.a[st][lr][lcs << 4],
                              w_i8 + static_cast<size_t>(col0 + lr) * K + ko + (lc << 4));
            dense_cp_async_16(&S.u.main.a[st][lr + 64u][lcs << 4],
                              w_i8 + static_cast<size_t>(col0 + lr + 64u) * K + ko + (lc << 4));
            if (static_cast<int>(lr) < m_cnt) {
                dense_cp_async_16(&S.u.main.x[st][lr][lcs << 4],
                                  x_q + static_cast<size_t>(m0_blk + lr) * K + ko + (lc << 4));
            } else {
                *reinterpret_cast<uint4*>(&S.u.main.x[st][lr][lcs << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dense_cp_async_commit();
    };
    auto lmeta = [&](uint32_t kb, uint32_t st) {
        if (threadIdx.x < 64u) {
            const uint32_t r = (static_cast<int>(threadIdx.x) < m_cnt) ? (m0_blk + threadIdx.x) : m0_blk;
            if (n_a8_blk == 1u) {
                if (kb == 0u) {
                    const float sc = x_scale[r];
                    S.sc[0][threadIdx.x] = sc;
                    S.sc[1][threadIdx.x] = sc;
                    S.sum_a[threadIdx.x] = sc * static_cast<float>(x_sum[r]);
                }
            } else {
                const size_t bi = static_cast<size_t>(r) * n_a8_blk + kb;
                const float sc = x_scale[bi];
                S.sc[st][threadIdx.x] = sc;
                S.sum_a[threadIdx.x] += sc * static_cast<float>(x_sum[bi]);
            }
        }
    };

    pf(0u, 0u);
    pf(1u, 1u);
    pf(2u, 2u);
    lmeta(0u, 0u);
    dense_cp_async_wait<2>();
    __syncthreads();

    const uint32_t m_base = wm * 32u;
    const uint32_t r0 = m_base + b_rl;
    const uint32_t r1 = r0 + 16u;
    const uint32_t ar0 = wn * 64u + a_row;
    const uint32_t bcs0 = (b_c ^ ((r0 >> 2) & 1u)) << 4;
    const uint32_t bcs1 = (b_c ^ ((r1 >> 2) & 1u)) << 4;
    const uint32_t acs = (a_c ^ ((a_row >> 2) & 1u)) << 4;

    for (uint32_t kb = 0u; kb < n_k128; ++kb) {
        const uint32_t ms = kb & 1u;
        int32_t c[4][4][4] = {};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t k32 = kb * 4u + ks;
            const uint32_t st_rd = ks;
            const uint32_t st_wr = (ks + 3u) & 3u;
            pf(k32 + 3u, st_wr);
            if (ks == 3u && kb + 1u < n_k128) lmeta(kb + 1u, ms ^ 1u);

            uint32_t b00, b10, b01, b11, b02, b12, b03, b13;
            uint32_t a0, a1, a2, a3, na0, na1, na2, na3;
            dense_ldmatrix_x4(b00, b10, b01, b11, &S.u.main.x[st_rd][r0][bcs0]);
            dense_ldmatrix_x4(b02, b12, b03, b13, &S.u.main.x[st_rd][r1][bcs1]);
            dense_ldmatrix_x4(a0, a1, a2, a3, &S.u.main.a[st_rd][ar0][acs]);
            #pragma unroll
            for (int nl = 0; nl < 4; ++nl) {
                if (nl < 3) {
                    dense_ldmatrix_x4(na0, na1, na2, na3, &S.u.main.a[st_rd][ar0 + (nl + 1) * 16u][acs]);
                }
                dense_mma_m16n8k32_s8(c[nl][0][0], c[nl][0][1], c[nl][0][2], c[nl][0][3], a0, a1, a2, a3, b00, b10);
                dense_mma_m16n8k32_s8(c[nl][1][0], c[nl][1][1], c[nl][1][2], c[nl][1][3], a0, a1, a2, a3, b01, b11);
                dense_mma_m16n8k32_s8(c[nl][2][0], c[nl][2][1], c[nl][2][2], c[nl][2][3], a0, a1, a2, a3, b02, b12);
                dense_mma_m16n8k32_s8(c[nl][3][0], c[nl][3][1], c[nl][3][2], c[nl][3][3], a0, a1, a2, a3, b03, b13);
                if (nl < 3) {
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3;
                }
            }
            dense_cp_async_wait<2>();
            __syncthreads();
        }
        #pragma unroll
        for (int nl = 0; nl < 4; ++nl) {
            #pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                const float2 sc = *reinterpret_cast<const float2*>(&S.sc[ms][m_base + ng * 8u + (t << 1)]);
                acc[nl][ng][0] += sc.x * static_cast<float>(c[nl][ng][0]);
                acc[nl][ng][1] += sc.y * static_cast<float>(c[nl][ng][1]);
                acc[nl][ng][2] += sc.x * static_cast<float>(c[nl][ng][2]);
                acc[nl][ng][3] += sc.y * static_cast<float>(c[nl][ng][3]);
            }
        }
    }
    dense_cp_async_wait<0>();
    __syncthreads();

    float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
    if constexpr (FUSED_ROT_OUT != 0) {
        if (sign_out != nullptr) {
            const uint32_t s_word = sign_out[(col0 + lane * 4u) >> 5];
            const uint32_t s_sh = (lane * 4u) & 31u;
            if ((s_word >> (s_sh + 0u)) & 1u) s0 = -1.0f;
            if ((s_word >> (s_sh + 1u)) & 1u) s1 = -1.0f;
            if ((s_word >> (s_sh + 2u)) & 1u) s2 = -1.0f;
            if ((s_word >> (s_sh + 3u)) & 1u) s3 = -1.0f;
        }
    }
    if (output_mask != nullptr) {
        const uint32_t m_word = output_mask[(col0 + lane * 4u) >> 5];
        const uint32_t m_sh = (lane * 4u) & 31u;
        if (((m_word >> (m_sh + 0u)) & 1u) == 0u) s0 = 0.0f;
        if (((m_word >> (m_sh + 1u)) & 1u) == 0u) s1 = 0.0f;
        if (((m_word >> (m_sh + 2u)) & 1u) == 0u) s2 = 0.0f;
        if (((m_word >> (m_sh + 3u)) & 1u) == 0u) s3 = 0.0f;
    }
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int pb = pass * 32;
        const int pc = (m_cnt - pb < 32) ? (m_cnt - pb) : 32;
        if (pc <= 0) break;
        if (static_cast<int>(wm) == pass) {
            #pragma unroll
            for (int nl = 0; nl < 4; ++nl) {
                const uint32_t rr0 = wn * 64u + nl * 16u + g;
                const uint32_t rr1 = rr0 + 8u;
                const float sr0 = S.srow[rr0];
                const float sr1 = S.srow[rr1];
                #pragma unroll
                for (int ng = 0; ng < 4; ++ng) {
                    const int ml0 = ng * 8 + (t << 1);
                    const float2 sa = *reinterpret_cast<const float2*>(&S.sum_a[pb + ml0]);
                    S.u.ep[ml0][rr0]     = sr0 * (acc[nl][ng][0] - eff_centre * sa.x);
                    S.u.ep[ml0][rr1]     = sr1 * (acc[nl][ng][2] - eff_centre * sa.x);
                    S.u.ep[ml0 + 1][rr0] = sr0 * (acc[nl][ng][1] - eff_centre * sa.y);
                    S.u.ep[ml0 + 1][rr1] = sr1 * (acc[nl][ng][3] - eff_centre * sa.y);
                }
            }
        }
        __syncthreads();
        for (int r = static_cast<int>(warp); r < pc; r += 4) {
            float4 v = *reinterpret_cast<const float4*>(&S.u.ep[r][lane * 4u]);
            if constexpr (FUSED_ROT_OUT != 0) {
                dense_fwht128_warp(v.x, v.y, v.z, v.w);
                v.x *= s0; v.y *= s1; v.z *= s2; v.w *= s3;
            } else if (output_mask != nullptr) {
                v.x *= s0; v.y *= s1; v.z *= s2; v.w *= s3;
            }
            const size_t dst_elem = static_cast<size_t>(m0_blk + pb + r) * ldy + col0 + lane * 4u;
            if constexpr (OUT_FMT == 0) {
                float4* dst = reinterpret_cast<float4*>(static_cast<float*>(y_out) + dst_elem);
                if (accumulate) {
                    const float4 prev = *dst;
                    v.x += prev.x; v.y += prev.y; v.z += prev.z; v.w += prev.w;
                }
                *dst = v;
            } else if constexpr (OUT_FMT == 2) {
                uint2* dst = reinterpret_cast<uint2*>(static_cast<uint16_t*>(y_out) + dst_elem);
                if (accumulate) {
                    const uint2 prev = *dst;
                    const float2 p01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&prev.x));
                    const float2 p23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&prev.y));
                    v.x += p01.x; v.y += p01.y; v.z += p23.x; v.w += p23.y;
                }
                const __nv_bfloat162 b01 = make_bfloat162(__float2bfloat16(v.x), __float2bfloat16(v.y));
                const __nv_bfloat162 b23 = make_bfloat162(__float2bfloat16(v.z), __float2bfloat16(v.w));
                uint2 pk;
                memcpy(&pk.x, &b01, 4);
                memcpy(&pk.y, &b23, 4);
                *dst = pk;
            } else {
                uint2* dst = reinterpret_cast<uint2*>(static_cast<uint16_t*>(y_out) + dst_elem);
                if (accumulate) {
                    const uint2 prev = *dst;
                    const float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&prev.x));
                    const float2 p23 = __half22float2(*reinterpret_cast<const __half2*>(&prev.y));
                    v.x += p01.x; v.y += p01.y; v.z += p23.x; v.w += p23.y;
                }
                const __half2 h01 = make_half2(__float2half_rn(v.x), __float2half_rn(v.y));
                const __half2 h23 = make_half2(__float2half_rn(v.z), __float2half_rn(v.w));
                uint2 pk;
                memcpy(&pk.x, &h01, 4);
                memcpy(&pk.y, &h23, 4);
                *dst = pk;
            }
        }
        if (pass == 0) __syncthreads();
    }
#else
    (void) w_i8; (void) s_row; (void) unit; (void) eff_centre; (void) sign_out; (void) output_mask;
    (void) x_q; (void) x_scale; (void) x_sum; (void) M; (void) N; (void) K;
    (void) n_a8_blk; (void) ldy; (void) accumulate; (void) y_out;
#endif
}

bool fitq_dense_tc_arch_ok() {
    static const bool ok = []() {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return maj >= 8;
    }();
    return ok;
}

template <int OUT_FMT>
bool launch_dense_prefill_i8_tc(
    const FitqDeviceMatrix& mat,
    int w_words,
    uint32_t xor_mask,
    float eff_centre,
    uint32_t n_blocks,
    uint32_t M,
    uint32_t ldy,
    bool fused_rot_out,
    bool accumulate,
    FitqWorkspace& ws,
    void* d_y_out,
    cudaStream_t stream,
    std::string& err) {
    if (!ws.ensure_unpack(static_cast<size_t>(mat.N) * static_cast<size_t>(mat.K), err)) return false;
    const uint32_t ntiles = (mat.N >> 4) * (mat.K >> 4);
    fitq_unpack_chunk_to_i8_kernel<<<(ntiles + 3u) / 4u, 128, 0, stream>>>(
        static_cast<uint8_t>(mat.code), w_words, xor_mask, mat.d_weights,
        0u, mat.N, mat.K, ws.d_w_i8);
    if (!cuda_check(cudaGetLastError(), "fitq_unpack_chunk_to_i8_kernel(tc)", err)) return false;

    const uint32_t grid = (mat.N >> 7) * ((M + 63u) >> 6);
    const size_t smem = sizeof(FitqDenseTcSmem);
    if (fused_rot_out) {
        fitq_linear_prefill_i8_tc_kernel<1, OUT_FMT><<<grid, 128, smem, stream>>>(
            ws.d_w_i8, mat.d_srow, mat.unit, eff_centre, mat.d_sign_out, mat.d_output_mask,
            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, M, mat.N, mat.K,
            n_blocks, ldy, accumulate ? 1 : 0, d_y_out);
    } else {
        fitq_linear_prefill_i8_tc_kernel<0, OUT_FMT><<<grid, 128, smem, stream>>>(
            ws.d_w_i8, mat.d_srow, mat.unit, eff_centre, nullptr, mat.d_output_mask,
            ws.d_x_q, ws.d_x_scale, ws.d_x_sum, M, mat.N, mat.K,
            n_blocks, ldy, accumulate ? 1 : 0, d_y_out);
    }
    return cuda_check(cudaGetLastError(), "fitq_linear_prefill_i8_tc_kernel", err);
}

// Prefill block epilogue: adds x_scale[m, b] * (float(acc_i32[m, r_local]) - eff_centre * float(x_sum[m, b]))
// scaled by s_row[row_begin + r_local] * unit into y_out[m, row_begin + r_local].
__global__ void __launch_bounds__(256, 2)
fitq_prefill_block_epilogue_kernel(
    const int32_t* __restrict__ acc_i32,
    const float* __restrict__ s_row,
    float unit,
    float eff_centre,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    uint32_t M,
    uint32_t N,
    uint32_t row_begin,
    uint32_t chunk_n,
    uint32_t n_blocks,
    uint32_t blk_idx,
    int overwrite,
    float* __restrict__ y_out) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(chunk_n);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t m = static_cast<uint32_t>(idx / chunk_n);
    const uint32_t r_local = static_cast<uint32_t>(idx - static_cast<size_t>(m) * chunk_n);
    const uint32_t r_global = row_begin + r_local;

    const size_t sb_idx = static_cast<size_t>(m) * static_cast<size_t>(n_blocks) + blk_idx;
    const float sc = x_scale[sb_idx];
    const float sum_a = static_cast<float>(x_sum[sb_idx]);
    const float dot = static_cast<float>(acc_i32[idx]);
    const float contrib = (s_row[r_global] * unit) * (sc * (dot - eff_centre * sum_a));

    const size_t out_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + r_global;
    if (overwrite) y_out[out_idx] = contrib;
    else y_out[out_idx] += contrib;
}

__global__ void __launch_bounds__(256, 2)
fitq_add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

}  // namespace

bool fitq_linear_forward_f32(
    const FitqDeviceMatrix& mat,
    FitqWorkspace& ws,
    const float* d_x_in,
    float* d_y_out,
    uint32_t M,
    bool pre_quantized,
    bool accumulate,
    cudaStream_t stream,
    std::string& err) {
    if (M == 0) return true;
    if (mat.d_weights == nullptr || mat.d_srow == nullptr || d_y_out == nullptr ||
        (!pre_quantized && d_x_in == nullptr)) {
        err = "fitq_linear_forward_f32: null pointer";
        return false;
    }
    const int w_words = dev::tile_words_for_code(static_cast<uint8_t>(mat.code));
    if (w_words <= 0) {
        err = "fitq_linear_forward_f32: unsupported FitqCode";
        return false;
    }

    const uint32_t eff_blk = (mat.rot_in > 1u)
        ? static_cast<uint32_t>(strata::quant::fitq::effective_a8_block_size(mat.K, mat.a8_block_size))
        : 0u;
    if (mat.rot_in > 1u && (eff_blk == 0u || (mat.K % eff_blk) != 0u)) {
        err = "fitq_linear_forward_f32: invalid effective A8 block size";
        return false;
    }

    const bool use_tc_prefill =
        (mat.rot_in > 1u) && (M > 32u) && fitq_dense_tc_arch_ok() &&
        ((mat.N & 127u) == 0u) && ((mat.K & 127u) == 0u) &&
        (mat.rot_out == 1u || mat.rot_out == 128u) &&
        (eff_blk == 128u || eff_blk == mat.K);

    // Output destination before optional rot_out unrotation / output_mask (fused directly when use_tc_prefill runs)
    float* y_rot_dst = d_y_out;
    bool need_out_tmp = ((mat.rot_out > 1u || mat.d_output_mask != nullptr) && accumulate && !use_tc_prefill);
    if (need_out_tmp) {
        if (!ws.ensure_out_tmp(static_cast<size_t>(M) * static_cast<size_t>(mat.N), err)) return false;
        y_rot_dst = ws.d_y_tmp;
    }
    const bool inner_acc = accumulate && !need_out_tmp;

    // Case 1: Unrotated tensor (rot_in == 1) -> exact A16/FP32 per FORMAT.md section 4.
    if (mat.rot_in == 1u) {
        if (d_x_in == nullptr) {
            err = "fitq_linear_forward_f32: rot_in==1 requires d_x_in";
            return false;
        }
        const uint32_t nt = mat.N >> 4;
        const dim3 grid(M, (nt + 3u) / 4u, 1u);
        fitq_linear_unrotated_f32_kernel<<<grid, 128, 0, stream>>>(
            static_cast<uint8_t>(mat.code), w_words, mat.d_weights, mat.d_srow,
            mat.unit, mat.centre, M, mat.N, mat.K, d_x_in, y_rot_dst, inner_acc ? 1 : 0);
        if (!cuda_check(cudaGetLastError(), "fitq_linear_unrotated_f32_kernel", err)) return false;
    } else {
        // Rotated tensor (rot_in > 1): dynamic block-A8 quantization + INT8 dot + factored centre.
        const uint32_t n_blocks = mat.K / eff_blk;
        if (!ws.ensure_act(M, mat.K, eff_blk, err)) return false;

        if (!pre_quantized) {
            if (!fitq_rotate_quantize_a8_f32(
                    d_x_in, M, mat.K, mat.rot_in, mat.d_sign_in, mat.a8_block_size,
                    ws.d_x_rot, ws.d_x_q, ws.d_x_scale, ws.d_x_sum, stream, err)) {
                return false;
            }
        }

        const uint32_t xor_mask = mat.needs_s8_bias ? 0x80808080u : 0u;
        const float eff_centre = mat.needs_s8_bias ? (mat.centre - 128.0f) : mat.centre;

        if (M <= 32u) {
            if ((mat.K & 63u) == 0u && (eff_blk & 63u) == 0u) {
                const bool ok = (M == 1u)
                    ? launch_dense_decode_fast<1>(mat, eff_centre, M, eff_blk, n_blocks, ws, y_rot_dst, inner_acc, stream, err)
                    : (M <= 4u)
                        ? launch_dense_decode_fast<4>(mat, eff_centre, M, eff_blk, n_blocks, ws, y_rot_dst, inner_acc, stream, err)
                        : launch_dense_decode_fast<8>(mat, eff_centre, M, eff_blk, n_blocks, ws, y_rot_dst, inner_acc, stream, err);
                if (!ok) return false;
            } else {
                // General fallback decode path for non-64-aligned K or a8_blk.
                const uint32_t nt = mat.N >> 4;
                const uint32_t row_ctas = (nt + 3u) / 4u;
                uint32_t nks = 1u;
                if (n_blocks >= 2u && row_ctas * M < 64u) {
                    nks = std::min<uint32_t>(n_blocks, std::max<uint32_t>(1u, 82u / std::max<uint32_t>(1u, row_ctas * M)));
                    nks = std::min<uint32_t>(nks, 8u);
                }
                const size_t total = static_cast<size_t>(M) * static_cast<size_t>(mat.N);
                float* split_dst = y_rot_dst;
                if (nks > 1u) {
                    if (!ws.ensure_gemm_i32(static_cast<size_t>(nks) * total, err)) return false;
                    split_dst = reinterpret_cast<float*>(ws.d_acc_i32);
                }
                const dim3 grid(row_ctas, nks, M);
                fitq_linear_decode_a8_kernel<<<grid, 128, 0, stream>>>(
                    static_cast<uint8_t>(mat.code), w_words, xor_mask, mat.d_weights, mat.d_srow,
                    mat.unit, eff_centre, M, mat.N, mat.K, eff_blk, n_blocks, nks,
                    ws.d_x_q, ws.d_x_scale, ws.d_x_sum, split_dst, inner_acc ? 1 : 0);
                if (!cuda_check(cudaGetLastError(), "fitq_linear_decode_a8_kernel", err)) return false;
                if (nks > 1u) {
                    fitq_splitk_reduce_f32_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256, 0, stream>>>(
                        split_dst, y_rot_dst, total, nks, inner_acc ? 1 : 0);
                    if (!cuda_check(cudaGetLastError(), "fitq_splitk_reduce_f32_kernel", err)) return false;
                }
            }
        } else if (use_tc_prefill) {
            return launch_dense_prefill_i8_tc<0>(
                mat, w_words, xor_mask, eff_centre, n_blocks, M, mat.N,
                mat.rot_out == 128u, accumulate, ws, d_y_out, stream, err);
        } else {
            // General prefill fallback (M > 32): chunked unpack to int8 + cuBLAS INT8 Tensor Core GEMM.
            if (!ws.init(err)) return false;
            if (cublasSetStream(ws.cublas(), stream) != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSetStream failed";
                return false;
            }
            constexpr uint32_t kMaxChunkN = 4096u;
            const uint32_t chunk_cap = std::min<uint32_t>(mat.N, kMaxChunkN);
            if (!ws.ensure_unpack(static_cast<size_t>(chunk_cap) * static_cast<size_t>(mat.K), err)) return false;
            if (!ws.ensure_gemm_i32(static_cast<size_t>(M) * static_cast<size_t>(chunk_cap), err)) return false;

            const int32_t alpha = 1;
            const int32_t beta = 0;

            for (uint32_t row_begin = 0; row_begin < mat.N; row_begin += chunk_cap) {
                const uint32_t chunk_n = std::min<uint32_t>(chunk_cap, mat.N - row_begin);
                const uint32_t ntiles = (chunk_n >> 4) * (mat.K >> 4);
                fitq_unpack_chunk_to_i8_kernel<<<(ntiles + 3u) / 4u, 128, 0, stream>>>(
                    static_cast<uint8_t>(mat.code), w_words, xor_mask, mat.d_weights,
                    row_begin, chunk_n, mat.K, ws.d_w_i8);
                if (!cuda_check(cudaGetLastError(), "fitq_unpack_chunk_to_i8_kernel", err)) return false;

                for (uint32_t b = 0; b < n_blocks; ++b) {
                    const uint32_t col_off = b * eff_blk;
                    const cublasStatus_t cst = cublasGemmEx(
                        ws.cublas(),
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        static_cast<int>(chunk_n),
                        static_cast<int>(M),
                        static_cast<int>(eff_blk),
                        &alpha,
                        ws.d_w_i8 + col_off, CUDA_R_8I, static_cast<int>(mat.K),
                        ws.d_x_q + col_off, CUDA_R_8I, static_cast<int>(mat.K),
                        &beta,
                        ws.d_acc_i32, CUDA_R_32I, static_cast<int>(chunk_n),
                        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (cst != CUBLAS_STATUS_SUCCESS) {
                        err = "cublasGemmEx INT8 failed (status " + std::to_string(static_cast<int>(cst)) + ")";
                        return false;
                    }

                    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(chunk_n);
                    const int overwrite = (b == 0u && !inner_acc) ? 1 : 0;
                    fitq_prefill_block_epilogue_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256, 0, stream>>>(
                        ws.d_acc_i32, mat.d_srow, mat.unit, eff_centre,
                        ws.d_x_scale, ws.d_x_sum, M, mat.N, row_begin, chunk_n,
                        n_blocks, b, overwrite, y_rot_dst);
                    if (!cuda_check(cudaGetLastError(), "fitq_prefill_block_epilogue_kernel", err)) return false;
                }
            }
        }
    }

    if (mat.rot_out > 1u || mat.d_output_mask != nullptr) {
        if (!fitq_unrotate_f32(y_rot_dst, y_rot_dst, M, mat.N, mat.rot_out,
                               mat.rot_out > 1u ? mat.d_sign_out : nullptr,
                               stream, err, mat.d_output_mask)) {
            return false;
        }
        if (need_out_tmp) {
            const size_t n = static_cast<size_t>(M) * static_cast<size_t>(mat.N);
            fitq_add_f32_kernel<<<static_cast<uint32_t>((n + 255u) / 256u), 256, 0, stream>>>(
                d_y_out, y_rot_dst, n);
            if (!cuda_check(cudaGetLastError(), "fitq_add_f32_kernel", err)) return false;
        }
    }
    return true;
}

bool fitq_linear_forward_f16_to_f32(
    const FitqDeviceMatrix& mat,
    FitqWorkspace& ws,
    const uint16_t* d_x_in,
    float* d_y_out,
    uint32_t M,
    uint32_t ldx,
    uint32_t ldy,
    bool x_is_bf16,
    bool accumulate,
    cudaStream_t stream,
    std::string& err) {
    if (M == 0u) return true;
    if (mat.d_weights == nullptr || mat.d_srow == nullptr || d_x_in == nullptr || d_y_out == nullptr) {
        err = "fitq_linear_forward_f16_to_f32: null pointer";
        return false;
    }
    const int w_words = dev::tile_words_for_code(static_cast<uint8_t>(mat.code));
    if (w_words <= 0) {
        err = "fitq_linear_forward_f16_to_f32: unsupported FitqCode";
        return false;
    }
    const uint32_t eff_ldx = (ldx > 0u) ? ldx : mat.K;
    const uint32_t eff_ldy = (ldy > 0u) ? ldy : mat.N;
    const uint32_t eff_blk = static_cast<uint32_t>(
        strata::quant::fitq::effective_a8_block_size(mat.K, mat.a8_block_size));

    // Fast fused path: rot_in==128, block-128 A8, Ampere INT8 TC with fused rot_out==128.
    if (M > 32u && fitq_dense_tc_arch_ok() &&
        mat.rot_in == 128u && eff_blk == 128u &&
        (mat.N & 127u) == 0u && (mat.K & 127u) == 0u &&
        (eff_ldx & 3u) == 0u && (eff_ldy & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(d_x_in) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(d_y_out) & 15u) == 0u &&
        (mat.rot_out == 1u || mat.rot_out == 128u)) {
        const uint32_t n_blocks = mat.K >> 7;
        if (!ws.ensure_moe_act(M, 0u, mat.K, 0u, 128u, 128u, false, err)) return false;

        const uint32_t total_blks = M * n_blocks;
        const uint32_t rgrid = (total_blks + 3u) / 4u;
        if (x_is_bf16) {
            fitq_rot128_a8_16_kernel<1><<<rgrid, 128, 0, stream>>>(
                d_x_in, mat.d_sign_in, M, mat.K, eff_ldx, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
        } else {
            fitq_rot128_a8_16_kernel<0><<<rgrid, 128, 0, stream>>>(
                d_x_in, mat.d_sign_in, M, mat.K, eff_ldx, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
        }
        if (!cuda_check(cudaGetLastError(), "fitq_rot128_a8_16_kernel", err)) return false;

        const uint32_t xor_mask = mat.needs_s8_bias ? 0x80808080u : 0u;
        const float eff_centre = mat.needs_s8_bias ? (mat.centre - 128.0f) : mat.centre;
        return launch_dense_prefill_i8_tc<0>(
            mat, w_words, xor_mask, eff_centre, n_blocks, M, eff_ldy,
            mat.rot_out == 128u, accumulate, ws, d_y_out, stream, err);
    }

    // Fast fused decode path (M <= 32): fuse BF16/FP16 -> FWHT-128 + A8 directly (eliminates FP32 activation round-trip).
    if (M <= 32u && mat.rot_in == 128u && eff_blk == 128u &&
        (mat.K & 127u) == 0u && (eff_ldx & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(d_x_in) & 7u) == 0u && eff_ldy == mat.N) {
        const uint32_t n_blocks = mat.K >> 7;
        if (!ws.ensure_act(M, mat.K, 128u, err)) return false;
        const uint32_t total_blks = M * n_blocks;
        const uint32_t rgrid = (total_blks + 3u) / 4u;
        if (x_is_bf16) {
            fitq_rot128_a8_16_kernel<1><<<rgrid, 128, 0, stream>>>(
                d_x_in, mat.d_sign_in, M, mat.K, eff_ldx, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
        } else {
            fitq_rot128_a8_16_kernel<0><<<rgrid, 128, 0, stream>>>(
                d_x_in, mat.d_sign_in, M, mat.K, eff_ldx, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
        }
        if (!cuda_check(cudaGetLastError(), "fitq_rot128_a8_16_kernel(decode)", err)) return false;
        return fitq_linear_forward_f32(mat, ws, nullptr, d_y_out, M, true, accumulate, stream, err);
    }

    // Fallback for whole-token A8, non-128 rotations, small M, or unaligned strides.
    if (eff_ldy != mat.N) {
        err = "fitq_linear_forward_f16_to_f32: strided ldy unsupported on fallback path";
        return false;
    }
    const uint32_t blk_for_ws = (eff_blk > 0u) ? eff_blk : mat.K;
    if (!ws.ensure_act(M, mat.K, blk_for_ws, err)) return false;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(mat.K);
    const uint32_t cgrid = static_cast<uint32_t>((total + 255u) / 256u);
    if (x_is_bf16) {
        fitq_convert_16_to_f32_kernel<1><<<cgrid, 256, 0, stream>>>(d_x_in, ws.d_x_rot, M, mat.K, eff_ldx);
    } else {
        fitq_convert_16_to_f32_kernel<0><<<cgrid, 256, 0, stream>>>(d_x_in, ws.d_x_rot, M, mat.K, eff_ldx);
    }
    if (!cuda_check(cudaGetLastError(), "fitq_convert_16_to_f32_kernel", err)) return false;
    return fitq_linear_forward_f32(mat, ws, ws.d_x_rot, d_y_out, M, false, accumulate, stream, err);
}

bool fitq_linear_forward_f16_to_f16(
    const FitqDeviceMatrix& mat,
    FitqWorkspace& ws,
    const uint16_t* d_x_in,
    uint16_t* d_y_out,
    uint32_t M,
    uint32_t ldx,
    uint32_t ldy,
    bool is_bf16,
    bool accumulate,
    cudaStream_t stream,
    std::string& err) {
    if (M == 0u) return true;
    if (mat.d_weights == nullptr || mat.d_srow == nullptr || d_x_in == nullptr || d_y_out == nullptr) {
        err = "fitq_linear_forward_f16_to_f16: null pointer";
        return false;
    }
    const int w_words = dev::tile_words_for_code(static_cast<uint8_t>(mat.code));
    if (w_words <= 0) {
        err = "fitq_linear_forward_f16_to_f16: unsupported FitqCode";
        return false;
    }
    const uint32_t eff_ldx = (ldx > 0u) ? ldx : mat.K;
    const uint32_t eff_ldy = (ldy > 0u) ? ldy : mat.N;
    const uint32_t eff_blk = static_cast<uint32_t>(
        strata::quant::fitq::effective_a8_block_size(mat.K, mat.a8_block_size));
    const bool aligned_io =
        ((eff_ldx & 3u) == 0u) && ((eff_ldy & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d_x_in) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d_y_out) & 7u) == 0u);

    // Fast fused prefill path (M > 32): direct FP16/BF16 INT8 Tensor Core epilogue (zero FP32 staging buffer).
    if (M > 32u && fitq_dense_tc_arch_ok() && aligned_io &&
        mat.rot_in == 128u && eff_blk == 128u &&
        (mat.N & 127u) == 0u && (mat.K & 127u) == 0u &&
        (mat.rot_out == 1u || mat.rot_out == 128u)) {
        const uint32_t n_blocks = mat.K >> 7;
        if (!ws.ensure_moe_act(M, 0u, mat.K, 0u, 128u, 128u, false, err)) return false;

        const uint32_t rgrid = (M * n_blocks + 3u) / 4u;
        if (is_bf16) {
            fitq_rot128_a8_16_kernel<1><<<rgrid, 128, 0, stream>>>(
                d_x_in, mat.d_sign_in, M, mat.K, eff_ldx, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
        } else {
            fitq_rot128_a8_16_kernel<0><<<rgrid, 128, 0, stream>>>(
                d_x_in, mat.d_sign_in, M, mat.K, eff_ldx, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
        }
        if (!cuda_check(cudaGetLastError(), "fitq_rot128_a8_16_kernel(f16_to_f16_tc)", err)) return false;

        const uint32_t xor_mask = mat.needs_s8_bias ? 0x80808080u : 0u;
        const float eff_centre = mat.needs_s8_bias ? (mat.centre - 128.0f) : mat.centre;
        if (is_bf16) {
            return launch_dense_prefill_i8_tc<2>(
                mat, w_words, xor_mask, eff_centre, n_blocks, M, eff_ldy,
                mat.rot_out == 128u, accumulate, ws, d_y_out, stream, err);
        }
        return launch_dense_prefill_i8_tc<1>(
            mat, w_words, xor_mask, eff_centre, n_blocks, M, eff_ldy,
            mat.rot_out == 128u, accumulate, ws, d_y_out, stream, err);
    }

    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(mat.N);
    if (!ws.ensure_out_tmp(total, err)) return false;

    // Fast fused decode path (M <= 32, rot_in=128, rot_out=128): fuses FWHT-128 unrotate + mask + FP16/BF16 store.
    if (M <= 32u && aligned_io &&
        mat.rot_in == 128u && eff_blk == 128u && mat.rot_out == 128u &&
        (mat.K & 127u) == 0u && (mat.N & 127u) == 0u) {
        const uint32_t n_blocks = mat.K >> 7;
        if (!ws.ensure_act(M, mat.K, 128u, err)) return false;
        const uint32_t rgrid = (M * n_blocks + 3u) / 4u;
        if (is_bf16) {
            fitq_rot128_a8_16_kernel<1><<<rgrid, 128, 0, stream>>>(
                d_x_in, mat.d_sign_in, M, mat.K, eff_ldx, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
        } else {
            fitq_rot128_a8_16_kernel<0><<<rgrid, 128, 0, stream>>>(
                d_x_in, mat.d_sign_in, M, mat.K, eff_ldx, ws.d_x_q, ws.d_x_scale, ws.d_x_sum);
        }
        if (!cuda_check(cudaGetLastError(), "fitq_rot128_a8_16_kernel(f16_to_f16_dec)", err)) return false;

        const float eff_centre = mat.needs_s8_bias ? (mat.centre - 128.0f) : mat.centre;
        const bool ok = (M == 1u)
            ? launch_dense_decode_fast<1>(mat, eff_centre, M, eff_blk, n_blocks, ws, ws.d_y_tmp, false, stream, err)
            : (M <= 4u)
                ? launch_dense_decode_fast<4>(mat, eff_centre, M, eff_blk, n_blocks, ws, ws.d_y_tmp, false, stream, err)
                : launch_dense_decode_fast<8>(mat, eff_centre, M, eff_blk, n_blocks, ws, ws.d_y_tmp, false, stream, err);
        if (!ok) return false;

        const uint32_t out_blks = mat.N >> 7;
        const uint32_t ugrid = (M * out_blks + 3u) >> 2;
        if (is_bf16) {
            fitq_unrot128_f32_to_16_kernel<1><<<ugrid, 128, 0, stream>>>(
                ws.d_y_tmp, d_y_out, M, mat.N, eff_ldy, out_blks,
                mat.d_sign_out, mat.d_output_mask, accumulate ? 1 : 0);
        } else {
            fitq_unrot128_f32_to_16_kernel<0><<<ugrid, 128, 0, stream>>>(
                ws.d_y_tmp, d_y_out, M, mat.N, eff_ldy, out_blks,
                mat.d_sign_out, mat.d_output_mask, accumulate ? 1 : 0);
        }
        return cuda_check(cudaGetLastError(), "fitq_unrot128_f32_to_16_kernel", err);
    }

    // Fallback for non-128 rotations, whole-token A8, or unaligned pointers/strides.
    // Always compute into ws.d_y_tmp with accumulate=false (so fitq_linear_forward_f32 never aliases ws.d_y_tmp).
    if (!fitq_linear_forward_f16_to_f32(mat, ws, d_x_in, ws.d_y_tmp, M, eff_ldx, mat.N, is_bf16, false, stream, err)) {
        return false;
    }
    const uint32_t grid = static_cast<uint32_t>((total + 255u) / 256u);
    if (is_bf16) {
        fitq_convert_f32_to_16_kernel<1><<<grid, 256, 0, stream>>>(
            ws.d_y_tmp, d_y_out, M, mat.N, eff_ldy, accumulate ? 1 : 0);
    } else {
        fitq_convert_f32_to_16_kernel<0><<<grid, 256, 0, stream>>>(
            ws.d_y_tmp, d_y_out, M, mat.N, eff_ldy, accumulate ? 1 : 0);
    }
    return cuda_check(cudaGetLastError(), "fitq_convert_f32_to_16_kernel", err);
}

}  // namespace strata::kernels::fitq
