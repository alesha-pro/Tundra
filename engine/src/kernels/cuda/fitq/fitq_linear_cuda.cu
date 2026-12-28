// SPDX-License-Identifier: MIT
// src/kernels/cuda/fitq/fitq_linear_cuda.cu - Model-agnostic FITQ CUDA dense linear forward (decode + prefill).
//
// Zero hardcoded model shapes. Zero register spills on Ampere (sm_86 / sm_80) under SpillGate:
//   - rot_in == 1 (unrotated): exact A16/FP32 dot product per FORMAT.md section 4.
//   - M <= 32 (decode / verify): fused warp-tile on-the-fly decode + dp4a + dynamic Split-K,
//     handling both block-128 A8 (FITQ 2.0) and whole-token A8 (FITQ 1.0 / null) with exact factored centre.
//   - M > 32 (prefill): chunked tile unpack to int8 (q ^ 0x80 when needs_s8_bias) + cublasGemmEx INT8 TC
//     at full Ampere INT8 Tensor Core throughput + fused block-A8 factored-centre epilogue.
#include "strata/kernels/fitq_cuda.hpp"
#include "fitq_dev_codes.cuh"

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

// Fused zero-spill decode kernel (M <= 32, supports dynamic Split-K aligned to A8 block boundaries).
// Grid: (ceil(nt / 4), nks, M) where each warp computes 16 output rows for token m over K-blocks [b_start, b_end).
// When nks == 1: writes exact final value (no atomicAdd). When nks > 1: atomicAdd into pre-zeroed/accumulated output.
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
    if (b_start >= b_end) return;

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
            atomicAdd(&y_out[out_idx], val);
        } else if (accumulate) {
            y_out[out_idx] += val;
        } else {
            y_out[out_idx] = val;
        }
    }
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
    __shared__ uint32_t smem_tiles[4][48];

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
        for (int i = static_cast<int>(lane); i < w_words; i += 32) sw[i] = src[i];
        __syncwarp();
        dev::decode_half_row_smem(code_u8, sw, row_in_tile, half, q0, q1);
    }

    q0 ^= xor_mask;
    q1 ^= xor_mask;

    const uint32_t row_l = (ti_local << 4) + static_cast<uint32_t>(row_in_tile);
    int8_t* dst = out_i8 + static_cast<size_t>(row_l) * static_cast<size_t>(K) + col;
    memcpy(dst, &q0, 4);
    memcpy(dst + 4, &q1, 4);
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

    // Output destination before optional rot_out unrotation
    float* y_rot_dst = d_y_out;
    bool need_out_tmp = (mat.rot_out > 1u && accumulate);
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
        const uint32_t eff_blk = static_cast<uint32_t>(
            strata::quant::fitq::effective_a8_block_size(mat.K, mat.a8_block_size));
        if (eff_blk == 0 || (mat.K % eff_blk) != 0) {
            err = "fitq_linear_forward_f32: invalid effective A8 block size";
            return false;
        }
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
            // Decode / verify path: fused warp-tile dp4a with dynamic Split-K across A8 blocks.
            const uint32_t nt = mat.N >> 4;
            const uint32_t row_ctas = (nt + 3u) / 4u;
            uint32_t nks = 1u;
            if (n_blocks >= 2u && row_ctas * M < 64u) {
                nks = std::min<uint32_t>(n_blocks, std::max<uint32_t>(1u, 82u / std::max<uint32_t>(1u, row_ctas * M)));
                nks = std::min<uint32_t>(nks, 8u);
            }
            if (nks > 1u && !inner_acc) {
                if (!cuda_check(cudaMemsetAsync(y_rot_dst, 0,
                                                static_cast<size_t>(M) * mat.N * sizeof(float), stream),
                                "fitq_linear split-K zero", err)) {
                    return false;
                }
            }
            const dim3 grid(row_ctas, nks, M);
            fitq_linear_decode_a8_kernel<<<grid, 128, 0, stream>>>(
                static_cast<uint8_t>(mat.code), w_words, xor_mask, mat.d_weights, mat.d_srow,
                mat.unit, eff_centre, M, mat.N, mat.K, eff_blk, n_blocks, nks,
                ws.d_x_q, ws.d_x_scale, ws.d_x_sum, y_rot_dst, inner_acc ? 1 : 0);
            if (!cuda_check(cudaGetLastError(), "fitq_linear_decode_a8_kernel", err)) return false;
        } else {
            // Prefill path (M > 32): chunked unpack to int8 + cuBLAS INT8 Tensor Core GEMM.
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

    if (mat.rot_out > 1u) {
        if (!fitq_unrotate_f32(y_rot_dst, y_rot_dst, M, mat.N, mat.rot_out, mat.d_sign_out, stream, err)) {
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

}  // namespace strata::kernels::fitq
