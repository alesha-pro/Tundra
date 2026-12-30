// SPDX-License-Identifier: MIT
// src/kernels/cuda/fitq/fitq_dequant_cuda.cu - Model-agnostic FITQ CUDA matrix upload & dequantization (FP32 / BF16 / Q8_0).
#include "strata/kernels/fitq_cuda.hpp"
#include "fitq_dev_codes.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstring>
#include <vector>

namespace strata::kernels::fitq {

namespace {

constexpr size_t kAlign256 = 256u;
inline size_t align_up_256(size_t n) noexcept { return (n + kAlign256 - 1u) & ~(kAlign256 - 1u); }

inline bool cuda_check(cudaError_t rc, const char* what, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(rc);
    return false;
}

// Decode a packed FITQ matrix [N, K] (stored as normalized [N/16, K/16, W] u32 tiles) into rotated-basis FP32 [N, K].
// One warp (32 lanes) decodes one 16x16 tile: row_in_tile = lane >> 1, half = lane & 1.
__global__ void __launch_bounds__(128, 4)
fitq_decode_packed_rotated_f32_kernel(
    uint8_t code_u8,
    int w_words,
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_row,
    float unit,
    float centre,
    uint32_t N,
    uint32_t K,
    float* __restrict__ out_f32) {
    __shared__ uint32_t smem_tiles[4][48];

    const uint32_t nt = N >> 4;
    const uint32_t kt = K >> 4;
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gtile = blockIdx.x * 4u + warp_in_blk;
    if (gtile >= nt * kt) return;

    const uint32_t ti = gtile / kt;
    const uint32_t tj = gtile - ti * kt;
    const uint32_t* src = tiles + static_cast<size_t>(gtile) * static_cast<size_t>(w_words);
    uint32_t* sw = smem_tiles[warp_in_blk];

    for (int i = static_cast<int>(lane); i < w_words; i += 32) {
        sw[i] = src[i];
    }
    __syncwarp();

    const int row_in_tile = static_cast<int>(lane >> 1);
    const int half = static_cast<int>(lane & 1u);
    uint32_t q0 = 0u, q1 = 0u;
    dev::decode_half_row_smem(code_u8, sw, row_in_tile, half, q0, q1);

    const uint32_t row = (ti << 4) + static_cast<uint32_t>(row_in_tile);
    const uint32_t col = (tj << 4) + static_cast<uint32_t>(half << 3);
    const float sr = s_row[row];
    float* dst = out_f32 + static_cast<size_t>(row) * static_cast<size_t>(K) + col;

    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float qv = static_cast<float>((q0 >> (8 * e)) & 0xFFu);
        dst[e] = ((qv - centre) * unit) * sr;
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float qv = static_cast<float>((q1 >> (8 * e)) & 0xFFu);
        dst[4 + e] = ((qv - centre) * unit) * sr;
    }
}

// Decode a plain8 matrix [N, K] into rotated-basis FP32 [N, K].
__global__ void __launch_bounds__(256, 2)
fitq_decode_plain8_rotated_f32_kernel(
    const uint8_t* __restrict__ u8_data,
    const float* __restrict__ s_row,
    uint32_t N,
    uint32_t K,
    float* __restrict__ out_f32) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t row = static_cast<uint32_t>(idx / K);
    out_f32[idx] = s_row[row] * static_cast<float>(static_cast<int>(u8_data[idx]) - 128);
}

// Column-wise FWHT unrotation on [N, K] matrix for rot_out > 1:
// Applies diag(sign_out) * blockdiag(H_{rot_out} / sqrt(rot_out)) along rows for every column c.
// Grid: ((N / rot_out) * K), Block: min(256, max(32, rot_out / 2)).
__global__ void __launch_bounds__(256, 2)
fitq_unrotate_cols_f32_kernel(
    float* __restrict__ mat,
    uint32_t N,
    uint32_t K,
    uint32_t rot_out,
    const uint32_t* __restrict__ sign_out) {
    extern __shared__ float smem[];

    const uint32_t n_blocks = N / rot_out;
    const uint32_t gidx = blockIdx.x;
    const uint32_t col = gidx / n_blocks;
    const uint32_t blk = gidx - col * n_blocks;
    const uint32_t row_base = blk * rot_out;

    for (uint32_t i = threadIdx.x; i < rot_out; i += blockDim.x) {
        smem[i] = mat[static_cast<size_t>(row_base + i) * static_cast<size_t>(K) + col];
    }
    __syncthreads();

    const uint32_t half_blk = rot_out >> 1;
    for (uint32_t h = 1u; h < rot_out; h <<= 1) {
        const uint32_t h_mask = h - 1u;
        for (uint32_t p = threadIdx.x; p < half_blk; p += blockDim.x) {
            const uint32_t grp = p & ~h_mask;
            const uint32_t j = p & h_mask;
            const uint32_t i0 = (grp << 1) + j;
            const uint32_t i1 = i0 + h;
            const float a = smem[i0];
            const float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }

    const float inv_sqrt = rsqrtf(static_cast<float>(rot_out));
    for (uint32_t i = threadIdx.x; i < rot_out; i += blockDim.x) {
        float v = smem[i] * inv_sqrt;
        if (sign_out != nullptr) {
            const uint32_t r = row_base + i;
            if ((sign_out[r >> 5] >> (r & 31u)) & 1u) v = -v;
        }
        mat[static_cast<size_t>(row_base + i) * static_cast<size_t>(K) + col] = v;
    }
}

__global__ void __launch_bounds__(256, 2)
fitq_apply_row_mask_f32_kernel(
    float* __restrict__ mat,
    uint32_t N,
    uint32_t K,
    const uint32_t* __restrict__ output_mask) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t row = static_cast<uint32_t>(idx / K);
    if (((output_mask[row >> 5] >> (row & 31u)) & 1u) == 0u) {
        mat[idx] = 0.0f;
    }
}

__global__ void __launch_bounds__(256, 2)
fitq_f32_to_bf16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const __nv_bfloat16 b = __float2bfloat16(in[idx]);
    uint16_t bits = 0;
    memcpy(&bits, &b, 2);
    out[idx] = bits;
}

// Quantize row-major FP32 [N, K] (K % 32 == 0) into standard Q8_0 blocks (2 B fp16 d + 32 int8 qs = 34 B/block).
__global__ void __launch_bounds__(128, 4)
fitq_f32_to_q8_0_kernel(const float* __restrict__ in, uint8_t* __restrict__ out, size_t n_blocks) {
    const size_t blk = static_cast<size_t>(blockIdx.x) * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (blk >= n_blocks) return;

    const float v = in[blk * 32u + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (o > amax) amax = o;
    }
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    float r = rintf(v * inv);
    if (r < -127.0f) r = -127.0f;
    if (r > 127.0f) r = 127.0f;

    uint8_t* dst = out + blk * 34u;
    if (lane == 0u) {
        const __half dh = __float2half_rn(d);
        memcpy(dst, &dh, 2);
    }
    dst[2u + lane] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(r)));
}

}  // namespace

size_t fitq_matrix_device_bytes(const FitqUploadMatrixDesc& desc) noexcept {
    if (desc.N == 0 || desc.K == 0 || (desc.N % 16u) != 0 || (desc.K % 16u) != 0) return 0;
    const auto* spec = strata::quant::fitq::code_spec(desc.code);
    if (!spec) return 0;
    const size_t w_bytes = (desc.code == FitqCode::Plain8)
                               ? (static_cast<size_t>(desc.N) * static_cast<size_t>(desc.K))
                               : (static_cast<size_t>(desc.N / 16u) * static_cast<size_t>(desc.K / 16u) *
                                  static_cast<size_t>(spec->W) * 4u);
    size_t total = align_up_256(w_bytes);
    total += align_up_256(static_cast<size_t>(desc.N) * sizeof(float));
    if (desc.rot_in > 1u && desc.d_sign_in_shared == nullptr && desc.h_sign_in != nullptr) {
        total += align_up_256(((static_cast<size_t>(desc.K) + 31u) / 32u) * 4u);
    }
    if (desc.rot_out > 1u && desc.h_sign_out != nullptr) {
        total += align_up_256(((static_cast<size_t>(desc.N) + 31u) / 32u) * 4u);
    }
    if (desc.h_output_mask != nullptr) {
        total += align_up_256(((static_cast<size_t>(desc.N) + 31u) / 32u) * 4u);
    }
    return total;
}

bool fitq_upload_matrix(
    const FitqUploadMatrixDesc& desc,
    void* d_buf,
    size_t d_buf_bytes,
    FitqDeviceMatrix& out,
    cudaStream_t stream,
    std::string& err) {
    out = FitqDeviceMatrix{};
    const auto* spec = strata::quant::fitq::code_spec(desc.code);
    if (!spec) {
        err = "fitq_upload_matrix: unsupported FitqCode";
        return false;
    }
    if (desc.N == 0 || desc.K == 0 || (desc.N % 16u) != 0 || (desc.K % 16u) != 0) {
        err = "fitq_upload_matrix: N and K must be positive multiples of 16";
        return false;
    }
    if (desc.h_weights == nullptr || desc.h_srow_fp32 == nullptr) {
        err = "fitq_upload_matrix: null host weights or s_row";
        return false;
    }
    const size_t need = fitq_matrix_device_bytes(desc);
    if (d_buf == nullptr || d_buf_bytes < need) {
        err = "fitq_upload_matrix: device buffer too small";
        return false;
    }

    auto* base = static_cast<uint8_t*>(d_buf);
    size_t off = 0;

    // 1. Weights: normalize InputMajor [K/16, N/16, W] -> OutputMajor [N/16, K/16, W] on host before upload.
    const bool is_plain8 = (desc.code == FitqCode::Plain8);
    const size_t w_bytes = is_plain8
                               ? (static_cast<size_t>(desc.N) * static_cast<size_t>(desc.K))
                               : (static_cast<size_t>(desc.N / 16u) * static_cast<size_t>(desc.K / 16u) *
                                  static_cast<size_t>(spec->W) * 4u);
    if (desc.weight_bytes < w_bytes) {
        err = "fitq_upload_matrix: host weight_bytes smaller than expected";
        return false;
    }

    void* d_w = base + off;
    if (!is_plain8 && desc.src_order == TileOrder::InputMajor) {
        const size_t nt = desc.N / 16u;
        const size_t kt = desc.K / 16u;
        const size_t W = static_cast<size_t>(spec->W);
        std::vector<uint32_t> transposed(nt * kt * W);
        const auto* src = static_cast<const uint32_t*>(desc.h_weights);
        for (size_t i = 0; i < nt; ++i) {
            for (size_t j = 0; j < kt; ++j) {
                std::memcpy(transposed.data() + (i * kt + j) * W,
                            src + (j * nt + i) * W,
                            W * sizeof(uint32_t));
            }
        }
        if (!cuda_check(cudaMemcpy(d_w, transposed.data(), w_bytes, cudaMemcpyHostToDevice),
                        "fitq_upload_matrix weights (transposed)", err)) {
            return false;
        }
    } else {
        if (!cuda_check(cudaMemcpy(d_w, desc.h_weights, w_bytes, cudaMemcpyHostToDevice),
                        "fitq_upload_matrix weights", err)) {
            return false;
        }
    }
    off += align_up_256(w_bytes);

    // 2. FP32 s_row [N]
    float* d_sr = reinterpret_cast<float*>(base + off);
    if (!cuda_check(cudaMemcpy(d_sr, desc.h_srow_fp32, desc.N * sizeof(float), cudaMemcpyHostToDevice),
                    "fitq_upload_matrix s_row fp32", err)) {
        return false;
    }
    off += align_up_256(static_cast<size_t>(desc.N) * sizeof(float));

    // 3. Optional sign_in / sign_out
    const uint32_t* d_sin = desc.d_sign_in_shared;
    if (desc.rot_in > 1u && d_sin == nullptr && desc.h_sign_in != nullptr) {
        const size_t sb = ((static_cast<size_t>(desc.K) + 31u) / 32u) * 4u;
        auto* dst = reinterpret_cast<uint32_t*>(base + off);
        if (!cuda_check(cudaMemcpyAsync(dst, desc.h_sign_in, sb, cudaMemcpyHostToDevice, stream),
                        "fitq_upload_matrix sign_in", err)) {
            return false;
        }
        d_sin = dst;
        off += align_up_256(sb);
    }

    const uint32_t* d_sout = nullptr;
    if (desc.rot_out > 1u && desc.h_sign_out != nullptr) {
        const size_t sb = ((static_cast<size_t>(desc.N) + 31u) / 32u) * 4u;
        auto* dst = reinterpret_cast<uint32_t*>(base + off);
        if (!cuda_check(cudaMemcpyAsync(dst, desc.h_sign_out, sb, cudaMemcpyHostToDevice, stream),
                        "fitq_upload_matrix sign_out", err)) {
            return false;
        }
        d_sout = dst;
        off += align_up_256(sb);
    }

    const uint32_t* d_omask = nullptr;
    if (desc.h_output_mask != nullptr) {
        const size_t mb = ((static_cast<size_t>(desc.N) + 31u) / 32u) * 4u;
        auto* dst = reinterpret_cast<uint32_t*>(base + off);
        if (!cuda_check(cudaMemcpyAsync(dst, desc.h_output_mask, mb, cudaMemcpyHostToDevice, stream),
                        "fitq_upload_matrix output_mask", err)) {
            return false;
        }
        d_omask = dst;
        off += align_up_256(mb);
    }

    out.code = desc.code;
    out.N = desc.N;
    out.K = desc.K;
    out.rot_in = desc.rot_in;
    out.rot_out = desc.rot_out;
    out.a8_block_size = desc.a8_block_size;
    out.unit = is_plain8 ? 1.0f : desc.unit;
    out.centre = spec->centre();
    out.needs_s8_bias = spec->needs_s8_bias;
    out.d_weights = d_w;
    out.d_srow = d_sr;
    out.d_sign_in = d_sin;
    out.d_sign_out = d_sout;
    out.d_output_mask = d_omask;
    return true;
}

bool fitq_dequant_matrix_f32(
    const FitqDeviceMatrix& mat,
    float* d_out_f32,
    cudaStream_t stream,
    std::string& err) {
    if (mat.d_weights == nullptr || mat.d_srow == nullptr || d_out_f32 == nullptr) {
        err = "fitq_dequant_matrix_f32: null pointer";
        return false;
    }
    if (mat.code == FitqCode::Plain8) {
        const size_t total = static_cast<size_t>(mat.N) * static_cast<size_t>(mat.K);
        const uint32_t grid = static_cast<uint32_t>((total + 255u) / 256u);
        fitq_decode_plain8_rotated_f32_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(mat.d_weights), mat.d_srow, mat.N, mat.K, d_out_f32);
        if (!cuda_check(cudaGetLastError(), "fitq_decode_plain8_rotated_f32_kernel", err)) return false;
    } else {
        const int w_words = dev::tile_words_for_code(static_cast<uint8_t>(mat.code));
        if (w_words <= 0 || w_words > 48) {
            err = "fitq_dequant_matrix_f32: unsupported FitqCode";
            return false;
        }
        const uint32_t ntiles = (mat.N >> 4) * (mat.K >> 4);
        const uint32_t grid = (ntiles + 3u) / 4u;
        fitq_decode_packed_rotated_f32_kernel<<<grid, 128, 0, stream>>>(
            static_cast<uint8_t>(mat.code), w_words, static_cast<const uint32_t*>(mat.d_weights),
            mat.d_srow, mat.unit, mat.centre, mat.N, mat.K, d_out_f32);
        if (!cuda_check(cudaGetLastError(), "fitq_decode_packed_rotated_f32_kernel", err)) return false;
    }

    // Right-multiply by U_in = H_{rot_in} * diag(sign_in): row-wise FWHT with post-sign (pre_sign = false).
    if (mat.rot_in > 1u) {
        if (!fitq_unrotate_f32(d_out_f32, d_out_f32, mat.N, mat.K, mat.rot_in, mat.d_sign_in, stream, err)) {
            return false;
        }
    }

    // Left-multiply by V_out^T = diag(sign_out) * H_{rot_out}: column-wise FWHT with post-sign.
    if (mat.rot_out > 1u) {
        if (mat.rot_out > 8192u) {
            err = "fitq_dequant_matrix_f32: rot_out > 8192 unsupported";
            return false;
        }
        const uint32_t grid = (mat.N / mat.rot_out) * mat.K;
        const uint32_t threads = (mat.rot_out >> 1) < 32u ? 32u : ((mat.rot_out >> 1) > 256u ? 256u : (mat.rot_out >> 1));
        const size_t smem_bytes = static_cast<size_t>(mat.rot_out) * sizeof(float);
        fitq_unrotate_cols_f32_kernel<<<grid, threads, smem_bytes, stream>>>(
            d_out_f32, mat.N, mat.K, mat.rot_out, mat.d_sign_out);
        if (!cuda_check(cudaGetLastError(), "fitq_unrotate_cols_f32_kernel", err)) return false;
    }

    if (mat.d_output_mask != nullptr) {
        const size_t total = static_cast<size_t>(mat.N) * static_cast<size_t>(mat.K);
        const uint32_t grid = static_cast<uint32_t>((total + 255u) / 256u);
        fitq_apply_row_mask_f32_kernel<<<grid, 256, 0, stream>>>(
            d_out_f32, mat.N, mat.K, mat.d_output_mask);
        if (!cuda_check(cudaGetLastError(), "fitq_apply_row_mask_f32_kernel", err)) return false;
    }
    return true;
}

bool fitq_dequant_matrix_bf16(
    const FitqDeviceMatrix& mat,
    uint16_t* d_out_bf16,
    float* d_f32_scratch,
    cudaStream_t stream,
    std::string& err) {
    if (!fitq_dequant_matrix_f32(mat, d_f32_scratch, stream, err)) return false;
    const size_t n = static_cast<size_t>(mat.N) * static_cast<size_t>(mat.K);
    const uint32_t grid = static_cast<uint32_t>((n + 255u) / 256u);
    fitq_f32_to_bf16_kernel<<<grid, 256, 0, stream>>>(d_f32_scratch, d_out_bf16, n);
    return cuda_check(cudaGetLastError(), "fitq_f32_to_bf16_kernel", err);
}

bool fitq_dequant_matrix_q8_0(
    const FitqDeviceMatrix& mat,
    void* d_out_q8_0,
    float* d_f32_scratch,
    cudaStream_t stream,
    std::string& err) {
    if ((mat.K % 32u) != 0) {
        err = "fitq_dequant_matrix_q8_0: K must be a multiple of 32";
        return false;
    }
    if (!fitq_dequant_matrix_f32(mat, d_f32_scratch, stream, err)) return false;
    const size_t n_blocks = static_cast<size_t>(mat.N) * static_cast<size_t>(mat.K / 32u);
    const uint32_t grid = static_cast<uint32_t>((n_blocks + 3u) / 4u);
    fitq_f32_to_q8_0_kernel<<<grid, 128, 0, stream>>>(
        d_f32_scratch, static_cast<uint8_t*>(d_out_q8_0), n_blocks);
    return cuda_check(cudaGetLastError(), "fitq_f32_to_q8_0_kernel", err);
}

}  // namespace strata::kernels::fitq
