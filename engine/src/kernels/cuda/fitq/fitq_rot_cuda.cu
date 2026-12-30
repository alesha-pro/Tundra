// SPDX-License-Identifier: MIT
// src/kernels/cuda/fitq/fitq_rot_cuda.cu - Model-agnostic FITQ CUDA workspace, FWHT, and block-A8 kernels.
#include "strata/kernels/fitq_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace strata::kernels::fitq {

namespace {

inline bool cuda_check(cudaError_t rc, const char* what, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(rc);
    return false;
}

inline bool is_pow2_u32(uint32_t x) noexcept {
    return x >= 1u && (x & (x - 1u)) == 0u;
}

// Generic shared-memory block FWHT kernel for any power-of-2 block_size in [1, 8192].
// Grid: (M * (len / block_size)), Block: min(256, max(32, block_size / 2)).
// Dynamic shared memory: block_size * sizeof(float) (<= 32 KiB for block_size <= 8192).
__global__ void __launch_bounds__(256, 2)
fitq_fwht_blocks_f32_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    uint32_t len,
    uint32_t block_size,
    const uint32_t* __restrict__ signs,
    int pre_sign,
    const uint32_t* __restrict__ output_mask) {
    extern __shared__ float smem[];

    const uint32_t blocks_per_row = len / block_size;
    const uint32_t gblk = blockIdx.x;
    const uint32_t row = gblk / blocks_per_row;
    const uint32_t blk_in_row = gblk - row * blocks_per_row;
    const uint32_t col_base = blk_in_row * block_size;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(len) + col_base;

    for (uint32_t i = threadIdx.x; i < block_size; i += blockDim.x) {
        float v = in[row_off + i];
        if (pre_sign && signs != nullptr) {
            const uint32_t col = col_base + i;
            if ((signs[col >> 5] >> (col & 31u)) & 1u) v = -v;
        }
        smem[i] = v;
    }
    __syncthreads();

    const uint32_t half_blk = block_size >> 1;
    for (uint32_t h = 1u; h < block_size; h <<= 1) {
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

    const float inv_sqrt = rsqrtf(static_cast<float>(block_size));
    for (uint32_t i = threadIdx.x; i < block_size; i += blockDim.x) {
        float v = smem[i] * inv_sqrt;
        const uint32_t col = col_base + i;
        if (!pre_sign && signs != nullptr) {
            if ((signs[col >> 5] >> (col & 31u)) & 1u) v = -v;
        }
        if (output_mask != nullptr) {
            if (((output_mask[col >> 5] >> (col & 31u)) & 1u) == 0u) v = 0.0f;
        }
        out[row_off + i] = v;
    }
}

// Register-only 1-warp-per-128-block output FWHT unrotation + sign_out + optional output_mask (0 smem, 0 CTA barriers).
__global__ void __launch_bounds__(128, 8)
fitq_unrot128_f32_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    uint32_t M,
    uint32_t len,
    uint32_t n_blocks,
    const uint32_t* __restrict__ signs,
    const uint32_t* __restrict__ output_mask) {
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gblk = blockIdx.x * 4u + warp_in_blk;
    if (gblk >= M * n_blocks) return;

    const uint32_t row = gblk / n_blocks;
    const uint32_t blk = gblk - row * n_blocks;
    const uint32_t col_base = blk * 128u;
    const uint32_t off = lane * 4u;
    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(len) + col_base + off;

    const float4 vf = *reinterpret_cast<const float4*>(in + idx);
    float v0 = vf.x, v1 = vf.y, v2 = vf.z, v3 = vf.w;

    {
        const float a0 = v0 + v1, a1 = v0 - v1;
        const float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2;
        v1 = a1 + a3; v3 = a1 - a3;
    }
    #pragma unroll
    for (int xb = 1; xb <= 16; xb <<= 1) {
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

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;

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
    *reinterpret_cast<float4*>(out + idx) = make_float4(v0, v1, v2, v3);
}

// Sign-only / mask-only copy/flip kernel for block_size == 1.
__global__ void __launch_bounds__(256, 2)
fitq_sign_only_f32_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    uint32_t M,
    uint32_t len,
    const uint32_t* __restrict__ signs,
    const uint32_t* __restrict__ output_mask) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(len);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float v = in[idx];
    const uint32_t col = static_cast<uint32_t>(idx % len);
    if (signs != nullptr) {
        if ((signs[col >> 5] >> (col & 31u)) & 1u) v = -v;
    }
    if (output_mask != nullptr) {
        if (((output_mask[col >> 5] >> (col & 31u)) & 1u) == 0u) v = 0.0f;
    }
    out[idx] = v;
}

// Normative FP32 ties-to-even block-A8 activation quantization kernel (amax floor 1e-8f).
// One block of 128 threads handles one A8 block [row, blk_idx].
__global__ void __launch_bounds__(128, 4)
fitq_quantize_a8_f32_kernel(
    const float* __restrict__ x_rot,
    uint32_t K,
    uint32_t blk_size,
    uint32_t n_blocks,
    int8_t* __restrict__ a_out,
    float* __restrict__ scale_out,
    int32_t* __restrict__ sum_out) {
    __shared__ float s_max[4];
    __shared__ int32_t s_sum[4];

    const uint32_t gblk = blockIdx.x;
    const uint32_t row = gblk / n_blocks;
    const uint32_t blk = gblk - row * n_blocks;
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(blk) * blk_size;

    float local_max = 0.0f;
    for (uint32_t i = threadIdx.x; i < blk_size; i += blockDim.x) {
        const float av = fabsf(x_rot[base + i]);
        if (av > local_max) local_max = av;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, local_max, off);
        if (other > local_max) local_max = other;
    }
    if (lane == 0u) s_max[warp] = local_max;
    __syncthreads();

    if (warp == 0u) {
        float m = (lane < 4u) ? s_max[lane] : 0.0f;
        const float m1 = __shfl_xor_sync(0xFFFFFFFFu, m, 1);
        if (m1 > m) m = m1;
        const float m2 = __shfl_xor_sync(0xFFFFFFFFu, m, 2);
        if (m2 > m) m = m2;
        if (lane == 0u) {
            if (m < 1e-8f) m = 1e-8f;
            s_max[0] = m;
        }
    }
    __syncthreads();

    const float amax = s_max[0];
    const float s_inv = 127.0f / amax;
    if (threadIdx.x == 0u) {
        scale_out[gblk] = amax / 127.0f;
    }

    int32_t local_sum = 0;
    for (uint32_t i = threadIdx.x; i < blk_size; i += blockDim.x) {
        float r = rintf(x_rot[base + i] * s_inv);
        if (r < -127.0f) r = -127.0f;
        if (r > 127.0f) r = 127.0f;
        const int8_t qi = static_cast<int8_t>(static_cast<int>(r));
        a_out[base + i] = qi;
        local_sum += static_cast<int32_t>(qi);
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }
    if (lane == 0u) s_sum[warp] = local_sum;
    __syncthreads();

    if (threadIdx.x == 0u && sum_out != nullptr) {
        sum_out[gblk] = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    }
}

// Fused register-only FWHT-128 + normative block-128 A8 quantization kernel.
// Eliminates global d_x_rot round-trip and merges 2 launches into 1 whenever rot_in == 128 and eff_blk == 128.
// Grid: ceil(M * n_blocks / 4), Block: 128 (4 warps; 1 warp = 1 block of 128 elements, 4 floats/lane).
__global__ void __launch_bounds__(128, 8)
fitq_fwht128_quantize_a8_f32_kernel(
    const float* __restrict__ x_in,
    uint32_t M,
    uint32_t K,
    uint32_t n_blocks,
    const uint32_t* __restrict__ signs,
    int8_t* __restrict__ a_out,
    float* __restrict__ scale_out,
    int32_t* __restrict__ sum_out) {
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gblk = blockIdx.x * 4u + warp_in_blk;
    if (gblk >= M * n_blocks) return;

    const uint32_t row = gblk / n_blocks;
    const uint32_t blk = gblk - row * n_blocks;
    const uint32_t col_base = blk * 128u;
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(col_base);
    const uint32_t off = lane * 4u;

    const float4 vf = *reinterpret_cast<const float4*>(x_in + base + off);
    float v0 = vf.x, v1 = vf.y, v2 = vf.z, v3 = vf.w;

    if (signs != nullptr) {
        const uint32_t gc = col_base + off;
        const uint32_t sw = signs[gc >> 5];
        const uint32_t sh = gc & 31u;
        if ((sw >> (sh + 0u)) & 1u) v0 = -v0;
        if ((sw >> (sh + 1u)) & 1u) v1 = -v1;
        if ((sw >> (sh + 2u)) & 1u) v2 = -v2;
        if ((sw >> (sh + 3u)) & 1u) v3 = -v3;
    }

    // In-thread Sylvester butterflies for stride 1 and stride 2.
    {
        const float a0 = v0 + v1, a1 = v0 - v1;
        const float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2;
        v1 = a1 + a3; v3 = a1 - a3;
    }

    // Warp-shuffle Sylvester butterflies for strides 4, 8, 16, 32, 64.
    #pragma unroll
    for (int xb = 1; xb <= 16; xb <<= 1) {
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

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, xb));
    }
    if (amax < 1e-8f) amax = 1e-8f;
    const float s_inv = 127.0f / amax;

    auto qclamp = [s_inv](float x) -> int32_t {
        float r = rintf(x * s_inv);
        if (r < -127.0f) r = -127.0f;
        if (r > 127.0f) r = 127.0f;
        return static_cast<int32_t>(r);
    };
    const int32_t q0 = qclamp(v0);
    const int32_t q1 = qclamp(v1);
    const int32_t q2 = qclamp(v2);
    const int32_t q3 = qclamp(v3);

    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    *reinterpret_cast<uint32_t*>(a_out + base + off) = packed;

    int32_t s = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int xb = 16; xb >= 1; xb >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, xb);
    }
    if (lane == 0u) {
        scale_out[gblk] = amax / 127.0f;
        if (sum_out != nullptr) sum_out[gblk] = s;
    }
}

}  // namespace

// ---- FitqWorkspace ----
FitqWorkspace::~FitqWorkspace() { release(); }

bool FitqWorkspace::init(std::string& err) {
    if (cublas_ != nullptr) return true;
    const cublasStatus_t st = cublasCreate(&cublas_);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasCreate failed for FitqWorkspace (status " + std::to_string(static_cast<int>(st)) + ")";
        cublas_ = nullptr;
        return false;
    }
    return true;
}

void FitqWorkspace::release() noexcept {
    if (d_x_rot)   { cudaFree(d_x_rot);   d_x_rot = nullptr; }
    if (d_x_q)     { cudaFree(d_x_q);     d_x_q = nullptr; }
    if (d_x_scale) { cudaFree(d_x_scale); d_x_scale = nullptr; }
    if (d_x_sum)   { cudaFree(d_x_sum);   d_x_sum = nullptr; }
    if (d_w_i8)    { cudaFree(d_w_i8);    d_w_i8 = nullptr; }
    if (d_acc_i32) { cudaFree(d_acc_i32); d_acc_i32 = nullptr; }
    if (d_y_tmp)   { cudaFree(d_y_tmp);   d_y_tmp = nullptr; }
    if (d_moe_mid)  { cudaFree(d_moe_mid);  d_moe_mid = nullptr; }
    if (d_moe_act)  { cudaFree(d_moe_act);  d_moe_act = nullptr; }
    if (d_moe_out)  { cudaFree(d_moe_out);  d_moe_out = nullptr; }
    if (d_moe_plan) { cudaFree(d_moe_plan); d_moe_plan = nullptr; }
    if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    for (int i = 0; i < kNumAuxStreams; ++i) {
        if (ev_join_[i]) { cudaEventDestroy(ev_join_[i]); ev_join_[i] = nullptr; }
        if (aux_streams_[i]) { cudaStreamDestroy(aux_streams_[i]); aux_streams_[i] = nullptr; }
    }
    if (cublas_)    { cublasDestroy(cublas_); cublas_ = nullptr; }
    cap_x_rot_ = cap_x_q_ = cap_x_blk_ = cap_w_i8_ = cap_acc_i32_ = cap_y_tmp_ = 0;
    cap_moe_mid_ = cap_moe_act_ = cap_moe_out_ = cap_moe_plan_ = 0;
}

bool FitqWorkspace::ensure_aux_streams(std::string& err) {
    if (ev_fork_ != nullptr) return true;
    if (!cuda_check(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming), "ev_fork create", err)) return false;
    for (int i = 0; i < kNumAuxStreams; ++i) {
        if (!cuda_check(cudaStreamCreateWithFlags(&aux_streams_[i], cudaStreamNonBlocking), "aux_stream create", err) ||
            !cuda_check(cudaEventCreateWithFlags(&ev_join_[i], cudaEventDisableTiming), "ev_join create", err)) {
            return false;
        }
    }
    return true;
}

template <typename T>
static bool ensure_buf(T*& ptr, size_t& cap, size_t need, const char* label, std::string& err) {
    if (need <= cap && ptr != nullptr) return true;
    if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
        cap = 0;
    }
    if (need == 0) return true;
    const cudaError_t rc = cudaMalloc(&ptr, need * sizeof(T));
    if (rc != cudaSuccess) {
        err = std::string("FitqWorkspace cudaMalloc failed for ") + label + ": " + cudaGetErrorString(rc);
        return false;
    }
    cap = need;
    return true;
}

bool FitqWorkspace::ensure_act(size_t max_tokens, size_t max_k, size_t min_a8_block, std::string& err) {
    const size_t elems = max_tokens * max_k;
    const size_t blk = (min_a8_block == 0) ? max_k : std::min(min_a8_block, max_k);
    const size_t n_blk = (blk > 0) ? (max_tokens * ((max_k + blk - 1) / blk)) : max_tokens;
    if (!ensure_buf(d_x_rot, cap_x_rot_, elems, "d_x_rot", err)) return false;
    if (!ensure_buf(d_x_q, cap_x_q_, elems, "d_x_q", err)) return false;
    size_t cap_s = cap_x_blk_;
    if (!ensure_buf(d_x_scale, cap_s, n_blk, "d_x_scale", err)) return false;
    size_t cap_sum = cap_x_blk_;
    if (!ensure_buf(d_x_sum, cap_sum, n_blk, "d_x_sum", err)) return false;
    cap_x_blk_ = std::min(cap_s, cap_sum);
    return true;
}

bool FitqWorkspace::ensure_moe_act(size_t max_tokens, size_t max_slots, size_t hidden_dim, size_t inter_dim,
                                   size_t gu_blk, size_t dn_blk, bool need_x_rot, std::string& err) {
    const size_t q_elems = std::max(max_tokens * hidden_dim, max_slots * inter_dim);
    const size_t rot_elems = need_x_rot ? (max_tokens * hidden_dim) : 0u;
    const size_t gu_b = (gu_blk > 0) ? ((hidden_dim + gu_blk - 1) / gu_blk) : 1u;
    const size_t dn_b = (dn_blk > 0) ? ((inter_dim + dn_blk - 1) / dn_blk) : 1u;
    const size_t n_blk = std::max(max_tokens * gu_b, max_slots * dn_b);
    if (rot_elems > 0 && !ensure_buf(d_x_rot, cap_x_rot_, rot_elems, "d_x_rot", err)) return false;
    if (!ensure_buf(d_x_q, cap_x_q_, q_elems, "d_x_q", err)) return false;
    size_t cap_s = cap_x_blk_;
    if (!ensure_buf(d_x_scale, cap_s, n_blk, "d_x_scale", err)) return false;
    size_t cap_sum = cap_x_blk_;
    if (!ensure_buf(d_x_sum, cap_sum, n_blk, "d_x_sum", err)) return false;
    cap_x_blk_ = std::min(cap_s, cap_sum);
    return true;
}

bool FitqWorkspace::ensure_unpack(size_t max_elements, std::string& err) {
    return ensure_buf(d_w_i8, cap_w_i8_, max_elements, "d_w_i8", err);
}

bool FitqWorkspace::ensure_gemm_i32(size_t max_elements, std::string& err) {
    return ensure_buf(d_acc_i32, cap_acc_i32_, max_elements, "d_acc_i32", err);
}

bool FitqWorkspace::ensure_out_tmp(size_t max_elements, std::string& err) {
    return ensure_buf(d_y_tmp, cap_y_tmp_, max_elements, "d_y_tmp", err);
}

bool FitqWorkspace::ensure_moe_tmp(size_t max_tokens, size_t max_topk, size_t max_inter, size_t max_hidden, std::string& err) {
    const size_t slots = max_tokens * max_topk;
    if (max_inter > 0) {
        if (!ensure_buf(d_moe_mid, cap_moe_mid_, slots * 2u * max_inter, "d_moe_mid", err)) return false;
    }
    if (max_hidden > 0) {
        if (!ensure_buf(d_moe_act, cap_moe_act_, slots * max_inter, "d_moe_act", err)) return false;
        if (!ensure_buf(d_moe_out, cap_moe_out_, slots * max_hidden, "d_moe_out", err)) return false;
    }
    return true;
}

bool FitqWorkspace::ensure_moe_plan(size_t max_experts, size_t max_slots, std::string& err) {
    // Layout: [1 n_work] + 3 * max_work (eid, off, cnt) + 2 * max_slots (sorted_slot, sorted_tok)
    //       + max_experts (exp_cnt) + (max_experts + 1) (exp_off).
    // max_work <= max_experts + max_slots / 32 + 16 (covers both decode and BM=32 prefill tiles).
    const size_t max_work = max_experts + max_slots + 16u;
    const size_t need = 16u + 3u * max_work + 2u * max_slots + 2u * max_experts + 16u;
    return ensure_buf(d_moe_plan, cap_moe_plan_, need, "d_moe_plan", err);
}

static bool launch_fwht_f32(
    const float* d_in,
    float* d_out,
    uint32_t M,
    uint32_t len,
    uint32_t block_size,
    const uint32_t* d_signs,
    bool pre_sign,
    const uint32_t* d_output_mask,
    cudaStream_t stream,
    std::string& err) {
    if (M == 0 || len == 0 || !is_pow2_u32(block_size) || (len % block_size) != 0) {
        err = "fitq_fwht: invalid dimensions or non-power-of-2 block_size";
        return false;
    }
    if (block_size == 1u) {
        if (d_signs == nullptr && d_output_mask == nullptr && d_in == d_out) return true;
        const size_t total = static_cast<size_t>(M) * static_cast<size_t>(len);
        const uint32_t threads = 256u;
        const uint32_t grid = static_cast<uint32_t>((total + threads - 1u) / threads);
        fitq_sign_only_f32_kernel<<<grid, threads, 0, stream>>>(d_in, d_out, M, len, d_signs, d_output_mask);
        return cuda_check(cudaGetLastError(), "fitq_sign_only_f32_kernel", err);
    }
    if (!pre_sign && block_size == 128u && (len % 128u) == 0u) {
        const uint32_t n_blocks = len >> 7;
        const uint32_t total_blks = M * n_blocks;
        const uint32_t grid = (total_blks + 3u) >> 2;
        fitq_unrot128_f32_kernel<<<grid, 128, 0, stream>>>(
            d_in, d_out, M, len, n_blocks, d_signs, d_output_mask);
        return cuda_check(cudaGetLastError(), "fitq_unrot128_f32_kernel", err);
    }
    if (block_size > 8192u) {
        err = "fitq_fwht: block_size > 8192 not supported in single-pass shared memory";
        return false;
    }
    const uint32_t blocks_per_row = len / block_size;
    const uint32_t grid = M * blocks_per_row;
    const uint32_t threads = std::min<uint32_t>(256u, std::max<uint32_t>(32u, block_size >> 1));
    const size_t smem_bytes = static_cast<size_t>(block_size) * sizeof(float);
    fitq_fwht_blocks_f32_kernel<<<grid, threads, smem_bytes, stream>>>(
        d_in, d_out, len, block_size, d_signs, pre_sign ? 1 : 0, d_output_mask);
    return cuda_check(cudaGetLastError(), "fitq_fwht_blocks_f32_kernel", err);
}

bool fitq_rotate_quantize_a8_f32(
    const float* d_x_in,
    uint32_t M,
    uint32_t K,
    uint32_t rot_in,
    const uint32_t* d_sign_in,
    uint32_t a8_block_size,
    float* d_x_rot_scratch,
    int8_t* d_x_q,
    float* d_x_scale,
    int32_t* d_x_sum,
    cudaStream_t stream,
    std::string& err) {
    const uint32_t eff_blk = static_cast<uint32_t>(
        strata::quant::fitq::effective_a8_block_size(K, a8_block_size));
    if (eff_blk == 0 || (K % eff_blk) != 0) {
        err = "fitq_rotate_quantize_a8_f32: invalid effective a8 block size";
        return false;
    }
    const uint32_t n_blocks = K / eff_blk;
    if (rot_in == 128u && eff_blk == 128u && (K % 128u) == 0u) {
        const uint32_t total_blks = M * n_blocks;
        const uint32_t grid = (total_blks + 3u) >> 2;
        fitq_fwht128_quantize_a8_f32_kernel<<<grid, 128, 0, stream>>>(
            d_x_in, M, K, n_blocks, d_sign_in, d_x_q, d_x_scale, d_x_sum);
        return cuda_check(cudaGetLastError(), "fitq_fwht128_quantize_a8_f32_kernel", err);
    }
    if (!launch_fwht_f32(d_x_in, d_x_rot_scratch, M, K, rot_in, d_sign_in, true, nullptr, stream, err)) {
        return false;
    }
    const uint32_t grid = M * n_blocks;
    fitq_quantize_a8_f32_kernel<<<grid, 128, 0, stream>>>(
        d_x_rot_scratch, K, eff_blk, n_blocks, d_x_q, d_x_scale, d_x_sum);
    return cuda_check(cudaGetLastError(), "fitq_quantize_a8_f32_kernel", err);
}

bool fitq_unrotate_f32(
    const float* d_y_rot,
    float* d_y_out,
    uint32_t M,
    uint32_t N,
    uint32_t rot_out,
    const uint32_t* d_sign_out,
    cudaStream_t stream,
    std::string& err,
    const uint32_t* d_output_mask) {
    return launch_fwht_f32(d_y_rot, d_y_out, M, N, rot_out, d_sign_out, false, d_output_mask, stream, err);
}

}  // namespace strata::kernels::fitq
