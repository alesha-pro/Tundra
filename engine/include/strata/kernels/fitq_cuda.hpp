// SPDX-License-Identifier: MIT
// include/strata/kernels/fitq_cuda.hpp - Model-agnostic FITQ 2.0 CUDA execution engine.
//
// Zero model-specific dimensions or tensor naming assumptions:
//   - Works for any [N, K] (positive multiples of 16), any power-of-2 rot_in / rot_out,
//     any a8_block_size (128 for FITQ 2.0 default, 0 for whole-token A8), and all 15 FITQ 2.0
//     codes (fq0p5..fq6) plus plain8.
//   - Designed for zero register spills on Ampere (sm_86 / sm_80) under SpillGate.
#pragma once

#include "strata/quant/fitq_codecs.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(STRATA_FITQ_HAVE_CUDA)
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace strata::kernels::fitq {

using strata::quant::fitq::FitqCode;
using strata::quant::fitq::TileOrder;

struct FitqDeviceMatrix {
    FitqCode        code          = FitqCode::Unknown;
    uint32_t        N             = 0;       // output rows (multiple of 16)
    uint32_t        K             = 0;       // input cols (multiple of 16)
    uint32_t        rot_in        = 1;       // input Hadamard block size (power of 2 dividing K; 1 = none)
    uint32_t        rot_out       = 1;       // output Hadamard block size (power of 2 dividing N; 1 = none)
    uint32_t        a8_block_size = 128;     // 128 for FITQ 2.0 default, 0 = whole-token
    float           unit          = 1.0f;    // stored FP32 unit (1.0f for plain8)
    float           centre        = 0.0f;    // mathematical centre (raw unsigned q centre)
    bool            needs_s8_bias = false;   // true iff q can exceed 127 (apply q ^ 0x80 and centre - 128)
    const void*     d_weights     = nullptr; // normalized [N/16, K/16, W] u32 tiles (packed) or [N, K] u8 (plain8)
    const float*    d_srow        = nullptr; // unified FP32 [N] row scales on device
    const uint32_t* d_sign_in     = nullptr; // [ceil(K/32)] u32 on device (nullptr iff rot_in == 1)
    const uint32_t* d_sign_out    = nullptr; // [ceil(N/32)] u32 on device (nullptr iff rot_out == 1)
    const uint32_t* d_output_mask = nullptr; // [ceil(N/32)] u32 on device (bit 1=keep, 0=zero; nullptr=all 1s)
};

// Host upload descriptor for one FITQ 2.0 matrix (InputMajor on disk or OutputMajor pre-repacked).
struct FitqUploadMatrixDesc {
    FitqCode        code          = FitqCode::Unknown;
    TileOrder       src_order     = TileOrder::InputMajor;
    uint32_t        N             = 0;
    uint32_t        K             = 0;
    uint32_t        rot_in        = 1;
    uint32_t        rot_out       = 1;
    uint32_t        a8_block_size = 128;
    float           unit          = 1.0f;
    const void*     h_weights     = nullptr; // raw streams (u32) or u8 bytes
    size_t          weight_bytes  = 0;
    const float*    h_srow_fp32   = nullptr; // FP32 [N] row scales
    const uint32_t* h_sign_in     = nullptr; // optional: if d_sign_in_shared is null, uploaded into allocation
    const uint32_t* h_sign_out    = nullptr; // optional: uploaded when rot_out > 1
    const uint32_t* d_sign_in_shared = nullptr; // optional pre-uploaded shared sign_in vector on device
    const uint32_t* h_output_mask = nullptr; // optional: LSB-first [ceil(N/32)] u32 output mask (bit 1=keep, 0=zero)
};

// Device-side per-expert descriptor for model-agnostic grouped MoE execution.
// Each expert in a layer can independently use any FITQ 2.0 code or plain8.
struct FitqDeviceExpertDesc {
    uint8_t         code          = 0;       // static_cast<uint8_t>(FitqCode)
    uint8_t         needs_s8_bias = 0;
    uint16_t        w_words       = 0;       // u32 words per 16x16 tile (64 for plain8)
    uint32_t        rot_in        = 1;
    uint32_t        rot_out       = 1;
    float           unit          = 1.0f;
    float           centre        = 0.0f;
    const void*     d_weights     = nullptr;
    const float*    d_srow        = nullptr;
    const uint32_t* d_sign_in     = nullptr;
    const uint32_t* d_sign_out    = nullptr;
    const uint32_t* d_output_mask = nullptr; // optional [ceil(N/32)] u32 output mask (bit 1=keep, 0=zero)
};

enum class FitqMoeActivation : uint8_t {
    SwiGLU = 0,  // SiLU(gate) * up (fused_gate_up [2*I, H] or separate gate/up [I, H])
    Relu2  = 1,  // single-branch w1 [I, H] in d_gate_up/h_gate_up -> (clamped) ReLU^2 -> w2 [H, I] in d_down/h_down
};

struct FitqMoeLayerDevice {
    uint32_t n_experts     = 0;
    uint32_t hidden_dim    = 0;
    uint32_t inter_dim     = 0;
    uint32_t a8_block_size = 128;
    bool     fused_gate_up = true;           // true: gate_up is [2*inter_dim, hidden_dim] (or [inter_dim, hidden_dim] for Relu2)
    bool     interleaved_gate_up = false;    // SwiGLU only: true: even=gate, odd=up; false: [gate 0..I-1; up I..2I-1]
    FitqMoeActivation activation = FitqMoeActivation::SwiGLU;
    float    relu2_clamp_scale   = 0.0f;     // Relu2 only: >0 => (clamp * tanh(x / clamp))^2 for x > 0; <=0 => relu(x)^2
    uint32_t shared_gu_rot_in = 1;           // shared input rotation across gate/up or w1 experts (1 = none or per-expert)
    const uint32_t* d_shared_gu_sign_in = nullptr;

    // Device arrays of length n_experts
    const FitqDeviceExpertDesc* d_gate_up = nullptr;  // used when fused_gate_up == true
    const FitqDeviceExpertDesc* d_gate    = nullptr;  // used when fused_gate_up == false
    const FitqDeviceExpertDesc* d_up      = nullptr;  // used when fused_gate_up == false
    const FitqDeviceExpertDesc* d_down    = nullptr;

    // Host mirrors for prefill dispatch (length n_experts)
    std::vector<FitqDeviceMatrix> h_gate_up;
    std::vector<FitqDeviceMatrix> h_gate;
    std::vector<FitqDeviceMatrix> h_up;
    std::vector<FitqDeviceMatrix> h_down;
};

#if defined(STRATA_FITQ_HAVE_CUDA)

// Reusable scratch workspace for FITQ CUDA linear and MoE execution (zero per-call cudaMalloc in steady state).
class FitqWorkspace {
public:
    FitqWorkspace() = default;
    ~FitqWorkspace();
    FitqWorkspace(const FitqWorkspace&) = delete;
    FitqWorkspace& operator=(const FitqWorkspace&) = delete;

    bool init(std::string& err);
    void release() noexcept;

    bool ensure_act(size_t max_tokens, size_t max_k, size_t min_a8_block, std::string& err);
    bool ensure_moe_act(size_t max_tokens, size_t max_slots, size_t hidden_dim, size_t inter_dim,
                        size_t gu_blk, size_t dn_blk, bool need_x_rot, std::string& err);
    bool ensure_unpack(size_t max_elements, std::string& err);
    bool ensure_gemm_i32(size_t max_elements, std::string& err);
    bool ensure_out_tmp(size_t max_elements, std::string& err);
    bool ensure_moe_tmp(size_t max_tokens, size_t max_topk, size_t max_inter, size_t max_hidden, std::string& err);
    bool ensure_moe_plan(size_t max_experts, size_t max_slots, std::string& err);
    bool ensure_aux_streams(std::string& err);

    static constexpr int kNumAuxStreams = 4;
    cublasHandle_t cublas() const noexcept { return cublas_; }
    cudaStream_t aux_stream(int i) const noexcept { return aux_streams_[i]; }
    cudaEvent_t ev_fork() const noexcept { return ev_fork_; }
    cudaEvent_t ev_join(int i) const noexcept { return ev_join_[i]; }
    size_t moe_mid_cap() const noexcept { return cap_moe_mid_; }
    size_t moe_out_cap() const noexcept { return cap_moe_out_; }

    float*    d_x_rot    = nullptr;
    int8_t*   d_x_q      = nullptr;
    float*    d_x_scale  = nullptr;
    int32_t*  d_x_sum    = nullptr;
    int8_t*   d_w_i8     = nullptr;
    int32_t*  d_acc_i32  = nullptr;
    float*    d_y_tmp    = nullptr;
    float*    d_moe_mid  = nullptr;  // [M * top_k * 2 * inter_dim]
    float*    d_moe_act  = nullptr;  // [M * top_k * inter_dim]
    float*    d_moe_out  = nullptr;  // [M * top_k * hidden_dim] (used only by fallback paths)
    int32_t*  d_moe_plan = nullptr;  // GPU expert bucketing / tile work queue

private:
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t aux_streams_[kNumAuxStreams] = {};
    cudaEvent_t  ev_fork_ = nullptr;
    cudaEvent_t  ev_join_[kNumAuxStreams] = {};
    size_t cap_x_rot_    = 0;
    size_t cap_x_q_      = 0;
    size_t cap_x_blk_    = 0;
    size_t cap_w_i8_     = 0;
    size_t cap_acc_i32_  = 0;
    size_t cap_y_tmp_    = 0;
    size_t cap_moe_mid_  = 0;
    size_t cap_moe_act_  = 0;
    size_t cap_moe_out_  = 0;
    size_t cap_moe_plan_ = 0;
};

// Device bytes needed for one FitqUploadMatrixDesc (256-byte aligned sub-regions).
size_t fitq_matrix_device_bytes(const FitqUploadMatrixDesc& desc) noexcept;

// Upload one FITQ 2.0 matrix into caller-owned device buffer `d_buf` of size >= fitq_matrix_device_bytes(desc).
// Normalizes InputMajor tiles to OutputMajor [N/16, K/16, W] on device.
bool fitq_upload_matrix(
    const FitqUploadMatrixDesc& desc,
    void* d_buf,
    size_t d_buf_bytes,
    FitqDeviceMatrix& out,
    cudaStream_t stream,
    std::string& err);

// GPU FWHT + normative block-A8 quantization:
//   x_in [M, K] FP32 -> x_rot [M, K] FP32 -> x_q [M, K] int8, x_scale [M, n_blocks] FP32, x_sum [M, n_blocks] int32.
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
    std::string& err);

// GPU output FWHT unrotation + optional output_mask: y_rot [M, N] FP32 -> y_out [M, N] FP32 (in-place allowed).
bool fitq_unrotate_f32(
    const float* d_y_rot,
    float* d_y_out,
    uint32_t M,
    uint32_t N,
    uint32_t rot_out,
    const uint32_t* d_sign_out,
    cudaStream_t stream,
    std::string& err,
    const uint32_t* d_output_mask = nullptr);

// GPU dequantization of any FITQ matrix into row-major FP32 [N, K] or BF16 [N, K] (with full unrotation).
bool fitq_dequant_matrix_f32(
    const FitqDeviceMatrix& mat,
    float* d_out_f32,
    cudaStream_t stream,
    std::string& err);

bool fitq_dequant_matrix_bf16(
    const FitqDeviceMatrix& mat,
    uint16_t* d_out_bf16,
    float* d_f32_scratch,
    cudaStream_t stream,
    std::string& err);

// GPU dequantization of any FITQ matrix into standard 32-element Q8_0 blocks [N * (K / 32) * 34 B]
// (2-byte fp16 scale + 32 int8 quants per block).
bool fitq_dequant_matrix_q8_0(
    const FitqDeviceMatrix& mat,
    void* d_out_q8_0,
    float* d_f32_scratch,
    cudaStream_t stream,
    std::string& err);

// GPU native FITQ linear forward pass: Y [M, N] = X [M, K] * W^T.
// Supports both decode (M <= 32, fused warp dp4a + Split-K) and prefill (M > 32, INT8 Tensor Core cuBLAS).
// When pre_quantized == true, skips input rotation/A8 and reads pre-quantized (d_x_q, d_x_scale, d_x_sum)
// from workspace (lets shared-input projection groups rotate X once).
bool fitq_linear_forward_f32(
    const FitqDeviceMatrix& mat,
    FitqWorkspace& ws,
    const float* d_x_in,
    float* d_y_out,
    uint32_t M,
    bool pre_quantized,
    bool accumulate,
    cudaStream_t stream,
    std::string& err);

// GPU native FITQ dense linear forward from FP16 or BF16 activations [M, ldx] to FP32 [M, ldy].
// Uses fused block-128 FWHT+A8 + zero-spill Ampere INT8 Tensor Core kernel with fused rot_out=128
// when aligned, falling back cleanly to the general linear path for arbitrary shapes/rotations.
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
    std::string& err);

// GPU native FITQ dense linear forward from FP16 or BF16 activations [M, ldx] to FP16 or BF16 [M, ldy].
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
    std::string& err);

// GPU native FITQ grouped MoE forward pass for M tokens, top_k experts per token:
//   For each token m and slot k:
//     e = d_expert_ids[m * top_k + k], w = d_expert_weights[m * top_k + k]
//     mid = SiLU(gate_e(x[m])) * up_e(x[m])
//     y_out[m] += w * down_e(mid)
// When accumulate == false, overwrites d_y_out [M, hidden_dim]; when true, adds into d_y_out.
bool fitq_moe_forward_f32(
    const FitqMoeLayerDevice& layer,
    FitqWorkspace& ws,
    const float* d_x_in,              // [M, hidden_dim]
    const int32_t* d_expert_ids,      // [M, top_k]
    const float* d_expert_weights,    // [M, top_k]
    float* d_y_out,                   // [M, hidden_dim]
    uint32_t M,
    uint32_t top_k,
    bool accumulate,
    cudaStream_t stream,
    std::string& err,
    const float* d_shared = nullptr,  // optional [M, hidden_dim] shared expert output to fuse
    const float* d_sg = nullptr,      // optional [M] sigmoid gate for d_shared (nullptr -> gate=1.0)
    cudaEvent_t bo_ready_event = nullptr);  // optional event waited right before writing d_y_out

// Write or add d_bo[m, h] (+)= d_shared[m, h] * sigmoid(d_sg[m]).
// When d_sg == nullptr, gate weight is 1.0f.
bool fitq_init_gated_shared_f32(
    const float* d_shared,
    const float* d_sg,
    float* d_bo,
    uint32_t M,
    uint32_t N,
    cudaStream_t stream,
    std::string& err,
    bool accumulate = false);

#endif  // STRATA_FITQ_HAVE_CUDA

}  // namespace strata::kernels::fitq
