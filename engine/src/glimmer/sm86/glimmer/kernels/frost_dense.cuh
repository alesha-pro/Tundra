// SPDX-License-Identifier: MIT
#pragma once

#include "glimmer/kernels/linear.cuh"
#include "strata/quant/frost.hpp"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <mutex>

namespace glimmer::frost {

// Unified 72-byte K64 quantized activation block (8-byte aligned).
// - A32 mode (gate/up): d0 = FP16-rounded scale for cols [0..31],
//                       d1 = FP16-rounded scale for cols [32..63].
// - A64 mode (down):    d0 == d1 == FP32 scale for all 64 cols.
struct alignas(8) Q8Pair {
  uint2 q[8];
  float d0;
  float d1;
};
static_assert(sizeof(Q8Pair) == 72);

// Activation quantization granularity for dense FROST linear projections.
enum class ActMode : int {
  A32 = 0, // Independent K32 scales (default for gate/up and generic BF16 inputs)
  A64 = 1, // Single K64 FP32 scale (default for SwiGLU -> down)
};

// Required scratch bytes for one dense FROST projection job.
size_t dense_workspace_bytes(int m, int k_in, bool swiglu = false, int n_out = 0) noexcept;

// Clean-room dense FROST executor for SM86 (Muse-Glimmer-1.5-30B and TP1/TP2/TP3/TP4 shards).
// Parameters N_out (multiple of 16) and K_in (multiple of 128) are passed at runtime
// with no fixed MoE routing or expert cache. Codebooks are immutable per instance
// and staged outside CUDA Graph capture so capture/replay stays allocation-free.
class DenseCompute {
public:
  explicit DenseCompute(const tundra::frost::Books &books = tundra::frost::defaults);
  ~DenseCompute();

  DenseCompute(const DenseCompute &) = delete;
  DenseCompute &operator=(const DenseCompute &) = delete;

  // Stage immutable device books outside stream capture if not already staged.
  // Safe to invoke lazily inside an active CUDA Graph capture (adds 0 graph nodes).
  void prepare();

  // Execute a glimmer::linear::Job whose weights use FROST types 160 or 161.
  // Caller provides pre-allocated scratch; zero dynamic allocations occur here.
  void run(const linear::Job &j, void *scratch, size_t bytes, cudaStream_t st);

  // Direct dense matrix multiply from pre-quantized Q8Pair activations [M, K/64].
  // Supports optional fused dual projection (w1/y1 with same type, N, K) and
  // either BF16 or FP32 outputs. For M <= 16, M=1 and M=2..16 share the exact
  // same Split-K accumulation order for 0-ULP decode/verify parity.
  void matmul_q8(int type, const uint8_t *w0, const uint8_t *w1,
                 const Q8Pair *x_q8, void *y0, void *y1,
                 int m, int n, int k, int ld0, int ld1,
                 ActMode act_mode, bool out_bf16, cudaStream_t st);

  // Quantize BF16 [M, K] into K32-scaled Q8Pair [M, K/64] (A32).
  static void quantize_bf16_a32(const linear::bf *x, int m, int k,
                                Q8Pair *dst, cudaStream_t st);

  // Quantize BF16 [M, K] into K64-scaled Q8Pair [M, K/64] (A64).
  static void quantize_bf16_a64(const linear::bf *x, int m, int k,
                                Q8Pair *dst, cudaStream_t st);

  // Fused SwiGLU + K64 A64 quantization from BF16 gate/up [M, FF].
  // Optionally writes BF16 SwiGLU output when out_bf16 != nullptr.
  static void swiglu_bf16_to_a64(const linear::bf *gate, const linear::bf *up,
                                 int m, int ff, bool single_silu,
                                 Q8Pair *dst_q8, linear::bf *out_bf16,
                                 cudaStream_t st);

  // Fused SwiGLU + K64 A64 quantization from FP32 gate/up [M, FF].
  // Optionally writes BF16 SwiGLU output when out_bf16 != nullptr.
  static void swiglu_f32_to_a64(const float *gate, const float *up,
                                int m, int ff, bool single_silu,
                                Q8Pair *dst_q8, linear::bf *out_bf16,
                                cudaStream_t st);

  // Full dense FFN pass: BF16 x [M, D] -> gate/up (A32) -> SwiGLU (A64) -> down -> out [M, D].
  // Uses caller scratch only (0 dynamic allocations, CUDA Graph safe).
  void run_dense_ffn(const linear::Weight &w_gate, const linear::Weight &w_up,
                     const linear::Weight &w_down, const linear::bf *x,
                     int m, bool single_silu, linear::bf *out_bf16,
                     float *out_f32, void *scratch, size_t bytes,
                     cudaStream_t st);

  const tundra::frost::Books &books() const noexcept { return books_; }
  int device() const noexcept { return device_; }

private:
  tundra::frost::Books books_;
  int device_ = -1;
  uint2 *d_books_ = nullptr;
  std::once_flag staged_;
};

} // namespace glimmer::frost
