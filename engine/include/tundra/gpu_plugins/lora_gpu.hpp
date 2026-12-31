// SPDX-License-Identifier: MIT
#pragma once

// CUDA runtime bank for GGUF LoRA adapters (`y += (alpha / r) * scale * B(A(x))`).
//
// Properties:
//   - Zero device allocations and zero kernel launches when inactive or when
//     every adapter has `scale == 0`.
//   - Full CUDA Graph capture compatibility: fixed-capacity device scratch
//     buffers `tmp[kLoraChunkTok, max_rank]` allocated once at load time per
//     device and stream lane (`Main` vs `SharedAux`), zero dynamic allocation
//     during capture or replay.
//   - Supports stacked adapters in CLI order across F32, F16, and BF16 weights,
//     and F32, F16, or BF16 input activations with F32 output accumulation.

#include "tundra/core/lora.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tundra::gpu_plugins {

inline constexpr int kLoraChunkTok = 64;
inline constexpr int kLoraMaxDevices = 16;

enum class LoraStreamLane : int {
    Main = 0,
    SharedAux = 1,
};

// A grouped launch owns [start[0], start[*groups]). For decode and
// verification dst maps a sorted row back to a token/slot. Prefill keeps
// the sorted rows through the down projection and supplies sorted ids.
// With no plan, rows are contiguous in token/slot order.
struct RoutedRows {
    const int32_t* ids;
    int rows;
    int top_k;
    const int32_t* tok = nullptr;
    const int32_t* dst = nullptr;
    const int32_t* start = nullptr;
    const int32_t* groups = nullptr;
};

inline constexpr int kMoePromptChunk = 2048;
struct PromptExpertBatch {
    static constexpr int capacity = 128;
    unsigned long long ptr[capacity];
    int32_t bounds[capacity + 1];
    int32_t count;
};

struct PromptExpertScratch {
    PromptExpertBatch* plan;
    int32_t* sorted_ids;
    int32_t* identity;
    void* xq;
    void* projections;
};

class LoraBankGPU {
public:
    LoraBankGPU() = default;
    ~LoraBankGPU();

    LoraBankGPU(const LoraBankGPU&) = delete;
    LoraBankGPU& operator=(const LoraBankGPU&) = delete;

    // Reset and free all device buffers across all initialized GPUs.
    void clear() noexcept;

    // Stage validated host adapters (`effective_scale == 0` pairs are skipped
    // with zero VRAM and zero runtime kernel launches unless
    // `keep_zero_scale_adapters` is true for dynamic HTTP `lora_scales`
    // switching in serve mode) and upload to the current CUDA device when at
    // least one staged pair exists.
    bool init(const std::vector<core::LoraAdapterData>& adapters,
              int32_t model_layers,
              std::string& err,
              int prompt_top_k = 0,
              bool keep_zero_scale_adapters = false);

    // Preflight per-adapter runtime scales without mutating bank state (validates
    // scale count, finiteness, and effective per-pair products across all entries).
    bool validate_adapter_scales(const std::vector<float>& scales, std::string& err) const;

    // Dynamically update per-adapter runtime scales (host-only O(pairs), zero
    // device allocation, zero spills). Setting all scales to 0 deactivates the
    // bank cleanly (`active() == false`, zero kernel launches, bit-exact parity).
    bool set_adapter_scales(const std::vector<float>& scales, std::string& err);

    // Ensure the active LoRA slab and scratch buffers are replicated onto the
    // caller's current CUDA device (used by `--layer-split` multi-GPU stages).
    bool replicate_to_current_device(std::string& err);

    // True when at least one non-zero LoRA pair is active on the GPU.
    bool active() const noexcept { return active_; }

    uint64_t digest() const noexcept { return digest_; }
    int32_t max_rank() const noexcept { return max_rank_; }
    std::size_t active_pair_count() const noexcept { return active_pairs_; }
    std::size_t num_adapters() const noexcept { return active_adapters_; }
    std::size_t loaded_adapter_count() const noexcept { return adapter_names_.size(); }
    const std::vector<std::string>& adapter_names() const noexcept { return adapter_names_; }
    const std::vector<float>& default_scales() const noexcept { return default_scales_; }
    const std::vector<float>& active_scales() const noexcept { return active_scales_; }
    std::string info_lora_adapters() const;
    std::size_t vram_bytes() const noexcept {
        if (host_slab_.empty() || num_devices_ <= 0) return 0u;
        const std::size_t tmp_bytes =
            2u * static_cast<std::size_t>(kLoraChunkTok) * static_cast<std::size_t>(max_rank_) * sizeof(float);
        return static_cast<std::size_t>(num_devices_) * (host_slab_.size() + tmp_bytes + moe_bytes_);
    }

    // Fast O(1) bitmask queries used outside inner loops and during graph capture.
    bool has(int32_t layer, core::LoraTarget target) const noexcept {
        if (!active_) return false;
        const auto t = static_cast<uint32_t>(target);
        if (t >= core::kLoraTargetCount) return false;
        const uint64_t bit = uint64_t{1} << t;
        if (layer < 0) return (head_mask_ & bit) != 0ULL;
        if (static_cast<std::size_t>(layer) >= layer_masks_.size()) return false;
        return (layer_masks_[static_cast<std::size_t>(layer)] & bit) != 0ULL;
    }

    bool has_layer(int32_t layer) const noexcept {
        if (!active_ || layer < 0 || static_cast<std::size_t>(layer) >= layer_masks_.size()) return false;
        return layer_masks_[static_cast<std::size_t>(layer)] != 0ULL;
    }

    bool has_moe_exps(int32_t layer) const noexcept {
        return has(layer, core::LoraTarget::MoeGateExps) || has(layer, core::LoraTarget::MoeUpExps) ||
               has(layer, core::LoraTarget::MoeDownExps);
    }
    bool any_moe_exps() const noexcept { return active_ && any_moe_exps_; }
    bool any_moe_exps_staged() const noexcept { return moe_rows_ > 0; }
    int moe_row_capacity() const noexcept { return moe_rows_; }
    std::size_t device_bytes() const noexcept {
        return host_slab_.size() + 2ull * kLoraChunkTok * max_rank_ * sizeof(float) + moe_bytes_;
    }

    cudaError_t apply_moe(int layer, core::LoraTarget target, RoutedRows rows,
                          const float* x, int n_in, float* y, int n_out, cudaStream_t stream) const noexcept;
    cudaError_t apply_moe_bf16_to_bf16(int layer, core::LoraTarget target, RoutedRows rows,
                                       const void* x_bf16, int n_in, void* y_bf16, int n_out,
                                       cudaStream_t stream) const noexcept;
    cudaError_t apply_moe_bf16_to_f32(int layer, core::LoraTarget target, RoutedRows rows,
                                      const void* x_bf16, int n_in, float* y_f32, int n_out,
                                      cudaStream_t stream) const noexcept;
    cudaError_t prepare_prompt(PromptExpertScratch& out, const int32_t* ids, const int32_t* slot,
                               int rows, int width, int ff, cudaStream_t stream) const noexcept;
    static cudaError_t upload_batch(PromptExpertBatch* plan, const PromptExpertBatch& batch,
                                    cudaStream_t stream) noexcept;

    bool has_head() const noexcept { return has(-1, core::LoraTarget::LmHead); }

    bool has_gdn(int32_t layer) const noexcept {
        if (!active_ || layer < 0 || static_cast<std::size_t>(layer) >= layer_masks_.size()) return false;
        constexpr uint64_t kMask = (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::GdnQkv)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::GdnGate)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::GdnSsmAlpha)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::GdnSsmBeta)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::GdnSsmOut));
        return (layer_masks_[static_cast<std::size_t>(layer)] & kMask) != 0ULL;
    }

    bool has_gdn_ab(int32_t layer) const noexcept {
        if (!active_ || layer < 0 || static_cast<std::size_t>(layer) >= layer_masks_.size()) return false;
        constexpr uint64_t kMask = (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::GdnSsmAlpha)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::GdnSsmBeta));
        return (layer_masks_[static_cast<std::size_t>(layer)] & kMask) != 0ULL;
    }

    bool has_any_gdn_ab() const noexcept { return any_gdn_ab_; }

    bool has_qsa(int32_t layer) const noexcept {
        if (!active_ || layer < 0 || static_cast<std::size_t>(layer) >= layer_masks_.size()) return false;
        constexpr uint64_t kMask = (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::AttnQ)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::AttnK)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::AttnV)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::AttnOutput)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::IdxQProj)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::IdxKProj));
        return (layer_masks_[static_cast<std::size_t>(layer)] & kMask) != 0ULL;
    }

    bool has_qsa_idx(int32_t layer) const noexcept {
        if (!active_ || layer < 0 || static_cast<std::size_t>(layer) >= layer_masks_.size()) return false;
        constexpr uint64_t kMask = (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::IdxQProj)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::IdxKProj));
        return (layer_masks_[static_cast<std::size_t>(layer)] & kMask) != 0ULL;
    }

    bool has_router(int32_t layer) const noexcept {
        return has(layer, core::LoraTarget::MoeRouter);
    }

    bool has_shared(int32_t layer) const noexcept {
        if (!active_ || layer < 0 || static_cast<std::size_t>(layer) >= layer_masks_.size()) return false;
        constexpr uint64_t kMask = (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::SharedGate)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::SharedUp)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::SharedDown)) |
                                   (uint64_t{1} << static_cast<uint32_t>(core::LoraTarget::SharedGateInp));
        return (layer_masks_[static_cast<std::size_t>(layer)] & kMask) != 0ULL;
    }

    // Apply all stacked active LoRA adapters for `(layer, target)` into `y`:
    //   y[t, o] += sum_i scale_i * B_i(A_i(x[t, :]))
    // `x_ld` and `y_ld` are row strides in elements. Safe inside CUDA Graph capture.
    cudaError_t apply_f32(int32_t layer,
                          core::LoraTarget target,
                          const float* x,
                          int64_t x_ld,
                          float* y,
                          int64_t y_ld,
                          int n_tok,
                          cudaStream_t stream,
                          LoraStreamLane lane = LoraStreamLane::Main) const noexcept;

    cudaError_t apply_f16(int32_t layer,
                          core::LoraTarget target,
                          const void* x_f16,
                          int64_t x_ld,
                          float* y,
                          int64_t y_ld,
                          int n_tok,
                          cudaStream_t stream,
                          LoraStreamLane lane = LoraStreamLane::Main) const noexcept;

    cudaError_t apply_bf16(int32_t layer,
                           core::LoraTarget target,
                           const void* x_bf16,
                           int64_t x_ld,
                           float* y,
                           int64_t y_ld,
                           int n_tok,
                           cudaStream_t stream,
                           LoraStreamLane lane = LoraStreamLane::Main) const noexcept;

    cudaError_t apply_f16_to_f16(int32_t layer,
                                 core::LoraTarget target,
                                 const void* x_f16,
                                 int64_t x_ld,
                                 void* y_f16,
                                 int64_t y_ld,
                                 int n_tok,
                                 cudaStream_t stream,
                                 LoraStreamLane lane = LoraStreamLane::Main) const noexcept;

    cudaError_t apply_bf16_to_bf16(int32_t layer,
                                   core::LoraTarget target,
                                   const void* x_bf16,
                                   int64_t x_ld,
                                   void* y_bf16,
                                   int64_t y_ld,
                                   int n_tok,
                                   cudaStream_t stream,
                                   LoraStreamLane lane = LoraStreamLane::Main) const noexcept;

    // GDN gate/beta epilogue after separate alpha/beta projections + LoRA deltas:
    //   gate_out = softplus(alpha + dt) * ssm_a
    //   beta_out = sigmoid(beta)
    static cudaError_t gdn_ab_epilogue(const float* alpha,
                                       const float* beta,
                                       const float* dt,
                                       const float* ssm_a,
                                       float* gate_out,
                                       float* beta_out,
                                       int hv,
                                       int n_tok,
                                       cudaStream_t stream) noexcept;

private:
    struct PairEntry {
        int32_t layer = -1;
        core::LoraTarget target = core::LoraTarget::Count;
        int32_t adapter_index = 0;
        int32_t n_in = 0;
        int32_t n_out = 0;
        int32_t rank = 0;
        core::LoraDType a_type = core::LoraDType::F32;
        core::LoraDType b_type = core::LoraDType::F32;
        float base_scale = 0.0f;
        float scale = 0.0f;
        std::size_t a_offset = 0;
        std::size_t b_offset = 0;
        int n_experts = 0;
        std::size_t map_offset = 0; // zero for a fully populated tensor
    };

    struct SlotRange {
        uint32_t begin = 0;
        uint32_t count = 0;
    };

    struct DeviceImage {
        uint8_t* slab = nullptr;
        float* tmp[2] = {nullptr, nullptr};
        uint8_t* moe = nullptr;
        bool ready = false;
    };

    void rebuild_active_state() noexcept;

    cudaError_t apply_moe_typed(int layer,
                                core::LoraTarget target,
                                RoutedRows rows,
                                const void* x,
                                core::LoraDType x_type,
                                int n_in,
                                void* y,
                                core::LoraDType y_type,
                                int n_out,
                                cudaStream_t stream) const noexcept;

    cudaError_t apply_typed(int32_t layer,
                            core::LoraTarget target,
                            const void* x,
                            core::LoraDType x_type,
                            int64_t x_ld,
                            void* y,
                            core::LoraDType y_type,
                            int64_t y_ld,
                            int n_tok,
                            cudaStream_t stream,
                            LoraStreamLane lane) const noexcept;

    std::size_t slot_index(int32_t layer, core::LoraTarget target) const noexcept {
        const std::size_t t = static_cast<std::size_t>(target);
        if (layer < 0) return static_cast<std::size_t>(model_layers_) * core::kLoraTargetCount + t;
        return static_cast<std::size_t>(layer) * core::kLoraTargetCount + t;
    }

    int moe_rows_ = 0;
    int moe_width_ = 0, moe_ff_ = 0;
    std::size_t moe_bytes_ = 0, prompt_offset_ = 0;
    bool active_ = false;
    bool any_gdn_ab_ = false;
    bool any_moe_exps_ = false;
    int32_t model_layers_ = 0;
    int32_t max_rank_ = 0;
    std::size_t active_adapters_ = 0;
    std::size_t active_pairs_ = 0;
    uint64_t digest_ = 0;
    uint64_t head_mask_ = 0;
    std::vector<std::string> adapter_names_;
    std::vector<float> default_scales_;
    std::vector<float> active_scales_;
    std::vector<uint64_t> adapter_digests_;
    std::vector<uint8_t> adapter_staged_;
    std::vector<uint64_t> layer_masks_;
    std::vector<SlotRange> slot_ranges_;
    std::vector<PairEntry> entries_;
    std::vector<uint8_t> host_slab_;

    int primary_device_ = -1;
    int num_devices_ = 0;
    std::array<DeviceImage, kLoraMaxDevices> devices_{};
};

// Process-wide bank used by the native Qwen4 / Flash-Next verify and prefill paths.
LoraBankGPU& global_lora_bank() noexcept;

} // namespace tundra::gpu_plugins
