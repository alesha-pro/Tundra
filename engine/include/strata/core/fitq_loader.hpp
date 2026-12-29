// SPDX-License-Identifier: MIT
// include/strata/core/fitq_loader.hpp - Thin bridge connecting model-agnostic strata_fitq to Tundra's
// WeightTable, NativeHead, NativeEmbed, PleTable, Verifier, and Prefill.
//
// Supports both FITQ 2.0 (primary, sharded safetensors) and deprecated FITQ 1.0 (.fitq container)
// transparently via FitqArchive and strata::kernels::fitq.
#pragma once

#include "strata/artifact/fitq_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/fitq_cuda.hpp"
#include "strata/kernels/ngram.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

class WeightTable;

// Owns native compressed FITQ routed MoE weights on GPU for all layers [layer_lo, layer_hi)
// and dispatches forward_layer() via model-agnostic strata::kernels::fitq::fitq_moe_forward_f32().
class FitqMoeStore {
public:
    FitqMoeStore();
    ~FitqMoeStore();
    FitqMoeStore(const FitqMoeStore&) = delete;
    FitqMoeStore& operator=(const FitqMoeStore&) = delete;

    bool load(const strata::artifact::fitq::FitqArchive& archive,
              const ModelGeometry& g,
              int layer_lo,
              int layer_hi,
              std::string& err);

    void unload() noexcept;

    bool loaded() const noexcept;
    bool has_layer(int layer) const noexcept;
    uint64_t weight_bytes() const noexcept;

    // Pre-allocate scratch buffers before CUDA graph capture so forward_layer() never allocates.
    bool prepare_workspace(uint32_t max_tokens, uint32_t top_k, std::string& err) const;

    bool forward_layer(
        int layer,
        const float* d_x_in,
        const int32_t* d_expert_ids,
        const float* d_expert_weights,
        float* d_y_out,
        uint32_t M,
        uint32_t top_k,
        bool accumulate,
        void* stream,
        std::string& err,
        const float* d_shared = nullptr,
        const float* d_sg = nullptr,
        void* bo_ready_event = nullptr) const;

    bool init_gated_shared(
        const float* d_shared,
        const float* d_sg,
        float* d_bo,
        uint32_t M,
        uint32_t N,
        void* stream,
        std::string& err,
        bool accumulate = false) const;

    // Optionally cache compressed native FITQ dense projections in remaining free VRAM (leaving at least
    // reserve_bytes free) so prefill can run exact native FITQ INT8 Tensor Cores instead of FP16 dequant.
    bool load_dense_prefill(
        const strata::artifact::fitq::FitqArchive& archive,
        const ModelGeometry& g,
        const WeightTable& weights,
        uint64_t reserve_bytes,
        std::string& err,
        int layer_lo = 0,
        int layer_hi = 0);

    bool has_dense_prefill(const void* native_data) const noexcept;

    bool dense_prefill_16_to_f32(
        const void* native_data,
        const uint16_t* d_x_in,
        float* d_y_out,
        uint32_t M,
        uint32_t ldx,
        uint32_t ldy,
        bool x_is_bf16,
        void* stream,
        std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Discover ordered PLE table shard tensor names inside a FITQ 2.0 or deprecated FITQ 1.0 archive.
bool fitq_find_ple_shards(
    const strata::artifact::fitq::FitqArchive& archive,
    std::vector<std::string>& out_tensor_names);

// Read PLE n-gram hash constants (ngram_heads_offsets / ngram_heads_vocab_sizes) if stored in archive.
bool fitq_read_ple_consts(
    const strata::artifact::fitq::FitqArchive& archive,
    strata::kernels::PleConsts& out,
    std::string& err);

}  // namespace strata::core
