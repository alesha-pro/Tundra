// SPDX-License-Identifier: MIT
#pragma once

#include "tundra/gpu_plugins/lora_gpu.hpp"

namespace tundra::gpu_plugins {

cudaError_t routed_activation(const float* gate, const float* up, float* act, void* hq,
                              const int32_t* start, const int32_t* groups, int rows, int ff,
                              cudaStream_t stream) noexcept;

} // namespace tundra::gpu_plugins

#ifdef TUNDRA_WITH_LORA
#include "strata/kernels/iq_kernels.hpp"
#include "strata/quant/frost.hpp"

#include <cstdlib>
#include <mutex>

namespace tundra::gpu_plugins {

// Use the native split phases, so quantization, per-format scales, the group
// permutation and scatter stay identical to the regular grouped projection.
// The phase selector is process-wide. Only hold it for the host launch, never
// for device execution. A captured graph has no dependence on the selector.
inline bool grouped_experts(const strata::kernels::NativeExpertLayout& layout, int layer, int top_k,
                            const unsigned long long* ptr, const int32_t* start, const int32_t* groups,
                            const int32_t* dst, const int32_t* tok, int grid_groups, int rows,
                            const int32_t* ids, const float* x, const void* xq, void* scratch,
                            float* out, void* stream) {
    using core::LoraTarget;
    // The optional V2 implementations return before the split-phase switch.
    static const bool full_only = [] {
        const char* v = std::getenv("STRATA_EXPERT_V2");
        const char* k = std::getenv("STRATA_EXPERT_V2K");
        return (v && *v == '1') || (k && *k == '1');
    }();
    const int ff = static_cast<int>(layout.n_ff), width = static_cast<int>(layout.n_embd);
    if (full_only || layout.had_block || layout.gu_nib || ff % 32 || grid_groups <= 0 ||
        !tundra::frost::routed_lora_supported(layout.gu_type, layout.d_type) ||
        !strata::kernels::native_expert_supported(layout.gu_type, layout.d_type, width, ff)) return false;
    auto phase = [&](int number) {
        static std::mutex launch;
        const std::lock_guard<std::mutex> guard(launch);
        struct Restore {
            ~Restore() { strata::kernels::native_expert_set_mode(-1, 0); }
        } restore;
        strata::kernels::native_expert_set_mode(0, number);
        strata::kernels::native_expert_grouped(layout, ptr, start, groups, dst, tok, grid_groups,
                                               rows, xq, scratch, out, stream);
    };
    const auto& bank = global_lora_bank();
    const RoutedRows plan{ids, rows, top_k, tok, dst, start, groups};
    auto s = static_cast<cudaStream_t>(stream);
    // native_expert_scratch_bytes specifies three 256-byte-aligned float
    // arrays followed by the Q8_1 activation. PCIe rows can start after hits.
    const size_t stride = (static_cast<size_t>(rows) * ff + 63) & ~size_t{63};
    auto* gate = static_cast<float*>(scratch);
    auto* up = gate + stride;
    auto* act = up + stride;
    phase(3); // gate and up only
    if (cudaGetLastError() != cudaSuccess ||
        bank.apply_moe(layer, LoraTarget::MoeGateExps, plan, x, width, gate, ff, s) != cudaSuccess ||
        bank.apply_moe(layer, LoraTarget::MoeUpExps, plan, x, width, up, ff, s) != cudaSuccess ||
        routed_activation(gate, up, act, act + stride, start, groups, rows, ff, s) != cudaSuccess) return false;
    phase(2); // down only
    return cudaGetLastError() == cudaSuccess &&
           bank.apply_moe(layer, LoraTarget::MoeDownExps, plan, act, ff, out, width, s) == cudaSuccess;
}

} // namespace tundra::gpu_plugins
#endif
