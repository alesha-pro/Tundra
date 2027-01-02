// SPDX-License-Identifier: MIT
#pragma once
// Pure-host / CUDA-compatible runner policy helpers for Muse-Glimmer SM86.
// Shared directly between runner/glimmer_runner.cu and host/GPU regression tests
// so every validation, dispatch, and SWA snapshot/restore test exercises the
// exact production logic.

#include "kv_policy.hpp"
#if defined(__CUDACC__) || __has_include(<cuda_runtime.h>)
#define GLIMMER_RUNNER_POLICY_HAS_CUDA 1
#include "glimmer/draft/dflash_engine.hpp"
#include "glimmer/target/target_engine.hpp"
#endif
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmer {

// Strict 0/1 parser for boolean environment flags (never throws, rejects empty or non-binary values).
inline bool parse_strict_bool_env_value(const char* name, const char* raw, bool default_val,
                                        bool& out, std::string& err) {
    if (raw == nullptr) {
        out = default_val;
        return true;
    }
    const std::string s(raw);
    if (s == "0") {
        out = false;
        return true;
    }
    if (s == "1") {
        out = true;
        return true;
    }
    err = std::string(name ? name : "ENV") + " expects 0 or 1, got '" + s + "'";
    return false;
}

inline bool can_use_gpu_filtered_sampling_flag(int devices, int top_k, bool gpu_filtered_enabled,
                                               int max_dist_top_k) noexcept {
    if (!gpu_filtered_enabled) return false;
    if (devices <= 1) return true;
    return top_k > 0 && top_k <= max_dist_top_k;
}

// Resolve effective native SPMD wire format and reject invalid or conflicting combinations
// before constructing spmd::Group or logging the active Case.
inline bool resolve_effective_mgpu_wire(bool spmd_mode, bool has_cli_mgpu_wire,
                                        const std::string& cli_wire,
                                        const char* env_tundra_mgpu_fp32,
                                        std::string& out_wire, std::string& err) {
    if (has_cli_mgpu_wire && !spmd_mode) {
        err = "--mgpu-wire requires --mgpu (auto, tp2, or tp2pp2)";
        return false;
    }
    bool force_fp32 = false;
    if (!parse_strict_bool_env_value("TUNDRA_MGPU_FP32", env_tundra_mgpu_fp32, false, force_fp32, err)) {
        return false;
    }
    if (!spmd_mode) {
        out_wire = cli_wire.empty() ? "fp32" : cli_wire;
        return true;
    }
    const std::string chosen = has_cli_mgpu_wire ? cli_wire : (force_fp32 ? "fp32" : "fp32");
    if (chosen != "fp32" && chosen != "bf16") {
        err = "--mgpu-wire expects fp32 or bf16, got '" + chosen + "'";
        return false;
    }
    if (force_fp32 && chosen == "bf16") {
        err = "conflicting wire settings: --mgpu-wire bf16 conflicts with TUNDRA_MGPU_FP32=1";
        return false;
    }
    out_wire = force_fp32 ? "fp32" : chosen;
    return true;
}

// Validate a PLAN case wire against explicit CLI --mgpu-wire and TUNDRA_MGPU_FP32 when running native SPMD.
inline bool resolve_plan_case_wire(bool spmd_mode, const std::string& case_wire,
                                   const char* env_tundra_mgpu_fp32,
                                   std::string& out_wire, std::string& err,
                                   bool has_cli_mgpu_wire = false,
                                   const std::string& cli_wire = {}) {
    if (case_wire != "fp32" && case_wire != "bf16") {
        err = "invalid wire '" + case_wire + "' (expected fp32 or bf16)";
        return false;
    }
    if (has_cli_mgpu_wire) {
        if (!spmd_mode) {
            err = "--mgpu-wire requires --mgpu (auto, tp2, or tp2pp2)";
            return false;
        }
        if (cli_wire != "fp32" && cli_wire != "bf16") {
            err = "--mgpu-wire expects fp32 or bf16, got '" + cli_wire + "'";
            return false;
        }
        if (cli_wire != case_wire) {
            err = "conflicting wire settings: --mgpu-wire " + cli_wire +
                  " conflicts with plan case wire " + case_wire;
            return false;
        }
    }
    bool force_fp32 = false;
    if (!parse_strict_bool_env_value("TUNDRA_MGPU_FP32", env_tundra_mgpu_fp32, false, force_fp32, err)) {
        return false;
    }
    if (spmd_mode && force_fp32 && case_wire == "bf16") {
        err = "conflicting wire settings: plan case wire bf16 conflicts with TUNDRA_MGPU_FP32=1";
        return false;
    }
    out_wire = case_wire;
    return true;
}

// P0-3: Packed INT4 on 2-stage native TP2xPP2 leaves Stage 0's quantized activations (w.z)
// at the stage cut boundary while boundary return only transfers BF16 w.x + taps.
inline bool validate_spmd_weight_compatibility(bool spmd_mode, int nr, bool has_gguf_tiles,
                                               std::string& err) {
    if (spmd_mode && nr == 4 && !has_gguf_tiles) {
        err = "packed INT4 TP2xPP2 is not supported with quantized LM head "
              "(Stage 0 would read stale boundary activations); use --gguf weights or --mgpu tp2";
        return false;
    }
    return true;
}

// P0-4: Exact concat buffer width (in BF16 elements per batch row) for Rank::Rank(),
// accounting for GLIMMER_SIM_TP O/down partial-slice copies when draft is absent.
inline size_t rank_concat_row_elems(bool tiles, bool has_draft, int ff, int q, int kv,
                                    int sim, int sim_attn, int H_dim = 6656, int I_dim = 19968) noexcept {
    size_t cols = tiles
        ? (has_draft ? size_t(5 * H_dim) : size_t(1))
        : static_cast<size_t>(std::max({ff * 2, q * 2 + kv * 2, 5 * H_dim}));
    if (sim > 1) {
        const int sa = (sim_attn > 0) ? sim_attn : sim;
        const size_t sim_cols = static_cast<size_t>(std::max(4096 / sa, I_dim / sim));
        if (sim_cols > cols) cols = sim_cols;
    }
    return cols;
}

inline bool validate_sim_tp_mode(int sim, int sim_attn, int n, bool fast_prefill, std::string& err) {
    if (!sim) return true;
    if (!(n == 1 && (sim == 2 || sim == 4) && (sim_attn == 2 || sim_attn == sim))) {
        err = "invalid simulated topology";
        return false;
    }
    if (fast_prefill) {
        err = "GLIMMER_SIM_TP is not supported with --fast-prefill wide mode";
        return false;
    }
    return true;
}

// P0-2: Pure-CPU per-case device list resolver for PLAN mode (both native --mgpu and legacy).
// Guarantees every case resolves an explicit device list of length == case topology rank count,
// handles primary != 0 and mixed {2, 4} / {4, 2} plans cleanly, and never allows Mesh to be
// constructed with ids.size() != n.
inline bool resolve_plan_case_devices(
    const std::vector<int>& case_topos,
    bool spmd_mode,
    bool defer_auto_mgpu,
    bool has_explicit_device_count,
    int explicit_devices,
    const std::vector<int>& explicit_gpu_ids,
    bool has_primary,
    int primary_first,
    int visible_gpus,
    std::vector<std::vector<int>>& out_case_devices,
    std::string& err) {
    out_case_devices.clear();
    out_case_devices.reserve(case_topos.size());

    if (visible_gpus <= 0) {
        err = "no CUDA devices available";
        return false;
    }
    if (has_primary && (primary_first < 0 || primary_first >= visible_gpus)) {
        err = "invalid primary CUDA device";
        return false;
    }

    // Build ordered candidate pool strictly from explicit_gpu_ids if provided,
    // otherwise rotated starting at primary_first (or 0).
    std::vector<int> pool;
    if (!explicit_gpu_ids.empty()) {
        for (int id : explicit_gpu_ids) {
            if (id < 0 || id >= visible_gpus) {
                err = "--gpu-ids device index out of range";
                return false;
            }
        }
        pool = explicit_gpu_ids;
    } else {
        const int base = has_primary ? primary_first : 0;
        pool.reserve(static_cast<size_t>(visible_gpus));
        for (int j = 0; j < visible_gpus; ++j) {
            pool.push_back((base + j) % visible_gpus);
        }
    }

    for (size_t idx = 0; idx < case_topos.size(); ++idx) {
        const int raw_topo = case_topos[idx];
        const int topo_n = has_explicit_device_count ? explicit_devices : raw_topo;
        if (spmd_mode && topo_n != 2 && topo_n != 4) {
            err = "--mgpu plan case requires topology 2 or 4, got " + std::to_string(topo_n);
            return false;
        }
        if (topo_n < 1 || topo_n > 4) {
            err = "invalid case topology " + std::to_string(topo_n);
            return false;
        }
        if (topo_n > static_cast<int>(pool.size())) {
            err = "too few available GPUs for case topology " + std::to_string(topo_n);
            return false;
        }
        if (!explicit_gpu_ids.empty() && !defer_auto_mgpu &&
            static_cast<int>(explicit_gpu_ids.size()) != topo_n) {
            err = "--gpu-ids count disagrees with case topology";
            return false;
        }
        if (spmd_mode || has_primary || !explicit_gpu_ids.empty()) {
            out_case_devices.emplace_back(pool.begin(), pool.begin() + topo_n);
        } else {
            std::vector<int> def_ids;
            def_ids.reserve(static_cast<size_t>(topo_n));
            for (int j = 0; j < topo_n; ++j) def_ids.push_back(j);
            out_case_devices.push_back(std::move(def_ids));
        }
    }
    return true;
}

#if defined(GLIMMER_RUNNER_POLICY_HAS_CUDA)
// P1-8 (Production dispatch #1): Exact Rank::sum_norm decision logic shared with regression tests.
enum class SumNormAction : int {
    FallbackNorm = 0,
    GgufNativeNorm = 1,
    GgufFastPrefillNorm = 2,
    LegacyFusedCommSumNorm = 3,
};

struct SumNormDispatchInput {
    target::Op op = target::Op::o;
    int m = 1;
    int n = 1;
    int na = 1;
    bool use_gathered_tp = false;
    bool head_ggml = false;
    bool sim = false;
    bool has_quant_a = false;
    bool has_quant_amax = false;
    bool has_directions = false;
    bool has_add_directions = false;
    bool has_residual_hook = false;
    bool has_frost_ffn = false;
    bool has_native_gguf = false;
    bool has_fast_prefill = false;
    bool final_norm = false;
    bool fused_comm_enabled = false; // m==16 && fuse_sum && wire==BF16
};

inline SumNormAction select_sum_norm_action(const SumNormDispatchInput& in) noexcept {
    if ((in.n == 1 || in.use_gathered_tp) && in.head_ggml && !in.sim &&
        !in.has_quant_a && !in.has_quant_amax &&
        !in.has_directions && !in.has_add_directions && !in.has_residual_hook) {
        if (in.op == target::Op::o && in.has_frost_ffn) {
            return SumNormAction::FallbackNorm;
        }
        if ((in.m == 1 || in.m == 16) && in.has_native_gguf) {
            return SumNormAction::GgufNativeNorm;
        }
        if (in.has_fast_prefill && in.m > 16 && !in.final_norm) {
            return SumNormAction::GgufFastPrefillNorm;
        }
    }
    if (in.use_gathered_tp) return SumNormAction::FallbackNorm;
    if (!in.fused_comm_enabled || (in.op == target::Op::o && in.na == 1)) {
        return SumNormAction::FallbackNorm;
    }
    return SumNormAction::LegacyFusedCommSumNorm;
}

// P1-8 (Production dispatch #2): Exact SWA + draft KV snapshot/restore helper shared directly
// by Rank::transfer() and regression tests (verifies owned_kv_groups(cfg.heads) on TP4 heads=8
// and TP3 heads=0 across all local SWA layers).
template <class CopyFn>
inline void transfer_swa_history_impl(
    int cfg_heads,
    int first_layer,
    int end_layer,
    bool split8,
    void* const* keys,
    void* const* values,
    draft::Cache* cache,
    std::vector<std::unique_ptr<char[]>>& history,
    int from,
    int to,
    bool restore,
    CopyFn&& memcpy_fn) {
    const int groups = owned_kv_groups(cfg_heads);
    const int unit = split8 ? 32 : 1;
    const int ring = split8 ? (target::ring8 / 32) : target::ring;
    int swa_layers = 0;
    for (int i = first_layer; i < end_layer; ++i) {
        if (i % 4 != 3) ++swa_layers;
    }
    const int bytes = groups * (split8 ? int(sizeof(target::KVBlock)) : 256);
    const int arrays = groups > 0 ? (split8 ? swa_layers : 2 * swa_layers) : 0;
    constexpr int draft_bytes = draft::K * int(sizeof(draft::B));
    while (from < to) {
        const int page = from / draft::W;
        const int off = from % draft::W;
        const int count = std::min(to - from, draft::W - off);
        if (int(history.size()) <= page) {
            if (restore || page != int(history.size())) {
                throw std::runtime_error("missing prompt page");
            }
            history.emplace_back(new char[size_t(draft::W) * (size_t(arrays) * size_t(bytes / unit) + 10u * size_t(draft_bytes))]);
        }
        char* base = history[static_cast<size_t>(page)].get();
        auto copy_ring = [&](void* device_buf, int ring_len, int elem_bytes, int elem_unit) {
            const int end = (from + count + elem_unit - 1) / elem_unit;
            for (int i = from / elem_unit, n = 0; i < end; i += n) {
                n = std::min(end - i, ring_len - i % ring_len);
                char* gpu = static_cast<char*>(device_buf) + size_t(i % ring_len) * size_t(elem_bytes);
                char* cpu = base + size_t(i % (draft::W / elem_unit)) * size_t(elem_bytes);
                if (restore) memcpy_fn(gpu, cpu, size_t(n) * size_t(elem_bytes), true);
                else memcpy_fn(cpu, gpu, size_t(n) * size_t(elem_bytes), false);
            }
            base += size_t(draft::W / elem_unit) * size_t(elem_bytes);
        };
        if (groups > 0) {
            for (int i = first_layer; i < end_layer; ++i) {
                if (i % 4 != 3) {
                    copy_ring(keys[i], ring, bytes, unit);
                    if (!split8) copy_ring(values[i], ring, bytes, unit);
                }
            }
        }
        if (cache) {
            for (int i = 0; i < 5; ++i) {
                copy_ring(cache[i].key, draft::W, draft_bytes, 1);
                copy_ring(cache[i].value, draft::W, draft_bytes, 1);
            }
        }
        from += count;
    }
}
#endif // GLIMMER_RUNNER_POLICY_HAS_CUDA

} // namespace glimmer
