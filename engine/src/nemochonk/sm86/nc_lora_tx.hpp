// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

template <typename StreamT>
struct NcLoraSyncTarget {
    int dev_id = -1;
    StreamT stream{};
    bool is_peer = false;
};

// Compare runtime scale vectors (treating -0.0f and +0.0f as equivalent).
inline bool nc_lora_scales_equal(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

// Host-testable 4-phase atomic transaction for TP multi-rank dynamic LoRA scale updates:
//   Phase 1: Preflight validate scales on every rank (zero mutation).
//   No-op:   Preserve cached CUDA graphs when scales and published keys are already current.
//   Phase 2: Checked device selection and stream synchronization across all ranks/devices (zero mutation).
//   Phase 3: Checked invalidation/destruction of ALL usable rank graph handles BEFORE bank mutation
//            or key publication. On any device-select or destroy failure, continue cleaning remaining
//            usable handles, leave failed handles non-null, keep bank scales and published keys intact,
//            and return false so a retry still sees scales_differ and cleans up every survivor.
//   Phase 4: Commit GPU+CPU LoRA bank scales and publish rank + group active_lora_key digests.
template <typename RankList, typename GroupOps, typename CudaOps>
inline bool nc_apply_tp_lora_scales_tx(RankList& ranks,
                                       GroupOps&& group_ops,
                                       CudaOps&& cuda_ops,
                                       const std::vector<float>& scales,
                                       std::string& err) {
    // Phase 1: preflight all ranks before mutating any state.
    bool needs_change = (group_ops.root_active_key() != group_ops.compute_group_digest());
    for (auto& rk : ranks) {
        if (!rk.present()) continue;
        if (!rk.validate_scales(scales, err)) return false;
        if (rk.scales_or_key_differ(scales)) needs_change = true;
    }
    if (!needs_change) return true;

    // Phase 2: checked device selection and stream synchronization across all rank devices/peers.
    for (auto& rk : ranks) {
        if (!rk.present()) continue;
        const auto targets = rk.sync_targets();
        for (const auto& t : targets) {
            std::string ce;
            if (!cuda_ops.set_device(t.dev_id, ce)) {
                err = std::string("NcEngine::set_lora_scales: ") +
                      (t.is_peer ? "peer cudaSetDevice failed: " : "cudaSetDevice failed: ") + ce;
                return false;
            }
            if (!cuda_ops.sync_stream(t.stream, ce)) {
                err = std::string("NcEngine::set_lora_scales: ") +
                      (t.is_peer ? "peer cudaStreamSynchronize failed: " : "cudaStreamSynchronize failed: ") + ce;
                return false;
            }
        }
    }

    // Phase 3: invalidate and destroy ALL usable rank graph handles BEFORE mutating banks or publishing keys.
    bool cleanup_ok = true;
    std::string cleanup_err;
    for (auto& rk : ranks) {
        const int dev = rk.graph_dev();
        if (dev < 0) continue;
        auto& execs = rk.graph_execs();
        bool has_any = false;
        for (const auto& ex : execs) {
            if (ex != nullptr) {
                has_any = true;
                break;
            }
        }
        if (!has_any) continue;
        std::string ce;
        if (!cuda_ops.set_device(dev, ce)) {
            if (cleanup_ok) {
                cleanup_ok = false;
                cleanup_err = "NcEngine::set_lora_scales: graph cleanup cudaSetDevice failed: " + ce;
            }
            continue;
        }
        for (auto& ex : execs) {
            if (!ex) continue;
            std::string de;
            if (!cuda_ops.destroy_graph_exec(ex, de)) {
                if (cleanup_ok) {
                    cleanup_ok = false;
                    cleanup_err = "NcEngine::set_lora_scales: graph cleanup cudaGraphExecDestroy failed: " + de;
                }
            } else {
                ex = nullptr;
            }
        }
    }
    if (!cleanup_ok) {
        err = cleanup_err;
        return false;
    }

    // Phase 4: commit all rank GPU/CPU banks and publish rank + group active_lora_key digests.
    for (auto& rk : ranks) {
        if (!rk.present()) continue;
        if (!rk.commit_scales(scales, err)) return false;
    }
    group_ops.publish_group_key(group_ops.compute_group_digest());
    return true;
}

// Host-testable 4-phase atomic transaction for 1x single-engine dynamic LoRA scale updates:
// Invalidates and destroys all step graphs and per-device segment graphs with checked CUDA status
// BEFORE mutating GPU/CPU banks or publishing active_lora_key.
template <typename SingleView, typename CudaOps>
inline bool nc_apply_single_lora_scales_tx(SingleView& single,
                                           CudaOps&& cuda_ops,
                                           const std::vector<float>& scales,
                                           std::string& err) {
    // Phase 1: preflight validation (zero mutation).
    if (!single.validate_scales(scales, err)) return false;
    if (!single.scales_or_key_differ(scales)) return true;

    // Phase 2: checked device selection and stream synchronization across all GPUs + peer.
    const auto targets = single.sync_targets();
    for (const auto& t : targets) {
        std::string ce;
        if (!cuda_ops.set_device(t.dev_id, ce)) {
            err = std::string("NcEngine::set_lora_scales: ") +
                  (t.is_peer ? "peer cudaSetDevice failed: " : "cudaSetDevice failed: ") + ce;
            return false;
        }
        if (!cuda_ops.sync_stream(t.stream, ce)) {
            err = std::string("NcEngine::set_lora_scales: ") +
                  (t.is_peer ? "peer cudaStreamSynchronize failed: " : "cudaStreamSynchronize failed: ") + ce;
            return false;
        }
    }

    // Phase 3: checked graph invalidation (steps + per-GPU segments) BEFORE committing scales or key.
    bool cleanup_ok = true;
    std::string cleanup_err;

    const int step_dev = single.steps_dev();
    const int n_steps = single.step_count();
    auto* steps = single.steps_ptr();
    auto* replays = single.replays_ptr();
    bool has_steps = false;
    for (int i = 0; i < n_steps; ++i) {
        if (steps[i] != nullptr) {
            has_steps = true;
            break;
        }
    }
    if (step_dev >= 0 && has_steps) {
        std::string ce;
        if (!cuda_ops.set_device(step_dev, ce)) {
            cleanup_ok = false;
            cleanup_err = "NcEngine::set_lora_scales: step graph cleanup cudaSetDevice failed: " + ce;
        } else {
            for (int i = 0; i < n_steps; ++i) {
                if (!steps[i]) continue;
                std::string de;
                if (!cuda_ops.destroy_graph_exec(steps[i], de)) {
                    if (cleanup_ok) {
                        cleanup_ok = false;
                        cleanup_err =
                            "NcEngine::set_lora_scales: step graph cleanup cudaGraphExecDestroy failed: " + de;
                    }
                } else {
                    steps[i] = nullptr;
                    replays[i] = 0;
                }
            }
        }
    }

    for (auto& g : single.gpu_states()) {
        bool has_any = false;
        for (const auto& kv : g.segments) {
            if (kv.second != nullptr) {
                has_any = true;
                break;
            }
        }
        if (!has_any) {
            g.segments.clear();
            continue;
        }
        std::string ce;
        if (!cuda_ops.set_device(g.dev_id, ce)) {
            if (cleanup_ok) {
                cleanup_ok = false;
                cleanup_err = "NcEngine::set_lora_scales: segment graph cleanup cudaSetDevice failed: " + ce;
            }
            continue;
        }
        for (auto it = g.segments.begin(); it != g.segments.end();) {
            if (!it->second) {
                it = g.segments.erase(it);
                continue;
            }
            std::string de;
            if (!cuda_ops.destroy_graph_exec(it->second, de)) {
                if (cleanup_ok) {
                    cleanup_ok = false;
                    cleanup_err =
                        "NcEngine::set_lora_scales: segment graph cleanup cudaGraphExecDestroy failed: " + de;
                }
                ++it;
            } else {
                it = g.segments.erase(it);
            }
        }
    }

    if (!cleanup_ok) {
        err = cleanup_err;
        return false;
    }

    // Phase 4: commit GPU/CPU bank scales and publish active_lora_key.
    return single.commit_scales(scales, err);
}

} // namespace strata::nemochonk
