// SPDX-License-Identifier: MIT
#pragma once

#include "tundra/core/cli_parser.hpp"
#include "tundra/core/model_adapter.hpp"
#include "../../../q4lite/q4_modular_hooks.hpp"

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tundra::plugins { class ISpecDrafterPlugin; }
namespace tundra::adapters {
class Qwen4GpuRank;

enum class Qwen4Shape { Lite, FlashNext };
enum class GdnOrder { Tiled, Grouped };

struct Qwen4Range {
    int first, count;
    bool contains(int i) const { return first <= i && i < first + count; }
};

// Units are elements, not bytes. GDN state is [128, V, 128], not [V, 128, 128].
// One row slice repeats 128 times at state_stride. The conv history is [C, 3].
struct Qwen4GdnSlice {
    Qwen4Range values, value_rows, state_row, conv_history;
};

struct Qwen4ShardPlan {
    int layers, experts, top_k, hidden, tp, ep;
    Qwen4Range query, kv, index_query, keys, q_history, k_history, expert_range, ffn;
    int state_stride, kv_replicas;
    std::vector<Qwen4GdnSlice> gdn;
    bool full_attention(int layer) const;
    int state_ordinal(int layer) const;
    int expert_owner(int expert) const;
};

Qwen4ShardPlan qwen4_tp_shard_plan(Qwen4Shape shape, int tp, int ep, int tensor_rank,
                                   int expert_rank, GdnOrder order = GdnOrder::Tiled);

struct Qwen4Plan {
    Qwen4Shape shape;
    core::ExecutionConfig config;
    std::string draft_vocab;
    std::vector<Qwen4ShardPlan> shards;
    strata::q4lite::LayerHooks layer_hooks{};
    plugins::ISpecDrafterPlugin* drafter = nullptr;
    std::vector<std::shared_ptr<Qwen4GpuRank>> ranks{};
    std::shared_ptr<plugins::HookChain> owned_hooks{};
};

// The host already knows its pack, PLE, context and cache policy. Keep those
// arguments verbatim. Model selection must not depend on the server's family tag.
Qwen4Plan qwen4_plan(const core::ExecutionConfig&);
std::vector<std::string> qwen4_native_args(const Qwen4Plan&, std::vector<std::string> args);
bool qwen4_translate_entry_args(std::span<const std::string_view> raw_args,
                                const core::EnvLookup& env,
                                std::vector<std::string>& out_args,
                                std::vector<std::string>& errors);

class Qwen4Adapter final : public core::IModelAdapter {
public:
    // In-process hosts supply an opener for their live CUDA graphs and streams.
    // Retain the plan with the session until after its graphs are destroyed.
    // The standard single-GPU path uses the engine's persistent GEN protocol.
    using Open = std::unique_ptr<core::IModelSession> (*)(const core::RuntimeContext&, Qwen4Plan);
    Qwen4Adapter() = default;
    explicit Qwen4Adapter(Open open) : open_(open) {}
    Qwen4Adapter(std::string executable, std::vector<std::string> native_args);
    core::ModelCapabilities capabilities() const noexcept override;
    bool probe_gguf(std::string_view arch, std::string_view path) const override;
    std::unique_ptr<core::IModelSession> create_session(const core::RuntimeContext&) override;

private:
    Open open_ = nullptr;
    std::string executable_;
    std::vector<std::string> args_;
};

} // namespace tundra::adapters
