// SPDX-License-Identifier: MIT
#include "glimmer_adapter.hpp"
#include "session.hpp"
#include <cmath>
#include <filesystem>
#include <numeric>
#ifdef SM_GN_CORE
#include "tundra/core/adapter_registry.hpp"
TUNDRA_REGISTER_ADAPTER(glimmer, tundra::adapters::GlimmerAdapter)
TUNDRA_ADAPTER_ANCHOR(glimmer)
#endif
#ifdef SM_GN_PARALLEL
#include "tundra/parallel/parallel_engine.hpp"
#endif
#ifdef SM_GN_GLIMMER
#include "runner/session.hpp"
#endif

namespace tundra::adapters {
namespace fs = std::filesystem;
using Kind = core::SpecDecKind;

AdapterPlan detail::make_plan(const core::RuntimeContext& ctx, core::ModelCapabilities caps) {
    if (!ctx.config) throw std::invalid_argument("missing execution config");
    AdapterPlan out{*ctx.config, {}};
    auto& c = out.config;
    const int tp = c.tp_degree, ep = c.ep_degree;
    auto valid = [](int n){ return n == 1 || n == 2 || n == 4; };
    if (!valid(tp) || !valid(ep)) throw std::invalid_argument("expected 1, 2 or 4 ranks");
    using Mode = core::ParallelMode;
    if (c.parallel_mode == Mode::Single)
        c.parallel_mode = tp > 1 ? (ep > 1 ? Mode::Hybrid : Mode::TP) : ep > 1 ? Mode::EP : Mode::Single;
    if ((c.parallel_mode == Mode::TP && ep != 1) || (c.parallel_mode == Mode::EP && tp != 1))
        throw std::invalid_argument("parallel mode and degrees disagree");
    if (c.parallel_mode == Mode::Hybrid || (tp > 1 && ep > 1))
        throw std::invalid_argument("native runner does not support --parallel hybrid");
    if (!caps.supports_ep && (ep > 1 || c.parallel_mode == Mode::EP))
        throw std::invalid_argument("dense Glimmer does not support --ep");
    if (!caps.is_moe && c.offload_tier != core::OffloadTier::VRAM)
        throw std::invalid_argument("dense Glimmer has no experts to offload");
    if (!c.router_plugin_spec.empty() || !c.looped_adapter_path.empty())
        throw std::invalid_argument("native runner has fixed routing and layer order");
    if (c.specdec_kind != Kind::Auto && c.specdec_kind != Kind::Off && c.specdec_kind != caps.native_specdec)
        throw std::invalid_argument("incompatible speculative decoder");
    if (c.specdec_max_draft < 0 || c.cpu_lane_threads < 0)
        throw std::invalid_argument("negative draft or CPU budget");
    for (const auto& v : c.control_vectors)
        if (v.path.empty() || !std::isfinite(v.scale) || v.layer_begin < 0 ||
            (v.layer_end != -1 && v.layer_end < v.layer_begin))
            throw std::invalid_argument("invalid control vector");
    for (const auto& l : c.lora_adapters)
        if (l.path.empty() || !std::isfinite(l.scale))
            throw std::invalid_argument("invalid LoRA adapter");
#ifdef SM_GN_PARALLEL
    parallel::Topology requested(c);
    const auto& topology = ctx.parallel ? ctx.parallel->topology() : requested;
    const int world = topology.size();
    if ((!c.device_ids.empty() && world != requested.size()) ||
        topology.tp_group().size != tp || topology.ep_group().size != ep)
        throw std::invalid_argument("parallel engine topology mismatch");
    for (int i = 0; i < world; ++i) {
        if (!ctx.config->device_ids.empty() && topology.device(i) != requested.device(i))
            throw std::invalid_argument("parallel engine GPU mismatch");
        if (ctx.config->device_ids.empty()) c.device_ids.push_back(topology.device(i));
    }
#else
    if (ctx.parallel) throw std::runtime_error("build with tundra_parallel");
    int world = std::max(tp, ep);
    if (tp * ep <= 4 && (c.device_ids.empty() || int(c.device_ids.size()) != world)) world = tp * ep;
    if (c.device_ids.empty()) {
        c.device_ids.resize(world);
        std::iota(c.device_ids.begin(), c.device_ids.end(), 0);
    }
    auto devices = c.device_ids;
    std::sort(devices.begin(), devices.end());
    if (int(devices.size()) != world || devices.front() < 0 ||
        std::adjacent_find(devices.begin(), devices.end()) != devices.end())
        throw std::invalid_argument("invalid device list");
#endif
    auto slice = [](int width, int rank, int degree) -> std::pair<int,int> {
#ifdef SM_GN_PARALLEL
        const auto part = parallel::split(width, rank, degree);
        return {int(part.first), int(part.count)};
#else
        return {rank * (width / degree), width / degree};
#endif
    };
    for (int rank = 0; rank < world; ++rank) {
        const int t = rank % tp, e = rank / (world / ep);
        auto [q0, q] = slice(caps.is_moe ? 16 : 32, t, tp);
        auto [f0, f] = caps.is_moe ? slice(4096, t, tp) : slice(19968, rank, world);
        auto [e0, experts] = slice(caps.is_moe ? 512 : 0, e, ep);
        out.ranks.push_back({c.device_ids[rank], q0, q, caps.is_moe ? 0 : t*2/tp,
                             caps.is_moe || tp > 1 ? 1 : 2, f0, f, e0, experts});
    }
    return out;
}

core::ModelCapabilities GlimmerAdapter::capabilities() const noexcept {
    core::ModelCapabilities result{"glimmer"};
    result.is_moe = false;
    result.supports_ep = result.supports_hybrid_parallel = false;
    result.supports_vision = true;
    result.native_specdec = Kind::DFlash2;
    return result;
}

bool GlimmerAdapter::probe_gguf(std::string_view arch, std::string_view path) const {
    if (!arch.empty()) return arch == "muse-glimmer" || arch == "glimmer";
    const auto name = fs::path(path).filename().string();
    return name.starts_with("Muse-Glimmer-") || name.starts_with("muse-glimmer-") ||
           name.starts_with("glimmer-");
}

AdapterPlan GlimmerAdapter::plan(const core::RuntimeContext& ctx) const {
    auto p = detail::make_plan(ctx, capabilities());
    auto& c = p.config;
#ifdef SM_GN_CORE
    if (!c.defaults.vision) c.vision_path.clear();
    else if (c.vision_path.empty() && !c.model_path.empty())
        c.vision_path = core::discover_vision_companion(c.model_path);
#endif
    if (!c.expert_predictor_path.empty() || !c.expert_profile_path.empty())
        throw std::invalid_argument("Glimmer has a dense FFN, not routed experts");
    if (c.tp_degree > 1) {
        for (const auto& l : c.lora_adapters) {
            if (l.scale != 0.0f)
                throw std::invalid_argument("Muse-Glimmer --lora does not support --tp > 1 in Phase 2A");
        }
    }
    if (c.specdec_kind != Kind::Off && detail::hooked_draft(ctx, Kind::DFlash2)) {
        c.specdec_kind = Kind::DFlash2;
        return p;
    }
    if (c.specdec_kind != Kind::Off && c.drafter_path.empty() && !c.model_path.empty()) {
        const fs::path model(c.model_path);
        const auto root = model.has_parent_path() ? model.parent_path() : fs::path(".");
        std::error_code ec;
        if (model.extension() == ".gguf" && fs::is_regular_file(model, ec)) {
            for (const auto& entry : fs::directory_iterator(root)) {
                const auto name = entry.path().filename().string();
                if (!entry.is_regular_file() || !name.starts_with("dflash-Muse-Glimmer-") ||
                    entry.path().extension() != ".gguf") continue;
                if (!c.drafter_path.empty()) {
                    c.drafter_path.clear(); // ambiguous: require an explicit path
                    break;
                }
                c.drafter_path = entry.path().string();
            }
        }
        if (model.filename() == "packed-int4" && fs::is_directory(root/"packed-int4-assistant", ec))
            c.drafter_path = (root/"packed-int4-assistant").string();
    }
    if (c.specdec_kind == Kind::Auto) c.specdec_kind = c.drafter_path.empty() ? Kind::Off : Kind::DFlash2;
    if (c.specdec_kind == Kind::Off) c.drafter_path.clear();
    if (c.specdec_kind == Kind::DFlash2 && c.drafter_path.empty())
        throw std::invalid_argument("DFlash-2 needs a matching draft");
    return p;
}

#ifdef SM_GN_GLIMMER
namespace {
class GlimmerSession final : public detail::Session {
    bool cache_;
    detail::Residual steering_;
    std::unique_ptr<glimmer::TokenStream> engine_;
    static bool residual(void* user, int layer, void* hidden, int rows, void* stream) {
        return static_cast<detail::Residual*>(user)->apply(layer, hidden, rows, stream);
    }
public:
    GlimmerSession(const AdapterPlan& plan, const core::RuntimeContext& ctx)
        : Session(202048, (plan.config.max_context > 0 ? plan.config.max_context : 262144) - 17),
          cache_(plan.config.defaults.prompt_cache),
          steering_(ctx.hooks, plan.config, 52, 6656) {
        const auto& c = plan.config;
        const int cap = c.max_context > 0 ? c.max_context : 262144;
        if (cap < 32 || cap > 262144) throw std::invalid_argument("Glimmer context must be in 32..262144");
        const bool external = bind(ctx, c);
        glimmer::Control control;
        if (!steering_.active() && !c.control_vectors.empty()) {
            const auto& v = c.control_vectors.front();
            if (c.control_vectors.size() != 1) throw std::invalid_argument("control bank not available");
            control.load(v.path, std::to_string(v.scale), std::to_string(std::max(1, v.layer_begin)) +
                         ":" + std::to_string(v.layer_end < 0 ? 51 : v.layer_end));
        }
        std::vector<core::LoraArgSpec> lora_specs;
        lora_specs.reserve(c.lora_adapters.size());
        for (const auto& l : c.lora_adapters) {
            lora_specs.push_back({l.path, l.scale, l.scale_explicit});
        }
        engine_ = glimmer::open_stream(c.model_path, external ? "" : c.drafter_path, c.device_ids,
            c.tp_degree, control, &steering_, steering_.active() ? residual : nullptr, cap, lora_specs);
    }
    int start(const std::vector<int>& ids) override { return engine_->start(ids, cache_); }
    bool round(std::vector<int>& ids) override { return engine_->next(ids); }
    void clear() override { engine_->clear(); }
};
} // namespace
#endif

std::unique_ptr<core::IModelSession> GlimmerAdapter::create_session(const core::RuntimeContext& ctx) {
    auto p = plan(ctx);
    if (p.config.model_path.empty()) throw std::invalid_argument("missing Glimmer model");
#ifdef SM_GN_GLIMMER
    return std::make_unique<GlimmerSession>(p, ctx);
#else
    throw std::runtime_error("enable STRATA_BUILD_GLIMMER and STRATA_GLIMMER_SM86");
#endif
}
} // namespace tundra::adapters
