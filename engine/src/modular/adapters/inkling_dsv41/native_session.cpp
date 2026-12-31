// SPDX-License-Identifier: MIT
#include "native_session.hpp"
#include "tundra/core/capabilities.hpp"
#include "tundra/plugins/hook_chain.hpp"
#include <array>
#include <filesystem>
#ifdef TUNDRA_MODEL_PARALLEL
#include "tundra/parallel/parallel_engine.hpp"
#endif
#ifdef TUNDRA_MODEL_EXPERTS
#include "tundra/experts/tiered_expert_store.hpp"
#endif
#ifdef TUNDRA_MODEL_GPU_PLUGINS
#include "tundra/gpu_plugins/expert_predictor_gpu.hpp"
#ifdef TUNDRA_INKLING_CUDA
#include "strata/kernels/control_bank.hpp"
#endif
#endif

namespace tundra::adapters::detail {
namespace fs = std::filesystem;
using namespace plugins;

ExecutionConfig prepare(const RuntimeContext& ctx, ModelCapabilities model) {
    if (!ctx.config || ctx.config->model_path.empty()) throw std::invalid_argument("model path required");
    auto c = *ctx.config;
    const auto degree = [](int n){ return n == 1 || n == 2 || n == 4; };
    if (!degree(c.tp_degree) || !degree(c.ep_degree)) throw std::invalid_argument("invalid TP/EP degree");
    const auto mode = derive_parallel_mode(c.tp_degree, c.ep_degree);
    if (c.parallel_mode != ParallelMode::Single && c.parallel_mode != mode)
        throw std::invalid_argument("parallel mode and degrees disagree");
    c.parallel_mode = mode;
    if (auto errors = capability_errors(c, model); !errors.empty()) throw std::invalid_argument(errors.front());
    if (model.family_id == "inkling" && c.ep_degree > 2)
        throw std::invalid_argument("Inkling supports at most --ep 2");
    if (c.cpu_lane_threads < 0 || c.specdec_max_draft < 0 || c.specdec_max_draft > 15)
        throw std::invalid_argument("invalid CPU lane or draft budget");
    if (!c.router_plugin_spec.empty() || !c.looped_adapter_path.empty())
        throw std::invalid_argument("the target has a fixed native router and depth schedule");
    if (!c.lora_adapters.empty()) {
        if (model.family_id != "dsv41")
            throw std::invalid_argument("--lora is not supported on " + std::string(model.family_id));
        for (const auto& l : c.lora_adapters) {
            if (l.path.empty() || !std::isfinite(l.scale))
                throw std::invalid_argument("dsv41 --lora requires a file path and finite scale");
        }
    }
#ifdef TUNDRA_MODEL_PARALLEL
    {
        const parallel::Topology requested(c);
        const auto& t = ctx.parallel ? ctx.parallel->topology() : requested;
        if (t.tp_group().size != c.tp_degree || t.ep_group().size != c.ep_degree)
            throw std::invalid_argument("parallel degrees disagree with the active engine");
        std::vector<int> ids;
        for (int r = 0; r < t.size(); ++r) ids.push_back(t.device(r));
        if (!c.device_ids.empty() && c.device_ids != ids) throw std::invalid_argument("device order mismatch");
        c.device_ids = std::move(ids);
    }
#else
    if (ctx.parallel || c.parallel_mode != ParallelMode::Single) throw std::invalid_argument("parallel engine not built");
#endif
    if (c.device_ids.empty()) c.device_ids.push_back(0);
    if (c.device_ids.front() < 0 || (c.parallel_mode == ParallelMode::Single && c.device_ids.size() != 1))
        throw std::invalid_argument("invalid device list");
    if (!c.defaults.vision) c.vision_path.clear();
    else if (c.vision_path.empty()) c.vision_path = discover_vision_companion(c.model_path);
    const bool ink = model.family_id == "inkling";
    if (c.specdec_kind != SpecDecKind::Off && c.specdec_kind != SpecDecKind::Auto &&
        c.specdec_kind != model.native_specdec) throw std::invalid_argument("incompatible drafter");
    if (c.specdec_kind == SpecDecKind::Off) c.drafter_path.clear();
    else {
        // Give a named companion precedence over any discovery. Never treat
        // a different model's generic dflash or DSpark file as DFly2.
        if (c.drafter_path.empty()) {
            const fs::path base(c.model_path);
            const fs::path dir = fs::is_directory(base) ? base : base.parent_path();
            const auto file = dir / (ink ? "dspark-Inkling-2-Mini-Q8_0.gguf" : "ds-v4.1-flash-dfly2-b6-mxfp4-q8.gguf");
            if (fs::is_regular_file(file)) c.drafter_path = file.string();
        }
        if (!ink && c.drafter_path.empty() && !(ctx.hooks && ctx.hooks->has_drafter())) {
            if (c.specdec_kind == SpecDecKind::DFly)
                throw std::invalid_argument("DFly needs a matching B6 drafter");
            c.specdec_kind = SpecDecKind::Off;
        } else c.specdec_kind = resolve_specdec(c.specdec_kind, model);
    }
    return c;
}

struct SessionHooks::Impl {
    HookChain* chain = nullptr;
    experts::TieredExpertStore* store = nullptr;
    ISpecDrafterPlugin* drafter = nullptr;
    std::unique_ptr<IPlugin> owned;
    std::array<DraftNode, 7> nodes{};
    DraftTree tree{nodes.data(), 7, 0};
    int budget = 5;
    bool active = false;
#ifdef TUNDRA_MODEL_GPU_PLUGINS
    std::unique_ptr<gpu_plugins::ExpertPredictorGPU> predictor;
    std::unique_ptr<gpu_plugins::ControlBankGPU> controls;
    int first = 0, last = -1;
    bool by_visit = false;
#endif
};

SessionHooks::SessionHooks(const RuntimeContext& ctx, const ExecutionConfig& c, ModelCapabilities caps,
                           bool native_bank) : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    p.chain = ctx.hooks;
    p.store = ctx.expert_store;
    const auto mask = HookChain::mask_of(p.chain);
    p.active = mask & (kHookControlVector | kHookPredictor);
    const bool ink = caps.family_id == "inkling";
    const ModelGeometry shape = ink ? ModelGeometry{"inkling2", 24, 2304, 128, 8, 200058}
                                    : ModelGeometry{"deepseek41", 40, 5120, 384, 6, 0};
    const bool predict = !c.expert_predictor_path.empty() && !(mask & kHookPredictor);
    const bool steer = !native_bank && !c.control_vectors.empty() && !(mask & kHookControlVector);
    if (predict && !p.store) throw std::invalid_argument("predictor requires a tiered expert store");
    if (predict || steer) {
#ifdef TUNDRA_MODEL_GPU_PLUGINS
        if (c.device_ids.size() != 1) throw std::invalid_argument("multi-device hooks must be attached per rank");
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess) throw std::runtime_error("cannot query CUDA device");
        struct Restore { int device; ~Restore() { cudaSetDevice(device); } } restore{previous};
        if (cudaSetDevice(c.device_ids.front()) != cudaSuccess) throw std::runtime_error("cannot select CUDA device");
        if (predict) p.predictor = std::make_unique<gpu_plugins::ExpertPredictorGPU>(c.expert_predictor_path,
            gpu_plugins::PredictorShape{shape.layer_count, shape.hidden_dim, shape.expert_count, shape.expert_used_count}, *p.store);
#ifdef TUNDRA_INKLING_CUDA
        if (ink && steer && c.control_vectors.size() == 1 &&
            strata::GgufFile(c.control_vectors.front().path).find("directions")) {
            // The official bank is applied after the MoE residual. Visits of
            // a repeated block have different bases; layer limits are physical.
            const auto& v = c.control_vectors.front();
            constexpr int visits = 48;
            const auto native = strata::kernels::ControlBank::load(v.path, shape.hidden_dim, shape.layer_count, visits);
            if (native.scope != strata::kernels::BankScope::visit ||
                native.site != strata::kernels::BankSite::stream_moe)
                throw std::invalid_argument("scaled Inkling banks require visit/stream_moe directions");
            p.first = v.layer_begin;
            p.last = v.layer_end < 0 ? shape.layer_count - 1 : v.layer_end;
            if (p.first < 0 || p.first > p.last || p.last >= shape.layer_count)
                throw std::invalid_argument("Inkling control layer must be in 0..23");
            ControlVector cv;
            cv.mode = ControlMode::Ablate;
            cv.hidden_dim = native.dim;
            for (int point = 0; point < visits; ++point) {
                for (int j = 0; j < native.k; ++j) {
                    auto row = native.directions.begin() + (point * native.k + j) * native.dim;
                    if (std::all_of(row, row + native.dim, [](float x){ return x == 0; })) continue;
                    cv.layers.push_back(point);
                    cv.rows.insert(cv.rows.end(), row, row + native.dim);
                }
            }
            ControlBank bank(visits, native.dim);
            std::string error;
            if (!bank.add(std::move(cv), native.scale * v.scale, 0, -1, &error)) throw std::invalid_argument(error);
            p.controls = std::make_unique<gpu_plugins::ControlBankGPU>(bank);
            p.by_visit = true;
        }
#endif
        if (steer && !p.controls) p.controls = std::make_unique<gpu_plugins::ControlBankGPU>(
            c.control_vectors, shape.layer_count, shape.hidden_dim);
        p.active = true;
#else
        throw std::invalid_argument("attach GPU plugins or build tundra_gpu_plugins");
#endif
    }
    if ((!ink && c.specdec_kind == SpecDecKind::DFly) ||
        (ink && c.specdec_kind == SpecDecKind::DSpark && (mask & kHookSpecDrafter))) {
        if (mask & kHookSpecDrafter) p.drafter = p.chain->drafter();
        else {
            ModuleManifest m;
            auto status = inspect_gguf_file(c.drafter_path, m);
            if (!status) throw std::invalid_argument(status.message);
            if (m.architecture != "deepseek_v41_dfly_b6") throw std::invalid_argument("expected DeepSeek DFly2 B6");
            PluginCreateInfo info{PluginKind::SpecDrafter, "dfly", c.drafter_path, {}, &m, &shape};
            info.drafter = DrafterKind::DFly;
            info.device_ids = c.device_ids.data();
            info.device_count = int(c.device_ids.size());
            std::string error;
            p.owned = PluginRegistry::global().create(info, &error);
            p.drafter = dynamic_cast<ISpecDrafterPlugin*>(p.owned.get());
            if (!p.drafter) throw std::runtime_error("DFly2 B6 backend unavailable: " + error);
        }
        const auto traits = p.drafter->traits();
        p.budget = ink ? 7 : 5;
        if (traits.kind != (ink ? DrafterKind::DSpark : DrafterKind::DFly) ||
            traits.max_nodes < 1 || traits.max_depth < 1 ||
            traits.is_tree || traits.needs_target_hidden)
            throw std::invalid_argument("expected a matching chain drafter with its own target taps");
    }
}

SessionHooks::~SessionHooks() = default;
LayerHooks* SessionHooks::layers() noexcept { return impl_->active ? this : nullptr; }
bool SessionHooks::external_drafter() const { return impl_->drafter != nullptr; }

void SessionHooks::before_route(int layer, int, float* input, int rows, int dim, void* stream) {
    auto& p = *impl_;
    if (p.chain && p.chain->predictor_wants(layer)) {
        auto r = p.chain->layer_lookahead(layer, input, rows, stream);
#ifdef TUNDRA_MODEL_EXPERTS
        if (p.store && !p.chain->prefetch_sink() && !r.prefetch_submitted && r.count > 0 && r.expert_ids)
            p.store->prefetch_async(r.target_layer, r.expert_ids, r.count, static_cast<cudaStream_t>(stream));
#else
        (void)r;
#endif
    }
#ifdef TUNDRA_MODEL_GPU_PLUGINS
    if (p.predictor && rows > 0) p.predictor->predict(layer, input + std::size_t(rows - 1) * dim,
        gpu_plugins::HiddenType::FP32, static_cast<cudaStream_t>(stream));
#else
    (void)dim;
#endif
}

void SessionHooks::after_layer(int layer, int visit, float* residual, int rows, int dim, void* stream) {
    auto& p = *impl_;
    if (p.chain) p.chain->layer_residual(layer, residual, rows, dim, kHiddenF32, stream);
#ifdef TUNDRA_MODEL_GPU_PLUGINS
    if (p.by_visit) {
        if (layer < p.first || layer > p.last) return;
        layer = visit;
    }
    if (p.controls && p.controls->covers(layer) && p.controls->apply(layer, residual,
        gpu_plugins::HiddenType::FP32, rows, dim, static_cast<cudaStream_t>(stream)) != cudaSuccess)
        throw std::runtime_error("control vector launch failed");
#endif
}

std::vector<int> SessionHooks::draft(std::span<const int32_t> ids, int vocab, int limit) {
    auto& p = *impl_;
    auto t = p.drafter->traits();
    limit = std::min({limit, p.budget, t.max_nodes, t.max_depth});
    DraftRequest request{ids.data(), ids.size(), nullptr, 0, kHiddenF32, limit, limit, nullptr};
    p.tree = {p.nodes.data(), limit, 0};
    int n = p.drafter->propose_tree(request, &p.tree);
    if (n < 0 || n > limit || p.tree.nodes != p.nodes.data() || p.tree.count != n ||
        (n && !validate_draft_tree(p.tree, vocab))) throw std::runtime_error("malformed draft chain");
    std::vector<int> drafts;
    for (int i = 0; i < n; ++i) {
        if (p.nodes[i].parent != i - 1) throw std::runtime_error("draft chain branched");
        drafts.push_back(p.nodes[i].token);
    }
    return drafts;
}
void SessionHooks::commit(int count, int next) {
    constexpr int indices[]{0, 1, 2, 3, 4, 5, 6};
    impl_->drafter->commit_accepted(impl_->tree, indices, count, next);
}
void SessionHooks::reset(std::size_t keep) {
    auto& p = *impl_;
    if (p.drafter) p.drafter->on_reset(keep);
    if (!p.chain) return;
    if (p.chain->predictor()) p.chain->predictor()->on_reset(keep);
    for (int i = 0; i < p.chain->control_vector_count(); ++i) p.chain->control_vector(i)->on_reset(keep);
}
} // namespace tundra::adapters::detail
