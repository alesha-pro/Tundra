// SPDX-License-Identifier: MIT
#include "nano_adapter.hpp"
#include "session.hpp"
#include <filesystem>
#include <cstdio>
#include <map>
#ifdef SM_GN_PARALLEL
#include "tundra/parallel/parallel_engine.hpp"
#endif
#ifdef SM_GN_EXPERTS
#include "tundra/experts/tiered_expert_store.hpp"
#include "nano_planes.hpp"
#endif
#ifdef SM_GN_GPU_PLUGINS
#include "tundra/gpu_plugins/expert_predictor_gpu.hpp"
#endif
#ifdef SM_GN_CORE
#include "tundra/core/adapter_registry.hpp"
TUNDRA_REGISTER_ADAPTER(nano, tundra::adapters::NanoAdapter)
TUNDRA_ADAPTER_ANCHOR(nano)
#endif
#ifdef SM_GN_NANO
#include "nc_engine.hpp"
#include "src/nemochonk/nc_tekken.hpp"
#endif

namespace tundra::adapters {
namespace fs = std::filesystem;
using Kind = core::SpecDecKind;

core::ModelCapabilities NanoAdapter::capabilities() const noexcept {
    core::ModelCapabilities result{"nano"};
    result.supports_hybrid_parallel = false;
    result.supports_vision = true;
    result.native_specdec = Kind::MTP;
    return result;
}

bool NanoAdapter::probe_gguf(std::string_view arch, std::string_view path) const {
    const auto name = fs::path(path).filename().string();
    if (name.find("422B") != std::string::npos || name.find("NemoChonk-Flash") != std::string::npos)
        return false;
    if (!arch.empty()) return arch == "nemochonk" || arch == "nano" || arch == "mistral5_nano";
    return name.starts_with("NemoChonk-Nano-") || name.starts_with("mistral-5-nano") ||
           (fs::is_regular_file(fs::path(path)/"params.json") &&
            fs::is_regular_file(fs::path(path)/"tekken.json")) ||
           (fs::is_regular_file(fs::path(path)/"fitq_manifest.json") &&
            fs::is_regular_file(fs::path(path)/"config.json") &&
            fs::is_regular_file(fs::path(path)/"tekken.json"));
}

AdapterPlan NanoAdapter::plan(const core::RuntimeContext& ctx) const {
    auto p = detail::make_plan(ctx, capabilities());
    auto& c = p.config;
    if (!c.lora_adapters.empty())
        throw std::invalid_argument("NemoChonk-Nano does not support --lora");
    const bool gguf = fs::path(c.model_path).extension() == ".gguf";
    if ((c.specdec_kind == Kind::MTP && gguf) ||
        (c.specdec_kind != Kind::Off && !c.drafter_path.empty()))
        throw std::invalid_argument("Nano MTP uses the embedded safetensors draft");
    if (c.specdec_max_draft > 3 || c.vram_hot_slots > 512 || c.vram_live_ring_slots > 512)
        throw std::invalid_argument("Nano supports MTP depth 1..3 and at most 512 experts per layer");
    if (!c.defaults.vision) c.vision_path.clear();
#ifdef SM_GN_CORE
    else if (gguf && c.vision_path.empty()) c.vision_path = core::discover_vision_companion(c.model_path);
#endif
    // nc_tp_probe and the fused butterfly operate on exactly four ranks.
    // A split of whole blocks is neither tensor nor expert parallelism.
    p.layout = NativeLayout::Split;
    const bool resident = !gguf && c.offload_tier == core::OffloadTier::VRAM &&
        !c.vram_hot_slots && !c.vram_live_ring_slots && c.expert_profile_path.empty() &&
        c.expert_predictor_path.empty() && !ctx.expert_store;
    if (resident && c.tp_degree == 4 && c.ep_degree == 1 && c.vision_path.empty())
        p.layout = NativeLayout::TensorFour;
    if (resident && c.tp_degree == 1 && c.ep_degree == 2)
        p.layout = NativeLayout::PeerExperts;
    if (p.layout == NativeLayout::Split && (c.tp_degree > 1 || c.ep_degree > 1))
        throw std::invalid_argument("Nano parallelism requires resident safetensors with --tp 4 or --ep 2");
    if (c.specdec_kind == Kind::Auto)
        c.specdec_kind = p.layout == NativeLayout::Split ? Kind::Off : Kind::MTP;
    if (c.specdec_kind == Kind::MTP && !c.specdec_max_draft) c.specdec_max_draft = 3;
    return p;
}

#ifdef SM_GN_NANO
namespace {
using namespace strata::nemochonk;

NcEngineOpts native_options(const AdapterPlan& plan, bool have_bank) {
    const auto& c = plan.config;
    NcEngineOpts o;
    if (!nc_parse_kv(nc_kv_env(), o.kv_type)) throw std::invalid_argument("invalid Nano KV type");
    o.model_dir = c.model_path;
    o.gpu_ids = c.device_ids;
    o.cpu_threads = c.cpu_lane_threads;
    o.mmproj_path = c.vision_path;
    o.max_ctx = c.max_context > 0 ? c.max_context : 262144;
    o.load_mtp = c.specdec_kind == Kind::MTP;
    if (o.load_mtp) o.mtp_depth = c.specdec_max_draft;
    o.expert_profile = c.expert_profile_path;
    if (!have_bank && !c.control_vectors.empty()) {
        if (c.control_vectors.size() != 1) throw std::invalid_argument("control bank not available");
        const auto& v = c.control_vectors.front();
        o.cvec_file = v.path;
        o.cvec_scale = v.scale;
        o.cvec_first = v.layer_begin;
        if (v.layer_end >= 0) o.cvec_last = v.layer_end;
    }
    if (fs::path(c.model_path).extension() == ".gguf") {
        if (!o.expert_profile.empty()) throw std::invalid_argument("Nano text prior requires safetensors");
        return o;
    }
    if (plan.layout == NativeLayout::PeerExperts) {
        // Existing asymmetric peer path: one trunk, two expert pools.
        o.peer_device = o.gpu_ids.at(1);
        o.gpu_ids.resize(1);
        o.promote_thresh = 0;
        return o;
    }
    o.dense_quant = "q6all";
    o.stable = true;
    if (plan.layout == NativeLayout::TensorFour) {
        o.placement = "tp4";
        o.graphs = true;
        return o;
    }
    o.placement = "split";
    o.split_fast = o.split_early_cpu = o.cpu_q8 = o.route_packet = true;
    o.tp_mx_q8 = 0;
    o.stage_min = c.offload_tier == core::OffloadTier::NVMe ? 0 : 128;
    o.stage_batch = 4;
    o.vram_reserve_gib = 0.23;
    o.freeze_cache = c.vram_live_ring_slots == 0;
    o.cache_budget = int(std::min<std::size_t>(28, c.vram_live_ring_slots));
    if (c.vram_hot_slots) o.fixed_slots = int(c.vram_hot_slots);
    return o;
}

class NanoSession final : public detail::Session {
    detail::Residual steering_;
    plugins::HookChain* hooks_;
    experts::TieredExpertStore* store_;
#ifdef SM_GN_EXPERTS
    detail::NanoPlanes planes_;
    static std::shared_ptr<const uint8_t> plane(void* user, const std::string& path,
                                                uint64_t offset, std::size_t bytes) {
        return static_cast<NanoSession*>(user)->planes_.read(path, offset, bytes);
    }
    static void hint(void* user, const NcExpertHint& h) {
        auto& self = *static_cast<NanoSession*>(user);
        self.store_->prefetch_async(h.target, h.ids, 10, self.prefetch_);
    }
    static void with_pool(void* user, int layer, cudaStream_t stream, const NcLayerHooks::Enqueue& run) {
        auto& self = *static_cast<NanoSession*>(user);
        self.store_->with_device_view(stream, [&](experts::DeviceCache pool) {
            if (pool.layers < 28 || pool.experts != 512 || layer < 0 || layer >= 28)
                throw std::invalid_argument("expected Nano MXFP4 trunk store [28,512]");
            run({pool.slots + layer*512, pool.base, pool.stride});
        });
    }
    cudaStream_t prefetch_ = nullptr;
#endif
#ifdef SM_GN_GPU_PLUGINS
    std::unique_ptr<gpu_plugins::ExpertPredictorGPU> predictor_;
#endif
    static bool residual(void* user, int layer, void* hidden, int rows, void* stream) {
        return static_cast<NanoSession*>(user)->steering_.apply(layer, hidden, rows, stream);
    }
    static void predict(void* user, int layer, const void* x, int rows, cudaStream_t stream) {
        auto& self = *static_cast<NanoSession*>(user);
#ifdef SM_GN_PLUGINS
        if (self.hooks_ && self.hooks_->has_predictor()) {
            auto p = self.hooks_->layer_lookahead(layer, x, rows, stream);
#ifdef SM_GN_EXPERTS
            if (self.store_ && !self.hooks_->prefetch_sink() && !p.prefetch_submitted && p.count > 0)
                self.store_->prefetch_async(p.target_layer, p.expert_ids, p.count, stream);
#endif
            return;
        }
#endif
#ifdef SM_GN_GPU_PLUGINS
        if (self.predictor_ && layer < 27 && rows <= 4)
            self.predictor_->predict(layer, static_cast<const uint16_t*>(x) + (rows-1)*3072,
                                     gpu_plugins::HiddenType::BF16, stream);
#endif
    }
    NcEngine engine_;
    bool cache_;
    int depth_, last_ = -1;
    std::string error_;
public:
    NanoSession(const AdapterPlan& p, const core::RuntimeContext& ctx)
        : Session(262144, p.config.max_context > 0 ? p.config.max_context : 262144),
          steering_(ctx.hooks, p.config, 40, 3072),
          hooks_(ctx.hooks), store_(ctx.expert_store), cache_(p.config.defaults.prompt_cache),
          depth_(p.config.specdec_kind == Kind::MTP ? p.config.specdec_max_draft : 0) {
#ifdef SM_GN_GPU_PLUGINS
        detail::DeviceGuard guard(p.config.device_ids.front());
#endif
        auto opts = native_options(p, steering_.active());
#ifdef SM_GN_EXPERTS
        planes_.direct = p.config.offload_tier == core::OffloadTier::NVMe && p.config.nvme_direct_io;
#endif
        if (bind(ctx, p.config)) { opts.load_mtp = false; depth_ = 0; }
        opts.hooks.user = this;
        if (steering_.active()) opts.hooks.residual = residual;
        if (p.config.offload_tier == core::OffloadTier::NVMe) {
#ifdef SM_GN_EXPERTS
            if (!opts.split_fast || !opts.freeze_cache)
                throw std::invalid_argument("mapped Nano experts require a static MXFP4 split");
            opts.hooks.map_plane = plane;
#else
            throw std::runtime_error("NVMe needs tundra_experts");
#endif
        }
#ifdef SM_GN_PLUGINS
        if (hooks_ && hooks_->has_predictor()) opts.hooks.lookahead = predict;
#endif
        if (!opts.hooks.lookahead && !p.config.expert_predictor_path.empty()) {
#if defined(SM_GN_GPU_PLUGINS) && defined(SM_GN_EXPERTS)
            if (!store_ || !opts.split_fast || opts.gpu_ids.size() != 1)
                throw std::invalid_argument("Nano predictor needs a per-device expert store and split placement");
            predictor_ = std::make_unique<gpu_plugins::ExpertPredictorGPU>(p.config.expert_predictor_path,
                gpu_plugins::PredictorShape{28,3072,512,10}, *store_);
            opts.hooks.lookahead = predict;
#else
            throw std::runtime_error("trained predictor needs tundra_gpu_plugins and tundra_experts");
#endif
        }
        if (opts.hooks.lookahead && !opts.split_fast)
            throw std::invalid_argument("expert lookahead requires split Nano");
#ifdef SM_GN_EXPERTS
        if (store_) {
            if (!opts.split_fast || opts.gpu_ids.size() != 1)
                throw std::invalid_argument("one Nano store requires one CUDA device");
            // No duplicate VRAM pool. The draft MoE is not a trunk ordinal.
            opts.fixed_slots = 0;
            opts.stage_min = 0;
            opts.freeze_cache = true;
            opts.cache_budget = 0;
            opts.hooks.with_pool = with_pool;
            opts.hooks.map_plane = plane;
            if (!opts.hooks.lookahead) {
                opts.hint_sink = hint;
                opts.hint_context = this;
            }
#ifdef SM_GN_PARALLEL
            if (ctx.parallel) prefetch_ = ctx.parallel->stream();
#endif
        }
#else
        if (store_) throw std::runtime_error("build with tundra_experts");
#endif
        if (!engine_.load(opts, error_)) throw std::runtime_error(error_);
        if (depth_ && !engine_.placement().mtp_loaded) throw std::runtime_error("missing embedded MTP");
    }

    int start(const std::vector<int>& ids) override {
        const int n = int(ids.size());
        if (!cache_) engine_.reset_state();
        const int skip = cache_ ? engine_.reuse_prefix(ids.data(), n, error_) : 0;
        if (skip < 0) throw std::runtime_error(error_);
        const int split = cache_ ? nc_prefix_split_pos(ids.data(), n, skip, TekkenTokenizer::ID_EOS,
                                                       TekkenTokenizer::ID_INST_END) : 0;
        for (int pos = skip; pos < n; ) {
            int end = std::min(n, pos + engine_.max_chunk());
            if (pos < split) end = std::min(end, split);
            if (!engine_.forward_tokens(ids.data()+pos, end-pos, false, nullptr, end == n ? &last_ : nullptr, error_))
                throw std::runtime_error(error_);
            if (end == split && !engine_.save_prefix_checkpoint())
                throw std::runtime_error("failed to checkpoint Nano GDP state");
            pos = end;
        }
        return last_;
    }
    bool round(std::vector<int>& ids) override {
        if (engine_.cur_pos() >= engine_.max_ctx()) return false;
        if (!engine_.step_mtp_greedy(last_, depth_, ids, error_)) throw std::runtime_error(error_);
        if (ids.empty()) return false;
        last_ = ids.back();
        return true;
    }
    void clear() override { engine_.reset_state(); }
};
} // namespace
#endif

std::unique_ptr<core::IModelSession> NanoAdapter::create_session(const core::RuntimeContext& ctx) {
    auto p = plan(ctx);
    if (p.config.model_path.empty()) throw std::invalid_argument("missing Nano model");
#ifdef SM_GN_NANO
    return std::make_unique<NanoSession>(p, ctx);
#else
    throw std::runtime_error("enable STRATA_BUILD_NEMOCHONK and STRATA_NANO_SM86");
#endif
}
} // namespace tundra::adapters
