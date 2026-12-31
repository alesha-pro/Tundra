// SPDX-License-Identifier: MIT
#include "dsv41_adapter.hpp"
#include "native_session.hpp"
#include "tundra/core/adapter_registry.hpp"
#include <cstdio>
#include <filesystem>
#ifdef TUNDRA_DSV41_CUDA
#include "ds4_model.hpp"
#endif

namespace tundra::adapters {
using namespace core;
namespace fs = std::filesystem;

ModelCapabilities DeepSeekV41Adapter::capabilities() const noexcept {
    ModelCapabilities caps{"dsv41"};
    caps.supports_hybrid_parallel = false; // peer mode reserves all non-primary ranks for experts
    caps.supports_vision = true;
    caps.native_specdec = SpecDecKind::DFly;
    return caps;
}

bool DeepSeekV41Adapter::probe_gguf(std::string_view arch, std::string_view path) const {
    if (!arch.empty()) return arch == "deepseek41";
    std::error_code ec;
    return !path.empty() && fs::is_regular_file(fs::path(path) / "ds4.txt", ec);
}

#ifdef TUNDRA_DSV41_CUDA
namespace {
class DeepSeekSession final : public detail::NativeSession {
    strata::ds4::Model model_;
    int sample() { return model_.sample(0.f, 1.f, 0, 0.f, 0, 0); }
public:
    DeepSeekSession(const RuntimeContext& ctx, ExecutionConfig c, ModelCapabilities caps)
        : NativeSession(ctx, std::move(c), caps, false) {
        strata::ds4::Options o;
        if (!strata::ds4::cache::parse_kv(strata::ds4::cache::kv_env(), o.kv))
            throw std::invalid_argument("invalid DeepSeek KV type");
        if (cfg.max_context > 0) o.max_context = cfg.max_context;
        if (fs::is_regular_file(fs::path(cfg.model_path) / "ds4.txt")) o.pack = cfg.model_path;
        else o.model = cfg.model_path;
        o.gpus = cfg.device_ids;
        o.tp = cfg.tp_degree;
        o.threads = o.tp > 1;
        if (cfg.ep_degree > 1) {
            if (o.tp != 1) throw std::invalid_argument("DS4 peer expert mode cannot preserve a tensor group");
            o.gpu_mode = "peer";
        }
        o.profile_readonly = true;
        o.profile = cfg.expert_profile_path;
        o.vision = cfg.defaults.vision;
        o.mmproj = cfg.vision_path;
        o.cpu_threads = cfg.cpu_lane_threads;
        o.mmap_experts = cfg.offload_tier == OffloadTier::NVMe;
        o.engram_direct = o.mmap_experts && cfg.nvme_direct_io;
        // Engram rows always use the model's own asynchronous reader. Never
        // create a second SSD expert cache alongside the supplied store.
        if (ctx.expert_store || !o.mmap_experts) o.ssd_cache_gb = 0;
        o.layer_hooks = hooks.layers();
        o.external_verify = hooks.external_drafter();
        o.dspark_auto = o.dspark = false; // B6 is not a dflash / MTP checkpoint
        for (const auto& ad : cfg.lora_adapters) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(ad.scale));
            o.lora_specs.push_back(ad.path + ":" + buf);
        }
        std::string err;
        if (!model_.load(o, err)) throw std::runtime_error(err);
        capacity = int(model_.max_context());
        vocab = model_.vocab();
    }
    void clear() override { model_.reset(); }
    bool save(int) override { model_.checkpoint(); return true; }
    bool restore(int n) override { return model_.restorable(n) == n && model_.restore(n); }
    int feed(std::span<const int32_t> ids, int) override {
        model_.begin_request();
        std::string err;
        if (!model_.feed(ids.data(), int(ids.size()), 1, err)) throw std::runtime_error(err);
        return sample();
    }
    std::vector<int32_t> generate(int anchor, int pos, bool batch) override {
        std::string err;
        const int limit = std::min(capacity - pos - 2, cfg.specdec_max_draft ? cfg.specdec_max_draft : 5);
        if (batch && hooks.external_drafter() && limit > 0) {
            auto draft = hooks.draft(history(), vocab, limit);
            if (!draft.empty()) {
                int accepted = 0, next = -1;
                if (!model_.verify(anchor, draft, 0.f, 1.f, 0, 0.f, 0, 0, accepted, next, err))
                    throw std::runtime_error(err);
                hooks.commit(accepted, next);
                draft.resize(accepted);
                draft.push_back(next);
                return draft;
            }
        }
        if (!model_.step(anchor, true, err)) throw std::runtime_error(err);
        return {sample()};
    }
};
} // namespace
#endif

std::unique_ptr<IModelSession> DeepSeekV41Adapter::create_session(const RuntimeContext& ctx) {
    auto c = detail::prepare(ctx, capabilities());
#ifdef TUNDRA_DSV41_CUDA
    return std::make_unique<DeepSeekSession>(ctx, std::move(c), capabilities());
#else
    throw std::runtime_error("build the DeepSeek V4.1 CUDA backend to open this session");
#endif
}
} // namespace tundra::adapters
TUNDRA_REGISTER_ADAPTER(dsv41, tundra::adapters::DeepSeekV41Adapter)
TUNDRA_ADAPTER_ANCHOR(dsv41)
