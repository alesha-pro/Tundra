// SPDX-License-Identifier: MIT
#include "inkling_adapter.hpp"
#include "native_session.hpp"
#include "tundra/core/adapter_registry.hpp"
#include "tundra/plugins/hook_chain.hpp"

#ifdef TUNDRA_INKLING_CUDA
#include "ink_backend.h"
#include "cuda/ink_dflash2_path.cuh"
#ifdef TUNDRA_MODEL_EXPERTS
#include "tundra/experts/expert_profile.hpp"
#endif
#include <array>
#include <mutex>
#endif

namespace tundra::adapters {
using namespace core;

ModelCapabilities InklingAdapter::capabilities() const noexcept {
    ModelCapabilities caps{"inkling"};
    // Native two-card paths support both 2-way EP and 2-way TP (12Q/4KV sharded attention + 50/50 EP MoE).
    caps.supports_tp = true;
    caps.supports_hybrid_parallel = false;
    caps.supports_vision = true;
    caps.native_specdec = SpecDecKind::DSpark;
    return caps;
}

bool InklingAdapter::probe_gguf(std::string_view arch, std::string_view) const {
    return arch == "inkling2" || arch == "inkling2_loop";
}

#ifdef TUNDRA_INKLING_CUDA
bool InklingAdapter::native_bank(const ExecutionConfig& c) {
    if (c.control_vectors.size() != 1) return false;
    const auto& v = c.control_vectors.front();
    std::string arch, perr;
    if (tundra::core::peek_cvec_gguf_kind(v.path, arch, perr) == tundra::core::CvecGgufKind::Additive) {
        return false;
    }
    // Scaled and sliced visit banks use SessionHooks, where every repeated
    // block receives its own direction and the physical layer range applies.
    return v.scale == 1.f && !v.layer_begin && v.layer_end == -1 &&
           strata::GgufFile(v.path).find("directions") != nullptr;
}

namespace {
// The original loader shares its layout switches across model loads. Set and
// restore them only around open/init; never set an environment variable here.
struct LoadPolicy {
    inline static std::mutex gate;
    std::lock_guard<std::mutex> hold{gate};
    bool prefold = ink2::gguf_detail::allow_prefold;
    bool dense = ink2::gguf_detail::keep_q8_0_dense();
    bool compact = ink2::gguf_detail::compact_trunk_allowed();
    bool ampere = ink2::gguf_detail::ampere_compact;
    bool planar = ink2::gguf_detail::ampere_planar;
    bool spark = strata::ink::modular_dspark;
    explicit LoadPolicy(const ink2::BackendOpts& opts) {
        using namespace ink2::gguf_detail;
        allow_prefold = opts.gpus == 1;
        const auto* q8 = std::getenv("STRATA_INK_Q8_0_DENSE");
        keep_q8_0_dense() = allow_prefold && (!q8 || q8[0] != '0') && ink2::ink_cuda_q8f_supported(opts.gpu_index);
        // The native CLI normally sets the drafter environment in compact_policy.
        // Selection here is scoped to the loader thread instead.
        struct { const ink2::BackendOpts& bopts; std::string_view draft_mode; } loader{opts, "off"};
        compact_trunk_allowed() = compact_policy(
            loader, ink2::ink_cuda_ampere_gsq_supported, ink2::ink_cuda_compact_trunk_supported);
        strata::ink::modular_dspark = opts.enable_dspark;
    }
    ~LoadPolicy() {
        using namespace ink2::gguf_detail;
        allow_prefold = prefold;
        keep_q8_0_dense() = dense;
        compact_trunk_allowed() = compact;
        ampere_compact = ampere;
        ampere_planar = planar;
        strata::ink::modular_dspark = spark;
    }
};

class InklingSession final : public detail::NativeSession {
    ink2::InkModelFile model_;
    std::unique_ptr<ink2::InkBackend> backend_;
    ink2::StepBatch batch_;
    ink2::CandRows candidates_;
    std::vector<float> logits_;
    tundra::core::ReasoningGate cvec_gate_;
    tundra::core::ReasoningGate ckpt_cvec_gate_;
    int ckpt_cvec_len_ = -1;
    bool cvec_active_ = false;
    int chunk_ = 0;
    bool spark_ = false;
public:
    InklingSession(const RuntimeContext& ctx, ExecutionConfig config, ModelCapabilities caps, bool bank)
        : NativeSession(ctx, std::move(config), caps, bank) {
        ink2::BackendOpts opts;
        if (cfg.max_context > 0) opts.max_ctx = cfg.max_context;
        opts.gpu_ids = cfg.device_ids;
        opts.gpus = int(opts.gpu_ids.size());
        opts.gpu_index = opts.gpu_ids.front();
        if (cfg.tp_degree > 2 || cfg.ep_degree > 2)
            throw std::invalid_argument("Inkling CUDA supports up to 2-way tensor or expert parallelism");
        if (cfg.tp_degree == 2) {
            opts.tp = 2;
            if (opts.gpus < 2) opts.gpus = 2;
            opts.ep_split = 0.5;
            opts.layer_split = "tp2";
        }
        opts.layer_hooks = hooks.layers();
        {
            const char* env_name = nullptr;
            const char* env_val = nullptr;
            const ink2::KvTypeParseResult kv_res = ink2::resolve_kv_type_from_env(&env_name, &env_val);
            if (!kv_res.ok) {
                throw std::invalid_argument(std::string("unknown ") + (env_name ? env_name : "TUNDRA_KV_TYPE") +
                    " value '" + (env_val ? env_val : "") + "' (supported: " + ink2::kv_supported_formats_list() + ")");
            }
            if (env_name && !kv_res.is_auto) {
                opts.kv_dtype = kv_res.dtype;
                opts.kv_dtype_auto = false;
            } else {
                opts.kv_dtype = ink2::KvDtype::FP8_E4M3;
                opts.kv_dtype_auto = false;
            }
        }
        opts.enable_dspark = cfg.specdec_kind == SpecDecKind::DSpark && !hooks.external_drafter();
        opts.dspark_path = opts.enable_dspark ? cfg.drafter_path : "";
        opts.vision_path = cfg.vision_path;
        if (bank && InklingAdapter::native_bank(cfg)) {
            opts.control_bank = cfg.control_vectors.front().path;
        } else if (cfg.control_vectors.size() == 1) {
            std::string arch, perr;
            if (tundra::core::peek_cvec_gguf_kind(cfg.control_vectors.front().path, arch, perr) ==
                tundra::core::CvecGgufKind::Additive) {
                opts.cvec_path = cfg.control_vectors.front().path;
                if (cfg.control_vectors.front().scale_explicit) {
                    opts.cvec_scale = cfg.control_vectors.front().scale;
                    opts.cvec_scale_explicit = true;
                }
                if (cfg.cvec_start_explicit) {
                    opts.cvec_start = cfg.cvec_start;
                    opts.cvec_start_explicit = true;
                }
                if (cfg.cvec_gate_explicit) {
                    opts.cvec_gate = cfg.cvec_gate;
                    opts.cvec_gate_explicit = true;
                }
                if (cfg.cvec_deadline_explicit) {
                    opts.cvec_deadline = cfg.cvec_deadline;
                    opts.cvec_deadline_explicit = true;
                }
                const auto& cv = cfg.control_vectors.front();
                if (cv.layer_begin > 0 || cv.layer_end >= 0) {
                    opts.cvec_layer_first = cv.layer_begin;
                    opts.cvec_layer_last = cv.layer_end;
                }
            }
        }
        if (cfg.offload_tier != OffloadTier::VRAM) {
            opts.vram_reserve_mib = 512;
            opts.threads = opts.cpu_threads = cfg.cpu_lane_threads;
            opts.ssd_experts = cfg.offload_tier == OffloadTier::NVMe;
        }
        LoadPolicy policy(opts);
        std::string err;
        if (!model_.open(cfg.model_path, err, false, opts.dspark_path)) throw std::runtime_error(err);
        if (!cfg.expert_profile_path.empty()) {
#ifdef TUNDRA_MODEL_EXPERTS
            if (model_.is_native_strata()) throw std::invalid_argument("native packs have an embedded load order");
            const experts::ExpertProfile prior(model_.m.c.n_phys, model_.m.c.n_experts, cfg.expert_profile_path);
            model_.vram_load_order.assign(prior.ranked().begin(), prior.ranked().end());
#else
            throw std::invalid_argument("expert profiles require tundra_experts");
#endif
        }
        if (cfg.vram_hot_slots && cfg.vram_hot_slots < model_.vram_load_order.size()) {
            std::size_t bytes = 0;
            for (std::size_t i = 0; i < cfg.vram_hot_slots; ++i) {
                int key = model_.vram_load_order[i];
                bytes += model_.expert_directory().at(model_.dir_index_of.at(key)).body_bytes;
            }
            opts.vram_experts_gb = double(bytes) / (1ull << 30);
        }
        backend_ = ink2::make_cuda_backend();
        if (!backend_->init(model_, opts, err)) throw std::runtime_error(err);
        capacity = backend_->effective_max_ctx() > 0 ? backend_->effective_max_ctx() : opts.max_ctx;
        if (!backend_->alloc_slot(0, capacity, opts.kv_dtype, err)) throw std::runtime_error(err);
        vocab = model_.m.c.vocab_unpadded;
        chunk_ = backend_->effective_chunk() > 0 ? backend_->effective_chunk() : opts.chunk;
        spark_ = opts.enable_dspark && backend_->dspark_ready();
        if (!opts.dspark_path.empty() && !spark_) throw std::runtime_error("DSpark sidecar not active");
        if (!backend_->supports_candidates()) logits_.resize(vocab);
        if (hooks.external_drafter()) logits_.resize(std::size_t(8) * vocab);
        candidates_.allow_top1 = true;
        if (backend_->additive_cvec_loaded()) {
            const auto* cv = backend_->additive_cvec_data();
            const float sc = cv->resolve_scale(opts.cvec_scale, opts.cvec_scale_explicit);
            float alpha = 1.0f;
            std::string aerr;
            if (!cv->compute_effective_alpha(sc, opts.cvec_scale_explicit, alpha, aerr)) {
                throw std::invalid_argument(aerr);
            }
            const int32_t st = cv->resolve_t_start(opts.cvec_start, opts.cvec_start_explicit);
            tundra::core::CvecGateMode gm = tundra::core::CvecGateMode::Think;
            if (opts.cvec_gate_explicit) (void)tundra::core::parse_cvec_gate(opts.cvec_gate, gm);
            else if (!cv->gate_hint.empty()) (void)tundra::core::parse_cvec_gate(cv->gate_hint, gm);
            const int32_t dl = cv->resolve_deadline(opts.cvec_deadline, opts.cvec_deadline_explicit);
            cvec_gate_.configure(tundra::core::ReasoningDialect::InklingChannel, gm, sc, alpha, st, dl, true,
                                 cv->default_t_ramp);
            cvec_gate_.apply_metadata_delimiters(*cv);
            cvec_gate_.reset(capacity);
            cvec_active_ = true;
        }
    }
    void clear() override {
        backend_->reset_slot(0);
        ckpt_cvec_len_ = -1;
        if (cvec_active_) {
            cvec_gate_.reset(capacity);
            backend_->set_additive_cvec_uniform_scale(0.0f);
        }
    }
    bool save(int n) override {
        if (!backend_->save_prompt_checkpoint(0, n)) {
            ckpt_cvec_len_ = -1;
            return false;
        }
        if (cvec_active_) {
            ckpt_cvec_gate_ = cvec_gate_;
            ckpt_cvec_len_ = n;
        }
        return true;
    }
    bool restore(int n) override {
        if (cvec_active_ && ckpt_cvec_len_ != n) return false;
        if (!backend_->restore_prompt_checkpoint(0, n)) return false;
        if (cvec_active_) {
            cvec_gate_ = ckpt_cvec_gate_;
            backend_->set_additive_cvec_uniform_scale(0.0f);
        }
        return true;
    }
    int feed_impl(std::span<const int32_t> ids, int pos, bool is_prefill) {
        std::string err;
        if (is_prefill && !pos) backend_->hint_prompt_len(0, int(ids.size()));
        if (cvec_active_) {
            if (is_prefill) {
                if (pos == 0) {
                    cvec_gate_.reset(capacity);
                    (void)cvec_gate_.ingest_prompt(ids.data(), ids.size());
                } else {
                    const auto& h = history();
                    cvec_gate_.reset(capacity);
                    (void)cvec_gate_.ingest_prompt(h.data(), h.size());
                }
            }
            backend_->set_additive_cvec_uniform_scale(cvec_gate_.current_scale(is_prefill));
            if (!is_prefill) cvec_gate_.note_decode_step(false);
        }
        while (!ids.empty()) {
            const int n = std::min(int(ids.size()), chunk_);
            batch_.clear();
            batch_.capture_taps = spark_;
            for (int i = 0; i < n; ++i) batch_.push(0, pos++, ids[i], i + 1 == int(ids.size()));
            ids = ids.subspan(n);
            if (ids.empty() && backend_->supports_candidates()) {
                if (!backend_->forward_batch_cand(batch_, candidates_, err)) throw std::runtime_error(err);
                if (!candidates_.rows || !candidates_.finite[0]) throw std::runtime_error("non-finite Inkling logits");
                int32_t tok = candidates_.idx[0];
                if (cvec_active_) {
                    int32_t forced = -1;
                    bool jt = false;
                    if (cvec_gate_.poll_deadline_token(forced, jt)) tok = forced;
                    (void)cvec_gate_.on_generated_token(tok);
                }
                return tok;
            }
            if (!backend_->forward_batch(batch_, ids.empty() ? logits_.data() : nullptr, nullptr, err))
                throw std::runtime_error(err);
        }
        int32_t tok = int(std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
        if (cvec_active_) {
            int32_t forced = -1;
            bool jt = false;
            if (cvec_gate_.poll_deadline_token(forced, jt)) tok = forced;
            (void)cvec_gate_.on_generated_token(tok);
        }
        return tok;
    }
    int feed(std::span<const int32_t> ids, int pos) override {
        return feed_impl(ids, pos, /*is_prefill=*/true);
    }
    std::vector<int32_t> generate(int anchor, int pos, bool batch) override {
        const int limit = std::min({8, capacity - pos - 1, cfg.specdec_max_draft ? cfg.specdec_max_draft + 1 : 8});
        if (batch && hooks.external_drafter() && limit >= 2 && (!cvec_active_ || !cvec_gate_.near_deadline(limit))) {
            auto proposal = hooks.draft(history(), vocab, limit - 1);
            if (!proposal.empty()) {
                backend_->snapshot_slot(0);
                batch_.clear();
                batch_.push(0, pos, anchor, true);
                for (int i = 0; i < int(proposal.size()); ++i)
                    batch_.push(0, pos + i + 1, proposal[i], true);
                if (cvec_active_) {
                    std::vector<int32_t> vtoks;
                    vtoks.reserve(1 + proposal.size());
                    vtoks.push_back(anchor);
                    vtoks.insert(vtoks.end(), proposal.begin(), proposal.end());
                    std::vector<float> vscales(vtoks.size(), 0.0f);
                    cvec_gate_.fill_verify_scales(vtoks.data(), int(vtoks.size()), vscales.data(), false);
                    backend_->set_additive_cvec_row_scales(vscales.data(), int(vscales.size()));
                }
                std::string err;
                if (!backend_->forward_batch(batch_, logits_.data(), nullptr, err)) throw std::runtime_error(err);
                int keep = 0, bonus;
                for (;;) {
                    auto row = logits_.begin() + std::size_t(keep) * vocab;
                    bonus = int(std::max_element(row, row + vocab) - row);
                    if (keep == int(proposal.size()) || proposal[keep] != bonus) break;
                    ++keep;
                }
                if (keep < int(proposal.size())) backend_->rollback_slot(0, pos + keep + 1);
                hooks.commit(keep, bonus);
                proposal.resize(keep);
                proposal.push_back(bonus);
                if (cvec_active_) {
                    for (int32_t t : proposal) {
                        cvec_gate_.note_decode_step(false);
                        (void)cvec_gate_.on_generated_token(t);
                    }
                }
                return proposal;
            }
        }
        if (batch && spark_ && limit >= 2 && pos + 12 < capacity && !backend_->draft_plain_now(pos) && !cvec_active_) {
            std::array<int32_t, 8> ids{};
            int drafted = 0;
            std::string err;
            const int n = backend_->dspark_spec_step_greedy(0, anchor, pos, limit, ids.data(), &drafted, err);
            if (n < 0 || n > limit) throw std::runtime_error("DSpark verification: " + err);
            if (n) return {ids.begin(), ids.begin() + n};
        }
        return {feed_impl({&anchor, 1}, pos, /*is_prefill=*/false)};
    }
};
} // namespace
#endif

std::unique_ptr<IModelSession> InklingAdapter::create_session(const RuntimeContext& ctx) {
    auto c = detail::prepare(ctx, capabilities());
#ifdef TUNDRA_INKLING_CUDA
    bool is_add_cvec = false;
    if (!(ctx.hooks && ctx.hooks->has_control_vector()) && c.control_vectors.size() == 1) {
        std::string arch, perr;
        is_add_cvec = (tundra::core::peek_cvec_gguf_kind(c.control_vectors.front().path, arch, perr) ==
                       tundra::core::CvecGgufKind::Additive);
    }
    const bool bank = !(ctx.hooks && ctx.hooks->has_control_vector()) && native_bank(c);
    return std::make_unique<InklingSession>(ctx, std::move(c), capabilities(), bank || is_add_cvec);
#else
    throw std::runtime_error("build the Inkling CUDA backend to open this session");
#endif
}
} // namespace tundra::adapters

TUNDRA_REGISTER_ADAPTER(inkling, tundra::adapters::InklingAdapter)
TUNDRA_ADAPTER_ANCHOR(inkling)
