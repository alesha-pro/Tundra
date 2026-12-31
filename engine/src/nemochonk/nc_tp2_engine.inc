// SPDX-License-Identifier: MIT
// engine/src/nemochonk/nc_tp2_engine.inc - 2-GPU FITQ 2.0 Tensor-Parallel (TP2) engine driver.
// Included inside nc_engine.cu after NcEngine::Impl.
#if defined(STRATA_FITQ_HAVE_CUDA)

struct NcEngine::Tp2 {
    static constexpr int kWorld = 2;

    tp2::Fabric fabric;
    NcEngine ranks[kWorld];
    std::unique_ptr<uint8_t[]> shared_tok_emb;
    int dev_ids[kWorld] = {-1, -1};
    int vocab_half = 0;
    bool direct_p2p = false;
    bool replicate_shared = false;

    // Persistent 2-thread worker pool with acquire/release rendezvous for low-skew paired launches.
    struct alignas(64) Worker {
        std::thread thread;
        std::atomic<uint32_t> ready{0};
        std::atomic<uint32_t> done{0};
        bool ok = true;
        std::string err;
    };
    Worker lanes[kWorld];
    std::atomic<uint32_t> ticket{0};
    std::atomic<uint32_t> go{0};
    std::mutex mu;
    std::condition_variable wake;
    using TaskFn = bool (*)(void* ctx, int r, std::string& err);
    TaskFn task_fn = nullptr;
    void* task_ctx = nullptr;
    bool stop_flag = false;

    static inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }

    static inline void spin_wait(std::atomic<uint32_t>& flag, uint32_t target) noexcept {
        while (flag.load(std::memory_order_acquire) != target) cpu_pause();
    }

    void worker_loop(int r) {
        auto& w = lanes[r];
        (void)cudaSetDevice(dev_ids[r]);
        uint32_t last = 0u;
        for (;;) {
            if (ticket.load(std::memory_order_acquire) == last) {
                std::unique_lock<std::mutex> lk(mu);
                wake.wait(lk, [&] { return ticket.load(std::memory_order_acquire) != last; });
            }
            last = ticket.load(std::memory_order_acquire);
            if (stop_flag) break;
            TaskFn fn = task_fn;
            void* ctx = task_ctx;
            w.ready.store(last, std::memory_order_release);
            spin_wait(go, last);
            w.err.clear();
            w.ok = false;
            try {
                w.ok = fn(ctx, r, w.err);
                if (!w.ok && w.err.empty()) w.err = "TP2 rank " + std::to_string(r) + " failed";
            } catch (const std::exception& ex) {
                w.ok = false;
                w.err = std::string("TP2 rank ") + std::to_string(r) + " exception: " + ex.what();
            }
            w.done.store(last, std::memory_order_release);
            for (int i = 0; i < 4096 && ticket.load(std::memory_order_acquire) == last; ++i) cpu_pause();
        }
    }

    template <class Fn>
    bool run_both(Fn&& fn, std::string& err) {
        struct Trampoline {
            static bool call(void* p, int r, std::string& e) {
                return (*static_cast<Fn*>(p))(r, e);
            }
        };
        uint32_t next = 0u;
        {
            std::lock_guard<std::mutex> lk(mu);
            task_fn = &Trampoline::call;
            task_ctx = &fn;
            next = ticket.load(std::memory_order_relaxed) + 1u;
            ticket.store(next, std::memory_order_release);
        }
        wake.notify_all();
        for (int r = 0; r < kWorld; ++r) spin_wait(lanes[r].ready, next);
        go.store(next, std::memory_order_release);
        for (int r = 0; r < kWorld; ++r) spin_wait(lanes[r].done, next);
        for (int r = 0; r < kWorld; ++r) {
            if (!lanes[r].ok) {
                err = "TP2 rank " + std::to_string(r) + ": " + lanes[r].err;
                return false;
            }
        }
        return true;
    }

    ~Tp2() {
        if (lanes[0].thread.joinable() || lanes[1].thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop_flag = true;
                ticket.store(ticket.load(std::memory_order_relaxed) + 1u, std::memory_order_release);
            }
            wake.notify_all();
            for (int r = 0; r < kWorld; ++r) {
                if (lanes[r].thread.joinable()) lanes[r].thread.join();
            }
        }
        for (int r = 0; r < kWorld; ++r) ranks[r].unload();
        fabric.release();
    }

    // Lockstep paired CUDA-graph capture & simultaneous launch across both ranks.
    // Both ranks capture/validate key before launching so one rank never runs a graph while the other runs eager.
    template <class BodyFn>
    bool run_paired_segment(uint64_t key, BodyFn&& make_body, std::string& err) {
        bool need_capture = false;
        bool any_bad = false;
        for (int r = 0; r < kWorld; ++r) {
            auto& g = ranks[r].impl_->gpus[0];
            g.invalidate_seg_graphs_if_fitq_ws_moved();
            if (g.seg_graph_bad.count(key)) any_bad = true;
            if (g.seg_graphs.find(key) == g.seg_graphs.end()) need_capture = true;
        }
        if (any_bad) {
            return run_both([&](int r, std::string& err) -> bool {
                auto& g = ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                make_body(r);
                return true;
            }, err);
        }
        if (need_capture) {
            cudaGraphExec_t execs[kWorld] = {nullptr, nullptr};
            cudaError_t cap_rc[kWorld] = {cudaSuccess, cudaSuccess};
            bool ok = run_both([&](int r, std::string& err) -> bool {
                (void)err;
                auto& imp = *ranks[r].impl_;
                auto& g = imp.gpus[0];
                if (cudaSetDevice(g.dev_id) != cudaSuccess) { cap_rc[r] = cudaGetLastError(); return true; }
                if (g.seg_graphs.find(key) != g.seg_graphs.end()) return true;
                cudaGraph_t graph = nullptr;
                cudaError_t e = cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal);
                if (e == cudaSuccess) {
                    imp.capturing = true;
                    make_body(r);
                    imp.capturing = false;
                    e = cudaStreamEndCapture(g.stream, &graph);
                }
                if (e == cudaSuccess && graph != nullptr) {
                    e = cudaGraphInstantiateWithFlags(&execs[r], graph, 0);
                }
                if (graph) cudaGraphDestroy(graph);
                if (e != cudaSuccess || execs[r] == nullptr) {
                    cudaGetLastError();
                    if (execs[r]) { cudaGraphExecDestroy(execs[r]); execs[r] = nullptr; }
                    cap_rc[r] = (e != cudaSuccess) ? e : cudaErrorUnknown;
                }
                return true;
            }, err);
            if (!ok) return false;
            if (cap_rc[0] != cudaSuccess || cap_rc[1] != cudaSuccess) {
                for (int r = 0; r < kWorld; ++r) {
                    auto& g = ranks[r].impl_->gpus[0];
                    cudaSetDevice(g.dev_id);
                    if (execs[r]) cudaGraphExecDestroy(execs[r]);
                    g.seg_graph_bad.insert(key);
                }
                std::fprintf(stderr, "[nc] TP2 --cuda-graph: segment %llx not capturable, falling back to eager\n",
                             (unsigned long long)key);
                return run_both([&](int r, std::string& err) -> bool {
                    auto& g = ranks[r].impl_->gpus[0];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    make_body(r);
                    return true;
                }, err);
            }
            for (int r = 0; r < kWorld; ++r) {
                auto& g = ranks[r].impl_->gpus[0];
                if (execs[r] != nullptr) {
                    g.fitq_graph_ws_ptrs = GpuCtx::snapshot_fitq_ws(g.fitq_ws);
                    g.seg_graphs.emplace(key, execs[r]);
                }
            }
        }
        return run_both([&](int r, std::string& err) -> bool {
            auto& g = ranks[r].impl_->gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            auto it = g.seg_graphs.find(key);
            if (it == g.seg_graphs.end()) { err = "TP2 missing captured graph"; return false; }
            const cudaError_t le = cudaGraphLaunch(it->second, g.stream);
            if (le != cudaSuccess) {
                err = std::string("TP2 cudaGraphLaunch failed: ") + cudaGetErrorString(le);
                return false;
            }
            return true;
        }, err);
    }

    bool init(NcEngine& root, const NcEngineOpts& opts, const NcConfig& full_cfg,
              bool use_direct_p2p, bool rep_shared, std::string& err) {
        auto t0 = std::chrono::steady_clock::now();
        dev_ids[0] = opts.gpu_ids[0];
        dev_ids[1] = opts.gpu_ids[1];
        direct_p2p = use_direct_p2p;
        replicate_shared = rep_shared;
        vocab_half = full_cfg.vocab_size / kWorld;

        // Read embeddings once on host and share across both ranks (saves ~1.5 GiB host RAM).
        {
            NcFitqStore tmp_fq;
            NcConfig dummy_cfg;
            if (!tmp_fq.open(opts.model_dir, dummy_cfg, err)) return false;
            if (!tmp_fq.read_embeddings_bf16(shared_tok_emb, full_cfg.vocab_size, full_cfg.dim, err)) return false;
            // Compute unified Tmax across both GPUs so both ranks allocate identical scratch/chunk sizes.
            int Tmax = opts.max_chunk;
            if (Tmax <= 0) {
                size_t min_free = SIZE_MAX;
                for (int r = 0; r < kWorld; ++r) {
                    NC_CUDA_CHECK(cudaSetDevice(dev_ids[r]));
                    size_t fb = 0, tb = 0;
                    cudaMemGetInfo(&fb, &tb);
                    const size_t rb = static_cast<size_t>(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
                    const size_t avail = (fb > rb) ? (fb - rb) : 0u;
                    min_free = std::min(min_free, avail);
                }
                const size_t full_model_b = tmp_fq.total_gpu_bytes(full_cfg.num_blocks(), opts.load_mtp && full_cfg.has_mtp);
                const size_t kv_row_b = nc_kv_row_bytes(full_cfg.head_dim, opts.kv_type);
                const int est_kv_toks = opts.elastic
                    ? std::min(opts.max_ctx, std::max(opts.kv_init_tokens, 16384))
                    : opts.max_ctx;
                const size_t kv_est = static_cast<size_t>(est_kv_toks) * static_cast<size_t>(full_cfg.num_dsa_layers + (opts.load_mtp && full_cfg.has_mtp ? 1 : 0)) *
                                      (2u * kv_row_b + static_cast<size_t>(full_cfg.dsa_head_dim) * 2u);
                const size_t per_rank_est = (full_model_b / 2u) + (1200ULL << 20) + kv_est;
                const size_t headroom = (min_free > per_rank_est) ? (min_free - per_rank_est) : 0u;
                if (headroom >= (2ULL << 30))         Tmax = 2048;
                else if (headroom >= (1024ULL << 20)) Tmax = 1024;
                else                                  Tmax = 512;
            }
            root.opts_ = opts;
            root.opts_.max_chunk = Tmax;
            tmp_fq.release();
        }

        const size_t max_payload = static_cast<size_t>(root.opts_.max_chunk) *
                                   (static_cast<size_t>(full_cfg.dim) * 2u + static_cast<size_t>(full_cfg.expert_latent_dim) * 4u);
        if (!fabric.init(dev_ids[0], dev_ids[1], max_payload, direct_p2p)) {
            err = "TP2 failed to initialize 2-rank transport fabric";
            return false;
        }

        for (int r = 0; r < kWorld; ++r) {
            lanes[r].thread = std::thread([this, r] { worker_loop(r); });
        }

        // Load both ranks in parallel (halves wall-clock load time on 2x RTX 3090).
        // Vision mmproj is loaded once on root (never duplicated per rank).
        bool ok = run_both([&](int r, std::string& lerr) -> bool {
            NcEngineOpts ropts = root.opts_;
            ropts.gpu_ids = {dev_ids[r]};
            ropts.mmproj_path.clear();
            ropts.quiet = true;
            return ranks[r].load_impl(ropts, r, kWorld, replicate_shared, shared_tok_emb.get(), lerr);
        }, err);
        if (!ok) return false;

        if (!opts.mmproj_path.empty()) {
            NcVisionMode vm = NcVisionMode::Auto;
            if (!nc_parse_vision_mode(opts.vision_mode, vm)) {
                err = "--vision-mode must be auto, gpu, or cpu (got '" + opts.vision_mode + "')";
                return false;
            }
            root.impl_->mmproj.set_cpu_kernels(&nc_cpu_gemm_nt_f32, &nc_cpu_attn_mha_f32);
            if (!root.impl_->mmproj.load(opts.mmproj_path, dev_ids[0], err, vm, opts.cpu_threads)) return false;
            if (root.impl_->mmproj.config().projection_dim != full_cfg.dim) {
                err = "mmproj projection_dim (" + std::to_string(root.impl_->mmproj.config().projection_dim) +
                      ") != model dim (" + std::to_string(full_cfg.dim) + ")";
                return false;
            }
            if (shared_tok_emb && full_cfg.vocab_size > 12) {
                const uint16_t* row12 = reinterpret_cast<const uint16_t*>(shared_tok_emb.get()) + static_cast<size_t>(12) * full_cfg.dim;
                root.impl_->mmproj.set_img_break_bf16_if_missing(row12, full_cfg.dim);
            }
        }

        // Mirror root configuration, placement summary, and optional suffix drafter.
        root.cfg_ = full_cfg;
        root.impl_->is_fitq = true;
        root.impl_->p2p_ok = direct_p2p;
        root.impl_->seg_graphs_on = ranks[0].impl_->seg_graphs_on;
        root.impl_->mtp.loaded = ranks[0].impl_->mtp.loaded;
        root.impl_->additive_cvec = ranks[0].impl_->additive_cvec;
        if (opts.lookup_min_match > 0) {
            const int min_m = std::max(3, opts.lookup_min_match);
            root.impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
                min_m, 32, static_cast<size_t>(std::max(opts.max_ctx, 16384)));
            root.impl_->suffix_drafter->configure_from_env();
            root.impl_->suffix_synced_len = 0;
        }

        auto& pl = root.placement_;
        pl = NcPlacementSummary{};
        pl.num_gpus = kWorld;
        pl.gpu_ids = {dev_ids[0], dev_ids[1]};
        pl.tp_size = kWorld;
        pl.tp_direct_p2p = direct_p2p;
        pl.tp_replicate_shared = replicate_shared;
        pl.mtp_loaded = ranks[0].placement_.mtp_loaded;
        pl.block_start = {0, 0};
        pl.block_end = {full_cfg.num_blocks(), full_cfg.num_blocks()};
        pl.dense_gib = {ranks[0].placement_.dense_gib[0], ranks[1].placement_.dense_gib[0]};
        pl.kv_state_gib = {ranks[0].placement_.kv_state_gib[0], ranks[1].placement_.kv_state_gib[0]};
        pl.expert_vram_gib = {ranks[0].placement_.expert_vram_gib[0], ranks[1].placement_.expert_vram_gib[0]};
        pl.vram_slots_per_moe = {full_cfg.num_experts, full_cfg.num_experts};
        pl.total_vram_experts = ranks[0].placement_.total_vram_experts;
        pl.total_moe_experts = ranks[0].placement_.total_moe_experts;

        if (!opts.quiet) {
            const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const int collectives = 4 * 2 + 8 + (replicate_shared ? 28 : 28 * 2);
            std::fprintf(stderr,
                         "[nc] Loaded FITQ 2.0 TP2 in %.2fs | transport=%s | shared=%s | collectives=%d/tok | MTP=%d | mmproj=%s | kv=%s | chunk=%d | graphs=%d\n",
                         load_s, direct_p2p ? "direct-p2p" : "mapped-host",
                         replicate_shared ? "replicated" : "sharded",
                         collectives, static_cast<int>(pl.mtp_loaded),
                         root.impl_->mmproj.is_loaded() ? nc_vision_mode_name(root.impl_->mmproj.vision_mode()) : "off",
                         nc_kv_type_name(opts.kv_type), root.opts_.max_chunk,
                         static_cast<int>(root.impl_->seg_graphs_on));
            for (int r = 0; r < kWorld; ++r) {
                const auto& g = ranks[r].impl_->gpus[0];
                std::fprintf(stderr,
                             "[nc]   TP2 rank %d GPU %d (%s, sm_%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (inter=%d/rank)\n",
                             r, dev_ids[r], g.dev_name.c_str(), g.sm_version,
                             pl.dense_gib[(size_t)r], pl.kv_state_gib[(size_t)r], pl.expert_vram_gib[(size_t)r],
                             full_cfg.expert_hidden_dim / kWorld);
            }
        }
        return true;
    }

    bool check_fabric_fault(std::string& err) {
        uint32_t faults[kWorld] = {0u, 0u};
        for (int r = 0; r < kWorld; ++r) {
            cudaSetDevice(dev_ids[r]);
            if (cudaMemcpy(&faults[r], &fabric.state[r]->fault, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "TP2 failed to read collective fault status";
                return false;
            }
        }
        if (faults[0] || faults[1]) {
            err = "TP2 collective timeout/fault detected on peer link (reload required)";
            return false;
        }
        return true;
    }

    void reset_state(NcEngine& root) {
        root.cur_pos_ = 0;
        root.active_tokens_.clear();
        if (root.impl_->suffix_drafter) {
            root.impl_->suffix_drafter->reset();
            root.impl_->suffix_synced_len = 0;
        }
        root.impl_->mtp_accept_ema = 0.70;
        root.impl_->mtp_eff_depth = root.opts_.mtp_depth;
        root.impl_->mtp_cooldown = 0;
        std::string ignore_err;
        (void)run_both([&](int r, std::string&) -> bool {
            ranks[r].reset_state();
            return true;
        }, ignore_err);
    }

    bool save_prefix_checkpoint(NcEngine& root) {
        bool ok0 = false, ok1 = false;
        std::string ignore_err;
        (void)run_both([&](int r, std::string&) -> bool {
            bool res = ranks[r].save_prefix_checkpoint();
            if (r == 0) ok0 = res; else ok1 = res;
            return true;
        }, ignore_err);
        (void)root;
        return ok0 && ok1;
    }

    int reuse_prefix(NcEngine& root, const int* token_ids, int prompt_len, std::string& err) {
        int res[kWorld] = {0, 0};
        if (!run_both([&](int r, std::string& lerr) -> bool {
            res[r] = ranks[r].reuse_prefix(token_ids, prompt_len, lerr);
            return res[r] >= 0;
        }, err)) {
            reset_state(root);
            return -1;
        }
        if (res[0] != res[1]) {
            reset_state(root);
            return 0;
        }
        root.cur_pos_ = ranks[0].cur_pos_;
        root.active_tokens_ = ranks[0].active_tokens_;
        if (root.impl_->suffix_drafter) {
            root.impl_->suffix_drafter->reset();
            root.impl_->suffix_synced_len = 0;
        }
        root.impl_->mtp_accept_ema = 0.70;
        root.impl_->mtp_eff_depth = root.opts_.mtp_depth;
        root.impl_->mtp_cooldown = 0;
        return res[0];
    }

    // Run one TP2 trunk block pre/mixer/post on rank `r` (called inside CUDA graph capture or eager).
    void rank_block_pre(int r, int bi, int chunk) {
        auto& imp = *ranks[r].impl_;
        auto& g = imp.gpus[0];
        auto& bw = imp.blocks[(size_t)bi];
        const auto& cfg = ranks[r].cfg_;
        const int H = cfg.dim;
        const int R = cfg.num_residuals;
        if (bw.spec.ffn == FfnKind::MOE) {
            nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                 bw.moe.shortcut_pre_norm, g.d_shortcut,
                                 chunk, H, R, cfg.norm_eps, g.stream, false, nullptr);
            imp.queue_moe_router(g, bw.moe, cfg, g.d_shortcut, chunk, nullptr);
            std::string ferr;
            if (!strata::kernels::fitq::fitq_moe_forward_f32(
                    *bw.moe.fitq_moe, *g.fitq_ws, g.d_latent_in_f32,
                    g.d_topk_ids, g.d_topk_wts, g.d_latent_accum,
                    static_cast<uint32_t>(chunk), static_cast<uint32_t>(cfg.num_experts_per_tok),
                    /*accumulate=*/false, g.stream, ferr)) {
                std::fprintf(stderr, "[nc] FATAL TP2 fitq_moe_forward_f32: %s\n", ferr.c_str());
                std::abort();
            }
        }
        nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                             bw.attn_norm, g.d_normed,
                             chunk, H, R, cfg.norm_eps, g.stream, false, nullptr);
    }

    void rank_block_post(int r, int bi, int chunk) {
        auto& imp = *ranks[r].impl_;
        auto& g = imp.gpus[0];
        auto& bw = imp.blocks[(size_t)bi];
        const auto& cfg = ranks[r].cfg_;
        const int H = cfg.dim;
        const int R = cfg.num_residuals;
        const int L = cfg.expert_latent_dim;
        const tp2::Link& link = fabric.link[r];

        tp2::WideEpilogue attn_ep{};
        attn_ep.streams = g.d_streams;
        attn_ep.write = bw.attn_conn.d_write_logit;
        attn_ep.ret = bw.attn_conn.d_ret_logit;
        attn_ep.extra = nullptr;
        attn_ep.max_forget = cfg.wide_max_forget;
        attn_ep.H = H;
        attn_ep.R = R;

        if (bw.spec.ffn == FfnKind::MOE) {
            // Fused single round-trip: reduces BOTH mixer partial [T, H] AND routed MoE partial [T, L]!
            tp2::launch_allreduce_fused_hl(link, g.d_mixer_out, g.d_latent_accum,
                                           nullptr, g.d_latent_accum, chunk, H, L, attn_ep, g.stream);
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, bw.moe.latent_norm, g.d_latent_normed,
                                   chunk, L, cfg.norm_eps, g.stream, nullptr);
            nc_linear(g.cublas, g.d_latent_normed, bw.moe.up_proj, g.d_routed_out,
                      chunk, g.d_fp8_deq, g.stream, nullptr, nullptr, 0);
            nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                 bw.ffn_norm, g.d_ffn_in,
                                 chunk, H, R, cfg.norm_eps, g.stream, false, nullptr);
            imp.queue_moe_shared(g, bw.moe, cfg, g.d_ffn_in, g.d_shared_out, chunk, nullptr);
            if (replicate_shared) {
                nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                              bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                              cfg.wide_max_forget, chunk, H, R, g.stream, false);
            } else {
                tp2::WideEpilogue sh_ep{};
                sh_ep.streams = g.d_streams;
                sh_ep.write = bw.ffn_conn.d_write_logit;
                sh_ep.ret = bw.ffn_conn.d_ret_logit;
                sh_ep.extra = g.d_routed_out;
                sh_ep.max_forget = cfg.wide_max_forget;
                sh_ep.H = H;
                sh_ep.R = R;
                tp2::launch_allreduce_bf16(link, g.d_shared_out, nullptr, chunk, H, sh_ep, g.stream);
            }
            bw.add_streams(g.d_streams, chunk, H, R, g.stream);
        } else if (bw.spec.ffn == FfnKind::DENSE) {
            tp2::launch_allreduce_bf16(link, g.d_mixer_out, nullptr, chunk, H, attn_ep, g.stream);
            nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                 bw.ffn_norm, g.d_ffn_in,
                                 chunk, H, R, cfg.norm_eps, g.stream, false, nullptr);
            nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter,
                      chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg.hidden_dim,
                                     cfg.clamp_scale, g.stream, nullptr, cfg.hidden_dim);
            nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out,
                      chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            tp2::WideEpilogue ffn_ep{};
            ffn_ep.streams = g.d_streams;
            ffn_ep.write = bw.ffn_conn.d_write_logit;
            ffn_ep.ret = bw.ffn_conn.d_ret_logit;
            ffn_ep.extra = nullptr;
            ffn_ep.max_forget = cfg.wide_max_forget;
            ffn_ep.H = H;
            ffn_ep.R = R;
            tp2::launch_allreduce_bf16(link, g.d_ffn_out, nullptr, chunk, H, ffn_ep, g.stream);
            bw.add_streams(g.d_streams, chunk, H, R, g.stream);
        } else {
            tp2::launch_allreduce_bf16(link, g.d_mixer_out, nullptr, chunk, H, attn_ep, g.stream);
            bw.add_streams(g.d_streams, chunk, H, R, g.stream);
        }
    }

    void rank_gdp_full(int r, int bi, int chunk) {
        auto& imp = *ranks[r].impl_;
        auto& g = imp.gpus[0];
        auto& bw = imp.blocks[(size_t)bi];
        rank_block_pre(r, bi, chunk);
        imp.run_gdp_mixer(g, bw.gdp, imp.gdp_states[(size_t)bw.spec.gdp_idx],
                          ranks[r].cfg_, g.d_normed, g.d_mixer_out, chunk, nullptr);
        rank_block_post(r, bi, chunk);
    }

    // Paired TP2 MTP forward (T=1 drafting/boundary or T>1 prefill KV catchup).
    bool run_mtp_batch(NcEngine& root, const int* tok_ids, bool use_saved_last_h, int prev_row_off,
                       int T, bool write_out_h, bool out_to_mtp_x, bool is_speculative_draft,
                       bool with_draft_argmax, std::string& err) {
        if (T <= 0) return true;
        const int H = root.cfg_.dim;
        const int L = root.cfg_.expert_latent_dim;
        const bool has_sc = (ranks[0].impl_->mtp.moe.shortcut_pre_norm != nullptr) && root.cfg_.mtp_shortcut_moe;
        const bool graph_mtp = (root.impl_->seg_graphs_on && T == 1);

        // Stage embeddings on both ranks' streams.
        if (!run_both([&](int r, std::string& err) -> bool {
            auto& imp = *ranks[r].impl_;
            auto& g = imp.gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            imp.stage_token_embeddings(tok_ids, T, H, root.cfg_.vocab_size, imp.h_emb_stage);
            NC_CUDA_CHECK(cudaMemcpyAsync(g.d_emb_in, imp.h_emb_stage, (size_t)T * H * 2u, cudaMemcpyHostToDevice, g.stream));
            return true;
        }, err)) return false;

        auto prev_ptr = [&](int r) -> const __nv_bfloat16* {
            auto& g = ranks[r].impl_->gpus[0];
            return use_saved_last_h ? g.d_saved_last_h : (g.d_final_h + (size_t)prev_row_off * H);
        };
        auto out_ptr = [&](int r) -> __nv_bfloat16* {
            if (!write_out_h) return nullptr;
            auto& g = ranks[r].impl_->gpus[0];
            return out_to_mtp_x ? g.d_mtp_x : g.d_final_h;
        };

        auto pre_dsa = [&](int r) {
            auto& imp = *ranks[r].impl_;
            auto& g = imp.gpus[0];
            auto& m = imp.mtp;
            const auto& cfg = ranks[r].cfg_;
            nc_rmsnorm_bf16(g.d_emb_in, m.norm_e, g.d_normed, T, H, cfg.norm_eps, g.stream);
            nc_rmsnorm_bf16(prev_ptr(r), m.norm_h, g.d_ffn_in, T, H, cfg.norm_eps, g.stream);
            nc_concat_bf16(g.d_normed, g.d_ffn_in, g.d_mtp_concat, T, H, g.stream);
            nc_linear(g.cublas, g.d_mtp_concat, m.linear, g.d_mtp_x, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            cudaMemcpyAsync(g.d_mtp_res, g.d_mtp_x, (size_t)T * H * 2u, cudaMemcpyDeviceToDevice, g.stream);
            nc_rmsnorm_bf16(g.d_mtp_x, m.attn_norm, g.d_normed, T, H, cfg.norm_eps, g.stream);
            if (has_sc) {
                nc_rmsnorm_bf16(g.d_mtp_res, m.moe.shortcut_pre_norm, g.d_shortcut, T, H, cfg.norm_eps, g.stream);
                imp.queue_moe_router(g, m.moe, cfg, g.d_shortcut, T, nullptr);
                std::string ferr;
                if (!strata::kernels::fitq::fitq_moe_forward_f32(
                        *m.moe.fitq_moe, *g.fitq_ws, g.d_latent_in_f32,
                        g.d_topk_ids, g.d_topk_wts, g.d_latent_accum,
                        static_cast<uint32_t>(T), static_cast<uint32_t>(cfg.num_experts_per_tok),
                        /*accumulate=*/false, g.stream, ferr)) {
                    std::fprintf(stderr, "[nc] FATAL TP2 MTP fitq_moe_forward_f32: %s\n", ferr.c_str());
                    std::abort();
                }
            }
        };

        auto post_dsa = [&](int r) {
            auto& imp = *ranks[r].impl_;
            auto& g = imp.gpus[0];
            auto& m = imp.mtp;
            const auto& cfg = ranks[r].cfg_;
            const tp2::Link& link = fabric.link[r];
            tp2::WideEpilogue no_ep{};
            if (has_sc) {
                tp2::launch_allreduce_fused_hl(link, g.d_mixer_out, g.d_latent_accum,
                                               g.d_mixer_out, g.d_latent_accum, T, H, L, no_ep, g.stream);
            } else {
                tp2::launch_allreduce_bf16(link, g.d_mixer_out, g.d_mixer_out, T, H, no_ep, g.stream);
            }
            nc_add_bf16(g.d_mtp_res, g.d_mixer_out, g.d_mtp_res, (int64_t)T * H, g.stream);
            nc_rmsnorm_bf16(g.d_mtp_res, m.ffn_norm, g.d_ffn_in, T, H, cfg.norm_eps, g.stream);
            if (!has_sc) {
                imp.queue_moe_router(g, m.moe, cfg, g.d_ffn_in, T, nullptr);
                std::string ferr;
                if (!strata::kernels::fitq::fitq_moe_forward_f32(
                        *m.moe.fitq_moe, *g.fitq_ws, g.d_latent_in_f32,
                        g.d_topk_ids, g.d_topk_wts, g.d_latent_accum,
                        static_cast<uint32_t>(T), static_cast<uint32_t>(cfg.num_experts_per_tok),
                        /*accumulate=*/false, g.stream, ferr)) {
                    std::fprintf(stderr, "[nc] FATAL TP2 MTP fitq_moe_forward_f32: %s\n", ferr.c_str());
                    std::abort();
                }
                tp2::launch_allreduce_f32(link, g.d_latent_accum, g.d_latent_accum, T, L, g.stream);
            }
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.moe.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, nullptr);
            nc_linear(g.cublas, g.d_latent_normed, m.moe.up_proj, g.d_routed_out, T, g.d_fp8_deq, g.stream, nullptr, nullptr, 0);
            imp.queue_moe_shared(g, m.moe, cfg, g.d_ffn_in, g.d_shared_out, T, nullptr);
            if (!replicate_shared) {
                tp2::launch_allreduce_bf16(link, g.d_shared_out, g.d_shared_out, T, H, no_ep, g.stream);
            }
            nc_add_bf16(g.d_routed_out, g.d_shared_out, g.d_ffn_out, (int64_t)T * H, g.stream);
            nc_add_bf16(g.d_mtp_res, g.d_ffn_out, g.d_mtp_res, (int64_t)T * H, g.stream);
            __nv_bfloat16* oh = out_ptr(r);
            if (oh != nullptr) {
                nc_rmsnorm_bf16(g.d_mtp_res, m.final_norm, oh, T, H, cfg.norm_eps, g.stream);
                if (with_draft_argmax) {
                    nc_linear_f32(g.cublas, oh, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    nc_argmax_f32(g.d_logits, vocab_half, g.d_argmax_id, g.d_argmax_val, g.stream);
                    tp2::launch_argmax_merge(link, g.d_argmax_id, g.d_argmax_val, 1, r * vocab_half,
                                             g.d_argmax_id, g.d_argmax_val, g.stream);
                }
            }
        };

        if (graph_mtp && prev_row_off == 0) {
            const uint64_t pre_key = (0x20ull << 32) | (uint64_t)(use_saved_last_h ? 0 : 1) | ((uint64_t)(has_sc ? 1 : 0) << 4);
            if (!run_paired_segment(pre_key, pre_dsa, err)) return false;
        } else {
            if (!run_both([&](int r, std::string& err) -> bool {
                NC_CUDA_CHECK(cudaSetDevice(dev_ids[r]));
                pre_dsa(r);
                return true;
            }, err)) return false;
        }

        const int mtp_pos = ranks[0].impl_->mtp.pos;
        if (!run_both([&](int r, std::string& err) -> bool {
            auto& imp = *ranks[r].impl_;
            auto& g = imp.gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            imp.prefix_kv.on_mtp_write(imp.mtp.pos, tok_ids, T, is_speculative_draft, imp.checkpoints);
            imp.run_dsa_mixer(g, imp.mtp.dsa, imp.mtp.cache, ranks[r].cfg_, g.d_normed, g.d_mixer_out, mtp_pos, T);
            imp.mtp.pos += T;
            return true;
        }, err)) return false;

        if (graph_mtp) {
            const int out_tag = !write_out_h ? 0 : (out_to_mtp_x ? 2 : 1);
            const uint64_t post_key = (0x30ull << 32) | (uint64_t)out_tag |
                                      ((uint64_t)(has_sc ? 1 : 0) << 4) |
                                      ((uint64_t)(with_draft_argmax ? 1 : 0) << 8);
            if (!run_paired_segment(post_key, post_dsa, err)) return false;
        } else {
            if (!run_both([&](int r, std::string& err) -> bool {
                NC_CUDA_CHECK(cudaSetDevice(dev_ids[r]));
                post_dsa(r);
                return true;
            }, err)) return false;
        }

        root.stats_.total_expert_lookups += (uint64_t)T * (uint64_t)root.cfg_.num_experts_per_tok;
        root.stats_.vram_expert_hits += (uint64_t)T * (uint64_t)root.cfg_.num_experts_per_tok;
        return true;
    }

    bool forward_input_impl(NcEngine& root, const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits, std::vector<float>* out_last_logits,
                            int* out_greedy_id, std::string& err) {
        if (T <= 0) return true;
        if (!token_ids && !emb_bf16) {
            err = "forward_input_impl: both token_ids and emb_bf16 are null";
            return false;
        }
        if (root.cur_pos_ + T > root.opts_.max_ctx) {
            err = "context overflow: pos=" + std::to_string(root.cur_pos_) + " + T=" + std::to_string(T) +
                  " > max_ctx=" + std::to_string(root.opts_.max_ctx);
            return false;
        }

        const int H = root.cfg_.dim;
        const int R = root.cfg_.num_residuals;
        const int n_blocks = root.cfg_.num_blocks();
        const bool do_dump = !root.opts_.dump_taps_dir.empty() && !root.impl_->taps_dumped;

        // Precompute DSA block indices once for maximal merged CUDA-graph segments.
        std::vector<int> dsa_idx;
        for (int b = 0; b < n_blocks; ++b) {
            if (root.cfg_.blocks[(size_t)b].mixer == MixerKind::DSA_MQA) dsa_idx.push_back(b);
        }

        int done = 0;
        while (done < T) {
            const int chunk = std::min(T - done, root.opts_.max_chunk);
            const bool is_last_chunk = (done + chunk == T);
            const int cur_pos = root.cur_pos_;

            // Ensure elastic KV capacity & stage embeddings onto both GPUs concurrently.
            if (!run_both([&](int r, std::string& err) -> bool {
                auto& e = ranks[r];
                auto& imp = *e.impl_;
                auto& g = imp.gpus[0];
                if (!imp.ensure_kv_mapped(cur_pos + chunk, e.cfg_, e.opts_, e.stats_, err)) return false;
                imp.prefix_kv.on_trunk_write(cur_pos, token_ids ? (token_ids + done) : nullptr, chunk, imp.checkpoints);
                if (token_ids) {
                    imp.stage_token_embeddings(token_ids + done, chunk, H, root.cfg_.vocab_size, imp.h_emb_stage);
                } else {
                    std::memcpy(imp.h_emb_stage, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
                }
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                NC_CUDA_CHECK(cudaMemcpyAsync(g.d_emb_in, imp.h_emb_stage, (size_t)chunk * H * 2u, cudaMemcpyHostToDevice, g.stream));
                nc_embed_to_wide_streams(g.d_emb_in, g.d_streams, chunk, H, R, g.stream);
                return true;
            }, err)) return false;

            const bool use_merged_graphs = (root.impl_->seg_graphs_on && chunk <= 6 && !do_dump);
            if (use_merged_graphs) {
                const size_t n_segs = dsa_idx.size() + 1u;
                for (size_t seg = 0u; seg < n_segs; ++seg) {
                    const int prev_dsa = (seg > 0u) ? dsa_idx[seg - 1u] : -1;
                    const int next_dsa = (seg < dsa_idx.size()) ? dsa_idx[seg] : -1;
                    const int gdp_lo = (prev_dsa >= 0) ? (prev_dsa + 1) : 0;
                    const int gdp_hi = (next_dsa >= 0) ? next_dsa : n_blocks;
                    const uint64_t key = (0x10ull << 32) | ((uint64_t)seg << 20) |
                                         ((uint64_t)chunk << 8) | ((uint64_t)(root.impl_->record_gdp_hist ? 1 : 0));
                    auto seg_body = [&](int r) {
                        if (prev_dsa >= 0) rank_block_post(r, prev_dsa, chunk);
                        for (int bi = gdp_lo; bi < gdp_hi; ++bi) rank_gdp_full(r, bi, chunk);
                        if (next_dsa >= 0) rank_block_pre(r, next_dsa, chunk);
                    };
                    if (!run_paired_segment(key, seg_body, err)) return false;
                    if (next_dsa >= 0) {
                        if (!run_both([&](int r, std::string& err) -> bool {
                            auto& imp = *ranks[r].impl_;
                            auto& g = imp.gpus[0];
                            auto& bw = imp.blocks[(size_t)next_dsa];
                            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                            imp.run_dsa_mixer(g, bw.dsa, imp.dsa_caches[(size_t)bw.spec.dsa_idx],
                                              ranks[r].cfg_, g.d_normed, g.d_mixer_out, cur_pos, chunk, nullptr);
                            return true;
                        }, err)) return false;
                    }
                }
            } else {
                if (!run_both([&](int r, std::string& err) -> bool {
                    auto& imp = *ranks[r].impl_;
                    auto& g = imp.gpus[0];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    for (int bi = 0; bi < n_blocks; ++bi) {
                        auto& bw = imp.blocks[(size_t)bi];
                        rank_block_pre(r, bi, chunk);
                        if (bw.spec.mixer == MixerKind::GDP) {
                            imp.run_gdp_mixer(g, bw.gdp, imp.gdp_states[(size_t)bw.spec.gdp_idx],
                                              ranks[r].cfg_, g.d_normed, g.d_mixer_out, chunk, nullptr);
                        } else {
                            imp.run_dsa_mixer(g, bw.dsa, imp.dsa_caches[(size_t)bw.spec.dsa_idx],
                                              ranks[r].cfg_, g.d_normed, g.d_mixer_out, cur_pos, chunk, nullptr);
                        }
                        rank_block_post(r, bi, chunk);
                        if (do_dump && r == 0 && done == 0 && (bi <= 5 || bi == n_blocks - 1)) {
                            std::filesystem::create_directories(root.opts_.dump_taps_dir);
                            char fn[256];
                            std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", root.opts_.dump_taps_dir.c_str(), bi);
                            imp.dump_f32_device(0, g.d_streams, (size_t)chunk * R * H, fn);
                        }
                    }
                    return true;
                }, err)) return false;
            }

            root.stats_.total_expert_lookups += (uint64_t)chunk * (uint64_t)root.cfg_.num_moe_layers * (uint64_t)root.cfg_.num_experts_per_tok;
            root.stats_.vram_expert_hits += (uint64_t)chunk * (uint64_t)root.cfg_.num_moe_layers * (uint64_t)root.cfg_.num_experts_per_tok;

            const bool had_prev = (cur_pos > 0);
            root.cur_pos_ += chunk;
            for (int r = 0; r < kWorld; ++r) ranks[r].cur_pos_ = root.cur_pos_;

            // Final readout + RMSNorm on both ranks.
            if (!run_both([&](int r, std::string& err) -> bool {
                auto& imp = *ranks[r].impl_;
                auto& g = imp.gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                nc_wide_read_rmsnorm(g.d_streams, g.d_readout_logit, g.d_final_norm_w, g.d_final_h,
                                     chunk, H, R, root.cfg_.norm_eps, g.stream, false, nullptr);
                return true;
            }, err)) return false;

            // Populate MTP KV cache during prefill / single-step when MTP is enabled.
            if (token_ids && root.impl_->mtp.loaded) {
                if ((done > 0 || had_prev) && ranks[0].impl_->mtp.pos < root.opts_.max_ctx) {
                    if (!run_mtp_batch(root, token_ids + done, true, 0, 1, false, false, false, false, err)) return false;
                }
                if (chunk > 1) {
                    const int mtp_batch = std::min(chunk - 1, root.opts_.max_ctx - ranks[0].impl_->mtp.pos);
                    if (mtp_batch > 0) {
                        if (!run_mtp_batch(root, token_ids + done + 1, false, 0, mtp_batch, false, false, false, false, err)) return false;
                    }
                }
            }

            // Save last trunk hidden state on both ranks.
            if (!run_both([&](int r, std::string& err) -> bool {
                auto& g = ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                const __nv_bfloat16* last_h = g.d_final_h + (size_t)(chunk - 1) * H;
                NC_CUDA_CHECK(cudaMemcpyAsync(g.d_saved_last_h, last_h, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream));
                return true;
            }, err)) return false;

            done += chunk;
            for (int ci = 0; ci < chunk; ++ci) {
                const int tok = token_ids ? token_ids[done - chunk + ci] : -1;
                root.active_tokens_.push_back(tok);
                ranks[0].active_tokens_.push_back(tok);
                ranks[1].active_tokens_.push_back(tok);
            }

            if (is_last_chunk) {
                if (do_dump) {
                    ranks[0].impl_->dump_bf16_as_f32_device(0, ranks[0].impl_->gpus[0].d_final_h,
                                                            (size_t)chunk * H, root.opts_.dump_taps_dir + "/final_norm.bin");
                    root.impl_->taps_dumped = true;
                }
                if (need_full_logits || out_greedy_id != nullptr) {
                    if (!run_both([&](int r, std::string& err) -> bool {
                        auto& g = ranks[r].impl_->gpus[0];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        const __nv_bfloat16* last_h = g.d_final_h + (size_t)(chunk - 1) * H;
                        nc_linear_f32(g.cublas, last_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                        if (!need_full_logits && out_greedy_id != nullptr) {
                            nc_argmax_f32(g.d_logits, vocab_half, g.d_argmax_id, g.d_argmax_val, g.stream);
                            tp2::launch_argmax_merge(fabric.link[r], g.d_argmax_id, g.d_argmax_val, 1, r * vocab_half,
                                                     g.d_argmax_id, g.d_argmax_val, g.stream);
                        }
                        return true;
                    }, err)) return false;
                }

                if (need_full_logits && out_last_logits) {
                    out_last_logits->resize((size_t)root.cfg_.vocab_size);
                    if (!run_both([&](int r, std::string& err) -> bool {
                        auto& g = ranks[r].impl_->gpus[0];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data() + (size_t)r * vocab_half,
                                                      g.d_logits, (size_t)vocab_half * sizeof(float),
                                                      cudaMemcpyDeviceToHost, g.stream));
                        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                        return true;
                    }, err)) return false;
                    if (!check_fabric_fault(err)) return false;
                    if (out_greedy_id) {
                        int best = 0;
                        float bv = (*out_last_logits)[0];
                        for (int i = 1; i < root.cfg_.vocab_size; ++i) {
                            if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                        }
                        *out_greedy_id = best;
                    }
                } else if (out_greedy_id) {
                    int32_t winner = 0;
                    if (!run_both([&](int r, std::string& err) -> bool {
                        auto& g = ranks[r].impl_->gpus[0];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        if (r == 0) {
                            NC_CUDA_CHECK(cudaMemcpyAsync(&winner, g.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream));
                        }
                        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                        return true;
                    }, err)) return false;
                    if (!check_fabric_fault(err)) return false;
                    *out_greedy_id = winner;
                } else if (!root.impl_->defer_final_sync) {
                    if (!run_both([&](int r, std::string& err) -> bool {
                        auto& g = ranks[r].impl_->gpus[0];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                        return true;
                    }, err)) return false;
                    if (!check_fabric_fault(err)) return false;
                }
            }
        }
        return true;
    }

    bool forward_and_sample(NcEngine& root, const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err) {
        if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
        if (temp <= 0.0f) {
            return forward_input_impl(root, token_ids, nullptr, T, false, nullptr, out_id, err);
        }
        std::vector<float> logits;
        if (!forward_input_impl(root, token_ids, nullptr, T, true, &logits, nullptr, err)) return false;
        NcSamplingParams sp{};
        sp.temp = temp;
        sp.top_p = top_p;
        sp.min_p = min_p;
        sp.top_k = top_k;
        std::mt19937_64 rgen(rng_seed);
        *out_id = nc_sample_logits(logits.data(), (int)logits.size(), sp, rgen);
        return true;
    }

    bool step_mtp_impl(NcEngine& root, int last_token, int depth, const NcSamplingParams* sp,
                       std::mt19937_64* rng, std::vector<int>& out_tokens, std::string& err,
                       int max_drafts, tundra::core::ReasoningGate* cvec_gate) {
        out_tokens.clear();
        const int draft_cap = (max_drafts >= 0) ? std::min(5, max_drafts) : 5;
        const int hard_cap = std::min(draft_cap, std::max(0, root.opts_.max_ctx - root.cur_pos_ - 1));
        depth = std::min(depth, hard_cap);
        const int lookup_cap = std::min(hard_cap, nc_max_verify_drafts(root.opts_.lookup_max_t, root.opts_.max_chunk));
        const bool have_lookup = (root.impl_->suffix_drafter && root.opts_.lookup_min_match > 0 && lookup_cap >= 1);
        depth = nc_max_verify_drafts(depth, root.opts_.max_chunk);
        int req_depth = depth;
        if (root.opts_.mtp_adaptive && root.impl_->mtp.loaded && depth > 1) {
            req_depth = std::clamp(root.impl_->mtp_eff_depth, 0, depth);
            if (req_depth == 0) {
                if (++root.impl_->mtp_cooldown >= 16) {
                    root.impl_->mtp_cooldown = 0;
                    req_depth = 1;
                }
            }
        }
        if ((!root.impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!forward_input_impl(root, &last_token, nullptr, 1, true, &lg, nullptr, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!forward_input_impl(root, &last_token, nullptr, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        }

        const int H = root.cfg_.dim;
        const int saved_pos = root.cur_pos_;
        const int saved_mtp_pos = ranks[0].impl_->mtp.pos;

        std::vector<int> draft_ids;
        bool used_lookup = false;
        if (have_lookup) {
            root.impl_->sync_suffix_and_append(root.active_tokens_, last_token);
            const int max_l = std::clamp(lookup_cap, 1, 5);
            int32_t lbuf[5] = {};
            const int ln = root.impl_->suffix_drafter->propose(max_l, lbuf);
            const int min_accept_len = (root.impl_->mtp.loaded && depth >= 2) ? 2 : 1;
            if (ln >= min_accept_len && saved_pos + 1 + ln < root.opts_.max_ctx) {
                draft_ids.reserve((size_t)ln);
                for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
                used_lookup = true;
            }
        }

        if (!used_lookup) {
            if (!root.impl_->mtp.loaded || req_depth <= 0) {
                int nxt = 0;
                if (sp) {
                    std::vector<float> lg;
                    if (!forward_input_impl(root, &last_token, nullptr, 1, true, &lg, nullptr, err)) return false;
                    nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
                } else if (!forward_input_impl(root, &last_token, nullptr, 1, false, nullptr, &nxt, err)) {
                    return false;
                }
                out_tokens.push_back(nxt);
                return true;
            }
            // 1. Draft req_depth tokens sequentially via TP2 MTP head (vocab-sharded lm_head!).
            const int need_mtp_kv = std::min(root.opts_.max_ctx, std::max(root.cur_pos_, saved_mtp_pos) + req_depth + 1);
            if (!run_both([&](int r, std::string& lerr) -> bool {
                return ranks[r].impl_->ensure_kv_mapped(need_mtp_kv, ranks[r].cfg_, ranks[r].opts_, ranks[r].stats_, lerr);
            }, err)) return false;

            draft_ids.reserve((size_t)req_depth);
            int cur_tok = last_token;
            for (int d = 0; d < req_depth; ++d) {
                if (ranks[0].impl_->mtp.pos >= root.opts_.max_ctx) break;
                if (!run_mtp_batch(root, &cur_tok, /*use_saved_last_h=*/(d == 0), 0, 1,
                                   /*write_out_h=*/true, /*out_to_mtp_x=*/false,
                                   /*is_speculative_draft=*/(d > 0), /*with_draft_argmax=*/true, err)) {
                    return false;
                }
                int32_t pred = 0;
                if (!run_both([&](int r, std::string& err) -> bool {
                    auto& g = ranks[r].impl_->gpus[0];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    if (r == 0) {
                        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, g.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream));
                    }
                    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                    return true;
                }, err)) return false;
                draft_ids.push_back(pred);
                cur_tok = pred;
            }
        }

        // 2. Single batched TP2 trunk verify pass on [last_token, draft_0, ..., draft_{k-1}].
        if (used_lookup && root.impl_->mtp.loaded) {
            if (!run_both([&](int r, std::string& err) -> bool {
                auto& g = ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                NC_CUDA_CHECK(cudaMemcpyAsync(g.d_mtp_x, g.d_saved_last_h, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream));
                return true;
            }, err)) return false;
        }
        const bool old_mtp_flag = root.impl_->mtp.loaded;
        root.impl_->mtp.loaded = false;
        root.impl_->record_gdp_hist = true;
        for (int r = 0; r < kWorld; ++r) ranks[r].impl_->record_gdp_hist = true;

        std::vector<int> verify_in;
        verify_in.push_back(last_token);
        for (int d : draft_ids) verify_in.push_back(d);
        const int Vlen = (int)verify_in.size();

        if (cvec_gate && cvec_gate->enabled() && root.impl_->additive_cvec.loaded()) {
            std::vector<float> vscales((size_t)Vlen, 0.0f);
            cvec_gate->fill_verify_scales(verify_in.data(), Vlen, vscales.data(), false);
            root.set_additive_cvec_row_scales(vscales.data(), Vlen);
        }

        root.impl_->defer_final_sync = true;
        const bool ok = forward_input_impl(root, verify_in.data(), nullptr, Vlen, false, nullptr, nullptr, err);
        root.impl_->defer_final_sync = false;
        root.impl_->record_gdp_hist = false;
        for (int r = 0; r < kWorld; ++r) ranks[r].impl_->record_gdp_hist = false;
        root.impl_->mtp.loaded = old_mtp_flag;
        if (!ok) return false;

        // 3. Batched vocab-sharded lm_head over Vlen rows in parallel across both GPUs.
        if (!run_both([&](int r, std::string& err) -> bool {
            auto& g = ranks[r].impl_->gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, Vlen, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            if (!sp) {
                for (int i = 0; i < Vlen; ++i) {
                    nc_argmax_f32(g.d_logits + (size_t)i * vocab_half, vocab_half,
                                  g.d_argmax_id + i, g.d_argmax_val + i, g.stream);
                }
                tp2::launch_argmax_merge(fabric.link[r], g.d_argmax_id, g.d_argmax_val, Vlen, r * vocab_half,
                                         g.d_argmax_id, g.d_argmax_val, g.stream);
            }
            return true;
        }, err)) return false;

        int accepted = 0;
        if (!sp) {
            std::vector<int32_t> target_ids((size_t)Vlen, 0);
            if (!run_both([&](int r, std::string& err) -> bool {
                auto& g = ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (r == 0) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), g.d_argmax_id,
                                                  (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream));
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                return true;
            }, err)) return false;
            if (!check_fabric_fault(err)) return false;

            for (int d = 0; d < (int)draft_ids.size(); ++d) {
                if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                    out_tokens.push_back(draft_ids[(size_t)d]);
                    accepted++;
                } else {
                    out_tokens.push_back(target_ids[(size_t)d]);
                    break;
                }
            }
            if (accepted == (int)draft_ids.size()) {
                out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
            }
        } else {
            const int V = root.cfg_.vocab_size;
            std::vector<float>& row = root.impl_->h_spec_logits;
            row.resize((size_t)V);
            std::string copy_err;
            auto target_logits = [&](int i) -> const float* {
                if (!run_both([&](int r, std::string& err) -> bool {
                    auto& g = ranks[r].impl_->gpus[0];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    NC_CUDA_CHECK(cudaMemcpyAsync(row.data() + (size_t)r * vocab_half,
                                                  g.d_logits + (size_t)i * vocab_half,
                                                  (size_t)vocab_half * sizeof(float),
                                                  cudaMemcpyDeviceToHost, g.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                    return true;
                }, copy_err)) return nullptr;
                return row.data();
            };
            accepted = nc_spec_verify_drafts(draft_ids, V, *sp, target_logits, *rng, out_tokens);
            if (accepted < 0) {
                err = "TP2 MTP speculative sampling: logits copy failed: " + copy_err;
                return false;
            }
            if (!check_fabric_fault(err)) return false;
        }

        if (used_lookup) {
            root.impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
            root.stats_.lookup_drafted += (uint64_t)draft_ids.size();
            root.stats_.lookup_accepted += (uint64_t)accepted;
            root.stats_.lookup_steps += 1;
        } else {
            root.stats_.mtp_drafted += (uint64_t)draft_ids.size();
            root.stats_.mtp_accepted += (uint64_t)accepted;
            root.stats_.mtp_steps += 1;
            if (root.opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
                const double step_acc = (double)accepted / (double)draft_ids.size();
                root.impl_->mtp_accept_ema = 0.80 * root.impl_->mtp_accept_ema + 0.20 * step_acc;
                if (root.impl_->mtp_accept_ema >= 0.65) {
                    root.impl_->mtp_eff_depth = depth;
                } else if (root.impl_->mtp_accept_ema >= 0.45) {
                    root.impl_->mtp_eff_depth = std::min(depth, 2);
                } else if (root.impl_->mtp_accept_ema >= 0.25) {
                    root.impl_->mtp_eff_depth = 1;
                } else {
                    root.impl_->mtp_eff_depth = 1;
                }
            }
        }

        // 4. Parallel zero-replay on-device GDP rollback on both ranks + MTP KV bookkeeping.
        if (accepted < (int)draft_ids.size()) {
            if (!run_both([&](int r, std::string& err) -> bool {
                auto& e = ranks[r];
                auto& imp = *e.impl_;
                auto& g = imp.gpus[0];
                const auto& rcfg = e.cfg_;
                const size_t q_sz = (size_t)rcfg.gdp_q_dim() * 3u;
                const size_t k_sz = (size_t)rcfg.gdp_k_dim() * 3u;
                const size_t v_sz = (size_t)rcfg.gdp_v_dim() * 3u;
                const size_t s_sz = (size_t)rcfg.gdp_n_v_heads * rcfg.gdp_v_head_dim * rcfg.gdp_qk_head_dim;
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (g.d_rb_desc == nullptr) {
                    std::vector<NcRollbackDesc> descs;
                    for (int b = 0; b < (int)imp.blocks.size(); ++b) {
                        const auto& bw = imp.blocks[(size_t)b];
                        if (bw.spec.mixer != MixerKind::GDP) continue;
                        auto& gs = imp.gdp_states[(size_t)bw.spec.gdp_idx];
                        descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2u)});
                        descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2u)});
                        descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2u)});
                        descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4u)});
                    }
                    if (!descs.empty()) {
                        NcRollbackDesc* d_tmp = nullptr;
                        cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                        if (de == cudaSuccess) {
                            de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                        }
                        if (de != cudaSuccess) {
                            if (d_tmp) cudaFree(d_tmp);
                            err = std::string("TP2 MTP rollback descriptors: ") + cudaGetErrorString(de);
                            return false;
                        }
                        g.d_rb_desc = d_tmp;
                        g.n_rb_desc = (int)descs.size();
                        g.rb_max_bytes = std::max({q_sz * 2u, k_sz * 2u, v_sz * 2u, s_sz * 4u});
                    }
                }
                if (g.n_rb_desc > 0) {
                    nc_rollback_copy(g.d_rb_desc, g.n_rb_desc, accepted, g.rb_max_bytes, g.stream);
                    NC_CUDA_CHECK(cudaGetLastError());
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(g.d_saved_last_h, g.d_final_h + (size_t)accepted * H,
                                              (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream));
                return true;
            }, err)) return false;

            root.cur_pos_ = saved_pos + accepted + 1;
            root.active_tokens_.resize((size_t)root.cur_pos_);
            for (int r = 0; r < kWorld; ++r) {
                ranks[r].cur_pos_ = root.cur_pos_;
                ranks[r].active_tokens_.resize((size_t)root.cur_pos_);
            }
            if (root.impl_->mtp.loaded) {
                if (used_lookup) {
                    if (ranks[0].impl_->mtp.pos < root.opts_.max_ctx) {
                        // Sync MTP with last_token using d_mtp_x (saved pre-verify hidden state).
                        if (!run_both([&](int r, std::string& err) -> bool {
                            auto& g = ranks[r].impl_->gpus[0];
                            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                            NC_CUDA_CHECK(cudaMemcpyAsync(g.d_saved_last_h, g.d_mtp_x, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream));
                            return true;
                        }, err)) return false;
                        if (!run_mtp_batch(root, &last_token, true, 0, 1, false, false, false, false, err)) return false;
                        if (!run_both([&](int r, std::string& err) -> bool {
                            auto& g = ranks[r].impl_->gpus[0];
                            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                            NC_CUDA_CHECK(cudaMemcpyAsync(g.d_saved_last_h, g.d_final_h + (size_t)accepted * H,
                                                          (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream));
                            return true;
                        }, err)) return false;
                    }
                    if (accepted > 0 && ranks[0].impl_->mtp.pos < root.opts_.max_ctx) {
                        const int catchup = std::min(accepted, root.opts_.max_ctx - ranks[0].impl_->mtp.pos);
                        if (!run_mtp_batch(root, draft_ids.data(), false, 0, catchup, false, false, false, false, err)) return false;
                    }
                } else {
                    for (int r = 0; r < kWorld; ++r) ranks[r].impl_->mtp.pos = saved_mtp_pos + accepted + 1;
                }
            }
        } else if (root.impl_->mtp.loaded) {
            if (used_lookup) {
                if (ranks[0].impl_->mtp.pos < root.opts_.max_ctx) {
                    if (!run_both([&](int r, std::string& err) -> bool {
                        auto& g = ranks[r].impl_->gpus[0];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        NC_CUDA_CHECK(cudaMemcpyAsync(g.d_saved_last_h, g.d_mtp_x, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream));
                        return true;
                    }, err)) return false;
                    if (!run_mtp_batch(root, &last_token, true, 0, 1, false, false, false, false, err)) return false;
                    if (!run_both([&](int r, std::string& err) -> bool {
                        auto& g = ranks[r].impl_->gpus[0];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        NC_CUDA_CHECK(cudaMemcpyAsync(g.d_saved_last_h, g.d_final_h + (size_t)accepted * H,
                                                      (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream));
                        return true;
                    }, err)) return false;
                }
                if (accepted > 0 && ranks[0].impl_->mtp.pos < root.opts_.max_ctx) {
                    const int catchup = std::min(accepted, root.opts_.max_ctx - ranks[0].impl_->mtp.pos);
                    if (!run_mtp_batch(root, draft_ids.data(), false, 0, catchup, false, false, false, false, err)) return false;
                }
            } else {
                for (int r = 0; r < kWorld; ++r) ranks[r].impl_->mtp.pos = saved_mtp_pos + accepted;
                if (ranks[0].impl_->mtp.pos < root.opts_.max_ctx && accepted > 0) {
                    if (!run_mtp_batch(root, &draft_ids.back(), false, accepted - 1, 1,
                                       /*write_out_h=*/true, /*out_to_mtp_x=*/true,
                                       /*is_speculative_draft=*/false, /*with_draft_argmax=*/false, err)) return false;
                }
            }
        }
        return true;
    }
};

#else
struct NcEngine::Tp2 {};
#endif  // STRATA_FITQ_HAVE_CUDA
