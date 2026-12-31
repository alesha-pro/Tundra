// Shared line protocol. Included inside the CLI anonymous namespace.
bool parse_i32_safe(const std::string& s, int& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
    out = (int)v;
    return true;
}

bool parse_u64_safe(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) return false;
    out = (uint64_t)v;
    return true;
}

bool parse_f32_safe(const std::string& s, float& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int v = 0;
        if (!item.empty() && parse_i32_safe(item, v)) out.push_back(v);
    }
    return out;
}

bool parse_csv_ints_strict(const std::string& s, std::vector<int>& out) {
    out.clear();
    if (s.empty()) return false;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        int v = 0;
        if (!parse_i32_safe(item, v)) return false;
        out.push_back(v);
    }
    return !out.empty();
}

// Shared with MTP speculative sampling (nc_sampling.hpp), so both draw from exactly the same distribution.
int sample_logits(const std::vector<float>& logits, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return nc_sample_logits(logits.data(), (int)logits.size(), NcSamplingParams{temp, top_p, min_p, top_k}, rng);
}

int run_serve(NcEngine& eng, const NcEngineOpts& opts, bool prompt_cache = true) {
    const auto& cfg = eng.config();
    const auto& pl  = eng.placement();
    const int total_gpu_experts = pl.total_vram_experts + pl.total_peer_experts;
    double total_expert_vram_gib = pl.peer_expert_vram_gib;
    for (double g : pl.expert_vram_gib) total_expert_vram_gib += g;
    const int expert_cache_mib = (int)std::llround(total_expert_vram_gib * 1024.0);
    if (const auto* cv = eng.additive_cvec_data()) {
        tundra::core::ReasoningGate init_gate;
        const float eff_scale = opts.cvec_scale_explicit ? opts.cvec_scale : cv->resolved_default_scale();
        const int eff_start = opts.cvec_start_explicit ? opts.cvec_start : cv->resolved_default_start();
        const auto eff_gate = opts.cvec_gate_explicit ? opts.cvec_gate : cv->resolved_default_gate();
        const int eff_deadline = opts.cvec_deadline_explicit ? opts.cvec_deadline : cv->resolved_default_deadline();
        float init_alpha = 0.0f;
        std::string aerr;
        (void)cv->compute_effective_alpha(eff_scale, opts.cvec_scale_explicit, init_alpha, aerr);
        init_gate.configure(tundra::core::ReasoningDialect::MistralThink, eff_gate,
                            eff_scale, init_alpha,
                            eff_start, eff_deadline, true, cv->resolved_default_ramp());
        init_gate.set_delimiters(TekkenTokenizer::ID_THINK, TekkenTokenizer::ID_THINK_END);
        init_gate.apply_metadata_delimiters(*cv);
        init_gate.log_loaded("nemochonk", *cv);
    }
    const std::string lora_info = eng.info_lora_adapters();
    std::printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=%d blocks=%d vocab=%d chunk=%d "
                "vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=%d lora_count=%zu%s%s%s\n",
                pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, eng.max_chunk(),
                total_gpu_experts, pl.total_moe_experts,
                total_gpu_experts, pl.total_moe_experts, expert_cache_mib,
                (int)pl.mtp_loaded, (int)eng.has_mmproj(),
                eng.lora_loaded_count(),
                lora_info.empty() ? "" : " lora_adapters=",
                lora_info.c_str(),
                eng.lora_loaded_count() > 0u ? " lora_dynamic_scales=1" : "");
    std::printf("READY %d stop hold\n", eng.max_ctx());
    std::fflush(stdout);

    struct ServeCmd {
        uint64_t seq = 0;
        std::string line;
    };
    struct ServeStdinQueue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<ServeCmd> cmds;
        bool eof = false;
        std::atomic<uint64_t> gen_seq{0};
        std::atomic<uint64_t> stop_seq{0};
        std::atomic<bool> stop_requested{false};
        std::atomic<bool> quit_requested{false};
    } sq;

    std::thread stdin_thread([&sq]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                continue;
            }
            if (ln == "QUIT" || ln == "EXIT") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                sq.quit_requested.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(sq.mu);
                    sq.cmds.push_back({0, std::move(ln)});
                }
                sq.cv.notify_one();
                break;
            }
            uint64_t seq = 0;
            if (ln.rfind("GEN ", 0) == 0) {
                seq = sq.gen_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
            }
            {
                std::lock_guard<std::mutex> lk(sq.mu);
                sq.cmds.push_back({seq, std::move(ln)});
            }
            sq.cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(sq.mu);
            sq.eof = true;
        }
        sq.cv.notify_all();
    });

    for (;;) {
        ServeCmd cmd;
        {
            std::unique_lock<std::mutex> lk(sq.mu);
            sq.cv.wait(lk, [&]() { return !sq.cmds.empty() || sq.eof; });
            if (sq.cmds.empty()) break;
            cmd = std::move(sq.cmds.front());
            sq.cmds.pop_front();
        }

        const std::string& line = cmd.line;
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;

        if (line.rfind("GEN ", 0) == 0) {
            const uint64_t my_seq = cmd.seq;
            sq.stop_requested.store(sq.stop_seq.load(std::memory_order_acquire) >= my_seq,
                                    std::memory_order_release);
            auto is_stopped = [&]() -> bool {
                return sq.quit_requested.load(std::memory_order_acquire) ||
                       sq.stop_seq.load(std::memory_order_acquire) >= my_seq ||
                       sq.stop_requested.load(std::memory_order_acquire);
            };

            std::istringstream iss(line.substr(4));
            std::string max_new_str;
            int max_new = 128;
            if (!(iss >> max_new_str) || !parse_i32_safe(max_new_str, max_new)) {
                std::printf("ERR invalid_max_new\n");
                std::fflush(stdout);
                continue;
            }
            if (max_new < 0) max_new = 0;

            float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
            int top_k = 0;
            int hold_n = -1, hold_id = -1;
            uint64_t seed = 0;
            bool has_seed = false;
            bool prefill_only = false;
            bool req_cache_prompt = true;
            bool req_cvec_disable = false;
            bool req_cvec_scale_set = false;
            float req_cvec_scale = opts.cvec_scale;
            bool req_cvec_start_set = false;
            int req_cvec_start = opts.cvec_start;
            bool req_cvec_gate_set = false;
            tundra::core::CvecGateMode req_cvec_gate = opts.cvec_gate;
            bool req_cvec_deadline_set = false;
            int req_cvec_deadline = opts.cvec_deadline;
            std::string req_cvec_err;
            bool req_lora_scales_set = false;
            std::vector<float> req_lora_scales;
            std::string req_lora_err;
            std::vector<std::string> image_paths;
            std::string tok_csv;
            std::string tok;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    const std::string k = tok.substr(0, eq);
                    const std::string v = tok.substr(eq + 1);
                    if (k == "temperature" || k == "temp") {
                        float fv = temp;
                        if (parse_f32_safe(v, fv)) temp = fv;
                    } else if (k == "top_p") {
                        float fv = top_p;
                        if (parse_f32_safe(v, fv)) top_p = fv;
                    } else if (k == "min_p") {
                        float fv = min_p;
                        if (parse_f32_safe(v, fv)) min_p = fv;
                    } else if (k == "top_k") {
                        int iv = top_k;
                        if (parse_i32_safe(v, iv)) top_k = iv;
                    } else if (k == "seed") {
                        uint64_t uv = 0;
                        if (parse_u64_safe(v, uv)) { seed = uv; has_seed = true; }
                    } else if (k == "prefill") {
                        int iv = 0;
                        if (parse_i32_safe(v, iv) && iv != 0) prefill_only = true;
                    } else if (k == "cache_prompt") {
                        int iv = 1;
                        if (parse_i32_safe(v, iv)) req_cache_prompt = (iv != 0);
                    } else if (k == "cvec") {
                        int iv = 1;
                        if (parse_i32_safe(v, iv)) {
                            req_cvec_disable = (iv == 0);
                        } else if (v == "off" || v == "false" || v == "none") {
                            req_cvec_disable = true;
                        }
                    } else if (k == "cvec_scale") {
                        float fv = 0.0f;
                        if (!tundra::core::parse_cvec_finite_float(v, fv)) {
                            req_cvec_err = "invalid_cvec_scale";
                        } else {
                            req_cvec_scale = fv;
                            req_cvec_scale_set = true;
                        }
                    } else if (k == "cvec_start") {
                        int iv = 0;
                        if (!tundra::core::parse_cvec_nonneg_int(v, iv)) {
                            req_cvec_err = "invalid_cvec_start";
                        } else {
                            req_cvec_start = iv;
                            req_cvec_start_set = true;
                        }
                    } else if (k == "cvec_gate") {
                        tundra::core::CvecGateMode gm = tundra::core::CvecGateMode::Think;
                        if (!tundra::core::parse_cvec_gate(v, gm)) {
                            req_cvec_err = "invalid_cvec_gate";
                        } else {
                            req_cvec_gate = gm;
                            req_cvec_gate_set = true;
                        }
                    } else if (k == "cvec_deadline") {
                        int iv = 0;
                        if (!tundra::core::parse_cvec_nonneg_int(v, iv)) {
                            req_cvec_err = "invalid_cvec_deadline";
                        } else {
                            req_cvec_deadline = iv;
                            req_cvec_deadline_set = true;
                        }
                    } else if (k == "lora_scales") {
                        std::string lerr;
                        if (!tundra::core::parse_lora_scales_delim(v, ',', req_lora_scales, lerr)) {
                            req_lora_err = "invalid_lora_scales";
                        } else {
                            req_lora_scales_set = true;
                        }
                    } else if (k == "image") {
                        image_paths.push_back(nc_decode_serve_path(v));
                    } else if (k == "hold") {
                        nc_parse_serve_hold(v, hold_n, hold_id);
                    }
                    // Ignore unknown key=val gracefully
                } else {
                    tok_csv = tok;
                }
            }
            if (!req_cvec_err.empty()) {
                std::printf("ERR %s\n", req_cvec_err.c_str());
                std::fflush(stdout);
                continue;
            }
            if (!req_lora_err.empty()) {
                std::printf("ERR %s\n", req_lora_err.c_str());
                std::fflush(stdout);
                continue;
            }
            if (req_lora_scales_set) {
                std::string lerr;
                if (!eng.set_lora_scales(req_lora_scales, lerr)) {
                    std::printf("ERR invalid_lora_scales\n");
                    std::fflush(stdout);
                    continue;
                }
            } else if (eng.lora_loaded_count() > 0u) {
                std::string lerr;
                if (!eng.set_lora_scales(eng.lora_default_scales(), lerr)) {
                    std::printf("ERR invalid_lora_scales\n");
                    std::fflush(stdout);
                    continue;
                }
            }
            if (prefill_only) max_new = 0;

            std::vector<int> ids;
            if (!parse_csv_ints_strict(tok_csv, ids)) {
                std::printf("ERR empty_prompt\n");
                std::fflush(stdout);
                continue;
            }
            if ((int)ids.size() > opts.max_ctx) {
                std::printf("ERR prompt_exceeds_ctx\n");
                std::fflush(stdout);
                continue;
            }

            if (is_stopped()) {
                std::printf("DONE 0 %zu 0.00 0.00 stopped 0 0 0 0 0\n", ids.size());
                std::fflush(stdout);
                continue;
            }

            std::string err;
            std::mt19937_64 rng(has_seed ? seed : nc_random_seed());
            std::vector<float> logits;
            int next_id = 0;
            const int step_chunk = std::max(1, eng.max_chunk());
            bool prefill_err = false;
            bool stopped_prefill = false;
            const bool use_cache = prompt_cache && req_cache_prompt;
            int reused = 0;
            size_t effective_prompt_tokens = ids.size();
            double pp_ms = 0.0;

            tundra::core::ReasoningGate cvec_gate;
            if (const auto* cv = eng.additive_cvec_data()) {
                const bool enabled = !req_cvec_disable;
                const bool sc_explicit = req_cvec_scale_set || opts.cvec_scale_explicit;
                const float eff_scale = req_cvec_scale_set
                    ? req_cvec_scale
                    : (opts.cvec_scale_explicit ? opts.cvec_scale : cv->resolved_default_scale());
                const int eff_start = req_cvec_start_set
                    ? req_cvec_start
                    : (opts.cvec_start_explicit ? opts.cvec_start : cv->resolved_default_start());
                const auto eff_gate = req_cvec_gate_set
                    ? req_cvec_gate
                    : (opts.cvec_gate_explicit ? opts.cvec_gate : cv->resolved_default_gate());
                const int eff_deadline = req_cvec_deadline_set
                    ? req_cvec_deadline
                    : (opts.cvec_deadline_explicit ? opts.cvec_deadline : cv->resolved_default_deadline());
                float alpha = 0.0f;
                if (enabled) {
                    std::string aerr;
                    if (!cv->compute_effective_alpha(eff_scale, sc_explicit, alpha, aerr)) {
                        std::printf("ERR invalid_cvec_scale\n");
                        std::fflush(stdout);
                        continue;
                    }
                }
                cvec_gate.configure(tundra::core::ReasoningDialect::MistralThink, eff_gate,
                                    eff_scale, alpha, eff_start, eff_deadline, enabled,
                                    cv->resolved_default_ramp());
                cvec_gate.set_delimiters(TekkenTokenizer::ID_THINK, TekkenTokenizer::ID_THINK_END);
                cvec_gate.apply_metadata_delimiters(*cv);
                cvec_gate.reset(max_new);
                cvec_gate.ingest_prompt(ids.data(), (int)ids.size());
                eng.set_cvec_cache_key(cvec_gate.cache_key(cv->digest));
                eng.set_additive_cvec_uniform_scale(cvec_gate.current_scale(true));
            } else {
                eng.set_cvec_cache_key(0ULL);
            }

            if (!image_paths.empty()) {
                if (!eng.has_mmproj()) {
                    std::printf("ERR no_mmproj\n");
                    std::fflush(stdout);
                    continue;
                }
                std::vector<int> img_pos;
                for (size_t i = 0; i < ids.size(); ++i) {
                    if (ids[i] == TekkenTokenizer::ID_IMG) img_pos.push_back((int)i);
                }
                const bool replace_placeholders = (img_pos.size() == image_paths.size());
                if (!replace_placeholders && !img_pos.empty()) {
                    std::printf("ERR image_count_mismatch\n");
                    std::fflush(stdout);
                    continue;
                }
                int fallback_pos = std::min<int>(1, (int)ids.size());
                if (!replace_placeholders) {
                    for (int i = (int)ids.size() - 1; i >= 0; --i) {
                        if (ids[(size_t)i] == TekkenTokenizer::ID_INST) {
                            fallback_pos = i + 1;
                            break;
                        }
                    }
                }

                struct EncodedImg {
                    std::vector<uint16_t> bf16;
                    int tokens = 0;
                };
                std::vector<EncodedImg> enc_imgs(image_paths.size());
                size_t img_total_tokens = 0;
                bool img_encode_err = false;
                auto t0 = std::chrono::steady_clock::now();
                for (size_t k = 0; k < image_paths.size(); ++k) {
                    if (is_stopped()) {
                        stopped_prefill = true;
                        break;
                    }
                    if (!eng.encode_image_file(image_paths[k], enc_imgs[k].bf16, enc_imgs[k].tokens, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        img_encode_err = true;
                        break;
                    }
                    img_total_tokens += (size_t)enc_imgs[k].tokens + 1; // vision tokens + [IMG_END]
                }
                if (img_encode_err) continue;
                if (stopped_prefill) {
                    pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    std::printf("DONE 0 %zu %.2f 0.00 stopped 0 0 0 0 0\n", ids.size(), pp_ms);
                    std::fflush(stdout);
                    continue;
                }

                effective_prompt_tokens = replace_placeholders
                    ? (ids.size() - img_pos.size() + img_total_tokens)
                    : (ids.size() + img_total_tokens);
                if ((int)effective_prompt_tokens > opts.max_ctx) {
                    std::printf("ERR prompt_exceeds_ctx\n");
                    std::fflush(stdout);
                    continue;
                }

                const int first_img_pos = replace_placeholders ? img_pos[0] : fallback_pos;
                if (use_cache && first_img_pos > 0) {
                    const int reuse_lim = std::min<int>(first_img_pos + 1, (int)ids.size());
                    reused = eng.reuse_prefix(ids.data(), reuse_lim, err);
                    if (reused < 0) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    if (reused > first_img_pos) {
                        eng.reset_state();
                        reused = 0;
                    }
                } else {
                    eng.reset_state();
                    reused = 0;
                }
                if (reused > 0) {
                    std::printf("RESUME %d\n", reused);
                    std::fflush(stdout);
                }

                static const int kImgEndTok = TekkenTokenizer::ID_IMG_END;
                struct PrefillOp {
                    bool is_image = false;
                    const int* ids_ptr = nullptr;
                    const uint16_t* emb_ptr = nullptr;
                    int len = 0;
                };
                std::vector<PrefillOp> ops;
                int cur = reused;
                if (replace_placeholders) {
                    for (size_t k = 0; k < image_paths.size(); ++k) {
                        if (img_pos[k] > cur) {
                            ops.push_back({false, ids.data() + cur, nullptr, img_pos[k] - cur});
                        }
                        if (enc_imgs[k].tokens > 0) {
                            ops.push_back({true, nullptr, enc_imgs[k].bf16.data(), enc_imgs[k].tokens});
                        }
                        ops.push_back({false, &kImgEndTok, nullptr, 1});
                        cur = img_pos[k] + 1;
                    }
                    if (cur < (int)ids.size()) {
                        ops.push_back({false, ids.data() + cur, nullptr, (int)ids.size() - cur});
                    }
                } else {
                    if (fallback_pos > cur) {
                        ops.push_back({false, ids.data() + cur, nullptr, fallback_pos - cur});
                    }
                    for (size_t k = 0; k < image_paths.size(); ++k) {
                        if (enc_imgs[k].tokens > 0) {
                            ops.push_back({true, nullptr, enc_imgs[k].bf16.data(), enc_imgs[k].tokens});
                        }
                        ops.push_back({false, &kImgEndTok, nullptr, 1});
                    }
                    cur = fallback_pos;
                    if (cur < (int)ids.size()) {
                        ops.push_back({false, ids.data() + cur, nullptr, (int)ids.size() - cur});
                    }
                }

                eng.reset_stats();
                int forwarded = 0;
                for (size_t oi = 0; oi < ops.size(); ++oi) {
                    const auto& op = ops[oi];
                    int op_off = 0;
                    while (op_off < op.len) {
                        if (is_stopped()) {
                            stopped_prefill = true;
                            break;
                        }
                        const int chunk = std::min(op.len - op_off, step_chunk);
                        const bool is_last = (oi + 1 == ops.size()) && (op_off + chunk == op.len);
                        const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                        int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                        bool fwd_ok = op.is_image
                            ? eng.forward_embeddings_bf16(op.emb_ptr + (size_t)op_off * (size_t)cfg.dim,
                                                          chunk, want_logits,
                                                          want_logits ? &logits : nullptr, greedy_ptr, err)
                            : eng.forward_tokens(op.ids_ptr + op_off, chunk, want_logits,
                                                 want_logits ? &logits : nullptr, greedy_ptr, err);
                        if (!fwd_ok) {
                            std::printf("ERR %s\n", err.c_str());
                            std::fflush(stdout);
                            prefill_err = true;
                            break;
                        }
                        op_off += chunk;
                        forwarded += chunk;
                        const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                        const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)forwarded * 1000.0 / cur_pp_ms) : 0.0;
                        std::printf("PP %d %zu %.2f %.2f\n", reused + forwarded, effective_prompt_tokens, cur_pp_ms, pp_tps);
                        std::fflush(stdout);
                    }
                    if (prefill_err || stopped_prefill) break;
                }
                if (prefill_err) continue;
                pp_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            } else {
                if (!use_cache) {
                    eng.reset_state();
                    reused = 0;
                } else {
                    reused = eng.reuse_prefix(ids.data(), (int)ids.size(), err);
                    if (reused < 0) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    if (reused > 0) {
                        std::printf("RESUME %d\n", reused);
                        std::fflush(stdout);
                    }
                }

                const int delta = (int)ids.size() - reused;
                const int split_pos = use_cache ? nc_prefix_split_pos(
                    ids.data(), (int)ids.size(), reused,
                    TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END) : 0;

                eng.reset_stats();
                auto t0 = std::chrono::steady_clock::now();
                int off = 0;
                while (off < delta) {
                    if (is_stopped()) {
                        stopped_prefill = true;
                        break;
                    }
                    int chunk = std::min(delta - off, step_chunk);
                    if (split_pos > reused + off && reused + off + chunk > split_pos) {
                        chunk = split_pos - (reused + off);
                    }
                    const bool is_last = (off + chunk == delta);
                    const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                    int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                    if (!eng.forward_tokens(ids.data() + reused + off, chunk, want_logits,
                                            want_logits ? &logits : nullptr, greedy_ptr, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        prefill_err = true;
                        break;
                    }
                    off += chunk;
                    // The Ampere backend keeps a single strict prefix. Saving
                    // the entire request instead would prevent an exact retry.
#ifdef NC_SM86_HTTP
                    constexpr int min_checkpoint = 1;
#else
                    constexpr int min_checkpoint = 16;
#endif
                    if (split_pos > 0 && reused + off == split_pos && eng.cur_pos() >= min_checkpoint) {
                        eng.save_prefix_checkpoint();
                    }
                    const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)off * 1000.0 / cur_pp_ms) : 0.0;
                    std::printf("PP %d %zu %.2f %.2f\n", reused + off, ids.size(), cur_pp_ms, pp_tps);
                    std::fflush(stdout);
                }
                if (prefill_err) continue;

                pp_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            }

            if (use_cache && !stopped_prefill && image_paths.empty() && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
            if (stopped_prefill) {
                const auto& pst = eng.stats();
                std::printf("DONE 0 %zu %.2f 0.00 stopped 0 0 %d %llu %llu\n",
                            effective_prompt_tokens, pp_ms, reused,
                            (unsigned long long)(pst.vram_expert_hits + pst.peer_expert_hits),
                            (unsigned long long)pst.total_expert_lookups);
                std::fflush(stdout);
                continue;
            }
            if (max_new == 0) {
                const auto& pst = eng.stats();
                std::printf("DONE 0 %zu %.2f 0.00 length 0 0 %d %llu %llu\n",
                            effective_prompt_tokens, pp_ms, reused,
                            (unsigned long long)(pst.vram_expert_hits + pst.peer_expert_hits),
                            (unsigned long long)pst.total_expert_lookups);
                std::fflush(stdout);
                continue;
            }
            if (temp > 0.0f) {
                next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
            }
            if (cvec_gate.enabled()) {
                int32_t forced_tok = -1;
                bool deadline_just_triggered = false;
                if (cvec_gate.poll_deadline_token(forced_tok, deadline_just_triggered)) {
                    if (deadline_just_triggered) cvec_gate.log_deadline("nemochonk");
                    next_id = forced_tok;
                }
            }
            const NcSamplingParams sp{temp, top_p, min_p, top_k};

            auto hold = strata::core::slot_hold_from(hold_n, hold_id, hold_n > 0 && hold_id >= 0);
            eng.reset_stats();
            int gen_cnt = 0;
            const char* finish = "length";
            bool decode_err = false;
            auto tg0 = std::chrono::steady_clock::now();
            while (gen_cnt < max_new) {
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                std::printf("T %d\n", next_id);
                std::fflush(stdout);
                gen_cnt++;
                strata::core::slot_hold_emitted(hold, next_id);
                if (cvec_gate.enabled()) {
                    const auto tr = cvec_gate.on_generated_token(next_id);
                    cvec_gate.log_transition("nemochonk", tr, next_id);
                }
                if (next_id == TekkenTokenizer::ID_EOS) {
                    finish = "stop";
                    break;
                }
                if (gen_cnt >= max_new || eng.cur_pos() >= opts.max_ctx) {
                    finish = "length";
                    break;
                }
                if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) {
                    finish = "hold";
                    break;
                }
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                int32_t forced_tok = -1;
                bool deadline_just_triggered = false;
                if (cvec_gate.enabled() && cvec_gate.poll_deadline_token(forced_tok, deadline_just_triggered)) {
                    if (deadline_just_triggered) cvec_gate.log_deadline("nemochonk");
                    eng.set_additive_cvec_uniform_scale(0.0f);
                    if (!eng.forward_tokens(&next_id, 1, false, nullptr, nullptr, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                    next_id = forced_tok;
                    continue;
                }
                int step_max_drafts = hold.on
                    ? nc_serve_max_drafts(gen_cnt, strata::core::slot_cap(max_new, hold))
                    : -1;
                if (cvec_gate.enabled()) {
                    const int rem_dl = cvec_gate.max_tokens_before_deadline();
                    if (rem_dl >= 0) {
                        const int dl_drafts = (std::max)(0, rem_dl - 1);
                        step_max_drafts = (step_max_drafts < 0)
                            ? dl_drafts
                            : (std::min)(step_max_drafts, dl_drafts);
                    }
                }
                if ((pl.mtp_loaded || opts.lookup_min_match > 0) &&
                    (temp <= 0.0f || opts.mtp_sample) &&
                    !cvec_gate.deadline_in_progress() &&
                    step_max_drafts != 0) {
                    std::vector<int> step_toks;
                    if (cvec_gate.enabled()) {
                        eng.set_additive_cvec_uniform_scale(cvec_gate.current_scale(false));
                    }
                    const bool step_ok = temp <= 0.0f
                        ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err, step_max_drafts,
                                              cvec_gate.enabled() ? &cvec_gate : nullptr)
                        : eng.step_mtp_sample(next_id, opts.mtp_depth, sp, rng, step_toks, err, step_max_drafts,
                                              cvec_gate.enabled() ? &cvec_gate : nullptr);
                    if (!step_ok) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                    if (is_stopped()) {
                        finish = "stopped";
                        break;
                    }
                    if (cvec_gate.enabled()) {
                        cvec_gate.note_decode_step(false);
                    }
                    bool stop_loop = false;
                    for (size_t si = 0; si < step_toks.size(); ++si) {
                        int tid = step_toks[si];
                        if (si + 1 < step_toks.size()) {
                            if (is_stopped()) {
                                finish = "stopped";
                                stop_loop = true;
                                break;
                            }
                            std::printf("T %d\n", tid);
                            std::fflush(stdout);
                            gen_cnt++;
                            strata::core::slot_hold_emitted(hold, tid);
                            if (cvec_gate.enabled()) {
                                const auto tr = cvec_gate.on_generated_token(tid);
                                cvec_gate.log_transition("nemochonk", tr, tid);
                                cvec_gate.note_decode_step(false);
                            }
                            if (tid == TekkenTokenizer::ID_EOS) {
                                finish = "stop";
                                stop_loop = true;
                                break;
                            }
                            if (gen_cnt >= max_new) {
                                finish = "length";
                                stop_loop = true;
                                break;
                            }
                            if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) {
                                finish = "hold";
                                stop_loop = true;
                                break;
                            }
                        } else {
                            next_id = tid;
                        }
                    }
                    if (stop_loop) break;
                } else {
                    if (cvec_gate.enabled()) {
                        eng.set_additive_cvec_uniform_scale(cvec_gate.current_scale(false));
                        cvec_gate.note_decode_step(false);
                    }
                    if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                }
            }
            if (decode_err) continue;
            if (cvec_gate.enabled()) {
                cvec_gate.log_summary("nemochonk");
            }

            const double tg_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tg0).count();
            if (use_cache && gen_cnt > 0 && image_paths.empty() && eng.cur_pos() >= 16 &&
                std::strcmp(finish, "hold") != 0 && std::strcmp(finish, "stopped") != 0) {
                eng.save_prefix_checkpoint();
            }
            const auto& st = eng.stats();
            std::printf("DONE %d %zu %.2f %.2f %s %llu %llu %d %llu %llu\n",
                        gen_cnt, effective_prompt_tokens, pp_ms, tg_ms, finish,
                        (unsigned long long)st.mtp_accepted,
                        (unsigned long long)st.mtp_drafted,
                        reused,
                        (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                        (unsigned long long)st.total_expert_lookups);
            std::fflush(stdout);
        }
    }

    if (stdin_thread.joinable()) stdin_thread.join();
    return 0;
}
