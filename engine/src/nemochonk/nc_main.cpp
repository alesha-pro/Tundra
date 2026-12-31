// engine/src/nemochonk/nc_main.cpp - `strata-nemochonk` native Strata CLI, benchmark runner, and --serve protocol.
#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_fitq_loader.hpp"
#include "../../include/strata/platform/product.hpp"   // the product name and release number --version prints
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"
#include "nc_sampling.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.1.83"
#endif

using namespace strata::nemochonk;

namespace {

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

void print_usage() {
    std::fprintf(stderr,
        TUNDRA_PRODUCT "-nemochonk %s - Native engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n"
        "  strata-nemochonk --model DIR --port 8080 [--host 127.0.0.1] [options]\n\n"
        "Options:\n"
        "  --model PATH           HF safetensors directory OR GGUF file/directory (auto-detected, native Strata)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: low)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --gen N                Max tokens to generate (default: 128)\n"
        "  --gpus N               Number of GPUs (1 or 2, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (requires --gpus 1)\n"
        "  --peer-direct 0|1      Direct hardware PCIe flag signaling for --peer-device (or STRATA_PEER_DIRECT_SIGNAL=1)\n"
        "  --peer-auto 0|1        Peer-Direct: measure both host links at start and make the card on the faster link the\n"
        "                         primary when both cards are alike (default 0: the order given is used)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --tp auto|1|2          FITQ 2.0 2-GPU placement: auto (TP2 when P2P passes, else split), 1 (split), 2 (TP2)\n"
        "  --tp-replicate-shared 0|1  TP2 MoE shared expert: 1=replicated (default, 44 collectives), 0=sharded (saves ~240 MiB/GPU)\n"
        "  --parallel N           Concurrent session slots 1..4 (default: 1)\n"
        "  --parallel-mode M      Multi-slot mode: batch (true concurrent B=N decode, default) | swap (0-VRAM host-RAM switch)\n"
        "  --ctx N                Max KV context length (default: 262144)\n"
        "  --chunk N              Prefill chunk size (default: 0 = auto 256..4096)\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: 0.375)\n"
        "  --elastic 0|1          CUDA VMM KV borrowing (automatic above 32768 tokens on CUDA)\n"
        "  --kv-init N            Initial mapped KV tokens when --elastic 1 (default: 4096)\n"
        "  --kv-type F, --kv F    K/V: auto (q8_0 above 32768, else bf16), bf16/fp16, fp8, q8/int8, q4/int4\n"
        "                         Index stays BF16 for every format; --kv-type=F also accepted\n"
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)\n"
        "  --expert-profile P     Hot-expert preload: auto (writable cache) | off | PATH (read-only)\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: 1)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 0.0 greedy; recommended: 1.0)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: 0)\n"
        "  --mtp-dir PATH         External Safetensors dir or GGUF file supplying MTP head\n"
        "  --mtp-gguf PATH        Alias for --mtp-dir when supplying an MTP GGUF file\n"
        "  --mtp-depth K          MTP draft depth 1..5 (default: 3)\n"
        "  --mtp-adaptive 0|1     Dynamically adapt MTP depth to acceptance EMA (default: 1)\n"
        "  --cuda-graph 0|1       Decode / verify (T <= 6): replay each GDP block's segment as one CUDA graph instead of\n"
        "                         ~20 kernel launches (default 0, or STRATA_NC_CUDA_GRAPH=1); a segment that cannot be\n"
        "                         captured runs as before\n"
        "  --mtp-sample 0|1       Use MTP drafts for --temp > 0 too, via exact speculative sampling (default: 1)\n"
        "  --mmproj PATH          Pixtral GGUF vision projector (mmproj-q8_0.gguf)\n"
        "  --vision-mode MODE     Vision encoder device: auto (default), gpu, or cpu (0 VRAM)\n"
        "  --image PATH           Image file to attach to --chat (requires --mmproj)\n"
        "  --lookup N             N-gram / suffix lookup min match (0 = off, 3 = recommended)\n"
        "  --lookup-max-t N       Max suffix lookup draft tokens 1..5 (default: 5)\n"
        "  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --port N               Run OpenAI-compatible HTTP+SSE server on port N (Strata Web UI & bench)\n"
        "  --host ADDR            Bind address for --port server (default: 127.0.0.1)\n"
        "  --served-model-name S  Model ID advertised by /v1/models (default: basename of --model)\n"
        "  --version              Print version\n",
        TUNDRA_PRODUCT_VERSION);
}

int run_info(const std::string& model_dir) {
    NcConfig cfg;
    std::string err;
    size_t n_shards = 0, n_tensors = 0;
    const char* fmt_name = "Safetensors";
    bool opened = false;
#if defined(STRATA_FITQ_HAVE_CUDA)
    {
        strata::artifact::fitq::FitqProbeResult fprobe;
        if (strata::artifact::fitq::probe_fitq_path(model_dir, fprobe) && fprobe.is_fitq) {
            NcFitqStore store;
            if (!store.open(model_dir, cfg, err)) {
                std::fprintf(stderr, "ERROR: %s\n", err.c_str());
                return 1;
            }
            n_shards = store.archive.shards().size();
            n_tensors = store.archive.tensors().size();
            fmt_name = "FITQ 2.0 (native Strata)";
            opened = true;
        }
    }
#endif
    if (!opened) {
        const bool is_gguf = NcGgufDir::is_gguf_path(model_dir);
        if (is_gguf) {
            NcGgufDir gguf;
            if (!gguf.open(model_dir, err) || !parse_nc_config_from_gguf(gguf, cfg, err)) {
                std::fprintf(stderr, "ERROR: %s\n", err.c_str());
                return 1;
            }
            n_shards = gguf.shard_paths().size();
            n_tensors = gguf.tensors().size();
            fmt_name = "Native GGUF (native Strata)";
        } else {
            if (!parse_nc_config(model_dir + "/params.json", cfg, err)) {
                std::fprintf(stderr, "ERROR: %s\n", err.c_str());
                return 1;
            }
            SafetensorsDir st;
            if (!st.open(model_dir, err)) {
                std::fprintf(stderr, "ERROR: %s\n", err.c_str());
                return 1;
            }
            n_shards = st.shard_paths.size();
            n_tensors = st.tensors.size();
        }
    }
    std::printf("architecture:       MistralLarge5 / NemoChonk\n");
    std::printf("format:             %s (%zu shard(s), %zu tensors)\n",
                fmt_name, n_shards, n_tensors);
    std::printf("sublayers:          %d -> %d fused blocks (%d GDP, %d DSA, %d MoE, %d Dense)\n",
                cfg.n_sublayers, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                cfg.num_moe_layers, cfg.num_dense_layers);
    std::printf("hidden_dim:         %d (dense_ffn=%d, vocab=%d)\n", cfg.dim, cfg.hidden_dim, cfg.vocab_size);
    std::printf("wide_residual:      %d streams (max_forget=%.3f)\n", cfg.num_residuals, cfg.wide_max_forget);
    std::printf("gdp:                heads=%d, qk_dim=%d, v_dim=%d, conv_k=%d, householder=%d\n",
                cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_conv_kernel, cfg.gdp_num_householder);
    std::printf("dsa_mqa:            q_heads=%d, kv_heads=%d, head_dim=%d, NoPE, topk=%d, idx_heads=%d, idx_dim=%d\n",
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa_topk, cfg.dsa_n_heads, cfg.dsa_head_dim);
    std::printf("latent_shortcut_moe: experts=%d, topk=%d, latent=%d, inter=%d, scale=%.2f, clamp=%.1f\n",
                cfg.num_experts, cfg.num_experts_per_tok, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.routed_scale, cfg.clamp_scale);
    std::printf("mtp:                %s (depth=%d, layers=%d, is_moe=%d, shortcut=%d)\n",
                cfg.has_mtp ? "present" : "none", cfg.mtp_depth, cfg.mtp_n_layers, (int)cfg.mtp_is_moe, (int)cfg.mtp_shortcut_moe);
    return 0;
}

// Multi-slot --serve scheduler (--parallel N > 1): speaks Tundra's `READY <ctx> stop hold multi=N` protocol
// (`GEN ... rid=<R>`, `STOP <R>`, tagged `PP/T/DONE/ERR <R> ...`) in both `batch` (true B=N concurrent decode)
// and `swap` (0-extra-VRAM host-RAM turn-taking with warm KV/GDP state switching) modes.
int run_serve_multi(NcEngine& eng, const NcEngineOpts& opts, bool prompt_cache) {
    const auto& cfg = eng.config();
    const auto& pl  = eng.placement();
    const int n_slots = eng.parallel_slots();
    const bool batch_mode = eng.parallel_is_batch();
    const int total_gpu_experts = pl.total_vram_experts + pl.total_peer_experts;
    double total_expert_vram_gib = pl.peer_expert_vram_gib;
    for (double g : pl.expert_vram_gib) total_expert_vram_gib += g;
    const int expert_cache_mib = (int)std::llround(total_expert_vram_gib * 1024.0);
    std::printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=%d blocks=%d vocab=%d chunk=%d "
                "vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=%d parallel=%d parallel_mode=%s\n",
                pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, eng.max_chunk(),
                total_gpu_experts, pl.total_moe_experts,
                total_gpu_experts, pl.total_moe_experts, expert_cache_mib,
                (int)pl.mtp_loaded, (int)eng.has_mmproj(), n_slots, batch_mode ? "batch" : "swap");
    std::printf("READY %d stop hold multi=%d\n", eng.max_ctx(), n_slots);
    std::fflush(stdout);

    struct MultiInput {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> gen_lines;
        std::vector<int64_t> stopped_rids;
        bool stop_all = false;
        bool quit = false;
        bool eof = false;

        bool is_rid_stopped(int64_t rid) {
            std::lock_guard<std::mutex> lk(mu);
            if (quit || stop_all) return true;
            for (int64_t s : stopped_rids) if (s == rid) return true;
            return false;
        }
        void clear_rid_stop(int64_t rid) {
            std::lock_guard<std::mutex> lk(mu);
            stopped_rids.erase(std::remove(stopped_rids.begin(), stopped_rids.end(), rid), stopped_rids.end());
        }
    } inq;

    std::thread stdin_thread([&inq]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "QUIT" || ln == "EXIT") {
                {
                    std::lock_guard<std::mutex> lk(inq.mu);
                    inq.quit = true;
                }
                inq.cv.notify_all();
                break;
            }
            if (ln == "STOP") {
                {
                    std::lock_guard<std::mutex> lk(inq.mu);
                    inq.stop_all = true;
                }
                inq.cv.notify_all();
                continue;
            }
            if (ln.rfind("STOP ", 0) == 0) {
                int64_t srid = -1;
                try { srid = std::stoll(ln.substr(5)); } catch (...) { srid = -1; }
                {
                    std::lock_guard<std::mutex> lk(inq.mu);
                    if (srid >= 0) inq.stopped_rids.push_back(srid);
                    else inq.stop_all = true;
                }
                inq.cv.notify_all();
                continue;
            }
            if (ln.rfind("GEN ", 0) == 0) {
                {
                    std::lock_guard<std::mutex> lk(inq.mu);
                    inq.stop_all = false;
                    inq.gen_lines.push_back(std::move(ln));
                }
                inq.cv.notify_all();
            }
        }
        {
            std::lock_guard<std::mutex> lk(inq.mu);
            inq.eof = true;
        }
        inq.cv.notify_all();
    });

    enum class JobState { IDLE, ENCODE_IMAGES, PREFILL, DECODE };
    struct EncImg {
        std::vector<uint16_t> bf16;
        int tokens = 0;
        uint64_t hash = 0;
        bool ready = false;
    };
    struct MmOp {
        bool is_img = false;
        int exp_start = 0;
        int len = 0;
        int img_idx = -1;
    };
    struct SlotJob {
        JobState state = JobState::IDLE;
        int64_t rid = 0;
        int max_new = 128;
        float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
        int top_k = 0;
        std::mt19937_64 rng{42};
        bool req_cache_prompt = true;
        int hold_n = -1, hold_id = -1;
        strata::core::SlotHold hold_state{};
        std::vector<int> ids;
        std::vector<std::string> image_paths;
        std::vector<EncImg> enc_imgs;
        int img_next_enc = 0;
        bool vision_in_flight = false;
        std::vector<int> expanded_ids;
        std::vector<MmOp> mm_ops;
        int split_pos = 0;
        bool prefill_init = false;
        int prefill_done = 0;
        int reused = 0;
        size_t effective_prompt_tokens = 0;
        double pp_ms = 0.0;
        std::chrono::steady_clock::time_point tg0{};
        int next_id = 0;
        int gen_cnt = 0;
        uint64_t mtp_accepted = 0, mtp_drafted = 0;
        uint64_t exp_hits = 0, exp_lookups = 0;
    };
    std::vector<SlotJob> jobs((size_t)n_slots);

    // Background worker for CPU-mode image encoding so brand-new images never stall active GPU decode slots.
    struct VisionTask {
        int slot = -1;
        int64_t rid = -1;
        int img_idx = 0;
        std::string path;
    };
    struct VisionResult {
        int slot = -1;
        int64_t rid = -1;
        int img_idx = 0;
        bool ok = false;
        std::string err;
        std::vector<uint16_t> bf16;
        int tokens = 0;
        uint64_t hash = 0;
        double enc_ms = 0.0;
    };
    struct VisionQueue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<VisionTask> pending;
        std::deque<VisionResult> done;
        bool stop = false;
    } vq;

    std::thread vision_thread;
    const bool async_cpu_vision = eng.mmproj_is_cpu();
    if (async_cpu_vision) {
        vision_thread = std::thread([&]() {
            for (;;) {
                VisionTask task;
                {
                    std::unique_lock<std::mutex> lk(vq.mu);
                    vq.cv.wait(lk, [&]() { return vq.stop || !vq.pending.empty(); });
                    if (vq.stop && vq.pending.empty()) break;
                    task = std::move(vq.pending.front());
                    vq.pending.pop_front();
                }
                VisionResult res;
                res.slot = task.slot;
                res.rid = task.rid;
                res.img_idx = task.img_idx;
                auto t0 = std::chrono::steady_clock::now();
                res.ok = eng.encode_image_file(task.path, res.bf16, res.tokens, res.err, &res.hash);
                res.enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                {
                    std::lock_guard<std::mutex> lk(vq.mu);
                    vq.done.push_back(std::move(res));
                }
                {
                    std::lock_guard<std::mutex> ilk(inq.mu);
                }
                inq.cv.notify_all();
            }
        });
    }

    auto build_mm_plan = [&](SlotJob& j, std::string& perr) -> bool {
        j.expanded_ids.clear();
        j.mm_ops.clear();
        std::vector<int> img_pos;
        for (size_t i = 0; i < j.ids.size(); ++i) if (j.ids[i] == TekkenTokenizer::ID_IMG) img_pos.push_back((int)i);
        const bool repl = (img_pos.size() == j.image_paths.size());
        if (!repl && !img_pos.empty()) { perr = "image_count_mismatch"; return false; }

        size_t img_tot = 0;
        for (const auto& ei : j.enc_imgs) img_tot += (size_t)ei.tokens + 1u;
        const size_t eff = repl ? (j.ids.size() - img_pos.size() + img_tot) : (j.ids.size() + img_tot);
        if ((int)eff > opts.max_ctx) { perr = "prompt_exceeds_ctx"; return false; }
        j.expanded_ids.reserve(eff);

        auto push_text = [&](int src_off, int len) {
            if (len <= 0) return;
            const int es = (int)j.expanded_ids.size();
            for (int i = 0; i < len; ++i) j.expanded_ids.push_back(j.ids[(size_t)(src_off + i)]);
            if (!j.mm_ops.empty() && !j.mm_ops.back().is_img) j.mm_ops.back().len += len;
            else j.mm_ops.push_back({false, es, len, -1});
        };
        auto push_img = [&](int k) {
            const int ntok = j.enc_imgs[(size_t)k].tokens;
            const uint64_t h = j.enc_imgs[(size_t)k].hash;
            if (ntok > 0) {
                const int es = (int)j.expanded_ids.size();
                for (int t = 0; t < ntok; ++t) j.expanded_ids.push_back(nc_image_token_sentinel(h, t));
                j.mm_ops.push_back({true, es, ntok, k});
            }
            const int es_end = (int)j.expanded_ids.size();
            j.expanded_ids.push_back(TekkenTokenizer::ID_IMG_END);
            if (!j.mm_ops.empty() && !j.mm_ops.back().is_img) j.mm_ops.back().len += 1;
            else j.mm_ops.push_back({false, es_end, 1, -1});
        };

        if (repl) {
            int cursor = 0;
            for (size_t k = 0; k < j.image_paths.size(); ++k) {
                const int pos = img_pos[k];
                if (pos > cursor) push_text(cursor, pos - cursor);
                push_img((int)k);
                cursor = pos + 1;
            }
            if (cursor < (int)j.ids.size()) push_text(cursor, (int)j.ids.size() - cursor);
        } else {
            int fb = std::min<int>(1, (int)j.ids.size());
            for (int i = (int)j.ids.size() - 1; i >= 0; --i) if (j.ids[(size_t)i] == TekkenTokenizer::ID_INST) { fb = i + 1; break; }
            if (fb > 0) push_text(0, fb);
            for (size_t k = 0; k < j.image_paths.size(); ++k) push_img((int)k);
            if (fb < (int)j.ids.size()) push_text(fb, (int)j.ids.size() - fb);
        }
        j.effective_prompt_tokens = j.expanded_ids.size();
        return true;
    };

    // Build expanded token prefix up to the first uncached image so slot routing matches
    // existing multimodal KV prefixes (e.g. turns adding 1 new image onto 4 cached images).
    auto build_partial_mm_prefix = [&](const SlotJob& j, std::vector<int>& out) {
        out.clear();
        std::vector<int> img_pos;
        for (size_t i = 0; i < j.ids.size(); ++i) if (j.ids[i] == TekkenTokenizer::ID_IMG) img_pos.push_back((int)i);
        const bool repl = (img_pos.size() == j.image_paths.size());
        auto push_text = [&](int off, int len) {
            for (int i = 0; i < len; ++i) out.push_back(j.ids[(size_t)(off + i)]);
        };
        auto push_img_or_stop = [&](int k) -> bool {
            if (k < 0 || k >= (int)j.enc_imgs.size() || !j.enc_imgs[(size_t)k].ready) {
                out.push_back(-1);
                return false;
            }
            const int ntok = j.enc_imgs[(size_t)k].tokens;
            const uint64_t h = j.enc_imgs[(size_t)k].hash;
            for (int t = 0; t < ntok; ++t) out.push_back(nc_image_token_sentinel(h, t));
            out.push_back(TekkenTokenizer::ID_IMG_END);
            return true;
        };
        if (repl) {
            int cursor = 0;
            for (size_t k = 0; k < j.image_paths.size(); ++k) {
                const int pos = img_pos[k];
                if (pos > cursor) push_text(cursor, pos - cursor);
                if (!push_img_or_stop((int)k)) return;
                cursor = pos + 1;
            }
            if (cursor < (int)j.ids.size()) push_text(cursor, (int)j.ids.size() - cursor);
        } else {
            int fb = std::min<int>(1, (int)j.ids.size());
            for (int i = (int)j.ids.size() - 1; i >= 0; --i) if (j.ids[(size_t)i] == TekkenTokenizer::ID_INST) { fb = i + 1; break; }
            if (fb > 0) push_text(0, fb);
            for (size_t k = 0; k < j.image_paths.size(); ++k) {
                if (!push_img_or_stop((int)k)) return;
            }
            if (fb < (int)j.ids.size()) push_text(fb, (int)j.ids.size() - fb);
        }
    };

    auto emit_err = [&](int64_t rid, const std::string& msg) {
        std::printf("ERR %lld %s\n", (long long)rid, msg.c_str());
        std::printf("DONE %lld 0 0 0.00 0.00 error 0 0 0 0 0\n", (long long)rid);
        std::fflush(stdout);
    };

    auto finish_job = [&](int s, const char* reason, bool save_cp) {
        auto& j = jobs[(size_t)s];
        const double tg_ms = (j.gen_cnt > 0)
            ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - j.tg0).count()
            : 0.0;
        if (save_cp && prompt_cache && j.req_cache_prompt && j.gen_cnt > 0 &&
            std::strcmp(reason, "hold") != 0 && std::strcmp(reason, "stopped") != 0) {
            std::string serr;
            if (eng.select_slot(s, serr) && eng.cur_pos() >= 16) eng.save_prefix_checkpoint();
        }
        std::printf("DONE %lld %d %zu %.2f %.2f %s %llu %llu %d %llu %llu\n",
                    (long long)j.rid, j.gen_cnt, j.effective_prompt_tokens, j.pp_ms, tg_ms, reason,
                    (unsigned long long)j.mtp_accepted, (unsigned long long)j.mtp_drafted, j.reused,
                    (unsigned long long)j.exp_hits, (unsigned long long)j.exp_lookups);
        std::fflush(stdout);
        inq.clear_rid_stop(j.rid);
        j = SlotJob{};
    };

    auto parse_and_admit = [&](const std::string& line) -> bool {
        bool busy[4] = {};
        int free_cnt = 0;
        for (int s = 0; s < n_slots; ++s) {
            busy[s] = (jobs[(size_t)s].state != JobState::IDLE);
            if (!busy[s]) ++free_cnt;
        }
        if (free_cnt == 0) return false;

        std::istringstream iss(line.substr(4));
        std::string max_new_str;
        int max_new = 128;
        if (!(iss >> max_new_str) || !parse_i32_safe(max_new_str, max_new)) {
            std::printf("ERR invalid_max_new\n");
            std::fflush(stdout);
            return true;
        }
        if (max_new < 0) max_new = 0;

        SlotJob nj;
        nj.max_new = max_new;
        uint64_t seed = 0;
        bool has_seed = false, prefill_only = false;
        int64_t rid = -1;
        std::string tok_csv, tok;
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq != std::string::npos) {
                const std::string k = tok.substr(0, eq);
                const std::string v = tok.substr(eq + 1);
                if (k == "temperature" || k == "temp") { float fv = nj.temp; if (parse_f32_safe(v, fv)) nj.temp = fv; }
                else if (k == "top_p") { float fv = nj.top_p; if (parse_f32_safe(v, fv)) nj.top_p = fv; }
                else if (k == "min_p") { float fv = nj.min_p; if (parse_f32_safe(v, fv)) nj.min_p = fv; }
                else if (k == "top_k") { int iv = nj.top_k; if (parse_i32_safe(v, iv)) nj.top_k = iv; }
                else if (k == "seed") { uint64_t uv = 0; if (parse_u64_safe(v, uv)) { seed = uv; has_seed = true; } }
                else if (k == "rid") { try { rid = std::stoll(v); } catch (...) { rid = -1; } }
                else if (k == "prefill") { int iv = 0; if (parse_i32_safe(v, iv) && iv != 0) prefill_only = true; }
                else if (k == "cache_prompt") { int iv = 1; if (parse_i32_safe(v, iv)) nj.req_cache_prompt = (iv != 0); }
                else if (k == "image") { nj.image_paths.push_back(nc_decode_serve_path(v)); }
                else if (k == "hold") { nc_parse_serve_hold(v, nj.hold_n, nj.hold_id); }
            } else {
                tok_csv = tok;
            }
        }
        if (rid < 0) {
            std::printf("ERR multi-slot GEN requires rid=<id>\n");
            std::fflush(stdout);
            return true;
        }
        if (prefill_only) nj.max_new = 0;
        if (!parse_csv_ints_strict(tok_csv, nj.ids)) {
            emit_err(rid, "empty_prompt");
            return true;
        }
        if ((int)nj.ids.size() > opts.max_ctx) {
            emit_err(rid, "prompt_exceeds_ctx");
            return true;
        }
        if (inq.is_rid_stopped(rid)) {
            std::printf("DONE %lld 0 %zu 0.00 0.00 stopped 0 0 0 0 0\n", (long long)rid, nj.ids.size());
            std::fflush(stdout);
            inq.clear_rid_stop(rid);
            return true;
        }

        nj.rid = rid;
        nj.rng.seed(has_seed ? seed : nc_random_seed());
        nj.hold_state = strata::core::slot_hold_from(nj.hold_n, nj.hold_id, nj.hold_n > 0 && nj.hold_id >= 0);
        nj.effective_prompt_tokens = nj.ids.size();

        if (!nj.image_paths.empty()) {
            if (!eng.has_mmproj()) { emit_err(rid, "no_mmproj"); return true; }
            std::vector<int> img_pos;
            for (size_t i = 0; i < nj.ids.size(); ++i) if (nj.ids[i] == TekkenTokenizer::ID_IMG) img_pos.push_back((int)i);
            if (!img_pos.empty() && img_pos.size() != nj.image_paths.size()) {
                emit_err(rid, "image_count_mismatch");
                return true;
            }
            nj.enc_imgs.resize(nj.image_paths.size());
            bool all_cached = true;
            for (size_t k = 0; k < nj.image_paths.size(); ++k) {
                if (eng.lookup_cached_image_file(nj.image_paths[k], nj.enc_imgs[k].bf16,
                                                 nj.enc_imgs[k].tokens, nj.enc_imgs[k].hash)) {
                    nj.enc_imgs[k].ready = true;
                } else {
                    all_cached = false;
                }
            }
            if (all_cached) {
                std::string perr;
                if (!build_mm_plan(nj, perr)) { emit_err(rid, perr); return true; }
                const int slot = eng.find_best_prefix_slot(nj.expanded_ids.data(), (int)nj.expanded_ids.size(), busy);
                nj.state = JobState::PREFILL;
                jobs[(size_t)slot] = std::move(nj);
                return true;
            }
            std::vector<int> partial_prefix;
            build_partial_mm_prefix(nj, partial_prefix);
            const int* match_ptr = (partial_prefix.size() > 1) ? partial_prefix.data() : nj.ids.data();
            const int  match_len = (partial_prefix.size() > 1) ? (int)partial_prefix.size() : (int)nj.ids.size();
            const int slot = eng.find_best_prefix_slot(match_ptr, match_len, busy);
            nj.state = JobState::ENCODE_IMAGES;
            jobs[(size_t)slot] = std::move(nj);
            return true;
        }

        const int slot = eng.find_best_prefix_slot(nj.ids.data(), (int)nj.ids.size(), busy);
        nj.state = JobState::PREFILL;
        jobs[(size_t)slot] = std::move(nj);
        return true;
    };

    int swap_current_slot = -1;
    auto transition_mm_to_prefill = [&](int s) {
        auto& j = jobs[(size_t)s];
        std::string perr;
        if (!build_mm_plan(j, perr)) {
            emit_err(j.rid, perr);
            j = SlotJob{};
            if (swap_current_slot == s) swap_current_slot = -1;
            return;
        }
        bool busy_other[4] = {};
        for (int t = 0; t < n_slots; ++t) {
            busy_other[t] = (t != s && jobs[(size_t)t].state != JobState::IDLE);
        }
        const int best = eng.find_best_prefix_slot(j.expanded_ids.data(), (int)j.expanded_ids.size(), busy_other);
        j.state = JobState::PREFILL;
        if (best >= 0 && best < n_slots && best != s && jobs[(size_t)best].state == JobState::IDLE) {
            jobs[(size_t)best] = std::move(j);
            jobs[(size_t)s] = SlotJob{};
            if (swap_current_slot == s) swap_current_slot = best;
        }
    };
    for (;;) {
        // Harvest any completed async CPU vision encodings first.
        if (async_cpu_vision) {
            std::deque<VisionResult> harvested;
            {
                std::lock_guard<std::mutex> lk(vq.mu);
                harvested.swap(vq.done);
            }
            while (!harvested.empty()) {
                VisionResult res = std::move(harvested.front());
                harvested.pop_front();
                if (res.slot < 0 || res.slot >= n_slots) continue;
                auto& j = jobs[(size_t)res.slot];
                if (j.state != JobState::ENCODE_IMAGES || j.rid != res.rid) continue;
                j.vision_in_flight = false;
                if (!res.ok) {
                    emit_err(j.rid, res.err);
                    j = SlotJob{};
                    if (swap_current_slot == res.slot) swap_current_slot = -1;
                    continue;
                }
                if (res.img_idx >= 0 && res.img_idx < (int)j.enc_imgs.size()) {
                    j.enc_imgs[(size_t)res.img_idx].bf16 = std::move(res.bf16);
                    j.enc_imgs[(size_t)res.img_idx].tokens = res.tokens;
                    j.enc_imgs[(size_t)res.img_idx].hash = res.hash;
                    j.enc_imgs[(size_t)res.img_idx].ready = true;
                }
                j.pp_ms += res.enc_ms;
                bool all_ready = true;
                for (const auto& ei : j.enc_imgs) if (!ei.ready) { all_ready = false; break; }
                if (all_ready) {
                    transition_mm_to_prefill(res.slot);
                }
            }
        }

        // Admit any queued GEN lines into free slots (and sleep cleanly when all work is idle or waiting on async vision).
        {
            std::unique_lock<std::mutex> lk(inq.mu);
            bool any_gpu_work = false;
            bool any_async_wait = false;
            for (int s = 0; s < n_slots; ++s) {
                const auto st = jobs[(size_t)s].state;
                if (st == JobState::PREFILL || st == JobState::DECODE) any_gpu_work = true;
                else if (st == JobState::ENCODE_IMAGES) {
                    if (async_cpu_vision && jobs[(size_t)s].vision_in_flight) any_async_wait = true;
                    else any_gpu_work = true;
                }
            }
            if (!any_gpu_work && inq.gen_lines.empty()) {
                if (!any_async_wait && (inq.quit || inq.eof)) break;
                auto has_vision_done = [&]() {
                    if (!async_cpu_vision) return false;
                    std::lock_guard<std::mutex> vlk(vq.mu);
                    return !vq.done.empty();
                };
                if (!has_vision_done()) {
                    inq.cv.wait(lk, [&]() {
                        return !inq.gen_lines.empty() || !inq.stopped_rids.empty() || inq.stop_all ||
                               inq.quit || inq.eof || has_vision_done();
                    });
                }
                if (inq.quit) break;
                if (!any_async_wait && inq.eof && inq.gen_lines.empty() && !has_vision_done()) break;
            }
            if (inq.quit) break;
            while (!inq.gen_lines.empty()) {
                bool has_free = false;
                for (int s = 0; s < n_slots; ++s) if (jobs[(size_t)s].state == JobState::IDLE) has_free = true;
                if (!has_free) break;
                std::string ln = std::move(inq.gen_lines.front());
                inq.gen_lines.pop_front();
                lk.unlock();
                parse_and_admit(ln);
                lk.lock();
            }
        }

        // Check individual STOP <rid> cancellations first.
        for (int s = 0; s < n_slots; ++s) {
            if (jobs[(size_t)s].state != JobState::IDLE && inq.is_rid_stopped(jobs[(size_t)s].rid)) {
                finish_job(s, "stopped", false);
                if (swap_current_slot == s) swap_current_slot = -1;
            }
        }

        // Advance image encoding:
        // - CPU vision mode: dispatch off main thread to VisionWorker so GPUs keep decoding at 100%.
        // - GPU/Auto vision mode: encode at most ONE uncached image per tick (< 1s BF16 TC, 0 permanent VRAM),
        //   yielding to active decode slots between images so no slot is ever starved.
        bool did_sync_vision = false;
        for (int s = 0; s < n_slots; ++s) {
            auto& j = jobs[(size_t)s];
            if (j.state != JobState::ENCODE_IMAGES) continue;
            if (async_cpu_vision) {
                if (!j.vision_in_flight) {
                    int next_k = -1;
                    for (int k = 0; k < (int)j.enc_imgs.size(); ++k) {
                        if (!j.enc_imgs[(size_t)k].ready) { next_k = k; break; }
                    }
                    if (next_k >= 0) {
                        j.vision_in_flight = true;
                        {
                            std::lock_guard<std::mutex> vlk(vq.mu);
                            vq.pending.push_back({s, j.rid, next_k, j.image_paths[(size_t)next_k]});
                        }
                        vq.cv.notify_one();
                    } else {
                        transition_mm_to_prefill(s);
                    }
                }
            } else if (!did_sync_vision) {
                int next_k = -1;
                for (int k = 0; k < (int)j.enc_imgs.size(); ++k) {
                    if (!j.enc_imgs[(size_t)k].ready) { next_k = k; break; }
                }
                if (next_k >= 0) {
                    auto t0 = std::chrono::steady_clock::now();
                    std::string err;
                    if (!eng.encode_image_file(j.image_paths[(size_t)next_k],
                                               j.enc_imgs[(size_t)next_k].bf16,
                                               j.enc_imgs[(size_t)next_k].tokens, err,
                                               &j.enc_imgs[(size_t)next_k].hash)) {
                        emit_err(j.rid, err);
                        j = SlotJob{};
                        if (swap_current_slot == s) swap_current_slot = -1;
                        did_sync_vision = true;
                        continue;
                    }
                    j.enc_imgs[(size_t)next_k].ready = true;
                    j.pp_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    did_sync_vision = true;
                }
                bool all_ready = true;
                for (const auto& ei : j.enc_imgs) if (!ei.ready) { all_ready = false; break; }
                if (all_ready) {
                    transition_mm_to_prefill(s);
                }
            }
        }

        // Select which slots advance in this scheduling tick.
        int prefill_slot = -1;
        std::vector<int> decode_slots;
        if (!batch_mode) {
            if (swap_current_slot < 0 || jobs[(size_t)swap_current_slot].state == JobState::IDLE ||
                jobs[(size_t)swap_current_slot].state == JobState::ENCODE_IMAGES) {
                swap_current_slot = -1;
                for (int s = 0; s < n_slots; ++s) {
                    if (jobs[(size_t)s].state == JobState::PREFILL || jobs[(size_t)s].state == JobState::DECODE) {
                        swap_current_slot = s; break;
                    }
                }
            }
            if (swap_current_slot >= 0) {
                if (jobs[(size_t)swap_current_slot].state == JobState::PREFILL) prefill_slot = swap_current_slot;
                else if (jobs[(size_t)swap_current_slot].state == JobState::DECODE) decode_slots.push_back(swap_current_slot);
            }
        } else {
            for (int s = 0; s < n_slots; ++s) {
                if (jobs[(size_t)s].state == JobState::PREFILL && prefill_slot < 0) prefill_slot = s;
                else if (jobs[(size_t)s].state == JobState::DECODE) decode_slots.push_back(s);
            }
        }

        // 1. Advance ONE prefill chunk (text OR multimodal, 512-tok cap when another slot is decoding!).
        if (prefill_slot >= 0) {
            auto& j = jobs[(size_t)prefill_slot];
            std::string err;
            if (!eng.select_slot(prefill_slot, err)) {
                emit_err(j.rid, err);
                jobs[(size_t)prefill_slot] = SlotJob{};
                continue;
            }
            const bool is_mm = !j.mm_ops.empty();
            const std::vector<int>& seq = is_mm ? j.expanded_ids : j.ids;
            const bool use_cache = prompt_cache && j.req_cache_prompt;

            if (!j.prefill_init) {
                j.prefill_init = true;
                if (use_cache) {
                    j.reused = eng.reuse_prefix(seq.data(), (int)seq.size(), err);
                    if (j.reused < 0) { emit_err(j.rid, err); jobs[(size_t)prefill_slot] = SlotJob{}; continue; }
                } else {
                    eng.reset_state();
                    j.reused = 0;
                }
                j.prefill_done = j.reused;
                j.split_pos = use_cache
                    ? nc_prefix_split_pos(seq.data(), (int)seq.size(), j.reused,
                                          TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END)
                    : 0;
                if (j.reused > 0) {
                    std::printf("PP %lld %d %zu 0.00 0.00 %d\n", (long long)j.rid, j.reused, seq.size(), j.reused);
                    std::fflush(stdout);
                }
            }

            const int total_len = (int)seq.size();
            const int rem = total_len - j.prefill_done;
            const int chunk_cap = (!decode_slots.empty() && batch_mode) ? std::min(512, eng.max_chunk()) : eng.max_chunk();
            int c = std::min(rem, std::max(1, chunk_cap));
            bool chunk_is_img = false;
            int chunk_img_idx = -1;
            int chunk_img_off = 0;
            if (is_mm) {
                for (const auto& op : j.mm_ops) {
                    const int op_end = op.exp_start + op.len;
                    if (j.prefill_done >= op.exp_start && j.prefill_done < op_end) {
                        c = std::min(c, op_end - j.prefill_done);
                        chunk_is_img = op.is_img;
                        chunk_img_idx = op.img_idx;
                        chunk_img_off = j.prefill_done - op.exp_start;
                        break;
                    }
                }
            }
            if (j.split_pos > j.prefill_done && j.prefill_done + c > j.split_pos) {
                c = j.split_pos - j.prefill_done;
            }
            const bool is_last = (j.prefill_done + c == total_len);
            const bool want_sample = is_last && (j.max_new > 0) && (j.temp > 0.0f);
            const bool want_greedy = is_last && (j.max_new > 0) && (j.temp <= 0.0f);
            auto t0 = std::chrono::steady_clock::now();
            const uint64_t eh0 = eng.stats().vram_expert_hits + eng.stats().peer_expert_hits;
            const uint64_t el0 = eng.stats().total_expert_lookups;
            bool ok_pp = false;
            if (chunk_is_img) {
                std::vector<float> lg;
                const uint16_t* ep = j.enc_imgs[(size_t)chunk_img_idx].bf16.data() + (size_t)chunk_img_off * (size_t)cfg.dim;
                ok_pp = eng.forward_embeddings_bf16(ep, c, want_sample, want_sample ? &lg : nullptr,
                                                    want_greedy ? &j.next_id : nullptr, err,
                                                    seq.data() + j.prefill_done);
                if (ok_pp && want_sample) {
                    j.next_id = sample_logits(lg, j.temp, j.top_p, j.min_p, j.top_k, j.rng);
                }
            } else if (want_sample) {
                ok_pp = eng.forward_and_sample(seq.data() + j.prefill_done, c, j.temp, j.top_p, j.min_p, j.top_k, j.rng(), &j.next_id, err);
            } else {
                ok_pp = eng.forward_tokens(seq.data() + j.prefill_done, c, false, nullptr, want_greedy ? &j.next_id : nullptr, err);
            }
            if (!ok_pp) { emit_err(j.rid, err); jobs[(size_t)prefill_slot] = SlotJob{}; continue; }
            j.exp_hits += (eng.stats().vram_expert_hits + eng.stats().peer_expert_hits) - eh0;
            j.exp_lookups += eng.stats().total_expert_lookups - el0;
            j.prefill_done += c;
            const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            j.pp_ms += dt_ms;
            if (use_cache && j.split_pos > 0 && j.prefill_done == j.split_pos && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
            std::printf("PP %lld %d %zu %.2f %.2f %d\n", (long long)j.rid, j.prefill_done, seq.size(),
                        j.pp_ms, (double)(j.prefill_done - j.reused) / std::max(j.pp_ms / 1000.0, 1e-9), j.reused);
            std::fflush(stdout);

            if (is_last) {
                // Save end-of-prefill checkpoint BEFORE [THINK]...[/THINK] generation so Turn 2 reuses 99%+ of KV
                // even when clients strip reasoning blocks from conversation history.
                if (use_cache && eng.cur_pos() >= 16) eng.save_prefix_checkpoint();
                // Release host-side image embeddings once prefill completes.
                j.enc_imgs.clear();
                j.enc_imgs.shrink_to_fit();
                if (j.max_new == 0) {
                    finish_job(prefill_slot, "length", false);
                } else {
                    j.tg0 = std::chrono::steady_clock::now();
                    std::printf("T %lld %d\n", (long long)j.rid, j.next_id);
                    std::fflush(stdout);
                    j.gen_cnt = 1;
                    strata::core::slot_hold_emitted(j.hold_state, j.next_id);
                    if (j.next_id == TekkenTokenizer::ID_EOS) finish_job(prefill_slot, "stop", true);
                    else if (strata::core::slot_hold_reached(j.hold_state, j.gen_cnt, j.max_new)) finish_job(prefill_slot, "hold", false);
                    else if (j.gen_cnt >= j.max_new) finish_job(prefill_slot, "length", true);
                    else j.state = JobState::DECODE;
                }
            }
            if (!batch_mode) continue;
        }

        // 2. Advance ALL actively decoding slots in ONE batched step (or solo step if 1 active)!
        if (!decode_slots.empty()) {
            const int B = (int)decode_slots.size();
            std::string err;
            const bool use_mtp = eng.placement().mtp_loaded;
            if (use_mtp) {
                NcEngine::BatchMtpItem mitems[4] = {};
                std::vector<int> out_toks[4];
                int step_acc[4] = {}, step_drf[4] = {};
                for (int b = 0; b < B; ++b) {
                    const int s = decode_slots[(size_t)b];
                    auto& j = jobs[(size_t)s];
                    const int draft_cap = nc_serve_max_drafts(j.gen_cnt, strata::core::slot_cap(j.max_new, j.hold_state));
                    mitems[b].slot = s;
                    mitems[b].last_token = j.next_id;
                    mitems[b].max_drafts = (j.temp > 0.0f && !opts.mtp_sample) ? 0 : draft_cap;
                    mitems[b].temp = j.temp;
                    mitems[b].top_p = j.top_p;
                    mitems[b].min_p = j.min_p;
                    mitems[b].top_k = j.top_k;
                    mitems[b].rng = &j.rng;
                    mitems[b].out_accepted = &step_acc[b];
                    mitems[b].out_drafted = &step_drf[b];
                    mitems[b].stop_token = TekkenTokenizer::ID_EOS;
                }
                const uint64_t eh0 = eng.stats().vram_expert_hits + eng.stats().peer_expert_hits;
                const uint64_t el0 = eng.stats().total_expert_lookups;
                if (!eng.step_batch_mtp(mitems, B, out_toks, err)) {
                    for (int b = 0; b < B; ++b) {
                        const int s = decode_slots[(size_t)b];
                        emit_err(jobs[(size_t)s].rid, err);
                        jobs[(size_t)s] = SlotJob{};
                    }
                    continue;
                }
                const uint64_t d_eh = (eng.stats().vram_expert_hits + eng.stats().peer_expert_hits) - eh0;
                const uint64_t d_el = eng.stats().total_expert_lookups - el0;
                uint64_t tot_rows = 0;
                for (int b = 0; b < B; ++b) tot_rows += (uint64_t)(1 + step_drf[b]);
                for (int b = 0; b < B; ++b) {
                    const int s = decode_slots[(size_t)b];
                    auto& j = jobs[(size_t)s];
                    j.mtp_accepted += (uint64_t)step_acc[b];
                    j.mtp_drafted  += (uint64_t)step_drf[b];
                    const uint64_t w = (uint64_t)(1 + step_drf[b]);
                    j.exp_hits    += (tot_rows > 0) ? (d_eh * w / tot_rows) : (d_eh / (uint64_t)B);
                    j.exp_lookups += (tot_rows > 0) ? (d_el * w / tot_rows) : (d_el / (uint64_t)B);
                    const char* done_reason = nullptr;
                    for (size_t si = 0; si < out_toks[b].size(); ++si) {
                        const int tid = out_toks[b][si];
                        std::printf("T %lld %d\n", (long long)j.rid, tid);
                        j.gen_cnt++;
                        j.next_id = tid;
                        strata::core::slot_hold_emitted(j.hold_state, tid);
                        if (tid == TekkenTokenizer::ID_EOS) { done_reason = "stop"; break; }
                        if (strata::core::slot_hold_reached(j.hold_state, j.gen_cnt, j.max_new)) { done_reason = "hold"; break; }
                        if (j.gen_cnt >= j.max_new) { done_reason = "length"; break; }
                    }
                    std::fflush(stdout);
                    if (done_reason) {
                        finish_job(s, done_reason, std::strcmp(done_reason, "hold") != 0);
                        if (swap_current_slot == s) swap_current_slot = -1;
                    }
                }
            } else {
                NcEngine::BatchDecodeItem ditems[4] = {};
                int out_t[4] = {};
                for (int b = 0; b < B; ++b) {
                    const int s = decode_slots[(size_t)b];
                    auto& j = jobs[(size_t)s];
                    ditems[b].slot = s;
                    ditems[b].token_id = j.next_id;
                    ditems[b].temp = j.temp;
                    ditems[b].top_p = j.top_p;
                    ditems[b].min_p = j.min_p;
                    ditems[b].top_k = j.top_k;
                    ditems[b].seed = j.rng();
                }
                const uint64_t eh0 = eng.stats().vram_expert_hits + eng.stats().peer_expert_hits;
                const uint64_t el0 = eng.stats().total_expert_lookups;
                if (!eng.forward_batch_decode(ditems, B, out_t, err)) {
                    for (int b = 0; b < B; ++b) {
                        const int s = decode_slots[(size_t)b];
                        emit_err(jobs[(size_t)s].rid, err);
                        jobs[(size_t)s] = SlotJob{};
                    }
                    continue;
                }
                const uint64_t d_eh = (eng.stats().vram_expert_hits + eng.stats().peer_expert_hits) - eh0;
                const uint64_t d_el = eng.stats().total_expert_lookups - el0;
                for (int b = 0; b < B; ++b) {
                    const int s = decode_slots[(size_t)b];
                    auto& j = jobs[(size_t)s];
                    j.exp_hits    += d_eh / (uint64_t)B;
                    j.exp_lookups += d_el / (uint64_t)B;
                    const int tid = out_t[b];
                    std::printf("T %lld %d\n", (long long)j.rid, tid);
                    std::fflush(stdout);
                    j.gen_cnt++;
                    j.next_id = tid;
                    strata::core::slot_hold_emitted(j.hold_state, tid);
                    if (tid == TekkenTokenizer::ID_EOS) { finish_job(s, "stop", true); if (swap_current_slot == s) swap_current_slot = -1; }
                    else if (strata::core::slot_hold_reached(j.hold_state, j.gen_cnt, j.max_new)) { finish_job(s, "hold", false); if (swap_current_slot == s) swap_current_slot = -1; }
                    else if (j.gen_cnt >= j.max_new) { finish_job(s, "length", true); if (swap_current_slot == s) swap_current_slot = -1; }
                }
            }
        }
    }

    if (async_cpu_vision) {
        {
            std::lock_guard<std::mutex> lk(vq.mu);
            vq.stop = true;
            vq.pending.clear();
        }
        vq.cv.notify_all();
        if (vision_thread.joinable()) vision_thread.join();
    }
    if (stdin_thread.joinable()) stdin_thread.join();
    return 0;
}

int run_serve(NcEngine& eng, const NcEngineOpts& opts, bool prompt_cache) {
    if (eng.parallel_slots() > 1) return run_serve_multi(eng, opts, prompt_cache);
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
    std::printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=%d blocks=%d vocab=%d chunk=%d "
                "vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=%d\n",
                pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, eng.max_chunk(),
                total_gpu_experts, pl.total_moe_experts,
                total_gpu_experts, pl.total_moe_experts, expert_cache_mib,
                (int)pl.mtp_loaded, (int)eng.has_mmproj());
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
                    uint64_t hash = 0;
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
                    if (!eng.encode_image_file(image_paths[k], enc_imgs[k].bf16, enc_imgs[k].tokens, err, &enc_imgs[k].hash)) {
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

                // Build content-hashed expanded token stream so follow-up multimodal turns reuse cached KV across images.
                struct PrefillOp {
                    bool is_image = false;
                    int exp_start = 0;
                    int len = 0;
                    int img_idx = -1;
                };
                std::vector<int> expanded_ids;
                expanded_ids.reserve(effective_prompt_tokens);
                std::vector<PrefillOp> ops;
                auto push_text = [&](int src_off, int len) {
                    if (len <= 0) return;
                    const int es = (int)expanded_ids.size();
                    for (int i = 0; i < len; ++i) expanded_ids.push_back(ids[(size_t)(src_off + i)]);
                    if (!ops.empty() && !ops.back().is_image) ops.back().len += len;
                    else ops.push_back({false, es, len, -1});
                };
                auto push_img = [&](int k) {
                    const int ntok = enc_imgs[(size_t)k].tokens;
                    const uint64_t h = enc_imgs[(size_t)k].hash;
                    if (ntok > 0) {
                        const int es = (int)expanded_ids.size();
                        for (int t = 0; t < ntok; ++t) expanded_ids.push_back(nc_image_token_sentinel(h, t));
                        ops.push_back({true, es, ntok, k});
                    }
                    const int es_end = (int)expanded_ids.size();
                    expanded_ids.push_back(TekkenTokenizer::ID_IMG_END);
                    if (!ops.empty() && !ops.back().is_image) ops.back().len += 1;
                    else ops.push_back({false, es_end, 1, -1});
                };
                if (replace_placeholders) {
                    int cur = 0;
                    for (size_t k = 0; k < image_paths.size(); ++k) {
                        if (img_pos[k] > cur) push_text(cur, img_pos[k] - cur);
                        push_img((int)k);
                        cur = img_pos[k] + 1;
                    }
                    if (cur < (int)ids.size()) push_text(cur, (int)ids.size() - cur);
                } else {
                    if (fallback_pos > 0) push_text(0, fallback_pos);
                    for (size_t k = 0; k < image_paths.size(); ++k) push_img((int)k);
                    if (fallback_pos < (int)ids.size()) push_text(fallback_pos, (int)ids.size() - fallback_pos);
                }

                if (use_cache) reused = eng.reuse_prefix(expanded_ids.data(), (int)expanded_ids.size(), err);
                else eng.reset_state();
                if (reused < 0) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
                if (reused > 0) {
                    std::printf("RESUME %d\n", reused);
                    std::fflush(stdout);
                }
                const int mm_split_pos = use_cache ? nc_prefix_split_pos(
                    expanded_ids.data(), (int)expanded_ids.size(), reused,
                    TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END) : 0;

                eng.reset_stats();
                int forwarded = 0;
                int cur_exp = reused;
                const int total_exp = (int)expanded_ids.size();
                while (cur_exp < total_exp) {
                    if (is_stopped()) {
                        stopped_prefill = true;
                        break;
                    }
                    int chunk = std::min(total_exp - cur_exp, step_chunk);
                    bool is_img_chunk = false;
                    int img_k = -1, img_off = 0;
                    for (const auto& op : ops) {
                        const int op_end = op.exp_start + op.len;
                        if (cur_exp >= op.exp_start && cur_exp < op_end) {
                            chunk = std::min(chunk, op_end - cur_exp);
                            is_img_chunk = op.is_image;
                            img_k = op.img_idx;
                            img_off = cur_exp - op.exp_start;
                            break;
                        }
                    }
                    if (mm_split_pos > cur_exp && cur_exp + chunk > mm_split_pos) {
                        chunk = mm_split_pos - cur_exp;
                    }
                    const bool is_last = (cur_exp + chunk == total_exp);
                    const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                    int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                    bool fwd_ok = is_img_chunk
                        ? eng.forward_embeddings_bf16(enc_imgs[(size_t)img_k].bf16.data() + (size_t)img_off * (size_t)cfg.dim,
                                                      chunk, want_logits,
                                                      want_logits ? &logits : nullptr, greedy_ptr, err,
                                                      expanded_ids.data() + cur_exp)
                        : eng.forward_tokens(expanded_ids.data() + cur_exp, chunk, want_logits,
                                             want_logits ? &logits : nullptr, greedy_ptr, err);
                    if (!fwd_ok) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        prefill_err = true;
                        break;
                    }
                    cur_exp += chunk;
                    forwarded += chunk;
                    if (mm_split_pos > 0 && cur_exp == mm_split_pos && eng.cur_pos() >= 16) {
                        eng.save_prefix_checkpoint();
                    }
                    const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)forwarded * 1000.0 / cur_pp_ms) : 0.0;
                    std::printf("PP %d %zu %.2f %.2f\n", cur_exp, effective_prompt_tokens, cur_pp_ms, pp_tps);
                    std::fflush(stdout);
                }
                if (prefill_err) continue;
                pp_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            } else {
                if (use_cache) reused = eng.reuse_prefix(ids.data(), (int)ids.size(), err);
                else eng.reset_state();
                if (reused < 0) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
                if (reused > 0) {
                    std::printf("RESUME %d\n", reused);
                    std::fflush(stdout);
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
                    if (split_pos > 0 && reused + off == split_pos && eng.cur_pos() >= 16) {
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

            if (use_cache && !stopped_prefill && eng.cur_pos() >= 16) {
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
                                              cvec_gate.enabled() ? &cvec_gate : nullptr, TekkenTokenizer::ID_EOS)
                        : eng.step_mtp_sample(next_id, opts.mtp_depth, sp, rng, step_toks, err, step_max_drafts,
                                              cvec_gate.enabled() ? &cvec_gate : nullptr, TekkenTokenizer::ID_EOS);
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

}  // namespace

int main(int argc, char** argv) {
    NcEngineOpts opts;
    std::string chat_msg, system_msg, prompt_txt, ids_csv, image_path;
    std::string reasoning_effort = "low";
    std::string pp_csv = "512,2048";
    int gen_n = 128;
    int bench_tg = 128;
    int bench_repeats = 1;
    bool explicit_gpu_ids = false, prompt_cache = true;
    bool elastic_given = false;
    std::optional<std::string> kv;
    bool peer_auto = false;
    int num_gpus_flag = -1;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    bool seed_explicit = false;
    bool do_info = false, do_bench = false, do_serve = false;
    NcHttpServerConfig http_cfg;
    int http_port = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version") { std::printf(TUNDRA_PRODUCT "-nemochonk %s\n", TUNDRA_PRODUCT_VERSION); return 0; }
        else if (a == "--info") do_info = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--no-prompt-cache") prompt_cache = false;
        else if (a == "--prompt-cache") prompt_cache = (std::atoi(nx().c_str()) != 0);
        else if (a == "--port") http_port = std::atoi(nx().c_str());
        else if (a == "--host") http_cfg.host = nx();
        else if (a == "--served-model-name") http_cfg.served_model_name = nx();
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--chat") chat_msg = nx();
        else if (a == "--system") system_msg = nx();
        else if (a == "--reasoning") reasoning_effort = nx();
        else if (a == "--prompt") prompt_txt = nx();
        else if (a == "--ids") ids_csv = nx();
        else if (a == "--gen") gen_n = std::atoi(nx().c_str());
        else if (a == "--gpus") num_gpus_flag = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") { opts.gpu_ids = parse_csv_ints(nx()); explicit_gpu_ids = true; }
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--peer-auto") peer_auto = std::atoi(nx().c_str()) != 0;
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--tp") {
            const std::string v = nx();
            if (v == "auto" || v == "0") opts.tp_size = 0;
            else if (v == "1" || v == "split") opts.tp_size = 1;
            else if (v == "2" || v == "tp2") opts.tp_size = 2;
            else { std::fprintf(stderr, "ERROR: --tp must be auto, 1, or 2 (got '%s')\n", v.c_str()); return 1; }
        }
        else if (a == "--tp-replicate-shared") opts.tp_replicate_shared = (std::atoi(nx().c_str()) != 0) ? 1 : 0;
        else if (a == "--parallel") opts.parallel_slots = std::atoi(nx().c_str());
        else if (a == "--parallel-mode") opts.parallel_mode = nx();
        else if (a == "--ctx" || a == "--max-context") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk") opts.max_chunk = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--elastic") {
            const std::string v = nx();
            opts.elastic = (v == "1" || v == "on" || v == "true");
            elastic_given = true;
        }
        else if (a == "--kv-init") opts.kv_init_tokens = std::max(256, std::atoi(nx().c_str()));
        else if (a == "--kv" || a == "--kv-type") kv = nx();
        else if (a.rfind("--kv-type=", 0) == 0 || a.rfind("--kv=", 0) == 0) kv = a.substr(a.find('=') + 1);
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--expert-profile") opts.expert_profile = nx();
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx().c_str());
        else if (a == "--seed") { uint64_t uv = seed; if (parse_u64_safe(nx(), uv)) { seed = uv; seed_explicit = true; } }
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-dir" || a == "--mtp-gguf") { opts.mtp_dir = nx(); opts.load_mtp = true; }
        else if (a == "--mtp-depth") opts.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--mtp-adaptive") opts.mtp_adaptive = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cuda-graph") opts.cuda_graph = (std::atoi(nx().c_str()) != 0) ? 1 : 0;
        else if (a == "--mtp-sample") opts.mtp_sample = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mmproj") opts.mmproj_path = nx();
        else if (a == "--vision-mode") opts.vision_mode = nx();
        else if (a == "--image") image_path = nx();
        else if (a == "--lookup") opts.lookup_min_match = std::atoi(nx().c_str());
        else if (a == "--lookup-max-t") opts.lookup_max_t = std::atoi(nx().c_str());
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--cvec") opts.cvec_file = nx();
        else if (a == "--cvec-scale") {
            if (!tundra::core::parse_cvec_finite_float(nx(), opts.cvec_scale)) {
                std::fprintf(stderr, "--cvec-scale expects a finite number\n");
                return 2;
            }
            opts.cvec_scale_explicit = true;
        }
        else if (a == "--cvec-layers") {
            auto index = [](const std::string& v, int& out) {
                auto end = v.data() + v.size();
                auto r = std::from_chars(v.data(), end, out);
                return r.ec == std::errc{} && r.ptr == end && out >= 0;
            };
            const std::string first = nx();
            const size_t colon = first.find(':');
            bool ok_range = false;
            if (colon != std::string::npos) {
                ok_range = index(first.substr(0, colon), opts.cvec_first) &&
                           index(first.substr(colon + 1), opts.cvec_last);
            } else {
                ok_range = index(first, opts.cvec_first) && index(nx(), opts.cvec_last);
            }
            if (!ok_range || opts.cvec_first > opts.cvec_last) {
                std::fprintf(stderr, "--cvec-layers expects 0 <= A <= B (A:B or A B)\n");
                return 2;
            }
        }
        else if (a == "--cvec-start") {
            if (!tundra::core::parse_cvec_nonneg_int(nx(), opts.cvec_start)) {
                std::fprintf(stderr, "--cvec-start expects an integer >= 0\n");
                return 2;
            }
            opts.cvec_start_explicit = true;
        }
        else if (a == "--cvec-gate") {
            if (!tundra::core::parse_cvec_gate(nx(), opts.cvec_gate)) {
                std::fprintf(stderr, "--cvec-gate expects 'think' or 'always'\n");
                return 2;
            }
            opts.cvec_gate_explicit = true;
        }
        else if (a == "--cvec-deadline") {
            if (!tundra::core::parse_cvec_nonneg_int(nx(), opts.cvec_deadline)) {
                std::fprintf(stderr, "--cvec-deadline expects an integer >= 0\n");
                return 2;
            }
            opts.cvec_deadline_explicit = true;
        }
        else if (a == "--pp") pp_csv = nx();
        else if (a == "--tg") bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") bench_repeats = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (!strata::nemochonk::nc_parse_kv(strata::nemochonk::nc_kv_env(kv, do_info), opts.kv_type, opts.max_ctx > 32768))
        return 2;
    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_usage();
        return 2;
    }
    if (do_info) return run_info(opts.model_dir);

    if (num_gpus_flag > 0 && !explicit_gpu_ids) {
        opts.gpu_ids.clear();
        for (int g = 0; g < num_gpus_flag; ++g) opts.gpu_ids.push_back(g);
    }

    // --peer-auto (opt-in): Peer-Direct puts every dense layer, the KV cache, the LRU promotions and the per-layer
    // routing reads on the primary card, while the peer only holds a static expert tier, so the primary should be the
    // card on the faster host link (docs/NEMOCHONK.md, "Choosing the primary GPU"). Measure both links; swap the
    // cards when the peer's is clearly faster (twice in a row) and either card can hold the primary's share.
    if (peer_auto && opts.peer_device >= 0 && opts.gpu_ids.size() == 1 && opts.peer_device != opts.gpu_ids[0]) {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        const bool direct = opts.peer_direct_signal >= 0 ? opts.peer_direct_signal != 0
                                                         : (env_ds != nullptr && std::atoi(env_ds) != 0);
        if (!direct) {
            std::fprintf(stderr, "[nc] --peer-auto: needs Peer-Direct (--peer-direct 1); the GPU order is kept\n");
        } else {
            const int prim = opts.gpu_ids[0], peer = opts.peer_device;
            const NcHostLink lp = nc_probe_host_link(prim);
            const NcHostLink lq = nc_probe_host_link(peer);
            if (!lp.ok || !lq.ok) {
                std::fprintf(stderr, "[nc] --peer-auto: the host link measurement failed; the GPU order is kept\n");
            } else {
                std::fprintf(stderr, "[nc] --peer-auto: primary GPU %d %.1f GB/s H2D, %.0f us 4 KiB D2H | "
                             "peer GPU %d %.1f GB/s H2D, %.0f us 4 KiB D2H\n",
                             prim, lp.h2d_gbs, lp.d2h_small_us, peer, lq.h2d_gbs, lq.d2h_small_us);
                bool better = nc_peer_link_better(lp, lq);
                if (better) better = nc_peer_link_better(nc_probe_host_link(prim), nc_probe_host_link(peer));
                if (!better) {
                    std::fprintf(stderr, "[nc] --peer-auto: the primary GPU %d keeps its role\n", prim);
                } else if (!nc_peer_swap_safe(lp, lq)) {
                    std::fprintf(stderr, "[nc] --peer-auto: the peer GPU %d has the faster link but differs in SM or VRAM; "
                                 "the GPU order is kept (swap --gpu-ids / --peer-device by hand if it fits)\n", peer);
                } else {
                    opts.gpu_ids[0] = peer;
                    opts.peer_device = prim;
                    std::fprintf(stderr, "[nc] --peer-auto: GPU %d (faster host link) is now the primary, GPU %d the peer\n",
                                 peer, prim);
                }
            }
        }
    }

    // Load tokenizer when needed
    TekkenTokenizer tok;
    std::string err;
    if (!do_serve && (http_port > 0 || do_bench || !chat_msg.empty() || !prompt_txt.empty() || gen_n > 0)) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load_auto(opts.model_dir, err)) {
            std::fprintf(stderr, "ERROR loading tokenizer: %s\n", err.c_str());
            return 1;
        }
        double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size, ts);
    }

    if (opts.max_ctx > 32768) {
#ifndef NEMOCHONK_HIP
        if (!elastic_given) opts.elastic = true;
#endif
    }

    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        if (err.rfind("cvec:", 0) == 0) return 2;
        return 1;
    }

    if (do_serve) return run_serve(eng, opts, prompt_cache);
    if (http_port > 0) {
        http_cfg.port = http_port;
        http_cfg.prompt_cache = prompt_cache;
        http_cfg.default_reasoning_effort = reasoning_effort;
        http_cfg.default_temp = temp;
        http_cfg.default_top_p = top_p;
        http_cfg.default_min_p = min_p;
        http_cfg.default_top_k = top_k;
        http_cfg.default_seed = seed;
        http_cfg.has_default_seed = seed_explicit;
        http_cfg.default_max_tokens = (gen_n > 128) ? gen_n : 2048;
        return run_openai_http_server(eng, tok, opts, http_cfg, sample_logits);
    }

    if (do_bench && eng.parallel_slots() > 1) {
        const int n_sl = eng.parallel_slots();
        const bool is_b = eng.parallel_is_batch();
        auto pp_lens = parse_csv_ints(pp_csv);
        std::printf("\n| Parallel | Mode | GPUs | Prompt (tok) | Gen/Slot | Total Gen | Per-Slot tg (tok/s) | Aggregate tg (tok/s) | Swap (ms) |\n");
        std::printf("|---|---|---:|---:|---:|---:|---:|---:|---:|\n");

        const std::vector<std::string> topic_tails = {
            "Explain in clear technical detail how tensor parallelism splits attention heads and MoE intermediates across two GPUs.",
            "Write a clean Python implementation of a lock-free ring buffer and explain its memory ordering guarantees.",
            "Compare sparse attention indexing with linear recurrent state updates for long-context code comprehension.",
            "Describe how speculative multi-token prediction verifies draft tokens and rolls back recurrent state on mismatch."
        };
        std::string seed_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts. "
            "def binary_search(arr, target):\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target: return mid\n"
            "        if arr[mid] < target: lo = mid + 1\n"
            "        else: hi = mid - 1\n"
            "    return -1\n\n";
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};

        auto make_slot_prompt = [&](int pp_n, int s) {
            std::vector<int> tail = tok.encode_plain(topic_tails[(size_t)s % topic_tails.size()]);
            std::vector<int> pr;
            pr.reserve((size_t)pp_n + 64);
            pr.push_back(TekkenTokenizer::ID_BOS);
            pr.push_back(TekkenTokenizer::ID_INST);
            // Distinct opening token offset per slot so prompts diverge from the start (realistic independent tabs).
            pr.push_back(1200 + s * 37);
            while ((int)pr.size() + (int)tail.size() + 1 < pp_n) {
                pr.insert(pr.end(), unit.begin(), unit.end());
            }
            pr.resize((size_t)std::max(3, pp_n - (int)tail.size() - 1));
            pr.insert(pr.end(), tail.begin(), tail.end());
            pr.push_back(TekkenTokenizer::ID_INST_END);
            if ((int)pr.size() > pp_n) pr.resize((size_t)pp_n);
            return pr;
        };

        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg + 16 > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            std::vector<std::vector<int>> prompts((size_t)n_sl);
            for (int s = 0; s < n_sl; ++s) prompts[(size_t)s] = make_slot_prompt(pp_n, s);

            for (int rep = 0; rep < bench_repeats; ++rep) {
                for (int s = 0; s < n_sl; ++s) eng.reset_slot(s);
                eng.reset_stats();
                std::vector<int> cur_tok((size_t)n_sl, 0);
                for (int s = 0; s < n_sl; ++s) {
                    if (!eng.select_slot(s, err) ||
                        !eng.forward_tokens(prompts[(size_t)s].data(), pp_n, false, nullptr, &cur_tok[(size_t)s], err)) {
                        std::fprintf(stderr, "BENCH ERROR (parallel pp slot %d): %s\n", s, err.c_str());
                        return 1;
                    }
                }
                eng.reset_stats();
                auto tg0 = std::chrono::steady_clock::now();
                std::vector<int> gen_cnt((size_t)n_sl, 0);
                if (is_b) {
                    // True concurrent batched decode across all active slots simultaneously.
                    for (;;) {
                        int active[4] = {}, B = 0;
                        for (int s = 0; s < n_sl; ++s) {
                            if (gen_cnt[(size_t)s] < bench_tg) {
                                if (cur_tok[(size_t)s] == TekkenTokenizer::ID_EOS) cur_tok[(size_t)s] = 1500 + (gen_cnt[(size_t)s] % 5000);
                                active[B++] = s;
                            }
                        }
                        if (B == 0) break;
                        if (opts.load_mtp) {
                            NcEngine::BatchMtpItem mitems[4] = {};
                            std::vector<int> step_out[4];
                            for (int b = 0; b < B; ++b) {
                                const int s = active[b];
                                mitems[b].slot = s;
                                mitems[b].last_token = cur_tok[(size_t)s];
                                mitems[b].max_drafts = std::min(opts.mtp_depth, std::max(0, bench_tg - gen_cnt[(size_t)s] - 1));
                                mitems[b].temp = 0.0f;
                            }
                            if (!eng.step_batch_mtp(mitems, B, step_out, err)) {
                                std::fprintf(stderr, "BENCH ERROR (parallel batch mtp): %s\n", err.c_str());
                                return 1;
                            }
                            for (int b = 0; b < B; ++b) {
                                const int s = active[b];
                                gen_cnt[(size_t)s] += (int)step_out[b].size();
                                cur_tok[(size_t)s] = step_out[b].back();
                            }
                        } else {
                            NcEngine::BatchDecodeItem ditems[4] = {};
                            int out_t[4] = {};
                            for (int b = 0; b < B; ++b) {
                                const int s = active[b];
                                ditems[b].slot = s;
                                ditems[b].token_id = cur_tok[(size_t)s];
                                ditems[b].temp = 0.0f;
                            }
                            if (!eng.forward_batch_decode(ditems, B, out_t, err)) {
                                std::fprintf(stderr, "BENCH ERROR (parallel batch tg): %s\n", err.c_str());
                                return 1;
                            }
                            for (int b = 0; b < B; ++b) {
                                const int s = active[b];
                                gen_cnt[(size_t)s] += 1;
                                cur_tok[(size_t)s] = out_t[b];
                            }
                        }
                    }
                } else {
                    // Swap mode: turn-taking across all N warm slots (swaps in each warm slot from host RAM with 0 re-prefill).
                    for (int s = 0; s < n_sl; ++s) {
                        if (!eng.select_slot(s, err)) { std::fprintf(stderr, "BENCH ERROR (swap select): %s\n", err.c_str()); return 1; }
                        while (gen_cnt[(size_t)s] < bench_tg) {
                            if (cur_tok[(size_t)s] == TekkenTokenizer::ID_EOS) cur_tok[(size_t)s] = 1500 + (gen_cnt[(size_t)s] % 5000);
                            if (opts.load_mtp) {
                                std::vector<int> step_toks;
                                if (!eng.step_mtp_greedy(cur_tok[(size_t)s], opts.mtp_depth, step_toks, err)) {
                                    std::fprintf(stderr, "BENCH ERROR (swap mtp): %s\n", err.c_str()); return 1;
                                }
                                gen_cnt[(size_t)s] += (int)step_toks.size();
                                cur_tok[(size_t)s] = step_toks.back();
                            } else {
                                if (!eng.forward_tokens(&cur_tok[(size_t)s], 1, false, nullptr, &cur_tok[(size_t)s], err)) {
                                    std::fprintf(stderr, "BENCH ERROR (swap tg): %s\n", err.c_str()); return 1;
                                }
                                gen_cnt[(size_t)s] += 1;
                            }
                        }
                    }
                }
                const double tg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
                int total_gen = 0;
                for (int g_i : gen_cnt) total_gen += g_i;
                const double agg_tps = (double)total_gen / std::max(tg_s, 1e-9);
                const double per_tps = agg_tps / (double)n_sl;
                const auto& st = eng.stats();
                const char* mode_lbl = opts.load_mtp ? "MTP" : "Base";
                std::printf("| %dx %s | %s | %d | %d | %d | %d | %.2f | %.2f | %.1f |\n",
                            n_sl, is_b ? "batch" : "swap", mode_lbl, eng.placement().num_gpus,
                            pp_n, bench_tg, total_gen, per_tps, agg_tps, st.slot_swap_ms);
                if (st.mtp_steps > 0) {
                    std::fprintf(stderr, "[nc] Parallel MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step) | swaps=%llu (%.1f ms)\n",
                                 (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                                 100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                                 (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps,
                                 (unsigned long long)st.slot_swaps, st.slot_swap_ms);
                }
                std::fflush(stdout);
            }
        }
        return 0;
    }

    if (do_bench) {
        auto pp_lens = parse_csv_ints(pp_csv);
        std::printf("\n| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit%% | Promotes |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        // Build deterministic realistic English+code token sequence so MoE routing & MTP acceptance match real workloads
                std::string seed_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
            "During inference on multi-GPU workstations, hot experts stay pinned in GPU VRAM while cold experts "
            "execute on multi-threaded AVX2 CPU cores overlapped with the mixer block. "
            "def fibonacci(n: int) -> int:\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n\n";
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};
        std::vector<int> tail = tok.encode_plain(
            "Summarize the architecture and write a concise Python implementation of binary search.");
        auto make_prompt = [&](int pp_n) {
            std::vector<int> pr;
            pr.reserve((size_t)pp_n + 64);
            pr.push_back(TekkenTokenizer::ID_BOS);
            pr.push_back(TekkenTokenizer::ID_INST);
            while ((int)pr.size() + (int)tail.size() + 1 < pp_n) {
                pr.insert(pr.end(), unit.begin(), unit.end());
            }
            pr.resize((size_t)std::max(2, pp_n - (int)tail.size() - 1));
            pr.insert(pr.end(), tail.begin(), tail.end());
            pr.push_back(TekkenTokenizer::ID_INST_END);
            if ((int)pr.size() > pp_n) pr.resize((size_t)pp_n);
            return pr;
        };

        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            auto cur_prompt = make_prompt(pp_n);
            for (int rep = 0; rep < bench_repeats; ++rep) {
                eng.reset_state();
                eng.reset_stats();
                int next_id = 0;
                auto t0 = std::chrono::steady_clock::now();
                if (!eng.forward_tokens(cur_prompt.data(), pp_n, false, nullptr, &next_id, err)) {
                    std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                    return 1;
                }
                auto t1 = std::chrono::steady_clock::now();
                double pp_s = std::chrono::duration<double>(t1 - t0).count();
                double pp_tps = (double)pp_n / pp_s;

                eng.reset_stats();
                auto tg0 = std::chrono::steady_clock::now();
                int generated = 0;
                while (generated < bench_tg) {
                    if (next_id == TekkenTokenizer::ID_EOS) next_id = 1500 + (generated % 5000);
                    if (opts.load_mtp || opts.lookup_min_match > 0) {
                        std::vector<int> step_toks;
                        if (!eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)) {
                            std::fprintf(stderr, "BENCH ERROR (mtp): %s\n", err.c_str());
                            return 1;
                        }
                        generated += (int)step_toks.size();
                        next_id = step_toks.back();
                    } else {
                        if (!eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)) {
                            std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                            return 1;
                        }
                        generated++;
                    }
                }
                auto tg1 = std::chrono::steady_clock::now();
                double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                double tg_tps = (double)generated / tg_s;

                const auto& st = eng.stats();
                double hit_pct = st.total_expert_lookups > 0
                    ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
                const char* mode_lbl = (opts.load_mtp && opts.lookup_min_match > 0) ? "MTP+Lookup"
                                     : (opts.load_mtp ? "MTP" : (opts.lookup_min_match > 0 ? "Lookup" : "Base"));
                std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                            mode_lbl,
                            eng.placement().num_gpus, pp_n, generated, pp_tps, tg_tps, hit_pct,
                            (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
                std::fflush(stdout);
            }
        }
        return 0;
    }

    // Build prompt token IDs
    std::vector<int> prompt_ids;
    if (!ids_csv.empty()) {
        prompt_ids = parse_csv_ints(ids_csv);
    } else if (!chat_msg.empty()) {
        prompt_ids = tok.encode_chat_v15(chat_msg, system_msg, reasoning_effort);
    } else if (!prompt_txt.empty()) {
        prompt_ids.push_back(TekkenTokenizer::ID_BOS);
        auto e = tok.encode_plain(prompt_txt);
        prompt_ids.insert(prompt_ids.end(), e.begin(), e.end());
    } else {
        std::fprintf(stderr, "ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n");
        return 2;
    }

    std::fprintf(stderr, "[nc] Prompt tokens (%zu):", prompt_ids.size());
    for (size_t i = 0; i < std::min<size_t>(24, prompt_ids.size()); ++i) std::fprintf(stderr, " %d", prompt_ids[i]);
    if (prompt_ids.size() > 24) std::fprintf(stderr, " ...");
    std::fprintf(stderr, "\n");

    std::mt19937_64 rng(seed);
    std::vector<float> logits;
    int next_id = 0;
    bool need_logits = (temp > 0.0f) || !opts.dump_taps_dir.empty();

    tundra::core::ReasoningGate cvec_gate;
    if (const auto* cv = eng.additive_cvec_data()) {
        const float eff_scale = opts.cvec_scale_explicit ? opts.cvec_scale : cv->resolved_default_scale();
        const int eff_start = opts.cvec_start_explicit ? opts.cvec_start : cv->resolved_default_start();
        const auto eff_gate = opts.cvec_gate_explicit ? opts.cvec_gate : cv->resolved_default_gate();
        const int eff_deadline = opts.cvec_deadline_explicit ? opts.cvec_deadline : cv->resolved_default_deadline();
        float alpha = 0.0f;
        std::string aerr;
        if (!cv->compute_effective_alpha(eff_scale, opts.cvec_scale_explicit, alpha, aerr)) {
            std::fprintf(stderr, "ERROR loading cvec: %s\n", aerr.c_str());
            return 2;
        }
        cvec_gate.configure(tundra::core::ReasoningDialect::MistralThink, eff_gate,
                            eff_scale, alpha, eff_start, eff_deadline, true,
                            cv->resolved_default_ramp());
        cvec_gate.set_delimiters(TekkenTokenizer::ID_THINK, TekkenTokenizer::ID_THINK_END);
        cvec_gate.apply_metadata_delimiters(*cv);
        cvec_gate.log_loaded("nemochonk", *cv);
        cvec_gate.reset(gen_n);
        cvec_gate.ingest_prompt(prompt_ids.data(), (int)prompt_ids.size());
        eng.set_cvec_cache_key(cvec_gate.cache_key(cv->digest));
        eng.set_additive_cvec_uniform_scale(cvec_gate.current_scale(true));
    }

    auto t_pp0 = std::chrono::steady_clock::now();
    if (!image_path.empty()) {
        if (!eng.has_mmproj()) {
            std::fprintf(stderr, "ERROR: --image requires --mmproj PATH\n");
            return 2;
        }
        std::vector<uint16_t> img_bf16;
        int img_toks = 0;
        if (!eng.encode_image_file(image_path, img_bf16, img_toks, err)) {
            std::fprintf(stderr, "ERROR encoding image: %s\n", err.c_str());
            return 1;
        }
        // Inject image embeddings right after [INST] (or BOS if --prompt)
        int split_idx = 1;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == TekkenTokenizer::ID_INST) { split_idx = (int)i + 1; break; }
        }
        if (!eng.forward_tokens(prompt_ids.data(), split_idx, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in prefill prefix: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_embeddings_bf16(img_bf16.data(), img_toks, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image prefill: %s\n", err.c_str());
            return 1;
        }
        const int img_end_id = 13; // [IMG_END]
        if (!eng.forward_tokens(&img_end_id, 1, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image_end prefill: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_tokens(prompt_ids.data() + split_idx, (int)prompt_ids.size() - split_idx,
                                need_logits, need_logits ? &logits : nullptr, &next_id, err)) {
            std::fprintf(stderr, "ERROR in prefill suffix: %s\n", err.c_str());
            return 1;
        }
    } else if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), need_logits,
                            need_logits ? &logits : nullptr, &next_id, err)) {
        std::fprintf(stderr, "ERROR in prefill: %s\n", err.c_str());
        return 1;
    }
    auto t_pp1 = std::chrono::steady_clock::now();
    double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();

    if (!opts.dump_taps_dir.empty() && !logits.empty()) {
        std::vector<std::pair<float, int>> top;
        top.reserve(logits.size());
        for (int i = 0; i < (int)logits.size(); ++i) top.push_back({logits[(size_t)i], i});
        std::partial_sort(top.begin(), top.begin() + 32, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::ofstream ofs(opts.dump_taps_dir + "/logits_top32.txt");
        for (int i = 0; i < 32; ++i) {
            ofs << i << "\t" << top[(size_t)i].second << "\t" << top[(size_t)i].first
                << "\t" << tok.decode_token(top[(size_t)i].second, true) << "\n";
        }
        std::ofstream lbin(opts.dump_taps_dir + "/last_logits.bin", std::ios::binary);
        lbin.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[nc] Dumped parity taps + top-32 logits to %s\n", opts.dump_taps_dir.c_str());
    }

    if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
    if (gen_n > 0 && cvec_gate.enabled()) {
        int32_t forced_tok = -1;
        bool deadline_just_triggered = false;
        if (cvec_gate.poll_deadline_token(forced_tok, deadline_just_triggered)) {
            if (deadline_just_triggered) cvec_gate.log_deadline("nemochonk");
            next_id = forced_tok;
        }
    }

    eng.reset_stats();
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;
    std::vector<int> gen_ids;
    while (gen_cnt < gen_n) {
        gen_ids.push_back(next_id);
        std::string piece = tok.decode_token(next_id, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        gen_cnt++;
        if (cvec_gate.enabled()) {
            const auto tr = cvec_gate.on_generated_token(next_id);
            cvec_gate.log_transition("nemochonk", tr, next_id);
        }
        if (next_id == TekkenTokenizer::ID_EOS) break;
        if (gen_cnt >= gen_n) break;

        int32_t forced_tok = -1;
        bool deadline_just_triggered = false;
        if (cvec_gate.enabled() && cvec_gate.poll_deadline_token(forced_tok, deadline_just_triggered)) {
            if (deadline_just_triggered) cvec_gate.log_deadline("nemochonk");
            eng.set_additive_cvec_uniform_scale(0.0f);
            if (!eng.forward_tokens(&next_id, 1, false, nullptr, nullptr, err)) {
                std::fprintf(stderr, "\nERROR in deadline decode: %s\n", err.c_str());
                return 1;
            }
            next_id = forced_tok;
            continue;
        }

        int step_max_drafts = -1;
        if (cvec_gate.enabled()) {
            const int rem_dl = cvec_gate.max_tokens_before_deadline();
            if (rem_dl >= 0) {
                step_max_drafts = (std::max)(0, rem_dl - 1);
            }
        }
        if ((opts.load_mtp || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample) &&
            !cvec_gate.deadline_in_progress() && step_max_drafts != 0) {
            std::vector<int> step_toks;
            if (cvec_gate.enabled()) {
                eng.set_additive_cvec_uniform_scale(cvec_gate.current_scale(false));
            }
            const bool step_ok = temp <= 0.0f
                ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err, step_max_drafts,
                                      cvec_gate.enabled() ? &cvec_gate : nullptr)
                : eng.step_mtp_sample(next_id, opts.mtp_depth, NcSamplingParams{temp, top_p, min_p, top_k}, rng,
                                      step_toks, err, step_max_drafts, cvec_gate.enabled() ? &cvec_gate : nullptr);
            if (!step_ok) {
                std::fprintf(stderr, "\nERROR in MTP decode: %s\n", err.c_str());
                return 1;
            }
            if (cvec_gate.enabled()) {
                cvec_gate.note_decode_step(false);
            }
            for (size_t si = 0; si + 1 < step_toks.size() && gen_cnt < gen_n; ++si) {
                int tid = step_toks[si];
                gen_ids.push_back(tid);
                std::string sp = tok.decode_token(tid, false);
                std::fwrite(sp.data(), 1, sp.size(), stdout);
                std::fflush(stdout);
                gen_cnt++;
                if (cvec_gate.enabled()) {
                    const auto tr = cvec_gate.on_generated_token(tid);
                    cvec_gate.log_transition("nemochonk", tr, tid);
                    cvec_gate.note_decode_step(false);
                }
                if (tid == TekkenTokenizer::ID_EOS) { next_id = tid; break; }
            }
            if (next_id == TekkenTokenizer::ID_EOS || gen_cnt >= gen_n) break;
            next_id = step_toks.back();
        } else {
            if (cvec_gate.enabled()) {
                eng.set_additive_cvec_uniform_scale(cvec_gate.current_scale(false));
                cvec_gate.note_decode_step(false);
            }
            if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
                return 1;
            }
        }
    }
    if (cvec_gate.enabled()) {
        cvec_gate.log_summary("nemochonk");
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();

    const auto& st = eng.stats();
    double hit_pct = st.total_expert_lookups > 0
        ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
    std::fprintf(stderr, "\n[nc] pp: %zu tok in %.3fs (%.2f tok/s) | tg: %d tok in %.3fs (%.2f tok/s) | VRAM expert hits: %.1f%% (%llu/%llu, promos=%llu)\n",
                 prompt_ids.size(), pp_s, (double)prompt_ids.size() / std::max(pp_s, 1e-9),
                 gen_cnt, tg_s, (double)std::max(0, gen_cnt - 1) / std::max(tg_s, 1e-9),
                 hit_pct, (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                 (unsigned long long)st.total_expert_lookups,
                 (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
    return 0;
}
