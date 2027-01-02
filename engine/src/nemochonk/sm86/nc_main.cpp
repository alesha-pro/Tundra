// engine/src/nemochonk/nc_main.cpp - `strata-nemochonk` native Strata CLI, benchmark runner, and --serve protocol.
#include "nc_config.hpp"
#include "nc_cli_devices.hpp"
#include "nc_engine.hpp"
#include "../../../include/strata/platform/product.hpp"   // the product name and release number --version prints
#include "nc_gguf.hpp"
#include <tundra/core/lora.hpp>
#if defined(TUNDRA_NATIVE_ENTRY) && defined(SM_GN_EXPERTS)
#include "nano_planes.hpp"
#endif
#if defined(TUNDRA_NATIVE_ENTRY) && defined(SM_GN_GPU_PLUGINS)
#include "../../modular/adapters/glimmer_nano/session.hpp"
#endif
#define NC_SM86_HTTP
#include "../nc_http_server.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <climits>
#include <cerrno>
#include <mutex>
#include <deque>
#include <thread>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.1.83"
#endif

using namespace strata::nemochonk;

namespace {

#include "nc_serve_loop.inc"

void print_usage() {
    std::fprintf(stderr,
        TUNDRA_PRODUCT "-nemochonk-sm86 %s - Native engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n\n"
        "Options:\n"
        "  --model DIR            HF checkpoint directory (params.json, tekken.json, consolidated-*.safetensors)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: low)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --gen N                Max tokens to generate (default: 128)\n"
        "  --dense-quant MODE     bf16 (default), fp8, q8, head, fp8+q8, fp8+head, q8+head, all, q8all\n"
        "                         Q6 presets: q6gdp, q6trunk, q6all (+ LM head)\n"
        "  --weights MODE         original (default, bit-accurate baseline) or fast (INT8 GDP + sparse W2 + cert head)\n"
        "  --fast-gdp [0|1]       Opt-in load-time INT8 g128 quantization of the 32 recurrent GDP layers\n"
        "  --kv-place MODE        vram (default) or ram (pinned mapped host K/V with GPU indexer, up to 1M ctx)\n"
        "  --tp N                 Tensor parallel rank count: 1, 2, 3, or 4 (default: auto)\n"
        "  --sparse-w2 [0|1]      Fast numerical column-blocked MXFP4 W2 + sparse W2ColI8 + W4A8 prefill\n"
        "  --fast-head [0|1]      Certified 4-bit LM head with exact BF16 candidate verification\n"
        "  --promote-live [0|1]   Dynamic live expert promotion (1x split cache / TP2 lockstep swap)\n"
        "  --split-fast           Official sm86 split kernels and fixed routing (implies stable)\n"
        "  --split-early-cpu      Publish verified sparse decode batches to the CPU in one pass\n"
        "  --split-pipe           Pipeline fully resident split prefill with --graphs\n"
        "  --stage-min N          Stage cold MXFP4 experts on GPU for batches >= N (N >= 5)\n"
        "  --stage-batch N        Experts per staging slab (1..48, default 48)\n"
        "  --stage-warm N         Experimental frequency warmup from staging, changes placement\n"
        "  --cache-warm N         Live D2D swaps/layer/chunk (requires --stage-min; default 0)\n"
        "  --cache-budget N       Live async swaps per decode step (0..28; default 0)\n"
        "  --freeze-cache         Disable all promotions, including --stage-warm and --promote\n"
        "  --cpu-q8               AVX2 Q8 activations for split CPU experts\n"
        "  --expert-profile FILE  Static counts, one layer prefix and 512 counts per line\n"
        "  --route-trace FILE     Record nonresident layer top-k IDs\n"
        "  --fixed-slots N        Require N expert slots per MoE in paired static tests\n"
        "  --last-slots N         Override last device trunk slots on split-fast\n"
        "  --draft-slots N        Reserve N slots for the draft MoE on split-fast\n"
        "  --mtp-floor F          Stop before a draft with top-1 probability below F (0..1)\n"
        "  --reclaim-prefill      Reuse WY and staging space for decode-only trunk slots\n"
        "  --route-packet         Single D2H of routes and latent for split decode (default on in --split-fast)\n"
        "  --no-route-packet      Disable route packet and its early CPU dispatch\n"
        "  --split-segments       Capture GDP mixer segments on partial split\n"
        "  --split-profile        Log split allocation details and collect timing counters\n"
        "  --stable               Fixed ordering for MoE and DSA (freeze placement for exact tests)\n"
        "  --placement MODE       auto, split, tp4 (official Nano only)\n"
        "  --tp-replicate-shared  1 or 0 for replicated or sharded shared experts\n"
        "  --mtp-drafts K         TP4 draft count, 1..5 (default 3)\n"
        "  --tp-wire TYPE         fp32 or bf16 collective wire precision\n"
        "  --tp-mx-q8 0|1          Q8 routed decode and verify (auto with q8all and Q6)\n"
        "  --tp-wy 0|1             Chunked GDP prefill for 64+ tokens\n"
        "  --tp-pack 0|1           Pack Q8 at normalization epilogues\n"
        "  --tp-pack-relu 0|1      Also pack Q8 at W1 (experimental)\n"
        "  --tp-parallel 0|1       Pin four parallel launch threads with --graphs\n"
        "  --tp-local 0|1         Fuse shared expert update and next readers\n"
        "  --tp-wide 0|1           Fuse FP32 T=1 butterfly and wide read\n"
        "  --tp-wide-verify 0|1   Also fuse FP32 verification up to 4 rows\n"
        "  --tp-rsag 0|1           Reduce-scatter and all-gather at 256+ prefill rows\n"
        "  --tp-pp-bf16 0|1        BF16 prefill for chunks above 6 rows\n"
        "  --tp-stripes N          Prefill CTAs, 16, 32 or 64\n"
        "  --graphs               Full-resident CUDA graph decode and verify, implies --stable\n"
        "  --gpus N               Number of GPUs (1 to 8, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (keeps all dense/KV on GPU0, MoE tier on ID)\n"
        "  --peer-direct 0|1      Direct PCIe mapped-flag signal for --peer-device (default: env STRATA_PEER_DIRECT_SIGNAL)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --ctx N                Max KV context (default: 262144; 32768 for a tight single-GPU BF16 trunk)\n"
        "  Extended KV on sm86 requires split placement, CUDA graphs off and VRAM storage (overrides --kv-place ram).\n"
        "  --kv-tail N            Exact recent rows for packed trunk KV (default 0)\n"
        "  --kv-type F, --kv F    auto (bf16), bf16 (also fp16/f16), fp8, q8/int8, q4/int4, kvarn2..8; BF16 index and MTP\n"
        "  --k-type F, --k F      Per-side K format override (e.g. --k kvarn6 --v kvarn4)\n"
        "  --v-type F, --v F      Per-side V format override; --kv-type=F, --k-type=F, --v-type=F also accepted\n"
        "  --chunk N              Prefill chunk size (default: 256)\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
#ifdef _WIN32
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (split-fast: 1.0, otherwise: 1.25)\n"
#else
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (split-fast: 0.50, otherwise: 1.25)\n"
#endif
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: 1)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 0.0 greedy; recommended: 1.0)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: 0)\n"
        "  --mtp-sample [0|1]     Enable stochastic speculative MTP for T > 0 (default: 0 in original, 1 in fast)\n"
        "  --mtp-depth K          Alias for --mtp-drafts, split supports 1..3\n"
        "  --dump-taps DIR        Dump FP32 layer taps, top-32 logits and generated IDs for parity verification\n"
        "  --cvec FILE            Project wide residual streams using an NCV1 basis\n"
        "  --cvec-scale F         Multiply per-direction strengths (default: 1.0)\n"
        "  --cvec-layers A B      Inclusive block range (default: all blocks)\n"
        "  --lora PATH[:SCALE]    Load native GGUF LoRA adapter (repeatable; :0 = bit-exact zero impact)\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --bench-kind KIND      Prompt style for --bench: mixed (default), prose, or code\n"
        "  --kld-eval N           Teacher-forced N-token logits dump to --dump-taps DIR (for KLD/PPL check)\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --vision-mode MODE     Embedded Pixtral: auto (default), cpu or gpu\n"
        "  --port N               Serve the OpenAI API on loopback (optional --mmproj PATH)\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --version              Print version\n",
        TUNDRA_PRODUCT_VERSION);
}

int run_info(const std::string& model_dir) {
    NcConfig cfg;
    std::string err;
    const bool is_gguf = GgufDir::is_gguf_path(model_dir);
    size_t n_shards = 0, n_tensors = 0;
    if (is_gguf) {
        GgufDir gd;
        if (!gd.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        cfg = gd.cfg;
        n_shards = gd.shard_paths.size();
        n_tensors = gd.tensors.size();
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
    std::printf("architecture:       MistralLarge5 / NemoChonk-Nano-95B-A7B\n");
    std::printf("sublayers:          %d -> %d fused blocks (%d GDP, %d DSA, %d MoE, %d Dense)\n",
                cfg.n_sublayers, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                cfg.num_moe_layers, cfg.num_dense_layers);
    std::printf("hidden_dim:         %d (dense_ffn=%d, vocab=%d)\n", cfg.dim, cfg.hidden_dim, cfg.vocab_size);
    std::printf("wide_residual:      %d streams (max_forget=%.3f)\n", cfg.num_residuals, cfg.wide_max_forget);
    std::printf("gdp:                heads=%d, qk_dim=%d, v_dim=%d, conv_k=%d, householder=%d\n",
                cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_conv_kernel, cfg.gdp_num_householder);
    std::printf("dsa_mqa:            q_heads=%d, kv_heads=%d, head_dim=%d, NoPE, topk=%d, idx_heads=%d, idx_dim=%d\n",
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa_topk, cfg.dsa_n_heads, cfg.dsa_head_dim);
    std::printf("latent_shortcut_moe: experts=%d, topk=%d, latent=%d, inter=%d, scale=%.2f, clamp=%.1f, MXFP4\n",
                cfg.num_experts, cfg.num_experts_per_tok, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.routed_scale, cfg.clamp_scale);
    std::printf("mtp:                %s (depth=%d, layers=%d, is_moe=%d, shortcut=%d)\n",
                cfg.has_mtp ? "present" : "none", cfg.mtp_depth, cfg.mtp_n_layers, (int)cfg.mtp_is_moe, (int)cfg.mtp_shortcut_moe);
    std::printf("%s:        %zu shards, %zu tensors\n", is_gguf ? "gguf" : "safetensors", n_shards, n_tensors);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    NcEngineOpts opts;
#ifdef TUNDRA_NATIVE_ENTRY
    struct Hooks {
#if defined(TUNDRA_NATIVE_ENTRY) && defined(SM_GN_EXPERTS)
        tundra::adapters::detail::NanoPlanes planes;
#endif
#ifdef SM_GN_GPU_PLUGINS
        std::unique_ptr<tundra::adapters::detail::Residual> steering;
#endif
    } hooks;
#endif
    std::string chat_msg, system_msg, prompt_txt, ids_csv;
    std::string reasoning_effort = "low";
    std::string pp_csv = "512,2048";
    std::string bench_kind = "mixed";
    int kld_eval_n = 0;
    int gen_n = 128;
    int bench_tg = 128;
    int bench_repeats = 1;
    int num_gpus_flag = -1;
    bool gpu_ids_explicit = false;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    NcHttpServerConfig http; http.port = 0;
    bool do_info = false, do_bench = false, do_serve = false, prompt_cache = true;
    bool route_requested = false;
    std::optional<std::string> kv, k_type, v_type, tail;
    bool context_given = false;
    std::vector<tundra::core::LoraArgSpec> cli_lora_specs;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        auto toggle=[&](auto& field){
            auto v=nx();
            if(v!="0" && v!="1"){ std::fprintf(stderr,"%s expects 0 or 1\n",a.c_str()); std::exit(1); }
            field=v=="1";
        };
        auto opt_toggle_int=[&](int& field){
            if (i + 1 < argc && (std::strcmp(argv[i + 1], "0") == 0 || std::strcmp(argv[i + 1], "1") == 0)) {
                field = std::atoi(argv[++i]);
            } else {
                field = 1;
            }
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version") { std::printf(TUNDRA_PRODUCT "-nemochonk-sm86 %s\n", TUNDRA_PRODUCT_VERSION); return 0; }
        else if (a == "--info") do_info = true;
        else if (a == "--weights") opts.weights_mode = nx();
        else if (a == "--fast-gdp") opt_toggle_int(opts.fast_gdp);
        else if (a == "--sparse-w2") opt_toggle_int(opts.sparse_w2);
        else if (a == "--fast-head") opt_toggle_int(opts.fast_head);
        else if (a == "--promote-live") opt_toggle_int(opts.promote_live);
        else if (a == "--kv-place") {
            auto v = nx();
            if (v == "vram") { opts.kv_place = NcKvPlace::VRAM; opts.kv_place_explicit = true; }
            else if (v == "ram") { opts.kv_place = NcKvPlace::RAM; opts.kv_place_explicit = true; }
            else { std::fprintf(stderr, "--kv-place expects vram or ram\n"); return 2; }
        }
        else if (a == "--tp") {
            int v = 0;
            const std::string raw = nx();
            if (!nc_parse_strict_int(raw, v) || v < 1 || v > 4) {
                std::fprintf(stderr, "ERROR: --tp expects 1, 2, 3, or 4, got '%s'\n", raw.c_str());
                return 2;
            }
            if (opts.tp_size > 0 && opts.tp_size != v) {
                std::fprintf(stderr, "ERROR: conflicting --tp values (%d vs %d)\n", opts.tp_size, v);
                return 2;
            }
            opts.tp_size = v;
        }
        else if (a == "--bench-kind") bench_kind = nx();
        else if (a == "--kld-eval") kld_eval_n = std::stoi(nx());
        else if (a == "--dense-quant") { opts.dense_quant = nx(); opts.dense_quant_explicit = true; }
        else if (a == "--split-fast") opts.split_fast = true;
        else if (a == "--split-early-cpu") opts.split_early_cpu = true;
        else if (a == "--split-pipe") opts.split_pipe = true;
        else if (a == "--stage-min") opts.stage_min = std::stoi(nx());
        else if (a == "--stage-batch") opts.stage_batch = std::stoi(nx());
        else if (a == "--stage-warm") opts.stage_warm = std::stoi(nx());
        else if (a == "--cache-warm") opts.cache_warm = std::stoi(nx());
        else if (a == "--cache-budget") opts.cache_budget = std::stoi(nx());
        else if (a == "--freeze-cache") opts.freeze_cache = true;
        else if (a == "--cpu-q8") opts.cpu_q8 = true;
        else if (a == "--expert-profile") opts.expert_profile = nx();
        else if (a == "--route-trace") opts.route_trace = nx();
        else if (a == "--fixed-slots") opts.fixed_slots = std::stoi(nx());
        else if (a == "--last-slots") opts.last_slots = std::stoi(nx());
        else if (a == "--draft-slots") opts.draft_slots = std::stoi(nx());
        else if (a == "--mtp-floor") opts.mtp_floor = std::stof(nx());
        else if (a == "--reclaim-prefill") opts.reclaim_prefill = true;
        else if (a == "--route-packet") route_requested = opts.route_packet = true;
        else if (a == "--no-route-packet") route_requested = opts.route_packet = false;
        else if (a == "--split-segments") opts.split_segments = true;
        else if (a == "--split-profile") opts.split_profile = true;
        else if (a == "--stable") opts.stable = true;
        else if (a == "--placement") opts.placement = nx();
#if defined(TUNDRA_NATIVE_ENTRY) && defined(SM_GN_EXPERTS)
        else if (a == "--nvme-planes") {
            opts.stage_min = opts.cache_budget = opts.cache_warm = opts.promote_thresh = 0;
            opts.freeze_cache = true;
            // A native file-backed split keeps cold planes mapped on demand.
            opts.hooks.user = &hooks;
            opts.hooks.map_plane = [](void* u, const std::string& file, uint64_t pos, size_t bytes) {
                return static_cast<Hooks*>(u)->planes.read(file, pos, bytes);
            };
        }
#endif
        else if (a == "--tp-wire") { opts.tp_wire = nx(); opts.tp_wire_explicit = true; }
        else if (a == "--tp-mx-q8") toggle(opts.tp_mx_q8);
        else if (a == "--tp-wy") toggle(opts.tp_wy);
        else if (a == "--tp-pack") toggle(opts.tp_pack);
        else if (a == "--tp-pack-relu") toggle(opts.tp_pack_relu);
        else if (a == "--tp-parallel") toggle(opts.tp_parallel);
        else if (a == "--tp-wide-verify") toggle(opts.tp_wide_verify);
        else if (a == "--tp-local") toggle(opts.tp_local);
        else if (a == "--tp-wide") toggle(opts.tp_wide);
        else if (a == "--tp-rsag") { toggle(opts.tp_rsag); opts.tp_rsag_explicit = true; }
        else if (a == "--tp-pp-bf16") { toggle(opts.tp_pp_bf16); opts.tp_pp_bf16_explicit = true; }
        else if (a == "--tp-replicate-shared") toggle(opts.tp_replicate_shared);
        else if (a == "--tp-stripes") opts.tp_stripes = std::stoi(nx());
        else if (a == "--graphs") opts.graphs = opts.stable = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--kv-type" || a == "--kv") kv = nx();
        else if (strata::core::kv_type::is_k_option(a)) k_type = nx();
        else if (a.rfind("--k-type=", 0) == 0 || a.rfind("--k=", 0) == 0) k_type = a.substr(a.find('=') + 1);
        else if (strata::core::kv_type::is_v_option(a)) v_type = nx();
        else if (a.rfind("--v-type=", 0) == 0 || a.rfind("--v=", 0) == 0) v_type = a.substr(a.find('=') + 1);
        else if (strata::core::kv_type::is_tail_option(a)) tail = nx();
        else if (a.rfind("--kv-tail=", 0) == 0) tail = a.substr(a.find('=') + 1);
        else if (a.rfind("--kv-type=", 0) == 0 || a.rfind("--kv=", 0) == 0) kv = a.substr(a.find('=') + 1);
        else if (a == "--port") {
            http.port=std::atoi(nx().c_str());
            if(http.port<1 || http.port>65535) return 2;
        }
        else if (a == "--vision-mode") opts.vision_mode=nx();
        else if (a == "--mmproj") opts.mmproj_path=nx();
        else if (a == "--serve") do_serve = true;
        else if (a == "--no-prompt-cache") prompt_cache = false;
        else if (a == "--prompt-cache") prompt_cache = (std::atoi(nx().c_str()) != 0);
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--chat") chat_msg = nx();
        else if (a == "--system") system_msg = nx();
        else if (a == "--reasoning") reasoning_effort = nx();
        else if (a == "--prompt") prompt_txt = nx();
        else if (a == "--ids") ids_csv = nx();
        else if (a == "--gen") gen_n = std::atoi(nx().c_str());
        else if (a == "--gpus") {
            int v = 0;
            const std::string raw = nx();
            if (!nc_parse_strict_int(raw, v) || v < 1 || v > 8) {
                std::fprintf(stderr, "ERROR: --gpus expects an integer 1..8, got '%s'\n", raw.c_str());
                return 2;
            }
            if (num_gpus_flag > 0 && num_gpus_flag != v) {
                std::fprintf(stderr, "ERROR: conflicting --gpus values (%d vs %d)\n", num_gpus_flag, v);
                return 2;
            }
            num_gpus_flag = v;
        }
        else if (a == "--gpu-ids") {
            std::vector<int> parsed_ids;
            std::string id_err;
            if (!nc_parse_gpu_ids_strict(nx(), parsed_ids, id_err)) {
                std::fprintf(stderr, "ERROR: %s\n", id_err.c_str());
                return 2;
            }
            if (gpu_ids_explicit && opts.gpu_ids != parsed_ids) {
                std::fprintf(stderr, "ERROR: conflicting --gpu-ids flags\n");
                return 2;
            }
            opts.gpu_ids = std::move(parsed_ids);
            gpu_ids_explicit = true;
        }
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--ctx" || a == "--max-context") {
            opts.max_ctx = std::atoi(nx().c_str());
            context_given = true;
        }
        else if (a == "--chunk") { opts.max_chunk = std::atoi(nx().c_str()); opts.chunk_explicit = true; }
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx().c_str());
        else if (a == "--seed") seed = std::stoull(nx().c_str());
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-sample") {
            int v = 1;
            opt_toggle_int(v);
            opts.mtp_sample = (v != 0);
            opts.mtp_sample_explicit = true;
        }
        else if (a == "--mtp-depth" || a == "--mtp-drafts") opts.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--cvec") opts.cvec_file = nx();
        else if (a == "--cvec-scale") {
            auto value = nx();
            if (!tundra::core::parse_cvec_finite_float(value, opts.cvec_scale)) {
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
                const std::string a_str = first.substr(0, colon);
                const std::string b_str = first.substr(colon + 1);
                ok_range = index(a_str, opts.cvec_first) && index(b_str, opts.cvec_last);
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
        else if (a == "--lora" || a.rfind("--lora=", 0) == 0) {
            const std::string raw = (a == "--lora") ? nx() : a.substr(7);
            tundra::core::LoraArgSpec spec;
            std::string lerr;
            if (!tundra::core::parse_lora_arg(raw, spec, lerr)) {
                std::fprintf(stderr, "ERROR: --lora: %s\n", lerr.c_str());
                return 2;
            }
            cli_lora_specs.push_back(std::move(spec));
        }
        else if (a == "--pp") pp_csv = nx();
        else if (a == "--tg") bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") bench_repeats = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (opts.weights_mode == "fast" && !opts.mtp_sample_explicit) {
        opts.mtp_sample = true;
    }
    if (!strata::nemochonk::nc_parse_kv_ext(strata::nemochonk::nc_kv_env(kv, do_info),
            strata::nemochonk::nc_tail_env(tail, do_info), opts.kv_type, opts.kv_ext,
            false, !opts.graphs && opts.max_chunk > 0 && (opts.placement == "split" ||
            (opts.placement == "auto" && (num_gpus_flag > 0 ? num_gpus_flag : int(opts.gpu_ids.size())) < 4)),
            strata::nemochonk::nc_side_env(k_type, do_info, "TUNDRA_K_TYPE", "STRATA_K_TYPE"),
            strata::nemochonk::nc_side_env(v_type, do_info, "TUNDRA_V_TYPE", "STRATA_V_TYPE"))) {
        std::fprintf(stderr, "Unsupported --kv-type/--k-type/--v-type, --kv-tail or mode. KVarN pair set '%s'. "
                     "Use a nonnegative tail with packed trunk KV. Extended KV on sm86 requires split placement, "
                     "CUDA graphs off and VRAM storage (overrides --kv-place ram).\n",
                     strata::core::kv_ext_kvarn_pair_set_name());
        return 2;
    }
    {
        std::string dev_err;
        if (!nc_resolve_cli_devices(opts.tp_size, opts.placement, opts.weights_mode,
                                    num_gpus_flag, gpu_ids_explicit, opts.gpu_ids, dev_err)) {
            std::fprintf(stderr, "ERROR: %s\n", dev_err.c_str());
            return 2;
        }
    }
    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_usage();
        return 2;
    }
    if (do_info) return run_info(opts.model_dir);

    {
        auto get_env_nonempty = [](const char* k1, const char* k2) -> std::string {
            if (const char* v = std::getenv(k1); v && *v) return v;
            if (const char* v = std::getenv(k2); v && *v) return v;
            return {};
        };
        const std::string env_lora = get_env_nonempty("TUNDRA_LORA", "STRATA_LORA");
        const std::string env_scale = get_env_nonempty("TUNDRA_LORA_SCALE", "STRATA_LORA_SCALE");
        std::string lerr;
        if (cli_lora_specs.empty() && !env_lora.empty()) {
            if (!tundra::core::parse_lora_env_list(env_lora, cli_lora_specs, lerr)) {
                std::fprintf(stderr, "ERROR: TUNDRA_LORA: %s\n", lerr.c_str());
                return 2;
            }
        }
        if (!env_scale.empty()) {
            if (cli_lora_specs.empty()) {
                std::fprintf(stderr, "ERROR: TUNDRA_LORA_SCALE requires TUNDRA_LORA or --lora\n");
                return 2;
            }
            if (!tundra::core::apply_lora_scale_env(env_scale, cli_lora_specs, 0u, lerr)) {
                std::fprintf(stderr, "ERROR: TUNDRA_LORA_SCALE: %s\n", lerr.c_str());
                return 2;
            }
        }
        for (auto& item : cli_lora_specs) opts.lora_specs.emplace_back(std::move(item.path), item.scale);
    }
    opts.lora_serve_mode = do_serve || (http.port != 0);

    if (route_requested && !opts.split_fast) {
        std::fprintf(stderr, "--route-packet requires --split-fast on split placement\n");
        return 1;
    }
    // Early CPU dispatch also allocates the packet. An opt-out must disable both.
    if (!opts.route_packet) opts.split_early_cpu = false;
    // The BF16 trunk with MTP and full DSA needs 11.52 GiB before expert
    // slots and driver headroom. Split Q6 / fast / RAM-KV budget experts after KV.
    if (!context_given && opts.weights_mode == "original" && !opts.eff_fast_gdp() &&
        !opts.eff_fast_head() && opts.kv_place == NcKvPlace::VRAM &&
        opts.dense_quant == "bf16" && opts.gpu_ids.size() == 1) {
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaSetDevice(opts.gpu_ids.front()) != cudaSuccess ||
            cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            std::fprintf(stderr, "Cannot query free memory on GPU %d\n", opts.gpu_ids.front());
            return 1;
        }
        if (nc_sm86_tight_context(free_bytes, opts.kv_type, opts.load_mtp, opts.effective_reserve_gib(), opts.kv_ext, opts.max_chunk)) {
            opts.max_ctx = 32768;
            std::fprintf(stderr, "[nc] BF16: %zu MiB free, reducing default context to %d (KV=%s); use --placement split --split-fast --dense-quant q6all for 256K\n",
                         free_bytes >> 20, opts.max_ctx, nc_kv_type_name(opts.kv_type));
        }
    }
    if (!opts.cvec_file.empty() && opts.cvec_file.ends_with(".gguf")) {
        std::string peek_arch, peek_err;
        auto kind = tundra::core::peek_cvec_gguf_kind(opts.cvec_file, peek_arch, peek_err);
        if (kind == tundra::core::CvecGgufKind::Invalid) {
            std::fprintf(stderr, "ERROR loading cvec: %s\n", peek_err.c_str());
            return 2;
        }
        if (kind == tundra::core::CvecGgufKind::LegacyProjection) {
#if defined(TUNDRA_NATIVE_ENTRY) && defined(SM_GN_GPU_PLUGINS)
            // Legacy GGUF projections share the adapter's per-rank bank;
            // both callbacks must outlive the engine, including captured graphs.
            tundra::core::ExecutionConfig c;
            c.device_ids = opts.gpu_ids;
            c.control_vectors.push_back({opts.cvec_file, opts.cvec_scale, opts.cvec_first, opts.cvec_last});
            hooks.steering = std::make_unique<tundra::adapters::detail::Residual>(nullptr, c, 40, 3072);
            opts.cvec_file.clear();
            opts.hooks.user = &hooks;
            opts.hooks.residual = [](void* u, int layer, void* hidden, int rows, void* stream) {
                return static_cast<Hooks*>(u)->steering->apply(layer, hidden, rows, stream);
            };
#else
            std::fprintf(stderr, "ERROR: legacy GGUF projection cvec requires modular plugin entry\n");
            return 2;
#endif
        }
        // CvecGgufKind::Additive stays in opts.cvec_file for native NcEngine loading.
    }

    // Load tokenizer when needed
    TekkenTokenizer tok;
    std::string err;
    if (http.port || (!do_serve && (do_bench || kld_eval_n > 0 || !chat_msg.empty() || !prompt_txt.empty() || gen_n > 0))) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load_auto(opts.model_dir, err)) {
            std::fprintf(stderr, "Tokenizer error: %s\n",err.c_str());
            return 1;
        }
        double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size, ts);
    }

    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        if (err.rfind("cvec:", 0) == 0 || err == "Unsupported extended KV mode or Nano geometry") return 2;
        return 1;
    }

    http.prompt_cache = prompt_cache;
    if (http.port) return run_openai_http_server(eng,tok,opts,http,sample_logits);
    if (do_serve) return run_serve(eng, opts, prompt_cache);

    if (kld_eval_n > 0) {
        std::string eval_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
            "In systems programming, cache locality and memory bandwidth dominate decoding throughput on GPUs. "
            "def quicksort(arr):\n"
            "    if len(arr) <= 1:\n"
            "        return arr\n"
            "    pivot = arr[len(arr) // 2]\n"
            "    left = [x for x in arr if x < pivot]\n"
            "    mid = [x for x in arr if x == pivot]\n"
            "    right = [x for x in arr if x > pivot]\n"
            "    return quicksort(left) + mid + quicksort(right)\n\n"
            "The Fourier transform decomposes a function of time into its constituent frequencies, enabling fast "
            "convolution via pointwise multiplication in the frequency domain. When combined with radix-2 decimation, "
            "the complexity drops from quadratic to log-linear time.\n";
        std::vector<int> eval_ids;
        eval_ids.push_back(TekkenTokenizer::ID_BOS);
        auto enc = tok.encode_plain(eval_text);
        while ((int)eval_ids.size() < kld_eval_n + 16) {
            eval_ids.insert(eval_ids.end(), enc.begin(), enc.end());
        }
        const int prefix_n = 16;
        const int total_eval = std::min(kld_eval_n, (int)eval_ids.size() - prefix_n - 1);
        eng.reset_state();
        std::vector<float> logits;
        int greedy = 0;
        if (!eng.forward_tokens(eval_ids.data(), prefix_n, true, &logits, &greedy, err)) {
            std::fprintf(stderr, "KLD EVAL ERROR (prefix): %s\n", err.c_str());
            return 1;
        }
        std::ofstream dump_f;
        if (!opts.dump_taps_dir.empty()) {
            std::filesystem::create_directories(opts.dump_taps_dir);
            dump_f.open(opts.dump_taps_dir + "/kld_logits.bin", std::ios::binary);
        }
        double nll = 0.0;
        int top1_hits = 0;
        for (int step = 0; step < total_eval; ++step) {
            const int target = eval_ids[(size_t)(prefix_n + step)];
            float max_l = logits[0];
            int best_id = 0;
            for (int v = 1; v < (int)logits.size(); ++v) {
                if (logits[(size_t)v] > max_l) { max_l = logits[(size_t)v]; best_id = v; }
            }
            double sum_exp = 0.0;
            for (float x : logits) sum_exp += std::exp((double)(x - max_l));
            double logp = (double)(logits[(size_t)target] - max_l) - std::log(sum_exp);
            nll -= logp;
            if (best_id == target) ++top1_hits;
            if (dump_f.is_open()) {
                dump_f.write(reinterpret_cast<const char*>(logits.data()),
                             static_cast<std::streamsize>(logits.size() * sizeof(float)));
            }
            if (step + 1 < total_eval) {
                if (!eng.forward_tokens(&target, 1, true, &logits, &greedy, err)) {
                    std::fprintf(stderr, "KLD EVAL ERROR (step %d): %s\n", step, err.c_str());
                    return 1;
                }
            }
        }
        double ppl = std::exp(nll / std::max(1, total_eval));
        std::printf("KLD_EVAL tokens=%d mean_nll=%.6f ppl=%.4f top1_acc=%.4f\n",
                    total_eval, nll / std::max(1, total_eval), ppl,
                    (double)top1_hits / std::max(1, total_eval));
        return 0;
    }

    if (do_bench) {
        auto pp_lens = parse_csv_ints(pp_csv);
        std::printf("\n| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit%% | Promotes |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        // Build deterministic realistic prose / code / mixed token sequence
        std::string seed_text;
        std::string tail_text;
        if (bench_kind == "prose") {
            seed_text =
                "The history of oceanic navigation reflects a continuous interplay between astronomical observation, "
                "precision timekeeping, and cartographic geometry. Early mariners estimated latitude from the altitude "
                "of Polaris or the midday sun, while longitude remained elusive until marine chronometers kept accurate "
                "reference time across months of pitching seas and shifting temperatures. Modern inertial and satellite "
                "positioning systems synthesize the same geometric principles at microsecond precision across global grids. ";
            tail_text = "Explain in clear, structured prose how marine chronometers transformed long-distance sea trade.";
        } else if (bench_kind == "code") {
            seed_text =
                "class SegmentTree:\n"
                "    def __init__(self, data: list[int]) -> None:\n"
                "        self.n = len(data)\n"
                "        self.tree = [0] * (2 * self.n)\n"
                "        for i, v in enumerate(data):\n"
                "            self.tree[self.n + i] = v\n"
                "        for i in range(self.n - 1, 0, -1):\n"
                "            self.tree[i] = self.tree[2 * i] + self.tree[2 * i + 1]\n"
                "    def query(self, l: int, r: int) -> int:\n"
                "        res = 0\n"
                "        l += self.n; r += self.n\n"
                "        while l < r:\n"
                "            if l & 1: res += self.tree[l]; l += 1\n"
                "            if r & 1: r -= 1; res += self.tree[r]\n"
                "            l >>= 1; r >>= 1\n"
                "        return res\n\n";
            tail_text = "Write a clean Python implementation of Dijkstra shortest paths using heapq with type annotations.";
        } else {
            seed_text =
                "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
                "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
                "During inference on multi-GPU workstations, hot experts stay pinned in GPU VRAM while cold experts "
                "execute on multi-threaded AVX2 CPU cores overlapped with the mixer block. "
                "def fibonacci(n: int) -> int:\n"
                "    a, b = 0, 1\n"
                "    for _ in range(n):\n"
                "        a, b = b, a + b\n"
                "    return a\n\n";
            tail_text = "Summarize the architecture and write a concise Python implementation of binary search.";
        }
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};
        std::vector<int> tail = tok.encode_plain(tail_text);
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

        const NcSamplingParams sp{temp, top_p, min_p, top_k};
        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            auto cur_prompt = make_prompt(pp_n);
            for (int rep = 0; rep < bench_repeats; ++rep) {
                eng.reset_state();
                eng.reset_stats();
                std::mt19937_64 rng(seed);
                int next_id = 0;
                auto t0 = std::chrono::steady_clock::now();
                if (temp > 0.0f) {
                    if (!eng.forward_and_sample_rng(cur_prompt.data(), pp_n, sp, rng, &next_id, err)) {
                        std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                        return 1;
                    }
                } else {
                    if (!eng.forward_tokens(cur_prompt.data(), pp_n, false, nullptr, &next_id, err)) {
                        std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                        return 1;
                    }
                }
                auto t1 = std::chrono::steady_clock::now();
                double pp_s = std::chrono::duration<double>(t1 - t0).count();
                double pp_tps = (double)pp_n / pp_s;

                eng.reset_stats();
                std::vector<int> emitted;
                emitted.reserve((size_t)bench_tg + 8);
                emitted.push_back(next_id);
                auto tg0 = std::chrono::steady_clock::now();
                int generated = 0;
                while (generated < bench_tg) {
                    if (next_id == TekkenTokenizer::ID_EOS) next_id = 1500 + (generated % 5000);
                    if (opts.load_mtp && (temp <= 0.0f || opts.mtp_sample)) {
                        std::vector<int> step_toks;
                        bool ok = (temp > 0.0f)
                            ? eng.step_mtp_sample(next_id, opts.mtp_depth, sp, rng, step_toks, err)
                            : eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err);
                        if (!ok) {
                            std::fprintf(stderr, "BENCH ERROR (mtp): %s\n", err.c_str());
                            return 1;
                        }
                        for (int tid : step_toks) emitted.push_back(tid);
                        generated += (int)step_toks.size();
                        next_id = step_toks.back();
                    } else if (temp > 0.0f) {
                        if (!eng.forward_and_sample_rng(&next_id, 1, sp, rng, &next_id, err)) {
                            std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                            return 1;
                        }
                        emitted.push_back(next_id);
                        generated++;
                    } else {
                        if (!eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)) {
                            std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                            return 1;
                        }
                        emitted.push_back(next_id);
                        generated++;
                    }
                }
                auto tg1 = std::chrono::steady_clock::now();
                double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                double tg_tps = (double)generated / tg_s;

                const auto& st = eng.stats();
                double hit_pct = st.total_expert_lookups > 0
                    ? (100.0 * (double)st.vram_expert_hits / (double)st.total_expert_lookups) : 0.0;
                std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                            opts.load_mtp ? "MTP" : "Base",
                            eng.placement().num_gpus, pp_n, generated, pp_tps, tg_tps, hit_pct,
                            (unsigned long long)st.lru_promotions);
                std::fprintf(stderr, "[bench] kind=%s T=%.2f seed=%llu first16:",
                             bench_kind.c_str(), temp, (unsigned long long)seed);
                for (size_t k = 0; k < std::min<size_t>(16, emitted.size()); ++k) {
                    std::fprintf(stderr, " %d", emitted[k]);
                }
                std::fprintf(stderr, "\n");
                if (st.mtp_steps > 0) {
                    std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                                 (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                                 100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                                 (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
                }
                if (opts.split_profile) {
                    std::fprintf(stderr,
                                 "[split-profile] draft=%.1fms verify=%.1fms hot=%.1fms wait=%.1fms draft_wait=%.1fms four_win=%llu four_miss=%llu four_grp=%llu four_hot=%.1fms four_ver=%.1fms\n",
                                 st.draft_ms, st.verify_ms, st.hot_ms, st.wait_ms, st.draft_wait_ms,
                                 (unsigned long long)st.four_windows, (unsigned long long)st.four_misses,
                                 (unsigned long long)st.four_groups, st.four_hot_ms, st.four_verify_ms);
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
    if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), need_logits,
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
        if (opts.load_mtp && (temp <= 0.0f || opts.mtp_sample) && !cvec_gate.deadline_in_progress() && step_max_drafts != 0) {
            std::vector<int> step_toks;
            if (cvec_gate.enabled()) {
                eng.set_additive_cvec_uniform_scale(cvec_gate.current_scale(false));
            }
            const NcSamplingParams sp{temp, top_p, min_p, top_k};
            const bool step_ok = (temp <= 0.0f)
                ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err, step_max_drafts,
                                      cvec_gate.enabled() ? &cvec_gate : nullptr)
                : eng.step_mtp_sample(next_id, opts.mtp_depth, sp, rng, step_toks, err, step_max_drafts,
                                      cvec_gate.enabled() ? &cvec_gate : nullptr);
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
            if (temp > 0.0f) {
                const NcSamplingParams sp{temp, top_p, min_p, top_k};
                if (!eng.forward_and_sample_rng(&next_id, 1, sp, rng, &next_id, err)) {
                    std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
                    return 1;
                }
            } else {
                if (!eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)) {
                    std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
                    return 1;
                }
            }
        }
    }
    if (cvec_gate.enabled()) {
        cvec_gate.log_summary("nemochonk");
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();

    if (!opts.dump_taps_dir.empty()) {
        std::ofstream ids(opts.dump_taps_dir + "/generated_ids.txt");
        for (int id : gen_ids) ids << id << '\n';
        if (!ids.flush()) {
            std::fprintf(stderr, "Cannot write generated token IDs\n");
            return 1;
        }
    }
    const auto& st = eng.stats();
    double hit_pct = st.total_expert_lookups > 0
        ? (100.0 * (double)st.vram_expert_hits / (double)st.total_expert_lookups) : 0.0;
    std::fprintf(stderr, "\n[nc] pp: %zu tok in %.3fs (%.2f tok/s) | tg: %d tok in %.3fs (%.2f tok/s) | VRAM expert hits: %.1f%% (%llu/%llu, promos=%llu)\n",
                 prompt_ids.size(), pp_s, (double)prompt_ids.size() / std::max(pp_s, 1e-9),
                 gen_cnt, tg_s, (double)std::max(0, gen_cnt - 1) / std::max(tg_s, 1e-9),
                 hit_pct, (unsigned long long)st.vram_expert_hits,
                 (unsigned long long)st.total_expert_lookups,
                 (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (opts.split_profile) {
        std::fprintf(stderr,
                     "[split-profile] draft=%.1fms verify=%.1fms hot=%.1fms wait=%.1fms draft_wait=%.1fms four_win=%llu four_miss=%llu four_grp=%llu four_hot=%.1fms four_ver=%.1fms\n",
                     st.draft_ms, st.verify_ms, st.hot_ms, st.wait_ms, st.draft_wait_ms,
                     (unsigned long long)st.four_windows, (unsigned long long)st.four_misses,
                     (unsigned long long)st.four_groups, st.four_hot_ms, st.four_verify_ms);
    }
    return 0;
}
