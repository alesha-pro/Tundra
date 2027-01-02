// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once
#include "../nc_serve_helpers.hpp"

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "../nc_sampling.hpp"

#include <tundra/core/additive_cvec.hpp>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

enum class NcKvPlace : uint8_t {
    VRAM = 0,
    RAM  = 1,
};

// Borrowed for the callback only. Target is a trunk MoE ordinal, not a
// checkpoint layer. Confidence is normalized sigmoid mass, not P(hit).
struct NcExpertHint {
    int target, ahead, row;
    int ids[10];
    float confidence[10];
};
using NcHintSink = void (*)(void*, const NcExpertHint&);

// Borrowed for the lifetime of the engine. The CUDA path stays independent
// of the C++20 plugin headers and of the particular checkpoint I/O backend.
struct NcLayerHooks {
    // MXFP4 bytes per slot: [w1 codes, w1 scales, w2 codes, w2 scales].
    struct View { const int* slots; const uint8_t* data; size_t stride; };
    using Enqueue = std::function<void(const View&)>;
    void* user = nullptr;
    bool (*residual)(void*, int, void*, int, void*) = nullptr;
    void (*lookahead)(void*, int, const void*, int, cudaStream_t) = nullptr;
    std::shared_ptr<const uint8_t> (*map_plane)(void*, const std::string&, uint64_t, size_t) = nullptr;
    void (*with_pool)(void*, int, cudaStream_t, const Enqueue&) = nullptr;
};

struct NcEngineOpts {
    NcLayerHooks hooks;
    std::string mmproj_path;
    std::string vision_mode = "auto";
    static constexpr int lookup_min_match = 0;
    bool mtp_sample = false;               // opt-in (or auto in --weights fast) stochastic MTP for T > 0
    bool mtp_sample_explicit = false;
    std::string model_dir;
    std::string weights_mode = "original"; // "original" (bit-accurate baseline) or "fast"
    int fast_gdp = -1;                     // -1=auto from weights_mode, 0=off, 1=INT8 g128 on 32 GDP layers
    NcKvPlace kv_place = NcKvPlace::VRAM;  // VRAM or RAM (pinned mapped host K/V, GPU indexer)
    bool kv_place_explicit = false;        // true when user passed --kv-place explicitly
    int tp_size = 0;                       // 0=auto, 1=single/split, 2|3|4=multi-GPU TP
    int sparse_w2 = -1;                    // -1=auto from weights_mode, 0=off, 1=W2ColMXFP4 + W2ColI8 + W4A8 prefill
    int fast_head = -1;                    // -1=auto from weights_mode, 0=off, 1=certified 4-bit LM head
    int promote_live = -1;                 // -1=auto from weights_mode, 0=off, 1=live expert promotion
    bool use_heat_prior = false;           // seed partial VRAM slots with static routing prior
    std::string dense_quant = "bf16";
    bool dense_quant_explicit = false;
    std::string placement = "auto";
    bool tp_replicate_shared = true;
    std::string tp_wire = "fp32";
    bool tp_wire_explicit = false;
    int tp_mx_q8 = -1;          // -1 follows q8all or Q6, 0 BF16 or 1 Q8 for routed decode and verification.
    bool tp_wy = true;
    bool tp_pack = true;
    bool tp_pack_relu = false;
    bool tp_parallel = true;
    bool tp_local = true;
    bool tp_wide = true;
    bool tp_wide_verify = true;
    bool tp_measure_launch = false;
    bool tp_rsag = false;
    bool tp_rsag_explicit = false;
    bool tp_pp_bf16 = false;     // Only the long prefill exchanges.
    bool tp_pp_bf16_explicit = false;
    int tp_stripes = 32;
    bool graphs = false;
    bool stable = false;
    bool split_fast = false;
    bool split_early_cpu = false;
    int hint_ahead = 1;
    NcHintSink hint_sink = nullptr;
    void* hint_context = nullptr;
    bool split_pipe = false;
    int stage_min = 0;      // 0 disables staging, otherwise minimum prefill batch
    int stage_batch = 48;   // experts per double-buffered staging slab
    int stage_warm = 0;     // maximum replacements per layer per staged chunk
    int cache_warm = 0;     // cumulative prompt heat, D2D limit per staged layer/chunk
    int cache_budget = 0;   // async admissions per Base or draft+verify step, 0 disables
    bool freeze_cache = false; // override all promotion paths, not prefill arithmetic
    bool cpu_q8 = false;
    std::string expert_profile, route_trace;
    int fixed_slots = -1;
    int draft_slots = -1;   // override only the MTP MoE, not trunk placement
    int last_slots = -1;    // override trunk slots on the last split device
    float mtp_floor = 0;    // top-1 probability required to add a verification row
    bool reclaim_prefill = false;
    bool route_packet = true;           // single D2H of routes+latent in split_fast (T <= 4)
    bool split_segments = false;
    bool split_profile = false;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware PCIe mapped flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 262144;               // max KV context length
    int max_chunk = 256;                // max prefill chunk size
    bool chunk_explicit = false;        // true when user passed --chunk explicitly
    NcKvType kv_type = NcKvType::BF16;  // one layout for K, V and index, including MTP
    double vram_reserve_gib = -1.0;     // auto: smaller reserve only on split-fast
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    int mtp_depth = 3;                  // split 1..3, TP4 1..5 draft steps
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    std::string cvec_file;              // NCV1 projection or tundra.controlvector.add GGUF
    float cvec_scale = 1.0f;
    bool cvec_scale_explicit = false;
    int cvec_first = 0, cvec_last = 1000000; // inclusive block indices
    int cvec_start = tundra::core::kDefaultCvecStart;
    bool cvec_start_explicit = false;
    tundra::core::CvecGateMode cvec_gate = tundra::core::CvecGateMode::Think;
    bool cvec_gate_explicit = false;
    int cvec_deadline = 0;
    bool cvec_deadline_explicit = false;
    std::vector<std::pair<std::string, float>> lora_specs; // repeatable --lora path[:scale]
    bool lora_serve_mode = false;                          // stage scale==0 adapters for dynamic HTTP lora_scales
    bool quiet = false;

    double effective_reserve_gib() const {
        if (vram_reserve_gib >= 0) return vram_reserve_gib;
        if (!split_fast) return 1.25;
#ifdef _WIN32
        return 1.0;  // WDDM
#else
        return 0.50;
#endif
    }

    bool eff_fast_gdp() const {
        return fast_gdp >= 0 ? (fast_gdp != 0) : (weights_mode == "fast");
    }
    bool eff_sparse_w2() const {
        return sparse_w2 >= 0 ? (sparse_w2 != 0) : (weights_mode == "fast");
    }
    bool eff_fast_head() const {
        return fast_head >= 0 ? (fast_head != 0) : (weights_mode == "fast");
    }
    bool eff_promote_live() const {
        return !freeze_cache && (promote_live >= 0 ? (promote_live != 0) : (weights_mode == "fast"));
    }
    bool eff_heat_prior() const {
        return use_heat_prior || (weights_mode == "fast" && expert_profile.empty());
    }

    void resolve_freeze() {
        if (freeze_cache) {
            cache_budget = cache_warm = stage_warm = promote_thresh = 0;
            promote_live = 0;
        }
    }
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t cache_d2d = 0, cache_submits = 0, cache_commits = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t cpu_groups = 0, draft_misses = 0, draft_lookups = 0, draft_calls = 0;
    uint64_t widths[4] = {}, reload_bytes = 0;
    uint64_t graph_steps = 0, pipe_chunks = 0;   // recorded steps, prompt chunks that overlapped
    double draft_ms = 0, verify_ms = 0, hot_ms = 0, wait_ms = 0, draft_wait_ms = 0;
    uint64_t four_windows = 0, four_misses = 0, four_groups = 0;
    double four_hot_ms = 0, four_verify_ms = 0;

    void reset() {
        *this = NcStats{};
    }
};

// Prompt tokens to hand over in one call. The GPUs only overlap within a call, so a pipelined
// prompt goes eight chunks at a time. A stop request and the progress line wait for the call.
inline int nc_prefill_span(const NcEngineOpts& o) {
    return std::max(1, o.max_chunk) * (o.graphs && o.split_pipe ? 8 : 1);
}

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
};

// Find the deepest turn boundary (EOS or [/INST]) strictly between `reused` and `prompt_len - 1`
// so multi-turn chats reuse the KV+GDP prefix when trailing tokens follow [/INST] (e.g. [THINK][/THINK]
// for reasoning_effort=none) or when history omits previous [THINK]...[/THINK] blocks.
inline int nc_prefix_split_pos(const int* ids, int prompt_len, int reused, int id_eos, int id_inst_end) {
    if (!ids || prompt_len < 2) return 0;
    for (int i = prompt_len - 2; i > reused; --i) {
        const int tok = ids[i];
        if (tok == id_inst_end || tok == id_eos) return i + 1;
    }
    // A prompt ending at [/INST] has no tail. Replay one token so an
    // identical retry can produce its logits from a proper prefix.
    return reused == 0 ? prompt_len - 1 : 0;
}

// The tokens behind the current KV rows and the points where the recurrent state was copied out.
// Rows are only appended inside one conversation, so a saved point stays good until a request
// diverges below it. No CUDA here: the unit test drives it with plain token vectors.
template <class Checkpoint>
struct NcPrefixHistory {
    // The first point stays, for edits of old messages. The others follow the conversation.
    static constexpr size_t kMax = 4;
    std::vector<int> tokens;
    std::vector<Checkpoint> saved;
    bool capture = false;

    void clear() { tokens.clear(); saved.clear(); capture = false; }

    // Deepest saved point the request continues from, or nullptr. At least one token is left to
    // read. Deeper points are dropped, because the request will overwrite their rows. So are the
    // points of another control vector or of other LoRA scales.
    const Checkpoint* resume(const int* ids, int n, uint64_t cvec_key, uint64_t lora_key) {
        int same = 0;
        while (ids && same < n-1 && same < int(tokens.size()) && tokens[size_t(same)] == ids[same]) ++same;
        while (!saved.empty() && (saved.back().pos > same || saved.back().cvec_key != cvec_key ||
                                  saved.back().lora_key != lora_key)) saved.pop_back();
        if (saved.empty()) return nullptr;
        tokens.resize(size_t(saved.back().pos));
        capture = true;
        return &saved.back();
    }
    // Pictures and accepted drafts fill rows that `tokens` does not know, so those are not saved.
    bool can_save(int pos) const {
        return capture && pos > 0 && int(tokens.size()) == pos && (saved.empty() || saved.back().pos < pos);
    }
    void save(Checkpoint cp) {
        if (saved.size() == kMax) saved.erase(saved.begin()+1);
        saved.push_back(std::move(cp));
    }
};

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();
    int reuse_prefix(const int*, int, std::string&);
    bool save_prefix_checkpoint();
    bool has_mmproj() const;
    bool encode_image_file(const std::string&,std::vector<uint16_t>&,int&,std::string&) const;
    bool encode_image_url(const std::string&,std::vector<uint16_t>&,int&,std::string&) const;
    bool forward_embeddings_bf16(const uint16_t*,int,bool,std::vector<float>*,int*,std::string&);
    bool forward_and_sample(const int*,int,float,float,float,int,uint64_t,int*,std::string&);
    bool forward_and_sample_rng(const int*,int,const NcSamplingParams&,std::mt19937_64&,int*,std::string&);
    bool step_mtp_sample_impl(int last_token, int depth, const NcSamplingParams& sp,
                              std::mt19937_64& rng, std::vector<int>& out_tokens,
                              std::string& err, int max_drafts = -1,
                              tundra::core::ReasoningGate* cvec_gate = nullptr);
    template<class Params, class RNG>
    bool step_mtp_sample(int last_token, int depth, const Params& sp, RNG& rng,
                         std::vector<int>& out_tokens, std::string& err, int max_drafts = -1,
                         tundra::core::ReasoningGate* cvec_gate = nullptr) {
        NcSamplingParams p{sp.temp, sp.top_p, sp.min_p, sp.top_k};
        return step_mtp_sample_impl(last_token, depth, p, rng, out_tokens, err, max_drafts, cvec_gate);
    }

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err, int max_drafts = -1,
                         tundra::core::ReasoningGate* cvec_gate = nullptr);
    bool set_mtp_floor(float floor);

    // Strictly-additive post-FFN control vector runtime controls (CUDA-graph safe).
    bool additive_cvec_loaded() const;
    const tundra::core::AdditiveCvecData* additive_cvec_data() const;
    void set_additive_cvec_row_scales(const float* scales, int count);
    void set_additive_cvec_uniform_scale(float alpha);
    void set_cvec_cache_key(uint64_t key);

    // Runtime GGUF LoRA controls (zero-impact bit-exact when unset or all scales == 0).
    bool set_lora_scales(const std::vector<float>& scales, std::string& err);
    std::size_t lora_loaded_count() const;
    std::vector<float> lora_default_scales() const;
    std::string info_lora_adapters() const;
    uint64_t lora_digest() const;

    // Teacher-forced quality check. Run the actual draft+verify graph,
    // expose its first target distribution, and commit exactly one row.
    bool score_mtp(int token,int depth,std::vector<float>& logits,int& best,std::string& err);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    int cur_pos() const { return cur_pos_; }
    int max_chunk() const { return opts_.max_chunk; }
    int prefill_span() const { return nc_prefill_span(opts_); }
    int max_ctx() const { return opts_.max_ctx; }

private:
    bool project_image(const float*,int,int,std::vector<uint16_t>&,int&,std::string&) const;
    bool step_split(int token,int depth,std::vector<int>& out,std::string& err,
                    std::vector<float>* first_logits,
                    tundra::core::ReasoningGate* cvec_gate = nullptr);
    bool step_split_sample(int token, int depth, const NcSamplingParams& sp,
                           std::mt19937_64& rng, std::vector<int>& out, std::string& err,
                           tundra::core::ReasoningGate* cvec_gate = nullptr);
    struct Tp;
    std::unique_ptr<Tp> tp_;
    struct Cvec;
    struct LoraData;
    bool load_local(const NcEngineOpts&,int,std::string&,const Cvec* shared_cvec=nullptr,int tp_size=1,
                    const LoraData* shared_lora=nullptr);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
};

}  // namespace strata::nemochonk
