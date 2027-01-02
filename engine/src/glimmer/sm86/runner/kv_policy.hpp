#pragma once
// Selectable KV-cache quantization policy, OCP FP8 E4M3FN re-export, and
// deterministic per-rank VRAM budget planner for Muse-Glimmer 1.5 SM86.

#include "../glimmer/kernels/kv_fp8_codec.cuh"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace glimmer {

enum class KvChoice : int {
    Auto = 0,
    Fp16 = 1,
    Bf16 = 2,
    Fp8  = 3,
    Q8   = 4,
    Q4   = 5,
};

inline constexpr const char* kKvSupportedList =
    "auto, fp16 (f16), bf16, fp8 (fp8_e4m3, e4m3, fp8_e4m3fn), q8 (int8, q8_0, i8), q4 (int4, q4_0, q4_1, i4)";

inline const char* kv_choice_name(KvChoice c) noexcept {
    switch (c) {
        case KvChoice::Auto: return "auto";
        case KvChoice::Fp16: return "fp16";
        case KvChoice::Bf16: return "bf16";
        case KvChoice::Fp8:  return "fp8";
        case KvChoice::Q8:   return "q8";
        case KvChoice::Q4:   return "q4";
    }
    return "auto";
}

// Trim leading/trailing ASCII whitespace only; internal spaces remain invalid (e.g. "q 8" is rejected).
inline std::optional<KvChoice> parse_kv_choice(std::string_view raw) {
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    if (b == e) return std::nullopt;
    std::string s;
    s.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
    }
    if (s == "auto") return KvChoice::Auto;
    if (s == "fp16" || s == "f16") return KvChoice::Fp16;
    if (s == "bf16") return KvChoice::Bf16;
    if (s == "fp8" || s == "fp8_e4m3" || s == "e4m3" || s == "fp8_e4m3fn") return KvChoice::Fp8;
    if (s == "q8" || s == "int8" || s == "q8_0" || s == "i8") return KvChoice::Q8;
    if (s == "q4" || s == "int4" || s == "q4_0" || s == "q4_1" || s == "i4") return KvChoice::Q4;
    return std::nullopt;
}

struct KvResolution {
    bool ok = true;
    KvChoice choice = KvChoice::Auto;
    bool explicit_source = false; // true when CLI or env explicitly requested a non-auto format
    std::string source;           // "--kv-type", "--kv", "TUNDRA_KV_TYPE", ..., or "default"
    std::string bad_value;
};

// Precedence: CLI > TUNDRA_KV_TYPE > STRATA_KV_TYPE > GLIMMER_KV > auto.
// When cli_val is non-null (CLI flag was supplied), an empty string is rejected rather than falling through to env.
inline KvResolution resolve_kv_choice(
    const char* cli_val,
    const char* tundra_env,
    const char* strata_env,
    const char* glimmer_env,
    const char* cli_source = "--kv-type") {
    if (cli_val != nullptr) {
        const char* src = (cli_source && *cli_source) ? cli_source : "--kv-type";
        auto parsed = parse_kv_choice(cli_val);
        if (!parsed.has_value()) {
            return KvResolution{false, KvChoice::Auto, false, src, cli_val};
        }
        return KvResolution{true, *parsed, *parsed != KvChoice::Auto, src, ""};
    }
    struct Entry {
        const char* src;
        const char* val;
    };
    const Entry order[3] = {
        {"TUNDRA_KV_TYPE", tundra_env},
        {"STRATA_KV_TYPE", strata_env},
        {"GLIMMER_KV", glimmer_env},
    };
    for (const auto& e : order) {
        if (!e.val || !*e.val) continue;
        auto parsed = parse_kv_choice(e.val);
        if (!parsed.has_value()) {
            return KvResolution{false, KvChoice::Auto, false, e.src, e.val};
        }
        return KvResolution{true, *parsed, *parsed != KvChoice::Auto, e.src, ""};
    }
    return KvResolution{true, KvChoice::Auto, false, "default", ""};
}

// Default concrete KV choice when Auto is not decided by fit_memory().
inline KvChoice kv_default_concrete(bool gguf_tiles) noexcept {
    return gguf_tiles ? KvChoice::Q8 : KvChoice::Q4;
}

// GGUF q8 and q4 stay on the zero-regression 8-bit IMMA split8 path.
inline bool kv_uses_split8(KvChoice c, bool gguf_tiles) noexcept {
    const KvChoice concrete = (c == KvChoice::Auto) ? kv_default_concrete(gguf_tiles) : c;
    return gguf_tiles && (concrete == KvChoice::Q8 || concrete == KvChoice::Q4);
}

// Muse-Glimmer has 2 KV heads total. At attention TP=1 each rank stores both heads;
// at attention TP=2 or TP=4 each rank stores 1 full KV head (kr = ar * 2 / na -> 0,0,1,1).
inline int kv_rank_divisor(int attention_tp) noexcept {
    return std::min(std::max(1, attention_tp), 2);
}

// Exact total bytes/token across all 13 global NoPE layers (2 KV heads, head_dim=128).
inline uint64_t kv_global_bytes_per_token(KvChoice c, bool gguf_tiles) noexcept {
    const KvChoice concrete = (c == KvChoice::Auto) ? kv_default_concrete(gguf_tiles) : c;
    if (gguf_tiles) {
        switch (concrete) {
            case KvChoice::Q8:   return 6968ull;  // 13 * (8576 * 2 / 32) KVBlock
            case KvChoice::Q4:   return 5512ull;  // 13 * (6784 * 2 / 32) KVPacked
            case KvChoice::Fp8:  return 6864ull;  // 13 * 4 * 132 KV128Fp8
            case KvChoice::Bf16: return 13312ull; // 13 * 4 * 256 BF16
            case KvChoice::Fp16: return 13312ull; // 13 * 4 * 256 FP16
            case KvChoice::Auto: return 6968ull;
        }
    } else {
        switch (concrete) {
            case KvChoice::Q4:   return 4160ull;  // 13 * 4 * 80  KV32
            case KvChoice::Q8:   return 7488ull;  // 13 * 4 * 144 KV32x8
            case KvChoice::Fp8:  return 6864ull;  // 13 * 4 * 132 KV128Fp8
            case KvChoice::Bf16: return 13312ull; // 13 * 4 * 256 BF16
            case KvChoice::Fp16: return 13312ull; // 13 * 4 * 256 FP16
            case KvChoice::Auto: return 4160ull;
        }
    }
    return 6968ull;
}

// Exact total bytes across all 39 local SWA layers (2 KV heads, head_dim=128).
inline uint64_t kv_local_ring_bytes(KvChoice c, bool gguf_tiles) noexcept {
    if (kv_uses_split8(c, gguf_tiles)) {
        // 39 layers * (ring8=2560 / 32) * 2 heads * sizeof(KVBlock)=8576 = 53,514,240 B
        return 39ull * 2560ull * 536ull;
    }
    // 39 layers * (ring=2176) * 2 heads * 2 (K+V) * 256 B = 86,900,736 B
    return 39ull * 2176ull * 1024ull;
}

inline uint64_t kv_global_total_bytes(KvChoice c, int capacity, bool gguf_tiles) noexcept {
    const uint64_t pos = kv_uses_split8(c, gguf_tiles)
        ? static_cast<uint64_t>(((capacity + 63) / 64) * 64)
        : static_cast<uint64_t>(capacity);
    return pos * kv_global_bytes_per_token(c, gguf_tiles);
}

inline uint64_t kv_total_bytes(KvChoice c, int capacity, bool gguf_tiles) noexcept {
    return kv_global_total_bytes(c, capacity, gguf_tiles) + kv_local_ring_bytes(c, gguf_tiles);
}

inline uint64_t kv_global_rank_bytes(KvChoice c, int capacity, bool gguf_tiles, int attention_tp) noexcept {
    return kv_global_total_bytes(c, capacity, gguf_tiles) / static_cast<uint64_t>(kv_rank_divisor(attention_tp));
}

inline uint64_t kv_local_rank_bytes(KvChoice c, bool gguf_tiles, int attention_tp) noexcept {
    return kv_local_ring_bytes(c, gguf_tiles) / static_cast<uint64_t>(kv_rank_divisor(attention_tp));
}

inline uint64_t kv_rank_bytes(KvChoice c, int capacity, bool gguf_tiles, int attention_tp) noexcept {
    return kv_global_rank_bytes(c, capacity, gguf_tiles, attention_tp) +
           kv_local_rank_bytes(c, gguf_tiles, attention_tp);
}

// Exact GPU byte size of one weight slice, matching Arena::weight() for GGUF tiles, FROST tiles, and packed INT4.
inline uint64_t weight_slice_bytes(int rows, int col, int k, int ggml_type, int tile_bytes_val) noexcept {
    if (ggml_type == 160 || ggml_type == 161) {
        if (rows <= 0 || k <= 0 || (rows % 16) != 0 || (k % 128) != 0 || (col % 128) != 0) return 0;
        const uint64_t tb = (ggml_type == 160) ? 960ull : 1184ull;
        return (static_cast<uint64_t>(rows) / 16ull) * (static_cast<uint64_t>(k) / 128ull) * tb;
    }
    const int phase = col % 256;
    const uint64_t groups = static_cast<uint64_t>((phase + k + 255) / 256);
    if (ggml_type == 30) {
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(k) * 2ull;
    }
    if (ggml_type != 0) {
        return (static_cast<uint64_t>(rows) / 8ull) * groups * static_cast<uint64_t>(tile_bytes_val);
    }
    // Packed INT4: 4-bit codes (rows * k / 2) + Params (4 B per group per row).
    return (static_cast<uint64_t>(rows) * static_cast<uint64_t>(k)) / 2ull +
           static_cast<uint64_t>(rows) * groups * 4ull;
}

inline bool is_valid_prefill_batch(int batch) noexcept {
    return batch == 16 || batch == 64 || batch == 128 || batch == 256 || batch == 512;
}

inline int clamp_prefill_batch_to_capacity(int batch, int capacity) noexcept {
    if (capacity <= 0 || batch <= capacity) return batch;
    constexpr int kValid[] = {512, 256, 128, 64, 16};
    for (int v : kValid) {
        if (v <= batch && v <= capacity) return v;
    }
    return 16;
}

inline bool parse_ubatch(const char* value, int& out) noexcept {
    if (!value || !*value) return false;
    int parsed = 0;
    size_t digits = 0;
    for (const char* p = value; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        if (++digits > 4) return false;
        parsed = parsed * 10 + (*p - '0');
    }
    if (!is_valid_prefill_batch(parsed)) return false;
    out = parsed;
    return true;
}

inline uint64_t embed_table_bytes(int vocab, int hidden, int qtype) noexcept {
    if (vocab <= 0 || hidden <= 0) return 0;
    if (qtype == 30) {
        return static_cast<uint64_t>(vocab) * static_cast<uint64_t>(hidden) * 2ull;
    }
    if (qtype == 12) {
        if ((hidden % 256) != 0) return 0;
        return static_cast<uint64_t>(vocab) * (static_cast<uint64_t>(hidden) / 256ull) * 144ull;
    }
    return 0;
}

inline const char* embed_qtype_name(int qtype) noexcept {
    if (qtype == 30) return "BF16";
    if (qtype == 12) return "Q4_K";
    if (qtype == 0) return "INT4";
    return "unknown";
}

inline double estimate_wide_extra_bytes(
    int batch, int capacity, bool has_draft, bool fast_prefill,
    bool gguf_tiles, bool wide_rank, bool wide_need_up) noexcept {
    if (!fast_prefill || !gguf_tiles) return 0.0;
    constexpr double kH = 6656.0;
    constexpr double kI = 19968.0;
    constexpr double kMiB = 1048576.0;
    // Fixed FastPrefill mbarrier workspace (150 MiB) + extra compute scratch (32 MiB).
    double extra = (150.0 + 32.0) * kMiB;
    if (!wide_rank) return extra;
    // Match Rank::Rank() exact wide activation allocations for the candidate batch and capacity:
    //   act_rows = max(batch, min(2048, capacity))
    //   res_rows = has_draft ? max(act_rows, 5 * max(16, min(batch, 512))) : act_rows
    //   up_rows  = wide_need_up ? act_rows : batch
    const int act_rows = std::max(batch, std::min(2048, capacity));
    const int res_rows = has_draft
        ? std::max(act_rows, 5 * std::max(16, std::min(batch, 512)))
        : act_rows;
    const int up_rows = wide_need_up ? act_rows : batch;
    const int extra_act_rows = std::max(0, act_rows - batch);
    const int extra_up_rows = std::max(0, up_rows - batch);
    const int extra_res_rows = std::max(0, res_rows - act_rows);
    const double base_act_cols = 7.0 * kH + 2.0 * kI + 2.0 * 4096.0 + 2.0 * 256.0;
    extra += static_cast<double>(extra_act_rows) * base_act_cols * 2.0;
    extra += static_cast<double>(extra_up_rows) * kI * 2.0;
    extra += static_cast<double>(extra_res_rows) * kH * 2.0;
    return extra;
}

inline double estimate_compute_scratch_bytes(int batch, int devices, bool has_draft) noexcept {
    constexpr double kH = 6656.0;
    constexpr double kI = 19968.0;
    constexpr double kMiB = 1048576.0;
    const int nr = (std::max)(1, devices);
    const double rows = static_cast<double>(batch) *
                        (2.0 * (2.0 * kH + 3.0 * kI + 2.0 * 4096.0 + 2.0 * 256.0 + 5.0 * kH) +
                         (has_draft ? 10.0 * kH : 0.0) +
                         (nr > 1 ? 8.0 * kH : 0.0));
    const double fixed = (24.0 + 48.0 + 16.0 + 14.0) * kMiB + (has_draft ? 48.0 * kMiB : 0.0);
    return rows + fixed;
}

// Actual owned KV head groups for a rank given its local query head count.
// Muse-Glimmer has 32 Q heads / 2 KV heads (GQA 16:1):
//   heads == 32 (TP1)              -> 2 KV groups
//   heads == 16 (TP2, TP3 r0/r2)   -> 1 KV group
//   heads == 8  (legacy TP4)       -> 1 KV group (1 full KV head per rank)
//   heads == 0  (gathered TP3 r1)  -> 0 KV groups (gate-only rank)
constexpr int owned_kv_groups(int local_heads) noexcept {
    if (local_heads <= 0) return 0;
    return (local_heads >= 32) ? 2 : 1;
}

constexpr int kGlimmerTotalLayers = 52;
constexpr int kGlimmerGlobalLayers = 13;
constexpr int kGlimmerLocalLayers = 39;
constexpr int kGlimmerDefaultStageCut = 26;

// Maximum (global, local SWA) layer counts across Stage 0 [0, cut) and Stage 1 [cut, 52).
inline std::pair<int, int> stage_max_kv_layers(int cut) noexcept {
    if (cut <= 0 || cut >= kGlimmerTotalLayers) {
        return {kGlimmerGlobalLayers, kGlimmerLocalLayers};
    }
    int g0 = 0, l0 = 0, g1 = 0, l1 = 0;
    for (int i = 0; i < cut; ++i) {
        if (i % 4 == 3) ++g0;
        else ++l0;
    }
    for (int i = cut; i < kGlimmerTotalLayers; ++i) {
        if (i % 4 == 3) ++g1;
        else ++l1;
    }
    return {std::max(g0, g1), std::max(l0, l1)};
}

struct FitMemoryInput {
    double budget_mib = 0.0;
    double weights_bytes = 0.0;      // Aggregate weights fallback when rank_weights_bytes == 0
    double rank_weights_bytes = 0.0; // Exact heaviest-rank GPU weights (views, replicated fc/KV, edge tiles, embed)
    int devices = 1;                 // Total ranks nr (1, 2, or 4)
    int attention_tp = 0;            // Attention TP na (0 -> devices; hybrid uses nr=4, na=2)
    int requested_capacity = 262144;
    int forced_batch = 0;            // Nonzero when --ubatch or GLIMMER_PREFILL forces a fixed prefill width
    bool has_draft = false;
    bool allow_step_down = false;
    bool gguf_tiles = true;
    KvChoice requested_kv = KvChoice::Auto;
    bool two_stages = false;
    int stage_cut = kGlimmerDefaultStageCut;
    bool fast_prefill = false;
    bool wide_rank = false;     // true when Rank::Rank allocates wide act_rows (non-spmd, non-multi-slot, <=3 GPUs)
    bool wide_need_up = false;  // true when up_rows == act_rows (LoRA, cvec, devices>1, or FROST)
};

struct FitMemoryPlan {
    bool ok = false;
    int capacity = 0;
    int batch = 128;
    KvChoice choice = KvChoice::Q8;
    double estimated_mib = 0.0;
    double compute_scratch_mib = 0.0;
    double kv_mib = 0.0;
    double global_kv_mib = 0.0;
    double local_kv_mib = 0.0;
    double usable_mib = 0.0;
    int smallest_capacity = 0;
    double smallest_needed_mib = 0.0;
    std::string error;
};

inline std::array<double, 4> estimate_rank_memory_mib(
    const FitMemoryInput& in, int cap, KvChoice choice, int batch) noexcept {
    constexpr double kMiB = 1048576.0;
    const int devices = std::max(1, in.devices);
    const int attn_tp = (in.attention_tp > 0) ? in.attention_tp : devices;
    const double rank_w = (in.rank_weights_bytes > 0.0)
                              ? in.rank_weights_bytes
                              : (in.weights_bytes / static_cast<double>(devices));
    // Bound both pipeline stages from the configured cut (e.g. cut=26 -> 7 global / 20 SWA;
    // cut=24 or 28 -> 7 global / 21 SWA).
    const auto [max_g, max_l] = in.two_stages
        ? stage_max_kv_layers(in.stage_cut)
        : std::pair<int, int>{kGlimmerGlobalLayers, kGlimmerLocalLayers};
    const double rank_gkv = static_cast<double>(kv_global_rank_bytes(choice, cap, in.gguf_tiles, attn_tp))
                            * (static_cast<double>(max_g) / static_cast<double>(kGlimmerGlobalLayers));
    const double rank_lkv = static_cast<double>(kv_local_rank_bytes(choice, in.gguf_tiles, attn_tp))
                            * (static_cast<double>(max_l) / static_cast<double>(kGlimmerLocalLayers));
    const double rank_kv = rank_gkv + rank_lkv;
    const double scratch = estimate_compute_scratch_bytes(batch, devices, in.has_draft) +
                           estimate_wide_extra_bytes(batch, cap, in.has_draft, in.fast_prefill,
                                                     in.gguf_tiles, in.wide_rank, in.wide_need_up);
    const double total_mib = (rank_w + rank_kv + scratch) / kMiB +
                             (in.has_draft ? 755.0 : 685.0);
    return {total_mib, rank_kv / kMiB, rank_gkv / kMiB, rank_lkv / kMiB};
}

// Validate across one or more requested topologies simultaneously, selecting a single
// (capacity, batch, choice) that fits the heaviest rank of EVERY topology.
inline FitMemoryPlan plan_gguf_memory_multi(const std::vector<FitMemoryInput>& topologies) {
    if (topologies.empty()) {
        FitMemoryPlan fail;
        fail.error = "empty topology list";
        return fail;
    }
    const auto& primary = topologies.front();
    const double usable = primary.budget_mib * 0.96;

    if (primary.forced_batch != 0 && !is_valid_prefill_batch(primary.forced_batch)) {
        FitMemoryPlan fail;
        fail.usable_mib = usable;
        fail.error = "invalid GLIMMER_PREFILL width " + std::to_string(primary.forced_batch) +
                     " (expected 16, 64, 128, 256, or 512)";
        return fail;
    }

    std::vector<int> caps = {primary.requested_capacity};
    if (primary.allow_step_down) {
        for (int c : {131072, 65536, 32768, 16384, 8192}) {
            if (c < primary.requested_capacity) caps.push_back(c);
        }
    }

    std::vector<int> batches;
    if (primary.forced_batch > 0) {
        batches = {primary.forced_batch};
    } else if (primary.budget_mib > 0.0 && primary.budget_mib <= 12288.0) {
        // Tight VRAM preset (<= 12 GiB): prefer ubatch=128 to trim row activation buffers 4x
        // without slowing down 16-24 GiB default runs.
        batches = {128};
    } else {
        batches = {512, 256, 128};
    }

    // Preserve exact auto search order of b93c07edc: try Q8 then Q4 for GGUF, Q4 for packed INT4.
    std::vector<KvChoice> candidates;
    if (primary.requested_kv == KvChoice::Auto) {
        candidates = primary.gguf_tiles ? std::vector<KvChoice>{KvChoice::Q8, KvChoice::Q4}
                                        : std::vector<KvChoice>{KvChoice::Q4};
    } else {
        candidates = {primary.requested_kv};
    }

    auto worst_across_topos = [&](int cap, KvChoice choice, int batch) {
        std::array<double, 4> worst = {-1.0, 0.0, 0.0, 0.0};
        for (const auto& topo : topologies) {
            const auto m = estimate_rank_memory_mib(topo, cap, choice, batch);
            if (m[0] > worst[0]) worst = m;
        }
        return worst;
    };

    for (int cap : caps) {
        int prev_batch = -1;
        for (int raw_batch : batches) {
            const int batch = clamp_prefill_batch_to_capacity(raw_batch, cap);
            if (batch == prev_batch) continue;
            prev_batch = batch;
            for (KvChoice choice : candidates) {
                const auto m = worst_across_topos(cap, choice, batch);
                if (m[0] > usable) continue;
                FitMemoryPlan plan;
                plan.ok = true;
                plan.capacity = cap;
                plan.batch = batch;
                plan.choice = choice;
                plan.estimated_mib = m[0];
                double worst_scratch = 0.0;
                for (const auto& topo : topologies) {
                    const double s_mib =
                        (estimate_compute_scratch_bytes(batch, topo.devices, topo.has_draft) +
                         estimate_wide_extra_bytes(batch, cap, topo.has_draft, topo.fast_prefill,
                                                   topo.gguf_tiles, topo.wide_rank, topo.wide_need_up)) / 1048576.0;
                    if (s_mib > worst_scratch) worst_scratch = s_mib;
                }
                plan.compute_scratch_mib = worst_scratch;
                plan.kv_mib = m[1];
                plan.global_kv_mib = m[2];
                plan.local_kv_mib = m[3];
                plan.usable_mib = usable;
                return plan;
            }
        }
    }

    FitMemoryPlan fail;
    fail.ok = false;
    fail.usable_mib = usable;
    fail.smallest_capacity = caps.back();
    const KvChoice min_choice = candidates.back();
    const int min_batch = clamp_prefill_batch_to_capacity(batches.back(), fail.smallest_capacity);
    const auto m = worst_across_topos(fail.smallest_capacity, min_choice, min_batch);
    fail.smallest_needed_mib = m[0];
    fail.choice = min_choice;
    fail.batch = min_batch;
    fail.kv_mib = m[1];
    fail.global_kv_mib = m[2];
    fail.local_kv_mib = m[3];
    const int deficit = (std::max)(1, static_cast<int>(fail.smallest_needed_mib - usable + 0.999));
    fail.error = "needs about " + std::to_string(static_cast<int>(fail.smallest_needed_mib)) +
                 " MiB per GPU (short by ~" + std::to_string(deficit) + " MiB of " +
                 std::to_string(static_cast<int>(usable)) + " MiB usable) for context " +
                 std::to_string(fail.smallest_capacity) + " with KV " + kv_choice_name(min_choice) +
                 (primary.forced_batch > 0
                      ? (" and GLIMMER_PREFILL=" + std::to_string(primary.forced_batch))
                      : "") +
                 (primary.has_draft
                      ? ", try --specdec off with tundra serve, --no-draft with the standalone runner, or a smaller quantization"
                      : ", lower --max-ctx, try --kv-type q4, or use a smaller quantization");
    return fail;
}

inline FitMemoryPlan plan_gguf_memory(const FitMemoryInput& in) {
    return plan_gguf_memory_multi({in});
}

struct AutoMgpuChoice {
    int devices = 0;
    FitMemoryPlan plan{};
};

// Choose 2 (TP2) or 4 (TP2xPP2) devices for `--mgpu auto` and return the selected
// FitMemoryPlan together with the device count (preserving batch/capacity/KV choices).
// Evaluates `make_pp2_in()` lazily ONLY when 4 GPUs are needed (explicit_four or TP2 does not fit).
// Returns `plan.ok == false` when neither topology fits the VRAM budget.
template <class MakePp2Fn>
inline AutoMgpuChoice choose_auto_mgpu_plan(
    int available_gpus,
    bool explicit_four,
    const FitMemoryInput& tp2_in,
    MakePp2Fn&& make_pp2_in) {
    if (available_gpus < 2) {
        AutoMgpuChoice fail{};
        fail.devices = available_gpus;
        fail.plan.ok = false;
        fail.plan.error = "--mgpu requires at least two GPUs";
        return fail;
    }
    if (available_gpus < 4) {
        return AutoMgpuChoice{2, plan_gguf_memory(tp2_in)};
    }
    if (explicit_four) {
        const FitMemoryInput pp2_in = make_pp2_in();
        return AutoMgpuChoice{4, plan_gguf_memory(pp2_in)};
    }
    FitMemoryInput tp2_strict = tp2_in;
    tp2_strict.allow_step_down = false;
    const auto tp2_strict_plan = plan_gguf_memory(tp2_strict);
    if (tp2_strict_plan.ok) {
        return AutoMgpuChoice{2, tp2_strict_plan};
    }
    const FitMemoryInput pp2_in = make_pp2_in();
    FitMemoryInput pp2_strict = pp2_in;
    pp2_strict.allow_step_down = false;
    const auto pp2_strict_plan = plan_gguf_memory(pp2_strict);
    if (pp2_strict_plan.ok) {
        return AutoMgpuChoice{4, pp2_strict_plan};
    }
    if (tp2_in.allow_step_down) {
        const auto tp2_plan = plan_gguf_memory(tp2_in);
        const auto pp2_plan = plan_gguf_memory(pp2_in);
        if (tp2_plan.ok && (!pp2_plan.ok || tp2_plan.capacity >= pp2_plan.capacity)) {
            return AutoMgpuChoice{2, tp2_plan};
        }
        if (pp2_plan.ok) {
            return AutoMgpuChoice{4, pp2_plan};
        }
        return AutoMgpuChoice{0, pp2_plan};
    }
    return AutoMgpuChoice{0, pp2_strict_plan};
}

inline int choose_auto_mgpu_devices(
    int available_gpus,
    bool explicit_four,
    const FitMemoryInput& tp2_in,
    const FitMemoryInput& tp2pp2_in) {
    const auto res = choose_auto_mgpu_plan(available_gpus, explicit_four, tp2_in, [&] { return tp2pp2_in; });
    return res.plan.ok ? res.devices : 0;
}

} // namespace glimmer
