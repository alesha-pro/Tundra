// SPDX-License-Identifier: MIT
#pragma once

// Runtime GGUF LoRA adapter loader and strict validator (`--lora <path>[:<scale>]`).
//
// Reads standard GGUF v2/v3 LoRA adapter files (`general.type == "adapter"`,
// `adapter.type == "lora"`, `adapter.lora.alpha`, `<base_name>.lora_a` and
// `<base_name>.lora_b` tensors in F32, F16, or BF16) without external tensor
// libraries or GPU runtime headers. Every count, offset, dimension, and scalar
// is bounds-checked before allocation, and every weight element is verified
// finite (no NaN or Inf).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tundra::core {

inline constexpr int32_t kMaxLoraRank = 256;

enum class LoraDType : uint32_t {
    F32 = 0u,
    F16 = 1u,
    BF16 = 30u,
};

inline constexpr std::size_t lora_dtype_bytes(LoraDType dt) noexcept {
    switch (dt) {
        case LoraDType::F32: return 4u;
        case LoraDType::F16: return 2u;
        case LoraDType::BF16: return 2u;
    }
    return 0u;
}

inline constexpr const char* lora_dtype_name(LoraDType dt) noexcept {
    switch (dt) {
        case LoraDType::F32: return "F32";
        case LoraDType::F16: return "F16";
        case LoraDType::BF16: return "BF16";
    }
    return "unknown";
}

inline constexpr bool parse_lora_dtype(uint32_t raw, LoraDType& out) noexcept {
    switch (raw) {
        case 0u: out = LoraDType::F32; return true;
        case 1u: out = LoraDType::F16; return true;
        case 30u: out = LoraDType::BF16; return true;
        default: return false;
    }
}

enum class LoraTarget : uint8_t {
    // Attention / QSA dense projections
    AttnQ = 0,          // blk.<L>.attn_q.weight
    AttnK = 1,          // blk.<L>.attn_k.weight
    AttnV = 2,          // blk.<L>.attn_v.weight
    AttnOutput = 3,     // blk.<L>.attn_output.weight
    IdxQProj = 4,       // blk.<L>.indexer.q_proj.weight
    IdxKProj = 5,       // blk.<L>.indexer.k_proj.weight

    // Gated DeltaNet (GDN) linear-attention projections
    GdnQkv = 6,         // blk.<L>.attn_qkv.weight
    GdnGate = 7,        // blk.<L>.attn_gate.weight
    GdnSsmAlpha = 8,    // blk.<L>.ssm_alpha.weight
    GdnSsmBeta = 9,     // blk.<L>.ssm_beta.weight
    GdnSsmOut = 10,     // blk.<L>.ssm_out.weight

    // Dense FFN projections
    FfnGate = 11,       // blk.<L>.ffn_gate.weight
    FfnUp = 12,         // blk.<L>.ffn_up.weight
    FfnDown = 13,       // blk.<L>.ffn_down.weight

    // MoE router and shared-expert dense projections
    MoeRouter = 14,     // blk.<L>.ffn_gate_inp.weight
    SharedGate = 15,    // blk.<L>.ffn_gate_shexp.weight
    SharedUp = 16,      // blk.<L>.ffn_up_shexp.weight
    SharedDown = 17,    // blk.<L>.ffn_down_shexp.weight
    SharedGateInp = 18, // blk.<L>.ffn_gate_inp_shexp.weight

    // Model output head (layer == -1)
    LmHead = 19,        // output.weight

    MoeGateExps = 20,
    MoeUpExps = 21,
    MoeDownExps = 22,

    // Muse-Glimmer and Hy4.1-Flash dense 2D projections
    AttnGate = 23,        // blk.<L>.attn_gate.weight (standard gated attention)
    AttnQA = 24,          // blk.<L>.attn_q_a.weight (MLA Q down-projection)
    AttnQB = 25,          // blk.<L>.attn_q_b.weight (MLA Q up-projection)
    AttnKvAMqa = 26,      // blk.<L>.attn_kv_a_mqa.weight (MLA KV+RoPE down-projection)
    IndexerAttnK = 27,    // blk.<L>.indexer.attn_k.weight
    IndexerAttnQB = 28,   // blk.<L>.indexer.attn_q_b.weight
    IndexerProj = 29,     // blk.<L>.indexer.proj.weight
    IndexerCompGate = 30, // blk.<L>.indexer_compressor_gate.weight
    IndexerCompVal = 31,  // blk.<L>.indexer_compressor_value.weight
    EngramKV = 32,        // blk.<L>.engram_kv.weight
    HcAttnFn = 33,        // blk.<L>.hc_attn_fn.weight
    HcFfnFn = 34,         // blk.<L>.hc_ffn_fn.weight
    OutputHcFn = 35,      // output_hc_fn.weight (layer == -1)
    FfnRoutedDown = 36,   // blk.<L>.ffn_routed_down.weight / ffn_latent_down.weight
    FfnRoutedUp = 37,     // blk.<L>.ffn_routed_up.weight / ffn_latent_up.weight

    // DeepSeek-V4.1-Flash MLA dense 2D projections
    AttnKv = 38,          // blk.<L>.attn_kv.weight (shared K=V projection)
    AttnCompKv = 39,      // blk.<L>.attn_compressor_kv.weight
    AttnCompGate = 40,    // blk.<L>.attn_compressor_gate.weight
    AttnOutA = 41,        // blk.<L>.attn_output_a.weight
    AttnOutB = 42,        // blk.<L>.attn_output_b.weight

    Count = 43
};

inline constexpr std::size_t kLoraTargetCount = static_cast<std::size_t>(LoraTarget::Count);
static_assert(kLoraTargetCount <= 64u, "LoraTarget bitmasks fit in uint64_t");

inline constexpr const char* lora_target_name(LoraTarget target) noexcept {
    switch (target) {
        case LoraTarget::AttnQ: return "attn_q";
        case LoraTarget::AttnK: return "attn_k";
        case LoraTarget::AttnV: return "attn_v";
        case LoraTarget::AttnOutput: return "attn_output";
        case LoraTarget::IdxQProj: return "indexer.q_proj";
        case LoraTarget::IdxKProj: return "indexer.k_proj";
        case LoraTarget::GdnQkv: return "attn_qkv";
        case LoraTarget::GdnGate: return "attn_gate";
        case LoraTarget::GdnSsmAlpha: return "ssm_alpha";
        case LoraTarget::GdnSsmBeta: return "ssm_beta";
        case LoraTarget::GdnSsmOut: return "ssm_out";
        case LoraTarget::FfnGate: return "ffn_gate";
        case LoraTarget::FfnUp: return "ffn_up";
        case LoraTarget::FfnDown: return "ffn_down";
        case LoraTarget::MoeRouter: return "ffn_gate_inp";
        case LoraTarget::SharedGate: return "ffn_gate_shexp";
        case LoraTarget::SharedUp: return "ffn_up_shexp";
        case LoraTarget::SharedDown: return "ffn_down_shexp";
        case LoraTarget::SharedGateInp: return "ffn_gate_inp_shexp";
        case LoraTarget::LmHead: return "output";
        case LoraTarget::MoeGateExps: return "ffn_gate_exps";
        case LoraTarget::MoeUpExps: return "ffn_up_exps";
        case LoraTarget::MoeDownExps: return "ffn_down_exps";
        case LoraTarget::AttnGate: return "attn_gate";
        case LoraTarget::AttnQA: return "attn_q_a";
        case LoraTarget::AttnQB: return "attn_q_b";
        case LoraTarget::AttnKvAMqa: return "attn_kv_a_mqa";
        case LoraTarget::IndexerAttnK: return "indexer.attn_k";
        case LoraTarget::IndexerAttnQB: return "indexer.attn_q_b";
        case LoraTarget::IndexerProj: return "indexer.proj";
        case LoraTarget::IndexerCompGate: return "indexer_compressor_gate";
        case LoraTarget::IndexerCompVal: return "indexer_compressor_value";
        case LoraTarget::EngramKV: return "engram_kv";
        case LoraTarget::HcAttnFn: return "hc_attn_fn";
        case LoraTarget::HcFfnFn: return "hc_ffn_fn";
        case LoraTarget::OutputHcFn: return "output_hc_fn";
        case LoraTarget::FfnRoutedDown: return "ffn_routed_down";
        case LoraTarget::FfnRoutedUp: return "ffn_routed_up";
        case LoraTarget::AttnKv: return "attn_kv";
        case LoraTarget::AttnCompKv: return "attn_compressor_kv";
        case LoraTarget::AttnCompGate: return "attn_compressor_gate";
        case LoraTarget::AttnOutA: return "attn_output_a";
        case LoraTarget::AttnOutB: return "attn_output_b";
        case LoraTarget::Count: break;
    }
    return "unknown";
}

inline constexpr bool is_lora_expert(LoraTarget t) noexcept {
    return t == LoraTarget::MoeGateExps || t == LoraTarget::MoeUpExps || t == LoraTarget::MoeDownExps;
}

enum class LoraArchGroup : uint8_t {
    Other = 0,
    Qwen4Lite = 1,
    FlashNext = 2,
    Qwen4ExpShared = 3,
    Glimmer = 4,
    Hy41 = 5,
    Nemochonk = 6,
    DeepSeek41 = 7,
};

inline LoraArchGroup classify_lora_architecture(std::string_view arch) noexcept {
    if (arch == "qwen4moe" || arch == "qwen4_moe" || arch == "qwen4exp_q4_lite" || arch == "q4_lite") {
        return LoraArchGroup::Qwen4Lite;
    }
    if (arch == "flash_next") {
        return LoraArchGroup::FlashNext;
    }
    if (arch == "qwen4exp") {
        return LoraArchGroup::Qwen4ExpShared;
    }
    if (arch == "muse-glimmer" || arch == "glimmer") {
        return LoraArchGroup::Glimmer;
    }
    if (arch == "hy_v4_flash" || arch == "hy41" || arch == "hy_v4_1_flash" ||
        arch == "hy4flash" || arch == "hy4-flash") {
        return LoraArchGroup::Hy41;
    }
    if (arch == "nemochonk" || arch == "nano" || arch == "nemochonk_nano" ||
        arch == "mistral5_nano" || arch == "mistral_5_nano") {
        return LoraArchGroup::Nemochonk;
    }
    if (arch == "deepseek41" || arch == "deepseek_v41" || arch == "dsv41" ||
        arch == "deepseek-v4.1-flash" || arch == "deepseek41_flash") {
        return LoraArchGroup::DeepSeek41;
    }
    return LoraArchGroup::Other;
}

inline bool lora_architecture_supports_routed_moe(std::string_view arch) noexcept {
    const LoraArchGroup g = classify_lora_architecture(arch);
    return g == LoraArchGroup::Qwen4Lite || g == LoraArchGroup::FlashNext ||
           g == LoraArchGroup::Qwen4ExpShared || g == LoraArchGroup::Nemochonk ||
           g == LoraArchGroup::DeepSeek41;
}

// Mutual compatibility check between two architecture tags (e.g. general.architecture
// and tundra.base.architecture, or module vs base model). When hidden_dim is known (> 0),
// shared "qwen4exp" is disambiguated between 2048-dim Qwen4-Lite and 2560-dim Flash-Next.
inline bool lora_architectures_compatible(std::string_view a,
                                          std::string_view b,
                                          int64_t hidden_dim = 0) noexcept {
    if (a.empty() || b.empty()) return false;
    if (a == b) return true;
    const LoraArchGroup ga = classify_lora_architecture(a);
    const LoraArchGroup gb = classify_lora_architecture(b);
    if (ga == LoraArchGroup::Other || gb == LoraArchGroup::Other) return false;
    if (ga == LoraArchGroup::Glimmer || gb == LoraArchGroup::Glimmer) return ga == gb;
    if (ga == LoraArchGroup::Hy41 || gb == LoraArchGroup::Hy41) return ga == gb;
    if (ga == LoraArchGroup::Nemochonk || gb == LoraArchGroup::Nemochonk) return ga == gb;
    if (ga == LoraArchGroup::DeepSeek41 || gb == LoraArchGroup::DeepSeek41) return ga == gb;
    // Remaining cases are in {Qwen4Lite, FlashNext, Qwen4ExpShared}.
    if ((ga == LoraArchGroup::Qwen4Lite && gb == LoraArchGroup::FlashNext) ||
        (ga == LoraArchGroup::FlashNext && gb == LoraArchGroup::Qwen4Lite)) {
        return false;
    }
    if ((ga == LoraArchGroup::Qwen4Lite || gb == LoraArchGroup::Qwen4Lite) && hidden_dim == 2560) {
        return false;
    }
    if ((ga == LoraArchGroup::FlashNext || gb == LoraArchGroup::FlashNext) &&
        hidden_dim > 0 && hidden_dim != 2560) {
        return false;
    }
    return true;
}

// Locale-independent, platform-invariant parser for `<path>[:<scale>]`.
// Inspects decimal significand digits BEFORE converting to double/float so
// `:1e-400` and `:-1e-400` deterministically fail with float32 underflow on
// Linux, macOS, and Windows, while `:0`, `:0.0`, `:-0.0`, and `:0e-400` remain
// valid explicit-zero no-ops.
inline bool parse_lora_arg(std::string_view text,
                           std::string& path_out,
                           float& scale_out,
                           bool& scale_explicit_out,
                           std::string& error) {
    const auto is_blank = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!text.empty() && is_blank(text.front())) text.remove_prefix(1);
    while (!text.empty() && is_blank(text.back())) text.remove_suffix(1);
    if (text.empty()) {
        error = "a file is expected";
        return false;
    }
    if (text.find(';') != std::string_view::npos) {
        error = "a LoRA path cannot contain ';'";
        return false;
    }

    path_out.clear();
    scale_out = 1.0f;
    scale_explicit_out = false;
    std::string_view path = text;

    const std::size_t colon = text.rfind(':');
    if (colon != std::string_view::npos) {
        const std::string_view head = text.substr(0, colon);
        const std::string_view tail = text.substr(colon + 1);
        const bool drive = head.size() == 1u &&
                           ((head[0] >= 'a' && head[0] <= 'z') || (head[0] >= 'A' && head[0] <= 'Z'));
        bool tail_is_path = false;
        for (char c : tail) {
            if (c == '/' || c == '\\') tail_is_path = true;
        }

        // Check decimal float syntax `[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?`
        // and locate the first non-zero digit in the significand before parsing.
        std::size_t i = 0;
        if (i < tail.size() && (tail[i] == '+' || tail[i] == '-')) ++i;
        const std::size_t sig_begin = i;
        std::size_t digits = 0;
        std::size_t dot_pos = std::string_view::npos;
        while (i < tail.size() && tail[i] >= '0' && tail[i] <= '9') {
            ++i;
            ++digits;
        }
        if (i < tail.size() && tail[i] == '.') {
            dot_pos = i;
            ++i;
            while (i < tail.size() && tail[i] >= '0' && tail[i] <= '9') {
                ++i;
                ++digits;
            }
        }
        const std::size_t sig_end = i;
        int exp_sign = 1;
        long long exp_val = 0;
        bool syntax_ok = (!tail.empty() && digits > 0u);
        if (syntax_ok && i < tail.size() && (tail[i] == 'e' || tail[i] == 'E')) {
            ++i;
            if (i < tail.size() && (tail[i] == '+' || tail[i] == '-')) {
                if (tail[i] == '-') exp_sign = -1;
                ++i;
            }
            std::size_t exp_digits = 0;
            while (i < tail.size() && tail[i] >= '0' && tail[i] <= '9') {
                if (exp_val < 1000000LL) exp_val = exp_val * 10LL + static_cast<long long>(tail[i] - '0');
                ++i;
                ++exp_digits;
            }
            if (exp_digits == 0u) syntax_ok = false;
        }
        if (i != tail.size()) syntax_ok = false;

        if (!tail_is_path && !(drive && !syntax_ok)) {
            if (!syntax_ok) {
                error = "the scale after ':' must be a number, got '" + std::string(tail) + "'";
                return false;
            }
            std::size_t first_nz = std::string_view::npos;
            for (std::size_t j = sig_begin; j < sig_end; ++j) {
                if (tail[j] >= '1' && tail[j] <= '9') {
                    first_nz = j;
                    break;
                }
            }
            if (first_nz == std::string_view::npos) {
                // Exact zero significand (`:0`, `:0.0`, `:-0.0`, `:0e-400`).
                scale_out = 0.0f;
            } else {
                const std::size_t int_end = (dot_pos == std::string_view::npos) ? sig_end : dot_pos;
                long long lead_exp10 = 0;
                if (first_nz < int_end) {
                    const std::size_t span = int_end - 1u - first_nz;
                    lead_exp10 = span > 1000000u ? 1000000LL : static_cast<long long>(span);
                } else {
                    const std::size_t span = first_nz - dot_pos;
                    lead_exp10 = -(span > 1000000u ? 1000000LL : static_cast<long long>(span));
                }
                const long long eff_exp10 = lead_exp10 + static_cast<long long>(exp_sign) * exp_val;
                if (eff_exp10 < -46LL) {
                    error = "non-zero LoRA scale underflows float32 to zero, got '" + std::string(tail) + "'";
                    return false;
                }
                if (eff_exp10 > 39LL) {
                    error = "the scale must be a finite number, got '" + std::string(tail) + "'";
                    return false;
                }
                const std::string_view clean_tail = (tail.front() == '+') ? tail.substr(1) : tail;
                std::istringstream in{std::string(clean_tail)};
                in.imbue(std::locale::classic());
                double scale_d = 0.0;
                in >> scale_d;
                if (in.fail() || !std::isfinite(scale_d) || !std::isfinite(static_cast<float>(scale_d))) {
                    error = "the scale must be a finite number, got '" + std::string(tail) + "'";
                    return false;
                }
                const float scale_f32 = static_cast<float>(scale_d);
                if (scale_f32 == 0.0f) {
                    error = "non-zero LoRA scale underflows float32 to zero, got '" + std::string(tail) + "'";
                    return false;
                }
                scale_out = scale_f32;
            }
            scale_explicit_out = true;
            path = head;
        }
    }
    if (path.empty()) {
        error = "a file is expected before ':'";
        return false;
    }
    path_out = std::string(path);
    return true;
}

inline bool parse_lora_env_list(std::string_view list_text,
                                std::vector<std::pair<std::string, float>>& out,
                                std::string& error) {
    out.clear();
    const auto is_blank = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!list_text.empty()) {
        const std::size_t cut = list_text.find(';');
        std::string_view item = list_text.substr(0, cut);
        while (!item.empty() && is_blank(item.front())) item.remove_prefix(1);
        while (!item.empty() && is_blank(item.back())) item.remove_suffix(1);
        if (!item.empty()) {
            std::string path;
            float scale = 1.0f;
            bool explicit_scale = false;
            if (!parse_lora_arg(item, path, scale, explicit_scale, error)) {
                return false;
            }
            out.emplace_back(std::move(path), scale);
        }
        if (cut == std::string_view::npos) break;
        list_text.remove_prefix(cut + 1u);
    }
    return true;
}

struct LoraArgSpec {
    std::string path;
    float scale = 1.0f;
    bool scale_explicit = false;
};

inline bool parse_lora_arg(std::string_view text,
                           LoraArgSpec& out,
                           std::string& error) {
    out = LoraArgSpec{};
    return parse_lora_arg(text, out.path, out.scale, out.scale_explicit, error);
}

inline bool parse_lora_env_list(std::string_view list_text,
                                std::vector<LoraArgSpec>& out,
                                std::string& error) {
    out.clear();
    const auto is_blank = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!list_text.empty()) {
        const std::size_t cut = list_text.find(';');
        std::string_view item = list_text.substr(0, cut);
        while (!item.empty() && is_blank(item.front())) item.remove_prefix(1);
        while (!item.empty() && is_blank(item.back())) item.remove_suffix(1);
        if (!item.empty()) {
            LoraArgSpec spec;
            if (!parse_lora_arg(item, spec, error)) {
                return false;
            }
            out.push_back(std::move(spec));
        }
        if (cut == std::string_view::npos) break;
        list_text.remove_prefix(cut + 1u);
    }
    return true;
}

// Locale-independent, ASCII-strict finite float32 scale parser used by
// `--lora <path>:<scale>`, `TUNDRA_LORA_SCALE`, and serve `lora_scales=...`.
inline bool parse_lora_scale_token(std::string_view tail,
                                   float& scale_out,
                                   std::string& error) {
    const auto is_blank = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!tail.empty() && is_blank(tail.front())) tail.remove_prefix(1);
    while (!tail.empty() && is_blank(tail.back())) tail.remove_suffix(1);
    std::size_t i = 0;
    if (i < tail.size() && (tail[i] == '+' || tail[i] == '-')) ++i;
    const std::size_t sig_begin = i;
    std::size_t digits = 0;
    std::size_t dot_pos = std::string_view::npos;
    while (i < tail.size() && tail[i] >= '0' && tail[i] <= '9') {
        ++i;
        ++digits;
    }
    if (i < tail.size() && tail[i] == '.') {
        dot_pos = i;
        ++i;
        while (i < tail.size() && tail[i] >= '0' && tail[i] <= '9') {
            ++i;
            ++digits;
        }
    }
    const std::size_t sig_end = i;
    int exp_sign = 1;
    long long exp_val = 0;
    bool syntax_ok = (!tail.empty() && digits > 0u);
    if (syntax_ok && i < tail.size() && (tail[i] == 'e' || tail[i] == 'E')) {
        ++i;
        if (i < tail.size() && (tail[i] == '+' || tail[i] == '-')) {
            if (tail[i] == '-') exp_sign = -1;
            ++i;
        }
        std::size_t exp_digits = 0;
        while (i < tail.size() && tail[i] >= '0' && tail[i] <= '9') {
            if (exp_val < 1000000LL) exp_val = exp_val * 10LL + static_cast<long long>(tail[i] - '0');
            ++i;
            ++exp_digits;
        }
        if (exp_digits == 0u) syntax_ok = false;
    }
    if (i != tail.size()) syntax_ok = false;
    if (!syntax_ok) {
        error = "LoRA scale must be a finite ASCII number, got '" + std::string(tail) + "'";
        return false;
    }
    std::size_t first_nz = std::string_view::npos;
    for (std::size_t j = sig_begin; j < sig_end; ++j) {
        if (tail[j] >= '1' && tail[j] <= '9') {
            first_nz = j;
            break;
        }
    }
    if (first_nz == std::string_view::npos) {
        scale_out = 0.0f;
        return true;
    }
    const std::size_t int_end = (dot_pos == std::string_view::npos) ? sig_end : dot_pos;
    long long lead_exp10 = 0;
    if (first_nz < int_end) {
        const std::size_t span = int_end - 1u - first_nz;
        lead_exp10 = span > 1000000u ? 1000000LL : static_cast<long long>(span);
    } else {
        const std::size_t span = first_nz - dot_pos;
        lead_exp10 = -(span > 1000000u ? 1000000LL : static_cast<long long>(span));
    }
    const long long eff_exp10 = lead_exp10 + static_cast<long long>(exp_sign) * exp_val;
    if (eff_exp10 < -46LL) {
        error = "non-zero LoRA scale underflows float32 to zero, got '" + std::string(tail) + "'";
        return false;
    }
    if (eff_exp10 > 39LL) {
        error = "the scale must be a finite number, got '" + std::string(tail) + "'";
        return false;
    }
    const std::string_view clean_tail = (tail.front() == '+') ? tail.substr(1) : tail;
    std::istringstream in{std::string(clean_tail)};
    in.imbue(std::locale::classic());
    double scale_d = 0.0;
    in >> scale_d;
    if (in.fail() || !std::isfinite(scale_d) || !std::isfinite(static_cast<float>(scale_d))) {
        error = "the scale must be a finite number, got '" + std::string(tail) + "'";
        return false;
    }
    const float scale_f32 = static_cast<float>(scale_d);
    if (scale_f32 == 0.0f) {
        error = "non-zero LoRA scale underflows float32 to zero, got '" + std::string(tail) + "'";
        return false;
    }
    scale_out = scale_f32;
    return true;
}

inline bool parse_lora_scales_delim(std::string_view text,
                                    char delim,
                                    std::vector<float>& out,
                                    std::string& error) {
    out.clear();
    if (text.empty()) {
        error = "empty lora_scales list";
        return false;
    }
    while (true) {
        const std::size_t cut = text.find(delim);
        const std::string_view item = text.substr(0, cut);
        float v = 0.0f;
        if (!parse_lora_scale_token(item, v, error)) return false;
        out.push_back(v);
        if (cut == std::string_view::npos) break;
        text.remove_prefix(cut + 1u);
    }
    return !out.empty();
}

inline bool lora_iequals_suffix(std::string_view s, std::string_view suf) noexcept {
    if (s.size() <= suf.size()) return false;
    const std::size_t off = s.size() - suf.size();
    for (std::size_t i = 0; i < suf.size(); ++i) {
        unsigned char a = static_cast<unsigned char>(s[off + i]);
        unsigned char b = static_cast<unsigned char>(suf[i]);
        if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

inline std::string lora_canonical_adapter_name(std::string_view path) {
    const std::size_t slash = path.find_last_of("/\\");
    std::string_view base = (slash == std::string_view::npos) ? path : path.substr(slash + 1u);
    if (lora_iequals_suffix(base, ".gguf")) {
        base.remove_suffix(5u);
    }
    if (lora_iequals_suffix(base, ".lora")) {
        base.remove_suffix(5u);
    }
    return base.empty() ? std::string("adapter") : std::string(base);
}

inline std::string lora_url_encode_token(std::string_view text) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.';
        if (ok) {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0xFu]);
            out.push_back(kHex[c & 0xFu]);
        }
    }
    return out;
}

inline bool apply_lora_scale_env(std::string_view scale_env,
                                 std::vector<LoraArgSpec>& specs,
                                 std::size_t first_idx,
                                 std::string& error) {
    std::vector<float> vals;
    if (!parse_lora_scales_delim(scale_env, ';', vals, error)) return false;
    const std::size_t count = specs.size() - first_idx;
    if (count == 0u) return true;
    if (vals.size() != 1u && vals.size() != count) {
        error = "expected 1 or " + std::to_string(count) + " scale value(s), got " + std::to_string(vals.size());
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        LoraArgSpec& item = specs[first_idx + i];
        if (!item.scale_explicit) {
            item.scale = vals.size() == 1u ? vals[0] : vals[i];
            item.scale_explicit = true;
        }
    }
    return true;
}

// IEEE-754 bitwise finiteness, all-zero payload check, and host conversion helpers (immune to -ffast-math).
inline constexpr bool lora_f32_bits_finite(uint32_t bits) noexcept {
    return ((bits >> 23) & 0xFFu) != 0xFFu;
}

inline constexpr bool lora_f16_bits_finite(uint16_t bits) noexcept {
    return ((bits >> 10) & 0x1Fu) != 0x1Fu;
}

inline constexpr bool lora_bf16_bits_finite(uint16_t bits) noexcept {
    return ((bits >> 7) & 0xFFu) != 0xFFu;
}

inline bool is_lora_payload_all_zero(const uint8_t* data, std::size_t size, LoraDType dt) noexcept {
    const std::size_t elem_bytes = lora_dtype_bytes(dt);
    if (elem_bytes == 0u || !size || (size % elem_bytes) != 0u) return false;
    const std::size_t count = size / elem_bytes;
    if (dt == LoraDType::F32) {
        for (std::size_t i = 0; i < count; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, data + i * 4u, 4u);
            if ((bits & 0x7FFFFFFFu) != 0u) return false;
        }
        return true;
    }
    for (std::size_t i = 0; i < count; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, data + i * 2u, 2u);
        if ((bits & 0x7FFFu) != 0u) return false;
    }
    return true;
}

inline bool is_lora_payload_all_zero(const std::vector<uint8_t>& bytes, LoraDType dt) noexcept {
    return is_lora_payload_all_zero(bytes.data(), bytes.size(), dt);
}

inline float lora_bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline uint16_t lora_f32_to_bf16(float value) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float lora_f16_to_f32(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline uint16_t lora_f32_to_f16(float value) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        const uint32_t m = mant | 0x00800000u;
        const int32_t shift = 14 - new_exp;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t sub = m >> shift;
        const uint32_t rem = m & mask;
        if (rem > half_bit || (rem == half_bit && (sub & 1u) != 0u)) ++sub;
        return static_cast<uint16_t>(sign | sub);
    }
    uint32_t rounded = mant;
    const uint32_t rem = rounded & 0x1FFFu;
    rounded >>= 13;
    if (rem > 0x1000u || (rem == 0x1000u && (rounded & 1u) != 0u)) {
        ++rounded;
        if (rounded == 0x0400u) {
            rounded = 0u;
            if (new_exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint16_t>(new_exp + 1) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(new_exp) << 10) | static_cast<uint16_t>(rounded));
}

struct LoraTargetShape {
    int32_t layer = -1;
    LoraTarget target = LoraTarget::Count;
    int64_t n_in = 0;
    int64_t n_out = 0;
};

struct LoraModelSchema {
    int32_t n_layers = 0;
    int32_t n_mtp_layers = 0;
    int32_t n_experts = 0;
    std::vector<std::string> accepted_architectures;
    std::unordered_map<std::string, LoraTargetShape> targets;

    void add_target(std::string canonical_name, int32_t layer, LoraTarget target, int64_t n_in, int64_t n_out) {
        targets[std::move(canonical_name)] = LoraTargetShape{layer, target, n_in, n_out};
    }

    void add_layer_target(int32_t layer, const char* suffix, LoraTarget target, int64_t n_in, int64_t n_out) {
        add_target("blk." + std::to_string(layer) + "." + suffix, layer, target, n_in, n_out);
    }
};

struct LoraPairData {
    std::string base_name;
    int32_t layer = -1;
    LoraTarget target = LoraTarget::Count;
    int32_t n_in = 0;
    int32_t n_out = 0;
    int32_t rank = 0;
    int32_t n_experts = 0; // zero for 2D matrices
    float alpha_override = 0.0f;
    LoraDType a_type = LoraDType::F32;
    LoraDType b_type = LoraDType::F32;
    std::vector<uint8_t> a_bytes;
    std::vector<uint8_t> b_bytes;
};

// Only experts with both factors non-zero contribute. An empty intersection
// must not select the split expert path, even if neither tensor is all zero.
inline std::vector<int32_t> lora_active_slices(const LoraPairData& p) {
    const int count = (std::max)(1, p.n_experts);
    const auto a = p.a_bytes.size() / count, b = p.b_bytes.size() / count;
    std::vector<int32_t> active;
    for (int e = 0; e < count; ++e) {
        if (!is_lora_payload_all_zero(p.a_bytes.data() + e * a, a, p.a_type) &&
            !is_lora_payload_all_zero(p.b_bytes.data() + e * b, b, p.b_type)) active.push_back(e);
    }
    return active;
}

struct LoraAdapterData {
    std::string path;
    std::string name;
    std::string architecture;
    float alpha = 0.0f;
    float user_scale = 1.0f;
    int32_t max_rank = 0;
    uint64_t digest = 0;
    std::vector<LoraPairData> pairs;

    float pair_base_scale(const LoraPairData& pair) const noexcept {
        if (pair.rank <= 0) return 0.0f;
        const double a = (pair.alpha_override != 0.0f) ? static_cast<double>(pair.alpha_override)
                                                       : static_cast<double>(alpha);
        return static_cast<float>(a / static_cast<double>(pair.rank));
    }

    float effective_scale_for_rank(int32_t rank) const noexcept {
        if (user_scale == 0.0f || rank <= 0) return 0.0f;
        const double s = (static_cast<double>(alpha) / static_cast<double>(rank)) * static_cast<double>(user_scale);
        return static_cast<float>(s);
    }

    float pair_effective_scale(const LoraPairData& pair) const noexcept {
        if (pair.alpha_override == 0.0f) return effective_scale_for_rank(pair.rank);
        return static_cast<float>((static_cast<double>(pair.alpha_override) / pair.rank) * user_scale);
    }

    bool zero_impact() const noexcept {
        if (user_scale == 0.0f || pairs.empty()) return true;
        for (const LoraPairData& pair : pairs) {
            if (pair_effective_scale(pair) == 0.0f) continue;
            if (is_lora_payload_all_zero(pair.a_bytes, pair.a_type) ||
                is_lora_payload_all_zero(pair.b_bytes, pair.b_type)) {
                continue;
            }
            return false;
        }
        return true;
    }
};

using LoraAdapter = LoraAdapterData;

namespace lora_detail {

inline constexpr uint32_t kGgufMagicLE = 0x46554747u; // "GGUF"
inline constexpr uint64_t kMaxLoraHeaderBytes = 64ULL << 20;
inline constexpr uint64_t kMaxLoraPayloadBytes = 16ULL << 30; // full routed adapters can exceed 2 GiB
inline constexpr uint64_t kMaxLoraKvCount = 65536ULL;
inline constexpr uint64_t kMaxLoraTensorCount = 65536ULL;

inline uint64_t fnv1a64(uint64_t h, const void* data, std::size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool mul_u64_overflow(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ULL && b > (std::numeric_limits<uint64_t>::max)() / a) return true;
    out = a * b;
    return false;
}

inline bool printable_ascii_name(std::string_view text) noexcept {
    if (text.empty()) return false;
    for (char c : text) {
        const auto u = static_cast<unsigned char>(c);
        if (u < 0x20u || u == 0x7Fu) return false;
    }
    return true;
}

class LoraByteReader {
public:
    virtual ~LoraByteReader() = default;
    virtual uint64_t size() const noexcept = 0;
    virtual uint64_t tell() const noexcept = 0;
    virtual bool seek(uint64_t pos) = 0;
    virtual bool read_bytes(void* dst, std::size_t n) = 0;

    uint64_t remaining() const noexcept {
        const uint64_t pos = tell();
        const uint64_t sz = size();
        return pos <= sz ? (sz - pos) : 0ULL;
    }

    uint64_t remaining_header_budget() const noexcept {
        const uint64_t pos = tell();
        if (pos > kMaxLoraHeaderBytes) return 0ULL;
        const uint64_t budget = kMaxLoraHeaderBytes - pos;
        const uint64_t rem = remaining();
        return budget < rem ? budget : rem;
    }

    template <typename T>
    bool read_le(T& out) {
        if (sizeof(T) > remaining_header_budget()) return false;
        uint8_t raw[sizeof(T)] = {};
        if (!read_bytes(raw, sizeof(T))) return false;
        uint64_t bits = 0;
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            bits |= static_cast<uint64_t>(raw[i]) << (8u * i);
        }
        out = static_cast<T>(bits);
        return true;
    }

    bool read_f32(float& out) {
        uint32_t bits = 0;
        if (!read_le(bits)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }

    bool read_f64(double& out) {
        uint64_t bits = 0;
        if (!read_le(bits)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }

    bool read_string(std::string& out, uint64_t max_len) {
        uint64_t len = 0;
        if (!read_le(len) || len > max_len || len > remaining_header_budget()) return false;
        out.assign(static_cast<std::size_t>(len), '\0');
        return len == 0ULL || read_bytes(out.data(), static_cast<std::size_t>(len));
    }

    bool skip_bytes(uint64_t n) {
        if (n > remaining_header_budget()) return false;
        return seek(tell() + n);
    }

    bool skip_gguf_value(uint32_t vtype, int depth = 0) {
        if (depth > 4 || tell() > kMaxLoraHeaderBytes) return false;
        switch (vtype) {
            case 0u:
            case 1u: {
                uint8_t v = 0;
                return read_le(v);
            }
            case 7u: {
                uint8_t v = 0;
                return read_le(v) && v <= 1u;
            }
            case 2u:
            case 3u: {
                uint16_t v = 0;
                return read_le(v);
            }
            case 4u:
            case 5u:
            case 6u: {
                uint32_t v = 0;
                return read_le(v);
            }
            case 10u:
            case 11u:
            case 12u: {
                uint64_t v = 0;
                return read_le(v);
            }
            case 8u: {
                uint64_t len = 0;
                if (!read_le(len) || len > (32ULL << 20)) return false;
                return skip_bytes(len);
            }
            case 9u: {
                uint32_t elem_type = 0;
                uint64_t count = 0;
                if (!read_le(elem_type) || elem_type == 9u || elem_type > 12u || !read_le(count)) return false;
                if (elem_type == 8u) {
                    if (count > remaining_header_budget() / 8ULL) return false;
                    for (uint64_t i = 0; i < count; ++i) {
                        uint64_t slen = 0;
                        if (!read_le(slen) || slen > (32ULL << 20) || !skip_bytes(slen)) return false;
                    }
                    return true;
                }
                uint64_t elem_sz = 0;
                switch (elem_type) {
                    case 0u: case 1u: case 7u: elem_sz = 1ULL; break;
                    case 2u: case 3u: elem_sz = 2ULL; break;
                    case 4u: case 5u: case 6u: elem_sz = 4ULL; break;
                    case 10u: case 11u: case 12u: elem_sz = 8ULL; break;
                    default: return false;
                }
                if (elem_type == 7u) {
                    if (count > remaining_header_budget()) return false;
                    for (uint64_t i = 0; i < count; ++i) {
                        uint8_t b = 0;
                        if (!read_le(b) || b > 1u) return false;
                    }
                    return true;
                }
                uint64_t bytes = 0;
                if (mul_u64_overflow(count, elem_sz, bytes)) return false;
                return skip_bytes(bytes);
            }
            default:
                return false;
        }
    }
};

class MemoryLoraByteReader final : public LoraByteReader {
public:
    MemoryLoraByteReader(const void* data, std::size_t size)
        : data_(static_cast<const uint8_t*>(data)), size_(static_cast<uint64_t>(size)) {}

    uint64_t size() const noexcept override { return size_; }
    uint64_t tell() const noexcept override { return pos_; }

    bool seek(uint64_t pos) override {
        if (pos > size_) return false;
        pos_ = pos;
        return true;
    }

    bool read_bytes(void* dst, std::size_t n) override {
        if (static_cast<uint64_t>(n) > remaining()) return false;
        if (n > 0u) std::memcpy(dst, data_ + pos_, n);
        pos_ += static_cast<uint64_t>(n);
        return true;
    }

private:
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
    uint64_t pos_ = 0;
};

class FileLoraByteReader final : public LoraByteReader {
public:
    explicit FileLoraByteReader(const std::string& path) : f_(path, std::ios::binary) {
        if (!f_.is_open()) return;
        f_.seekg(0, std::ios::end);
        const std::streampos end_pos = f_.tellg();
        if (end_pos >= 0) {
            size_ = static_cast<uint64_t>(end_pos);
            open_ok_ = true;
        }
        f_.seekg(0, std::ios::beg);
    }

    bool ok() const noexcept { return open_ok_; }
    uint64_t size() const noexcept override { return size_; }
    uint64_t tell() const noexcept override { return pos_; }

    bool seek(uint64_t pos) override {
        if (!open_ok_ || pos > size_) return false;
        f_.clear();
        f_.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
        if (!f_) return false;
        pos_ = pos;
        return true;
    }

    bool read_bytes(void* dst, std::size_t n) override {
        if (!open_ok_ || static_cast<uint64_t>(n) > remaining()) return false;
        if (n == 0u) return true;
        if (!f_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n))) return false;
        if (static_cast<std::size_t>(f_.gcount()) != n) return false;
        pos_ += static_cast<uint64_t>(n);
        return true;
    }

private:
    std::ifstream f_;
    uint64_t size_ = 0;
    uint64_t pos_ = 0;
    bool open_ok_ = false;
};

inline bool parse_blk_layer_prefix(std::string_view base_name, int32_t& layer_out) noexcept {
    if (base_name.size() <= 5 || base_name.rfind("blk.", 0) != 0) return false;
    const std::size_t dot = base_name.find('.', 4);
    if (dot == std::string_view::npos || dot == 4 || dot > 13) return false;
    const std::string_view digits = base_name.substr(4, dot - 4);
    if (digits.size() > 1 && digits[0] == '0') return false;
    long long v = 0;
    for (char c : digits) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
    }
    if (v < 0 || v > static_cast<long long>((std::numeric_limits<int32_t>::max)())) return false;
    layer_out = static_cast<int32_t>(v);
    return true;
}

inline bool is_moe_expert_tensor_name(std::string_view base_name) noexcept {
    return base_name.find("ffn_gate_exps") != std::string_view::npos ||
           base_name.find("ffn_up_exps") != std::string_view::npos ||
           base_name.find("ffn_down_exps") != std::string_view::npos ||
           base_name.find("_exps.") != std::string_view::npos ||
           (base_name.size() >= 5 && base_name.substr(base_name.size() - 5) == "_exps");
}

inline bool verify_payload_finite(const std::vector<uint8_t>& bytes,
                                  LoraDType dt,
                                  const std::string& label,
                                  const std::string& tensor_name,
                                  std::string& err) {
    const std::size_t elem_bytes = lora_dtype_bytes(dt);
    if (elem_bytes == 0u || (bytes.size() % elem_bytes) != 0u) {
        err = label + ": internal byte-size mismatch on tensor '" + tensor_name + "'";
        return false;
    }
    const std::size_t count = bytes.size() / elem_bytes;
    if (dt == LoraDType::F32) {
        for (std::size_t i = 0; i < count; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, bytes.data() + i * 4u, 4u);
            if (!lora_f32_bits_finite(bits)) {
                err = label + ": tensor '" + tensor_name + "' contains NaN or Inf at element " + std::to_string(i);
                return false;
            }
        }
        return true;
    }
    if (dt == LoraDType::F16) {
        for (std::size_t i = 0; i < count; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, bytes.data() + i * 2u, 2u);
            if (!lora_f16_bits_finite(bits)) {
                err = label + ": tensor '" + tensor_name + "' contains F16 NaN or Inf at element " + std::to_string(i);
                return false;
            }
        }
        return true;
    }
    for (std::size_t i = 0; i < count; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, bytes.data() + i * 2u, 2u);
        if (!lora_bf16_bits_finite(bits)) {
            err = label + ": tensor '" + tensor_name + "' contains BF16 NaN or Inf at element " + std::to_string(i);
            return false;
        }
    }
    return true;
}

inline bool load_lora_gguf_reader(LoraByteReader& r,
                                  const std::string& label,
                                  float user_scale,
                                  const LoraModelSchema& schema,
                                  LoraAdapterData& out,
                                  std::string& err) {
    out = LoraAdapterData{};
    out.path = label;
    out.user_scale = user_scale;

    if (!std::isfinite(user_scale)) {
        err = label + ": non-finite LoRA scale";
        return false;
    }
    if (schema.n_layers <= 0 || schema.targets.empty()) {
        err = label + ": invalid target model LoRA schema";
        return false;
    }
    if (r.size() < 24ULL) {
        err = label + ": file is too small to be a GGUF LoRA adapter";
        return false;
    }

    uint32_t magic = 0;
    if (!r.read_le(magic) || magic != kGgufMagicLE) {
        err = label + ": invalid GGUF magic (not a GGUF file)";
        return false;
    }
    uint32_t version = 0;
    if (!r.read_le(version)) {
        err = label + ": truncated GGUF version";
        return false;
    }
    if (version != 2u && version != 3u) {
        const uint32_t swapped = ((version & 0xFFu) << 24) | ((version & 0xFF00u) << 8) |
                                 ((version >> 8) & 0xFF00u) | (version >> 24);
        if (swapped >= 1u && swapped <= 3u) {
            err = label + ": big-endian GGUF files are not supported";
            return false;
        }
        err = label + ": unsupported GGUF version " + std::to_string(version) + " (expected 2 or 3)";
        return false;
    }

    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_le(n_tensors) || !r.read_le(n_kv)) {
        err = label + ": truncated GGUF counts";
        return false;
    }
    if (n_tensors == 0ULL || n_tensors > kMaxLoraTensorCount) {
        err = label + ": invalid GGUF LoRA tensor count " + std::to_string(n_tensors);
        return false;
    }
    if (n_kv == 0ULL || n_kv > kMaxLoraKvCount) {
        err = label + ": invalid GGUF metadata count " + std::to_string(n_kv);
        return false;
    }
    const uint64_t rem_after_hdr = r.remaining();
    if (n_kv > rem_after_hdr / 14ULL || n_tensors > rem_after_hdr / 25ULL ||
        (n_kv * 14ULL + n_tensors * 25ULL) > rem_after_hdr) {
        err = label + ": GGUF header declares more entries than the file can hold";
        return false;
    }

    uint64_t alignment = 32ULL;
    std::string general_type;
    std::string adapter_type;
    std::string base_architecture;
    bool has_general_type = false;
    bool has_adapter_type = false;
    bool has_architecture = false;
    bool has_base_architecture = false;
    bool has_alpha = false;
    double alpha_f64 = 0.0;
    std::unordered_map<std::string, float> overrides;
    std::unordered_set<std::string> seen_keys;

    for (uint64_t i = 0; i < n_kv; ++i) {
        if (r.tell() > kMaxLoraHeaderBytes) {
            err = label + ": GGUF metadata exceeds header size limit";
            return false;
        }
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_string(key, 1024ULL) || !printable_ascii_name(key) || !r.read_le(vtype)) {
            err = label + ": malformed or truncated GGUF metadata entry";
            return false;
        }
        if (!seen_keys.insert(key).second) {
            err = label + ": duplicate GGUF metadata key '" + key + "'";
            return false;
        }

        if (key == "general.type") {
            if (vtype != 8u || !r.read_string(general_type, 128ULL)) {
                err = label + ": general.type must be a string";
                return false;
            }
            has_general_type = true;
        } else if (key == "adapter.type") {
            if (vtype != 8u || !r.read_string(adapter_type, 128ULL)) {
                err = label + ": adapter.type must be a string";
                return false;
            }
            has_adapter_type = true;
        } else if (key == "general.architecture") {
            if (vtype != 8u || !r.read_string(out.architecture, 256ULL)) {
                err = label + ": general.architecture must be a string";
                return false;
            }
            has_architecture = true;
        } else if (key == "tundra.base.architecture") {
            if (vtype != 8u || !r.read_string(base_architecture, 256ULL)) {
                err = label + ": tundra.base.architecture must be a string";
                return false;
            }
            has_base_architecture = true;
        } else if (key == "general.name") {
            if (vtype != 8u || !r.read_string(out.name, 512ULL)) {
                err = label + ": general.name must be a string";
                return false;
            }
        } else if (key == "general.alignment") {
            uint64_t al = 0;
            if (vtype == 4u) {
                uint32_t v = 0;
                if (!r.read_le(v)) { err = label + ": truncated general.alignment"; return false; }
                al = v;
            } else if (vtype == 5u) {
                int32_t v = 0;
                if (!r.read_le(v) || v <= 0) { err = label + ": invalid general.alignment"; return false; }
                al = static_cast<uint64_t>(v);
            } else if (vtype == 10u) {
                if (!r.read_le(al)) { err = label + ": truncated general.alignment"; return false; }
            } else {
                err = label + ": general.alignment must be a positive integer";
                return false;
            }
            if (al == 0ULL || al > 4096ULL || (al & (al - 1ULL)) != 0ULL) {
                err = label + ": general.alignment must be a power of two in [1, 4096]";
                return false;
            }
            alignment = al;
        } else if (key == "adapter.lora.alpha" || key.rfind("adapter.lora.alpha.", 0) == 0 ||
                   (key.size() > 11 && key.compare(key.size() - 11, 11, ".lora_alpha") == 0)) {
            double value = 0.0;
            if (vtype == 6u) {
                float f = 0.0f;
                if (!r.read_f32(f)) { err = label + ": truncated adapter.lora.alpha"; return false; }
                value = static_cast<double>(f);
            } else if (vtype == 12u) {
                if (!r.read_f64(value)) { err = label + ": truncated adapter.lora.alpha"; return false; }
            } else if (vtype == 4u) {
                uint32_t v = 0;
                if (!r.read_le(v)) { err = label + ": truncated adapter.lora.alpha"; return false; }
                value = static_cast<double>(v);
            } else if (vtype == 5u) {
                int32_t v = 0;
                if (!r.read_le(v)) { err = label + ": truncated adapter.lora.alpha"; return false; }
                value = static_cast<double>(v);
            } else {
                err = label + ": adapter.lora.alpha must be a numeric scalar";
                return false;
            }
            if (key == "adapter.lora.alpha") {
                alpha_f64 = value;
                has_alpha = true;
            } else {
                std::string name = key.rfind("adapter.lora.alpha.", 0) == 0 ?
                    key.substr(19) : key.substr(0, key.size() - 11);
                if (!schema.targets.count(name)) name += ".weight";
                if (!(value > 0) || value > (std::numeric_limits<float>::max)() ||
                    !(static_cast<float>(value) > 0) || !overrides.emplace(name, static_cast<float>(value)).second) {
                    err = label + ": invalid or duplicate LoRA alpha override for " + name;
                    return false;
                }
            }
        } else {
            if (!r.skip_gguf_value(vtype)) {
                err = label + ": malformed GGUF metadata value for key '" + key + "'";
                return false;
            }
        }
    }

    if (!has_general_type || general_type != "adapter") {
        err = label + ": expected general.type == 'adapter', got '" +
              (has_general_type ? general_type : std::string("<missing>")) + "'";
        return false;
    }
    if (!has_adapter_type || adapter_type != "lora") {
        err = label + ": expected adapter.type == 'lora', got '" +
              (has_adapter_type ? adapter_type : std::string("<missing>")) + "'";
        return false;
    }
    if (!has_alpha || !std::isfinite(alpha_f64) || !(alpha_f64 > 0.0) ||
        alpha_f64 > static_cast<double>((std::numeric_limits<float>::max)())) {
        err = label + ": adapter.lora.alpha must be a finite positive float";
        return false;
    }
    const float alpha_f32 = static_cast<float>(alpha_f64);
    if (!std::isfinite(alpha_f32) || !(alpha_f32 > 0.0f)) {
        err = label + ": adapter.lora.alpha underflows or overflows float32";
        return false;
    }
    out.alpha = alpha_f32;

    const auto check_arch_in_schema = [&](const std::string& arch_val, const char* key_name) -> bool {
        if (schema.accepted_architectures.empty()) return true;
        const auto it = std::find(schema.accepted_architectures.begin(),
                                  schema.accepted_architectures.end(),
                                  arch_val);
        if (it == schema.accepted_architectures.end()) {
            std::string expected;
            for (std::size_t i = 0; i < schema.accepted_architectures.size(); ++i) {
                if (i > 0u) expected += ", ";
                expected += schema.accepted_architectures[i];
            }
            err = label + ": architecture mismatch on " + std::string(key_name) + ": adapter targets '" +
                  arch_val + "', expected one of [" + expected + "]";
            return false;
        }
        return true;
    };

    if (has_architecture) {
        if (!printable_ascii_name(out.architecture)) {
            err = label + ": general.architecture must be a non-empty printable string";
            return false;
        }
        if (!check_arch_in_schema(out.architecture, "general.architecture")) {
            return false;
        }
    }
    if (has_base_architecture) {
        if (!printable_ascii_name(base_architecture)) {
            err = label + ": tundra.base.architecture must be a non-empty printable string";
            return false;
        }
        if (has_architecture && !lora_architectures_compatible(out.architecture, base_architecture)) {
            err = label + ": conflicting general.architecture '" + out.architecture +
                  "' and tundra.base.architecture '" + base_architecture + "'";
            return false;
        }
        if (!check_arch_in_schema(base_architecture, "tundra.base.architecture")) {
            return false;
        }
        if (!has_architecture) {
            out.architecture = base_architecture;
        }
    }

    struct RawHalf {
        bool present = false;
        std::string raw_name;
        uint32_t n_dims = 0;
        uint64_t dims[4] = {1ULL, 1ULL, 1ULL, 1ULL};
        LoraDType dtype = LoraDType::F32;
        uint64_t offset = 0;
        uint64_t byte_size = 0;
    };
    struct PendingPair {
        std::string canonical_base;
        LoraTargetShape target_shape;
        RawHalf a;
        RawHalf b;
    };

    std::unordered_set<std::string> seen_tensor_names;
    std::unordered_map<std::string, PendingPair> pending;
    pending.reserve(static_cast<std::size_t>((std::min)(n_tensors, uint64_t{4096})));

    for (uint64_t i = 0; i < n_tensors; ++i) {
        if (r.tell() > kMaxLoraHeaderBytes) {
            err = label + ": GGUF tensor table exceeds header size limit";
            return false;
        }
        std::string tname;
        uint32_t n_dims = 0;
        if (!r.read_string(tname, 512ULL) || !printable_ascii_name(tname) || !r.read_le(n_dims)) {
            err = label + ": malformed or truncated GGUF tensor descriptor";
            return false;
        }
        if (!seen_tensor_names.insert(tname).second) {
            err = label + ": duplicate tensor name '" + tname + "'";
            return false;
        }
        if (n_dims == 0u || n_dims > 4u) {
            err = label + ": tensor '" + tname + "' has invalid rank " + std::to_string(n_dims);
            return false;
        }
        uint64_t dims[4] = {1ULL, 1ULL, 1ULL, 1ULL};
        uint64_t elems = 1ULL;
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!r.read_le(dims[d]) || dims[d] == 0ULL || mul_u64_overflow(elems, dims[d], elems)) {
                err = label + ": tensor '" + tname + "' has invalid or overflowing dimensions";
                return false;
            }
        }
        uint32_t raw_type = 0;
        uint64_t offset = 0;
        if (!r.read_le(raw_type) || !r.read_le(offset)) {
            err = label + ": truncated type or offset on tensor '" + tname + "'";
            return false;
        }

        bool is_a = false;
        std::string raw_base;
        if (tname.size() > 7u && tname.compare(tname.size() - 7u, 7u, ".lora_a") == 0) {
            is_a = true;
            raw_base = tname.substr(0u, tname.size() - 7u);
        } else if (tname.size() > 7u && tname.compare(tname.size() - 7u, 7u, ".lora_b") == 0) {
            is_a = false;
            raw_base = tname.substr(0u, tname.size() - 7u);
        } else {
            err = label + ": unexpected non-LoRA tensor '" + tname + "' (expected '*.lora_a' or '*.lora_b')";
            return false;
        }

        if (schema.n_experts <= 0 && is_moe_expert_tensor_name(raw_base)) {
            err = label + ": unsupported 3D MoE expert LoRA tensor '" + tname +
                  "' (dense 2D projections only)";
            return false;
        }
        if (raw_base.find(".attn_k_b") != std::string::npos ||
            raw_base.find(".attn_v_b") != std::string::npos ||
            (schema.n_experts <= 0 && n_dims == 3u)) {
            err = label + ": unsupported 3D LoRA tensor '" + tname +
                  "' (dense 2D projections only)";
            return false;
        }
        if (raw_base.rfind("token_embd", 0) == 0 || raw_base.rfind("per_layer_token_embd", 0) == 0) {
            err = label + ": unsupported token embedding LoRA tensor '" + tname +
                  "' (linear projections only)";
            return false;
        }
        if (n_dims > 3u) {
            err = label + ": tensor '" + tname + "' has " + std::to_string(n_dims) +
                  " dimensions (expected 2D or 3D LoRA matrix)";
            return false;
        }

        LoraDType dtype = LoraDType::F32;
        if (!parse_lora_dtype(raw_type, dtype)) {
            err = label + ": tensor '" + tname + "' has unsupported GGUF tensor type " +
                  std::to_string(raw_type) + " (expected F32, F16, or BF16)";
            return false;
        }

        uint64_t byte_size = 0;
        if (mul_u64_overflow(elems, static_cast<uint64_t>(lora_dtype_bytes(dtype)), byte_size)) {
            err = label + ": byte size overflows on tensor '" + tname + "'";
            return false;
        }

        std::string canonical = raw_base;
        auto target_it = schema.targets.find(canonical);
        if (target_it == schema.targets.end() &&
            !(canonical.size() > 7u && canonical.compare(canonical.size() - 7u, 7u, ".weight") == 0)) {
            const std::string with_weight = canonical + ".weight";
            target_it = schema.targets.find(with_weight);
            if (target_it != schema.targets.end()) canonical = with_weight;
        }
        if (target_it == schema.targets.end()) {
            int32_t blk_layer = -1;
            if (parse_blk_layer_prefix(canonical, blk_layer) && blk_layer >= schema.n_layers) {
                if (blk_layer < schema.n_layers + schema.n_mtp_layers) {
                    err = label + ": tensor '" + tname + "' targets MTP drafter block " +
                          std::to_string(blk_layer) + " outside the " + std::to_string(schema.n_layers) +
                          " trunk layers";
                } else {
                    err = label + ": tensor '" + tname + "' targets layer " + std::to_string(blk_layer) +
                          ", model has " + std::to_string(schema.n_layers) + " layers";
                }
                return false;
            }
            err = label + ": unsupported or mismatched LoRA target '" + raw_base + "' for this model geometry";
            return false;
        }

        const bool expert = is_lora_expert(target_it->second.target);
        if (expert != (n_dims == 3u) || expert != is_moe_expert_tensor_name(canonical) ||
            (expert && (schema.n_experts <= 0 || dims[2] != static_cast<uint64_t>(schema.n_experts)))) {
            err = label + ": invalid dimensions or expert count for '" + tname + "'";
            return false;
        }
        PendingPair& slot = pending[canonical];
        if (slot.canonical_base.empty()) {
            slot.canonical_base = canonical;
            slot.target_shape = target_it->second;
        }
        RawHalf& half = is_a ? slot.a : slot.b;
        if (half.present) {
            err = label + ": duplicate LoRA " + std::string(is_a ? "A" : "B") +
                  " tensor for base target '" + canonical + "'";
            return false;
        }
        half.present = true;
        half.raw_name = std::move(tname);
        half.n_dims = n_dims;
        for (int d = 0; d < 4; ++d) half.dims[d] = dims[d];
        half.dtype = dtype;
        half.offset = offset;
        half.byte_size = byte_size;
    }

    for (const auto& entry : overrides) {
        if (pending.count(entry.first) == 0) {
            err = label + ": alpha override has no LoRA pair for " + entry.first;
            return false;
        }
    }
    const uint64_t header_end = r.tell();
    if (header_end > (std::numeric_limits<uint64_t>::max)() - (alignment - 1ULL)) {
        err = label + ": GGUF data offset overflows";
        return false;
    }
    const uint64_t data_offset = ((header_end + alignment - 1ULL) / alignment) * alignment;
    if (data_offset > r.size()) {
        err = label + ": file ends before GGUF tensor payload section";
        return false;
    }
    const uint64_t data_bytes = r.size() - data_offset;

    std::vector<const PendingPair*> ordered;
    ordered.reserve(pending.size());
    for (const auto& kv : pending) ordered.push_back(&kv.second);
    std::sort(ordered.begin(), ordered.end(), [](const PendingPair* lhs, const PendingPair* rhs) {
        if (lhs->target_shape.layer != rhs->target_shape.layer) {
            return lhs->target_shape.layer < rhs->target_shape.layer;
        }
        return static_cast<int>(lhs->target_shape.target) < static_cast<int>(rhs->target_shape.target);
    });

    uint64_t total_payload_bytes = 0;
    for (const PendingPair* pp : ordered) {
        if (!pp->a.present || !pp->b.present) {
            err = label + ": incomplete LoRA pair for '" + pp->canonical_base + "' (missing " +
                  std::string(!pp->a.present ? ".lora_a" : ".lora_b") + ")";
            return false;
        }
        const int64_t want_in = pp->target_shape.n_in;
        const int64_t want_out = pp->target_shape.n_out;
        const uint32_t ndim = is_lora_expert(pp->target_shape.target) ? 3u : 2u;
        if (pp->a.n_dims != ndim || pp->a.dims[0] != static_cast<uint64_t>(want_in)) {
            err = label + ": tensor '" + pp->a.raw_name + "' has shape [" + std::to_string(pp->a.dims[0]) +
                  ", " + std::to_string(pp->a.dims[1]) + "], expected [" + std::to_string(want_in) + ", r]";
            return false;
        }
        const uint64_t rank_u64 = pp->a.dims[1];
        if (rank_u64 == 0ULL || rank_u64 > static_cast<uint64_t>(kMaxLoraRank)) {
            err = label + ": tensor '" + pp->a.raw_name + "' has unsupported LoRA rank " +
                  std::to_string(rank_u64) + " (supported range is 1.." + std::to_string(kMaxLoraRank) + ")";
            return false;
        }
        const bool b_shape_ok =
            (pp->b.n_dims == ndim && pp->b.dims[0] == rank_u64 && pp->b.dims[1] == static_cast<uint64_t>(want_out)) ||
            (ndim == 2 && want_out == 1 && pp->b.n_dims == 1u && pp->b.dims[0] == rank_u64);
        if (!b_shape_ok) {
            err = label + ": tensor '" + pp->b.raw_name + "' has shape [" + std::to_string(pp->b.dims[0]) +
                  ", " + std::to_string(pp->b.dims[1]) + "], expected [" + std::to_string(rank_u64) +
                  ", " + std::to_string(want_out) + "]";
            return false;
        }
        for (const RawHalf* h : {&pp->a, &pp->b}) {
            if ((h->offset % alignment) != 0ULL) {
                err = label + ": tensor '" + h->raw_name + "' offset is not aligned to " + std::to_string(alignment);
                return false;
            }
            if (h->offset > data_bytes || h->byte_size > data_bytes - h->offset) {
                err = label + ": tensor '" + h->raw_name + "' payload exceeds file bounds";
                return false;
            }
            if (h->byte_size > kMaxLoraPayloadBytes - total_payload_bytes) {
                err = label + ": total LoRA payload exceeds safety limit";
                return false;
            }
            total_payload_bytes += h->byte_size;
        }

        const auto it = overrides.find(pp->canonical_base);
        const float alpha = it == overrides.end() ? out.alpha : it->second;
        const double eff_scale_f64 =
            (static_cast<double>(alpha) / static_cast<double>(rank_u64)) * static_cast<double>(user_scale);
        const float eff_scale_f32 = static_cast<float>(eff_scale_f64);
        if (!std::isfinite(eff_scale_f64) ||
            std::fabs(eff_scale_f64) > static_cast<double>((std::numeric_limits<float>::max)()) ||
            !std::isfinite(eff_scale_f32)) {
            err = label + ": effective LoRA scale (alpha / r) * scale overflows float32 on '" +
                  pp->canonical_base + "'";
            return false;
        }
        if (user_scale != 0.0f && eff_scale_f32 == 0.0f) {
            err = label + ": non-zero effective LoRA scale (alpha / r) * scale underflows float32 to zero on '" +
                  pp->canonical_base + "'";
            return false;
        }
    }

    struct TensorByteSpan {
        uint64_t begin = 0;
        uint64_t end = 0;
        const std::string* raw_name = nullptr;
    };
    std::vector<TensorByteSpan> spans;
    spans.reserve(ordered.size() * 2u);
    for (const PendingPair* pp : ordered) {
        spans.push_back(TensorByteSpan{pp->a.offset, pp->a.offset + pp->a.byte_size, &pp->a.raw_name});
        spans.push_back(TensorByteSpan{pp->b.offset, pp->b.offset + pp->b.byte_size, &pp->b.raw_name});
    }
    std::sort(spans.begin(), spans.end(), [](const TensorByteSpan& lhs, const TensorByteSpan& rhs) {
        if (lhs.begin != rhs.begin) return lhs.begin < rhs.begin;
        return lhs.end < rhs.end;
    });
    for (std::size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].begin < spans[i - 1].end) {
            err = label + ": overlapping tensor payload ranges between '" + *spans[i - 1].raw_name +
                  "' and '" + *spans[i].raw_name + "'";
            return false;
        }
    }

    uint64_t digest = 14695981039346656037ULL;
    digest = fnv1a64(digest, &out.alpha, sizeof(out.alpha));
    digest = fnv1a64(digest, &out.user_scale, sizeof(out.user_scale));

    out.pairs.reserve(ordered.size());
    for (const PendingPair* pp : ordered) {
        LoraPairData pair;
        pair.base_name = pp->canonical_base;
        pair.layer = pp->target_shape.layer;
        pair.target = pp->target_shape.target;
        pair.n_in = static_cast<int32_t>(pp->target_shape.n_in);
        pair.n_out = static_cast<int32_t>(pp->target_shape.n_out);
        pair.rank = static_cast<int32_t>(pp->a.dims[1]);
        if (pp->a.n_dims == 3) pair.n_experts = schema.n_experts;
        const auto override_it = overrides.find(pair.base_name);
        if (override_it != overrides.end()) {
            pair.alpha_override = override_it->second;
            digest = fnv1a64(digest, &pair.alpha_override, sizeof(pair.alpha_override));
        }
        pair.a_type = pp->a.dtype;
        pair.b_type = pp->b.dtype;
        pair.a_bytes.resize(static_cast<std::size_t>(pp->a.byte_size));
        pair.b_bytes.resize(static_cast<std::size_t>(pp->b.byte_size));

        if (!r.seek(data_offset + pp->a.offset) || !r.read_bytes(pair.a_bytes.data(), pair.a_bytes.size())) {
            err = label + ": failed reading payload of tensor '" + pp->a.raw_name + "'";
            return false;
        }
        if (!verify_payload_finite(pair.a_bytes, pair.a_type, label, pp->a.raw_name, err)) {
            return false;
        }
        if (!r.seek(data_offset + pp->b.offset) || !r.read_bytes(pair.b_bytes.data(), pair.b_bytes.size())) {
            err = label + ": failed reading payload of tensor '" + pp->b.raw_name + "'";
            return false;
        }
        if (!verify_payload_finite(pair.b_bytes, pair.b_type, label, pp->b.raw_name, err)) {
            return false;
        }

        out.max_rank = (std::max)(out.max_rank, pair.rank);
        const uint8_t tgt_u8 = static_cast<uint8_t>(pair.target);
        const uint32_t a_dt = static_cast<uint32_t>(pair.a_type);
        const uint32_t b_dt = static_cast<uint32_t>(pair.b_type);
        digest = fnv1a64(digest, &pair.layer, sizeof(pair.layer));
        digest = fnv1a64(digest, &tgt_u8, sizeof(tgt_u8));
        digest = fnv1a64(digest, &pair.rank, sizeof(pair.rank));
        digest = fnv1a64(digest, &a_dt, sizeof(a_dt));
        digest = fnv1a64(digest, pair.a_bytes.data(), pair.a_bytes.size());
        digest = fnv1a64(digest, &b_dt, sizeof(b_dt));
        digest = fnv1a64(digest, pair.b_bytes.data(), pair.b_bytes.size());

        out.pairs.push_back(std::move(pair));
    }

    out.digest = digest;
    return true;
}

} // namespace lora_detail

inline bool load_lora_gguf_memory(const void* data,
                                  std::size_t size,
                                  const std::string& label,
                                  float user_scale,
                                  const LoraModelSchema& schema,
                                  LoraAdapterData& out,
                                  std::string& err) {
    if (data == nullptr && size != 0u) {
        err = label + ": null memory buffer";
        return false;
    }
    lora_detail::MemoryLoraByteReader reader(data, size);
    return lora_detail::load_lora_gguf_reader(reader, label, user_scale, schema, out, err);
}

inline bool load_lora_gguf_file(const std::string& path,
                                float user_scale,
                                const LoraModelSchema& schema,
                                LoraAdapterData& out,
                                std::string& err) {
    if (path.empty()) {
        err = "empty --lora file path";
        return false;
    }
    lora_detail::FileLoraByteReader reader(path);
    if (!reader.ok()) {
        err = "cannot open LoRA GGUF file: " + path;
        return false;
    }
    return lora_detail::load_lora_gguf_reader(reader, path, user_scale, schema, out, err);
}

inline bool load_lora_gguf(const std::string& path,
                           const LoraModelSchema& schema,
                           float user_scale,
                           LoraAdapterData& out,
                           std::string& err) {
    return load_lora_gguf_file(path, user_scale, schema, out, err);
}

// Schema builder for Muse-Glimmer-1.5-30B (52 dense blocks + output.weight / tied lm_head).
inline LoraModelSchema make_glimmer_lora_schema(int32_t n_layers = 52,
                                                int64_t n_embd = 6656,
                                                int64_t n_ff = 19968,
                                                int64_t n_head = 32,
                                                int64_t n_kv = 2,
                                                int64_t head_dim = 128,
                                                int64_t vocab_size = 202048) {
    LoraModelSchema s;
    s.n_layers = n_layers;
    s.n_mtp_layers = 0;
    s.accepted_architectures = {"muse-glimmer", "glimmer"};
    const int64_t q_dim = n_head * head_dim;
    const int64_t kv_dim = n_kv * head_dim;
    for (int32_t l = 0; l < n_layers; ++l) {
        s.add_layer_target(l, "attn_q.weight", LoraTarget::AttnQ, n_embd, q_dim);
        s.add_layer_target(l, "attn_k.weight", LoraTarget::AttnK, n_embd, kv_dim);
        s.add_layer_target(l, "attn_v.weight", LoraTarget::AttnV, n_embd, kv_dim);
        s.add_layer_target(l, "attn_gate.weight", LoraTarget::AttnGate, n_embd, q_dim);
        s.add_layer_target(l, "attn_output.weight", LoraTarget::AttnOutput, q_dim, n_embd);
        s.add_layer_target(l, "ffn_gate.weight", LoraTarget::FfnGate, n_embd, n_ff);
        s.add_layer_target(l, "ffn_up.weight", LoraTarget::FfnUp, n_embd, n_ff);
        s.add_layer_target(l, "ffn_down.weight", LoraTarget::FfnDown, n_ff, n_embd);
    }
    s.add_target("output.weight", -1, LoraTarget::LmHead, n_embd, vocab_size);
    return s;
}

// Permute AttnQ and AttnK LoRA B output rows from GGUF interleaved RoPE order
// into the split-half RoPE layout expected by the SM86 Muse-Glimmer runner:
//   dst_row[i] = src_row[(i / head_dim) * head_dim + (i % (head_dim / 2)) * 2 + (i % head_dim) / (head_dim / 2)]
inline bool permute_glimmer_sm86_rope_lora_b(LoraAdapterData& adapter,
                                             int32_t head_dim = 128) {
    if (head_dim <= 0 || (head_dim % 2) != 0) return false;
    const int32_t half_dim = head_dim / 2;
    for (LoraPairData& pair : adapter.pairs) {
        if (pair.target != LoraTarget::AttnQ && pair.target != LoraTarget::AttnK) continue;
        if (pair.n_out <= 0 || (pair.n_out % head_dim) != 0 || pair.rank <= 0) return false;
        const std::size_t elem_bytes = lora_dtype_bytes(pair.b_type);
        const std::size_t row_bytes = static_cast<std::size_t>(pair.rank) * elem_bytes;
        if (row_bytes == 0u || pair.b_bytes.size() != static_cast<std::size_t>(pair.n_out) * row_bytes) {
            return false;
        }
        std::vector<uint8_t> permuted(pair.b_bytes.size());
        for (int32_t dst_r = 0; dst_r < pair.n_out; ++dst_r) {
            const int32_t src_r =
                (dst_r / head_dim) * head_dim + (dst_r % half_dim) * 2 + (dst_r % head_dim) / half_dim;
            std::memcpy(permuted.data() + static_cast<std::size_t>(dst_r) * row_bytes,
                        pair.b_bytes.data() + static_cast<std::size_t>(src_r) * row_bytes,
                        row_bytes);
        }
        pair.b_bytes = std::move(permuted);
    }
    return true;
}

// Schema builder for Hy4.1-Flash (42 trunk blocks + MTP block rejected, all 2D linear projections).
inline LoraModelSchema make_hy41_lora_schema(int32_t trunk_blocks = 42,
                                             int32_t n_mtp_blocks = 1,
                                             int64_t hidden_dim = 3072,
                                             int64_t hc_mult = 4,
                                             int64_t vocab_size = 120832,
                                             int64_t dense_ff = 13824,
                                             int64_t n_experts = 512,
                                             int64_t expert_dim = 1536,
                                             int64_t expert_ff = 1536,
                                             int64_t n_shared_experts = 1,
                                             int64_t q_lora_rank = 1024,
                                             int64_t kv_a_width = 576,
                                             int64_t qk_head_dim = 256,
                                             int64_t v_head_dim = 256,
                                             int64_t idx_heads = 16,
                                             int64_t idx_key_dim = 128,
                                             int64_t engram_heads = 16,
                                             int64_t engram_head_dim = 96,
                                             int32_t dense_blocks = 1,
                                             const std::vector<int32_t>* layer_heads = nullptr,
                                             const std::vector<uint8_t>* layer_has_indexer = nullptr,
                                             const std::vector<uint8_t>* layer_has_engram = nullptr) {
    LoraModelSchema s;
    s.n_layers = trunk_blocks;
    s.n_mtp_layers = n_mtp_blocks;
    s.accepted_architectures = {"hy_v4_flash", "hy41", "hy_v4_1_flash", "hy4flash", "hy4-flash"};

    const int64_t hc_width = hidden_dim * hc_mult;
    s.add_target("output.weight", -1, LoraTarget::LmHead, hidden_dim, vocab_size);
    s.add_target("output_hc_fn.weight", -1, LoraTarget::OutputHcFn, hc_width, hc_mult);

    for (int32_t b = 0; b < trunk_blocks; ++b) {
        const std::size_t bi = static_cast<std::size_t>(b);
        const bool sparse = (layer_has_indexer != nullptr && bi < layer_has_indexer->size())
                                ? ((*layer_has_indexer)[bi] != 0u)
                                : ((b == 0) || ((b % 4) == 1));
        const int64_t heads = (layer_heads != nullptr && bi < layer_heads->size())
                                  ? static_cast<int64_t>((*layer_heads)[bi])
                                  : (sparse ? 32 : 64);
        const bool lookup = (layer_has_engram != nullptr && bi < layer_has_engram->size())
                                ? ((*layer_has_engram)[bi] != 0u)
                                : ((b < 32) && ((b % 10) == 1));

        s.add_layer_target(b, "hc_attn_fn.weight", LoraTarget::HcAttnFn, hc_width, 2 * hc_mult);
        s.add_layer_target(b, "hc_ffn_fn.weight", LoraTarget::HcFfnFn, hc_width, 2 * hc_mult);

        s.add_layer_target(b, "attn_q_a.weight", LoraTarget::AttnQA, hidden_dim, q_lora_rank);
        s.add_layer_target(b, "attn_q_b.weight", LoraTarget::AttnQB, q_lora_rank, qk_head_dim * heads);
        s.add_layer_target(b, "attn_kv_a_mqa.weight", LoraTarget::AttnKvAMqa, hidden_dim, kv_a_width);
        s.add_layer_target(b, "attn_gate.weight", LoraTarget::AttnGate, hidden_dim, v_head_dim * heads);
        s.add_layer_target(b, "attn_output.weight", LoraTarget::AttnOutput, v_head_dim * heads, hidden_dim);

        if (sparse) {
            s.add_layer_target(b, "indexer.attn_k.weight", LoraTarget::IndexerAttnK, hidden_dim, idx_key_dim);
            s.add_layer_target(b, "indexer.attn_q_b.weight", LoraTarget::IndexerAttnQB,
                               q_lora_rank, idx_heads * idx_key_dim);
            s.add_layer_target(b, "indexer.proj.weight", LoraTarget::IndexerProj, hidden_dim, idx_heads);
            s.add_layer_target(b, "indexer_compressor_gate.weight", LoraTarget::IndexerCompGate,
                               idx_key_dim, idx_key_dim);
            s.add_layer_target(b, "indexer_compressor_value.weight", LoraTarget::IndexerCompVal,
                               idx_key_dim, idx_key_dim);
        }
        if (lookup) {
            s.add_layer_target(b, "engram_kv.weight", LoraTarget::EngramKV,
                               engram_heads * engram_head_dim, (hc_mult + 1) * hidden_dim);
        }
        if (b < dense_blocks) {
            s.add_layer_target(b, "ffn_gate.weight", LoraTarget::FfnGate, hidden_dim, dense_ff);
            s.add_layer_target(b, "ffn_up.weight", LoraTarget::FfnUp, hidden_dim, dense_ff);
            s.add_layer_target(b, "ffn_down.weight", LoraTarget::FfnDown, dense_ff, hidden_dim);
        } else {
            const int64_t sh_ff = expert_ff * n_shared_experts;
            s.add_layer_target(b, "ffn_gate_inp.weight", LoraTarget::MoeRouter, hidden_dim, n_experts);
            s.add_layer_target(b, "ffn_routed_down.weight", LoraTarget::FfnRoutedDown, hidden_dim, expert_dim);
            s.add_layer_target(b, "ffn_routed_up.weight", LoraTarget::FfnRoutedUp, expert_dim, hidden_dim);
            s.add_layer_target(b, "ffn_gate_shexp.weight", LoraTarget::SharedGate, hidden_dim, sh_ff);
            s.add_layer_target(b, "ffn_up_shexp.weight", LoraTarget::SharedUp, hidden_dim, sh_ff);
            s.add_layer_target(b, "ffn_down_shexp.weight", LoraTarget::SharedDown, sh_ff, hidden_dim);
        }
    }
    return s;
}

// Tensor-parallel slicing description for one (layer, target) projection on a rank.
struct LoraTpSlice {
    enum class Mode : uint8_t {
        Keep = 0,     // replicated projection (keep full A and B)
        Drop = 1,     // not owned by this rank/stage (drop pair)
        SliceIn = 2,  // row-parallel projection (shard A columns [offset, offset + length), keep full B)
        SliceOut = 3, // column-parallel projection (keep full A, shard B rows [offset, offset + length))
    };
    Mode mode = Mode::Keep;
    int32_t offset = 0;
    int32_t length = 0;
};

inline bool slice_lora_pair_for_tp(const LoraPairData& src,
                                   const LoraTpSlice& sl,
                                   LoraPairData& dst,
                                   std::string& err) {
    if (sl.mode == LoraTpSlice::Mode::Keep) {
        dst = src;
        return true;
    }
    if (sl.mode == LoraTpSlice::Mode::Drop) {
        dst = LoraPairData{};
        return true;
    }
    const int32_t count = (std::max)(1, src.n_experts);
    if (sl.mode == LoraTpSlice::Mode::SliceIn) {
        if (sl.offset < 0 || sl.length <= 0 || sl.offset + sl.length > src.n_in) {
            err = "LoRA TP SliceIn out of bounds for '" + src.base_name + "'";
            return false;
        }
        const std::size_t elem = lora_dtype_bytes(src.a_type);
        const std::size_t want_src =
            static_cast<std::size_t>(count) * static_cast<std::size_t>(src.rank) *
            static_cast<std::size_t>(src.n_in) * elem;
        if (elem == 0u || src.a_bytes.size() != want_src) {
            err = "LoRA TP SliceIn payload size mismatch for '" + src.base_name + "'";
            return false;
        }
        dst = src;
        dst.n_in = sl.length;
        dst.a_bytes.resize(static_cast<std::size_t>(count) * static_cast<std::size_t>(src.rank) *
                           static_cast<std::size_t>(sl.length) * elem);
        const std::size_t copy_bytes = static_cast<std::size_t>(sl.length) * elem;
        for (int32_t e = 0; e < count; ++e) {
            for (int32_t k = 0; k < src.rank; ++k) {
                const std::size_t src_off =
                    ((static_cast<std::size_t>(e) * static_cast<std::size_t>(src.rank) + static_cast<std::size_t>(k)) *
                         static_cast<std::size_t>(src.n_in) +
                     static_cast<std::size_t>(sl.offset)) *
                    elem;
                const std::size_t dst_off =
                    (static_cast<std::size_t>(e) * static_cast<std::size_t>(src.rank) + static_cast<std::size_t>(k)) *
                    copy_bytes;
                std::memcpy(dst.a_bytes.data() + dst_off, src.a_bytes.data() + src_off, copy_bytes);
            }
        }
        return true;
    }
    if (sl.mode == LoraTpSlice::Mode::SliceOut) {
        if (sl.offset < 0 || sl.length <= 0 || sl.offset + sl.length > src.n_out) {
            err = "LoRA TP SliceOut out of bounds for '" + src.base_name + "'";
            return false;
        }
        const std::size_t elem = lora_dtype_bytes(src.b_type);
        const std::size_t row_bytes = static_cast<std::size_t>(src.rank) * elem;
        const std::size_t want_src =
            static_cast<std::size_t>(count) * static_cast<std::size_t>(src.n_out) * row_bytes;
        if (elem == 0u || src.b_bytes.size() != want_src) {
            err = "LoRA TP SliceOut payload size mismatch for '" + src.base_name + "'";
            return false;
        }
        dst = src;
        dst.n_out = sl.length;
        dst.b_bytes.resize(static_cast<std::size_t>(count) * static_cast<std::size_t>(sl.length) * row_bytes);
        const std::size_t slice_bytes = static_cast<std::size_t>(sl.length) * row_bytes;
        for (int32_t e = 0; e < count; ++e) {
            const std::size_t src_off =
                (static_cast<std::size_t>(e) * static_cast<std::size_t>(src.n_out) +
                 static_cast<std::size_t>(sl.offset)) *
                row_bytes;
            const std::size_t dst_off = static_cast<std::size_t>(e) * slice_bytes;
            std::memcpy(dst.b_bytes.data() + dst_off, src.b_bytes.data() + src_off, slice_bytes);
        }
        return true;
    }
    err = "unknown LoRA TP slice mode";
    return false;
}

template <typename SliceFn>
inline bool slice_lora_adapters_for_tp(const std::vector<LoraAdapterData>& full,
                                       SliceFn&& slice_fn,
                                       std::vector<LoraAdapterData>& out,
                                       std::string& err) {
    out.clear();
    out.reserve(full.size());
    for (const LoraAdapterData& src_ad : full) {
        LoraAdapterData dst_ad;
        dst_ad.path = src_ad.path;
        dst_ad.name = src_ad.name;
        dst_ad.architecture = src_ad.architecture;
        dst_ad.alpha = src_ad.alpha;
        dst_ad.user_scale = src_ad.user_scale;
        dst_ad.max_rank = src_ad.max_rank;
        dst_ad.digest = src_ad.digest;
        dst_ad.pairs.reserve(src_ad.pairs.size());
        for (const LoraPairData& pair : src_ad.pairs) {
            LoraTpSlice sl{};
            if (!slice_fn(pair, sl, err)) return false;
            if (sl.mode == LoraTpSlice::Mode::Drop) continue;
            LoraPairData sliced;
            if (!slice_lora_pair_for_tp(pair, sl, sliced, err)) return false;
            dst_ad.pairs.push_back(std::move(sliced));
        }
        out.push_back(std::move(dst_ad));
    }
    return true;
}

inline float lora_read_elem_f32(const uint8_t* base, std::size_t idx, LoraDType dt) noexcept {
    if (dt == LoraDType::F32) {
        float v = 0.0f;
        std::memcpy(&v, base + idx * 4u, 4u);
        return v;
    }
    uint16_t bits = 0;
    std::memcpy(&bits, base + idx * 2u, 2u);
    return dt == LoraDType::F16 ? lora_f16_to_f32(bits) : lora_bf16_to_f32(bits);
}

// Host FP32 LoRA application for CPU-lane MoE experts (100% identical math to GPU bank).
inline void lora_apply_pair_cpu_f32(const LoraPairData& pair,
                                    float eff_scale,
                                    int32_t expert_idx,
                                    const float* x,
                                    float* y) noexcept {
    if (eff_scale == 0.0f || pair.rank <= 0 || pair.rank > kMaxLoraRank) return;
    if (pair.n_experts > 0 && (expert_idx < 0 || expert_idx >= pair.n_experts)) return;
    const std::size_t e = pair.n_experts > 0 ? static_cast<std::size_t>(expert_idx) : 0u;
    const std::size_t a_stride =
        static_cast<std::size_t>(pair.rank) * static_cast<std::size_t>(pair.n_in) * lora_dtype_bytes(pair.a_type);
    const std::size_t b_stride =
        static_cast<std::size_t>(pair.n_out) * static_cast<std::size_t>(pair.rank) * lora_dtype_bytes(pair.b_type);
    const uint8_t* a_ptr = pair.a_bytes.data() + e * a_stride;
    const uint8_t* b_ptr = pair.b_bytes.data() + e * b_stride;
    float tmp[kMaxLoraRank];
    for (int32_t k = 0; k < pair.rank; ++k) {
        const std::size_t row_off = static_cast<std::size_t>(k) * static_cast<std::size_t>(pair.n_in);
        float acc = 0.0f;
        for (int32_t i = 0; i < pair.n_in; ++i) {
            acc = std::fma(x[i], lora_read_elem_f32(a_ptr, row_off + static_cast<std::size_t>(i), pair.a_type), acc);
        }
        tmp[k] = acc;
    }
    for (int32_t o = 0; o < pair.n_out; ++o) {
        const std::size_t row_off = static_cast<std::size_t>(o) * static_cast<std::size_t>(pair.rank);
        float acc = 0.0f;
        for (int32_t k = 0; k < pair.rank; ++k) {
            acc = std::fma(lora_read_elem_f32(b_ptr, row_off + static_cast<std::size_t>(k), pair.b_type), tmp[k], acc);
        }
        y[o] = std::fma(eff_scale, acc, y[o]);
    }
}

// Per-block layout entry for Mistral 5 NemoChonk Nano schema builder.
struct NemochonkLoraBlockDesc {
    bool is_dsa = false;       // true: DSA MQA mixer, false: GDP linear-attention mixer
    int8_t ffn_kind = 0;       // 0: None, 1: Dense FFN, 2: Latent Shortcut MoE
};

// Schema builder for Mistral 5 NemoChonk Nano (40 blocks: 32 GDP + 8 DSA, Dense + 3D Latent MoE + output head).
inline LoraModelSchema make_nemochonk_lora_schema(const std::vector<NemochonkLoraBlockDesc>& blocks,
                                                  int64_t dim = 3072,
                                                  int64_t hidden_dim = 12288,
                                                  int64_t vocab_size = 262144,
                                                  int64_t n_heads = 16,
                                                  int64_t n_kv_heads = 1,
                                                  int64_t head_dim = 256,
                                                  int64_t dsa_n_heads = 4,
                                                  int64_t dsa_head_dim = 128,
                                                  int64_t gdp_q_dim = 3072,
                                                  int64_t gdp_k_dim = 9216,
                                                  int64_t gdp_v_dim = 4608,
                                                  int64_t gdp_o_dim = 1536,
                                                  int64_t gdp_n_v_heads = 24,
                                                  int64_t gdp_num_hh = 3,
                                                  int64_t num_experts = 512,
                                                  int64_t expert_latent_dim = 768,
                                                  int64_t expert_hidden_dim = 4096) {
    LoraModelSchema s;
    s.n_layers = static_cast<int32_t>(blocks.size());
    s.n_mtp_layers = 0;
    s.n_experts = static_cast<int32_t>(num_experts);
    s.accepted_architectures = {"nemochonk", "nano", "nemochonk_nano", "mistral5_nano", "mistral_5_nano"};

    const int64_t dsa_q_dim = n_heads * head_dim;
    const int64_t dsa_kv_dim = n_kv_heads * head_dim;
    const int64_t dsa_idx_q_dim = dsa_n_heads * dsa_head_dim;
    const int64_t gdp_beta_dim = gdp_n_v_heads * gdp_num_hh;

    for (int32_t b = 0; b < s.n_layers; ++b) {
        const auto& blk = blocks[static_cast<std::size_t>(b)];
        if (blk.is_dsa) {
            s.add_layer_target(b, "attn_q.weight", LoraTarget::AttnQ, dim, dsa_q_dim);
            s.add_layer_target(b, "attn_k.weight", LoraTarget::AttnK, dim, dsa_kv_dim);
            s.add_layer_target(b, "attn_v.weight", LoraTarget::AttnV, dim, dsa_kv_dim);
            s.add_layer_target(b, "attn_output.weight", LoraTarget::AttnOutput, dsa_q_dim, dim);
            s.add_layer_target(b, "indexer.attn_q_b.weight", LoraTarget::IndexerAttnQB, dim, dsa_idx_q_dim);
            s.add_layer_target(b, "indexer.attn_k.weight", LoraTarget::IndexerAttnK, dim, dsa_head_dim);
            s.add_layer_target(b, "indexer.proj.weight", LoraTarget::IndexerProj, dim, dsa_n_heads);
        } else {
            s.add_layer_target(b, "attn_q.weight", LoraTarget::AttnQ, dim, gdp_q_dim);
            s.add_layer_target(b, "attn_k.weight", LoraTarget::AttnK, dim, gdp_k_dim);
            s.add_layer_target(b, "attn_v.weight", LoraTarget::AttnV, dim, gdp_v_dim);
            s.add_layer_target(b, "attn_gate.weight", LoraTarget::GdnGate, dim, gdp_o_dim);
            s.add_layer_target(b, "ssm_alpha.weight", LoraTarget::GdnSsmAlpha, dim, gdp_n_v_heads);
            s.add_layer_target(b, "ssm_beta.weight", LoraTarget::GdnSsmBeta, dim, gdp_beta_dim);
            s.add_layer_target(b, "attn_output.weight", LoraTarget::AttnOutput, gdp_o_dim, dim);
        }
        if (blk.ffn_kind == 1) {
            s.add_layer_target(b, "ffn_up.weight", LoraTarget::FfnUp, dim, hidden_dim);
            s.add_layer_target(b, "ffn_down.weight", LoraTarget::FfnDown, hidden_dim, dim);
        } else if (blk.ffn_kind == 2) {
            s.add_layer_target(b, "ffn_gate_inp.weight", LoraTarget::MoeRouter, dim, num_experts);
            s.add_layer_target(b, "ffn_latent_down.weight", LoraTarget::FfnRoutedDown, dim, expert_latent_dim);
            s.add_layer_target(b, "ffn_latent_up.weight", LoraTarget::FfnRoutedUp, expert_latent_dim, dim);
            s.add_layer_target(b, "ffn_up_shexp.weight", LoraTarget::SharedUp, dim, expert_hidden_dim);
            s.add_layer_target(b, "ffn_down_shexp.weight", LoraTarget::SharedDown, expert_hidden_dim, dim);
            if (num_experts > 0) {
                s.add_layer_target(b, "ffn_up_exps.weight", LoraTarget::MoeUpExps, expert_latent_dim, expert_hidden_dim);
                s.add_layer_target(b, "ffn_down_exps.weight", LoraTarget::MoeDownExps, expert_hidden_dim, expert_latent_dim);
            }
        }
    }
    s.add_target("output.weight", -1, LoraTarget::LmHead, dim, vocab_size);
    return s;
}

// Per-layer feature mask for DeepSeek-V4.1-Flash schema builder.
struct Dsv41LoraLayerDesc {
    bool kv_src = false;
    bool has_comp_gate = false;
    bool ix_src = false;
    bool owns_k = false;
    bool has_engram = false;
    int32_t n_exp = 0;
};

// Schema builder for DeepSeek-V4.1-Flash (MLA + Indexer + HC + Engram + Shared/Routed 3D MoE + Head).
inline LoraModelSchema make_dsv41_lora_schema(const std::vector<Dsv41LoraLayerDesc>& layers,
                                              int64_t dim,
                                              int64_t vocab_size,
                                              int64_t heads,
                                              int64_t hd,
                                              int64_t q_lora,
                                              int64_t o_lora,
                                              int64_t o_groups,
                                              int64_t ff,
                                              int64_t hc,
                                              int64_t ix_heads,
                                              int64_t ix_hd,
                                              int64_t n_exp_default,
                                              int64_t eg_in_dim = 0,
                                              int32_t n_mtp_layers = 0) {
    LoraModelSchema s;
    s.n_layers = static_cast<int32_t>(layers.size());
    s.n_mtp_layers = n_mtp_layers;
    s.n_experts = static_cast<int32_t>(n_exp_default);
    s.accepted_architectures = {"deepseek41", "deepseek_v41", "dsv41", "deepseek-v4.1-flash", "deepseek41_flash"};

    const int64_t q_dim = heads * hd;
    const int64_t oa_dim = o_groups * o_lora;
    const int64_t hc_in = hc * dim;
    const int64_t hc_out = (2 + hc) * hc;

    for (int32_t il = 0; il < s.n_layers; ++il) {
        const auto& ld = layers[static_cast<std::size_t>(il)];
        s.add_layer_target(il, "attn_q_a.weight", LoraTarget::AttnQA, dim, q_lora);
        s.add_layer_target(il, "attn_q_b.weight", LoraTarget::AttnQB, q_lora, q_dim);
        s.add_layer_target(il, "attn_kv.weight", LoraTarget::AttnKv, dim, hd);
        if (ld.kv_src) {
            s.add_layer_target(il, "attn_compressor_kv.weight", LoraTarget::AttnCompKv, dim, hd);
            if (ld.has_comp_gate) {
                s.add_layer_target(il, "attn_compressor_gate.weight", LoraTarget::AttnCompGate, dim, hd);
            }
        }
        s.add_layer_target(il, "attn_output_a.weight", LoraTarget::AttnOutA, q_dim, oa_dim);
        s.add_layer_target(il, "attn_output_b.weight", LoraTarget::AttnOutB, oa_dim, dim);
        if (ld.ix_src) {
            s.add_layer_target(il, "indexer.attn_q_b.weight", LoraTarget::IndexerAttnQB, q_lora, ix_heads * ix_hd);
            s.add_layer_target(il, "indexer.proj.weight", LoraTarget::IndexerProj, dim, ix_heads);
            if (ld.owns_k) {
                s.add_layer_target(il, "indexer.attn_k.weight", LoraTarget::IndexerAttnK, hd, ix_hd);
            }
        }
        if (hc > 0) {
            s.add_layer_target(il, "hc_attn_fn.weight", LoraTarget::HcAttnFn, hc_in, hc_out);
            s.add_layer_target(il, "hc_ffn_fn.weight", LoraTarget::HcFfnFn, hc_in, hc_out);
        }
        if (ld.has_engram && eg_in_dim > 0) {
            s.add_layer_target(il, "engram_kv.weight", LoraTarget::EngramKV, eg_in_dim, (hc + 1) * dim);
        }
        const int64_t n_exp = ld.n_exp > 0 ? static_cast<int64_t>(ld.n_exp) : n_exp_default;
        s.add_layer_target(il, "ffn_gate_inp.weight", LoraTarget::MoeRouter, dim, n_exp);
        s.add_layer_target(il, "ffn_gate_shexp.weight", LoraTarget::SharedGate, dim, ff);
        s.add_layer_target(il, "ffn_up_shexp.weight", LoraTarget::SharedUp, dim, ff);
        s.add_layer_target(il, "ffn_down_shexp.weight", LoraTarget::SharedDown, ff, dim);
        if (n_exp > 0) {
            s.add_layer_target(il, "ffn_gate_exps.weight", LoraTarget::MoeGateExps, dim, ff);
            s.add_layer_target(il, "ffn_up_exps.weight", LoraTarget::MoeUpExps, dim, ff);
            s.add_layer_target(il, "ffn_down_exps.weight", LoraTarget::MoeDownExps, ff, dim);
        }
    }
    s.add_target("output.weight", -1, LoraTarget::LmHead, dim, vocab_size);
    return s;
}

} // namespace tundra::core
