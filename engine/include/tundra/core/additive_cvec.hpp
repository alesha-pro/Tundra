// SPDX-License-Identifier: MIT
#pragma once

// Shared strictly-additive control vector loader (`tundra.controlvector.add`)
// and conditional reasoning gate FSM (`to=self`, `<think>`, `<|content_thinking|>`,
// `[THINK]`) with optional hardened deadline exit.
//
// Pure C++20 host header: zero GPU runtime dependencies, MSVC compatible.

#include "tundra/core/cvec_schema.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tundra::core {

enum class CvecFileKind : int {
    None = 0,
    LegacyProjectionGguf = 1,
    LegacyNcv1 = 2,
    AdditiveGguf = 3,
};

enum class CvecGateMode : int {
    Think = 0,
    Always = 1,
};

enum class CvecScope : int {
    Unspecified = 0,
    Layer = 1,
    Visit = 2,
    Block = 3,
};

enum class ReasoningDialect : int {
    MuseAtem = 0,
    QwenThink = 1,
    InklingChannel = 2,
    MistralThink = 3,
};

enum class GateTransition : int {
    None = 0,
    Activated = 1,
    Deactivated = 2,
};

enum class CvecGgufKind : int {
    Invalid = 0,
    LegacyProjection = 1,
    Additive = 2,
};

inline constexpr float kDefaultAdditiveCvecScale = 2.5f;
inline constexpr int32_t kDefaultAdditiveCvecStart = 1024;
inline constexpr int32_t kDefaultAdditiveCvecDeadline = 0;
inline constexpr float kDefaultCvecScale = kDefaultAdditiveCvecScale;
inline constexpr int32_t kDefaultCvecStart = kDefaultAdditiveCvecStart;

// Muse-Glimmer ATEM protocol token IDs (verified against Muse-Glimmer-1.5-30B GGUF).
inline constexpr int32_t kMuseBosId = 200000;
inline constexpr int32_t kMuseEndOfTextId = 200001;
inline constexpr int32_t kMuseEomId = 200007;
inline constexpr int32_t kMuseEotId = 200008;
inline constexpr int32_t kMuseStartId = 200022;
inline constexpr int32_t kMuseMessageId = 200023;
inline constexpr int32_t kMuseAssistantId = 140680;
inline constexpr int32_t kMuseSpaceToId = 328;
inline constexpr int32_t kMuseToId = 661;
inline constexpr int32_t kMuseEqSelfId = 19669;
inline constexpr int32_t kMuseEqUserId = 76976;

// Qwen4 / Qwen3.8-Flash-Next reasoning token IDs.
inline constexpr int32_t kQwenThinkOpenId = 248068;
inline constexpr int32_t kQwenThinkCloseId = 248069;

// Inkling-2-Mini reasoning channel token IDs.
inline constexpr int32_t kInkMessageModelId = 200001;
inline constexpr int32_t kInkContentTextId = 200004;
inline constexpr int32_t kInkEndSamplingId = 200006;
inline constexpr int32_t kInkContentThinkId = 200008;
inline constexpr int32_t kInkEndMessageId = 200010;
inline constexpr int32_t kInkContentToolJsonId = 200049;
inline constexpr int32_t kInkContentToolTextId = 200057;

// Mistral-5-Nano Tekken reasoning token IDs.
inline constexpr int32_t kMistralThinkOpenId = 34;
inline constexpr int32_t kMistralThinkCloseId = 35;

inline const char* cvec_gate_name(CvecGateMode mode) noexcept {
    return mode == CvecGateMode::Always ? "always" : "think";
}

inline const char* cvec_scope_name(CvecScope scope) noexcept {
    switch (scope) {
        case CvecScope::Layer: return "layer";
        case CvecScope::Visit: return "visit";
        case CvecScope::Block: return "block";
        case CvecScope::Unspecified:
        default: return "auto";
    }
}

inline bool parse_cvec_scope(std::string_view text, CvecScope& out) noexcept {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.remove_suffix(1);
    std::string low;
    low.reserve(text.size());
    for (char c : text) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (low == "layer") {
        out = CvecScope::Layer;
        return true;
    }
    if (low == "visit") {
        out = CvecScope::Visit;
        return true;
    }
    if (low == "block") {
        out = CvecScope::Block;
        return true;
    }
    return false;
}

inline bool parse_cvec_gate(std::string_view text, CvecGateMode& out) noexcept {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.remove_suffix(1);
    std::string low;
    low.reserve(text.size());
    for (char c : text) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (low == "think" || low == "to=self" || low == "self" ||
        low == "content_thinking" || low == "<|content_thinking|>" ||
        low == "<think>" || low == "[think]") {
        out = CvecGateMode::Think;
        return true;
    }
    if (low == "always") {
        out = CvecGateMode::Always;
        return true;
    }
    return false;
}

inline bool parse_cvec_nonneg_int(std::string_view text, int32_t& out) noexcept {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.remove_suffix(1);
    if (text.empty()) return false;
    std::string s(text);
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    if (v < 0 || v > static_cast<long long>((std::numeric_limits<int32_t>::max)())) return false;
    out = static_cast<int32_t>(v);
    return true;
}

inline bool parse_cvec_finite_float(std::string_view text, float& out) noexcept {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.remove_suffix(1);
    if (text.empty()) return false;
    std::string s(text);
    char* end = nullptr;
    errno = 0;
    const double d = std::strtod(s.c_str(), &end);
    if (errno != 0 || end != s.c_str() + s.size() || !std::isfinite(d)) return false;
    if (std::fabs(d) > static_cast<double>((std::numeric_limits<float>::max)())) return false;
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

// IEEE-754 float32 <-> bfloat16 conversions (round-to-nearest-even).
inline float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline uint16_t f32_to_bf16(float value) noexcept {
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

inline uint64_t fnv1a_update(uint64_t h, const void* data, std::size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

struct AdditiveCvecData {
    std::string path;
    std::string architecture;
    std::string model_hint;
    std::string mode = "add";
    CvecScope scope = CvecScope::Unspecified;
    std::string scope_name;
    std::string layers_hint;
    std::string hc_mode;
    std::string gate_hint;
    std::string vector_name;
    std::string sign_convention;
    int32_t declared_layer_count = 0;
    int32_t model_layers = 0;
    int32_t n_embd = 0;

    float baked_scale = 1.0f;
    float default_scale = kDefaultAdditiveCvecScale;
    bool has_metadata_scale = false;
    int32_t default_t_start = kDefaultAdditiveCvecStart;
    bool has_metadata_t_start = false;
    int32_t default_t_ramp = 0;
    bool has_metadata_t_ramp = false;
    int32_t default_deadline = kDefaultAdditiveCvecDeadline;
    int32_t eom_token_id = -1;
    int32_t think_open_id = -1;
    int32_t think_close_id = -1;

    int32_t raw_layer_count = 0;
    int32_t raw_min_layer = -1;
    int32_t raw_max_layer = -1;
    int32_t active_layers = 0;
    int32_t min_layer = -1;
    int32_t max_layer = -1;
    uint64_t digest = 0;

    // Dense [model_layers * n_embd] arrays (zero-filled for inactive layers).
    std::vector<float> direction_f32;
    std::vector<uint16_t> direction_bf16;
    std::vector<uint8_t> has_layer;

    bool loaded() const noexcept { return active_layers > 0 && n_embd > 0 && model_layers > 0; }

    bool layer_active(int32_t layer) const noexcept {
        return layer >= 0 && layer < static_cast<int32_t>(has_layer.size()) &&
               has_layer[static_cast<std::size_t>(layer)] != 0;
    }

    const float* layer_ptr(int32_t layer) const noexcept {
        return direction_f32.data() + static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_embd);
    }

    float resolved_default_scale() const noexcept { return default_scale; }
    int32_t resolved_default_start() const noexcept { return default_t_start; }
    int32_t resolved_default_ramp() const noexcept { return default_t_ramp; }
    int32_t resolved_default_deadline() const noexcept { return default_deadline; }
    CvecGateMode resolved_default_gate() const noexcept {
        CvecGateMode gm = CvecGateMode::Think;
        if (!gate_hint.empty()) parse_cvec_gate(gate_hint, gm);
        return gm;
    }

    float resolve_scale(float cli_scale, bool scale_explicit) const noexcept {
        return scale_explicit ? cli_scale : default_scale;
    }

    int32_t resolve_t_start(int32_t cli_start, bool start_explicit) const noexcept {
        return start_explicit ? cli_start : default_t_start;
    }

    int32_t resolve_deadline(int32_t cli_deadline, bool deadline_explicit) const noexcept {
        return deadline_explicit ? cli_deadline : default_deadline;
    }

    bool compute_effective_alpha(float target_scale, bool scale_explicit, float& alpha_out, std::string& err) const {
        if (!scale_explicit) {
            alpha_out = 1.0f;
            return true;
        }
        if (!std::isfinite(target_scale)) {
            err = "non-finite --cvec-scale";
            return false;
        }
        if (target_scale == 0.0f) {
            alpha_out = 0.0f;
            return true;
        }
        if (!(baked_scale > 0.0f) || !std::isfinite(baked_scale)) {
            err = path + ": invalid baked tundra.cvec.scale";
            return false;
        }
        if (target_scale == baked_scale) {
            alpha_out = 1.0f;
            return true;
        }
        const double ratio = static_cast<double>(target_scale) / static_cast<double>(baked_scale);
        if (!std::isfinite(ratio) ||
            std::fabs(ratio) > static_cast<double>((std::numeric_limits<float>::max)())) {
            err = path + ": --cvec-scale / tundra.cvec.scale ratio overflows float32";
            return false;
        }
        const float f = static_cast<float>(ratio);
        if (!std::isfinite(f)) {
            err = path + ": non-finite effective cvec alpha";
            return false;
        }
        alpha_out = f;
        return true;
    }

    float effective_alpha(float target_scale) const noexcept {
        if (target_scale == 0.0f) return 0.0f;
        if (!(baked_scale > 0.0f) || !std::isfinite(baked_scale)) return target_scale;
        if (target_scale == baked_scale) return 1.0f;
        return static_cast<float>(static_cast<double>(target_scale) / static_cast<double>(baked_scale));
    }
};

namespace detail {

inline constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF"
inline constexpr uint32_t kTensorTypeF32 = 0u;
inline constexpr uint32_t kTensorTypeBF16 = 30u;

class GgufStreamReader {
public:
    explicit GgufStreamReader(const std::string& path)
        : f_(path, std::ios::binary) {
        if (!f_.is_open()) return;
        f_.seekg(0, std::ios::end);
        const std::streampos end_pos = f_.tellg();
        if (end_pos >= 0) file_size_ = static_cast<uint64_t>(end_pos);
        f_.seekg(0, std::ios::beg);
    }

    bool ok() const noexcept { return f_.is_open() && file_size_ > 0; }
    uint64_t file_size() const noexcept { return file_size_; }

    uint64_t tell() {
        const std::streampos pos = f_.tellg();
        return pos >= 0 ? static_cast<uint64_t>(pos) : file_size_;
    }

    bool seek(uint64_t pos) {
        if (pos > file_size_) return false;
        f_.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
        return bool(f_);
    }

    bool read_bytes(void* dst, std::size_t n) {
        if (n == 0) return true;
        const uint64_t cur = tell();
        if (cur > file_size_ || static_cast<uint64_t>(n) > file_size_ - cur) return false;
        return bool(f_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n)));
    }

    template <typename T>
    bool read_pod(T& out) {
        return read_bytes(&out, sizeof(T));
    }

    bool read_string(std::string& out, uint64_t max_len = 65536ULL) {
        uint64_t len = 0;
        if (!read_pod(len) || len > max_len) return false;
        out.assign(static_cast<std::size_t>(len), '\0');
        return len == 0 || read_bytes(out.data(), static_cast<std::size_t>(len));
    }

    bool skip_value(uint32_t vtype, int depth = 0) {
        if (depth > 8) return false;
        switch (vtype) {
            case 0: case 1: case 7: { uint8_t v = 0; return read_pod(v); }
            case 2: case 3: { uint16_t v = 0; return read_pod(v); }
            case 4: case 5: case 6: { uint32_t v = 0; return read_pod(v); }
            case 10: case 11: case 12: { uint64_t v = 0; return read_pod(v); }
            case 8: { std::string s; return read_string(s, 16ULL * 1024ULL * 1024ULL); }
            case 9: {
                uint32_t elem_type = 0;
                uint64_t count = 0;
                if (!read_pod(elem_type) || !read_pod(count) || count > 4ULL * 1024ULL * 1024ULL) return false;
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_value(elem_type, depth + 1)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    }

private:
    std::ifstream f_;
    uint64_t file_size_ = 0;
};

} // namespace detail

inline bool detect_cvec_file_kind(const std::string& path, CvecFileKind& out_kind, std::string& err) {
    out_kind = CvecFileKind::None;
    detail::GgufStreamReader r(path);
    if (!r.ok()) {
        err = "cannot open control vector file: " + path;
        return false;
    }
    if (r.file_size() < 4) {
        err = path + ": truncated control vector file";
        return false;
    }
    char magic[4] = {};
    if (!r.read_bytes(magic, 4)) {
        err = path + ": failed reading control vector header";
        return false;
    }
    if (std::memcmp(magic, "NCV1", 4) == 0) {
        out_kind = CvecFileKind::LegacyNcv1;
        return true;
    }
    uint32_t magic_u32 = 0;
    std::memcpy(&magic_u32, magic, 4);
    if (magic_u32 != detail::kGgufMagic) {
        err = path + ": unrecognized control vector format (expected GGUF or NCV1)";
        return false;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_pod(version) || (version != 2u && version != 3u) ||
        !r.read_pod(n_tensors) || !r.read_pod(n_kv) || n_kv > 65536ULL) {
        err = path + ": invalid GGUF header";
        return false;
    }
    std::string arch;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_string(key, 4096ULL) || !r.read_pod(vtype)) {
            err = path + ": truncated GGUF metadata";
            return false;
        }
        if (key == "general.architecture") {
            if (vtype != 8u || !r.read_string(arch, 256ULL)) {
                err = path + ": general.architecture must be a string";
                return false;
            }
            break;
        }
        if (!r.skip_value(vtype)) {
            err = path + ": unsupported GGUF metadata type";
            return false;
        }
    }
    if (arch == "tundra.controlvector.add") {
        out_kind = CvecFileKind::AdditiveGguf;
        return true;
    }
    if (arch == "controlvector") {
        out_kind = CvecFileKind::LegacyProjectionGguf;
        return true;
    }
    err = path + ": unsupported general.architecture '" + arch +
          "' (expected 'tundra.controlvector.add' or 'controlvector')";
    return false;
}

inline CvecGgufKind peek_cvec_gguf_kind(const std::string& path, std::string& arch_out, std::string& err) {
    arch_out.clear();
    CvecFileKind kind = CvecFileKind::None;
    if (!detect_cvec_file_kind(path, kind, err)) return CvecGgufKind::Invalid;
    if (kind == CvecFileKind::AdditiveGguf) {
        arch_out = "tundra.controlvector.add";
        return CvecGgufKind::Additive;
    }
    if (kind == CvecFileKind::LegacyProjectionGguf) {
        arch_out = "controlvector";
        return CvecGgufKind::LegacyProjection;
    }
    err = path + ": expected GGUF control vector file";
    return CvecGgufKind::Invalid;
}

inline bool load_additive_cvec_gguf(const std::string& path,
                                    int32_t expected_n_embd,
                                    int32_t model_layers,
                                    int32_t layer_first,
                                    int32_t layer_last,
                                    AdditiveCvecData& out,
                                    std::string& err) {
    out = AdditiveCvecData{};
    out.path = path;
    if (expected_n_embd <= 0 || model_layers <= 0) {
        err = "invalid model geometry for additive control vector";
        return false;
    }
    const int32_t eff_first = layer_first < 0 ? 0 : layer_first;
    const int32_t eff_last = (layer_last < 0 || layer_last >= model_layers) ? (model_layers - 1) : layer_last;
    if (eff_first < 0 || eff_last < eff_first || eff_first >= model_layers) {
        err = "invalid --cvec-layers range " + std::to_string(layer_first) + ":" + std::to_string(layer_last) +
              " for model with " + std::to_string(model_layers) + " layers";
        return false;
    }

    detail::GgufStreamReader r(path);
    if (!r.ok()) {
        err = "cannot open additive control vector GGUF: " + path;
        return false;
    }
    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_pod(magic) || magic != detail::kGgufMagic ||
        !r.read_pod(version) || !r.read_pod(n_tensors) || !r.read_pod(n_kv)) {
        err = path + ": invalid GGUF v3 header";
        return false;
    }
    if (version != 3u) {
        err = path + ": unsupported additive control vector GGUF version " + std::to_string(version) +
              " (expected GGUF v3)";
        return false;
    }
    if (n_tensors == 0 || n_tensors > 65536ULL || n_kv > 65536ULL) {
        err = path + ": invalid GGUF tensor or metadata count";
        return false;
    }

    uint64_t alignment = 32ULL;
    float meta_scale = 0.0f;
    bool has_meta_scale = false;
    bool has_meta_mode = false;
    bool has_meta_layers = false;
    bool has_meta_gate = false;
    out.mode.clear();
    std::unordered_set<std::string> seen_keys;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_string(key, 4096ULL) || !r.read_pod(vtype)) {
            err = path + ": truncated GGUF metadata entry";
            return false;
        }
        if (!seen_keys.insert(key).second) {
            err = path + ": duplicate GGUF metadata key '" + key + "'";
            return false;
        }
        auto read_u32_like = [&](int32_t& dst) -> bool {
            if (vtype == 4u) {
                uint32_t v = 0;
                if (!r.read_pod(v) || v > static_cast<uint32_t>((std::numeric_limits<int32_t>::max)())) return false;
                dst = static_cast<int32_t>(v);
                return true;
            }
            if (vtype == 5u) {
                int32_t v = 0;
                if (!r.read_pod(v) || v < 0) return false;
                dst = v;
                return true;
            }
            if (vtype == 8u) {
                std::string s;
                if (!r.read_string(s, 128ULL) || !parse_cvec_nonneg_int(s, dst)) return false;
                return true;
            }
            if (vtype == 10u) {
                uint64_t v = 0;
                if (!r.read_pod(v) || v > static_cast<uint64_t>((std::numeric_limits<int32_t>::max)())) return false;
                dst = static_cast<int32_t>(v);
                return true;
            }
            if (vtype == 11u) {
                int64_t v = 0;
                if (!r.read_pod(v) || v < 0 || v > static_cast<int64_t>((std::numeric_limits<int32_t>::max)())) return false;
                dst = static_cast<int32_t>(v);
                return true;
            }
            return false;
        };

        if (key == "general.architecture") {
            if (vtype != 8u || !r.read_string(out.architecture, 256ULL)) {
                err = path + ": general.architecture must be a string";
                return false;
            }
        } else if (key == "controlvector.model_hint") {
            if (vtype != 8u || !r.read_string(out.model_hint, 256ULL)) {
                err = path + ": controlvector.model_hint must be a string";
                return false;
            }
        } else if (key == "controlvector.layer_count") {
            if (!read_u32_like(out.declared_layer_count)) {
                err = path + ": invalid controlvector.layer_count";
                return false;
            }
        } else if (key == "general.alignment") {
            int32_t al = 0;
            if (!read_u32_like(al) || al <= 0 || (al & (al - 1)) != 0 || al > 4096) {
                err = path + ": invalid general.alignment";
                return false;
            }
            alignment = static_cast<uint64_t>(al);
        } else if (key == "tundra.cvec.mode") {
            if (vtype != 8u || !r.read_string(out.mode, 64ULL)) {
                err = path + ": invalid tundra.cvec.mode";
                return false;
            }
            has_meta_mode = true;
        } else if (key == "tundra.cvec.scope") {
            if (vtype != 8u || !r.read_string(out.scope_name, 64ULL)) {
                err = path + ": invalid tundra.cvec.scope";
                return false;
            }
            if (!parse_cvec_scope(out.scope_name, out.scope)) {
                err = path + ": unsupported tundra.cvec.scope '" + out.scope_name +
                      "' (expected 'layer', 'visit', or 'block')";
                return false;
            }
        } else if (key == "tundra.cvec.layers") {
            if (vtype != 8u || !r.read_string(out.layers_hint, 4096ULL)) {
                err = path + ": invalid tundra.cvec.layers";
                return false;
            }
            has_meta_layers = true;
        } else if (key == "tundra.cvec.hc_mode") {
            if (vtype != 8u || !r.read_string(out.hc_mode, 128ULL)) {
                err = path + ": invalid tundra.cvec.hc_mode";
                return false;
            }
            if (!out.hc_mode.empty() && out.hc_mode != "broadcast_all_streams" && out.hc_mode != "all") {
                err = path + ": unsupported tundra.cvec.hc_mode '" + out.hc_mode + "'";
                return false;
            }
        } else if (key == "tundra.cvec.gate") {
            if (vtype != 8u || !r.read_string(out.gate_hint, 64ULL)) {
                err = path + ": invalid tundra.cvec.gate";
                return false;
            }
            has_meta_gate = true;
        } else if (key == "tundra.cvec.vector_name") {
            if (vtype != 8u || !r.read_string(out.vector_name, 128ULL)) {
                err = path + ": invalid tundra.cvec.vector_name";
                return false;
            }
        } else if (key == "tundra.cvec.sign_convention") {
            if (vtype != 8u || !r.read_string(out.sign_convention, 128ULL)) {
                err = path + ": invalid tundra.cvec.sign_convention";
                return false;
            }
        } else if (key == "tundra.cvec.scale") {
            if (vtype == 6u) {
                if (!r.read_pod(meta_scale) || !std::isfinite(meta_scale)) {
                    err = path + ": non-finite tundra.cvec.scale";
                    return false;
                }
                has_meta_scale = true;
            } else if (vtype == 12u) {
                double ds = 0.0;
                if (!r.read_pod(ds) || !std::isfinite(ds) ||
                    std::fabs(ds) > static_cast<double>((std::numeric_limits<float>::max)())) {
                    err = path + ": non-finite tundra.cvec.scale";
                    return false;
                }
                meta_scale = static_cast<float>(ds);
                has_meta_scale = true;
            } else if (vtype == 8u) {
                std::string s;
                if (!r.read_string(s, 128ULL) || !parse_cvec_finite_float(s, meta_scale)) {
                    err = path + ": invalid tundra.cvec.scale string '" + s + "'";
                    return false;
                }
                has_meta_scale = true;
            } else {
                err = path + ": tundra.cvec.scale must be float or string";
                return false;
            }
        } else if (key == "tundra.cvec.t_start") {
            if (!read_u32_like(out.default_t_start)) {
                err = path + ": invalid tundra.cvec.t_start";
                return false;
            }
            out.has_metadata_t_start = true;
        } else if (key == "tundra.cvec.t_ramp") {
            if (!read_u32_like(out.default_t_ramp)) {
                err = path + ": invalid tundra.cvec.t_ramp";
                return false;
            }
            out.has_metadata_t_ramp = true;
        } else if (key == "tundra.cvec.deadline_remaining" || key == "tundra.cvec.deadline") {
            if (!read_u32_like(out.default_deadline)) {
                err = path + ": invalid " + key;
                return false;
            }
        } else if (key == "tundra.cvec.eom_token_id") {
            if (!read_u32_like(out.eom_token_id)) {
                err = path + ": invalid tundra.cvec.eom_token_id";
                return false;
            }
        } else if (key == "tundra.cvec.think_open_id") {
            if (!read_u32_like(out.think_open_id)) {
                err = path + ": invalid tundra.cvec.think_open_id";
                return false;
            }
        } else if (key == "tundra.cvec.think_close_id") {
            if (!read_u32_like(out.think_close_id)) {
                err = path + ": invalid tundra.cvec.think_close_id";
                return false;
            }
        } else {
            if (!r.skip_value(vtype)) {
                err = path + ": failed skipping metadata key '" + key + "'";
                return false;
            }
        }
    }

    if (out.architecture != "tundra.controlvector.add") {
        err = path + ": expected general.architecture == 'tundra.controlvector.add', got '" + out.architecture + "'";
        return false;
    }
    if (!has_meta_mode || out.mode != "add") {
        err = path + ": required metadata tundra.cvec.mode == 'add' is missing or invalid (got '" + out.mode + "')";
        return false;
    }
    if (!has_meta_scale || !std::isfinite(meta_scale) || !(meta_scale > 0.0f)) {
        err = path + ": required metadata tundra.cvec.scale must be a finite float > 0";
        return false;
    }
    if (has_meta_gate) {
        CvecGateMode parsed_gm = CvecGateMode::Think;
        if (!parse_cvec_gate(out.gate_hint, parsed_gm)) {
            err = path + ": unsupported tundra.cvec.gate '" + out.gate_hint + "'";
            return false;
        }
    }
    if (out.declared_layer_count > model_layers) {
        err = path + ": controlvector.layer_count (" + std::to_string(out.declared_layer_count) +
              ") exceeds model layers (" + std::to_string(model_layers) + ")";
        return false;
    }

    struct TensorEntry {
        std::string name;
        int32_t layer = -1;
        bool is_bf16_companion = false;
        uint32_t type = 0;
        uint64_t offset = 0;
    };
    std::vector<TensorEntry> entries;
    entries.reserve(static_cast<std::size_t>(n_tensors));
    std::unordered_set<std::string> seen_names;

    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name;
        uint32_t n_dims = 0;
        if (!r.read_string(name, 256ULL) || !r.read_pod(n_dims) || n_dims == 0 || n_dims > 4u) {
            err = path + ": invalid tensor descriptor";
            return false;
        }
        if (!seen_names.insert(name).second) {
            err = path + ": duplicate tensor name '" + name + "'";
            return false;
        }
        uint64_t dims[4] = {};
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!r.read_pod(dims[d])) {
                err = path + ": truncated tensor dimensions for '" + name + "'";
                return false;
            }
        }
        uint32_t ttype = 0;
        uint64_t offset = 0;
        if (!r.read_pod(ttype) || !r.read_pod(offset)) {
            err = path + ": truncated tensor header for '" + name + "'";
            return false;
        }

        bool is_bf16_alias = false;
        const int32_t layer = detail::additive_layer(name, is_bf16_alias);
        if (layer < 1 || layer >= model_layers) {
            err = path + ": tensor '" + name + "' layer index out of range 1.." + std::to_string(model_layers - 1);
            return false;
        }
        if (n_dims != 1u || dims[0] != static_cast<uint64_t>(expected_n_embd)) {
            err = path + ": tensor '" + name + "' shape mismatch (expected 1D [" +
                  std::to_string(expected_n_embd) + "], got n_dims=" + std::to_string(n_dims) +
                  " dim0=" + std::to_string(dims[0]) + ")";
            return false;
        }
        if (is_bf16_alias) {
            if (ttype != detail::kTensorTypeBF16) {
                err = path + ": tensor '" + name + "' must be BF16 (type 30)";
                return false;
            }
        } else {
            if (ttype != detail::kTensorTypeF32 && ttype != detail::kTensorTypeBF16) {
                err = path + ": tensor '" + name + "' must be F32 (type 0) or BF16 (type 30), got type " +
                      std::to_string(ttype);
                return false;
            }
        }
        entries.push_back(TensorEntry{std::move(name), layer, is_bf16_alias, ttype, offset});
    }

    if (entries.empty()) {
        err = path + ": no direction.<layer> tensors found";
        return false;
    }

    std::vector<uint8_t> raw_has_layer(static_cast<std::size_t>(model_layers), 0u);
    for (const TensorEntry& e : entries) {
        raw_has_layer[static_cast<std::size_t>(e.layer)] = 1u;
    }
    for (int32_t l = 0; l < model_layers; ++l) {
        if (!raw_has_layer[static_cast<std::size_t>(l)]) continue;
        ++out.raw_layer_count;
        if (out.raw_min_layer < 0) out.raw_min_layer = l;
        out.raw_max_layer = l;
    }

    if (has_meta_layers) {
        std::vector<uint8_t> meta_has_layer(static_cast<std::size_t>(model_layers), 0u);
        std::string_view sv(out.layers_hint);
        if (sv.empty()) {
            err = path + ": tundra.cvec.layers cannot be empty";
            return false;
        }
        std::size_t pos = 0;
        while (pos <= sv.size()) {
            const std::size_t comma = sv.find(',', pos);
            std::string_view tok = (comma == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, comma - pos);
            while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.remove_prefix(1);
            while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.remove_suffix(1);
            const std::size_t dots = tok.find("..");
            if (dots != std::string_view::npos) {
                int32_t a = -1, b = -1;
                if (!detail::parse_strict_layer_suffix(tok.substr(0, dots), a) ||
                    !detail::parse_strict_layer_suffix(tok.substr(dots + 2), b) ||
                    a < 1 || b < a || b >= model_layers) {
                    err = path + ": invalid layer range '" + std::string(tok) + "' in tundra.cvec.layers";
                    return false;
                }
                for (int32_t idx = a; idx <= b; ++idx) {
                    if (meta_has_layer[static_cast<std::size_t>(idx)] != 0u) {
                        err = path + ": duplicate layer index " + std::to_string(idx) + " in tundra.cvec.layers";
                        return false;
                    }
                    meta_has_layer[static_cast<std::size_t>(idx)] = 1u;
                }
            } else {
                int32_t idx = -1;
                if (!detail::parse_strict_layer_suffix(tok, idx) || idx < 1 || idx >= model_layers) {
                    err = path + ": invalid layer index '" + std::string(tok) + "' in tundra.cvec.layers";
                    return false;
                }
                if (meta_has_layer[static_cast<std::size_t>(idx)] != 0u) {
                    err = path + ": duplicate layer index " + std::to_string(idx) + " in tundra.cvec.layers";
                    return false;
                }
                meta_has_layer[static_cast<std::size_t>(idx)] = 1u;
            }
            if (comma == std::string_view::npos) break;
            pos = comma + 1;
            if (pos == sv.size()) {
                err = path + ": trailing comma in tundra.cvec.layers";
                return false;
            }
        }
        if (meta_has_layer != raw_has_layer) {
            err = path + ": tundra.cvec.layers does not match tensor layer set in GGUF";
            return false;
        }
    }

    const uint64_t header_end = r.tell();
    const uint64_t data_base = (header_end + alignment - 1ULL) & ~(alignment - 1ULL);
    if (data_base > r.file_size()) {
        err = path + ": truncated GGUF tensor payload";
        return false;
    }
    const uint64_t payload_bytes = r.file_size() - data_base;

    out.model_layers = model_layers;
    out.n_embd = expected_n_embd;
    const std::size_t total_elems = static_cast<std::size_t>(model_layers) * static_cast<std::size_t>(expected_n_embd);
    out.direction_f32.assign(total_elems, 0.0f);
    out.direction_bf16.assign(total_elems, 0u);
    out.has_layer.assign(static_cast<std::size_t>(model_layers), 0u);

    std::vector<uint8_t> loaded_f32(static_cast<std::size_t>(model_layers), 0u);
    std::vector<uint8_t> loaded_bf16(static_cast<std::size_t>(model_layers), 0u);
    std::vector<float> tmp_f32(static_cast<std::size_t>(expected_n_embd));
    std::vector<uint16_t> tmp_bf16(static_cast<std::size_t>(expected_n_embd));

    for (const TensorEntry& e : entries) {
        const std::size_t elem_bytes = (e.type == detail::kTensorTypeF32) ? sizeof(float) : sizeof(uint16_t);
        const uint64_t need_bytes = static_cast<uint64_t>(expected_n_embd) * static_cast<uint64_t>(elem_bytes);
        if (e.offset > payload_bytes || need_bytes > payload_bytes - e.offset) {
            err = path + ": tensor '" + e.name + "' exceeds file bounds";
            return false;
        }
        if (!r.seek(data_base + e.offset)) {
            err = path + ": failed seeking to tensor '" + e.name + "'";
            return false;
        }
        const std::size_t row_off = static_cast<std::size_t>(e.layer) * static_cast<std::size_t>(expected_n_embd);
        if (e.type == detail::kTensorTypeF32) {
            if (!r.read_bytes(tmp_f32.data(), static_cast<std::size_t>(need_bytes))) {
                err = path + ": truncated read for '" + e.name + "'";
                return false;
            }
            for (int32_t j = 0; j < expected_n_embd; ++j) {
                if (!std::isfinite(tmp_f32[static_cast<std::size_t>(j)])) {
                    err = path + ": non-finite value (NaN/Inf) in '" + e.name + "' at index " + std::to_string(j);
                    return false;
                }
            }
            if (e.layer >= eff_first && e.layer <= eff_last) {
                std::copy(tmp_f32.begin(), tmp_f32.end(), out.direction_f32.begin() + static_cast<std::ptrdiff_t>(row_off));
                loaded_f32[static_cast<std::size_t>(e.layer)] = 1u;
                out.has_layer[static_cast<std::size_t>(e.layer)] = 1u;
                if (!loaded_bf16[static_cast<std::size_t>(e.layer)]) {
                    for (int32_t j = 0; j < expected_n_embd; ++j) {
                        out.direction_bf16[row_off + static_cast<std::size_t>(j)] = f32_to_bf16(tmp_f32[static_cast<std::size_t>(j)]);
                    }
                }
            }
        } else {
            if (!r.read_bytes(tmp_bf16.data(), static_cast<std::size_t>(need_bytes))) {
                err = path + ": truncated read for '" + e.name + "'";
                return false;
            }
            for (int32_t j = 0; j < expected_n_embd; ++j) {
                const float vf = bf16_to_f32(tmp_bf16[static_cast<std::size_t>(j)]);
                if (!std::isfinite(vf)) {
                    err = path + ": non-finite BF16 value (NaN/Inf) in '" + e.name + "' at index " + std::to_string(j);
                    return false;
                }
            }
            if (e.layer >= eff_first && e.layer <= eff_last) {
                std::copy(tmp_bf16.begin(), tmp_bf16.end(), out.direction_bf16.begin() + static_cast<std::ptrdiff_t>(row_off));
                loaded_bf16[static_cast<std::size_t>(e.layer)] = 1u;
                out.has_layer[static_cast<std::size_t>(e.layer)] = 1u;
                if (!loaded_f32[static_cast<std::size_t>(e.layer)]) {
                    for (int32_t j = 0; j < expected_n_embd; ++j) {
                        out.direction_f32[row_off + static_cast<std::size_t>(j)] = bf16_to_f32(tmp_bf16[static_cast<std::size_t>(j)]);
                    }
                }
            }
        }
    }

    for (int32_t l = 0; l < model_layers; ++l) {
        if (!out.has_layer[static_cast<std::size_t>(l)]) continue;
        ++out.active_layers;
        if (out.min_layer < 0) out.min_layer = l;
        out.max_layer = l;
        const float* row = out.direction_f32.data() + static_cast<std::size_t>(l) * static_cast<std::size_t>(expected_n_embd);
        double sq = 0.0;
        for (int32_t j = 0; j < expected_n_embd; ++j) {
            sq += static_cast<double>(row[j]) * static_cast<double>(row[j]);
        }
        const double nrm = std::sqrt(sq);
        if (!std::isfinite(nrm)) {
            err = path + ": overflow computing norm at layer " + std::to_string(l);
            return false;
        }
    }

    if (out.active_layers == 0) {
        err = path + ": no active control vector layers inside range " +
              std::to_string(eff_first) + ":" + std::to_string(eff_last);
        return false;
    }

    out.has_metadata_scale = true;
    out.default_scale = meta_scale;
    // GGUF v3 contract: tensors `direction.<idx>` and
    // `direction_bf16.<idx>` are already pre-scaled by `tundra.cvec.scale` (`best_lambda`).
    // Omitting `--cvec-scale` yields `alpha == 1.0f` (never double-multiplies);
    // passing `--cvec-scale X` rescales by `X / best_lambda` (`X = 0` gives bit-exact `0.0f`).
    out.baked_scale = meta_scale;

    uint64_t h = 14695981039346656037ULL;
    const int32_t scope_i = static_cast<int32_t>(out.scope);
    h = fnv1a_update(h, out.architecture.data(), out.architecture.size());
    h = fnv1a_update(h, &scope_i, sizeof(scope_i));
    h = fnv1a_update(h, &out.model_layers, sizeof(out.model_layers));
    h = fnv1a_update(h, &out.n_embd, sizeof(out.n_embd));
    h = fnv1a_update(h, &out.baked_scale, sizeof(out.baked_scale));
    h = fnv1a_update(h, &out.default_t_ramp, sizeof(out.default_t_ramp));
    h = fnv1a_update(h, &out.think_open_id, sizeof(out.think_open_id));
    h = fnv1a_update(h, &out.think_close_id, sizeof(out.think_close_id));
    h = fnv1a_update(h, &out.eom_token_id, sizeof(out.eom_token_id));
    h = fnv1a_update(h, out.has_layer.data(), out.has_layer.size());
    h = fnv1a_update(h, out.direction_f32.data(), out.direction_f32.size() * sizeof(float));
    out.digest = h == 0 ? 1ULL : h;
    return true;
}

inline bool validate_cvec_family_compat(const AdditiveCvecData& cv,
                                        ReasoningDialect dialect,
                                        int32_t phys_layers,
                                        int32_t vocab_size,
                                        std::string& err) {
    if (vocab_size > 0) {
        if (cv.think_open_id >= vocab_size) {
            err = cv.path + ": tundra.cvec.think_open_id (" + std::to_string(cv.think_open_id) +
                  ") exceeds vocab size (" + std::to_string(vocab_size) + ")";
            return false;
        }
        if (cv.think_close_id >= vocab_size) {
            err = cv.path + ": tundra.cvec.think_close_id (" + std::to_string(cv.think_close_id) +
                  ") exceeds vocab size (" + std::to_string(vocab_size) + ")";
            return false;
        }
        if (cv.eom_token_id >= vocab_size) {
            err = cv.path + ": tundra.cvec.eom_token_id (" + std::to_string(cv.eom_token_id) +
                  ") exceeds vocab size (" + std::to_string(vocab_size) + ")";
            return false;
        }
    }
    switch (dialect) {
        case ReasoningDialect::MuseAtem:
            if (cv.scope == CvecScope::Visit || cv.scope == CvecScope::Block) {
                err = cv.path + ": unsupported tundra.cvec.scope '" + cv.scope_name +
                      "' for Muse-Glimmer (expected 'layer')";
                return false;
            }
            if (cv.think_open_id >= 0 && cv.think_open_id != kMuseMessageId) {
                err = cv.path + ": unsupported tundra.cvec.think_open_id=" + std::to_string(cv.think_open_id) +
                      " for Muse-Glimmer ATEM protocol (reasoning opens via to=self + message id 200023)";
                return false;
            }
            return true;
        case ReasoningDialect::QwenThink:
            if (cv.scope == CvecScope::Visit || cv.scope == CvecScope::Block) {
                err = cv.path + ": unsupported tundra.cvec.scope '" + cv.scope_name +
                      "' for Qwen4 (expected 'layer')";
                return false;
            }
            return true;
        case ReasoningDialect::InklingChannel:
            if (cv.scope == CvecScope::Block) {
                err = cv.path + ": unsupported tundra.cvec.scope 'block' for Inkling2 (expected 'visit' or 'layer')";
                return false;
            }
            if (cv.scope == CvecScope::Layer && phys_layers > 0 &&
                (cv.raw_max_layer >= phys_layers || cv.declared_layer_count > phys_layers)) {
                err = cv.path + ": tundra.cvec.scope='layer' has unfiltered index " + std::to_string(cv.raw_max_layer) +
                      " / layer_count=" + std::to_string(cv.declared_layer_count) +
                      " out of range for physical layers 1.." + std::to_string(phys_layers - 1);
                return false;
            }
            return true;
        case ReasoningDialect::MistralThink:
            if (cv.scope == CvecScope::Visit) {
                err = cv.path + ": unsupported tundra.cvec.scope 'visit' for Nemochonk/Nano (expected 'block' or 'layer')";
                return false;
            }
            return true;
    }
    return true;
}

// POD state snapshot suitable for direct memcpy to GPU device memory (CUDA-graph safe).
struct ReasoningGateSnapshot {
    int32_t dialect = 0;         // static_cast<int32_t>(ReasoningDialect)
    int32_t gate_mode = 0;       // static_cast<int32_t>(CvecGateMode)
    int32_t enabled = 0;
    int32_t in_reasoning = 0;
    int32_t in_header = 0;
    int32_t hdr_prev = -1;
    int32_t hdr_cur = -1;
    int32_t t_think = 0;
    int32_t t_start = kDefaultAdditiveCvecStart;
    int32_t t_ramp = 0;
    int32_t open_id = -1;
    int32_t close_id = -1;
    int32_t alt_close_0 = -1;
    int32_t alt_close_1 = -1;
    int32_t alt_close_2 = -1;
    int32_t alt_close_3 = -1;
    float active_alpha = 0.0f;
};

struct ReasoningGateTelemetry {
    int32_t t_total = 0;
    int32_t t_think = 0;
    int32_t steer_steps = 0;
    int32_t first_active_t_think = -1;
    int32_t deactivated_t_think = -1;
    int32_t deadline_forced = 0;
    int32_t closed_cleanly = 0;
};

class ReasoningGate {
public:
    ReasoningGate() = default;

    void configure(ReasoningDialect dialect,
                   CvecGateMode gate_mode,
                   float target_scale,
                   float active_alpha,
                   int32_t t_start,
                   int32_t deadline_remaining,
                   bool enabled,
                   int32_t t_ramp = 0) {
        dialect_ = dialect;
        gate_mode_ = gate_mode;
        target_scale_ = target_scale;
        active_alpha_ = active_alpha;
        t_start_ = (std::max)(int32_t{0}, t_start);
        t_ramp_ = (std::max)(int32_t{0}, t_ramp);
        deadline_remaining_ = (std::max)(int32_t{0}, deadline_remaining);
        enabled_ = enabled;

        // Set default dialect delimiters.
        open_id_ = -1;
        close_id_ = -1;
        alt_close_ids_ = {-1, -1, -1, -1};
        exit_sequence_.clear();
        switch (dialect_) {
            case ReasoningDialect::MuseAtem:
                open_id_ = kMuseMessageId;
                close_id_ = kMuseEomId;
                alt_close_ids_[0] = kMuseEotId;
                exit_sequence_ = {
                    kMuseEomId,
                    kMuseStartId,
                    kMuseAssistantId,
                    kMuseSpaceToId,
                    kMuseEqUserId,
                    kMuseMessageId,
                };
                break;
            case ReasoningDialect::QwenThink:
                open_id_ = kQwenThinkOpenId;
                close_id_ = kQwenThinkCloseId;
                exit_sequence_ = {kQwenThinkCloseId};
                break;
            case ReasoningDialect::InklingChannel:
                open_id_ = kInkContentThinkId;
                close_id_ = kInkEndMessageId;
                alt_close_ids_[0] = kInkContentTextId;
                alt_close_ids_[1] = kInkEndSamplingId;
                alt_close_ids_[2] = kInkContentToolJsonId;
                alt_close_ids_[3] = kInkContentToolTextId;
                exit_sequence_ = {kInkEndMessageId, kInkMessageModelId, kInkContentTextId};
                break;
            case ReasoningDialect::MistralThink:
                open_id_ = kMistralThinkOpenId;
                close_id_ = kMistralThinkCloseId;
                exit_sequence_ = {kMistralThinkCloseId};
                break;
        }
        reset(0);
    }

    void set_delimiters(int32_t open_id, int32_t close_id) {
        if (open_id >= 0) open_id_ = open_id;
        if (close_id >= 0) {
            close_id_ = close_id;
            if (dialect_ == ReasoningDialect::QwenThink || dialect_ == ReasoningDialect::MistralThink) {
                exit_sequence_ = {close_id_};
            } else if ((dialect_ == ReasoningDialect::InklingChannel ||
                        dialect_ == ReasoningDialect::MuseAtem) && !exit_sequence_.empty()) {
                exit_sequence_[0] = close_id_;
            }
        }
    }

    // Apply optional delimiter overrides stored in GGUF metadata
    // (`tundra.cvec.think_open_id`, `tundra.cvec.think_close_id`, `tundra.cvec.eom_token_id`).
    void apply_metadata_delimiters(const AdditiveCvecData& data) {
        if (dialect_ == ReasoningDialect::MuseAtem) {
            const int32_t close_override = data.think_close_id >= 0 ? data.think_close_id : data.eom_token_id;
            if (close_override >= 0) {
                set_delimiters(-1, close_override);
            }
            return;
        }
        if (data.think_open_id >= 0 || data.think_close_id >= 0) {
            set_delimiters(data.think_open_id, data.think_close_id);
        }
    }

    void set_t_ramp(int32_t t_ramp) noexcept { t_ramp_ = (std::max)(int32_t{0}, t_ramp); }
    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
    bool enabled() const noexcept { return enabled_; }
    CvecGateMode gate_mode() const noexcept { return gate_mode_; }
    ReasoningDialect dialect() const noexcept { return dialect_; }
    float target_scale() const noexcept { return target_scale_; }
    float active_alpha() const noexcept { return active_alpha_; }
    int32_t t_start() const noexcept { return t_start_; }
    int32_t t_ramp() const noexcept { return t_ramp_; }
    int32_t open_id() const noexcept { return open_id_; }
    int32_t close_id() const noexcept { return close_id_; }
    int32_t deadline_remaining() const noexcept { return deadline_remaining_; }
    bool in_reasoning() const noexcept { return in_reasoning_; }
    int32_t t_think() const noexcept { return telemetry_.t_think; }
    int32_t t_total() const noexcept { return telemetry_.t_total; }
    const ReasoningGateTelemetry& telemetry() const noexcept { return telemetry_; }

    void reset(int32_t max_new_tokens) {
        max_new_tokens_ = (std::max)(int32_t{0}, max_new_tokens);
        in_reasoning_ = false;
        in_header_ = false;
        hdr_prev_ = -1;
        hdr_cur_ = -1;
        was_active_ = false;
        telemetry_ = ReasoningGateTelemetry{};
        forced_cursor_ = 0;
        forced_active_ = false;
    }

    // Scan prompt tokens to establish whether generation begins inside an open reasoning block.
    // Historical prompt tokens do NOT increment generated `t_think` or `t_total`.
    GateTransition ingest_prompt(const int32_t* ids, std::size_t n) {
        in_reasoning_ = false;
        in_header_ = false;
        hdr_prev_ = -1;
        hdr_cur_ = -1;
        if (ids && n > 0) {
            for (std::size_t i = 0; i < n; ++i) {
                advance_dialect_only(ids[i]);
            }
        }
        was_active_ = should_steer(false);
        if (was_active_) {
            if (telemetry_.first_active_t_think < 0) {
                telemetry_.first_active_t_think = telemetry_.t_think;
            }
            return GateTransition::Activated;
        }
        return GateTransition::None;
    }

    float ramp_factor() const noexcept {
        if (gate_mode_ == CvecGateMode::Always) return 1.0f;
        if (!in_reasoning_) return 0.0f;
        if (t_ramp_ <= 0) {
            return telemetry_.t_think >= t_start_ ? 1.0f : 0.0f;
        }
        if (telemetry_.t_think <= t_start_) return 0.0f;
        const int32_t dt = telemetry_.t_think - t_start_;
        if (dt >= t_ramp_) return 1.0f;
        return static_cast<float>(dt) / static_cast<float>(t_ramp_);
    }

    bool should_steer(bool is_prefill) const noexcept {
        if (!enabled_ || active_alpha_ == 0.0f) return false;
        if (gate_mode_ == CvecGateMode::Always) return true;
        if (is_prefill) return false;
        return ramp_factor() > 0.0f;
    }

    float current_scale(bool is_prefill) const noexcept {
        return should_steer(is_prefill) ? (active_alpha_ * ramp_factor()) : 0.0f;
    }

    // Record one forward step where `current_scale(false)` was applied.
    void note_decode_step(bool is_prefill = false) noexcept {
        if (should_steer(is_prefill)) {
            ++telemetry_.steer_steps;
        }
    }

    // Check whether hardened deadline exit forces the next emitted token.
    // Disabled when `active_alpha_ == 0.0f` (`--cvec-scale 0` preserves strict parity with unloaded).
    // Never emits a truncated exit sequence: triggers at `max(deadline_remaining_, exit_len)` only when
    // `remaining >= exit_len`.
    bool poll_deadline_token(int32_t& forced_tok_out, bool& just_triggered) noexcept {
        just_triggered = false;
        if (forced_active_) {
            if (forced_cursor_ < exit_sequence_.size()) {
                forced_tok_out = exit_sequence_[forced_cursor_++];
                return true;
            }
            forced_active_ = false;
            return false;
        }
        if (!enabled_ || active_alpha_ == 0.0f || deadline_remaining_ <= 0 || telemetry_.deadline_forced != 0) {
            return false;
        }
        if (!in_reasoning_ || max_new_tokens_ <= 0 || exit_sequence_.empty()) return false;
        const int64_t exit_len = static_cast<int64_t>(exit_sequence_.size());
        const int64_t trigger = (std::max)(static_cast<int64_t>(deadline_remaining_), exit_len);
        const int64_t remaining = static_cast<int64_t>(max_new_tokens_) - static_cast<int64_t>(telemetry_.t_total);
        if (remaining >= exit_len && remaining <= trigger) {
            telemetry_.deadline_forced = 1;
            forced_active_ = true;
            forced_cursor_ = 0;
            just_triggered = true;
            forced_tok_out = exit_sequence_[forced_cursor_++];
            return true;
        }
        return false;
    }

    bool deadline_in_progress() const noexcept {
        return forced_active_ && forced_cursor_ < exit_sequence_.size();
    }

    // Number of normal tokens remaining before deadline triggers (`0` if deadline triggers on the very next token,
    // `-1` if deadline is inactive or cannot trigger within the remaining budget). Overflow-safe in int64_t.
    int64_t max_tokens_before_deadline() const noexcept {
        if (deadline_in_progress()) return 0;
        if (!enabled_ || active_alpha_ == 0.0f || deadline_remaining_ <= 0 || telemetry_.deadline_forced != 0) {
            return -1;
        }
        if (!in_reasoning_ || max_new_tokens_ <= 0 || exit_sequence_.empty()) return -1;
        const int64_t exit_len = static_cast<int64_t>(exit_sequence_.size());
        const int64_t trigger = (std::max)(static_cast<int64_t>(deadline_remaining_), exit_len);
        const int64_t remaining = static_cast<int64_t>(max_new_tokens_) - static_cast<int64_t>(telemetry_.t_total);
        if (remaining < exit_len) return -1;
        return (std::max<int64_t>)(0, remaining - trigger);
    }

    // True when a speculative verify window of up to `spec_window` tokens could cross or land on the deadline.
    bool near_deadline(int32_t spec_window) const noexcept {
        const int64_t rem = max_tokens_before_deadline();
        return rem >= 0 && rem <= static_cast<int64_t>((std::max)(spec_window, int32_t{1}));
    }

    int32_t exit_sequence_len() const noexcept {
        return static_cast<int32_t>(exit_sequence_.size());
    }

    // Advance state machine on one newly generated/committed token.
    GateTransition on_generated_token(int32_t tok) noexcept {
        ++telemetry_.t_total;
        const bool was_in_reasoning = in_reasoning_;
        const bool prev_active = was_active_;

        const bool closed_now = advance_dialect_with_count(tok);
        if (was_in_reasoning && !in_reasoning_ && closed_now) {
            telemetry_.closed_cleanly = 1;
        }

        const bool now_active = should_steer(false);
        was_active_ = now_active;

        if (!prev_active && now_active) {
            if (telemetry_.first_active_t_think < 0) {
                telemetry_.first_active_t_think = telemetry_.t_think;
            }
            return GateTransition::Activated;
        }
        if (prev_active && !now_active) {
            telemetry_.deactivated_t_think = telemetry_.t_think;
            return GateTransition::Deactivated;
        }
        return GateTransition::None;
    }

    // Fill exact per-row scales for speculative verification batch `step_tokens[0..count-1]`.
    // Row 0 uses the current gate state (matching anchor token already processed by `on_generated_token`);
    // row r >= 1 advances a temporary copy on `step_tokens[r]` before computing its scale.
    void fill_verify_scales(const int32_t* step_tokens, int count, float* out_scales, bool is_prefill = false) const noexcept {
        if (!out_scales || count <= 0) return;
        if (!enabled_ || active_alpha_ == 0.0f) {
            for (int r = 0; r < count; ++r) out_scales[r] = 0.0f;
            return;
        }
        if (gate_mode_ == CvecGateMode::Always) {
            for (int r = 0; r < count; ++r) out_scales[r] = active_alpha_;
            return;
        }
        if (is_prefill) {
            for (int r = 0; r < count; ++r) out_scales[r] = 0.0f;
            return;
        }
        ReasoningGate tmp = *this;
        out_scales[0] = tmp.current_scale(false);
        for (int r = 1; r < count; ++r) {
            const int32_t tok = step_tokens ? step_tokens[r] : -1;
            tmp.on_generated_token(tok);
            out_scales[r] = tmp.current_scale(false);
        }
    }

    ReasoningGateSnapshot snapshot() const noexcept {
        ReasoningGateSnapshot s{};
        s.dialect = static_cast<int32_t>(dialect_);
        s.gate_mode = static_cast<int32_t>(gate_mode_);
        s.enabled = enabled_ ? 1 : 0;
        s.in_reasoning = in_reasoning_ ? 1 : 0;
        s.in_header = in_header_ ? 1 : 0;
        s.hdr_prev = hdr_prev_;
        s.hdr_cur = hdr_cur_;
        s.t_think = telemetry_.t_think;
        s.t_start = t_start_;
        s.t_ramp = t_ramp_;
        s.open_id = open_id_;
        s.close_id = close_id_;
        s.alt_close_0 = alt_close_ids_[0];
        s.alt_close_1 = alt_close_ids_[1];
        s.alt_close_2 = alt_close_ids_[2];
        s.alt_close_3 = alt_close_ids_[3];
        s.active_alpha = active_alpha_;
        return s;
    }

    // Prefix-cache / session isolation key: 0 when inactive/disabled, non-zero unique hash when active.
    uint64_t cache_key(uint64_t file_digest) const noexcept {
        if (!enabled_ || file_digest == 0 || active_alpha_ == 0.0f) return 0ULL;
        uint64_t h = 14695981039346656037ULL;
        const int32_t dm = static_cast<int32_t>(dialect_);
        const int32_t gm = static_cast<int32_t>(gate_mode_);
        uint32_t alpha_bits = 0;
        std::memcpy(&alpha_bits, &active_alpha_, sizeof(alpha_bits));
        h = fnv1a_update(h, &file_digest, sizeof(file_digest));
        h = fnv1a_update(h, &dm, sizeof(dm));
        h = fnv1a_update(h, &gm, sizeof(gm));
        h = fnv1a_update(h, &t_start_, sizeof(t_start_));
        h = fnv1a_update(h, &t_ramp_, sizeof(t_ramp_));
        h = fnv1a_update(h, &deadline_remaining_, sizeof(deadline_remaining_));
        h = fnv1a_update(h, &open_id_, sizeof(open_id_));
        h = fnv1a_update(h, &close_id_, sizeof(close_id_));
        h = fnv1a_update(h, &alpha_bits, sizeof(alpha_bits));
        return h == 0ULL ? 1ULL : h;
    }

    void log_loaded(const char* family, const AdditiveCvecData& data) const {
        std::fprintf(stderr,
                     "[cvec] loaded family=%s arch=%s mode=%s scope=%s layers=%d..%d (%d active) n_embd=%d "
                     "scale=%.4f (baked=%.4f alpha=%.4f) start=%d ramp=%d gate=%s deadline=%d open=%d close=%d\n",
                     family ? family : "unknown",
                     data.architecture.c_str(),
                     data.mode.c_str(),
                     cvec_scope_name(data.scope),
                     data.min_layer,
                     data.max_layer,
                     data.active_layers,
                     data.n_embd,
                     static_cast<double>(target_scale_),
                     static_cast<double>(data.baked_scale),
                     static_cast<double>(active_alpha_),
                     t_start_,
                     t_ramp_,
                     cvec_gate_name(gate_mode_),
                     deadline_remaining_,
                     open_id_,
                     close_id_);
    }

    void log_transition(const char* family, GateTransition tr, int32_t tok) const {
        if (tr == GateTransition::Activated) {
            std::fprintf(stderr,
                         "[cvec] gate=ON family=%s t_think=%d (start=%d ramp=%d) t_total=%d tok=%d scale=%.4f alpha=%.4f eff=%.4f\n",
                         family ? family : "unknown",
                         telemetry_.t_think,
                         t_start_,
                         t_ramp_,
                         telemetry_.t_total,
                         tok,
                         static_cast<double>(target_scale_),
                         static_cast<double>(active_alpha_),
                         static_cast<double>(current_scale(false)));
        } else if (tr == GateTransition::Deactivated) {
            std::fprintf(stderr,
                         "[cvec] gate=OFF family=%s t_think=%d t_total=%d tok=%d steer_steps=%d\n",
                         family ? family : "unknown",
                         telemetry_.t_think,
                         telemetry_.t_total,
                         tok,
                         telemetry_.steer_steps);
        }
    }

    void log_deadline(const char* family) const {
        const int32_t rem = max_new_tokens_ > 0 ? (max_new_tokens_ - telemetry_.t_total) : 0;
        std::fprintf(stderr,
                     "[cvec] deadline=FORCE family=%s t_think=%d t_total=%d remaining=%d exit_tokens=%d\n",
                     family ? family : "unknown",
                     telemetry_.t_think,
                     telemetry_.t_total,
                     rem,
                     static_cast<int>(exit_sequence_.size()));
    }

    void log_summary(const char* family) const {
        if (!enabled_) return;
        std::fprintf(stderr,
                     "[cvec] summary family=%s gate=%s scale=%.4f alpha=%.4f start=%d ramp=%d t_total=%d t_think=%d "
                     "steer_steps=%d first_active_t_think=%d deactivated_t_think=%d closed=%d deadline_forced=%d\n",
                     family ? family : "unknown",
                     cvec_gate_name(gate_mode_),
                     static_cast<double>(target_scale_),
                     static_cast<double>(active_alpha_),
                     t_start_,
                     t_ramp_,
                     telemetry_.t_total,
                     telemetry_.t_think,
                     telemetry_.steer_steps,
                     telemetry_.first_active_t_think,
                     telemetry_.deactivated_t_think,
                     telemetry_.closed_cleanly,
                     telemetry_.deadline_forced);
    }

private:
    bool is_close_token(int32_t tok) const noexcept {
        if (tok < 0) return false;
        if (tok == close_id_) return true;
        for (int32_t c : alt_close_ids_) {
            if (c >= 0 && tok == c) return true;
        }
        return false;
    }

    void advance_dialect_only(int32_t tok) noexcept {
        if (dialect_ == ReasoningDialect::MuseAtem) {
            if (tok == kMuseStartId) {
                in_header_ = true;
                hdr_prev_ = -1;
                hdr_cur_ = -1;
                in_reasoning_ = false;
            } else if (tok == kMuseMessageId) {
                if (in_header_) {
                    const bool is_self = (hdr_prev_ == kMuseSpaceToId || hdr_prev_ == kMuseToId) &&
                                         (hdr_cur_ == kMuseEqSelfId);
                    in_reasoning_ = is_self;
                    in_header_ = false;
                }
            } else if (tok == close_id_ || tok == kMuseEomId || tok == kMuseEotId) {
                in_reasoning_ = false;
                in_header_ = false;
            } else if (in_header_) {
                hdr_prev_ = hdr_cur_;
                hdr_cur_ = tok;
            }
            return;
        }
        if (tok == open_id_) {
            in_reasoning_ = true;
        } else if (is_close_token(tok)) {
            in_reasoning_ = false;
        }
    }

    bool advance_dialect_with_count(int32_t tok) noexcept {
        if (dialect_ == ReasoningDialect::MuseAtem) {
            if (tok == kMuseStartId) {
                in_header_ = true;
                hdr_prev_ = -1;
                hdr_cur_ = -1;
                const bool closed = in_reasoning_;
                in_reasoning_ = false;
                return closed;
            }
            if (tok == kMuseMessageId) {
                if (in_header_) {
                    const bool is_self = (hdr_prev_ == kMuseSpaceToId || hdr_prev_ == kMuseToId) &&
                                         (hdr_cur_ == kMuseEqSelfId);
                    in_reasoning_ = is_self;
                    in_header_ = false;
                }
                return false;
            }
            if (tok == close_id_ || tok == kMuseEomId || tok == kMuseEotId) {
                const bool closed = in_reasoning_;
                in_reasoning_ = false;
                in_header_ = false;
                return closed;
            }
            if (in_header_) {
                hdr_prev_ = hdr_cur_;
                hdr_cur_ = tok;
                return false;
            }
            if (in_reasoning_) {
                ++telemetry_.t_think;
            }
            return false;
        }

        if (tok == open_id_) {
            in_reasoning_ = true;
            return false;
        }
        if (is_close_token(tok)) {
            const bool closed = in_reasoning_;
            in_reasoning_ = false;
            return closed;
        }
        if (in_reasoning_) {
            ++telemetry_.t_think;
        }
        return false;
    }

    ReasoningDialect dialect_ = ReasoningDialect::QwenThink;
    CvecGateMode gate_mode_ = CvecGateMode::Think;
    float target_scale_ = kDefaultAdditiveCvecScale;
    float active_alpha_ = 0.0f;
    int32_t t_start_ = kDefaultAdditiveCvecStart;
    int32_t t_ramp_ = 0;
    int32_t deadline_remaining_ = kDefaultAdditiveCvecDeadline;
    int32_t max_new_tokens_ = 0;
    bool enabled_ = false;

    int32_t open_id_ = -1;
    int32_t close_id_ = -1;
    std::array<int32_t, 4> alt_close_ids_{-1, -1, -1, -1};
    std::vector<int32_t> exit_sequence_;

    bool in_reasoning_ = false;
    bool in_header_ = false;
    int32_t hdr_prev_ = -1;
    int32_t hdr_cur_ = -1;
    bool was_active_ = false;

    ReasoningGateTelemetry telemetry_{};
    std::size_t forced_cursor_ = 0;
    bool forced_active_ = false;
};

} // namespace tundra::core
