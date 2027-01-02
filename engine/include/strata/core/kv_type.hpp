// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string_view>

namespace strata::core::kv_type {

constexpr bool is_option(std::string_view s) noexcept {
    return s == "--kv" || s == "--kv-type";
}

constexpr bool is_k_option(std::string_view s) noexcept {
    return s == "--k" || s == "--k-type";
}

constexpr bool is_v_option(std::string_view s) noexcept {
    return s == "--v" || s == "--v-type";
}

inline constexpr const char* kKvarnWidths[7] = {
    "kvarn2", "kvarn3", "kvarn4", "kvarn5", "kvarn6", "kvarn7", "kvarn8",
};

inline constexpr const char* kKvarnPairLabels[7][7] = {
    {"kvarn2", "kvarn2/kvarn3", "kvarn2/kvarn4", "kvarn2/kvarn5", "kvarn2/kvarn6", "kvarn2/kvarn7", "kvarn2/kvarn8"},
    {"kvarn3/kvarn2", "kvarn3", "kvarn3/kvarn4", "kvarn3/kvarn5", "kvarn3/kvarn6", "kvarn3/kvarn7", "kvarn3/kvarn8"},
    {"kvarn4/kvarn2", "kvarn4/kvarn3", "kvarn4", "kvarn4/kvarn5", "kvarn4/kvarn6", "kvarn4/kvarn7", "kvarn4/kvarn8"},
    {"kvarn5/kvarn2", "kvarn5/kvarn3", "kvarn5/kvarn4", "kvarn5", "kvarn5/kvarn6", "kvarn5/kvarn7", "kvarn5/kvarn8"},
    {"kvarn6/kvarn2", "kvarn6/kvarn3", "kvarn6/kvarn4", "kvarn6/kvarn5", "kvarn6", "kvarn6/kvarn7", "kvarn6/kvarn8"},
    {"kvarn7/kvarn2", "kvarn7/kvarn3", "kvarn7/kvarn4", "kvarn7/kvarn5", "kvarn7/kvarn6", "kvarn7", "kvarn7/kvarn8"},
    {"kvarn8/kvarn2", "kvarn8/kvarn3", "kvarn8/kvarn4", "kvarn8/kvarn5", "kvarn8/kvarn6", "kvarn8/kvarn7", "kvarn8"},
};

constexpr bool is_width(char c) noexcept { return c >= '2' && c <= '8'; }

constexpr const char* kvarn_name(int bits) noexcept {
    return bits >= 2 && bits <= 8 ? kKvarnWidths[bits - 2] : nullptr;
}

constexpr const char* kvarn_pair_label(int k, int v) noexcept {
    return k >= 2 && k <= 8 && v >= 2 && v <= 8 ? kKvarnPairLabels[k - 2][v - 2] : nullptr;
}

constexpr bool parse_kvarn_width(std::string_view canonical, int& bits) noexcept {
    if (canonical.size() == 6 && canonical.substr(0, 5) == "kvarn" && is_width(canonical[5])) {
        bits = canonical[5] - '0';
        return true;
    }
    return false;
}

constexpr bool is_kvarn(std::string_view canonical) noexcept {
    int bits = 0;
    return parse_kvarn_width(canonical, bits);
}

// Preserve the engine's names in INFO, manifests and conversation keys.
// q4_1 is a selector alias, not a second on-disk block layout.
constexpr const char* parse(std::string_view s) noexcept {
    const auto is = [s](std::string_view name) {
        if (s.size() != name.size()) return false;
        for (std::size_t i = 0; i < s.size(); ++i) {
            const char c = s[i];
            if ((c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c) != name[i]) return false;
        }
        return true;
    };
    if (is("auto")) return "auto";
    if (is("fp16") || is("f16")) return "fp16";
    if (is("bf16")) return "bf16";
    if (is("fp8") || is("fp8_e4m3") || is("e4m3")) return "fp8";
    if (is("q8") || is("int8") || is("q8_0") || is("i8")) return "int8";
    if (is("q4") || is("int4") || is("q4_0") || is("q4_1") || is("i4")) return "q4_0";
    if (is("k8v4")) return "k8v4";
    if (s.size() == 6) {
        char lower[6]{};
        for (std::size_t i = 0; i < 6; ++i)
            lower[i] = s[i] >= 'A' && s[i] <= 'Z' ? char(s[i] + 'a' - 'A') : s[i];
        int bits = 0;
        if (parse_kvarn_width({lower, 6}, bits)) return kKvarnWidths[bits - 2];
    }
    return nullptr;
}

struct PairResolution {
    bool ok = false;
    const char* format = nullptr;
    int k_bits = 0;
    int v_bits = 0;
};

constexpr PairResolution resolve_pair(std::string_view kv_raw, std::string_view k_raw,
                                      std::string_view v_raw) noexcept {
    if (k_raw.empty() && v_raw.empty()) {
        const char* p = parse(kv_raw);
        if (!p) return {};
        int bits = 0;
        if (parse_kvarn_width(p, bits)) return {true, "kvarn", bits, bits};
        return {true, p, 0, 0};
    }
    std::string_view ks = k_raw, vs = v_raw;
    if (ks.empty() || vs.empty()) {
        const char* base = kv_raw.empty() ? nullptr : parse(kv_raw);
        if (!base || std::string_view(base) == "auto" || std::string_view(base) == "k8v4") return {};
        if (ks.empty()) ks = base;
        if (vs.empty()) vs = base;
    }
    const char* kf = parse(ks);
    const char* vf = parse(vs);
    if (!kf || !vf) return {};
    const std::string_view ksv(kf), vsv(vf);
    if (ksv == "auto" || vsv == "auto" || ksv == "k8v4" || vsv == "k8v4") return {};
    int kb = 0, vb = 0;
    const bool kk = parse_kvarn_width(ksv, kb);
    const bool vk = parse_kvarn_width(vsv, vb);
    if (kk || vk) {
        if (!kk || !vk) return {};
        return {true, "kvarn", kb, vb};
    }
    if (ksv == vsv) return {true, kf, 0, 0};
    if (ksv == "int8" && vsv == "q4_0") return {true, "k8v4", 0, 0};
    return {};
}

constexpr bool is_tail_option(std::string_view s) noexcept {
    return s == "--kv-tail";
}

constexpr bool parse_tail(std::string_view s, std::int64_t& out) noexcept {
    if (s.empty()) return false;
    std::int64_t n = 0;
    for (char c : s) {
        if (c < '0' || c > '9' || n > (INT64_MAX - (c - '0')) / 10) return false;
        n = n * 10 + (c - '0');
    }
    out = n;
    return true;
}

constexpr const char* tail_environment(const char* tundra, const char* strata) noexcept {
    if (tundra && *tundra) return tundra;
    return strata && *strata ? strata : "0";
}

constexpr const char* side_environment(const char* tundra, const char* strata) noexcept {
    if (tundra && *tundra) return tundra;
    return strata && *strata ? strata : "";
}

constexpr const char* environment(const char* tundra, const char* strata) noexcept {
    if (tundra && *tundra) return tundra;
    return strata && *strata ? strata : "auto";
}

constexpr const char* automatic(bool serve, std::int64_t context) noexcept {
    return serve && context >= 131072 ? "int8" : "fp16";
}

// Keep the established pooled-index and ring bits. BF16 needs a separate
// bit: adding 64 twice would otherwise describe an FP16 ring.
inline constexpr int kSnapshotFlagKvExt = 512;
constexpr int snapshot_flags(bool bf16, bool pooled_f16, bool ring, bool extended = false) noexcept {
    return (bf16 ? 256 : 0) | (pooled_f16 ? 64 : 0) | (ring ? 128 : 0) |
           (extended ? kSnapshotFlagKvExt : 0);
}

}  // namespace strata::core::kv_type
