// SPDX-License-Identifier: MIT
// Cache geometry shared by the native and SM86 runners. No CUDA dependency.
#pragma once
#include "../../include/strata/core/kv_type.hpp"
#include "../../include/strata/core/kv_kvarn_pairs.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#ifdef STRATA_BRAND_PREFIX
#include "../../include/strata/platform/brand_env.hpp"
#endif

namespace strata::nemochonk {

enum class NcKvType : uint8_t { BF16 = 0, Q8_0 = 1, Q4_0 = 2, FP8 = 3, KVarN = 4 };

// All DSA dimensions are multiples of 32. Each integer group has a half scale.
inline constexpr size_t nc_kv_row_bytes(int dim, NcKvType type) {
    switch (type) {
        case NcKvType::Q8_0: return size_t(dim / 32) * 34;
        case NcKvType::Q4_0: return size_t(dim / 32) * 18;
        case NcKvType::FP8:  return size_t(dim);
        case NcKvType::KVarN: return 0; // whole tiles only
        default:             return size_t(dim) * 2;
    }
}

inline constexpr size_t nc_dsa_bytes(size_t tokens, int dim, int idx_dim, NcKvType kv, NcKvType idx) {
    return tokens * (2 * nc_kv_row_bytes(dim, kv) + nc_kv_row_bytes(idx_dim, idx));
}

inline const char* nc_kv_type_name(NcKvType type) {
    switch (type) {
        case NcKvType::Q8_0: return "q8_0";
        case NcKvType::Q4_0: return "q4_0";
        case NcKvType::FP8:  return "fp8_e4m3";
        case NcKvType::KVarN: return "kvarn";
        default:             return "bf16";
    }
}

struct NcKvExtConfig {
    int k = 0, v = 0, tail = 0;
    bool is_kvarn_codec() const { return k != 0; }
    bool has_precision_tail() const { return tail > 0; }
    bool is_extended_kv() const { return is_kvarn_codec() || has_precision_tail(); }
    bool supports(NcKvType type, bool split = true) const {
        if (tail < 0 || (is_extended_kv() && !split)) return false;
#ifdef STRATA_USE_HIP
        if (is_extended_kv()) return false;
#endif
        switch (type) {
            case NcKvType::KVarN: return core::kv_ext_kvarn_pair_compiled(k,v);
            case NcKvType::BF16: return !tail && !k && !v;
            case NcKvType::FP8:
            case NcKvType::Q8_0:
            case NcKvType::Q4_0: return !k && !v;
            default: return false;
        }
    }
    int groups(int end) const { return k && end > tail ? (end-tail)/128 : 0; }
    int ring_rows(int ctx, int chunk, int rollback = 6) const {
        if (!is_extended_kv()) return 0;
        const int64_t rows = int64_t(chunk > rollback ? chunk : rollback) + tail + (k ? 127 : 0);
        const int64_t padded = (rows+127)/128*128;
        return padded < ctx ? int(padded) : ctx;
    }
    static constexpr size_t tile(int bits) { return 2*(768 + 2048*bits); }
    size_t bytes(int ctx, int dim, NcKvType type, int bits) const {
        return k ? size_t(groups(ctx))*tile(bits) : size_t(ctx)*nc_kv_row_bytes(dim,type);
    }
    int preview_groups(int ctx,int chunk) const {
        const int count = int((int64_t(chunk > 6 ? chunk : 6)+127)/128);
        return groups(ctx) < count ? groups(ctx) : count;
    }
    size_t extra(int ctx,int chunk) const {
        return size_t(ring_rows(ctx,chunk))*1024 + preview_groups(ctx,chunk)*(tile(k)+tile(v));
    }
    size_t layer(int ctx,int chunk,int dim,int idx,NcKvType type,NcKvType index) const {
        return bytes(ctx,dim,type,k)+bytes(ctx,dim,type,v)+size_t(ctx)*nc_kv_row_bytes(idx,index)+extra(ctx,chunk);
    }
};

inline NcKvType nc_sidecar_type(NcKvType type, NcKvExtConfig ext = {}) {
    return type == NcKvType::KVarN || ext.has_precision_tail() ? NcKvType::BF16 : type;
}

// The #1176 measurement with MTP is 11.52 GiB before expert slots: about
// 8920 MiB fixed + 2880 MiB BF16 KV. Keep that path's original safety gate.
// For an explicit packed cache, budget the actual rows and the user's reserve.
inline bool nc_sm86_tight_context(size_t free_bytes, NcKvType kv, bool mtp, double reserve_gib, NcKvExtConfig ext = {}, int chunk = 256) {
    if (kv == NcKvType::BF16) return free_bytes < (14ull << 30);
    const auto side = nc_sidecar_type(kv,ext);
    const size_t cache = 8 * ext.layer(262144,chunk,256,128,kv,side) +
                         int(mtp) * nc_dsa_bytes(262144,256,128,side,side);
    return double(free_bytes) < double((8920ull << 20) + cache) + reserve_gib * 1073741824.;
}

// Only read the environment for a run without an explicit flag. An empty
// flag is an error. Branded startup discards blank KV variables.
static inline std::string nc_kv_env(const std::optional<std::string>& cli = {}, bool info = false) {
    if (cli) return *cli;
    if (info) return "auto";
#ifdef STRATA_BRAND_PREFIX
    const char* v = strata::platform::brand_getenv("KV_TYPE", "KV_TYPE");
#else
    // Standalone builds do not load BrandShell.cmake.
    const char* v = std::getenv("TUNDRA_KV_TYPE");
    if (!v) v = std::getenv("STRATA_KV_TYPE");
#endif
    return v && *v ? v : "auto";
}

inline bool nc_parse_kv_ext(std::string_view name, std::string_view tail, NcKvType& type,
                            NcKvExtConfig& ext, bool portable_long = false, bool split = true,
                            std::string_view k_raw = "", std::string_view v_raw = "") {
    const auto pair = core::kv_type::resolve_pair(name, k_raw, v_raw);
    int64_t n;
    if (!pair.ok || !core::kv_type::parse_tail(tail, n) || n > INT32_MAX) return false;
    const std::string_view fmt(pair.format);
    NcKvType parsed_type{};
    if (pair.k_bits) parsed_type = NcKvType::KVarN;
    else if (fmt == "auto") parsed_type = portable_long ? NcKvType::Q8_0 : NcKvType::BF16;
    else if (fmt == "bf16" || fmt == "fp16") parsed_type = NcKvType::BF16;
    else if (fmt == "fp8") parsed_type = NcKvType::FP8;
    else if (fmt == "int8") parsed_type = NcKvType::Q8_0;
    else if (fmt == "q4_0") parsed_type = NcKvType::Q4_0;
    else return false;
    type = parsed_type;
    ext = {pair.k_bits, pair.v_bits, int(n)};
    return ext.supports(type, split);
}

inline std::string nc_side_env(const std::optional<std::string>& cli, bool info,
                               const char* tundra, const char* strata) {
    if (cli) return *cli;
    if (info) return "";
    return core::kv_type::side_environment(std::getenv(tundra), std::getenv(strata));
}

inline bool nc_parse_kv(std::string_view name, NcKvType& type, bool portable_long = false) {
    NcKvExtConfig ext;
    return nc_parse_kv_ext(name,"0",type,ext,portable_long) && !ext.is_kvarn_codec();
}

inline std::string nc_tail_env(const std::optional<std::string>& cli, bool info) {
    if (cli) return *cli;
    if (info) return "0";
    return core::kv_type::tail_environment(std::getenv("TUNDRA_KV_TAIL"),std::getenv("STRATA_KV_TAIL"));
}
} // namespace strata::nemochonk
