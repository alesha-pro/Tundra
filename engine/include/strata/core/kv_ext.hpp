// SPDX-License-Identifier: MIT
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/kv_kvarn_pairs.hpp"
#include "strata/core/kv_type.hpp"

#include <string>

namespace strata::core {

enum class KvExtCodec { None, Standard, KVarN };

struct KvExtConfig {
    KvExtCodec codec = KvExtCodec::None;
    int k_bits = 0, v_bits = 0;
    int64_t pt_tokens = 0;
    int sinkhorn_iters = 16;
    int sink_tokens = 0;

    constexpr bool is_kvarn_codec() const noexcept { return codec == KvExtCodec::KVarN; }
    constexpr bool has_precision_tail() const noexcept { return pt_tokens > 0; }
    constexpr bool is_extended_kv() const noexcept { return is_kvarn_codec() || has_precision_tail(); }
};

#ifdef __CUDACC__
#define STRATA_KV_HD __host__ __device__
#else
#define STRATA_KV_HD
#endif

STRATA_KV_HD constexpr int64_t kv_ext_kvarn_attn_boundary(int64_t q, int64_t tail) noexcept {
    return q > tail ? (q - tail) / 128 * 128 : 0;
}

STRATA_KV_HD constexpr int64_t kv_ext_kvarn_commit_boundary(int64_t end, int64_t tail) noexcept {
    return kv_ext_kvarn_attn_boundary(end, tail);
}

STRATA_KV_HD constexpr int64_t kv_ext_std_attn_boundary(int64_t q, int64_t tail) noexcept {
    return q >= tail ? (q - tail) + 1 : 0;
}

STRATA_KV_HD constexpr bool kv_ext_swa_native_exact(int64_t tail, int64_t window) noexcept {
    return window > 0 && tail >= window;
}
#undef STRATA_KV_HD

struct KvExtCapability {
    bool ok;
    std::string error_message;
    int exit_code = 2;
};

// Each linear window publishes an accepted prefix per slot. Tree verification
// requires a separate mapping from branches to committed positions.
inline constexpr int kKvExtLinear = 2;
inline constexpr int kKvExtMtp = 3;
inline constexpr int kKvExtDFlash2 = 4;
inline KvExtCapability validate_kv_ext_capability(const KvExtConfig& c, std::string_view format,
        int kv_mode, int specdec_mode, const ModelGeometry& g = kCompiledGeometry) {
    const bool lite = g.n_head == 16 && g.n_layers == 40 && g.n_mtp_layers == 1;
    const bool flash = g.n_head == 24 && g.n_layers == 48 && g.n_mtp_layers == 0;
    if (g.family != ModelFamily::Qwen4Exp || (!lite && !flash) || g.n_head_kv != 2 ||
        g.head_dim != 256 || g.n_rot != 64 || g.idx_block != 4 || g.idx_top_k != 2048 ||
        g.qsa_interval != 4 || g.idx_key_dim != 128)
        return {false, "unsupported extended KV geometry"};
    if (kv_mode != 0) return {false, "extended KV requires resident or elastic storage"};
    if (specdec_mode != 0 && specdec_mode != kKvExtLinear && specdec_mode != kKvExtDFlash2 &&
        !(lite && specdec_mode == kKvExtMtp))
        return {false, "unsupported extended KV verifier mode"};
    if (c.pt_tokens < 0 || c.pt_tokens > INT32_MAX || c.sink_tokens != 0 || (c.sinkhorn_iters != 8 && c.sinkhorn_iters != 16))
        return {false, "invalid precision tail, sink or Sinkhorn iteration count"};
    if (c.is_kvarn_codec()) {
        if (c.k_bits < 2 || c.k_bits > 8 || c.v_bits < 2 || c.v_bits > 8)
            return {false, "invalid KVarN bit widths"};
        int w = 0;
        const bool sym_match = kv_type::parse_kvarn_width(format, w) && w == c.k_bits && w == c.v_bits;
        if (format != "kvarn" && !sym_match)
            return {false, "KVarN format and bit widths disagree"};
        if (!kv_ext_kvarn_pair_compiled(c.k_bits, c.v_bits))
            return {false, std::string(kv_type::kvarn_pair_label(c.k_bits, c.v_bits)) +
                    " unavailable in pair set " + kv_ext_kvarn_pair_set_name()};
    } else if (c.codec != KvExtCodec::Standard || c.k_bits || c.v_bits ||
               (format != "fp8" && format != "int8" && format != "q4_0" && format != "k8v4")) {
        return {false, "unsupported extended KV format"};
    }
    return {true, {}, 0};
}

}  // namespace strata::core
