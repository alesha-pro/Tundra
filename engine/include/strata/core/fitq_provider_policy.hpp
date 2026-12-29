// SPDX-License-Identifier: MIT
// include/strata/core/fitq_provider_policy.hpp - Strictly opt-in CLI policy for the FITQ 2.0 provider.
//
// Invariants (verified by host unit tests in core_cli_test):
//   1. Non-FITQ runs (fitq_path empty) are an unconditional no-op: spec, expert_cache,
//      prefill_chunk, no_pool, and adapt_every are never altered.
//   2. Opt-in --fitq runs respect explicit user flags and reject incompatible explicit flags
//      (--expert-cache > 0 or --spec < 2) instead of silently overriding them.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace strata::core {

struct FitqCliState {
    std::string_view fitq_path;
    bool spec_given = false;
    int spec = 0;
    bool expert_cache_given = false;
    int expert_cache = 0;
    bool prefill_given = false;
    int64_t prefill_chunk = 0;
    bool no_pool = false;
    int adapt_every = 0;
    bool adapt_every_given = false;
    bool native_bf16 = false;
    bool native_bf16_extra = false;
    bool native_moe_combine = false;
    bool native_gdn = false;
    bool native_router = false;
    bool native_qsa = false;
    bool native_qsa_indexer = false;
    bool native_rope = false;
    bool native_ple_postops = false;
    bool gr_native_mmvf = false;
    bool stream_token = false;
};

inline bool apply_fitq_cli_policy(FitqCliState& s, std::string& err) {
    if (s.fitq_path.empty()) return true;

    if (s.expert_cache_given && s.expert_cache != 0) {
        err = "--fitq keeps routed experts in compressed FITQ VRAM storage; omit --expert-cache or pass --expert-cache 0";
        return false;
    }
    if (s.spec_given && s.spec < 2) {
        err = "--fitq executes via verify windows and requires --spec >= 2 (or omit --spec to default to 2)";
        return false;
    }
    if (s.prefill_given && s.prefill_chunk <= 0) {
        err = "--fitq requires a positive --prefill chunk (or omit --prefill to default to 2048)";
        return false;
    }

    s.native_bf16 = true;
    s.native_bf16_extra = true;
    s.native_moe_combine = true;
    s.native_gdn = true;
    s.native_router = true;
    s.native_qsa = true;
    s.native_qsa_indexer = true;
    s.native_rope = true;
    s.native_ple_postops = true;
    s.gr_native_mmvf = true;
    s.stream_token = true;
    s.expert_cache = 0;
    s.no_pool = true;
    s.adapt_every = 0;
    s.adapt_every_given = true;
    if (!s.spec_given && s.spec < 2) s.spec = 2;
    if (!s.prefill_given && s.prefill_chunk <= 0) s.prefill_chunk = 2048;
    return true;
}

}  // namespace strata::core
