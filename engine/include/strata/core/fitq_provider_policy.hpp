// SPDX-License-Identifier: MIT
// include/strata/core/fitq_provider_policy.hpp - Strictly opt-in CLI policy for the FITQ 2.0 provider.
//
// Invariants (verified by host unit tests in core_cli_test and adapter_qwen4_test):
//   1. Non-FITQ runs (fitq_path empty) are an unconditional no-op: spec, expert_cache,
//      prefill_chunk, no_pool, adapt_every, and ple_io are never altered.
//   2. Opt-in --fitq runs reject conflicting weight sources (--pack, --native, --native-dense-gguf,
//      --native-head-gguf, --ple-gguf, --embd-gguf, --expert-profile, --expert-profile-save,
//      --mmap-experts, --lora) early instead of mixing or ignoring them.
//   3. Opt-in --fitq runs reject unsupported explicit settings (--adapt-every != 0,
//      --ple-io anon|ram, --expert-cache != 0, --spec < 2, --prefill <= 0) instead of
//      silently replacing them.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace strata::core {

struct FitqCliState {
    std::string_view fitq_path;
    bool pack_given = false;
    bool native_given = false;
    bool ple_gguf_given = false;
    bool embd_gguf_given = false;
    bool expert_profile_given = false;
    bool mmap_experts_given = false;
    bool lora_given = false;
    bool ple_io_explicit = false;
    std::string_view ple_io = "direct";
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

    // 1. Reject conflicting weight sources early.
    if (s.pack_given) {
        err = "conflicting weight sources: --fitq cannot be combined with --pack";
        return false;
    }
    if (s.native_given) {
        err = "conflicting weight sources: --fitq cannot be combined with --native, --native-dense-gguf, or --native-head-gguf";
        return false;
    }
    if (s.ple_gguf_given) {
        err = "conflicting weight sources: --fitq loads its PLE table from the FITQ checkpoint and cannot be combined with --ple-gguf";
        return false;
    }
    if (s.embd_gguf_given) {
        err = "conflicting weight sources: --fitq loads token embeddings from the FITQ checkpoint and cannot be combined with --embd-gguf";
        return false;
    }
    if (s.expert_profile_given) {
        err = "--fitq keeps all routed experts resident in compressed FITQ VRAM storage and cannot be combined with --expert-profile or --expert-profile-save";
        return false;
    }
    if (s.mmap_experts_given) {
        err = "--fitq keeps all routed experts resident in compressed FITQ VRAM storage and cannot be combined with --mmap-experts";
        return false;
    }
    if (s.lora_given) {
        err = "--fitq does not support --lora adapters";
        return false;
    }

    // 2. Reject unsupported explicit settings instead of silently replacing them.
    if (s.expert_cache_given && s.expert_cache != 0) {
        err = "--fitq keeps routed experts in compressed FITQ VRAM storage; omit --expert-cache or pass --expert-cache 0";
        return false;
    }
    if (s.adapt_every_given && s.adapt_every != 0) {
        err = "--fitq keeps routed experts resident in compressed FITQ VRAM storage and does not run adaptive swaps; omit --adapt-every or pass --adapt-every 0";
        return false;
    }
    if (s.ple_io_explicit && s.ple_io != "direct" && s.ple_io != "mmap") {
        err = "--fitq PLE storage supports --ple-io direct or --ple-io mmap only (got '" + std::string(s.ple_io) + "')";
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

    // 3. Populate unset defaults and enable native execution blocks.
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
    if (!s.adapt_every_given) {
        s.adapt_every = 0;
        s.adapt_every_given = true;
    }
    if (!s.spec_given && s.spec < 2) s.spec = 2;
    if (!s.prefill_given && s.prefill_chunk <= 0) s.prefill_chunk = 2048;
    return true;
}

}  // namespace strata::core
