// Unit tests for Muse-Glimmer-1.5-30B selectable KV-cache policy, TP1/TP2/TP4 memory planner,
// portable SWA planner override, and FP8/Q8/Q4/BF16 quantization edge cases (ASan + UBSan clean).
#include "runner/kv_policy.hpp"
#include "../../glimmer_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace glimmer;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

// Host IEEE-754 FP16 round-to-nearest-even helper for modeling portable FP16 scale & pack_h2_bilateral.
uint16_t host_f32_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t man = u & 0x7FFFFFu;
    if (exp == 255u) {
        if (man != 0u) return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                // Inf
    }
    int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> Inf
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = man | 0x800000u;
        const int shift = 14 - new_exp;
        uint32_t mant = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (mant & 1u))) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    uint32_t mant = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        ++mant;
        if (mant == 0x400u) {
            mant = 0u;
            ++new_exp;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | mant);
}

float host_f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t man = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            float v = std::ldexp(static_cast<float>(man), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (man << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

float host_f16_round(float f) { return host_f16_bits_to_f32(host_f32_to_f16_bits(f)); }

void test_parser_and_env() {
    struct Case {
        const char* text;
        KvChoice expected;
    };
    const Case good[] = {
        {"auto", KvChoice::Auto},
        {"AUTO", KvChoice::Auto},
        {" auto ", KvChoice::Auto},
        {"\tfp16\n", KvChoice::Fp16},
        {"fp16", KvChoice::Fp16},
        {"f16", KvChoice::Fp16},
        {"FP16", KvChoice::Fp16},
        {"bf16", KvChoice::Bf16},
        {"BF16", KvChoice::Bf16},
        {"fp8", KvChoice::Fp8},
        {"fp8_e4m3", KvChoice::Fp8},
        {"e4m3", KvChoice::Fp8},
        {"fp8_e4m3fn", KvChoice::Fp8},
        {"FP8_E4M3FN", KvChoice::Fp8},
        {"FP8_E4M3", KvChoice::Fp8},
        {"q8", KvChoice::Q8},
        {"int8", KvChoice::Q8},
        {"q8_0", KvChoice::Q8},
        {"i8", KvChoice::Q8},
        {"INT8", KvChoice::Q8},
        {"q4", KvChoice::Q4},
        {"int4", KvChoice::Q4},
        {"q4_0", KvChoice::Q4},
        {"q4_1", KvChoice::Q4},
        {"i4", KvChoice::Q4},
        {"Q4_1", KvChoice::Q4},
    };
    for (const auto& tc : good) {
        const auto parsed = parse_kv_choice(tc.text);
        require(parsed.has_value() && *parsed == tc.expected,
                std::string("parse good: ") + tc.text);
    }

    // Internal whitespace MUST be rejected (e.g. "q 8", "fp 8", "bf 16").
    for (const char* bad : {"", " ", "\t\r\n", "q 8", "fp 8", "fp 16", "bf 16",
                            "fp32", "q2", "q6_k", "e5m2", "int16", "k8v4", "unknown"}) {
        require(!parse_kv_choice(bad).has_value(), std::string("reject bad: ") + bad);
    }

    // Precedence: CLI > TUNDRA_KV_TYPE > STRATA_KV_TYPE > GLIMMER_KV > auto
    {
        auto r = resolve_kv_choice(nullptr, nullptr, nullptr, nullptr);
        require(r.ok && r.choice == KvChoice::Auto && !r.explicit_source && r.source == "default",
                "default resolves to auto");
    }
    {
        auto r = resolve_kv_choice(nullptr, nullptr, nullptr, "q4");
        require(r.ok && r.choice == KvChoice::Q4 && r.explicit_source && r.source == "GLIMMER_KV",
                "GLIMMER_KV fallback");
    }
    {
        auto r = resolve_kv_choice(nullptr, nullptr, "bf16", "q4");
        require(r.ok && r.choice == KvChoice::Bf16 && r.explicit_source && r.source == "STRATA_KV_TYPE",
                "STRATA_KV_TYPE beats GLIMMER_KV");
    }
    {
        auto r = resolve_kv_choice(nullptr, "fp8", "bf16", "q4");
        require(r.ok && r.choice == KvChoice::Fp8 && r.explicit_source && r.source == "TUNDRA_KV_TYPE",
                "TUNDRA_KV_TYPE beats STRATA_KV_TYPE");
    }
    {
        auto r = resolve_kv_choice("fp16", "fp8", "bf16", "q4", "--kv");
        require(r.ok && r.choice == KvChoice::Fp16 && r.explicit_source && r.source == "--kv",
                "CLI --kv beats all env vars and preserves source name");
    }
    {
        auto r = resolve_kv_choice("auto", "fp8", nullptr, nullptr, "--kv-type");
        require(r.ok && r.choice == KvChoice::Auto && !r.explicit_source && r.source == "--kv-type",
                "explicit CLI auto overrides env");
    }

    // Empty CLI value MUST fail (exit 2), NEVER silently fall through to env!
    {
        auto r = resolve_kv_choice("", "fp8", nullptr, nullptr, "--kv-type");
        require(!r.ok && r.source == "--kv-type" && r.bad_value.empty(),
                "empty CLI --kv-type fails rather than falling back to env");
    }
    {
        auto r = resolve_kv_choice("   ", "fp8", nullptr, nullptr, "--kv");
        require(!r.ok && r.source == "--kv", "whitespace-only CLI --kv fails");
    }
    {
        auto r = resolve_kv_choice("q 8", "fp8", nullptr, nullptr, "--kv");
        require(!r.ok && r.source == "--kv" && r.bad_value == "q 8", "internal space fails");
    }
    {
        auto r = resolve_kv_choice("bogus", "fp8", nullptr, nullptr, "--kv");
        require(!r.ok && r.source == "--kv" && r.bad_value == "bogus", "invalid --kv fails with --kv source");
    }
    {
        auto r = resolve_kv_choice(nullptr, "bogus_env", nullptr, nullptr);
        require(!r.ok && r.source == "TUNDRA_KV_TYPE" && r.bad_value == "bogus_env",
                "invalid TUNDRA_KV_TYPE fails");
    }
    require(std::string(kKvSupportedList).find("fp8_e4m3fn") != std::string::npos &&
            std::string(kKvSupportedList).find("bf16") != std::string::npos &&
            std::string(kKvSupportedList).find("q4") != std::string::npos,
            "kKvSupportedList lists supported formats including fp8_e4m3fn");
}

void test_bytes_per_token_and_tp_divisors() {
    require(kv_global_bytes_per_token(KvChoice::Fp16, true) == 13312ull, "fp16 bytes/tok gguf");
    require(kv_global_bytes_per_token(KvChoice::Bf16, true) == 13312ull, "bf16 bytes/tok gguf");
    require(kv_global_bytes_per_token(KvChoice::Fp8,  true) == 6864ull,  "fp8 bytes/tok gguf");
    require(kv_global_bytes_per_token(KvChoice::Q8,   true) == 6968ull,  "q8 bytes/tok gguf");
    require(kv_global_bytes_per_token(KvChoice::Q4,   true) == 5512ull,  "q4 bytes/tok gguf");

    require(kv_global_bytes_per_token(KvChoice::Q4,   false) == 4160ull,  "q4 bytes/tok raw");
    require(kv_global_bytes_per_token(KvChoice::Q8,   false) == 7488ull,  "q8 bytes/tok raw");
    require(kv_global_bytes_per_token(KvChoice::Fp8,  false) == 6864ull,  "fp8 bytes/tok raw");
    require(kv_global_bytes_per_token(KvChoice::Bf16, false) == 13312ull, "bf16 bytes/tok raw");

    // TP KV divisor: 2 total KV heads -> TP1: /1, TP2: /2, TP4: STILL /2 (each rank keeps 1 full KV head!).
    require(kv_rank_divisor(1) == 1, "TP1 KV divisor = 1");
    require(kv_rank_divisor(2) == 2, "TP2 KV divisor = 2");
    require(kv_rank_divisor(4) == 2, "TP4 KV divisor = 2 (1 full KV head per rank)");

    constexpr double kMiB = 1048576.0;
    const double tp4_q8   = double(kv_rank_bytes(KvChoice::Q8,   262144, true, 4)) / kMiB;
    const double tp4_q4   = double(kv_rank_bytes(KvChoice::Q4,   262144, true, 4)) / kMiB;
    const double tp4_fp8  = double(kv_rank_bytes(KvChoice::Fp8,  262144, true, 4)) / kMiB;
    const double tp4_fp16 = double(kv_rank_bytes(KvChoice::Fp16, 262144, true, 4)) / kMiB;
    require(std::fabs(tp4_q8   -  896.517578) < 1e-3, "TP4 q8 rank KV MiB");
    require(std::fabs(tp4_q4   -  714.517578) < 1e-3, "TP4 q4 rank KV MiB");
    require(std::fabs(tp4_fp8  -  899.437500) < 1e-3, "TP4 fp8 rank KV MiB");
    require(std::fabs(tp4_fp16 - 1705.437500) < 1e-3, "TP4 fp16 rank KV MiB");

    // TP4 down_proj boundary tile check: I=19968 = 78 superblocks; split by 4 -> k=4992 = 19.5 superblocks/rank.
    // Every rank retains the shared boundary superblock: 20 groups/rank (80 total vs 78 naive) -> +2.56% per rank!
    const uint64_t full_down = weight_slice_bytes(6656, 0,    19968, 18, 784);
    const uint64_t even_down = weight_slice_bytes(6656, 0,    4992,  18, 784);
    const uint64_t odd_down  = weight_slice_bytes(6656, 4992, 4992,  18, 784);
    require(full_down == (6656ull / 8ull) * 78ull * 784ull, "TP1 down_proj = 78 groups");
    require(even_down == (6656ull / 8ull) * 20ull * 784ull, "TP4 even down_proj = 20 groups");
    require(odd_down  == (6656ull / 8ull) * 20ull * 784ull, "TP4 odd down_proj = 20 groups (phase=128, 128+4992=5120)");
    require(4ull * odd_down > full_down, "TP4 down_proj retains boundary superblocks (> full/4 per rank)");

    // FROST dense 16x128 tiles have exact divisibility on TP1, TP2, TP3, and TP4 with zero boundary overhead.
    require(weight_slice_bytes(19968, 0, 6656, 160, 0) == 1248ull * 52ull * 960ull, "FROST3 TP1 gate/up");
    require(weight_slice_bytes(6656, 0, 19968, 161, 0) == 416ull * 156ull * 1184ull, "FROST4 TP1 down");
    require(weight_slice_bytes(9984, 0, 6656, 160, 0) == 624ull * 52ull * 960ull, "FROST3 TP2 gate/up");
    require(weight_slice_bytes(6656, 9984, 9984, 161, 0) == 416ull * 78ull * 1184ull, "FROST4 TP2 K-sharded down");
    require(weight_slice_bytes(4992, 0, 6656, 160, 0) == 312ull * 52ull * 960ull, "FROST3 TP4 gate/up");
    const uint64_t frost_tp4_down = weight_slice_bytes(6656, 4992, 4992, 161, 0);
    require(frost_tp4_down == 416ull * 39ull * 1184ull, "FROST4 TP4 down exact 39 K128 tiles");
    require(4ull * frost_tp4_down == weight_slice_bytes(6656, 0, 19968, 161, 0),
            "FROST4 TP4 down has zero boundary duplication");
    require(weight_slice_bytes(2304, 0, 19968, 161, 0) == 144ull * 156ull * 1184ull, "FROST4 TP3 rank0 down");
    require(weight_slice_bytes(2176, 0, 19968, 161, 0) == 136ull * 156ull * 1184ull, "FROST4 TP3 rank1/2 down");
    require(weight_slice_bytes(6656, 64, 4992, 160, 0) == 0ull, "FROST rejects non-128 col offset");
}

void test_memory_planner_and_tp4_counterexample() {
    constexpr double kMiB = 1048576.0;
    // Exact IQ3_XXS + DFlash2 Q4_K header footprints from Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
    constexpr double kTargetTP1 = 9462.501953 * kMiB;
    constexpr double kDraftTP1  = 1852.275879 * kMiB;
    constexpr double kEmbedBytes = 2565.0625 * kMiB;

    {
        FitMemoryInput in;
        in.devices = in.attention_tp = 2;
        const auto pair = estimate_rank_memory_mib(in, 262144, KvChoice::Q8, 512);
        in.two_stages = true;
        const auto stage26 = estimate_rank_memory_mib(in, 262144, KvChoice::Q8, 512);
        require(std::abs(stage26[2]*13 - pair[2]*7) < 1e-6, "stage cut=26 global KV (7/13)");
        require(std::abs(stage26[3]*39 - pair[3]*20) < 1e-6, "stage cut=26 local KV (20/39)");

        // Cut parameterization: cut=24 and cut=28 have 21 SWA layers in the heavier stage.
        require(stage_max_kv_layers(24) == std::pair<int, int>{7, 21}, "cut=24 max KV layers");
        require(stage_max_kv_layers(26) == std::pair<int, int>{7, 20}, "cut=26 max KV layers");
        require(stage_max_kv_layers(28) == std::pair<int, int>{7, 21}, "cut=28 max KV layers");
        in.stage_cut = 24;
        const auto stage24 = estimate_rank_memory_mib(in, 262144, KvChoice::Q8, 512);
        require(std::abs(stage24[2]*13 - pair[2]*7) < 1e-6, "stage cut=24 global KV (7/13)");
        require(std::abs(stage24[3]*39 - pair[3]*21) < 1e-6, "stage cut=24 local KV (21/39)");
        in.stage_cut = 28;
        const auto stage28 = estimate_rank_memory_mib(in, 262144, KvChoice::Q8, 512);
        require(std::abs(stage28[2]*13 - pair[2]*7) < 1e-6, "stage cut=28 global KV (7/13)");
        require(std::abs(stage28[3]*39 - pair[3]*21) < 1e-6, "stage cut=28 local KV (21/39)");
    }
    // owned_kv_groups helper covers TP1 (32->2), TP2/TP3 r0/r2 (16->1), legacy TP4 (8->1), TP3 r1 (0->0).
    require(owned_kv_groups(32) == 2, "owned_kv_groups(32) == 2");
    require(owned_kv_groups(16) == 1, "owned_kv_groups(16) == 1");
    require(owned_kv_groups(8) == 1, "owned_kv_groups(8) == 1");
    require(owned_kv_groups(0) == 0, "owned_kv_groups(0) == 0");

    // --mgpu auto selection: prefer TP2 whenever TP2 fits (e.g. 4x 24 GiB), escalate to TP2xPP2 when tight or explicit.
    {
        FitMemoryInput tp2{}, pp2{};
        tp2.budget_mib = 24000.0;
        tp2.rank_weights_bytes = (kTargetTP1 * 0.52 + kDraftTP1);
        tp2.devices = tp2.attention_tp = 2;
        tp2.requested_capacity = 262144;
        tp2.has_draft = true;
        tp2.allow_step_down = true;
        tp2.requested_kv = KvChoice::Auto;

        pp2 = tp2;
        pp2.rank_weights_bytes = (kTargetTP1 * 0.27 + kDraftTP1);
        pp2.two_stages = true;

        require(choose_auto_mgpu_devices(4, false, tp2, pp2) == 2,
                "--mgpu auto on 4x24G prefers TP2 when TP2 fits");
        require(choose_auto_mgpu_devices(4, true, tp2, pp2) == 4,
                "--mgpu tp2pp2 explicit picks 4 GPUs");
        require(choose_auto_mgpu_devices(2, false, tp2, pp2) == 2,
                "--mgpu auto on 2x24G picks 2 GPUs");
        require(choose_auto_mgpu_devices(3, false, tp2, pp2) == 2,
                "--mgpu auto on 3x24G picks 2 GPUs");

        // Tight 8 GiB cards: TP2 does not fit, TP2xPP2 fits -> escalate to 4 GPUs.
        tp2.budget_mib = pp2.budget_mib = 8192.0;
        require(choose_auto_mgpu_devices(4, false, tp2, pp2) == 4,
                "--mgpu auto on 4x8G escalates to TP2xPP2 when TP2 does not fit");

        // P1-4: Exact counterexample -- 24576 MiB budget, 21621 MiB rank weights, explicit Q8, draft,
        // cap=262144, forced_batch=0, allow_step_down=false.
        // TP2 fits ONLY at batch=256 (batch=512 exceeds 96% usable=23592.96 MiB).
        // choose_auto_mgpu_plan MUST return devices=2 with plan.batch==256 AND MUST NOT probe PP2!
        {
            FitMemoryInput tight_tp2{};
            tight_tp2.budget_mib = 24576.0;
            tight_tp2.rank_weights_bytes = 21621.0 * kMiB;
            tight_tp2.devices = tight_tp2.attention_tp = 2;
            tight_tp2.requested_capacity = 262144;
            tight_tp2.forced_batch = 0;
            tight_tp2.has_draft = true;
            tight_tp2.allow_step_down = false;
            tight_tp2.gguf_tiles = true;
            tight_tp2.requested_kv = KvChoice::Q8;
            int pp2_probe_calls = 0;
            const auto res = choose_auto_mgpu_plan(4, false, tight_tp2, [&] {
                ++pp2_probe_calls;
                return pp2;
            });
            require(res.plan.ok && res.devices == 2 && res.plan.batch == 256 &&
                        res.plan.capacity == 262144 && res.plan.choice == KvChoice::Q8,
                    "P1-4: auto mgpu preserves selected batch=256 and Q8 without losing FitMemoryPlan");
            require(pp2_probe_calls == 0,
                    "P1-4: auto mgpu must not probe second GPU pair when TP2 fits");
        }

        // P1-4: When NEITHER TP2 nor TP2xPP2 fits, reject cleanly (plan.ok==false, never silently return 4).
        {
            FitMemoryInput impossible = tp2;
            impossible.budget_mib = 2048.0;
            impossible.allow_step_down = false;
            FitMemoryInput impossible_pp2 = pp2;
            impossible_pp2.budget_mib = 2048.0;
            impossible_pp2.allow_step_down = false;
            int pp2_probe_calls = 0;
            const auto res = choose_auto_mgpu_plan(4, false, impossible, [&] {
                ++pp2_probe_calls;
                return impossible_pp2;
            });
            require(!res.plan.ok && res.devices == 0 && !res.plan.error.empty(),
                    "P1-4: auto mgpu rejects no-fit cleanly instead of silently returning 4");
            require(pp2_probe_calls == 1, "P1-4: probes PP2 once after TP2 fails");
        }
    }

    // P2-2: Parameterized wide-prefill scratch estimator for batch in {16, 128, 512}, with/without draft and FROST.
    {
        constexpr double kH = 6656.0;
        constexpr double kI = 19968.0;
        constexpr double kActCols = 7.0 * kH + 2.0 * kI + 2.0 * 4096.0 + 2.0 * 256.0;
        for (int b : {16, 128, 512}) {
            for (bool has_draft : {false, true}) {
                for (bool need_up : {false, true}) {
                    const int cap = 2048;
                    const double got = estimate_wide_extra_bytes(
                        b, cap, has_draft, /*fast_prefill=*/true, /*gguf_tiles=*/true,
                        /*wide_rank=*/true, /*wide_need_up=*/need_up);
                    const int act_rows = std::max(b, std::min(2048, cap));
                    const int res_rows = has_draft ? std::max(act_rows, 5 * std::max(16, std::min(b, 512))) : act_rows;
                    const int up_rows = need_up ? act_rows : b;
                    const double expected = (182.0 * kMiB) +
                        double(act_rows - b) * kActCols * 2.0 +
                        double(up_rows - b) * kI * 2.0 +
                        double(res_rows - act_rows) * kH * 2.0;
                    require(std::fabs(got - expected) < 1e-3,
                            "P2-2 wide_extra mismatch for b=" + std::to_string(b));
                }
            }
        }
        // Exact check for batch=128, TP1 FROST (need_up=true), no draft, cap=2048.
        // Difference vs old fixed-512 base is exactly 384 * 115200 * 2 B = 84.375 MiB!
        const double w128 = estimate_wide_extra_bytes(128, 2048, false, true, true, true, true);
        const double w512 = estimate_wide_extra_bytes(512, 2048, false, true, true, true, true);
        require(std::fabs((w128 - w512) / kMiB - 84.375) < 1e-6,
                "P2-2: batch=128 vs batch=512 wide_extra gap is exact 84.375 MiB for FROST");

        // Draft extra res_rows uses 5*batch (not fixed 2560): at cap=512, batch=128 -> 640-512=128 rows!
        const double d128_c512 = estimate_wide_extra_bytes(128, 512, true, true, true, true, false);
        const double nd128_c512 = estimate_wide_extra_bytes(128, 512, false, true, true, true, false);
        require(std::fabs((d128_c512 - nd128_c512) - 128.0 * kH * 2.0) < 1e-3,
                "P2-2: draft extra res_rows at batch=128 cap=512 uses 5*128=640 (128 extra rows)");

        // SPMD mode (wide_rank=false) includes ONLY fixed 182 MiB, zero variable extra rows.
        const double spmd_extra = estimate_wide_extra_bytes(128, 262144, true, true, true, false, true);
        require(std::fabs(spmd_extra / kMiB - 182.0) < 1e-6,
                "P2-2: wide_rank=false has zero variable extra rows");
    }
    auto plan_tp1 = [&](KvChoice ch, double budget_mib, double weights_b,
                        bool has_draft, bool allow_step_down, int req_cap = 262144, int forced_batch = 0) {
        FitMemoryInput in;
        in.budget_mib = budget_mib;
        in.rank_weights_bytes = weights_b;
        in.devices = 1;
        in.attention_tp = 1;
        in.requested_capacity = req_cap;
        in.forced_batch = forced_batch;
        in.has_draft = has_draft;
        in.allow_step_down = allow_step_down;
        in.requested_kv = ch;
        return plan_gguf_memory(in);
    };

    // 1) 24 GiB RTX 3090, DFlash2 on, all 6 choices fit at 262144 context
    for (KvChoice ch : {KvChoice::Auto, KvChoice::Fp16, KvChoice::Bf16, KvChoice::Fp8, KvChoice::Q8, KvChoice::Q4}) {
        auto plan = plan_tp1(ch, 24000.0, kTargetTP1 + kDraftTP1, true, true);
        require(plan.ok && plan.capacity == 262144,
                std::string("24G fits 262144 for ") + kv_choice_name(ch));
        if (ch == KvChoice::Auto) {
            require(plan.choice == KvChoice::Q8, "auto on 24G resolves to Q8");
        } else {
            require(plan.choice == ch, "explicit choice preserved");
        }
    }

    // 2) 12 GiB bonus (#1170 / #1176): IQ3_XXS TP1 without draft fits 262144 q4 (11791.037 MiB <= 11796.480 MiB)
    {
        const auto p_q4 = plan_tp1(KvChoice::Q4, 12288.0, kTargetTP1, false, true);
        const auto p_fp8 = plan_tp1(KvChoice::Fp8, 12288.0, kTargetTP1, false, true);
        const auto p_fp16 = plan_tp1(KvChoice::Fp16, 12288.0, kTargetTP1, false, true);
        require(p_q4.ok && p_q4.capacity == 262144, "12G no-draft q4 fits 262144");
        require(p_fp8.ok && p_fp8.capacity == 131072, "12G no-draft fp8 fits 131072");
        require(p_fp16.ok && p_fp16.capacity == 65536, "12G no-draft fp16 fits 65536");

        // Fixed --capacity 262144 (allow_step_down=false) must refuse fp8/fp16 on 12G!
        const auto fixed_fp8 = plan_tp1(KvChoice::Fp8, 12288.0, kTargetTP1, false, false, 262144);
        require(!fixed_fp8.ok, "12G fixed 262144 fp8 refuses cleanly");

        // With DFlash2 on 12G -> refuses with --specdec off and --no-draft hint
        const auto d_q4 = plan_tp1(KvChoice::Q4, 12288.0, kTargetTP1 + kDraftTP1, true, true);
        require(!d_q4.ok && d_q4.error.find("--no-draft") != std::string::npos &&
                d_q4.error.find("--specdec off") != std::string::npos,
                "12G + draft refuses with #1176 hint");

        // With --gpu-embed (+2565 MiB) on 14G FP8: drops from 262144 to 65536
        const auto e_off = plan_tp1(KvChoice::Fp8, 14336.0, kTargetTP1, false, true);
        const auto e_on  = plan_tp1(KvChoice::Fp8, 14336.0, kTargetTP1 + kEmbedBytes, false, true);
        require(e_off.ok && e_off.capacity == 262144, "14G FP8 without --gpu-embed fits 262144");
        require(e_on.ok && e_on.capacity == 65536, "14G FP8 with --gpu-embed steps down to 65536");
    }

    // 3) Astra P1-1 TP4 counterexample:
    //    IQ3_XXS + DFlash2 Q4_K, --gpus 4 --capacity 262144 --kv-type fp16 --vram-budget 5200M
    //    Heaviest TP4 rank has target=2428.883 MiB (boundary tiles + replicated K/V + views)
    //    + draft=1191.790 MiB (replicated fc + dp=2 shards + selector views) = 3620.673 MiB weights
    //    + 1705.438 MiB FP16 KV (divisor=min(4,2)=2) = 5326.110 MiB > 4992 MiB usable!
    {
        FitMemoryInput tp4;
        tp4.budget_mib = 5200.0;
        tp4.rank_weights_bytes = (2428.883 + 1191.790) * kMiB;
        tp4.devices = 4;
        tp4.attention_tp = 4;
        tp4.requested_capacity = 262144;
        tp4.has_draft = true;
        tp4.allow_step_down = false;
        tp4.requested_kv = KvChoice::Fp16;
        const auto p = plan_gguf_memory(tp4);
        require(!p.ok, "TP4 5200M counterexample MUST NOT falsely FIT");
        require(std::fabs(p.kv_mib - 1705.4375) < 1e-2, "TP4 FP16 kv_mib reports full 1-head 1705.44 MiB");
        require(p.smallest_needed_mib > 5326.0, "TP4 5200M needed_mib exceeds 5326 MiB");
    }

    // 4) Astra P1-1 forced GLIMMER_PREFILL=512 on 16 GiB TP1 FP16 + draft:
    //    Auto picks batch=256 (~15703 MiB <= 15728.64 MiB), forced batch=512 (~15775.65 MiB > 15728.64 MiB) MUST refuse!
    {
        const auto auto_b = plan_tp1(KvChoice::Fp16, 16384.0, kTargetTP1 + kDraftTP1, true, false, 262144, 0);
        const auto forced_512 = plan_tp1(KvChoice::Fp16, 16384.0, kTargetTP1 + kDraftTP1, true, false, 262144, 512);
        require(auto_b.ok && auto_b.batch == 256, "16G TP1 FP16+draft auto picks batch=256");
        require(!forced_512.ok && forced_512.error.find("GLIMMER_PREFILL=512") != std::string::npos,
                "16G TP1 FP16+draft with forced GLIMMER_PREFILL=512 refuses cleanly");
    }

    // 5) Multi-topology planning (e.g. PLAN.txt running both TP1 and TP4): heaviest topology governs!
    {
        FitMemoryInput t1, t4;
        t1.budget_mib = 14000.0;
        t1.rank_weights_bytes = kTargetTP1;
        t1.devices = 1;
        t1.attention_tp = 1;
        t1.requested_capacity = 262144;
        t1.requested_kv = KvChoice::Fp16;

        t4 = t1;
        t4.devices = 4;
        t4.attention_tp = 4;
        t4.rank_weights_bytes = 2428.883 * kMiB;

        const auto multi = plan_gguf_memory_multi({t1, t4});
        const auto only_t1 = plan_gguf_memory(t1);
        require(multi.ok == only_t1.ok && std::fabs(multi.estimated_mib - only_t1.estimated_mib) < 1e-6,
                "multi-topology plan bounded by heaviest rank across all requested topologies");
    }

    // 6) Packed INT4 planning (gguf_tiles=false): auto chooses Q4 and respects budget
    {
        FitMemoryInput packed;
        packed.budget_mib = 24000.0;
        packed.rank_weights_bytes = 15000.0 * kMiB;
        packed.devices = 1;
        packed.attention_tp = 1;
        packed.requested_capacity = 262144;
        packed.gguf_tiles = false;
        packed.requested_kv = KvChoice::Auto;
        const auto p = plan_gguf_memory(packed);
        require(p.ok && p.choice == KvChoice::Q4, "packed INT4 auto selects Q4");
    }
}

void test_portable_swa_planner_override() {
    // Astra P1-3 exact synthetic case: SM86, 24 GiB, C64, 262144, draft off, --kv-swa bf16.
    // Expected: swa_kv_format=Bf16, swa_ring_tokens=2112 (2048+64), swa_kv_bytes=5148.000 MiB!
    using namespace strata::glimmer;
    GlimmerPlacementRequest req{};
    req.n_gpus = 1;
    req.vram_bytes[0] = 24ull * kGiB;
    req.sm_major = 8;
    req.sm_minor = 6;
    req.sm_count = 82;
    req.requested_ctx = 262144;
    req.requested_parallel = 64;
    req.draft_policy = GlimmerDraftPolicy::Off;
    req.swa_kv_override = GlimmerKvFormat::Bf16;
    req.total_active_bytes = 10ull * kGiB;

    const GlimmerPlacementPlan plan = plan_glimmer_placement(req);
    require(plan.swa_kv_format == GlimmerKvFormat::Bf16, "planner honors swa_kv_override=Bf16");
    require(plan.swa_ring_tokens == 2112, "planner matches runtime C64 SWA ring=2112 (2048+64)");
    const double swa_mib = double(plan.swa_kv_bytes) / double(kMiB);
    require(std::fabs(swa_mib - 5148.0) < 1e-3,
            "planner accounts full 5148.0 MiB for C64 BF16 SWA BEFORE resident/FFN planning, got " +
                std::to_string(swa_mib));
}

void test_fp8_e4m3fn_and_extreme_values() {
    // Special values
    require(fp8_e4m3_from_f32(0.0f) == 0x00u, "+0 -> 0x00");
    require(fp8_e4m3_from_f32(-0.0f) == 0x00u, "-0 -> 0x00");
    require(fp8_e4m3_to_f32(0x00u) == 0.0f && fp8_e4m3_to_f32(0x80u) == 0.0f, "zero decodes to 0");
    require(fp8_e4m3_to_f32(0x7Fu) == 0.0f && fp8_e4m3_to_f32(0xFFu) == 0.0f, "0x7F/0xFF -> 0");
    require(fp8_e4m3_from_f32(std::numeric_limits<float>::quiet_NaN()) == 0x00u, "NaN -> 0");
    require(fp8_e4m3_from_f32(448.0f) == 0x7Eu && fp8_e4m3_from_f32(-448.0f) == 0xFEu, "+/-448");
    require(fp8_e4m3_from_f32(1000.0f) == 0x7Eu && fp8_e4m3_from_f32(-1000.0f) == 0xFEu, "+/-1000 sat");
    require(fp8_e4m3_from_f32(std::numeric_limits<float>::infinity()) == 0x7Eu, "+inf sat");
    require(fp8_e4m3_from_f32(-std::numeric_limits<float>::infinity()) == 0xFEu, "-inf sat");

    // Round-trip all 252 finite non-zero codepoints
    for (int code = 0; code < 256; ++code) {
        if ((code & 0x7F) == 0x7F) continue;
        const float val = fp8_e4m3_to_f32(static_cast<uint8_t>(code));
        const uint8_t re = fp8_e4m3_from_f32(val);
        if ((code & 0x7F) == 0x00) {
            require((re & 0x7F) == 0x00, "zero round-trip");
        } else {
            require(re == static_cast<uint8_t>(code), "code round-trip " + std::to_string(code));
        }
    }

    // Astra P1-4 exact stress tests for portable FP8 block-32 (half scale + bilateral FP16 clamp):
    //   1) [65504, 1, 0, ...] -> scale=146.25, 448*146.25=65520 -> MUST clamp to finite +65504 (NOT +Inf!)
    //   2) [-65504, -1, 0, ...] -> MUST clamp to finite -65504 (NOT -Inf!)
    //   3) [30_000_000, 1, 0, ...] -> scale clamped to finite 65504 (NOT +Inf!), neighbor 0 stays 0 (NOT NaN!)
    //   4) [+Inf, 1, 0, ...] -> scale clamped to finite 65504, neighbor 0 stays 0 (NOT NaN!)
    //   5) [NaN, 1, 0, ...] -> NaN sanitized to 0, neighbor 1 stays finite ~1.0!
    auto run_portable_fp8_block = [](const std::vector<float>& blk) -> std::vector<float> {
        float amax = 0.0f;
        for (float v : blk) {
            const float av = std::fabs(v);
            if (!std::isnan(av)) amax = std::max(amax, av);
        }
        const float s_raw = (amax == amax) ? std::min(std::max(amax / kFp8E4M3Max, 1e-7f), 65504.0f) : 1e-7f;
        const float d_half = host_f16_round(s_raw);
        require(std::isfinite(d_half) && d_half > 0.0f, "portable FP8 scale must be finite positive half");
        const float inv = 1.0f / std::max(d_half, 1e-7f);
        std::vector<float> out(blk.size());
        for (size_t i = 0; i < blk.size(); ++i) {
            const uint8_t code = fp8_e4m3_from_f32(blk[i] * inv);
            const float dec = fp8_e4m3_to_f32(code) * d_half;
            const float clamped = (dec == dec) ? std::max(-65504.0f, std::min(65504.0f, dec)) : dec;
            out[i] = host_f16_round(clamped);
        }
        return out;
    };

    {
        std::vector<float> v(32, 0.0f);
        v[0] = 65504.0f; v[1] = 1.0f;
        auto out = run_portable_fp8_block(v);
        for (float x : out) require(std::isfinite(x), "[65504, 1, 0, ...] decoded must be finite");
        require(out[0] == 65504.0f, "[65504, 1, 0, ...] saturates to 65504 not +Inf");
        require(out[2] == 0.0f, "[65504, 1, 0, ...] zero stays 0");
    }
    {
        std::vector<float> v(32, 0.0f);
        v[0] = -65504.0f; v[1] = -1.0f;
        auto out = run_portable_fp8_block(v);
        for (float x : out) require(std::isfinite(x), "[-65504, -1, 0, ...] decoded must be finite");
        require(out[0] == -65504.0f, "[-65504, -1, 0, ...] saturates to -65504 not -Inf");
    }
    {
        std::vector<float> v(32, 0.0f);
        v[0] = 30000000.0f; v[1] = 1.0f;
        auto out = run_portable_fp8_block(v);
        for (float x : out) require(std::isfinite(x), "[30_000_000, 1, 0, ...] decoded must be finite (no NaN/Inf)");
        require(out[0] == 65504.0f && out[2] == 0.0f, "[30_000_000, ...] preserves zero neighbor");
    }
    {
        std::vector<float> v(32, 0.0f);
        v[0] = std::numeric_limits<float>::infinity(); v[1] = 1.0f;
        auto out = run_portable_fp8_block(v);
        for (float x : out) require(std::isfinite(x), "[+Inf, 1, 0, ...] decoded must be finite");
        require(out[2] == 0.0f, "[+Inf, ...] zero neighbor not poisoned by NaN");
    }
    {
        std::vector<float> v(32, 0.0f);
        v[0] = std::numeric_limits<float>::quiet_NaN(); v[1] = 1.0f;
        auto out = run_portable_fp8_block(v);
        for (float x : out) require(std::isfinite(x), "[NaN, 1, 0, ...] decoded must be finite");
        require(std::fabs(out[1] - 1.0f) < 0.1f, "[NaN, 1, 0, ...] neighbor 1.0 preserved");
    }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_quant_dequant_accuracy() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    constexpr int D = 128;
    std::vector<float> x(D);
    for (int i = 0; i < D; ++i) x[i] = nd(rng);
    x[7]  *= 4.0f;
    x[63] *= -3.5f;

    // 1) FP8 per-head (SM86 KV128Fp8 layout)
    {
        float amax = 0.0f;
        for (float v : x) amax = std::max(amax, std::fabs(v));
        const float scale = (amax > 0.0f) ? (amax / kFp8E4M3Max) : 1.0f;
        const float inv = (amax > 0.0f) ? (kFp8E4M3Max / amax) : 0.0f;
        std::vector<float> y(D);
        for (int i = 0; i < D; ++i) {
            y[i] = fp8_e4m3_to_f32(fp8_e4m3_from_f32(x[i] * inv)) * scale;
            require(std::isfinite(y[i]), "fp8 per-head finite");
        }
        require(cosine_sim(x, y) > 0.9990, "fp8 per-head cosine > 0.999");
    }

    // 2) Q8 per-32 symmetric
    {
        std::vector<float> y(D);
        for (int g = 0; g < D; g += 32) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[g + i]));
            const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(x[g + i] * inv))));
                y[g + i] = float(q) * scale;
            }
        }
        require(cosine_sim(x, y) > 0.9998, "q8 per-32 cosine > 0.9998");
    }

    // 3) Q4 per-32 symmetric
    {
        std::vector<float> y(D);
        for (int g = 0; g < D; g += 32) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[g + i]));
            const float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = std::max(-7, std::min(7, static_cast<int>(std::lrintf(x[g + i] * inv))));
                y[g + i] = float(q) * scale;
            }
        }
        require(cosine_sim(x, y) > 0.9900, "q4 per-32 cosine > 0.99");
    }
}

}  // namespace

int main() {
    try {
        test_parser_and_env();
        test_bytes_per_token_and_tp_divisors();
        test_memory_planner_and_tp4_counterexample();
        test_portable_swa_planner_override();
        test_fp8_e4m3fn_and_extreme_values();
        test_quant_dequant_accuracy();
        std::cout << "test_kv_policy: ALL PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
