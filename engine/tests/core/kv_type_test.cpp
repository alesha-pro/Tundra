// SPDX-License-Identifier: MIT
// Host only. No driver, model, or process environment required.
#include "strata/core/kv_type.hpp"
#include "strata/core/kv_ext.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/program/kve3_auto.hpp"

#include <cmath>
#include <cstdio>
#include <string_view>

namespace kv = strata::core::kv_type;
namespace k = strata::kernels;
using namespace std::literals::string_view_literals;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    using namespace strata::core;
    CHECK(kv::is_tail_option("--kv-tail") && !kv::is_tail_option("--kv-pt"));
    CHECK(kv::is_k_option("--k") && kv::is_k_option("--k-type") && !kv::is_k_option("-k"));
    CHECK(kv::is_v_option("--v") && kv::is_v_option("--v-type") && !kv::is_v_option("-v"));
    CHECK(!kv::is_tail_option("--kv") && !kv::is_tail_option("--kv-tail="));
    CHECK(kv::tail_environment("128", "0") == "128"sv);
    CHECK(kv::tail_environment("", "32") == "32"sv);
    CHECK(kv::tail_environment(nullptr, nullptr) == "0"sv);
    CHECK(kv::side_environment("kvarn6", "kvarn4") == "kvarn6"sv);
    CHECK(kv::side_environment("", "kvarn4") == "kvarn4"sv);
    CHECK(kv::side_environment(nullptr, nullptr) == ""sv);
    int64_t tail = -1;
    CHECK(kv::parse_tail("0", tail) && tail == 0);
    CHECK(kv::parse_tail("00128", tail) && tail == 128);
    CHECK(kv::parse_tail("9223372036854775807", tail) && tail == INT64_MAX);
    for (auto bad : {"", "-1", "+1", " 1", "1x", "1.0", "9223372036854775808"})
        CHECK(!kv::parse_tail(bad, tail) && tail == INT64_MAX);
    CHECK(kv::snapshot_flags(true, true, true, true) == (448 | 512));
    CHECK(!kv::is_kvarn("k8v4"));
    for (auto bad : {"kvarn1", "kvarn9", "kvarn_k2v9", "kvarn_k6v4", "k6v4", "k4v4", "k8v1", "k2V22", "kvarn_2v2"})
        CHECK(!kv::parse(bad));
    int counts[3]{}, compiled = 0;
    for (int a = 2; a <= 8; ++a) {
        const std::string sym = "kvarn" + std::to_string(a);
        const char* name = kv::parse("KVARN" + std::to_string(a));
        int w = 0;
        CHECK(name && name == sym && kv::is_kvarn(name) && kv::parse_kvarn_width(name, w) && w == a);
        for (int b = 2; b <= 8; ++b) {
            const std::string ks = "kvarn" + std::to_string(a);
            const std::string vs = "kvarn" + std::to_string(b);
            const auto pair = kv::resolve_pair("auto", ks, vs);
            CHECK(pair.ok && std::string_view(pair.format) == "kvarn" && pair.k_bits == a && pair.v_bits == b);
            for (int set = 0; set < 3; ++set) counts[set] += kv_ext_kvarn_pair_in_set(set, a, b);
            const bool built = kv_ext_kvarn_pair_compiled(a, b);
            compiled += built;
            const auto result = validate_kv_ext_capability({KvExtCodec::KVarN, a, b}, pair.format, 0, 0);
            CHECK(result.ok == built);
            if (!built) CHECK(result.exit_code == 2 &&
                result.error_message.find(kv_ext_kvarn_pair_set_name()) != std::string::npos);
        }
    }
    {
        const auto h = kv::resolve_pair("auto", "int8", "q4_0");
        CHECK(h.ok && std::string_view(h.format) == "k8v4" && h.k_bits == 0 && h.v_bits == 0);
        const auto ov = kv::resolve_pair("kvarn6", "", "kvarn4");
        CHECK(ov.ok && std::string_view(ov.format) == "kvarn" && ov.k_bits == 6 && ov.v_bits == 4);
        CHECK(!kv::resolve_pair("auto", "kvarn6", "").ok);
        CHECK(!kv::resolve_pair("auto", "", "kvarn4").ok);
        CHECK(!kv::resolve_pair("auto", "kvarn6", "q4_0").ok);
        CHECK(!kv::resolve_pair("auto", "fp8", "q4_0").ok);
        CHECK(!kv::resolve_pair("auto", "k8v4", "q4_0").ok);
    }
    CHECK(counts[0] == 17 && counts[1] == 28 && counts[2] == 49);
    CHECK(compiled == counts[STRATA_KVARN_PAIR_SET_ID]);
    CHECK(!kv_ext_kvarn_pair_compiled(9, 8) && !kv_ext_kvarn_pair_compiled(2, 1));
    CHECK(kv_ext_kvarn_pair_in_set(0, 8, 6) && !kv_ext_kvarn_pair_in_set(0, 8, 7));
    for (int t : {0, 128}) {
        for (int q : {126, 127, 128, 254, 255, 256}) {
            const int attn = q >= t + 256 ? 256 : q >= t + 128 ? 128 : 0;
            const int commit = q >= t + 255 ? 256 : q >= t + 127 ? 128 : 0;
            CHECK(kv_ext_kvarn_attn_boundary(q, t) == attn);
            CHECK(kv_ext_kvarn_commit_boundary(q+1, t) == commit);
            CHECK(kv_ext_std_attn_boundary(q, t) == (q < t ? 0 : q+1-t));
        }
    }
    CHECK(!kv_ext_swa_native_exact(2047, 2048) && kv_ext_swa_native_exact(2048, 2048));
    CHECK(kv_ext_swa_native_exact(2049, 2048) && !kv_ext_swa_native_exact(2048, 0));
    KvExtConfig group{KvExtCodec::KVarN, 4, 4};
    KvExtConfig standard{KvExtCodec::Standard, 0, 0, 128};
    CHECK(group.is_kvarn_codec() && !group.has_precision_tail() && group.is_extended_kv());
    CHECK(!standard.is_kvarn_codec() && standard.has_precision_tail() && standard.is_extended_kv());
    CHECK(validate_kv_ext_capability(standard, "k8v4", 0, 0).ok);
    CHECK(!validate_kv_ext_capability({}, "auto", 0, 0).ok);
    CHECK(!validate_kv_ext_capability(standard, "fp16", 0, 0).ok);
    CHECK(!validate_kv_ext_capability(group, "kvarn5", 0, 0).ok);
    CHECK(!validate_kv_ext_capability(group, "kvarn4", 1, 0).ok);
    CHECK(!validate_kv_ext_capability(group, "kvarn4", 0, 1).ok);
    auto unsupported = kCompiledGeometry;
    unsupported.n_head = 32;
    CHECK(!validate_kv_ext_capability(group, "kvarn4", 0, 0, unsupported).ok);
    group.sink_tokens = 128;
    CHECK(!validate_kv_ext_capability(group, "kvarn4", 0, 0).ok);
    CHECK(kv::is_option("--kv") && kv::is_option("--kv-type"));
    CHECK(!kv::is_option("--kv-resident") && !kv::is_option("--kv-grow"));
    CHECK(kv::environment("i8", "i4") == "i8"sv);
    CHECK(kv::environment("", "f16") == "f16"sv);
    CHECK(kv::environment(nullptr, nullptr) == "auto"sv);
    CHECK(kv::automatic(false, 262144) == "fp16"sv);
    CHECK(kv::automatic(true, 131071) == "fp16"sv);
    CHECK(kv::automatic(true, 131072) == "int8"sv);
    const struct { const char* input; std::string_view expected; } cases[] = {
        {"AuTO", "auto"}, {"FP16", "fp16"}, {"F16", "fp16"}, {"bF16", "bf16"},
        {"fp8", "fp8"}, {"FP8_E4m3", "fp8"}, {"e4M3", "fp8"},
        {"q8", "int8"}, {"Q8_0", "int8"}, {"INT8", "int8"}, {"i8", "int8"},
        {"q4", "q4_0"}, {"INT4", "q4_0"}, {"q4_0", "q4_0"}, {"Q4_1", "q4_0"},
        {"i4", "q4_0"}, {"K8V4", "k8v4"}
    };
    for (const auto& c : cases) {
        const char* name = kv::parse(c.input);
        CHECK(name && name == c.expected);
    }
    for (auto bad : {"", "auto ", "fp4", "fp8_e5m2", "q8_1", "q4_2", "4", "i8x", "--help"})
        CHECK(!kv::parse(bad));

    // Both shapes have two KV heads of width 256, with 10 or 12 QSA layers.
    const auto s = k::qsa_real_shapes();
    const auto bytes = [&](bool q4, bool hybrid, bool byte) {
        return strata::program::kve3_auto::kv_bytes_per_cell_per_layer(
            s.n_head_kv, s.head_dim, q4, hybrid, byte);
    };
    CHECK(bytes(false, false, false) == 2048);
    CHECK(bytes(false, false, true) == k::kv_q8_bytes_per_cell(s));
    CHECK(bytes(false, false, true) == 1056);
    CHECK(bytes(true, false, false) == k::kv_q4_bytes_per_cell(s));
    CHECK(bytes(true, false, false) == 576);
    CHECK(bytes(false, true, false) == 816);
    CHECK(10 * bytes(false, false, true) == 10560 && 12 * bytes(false, false, true) == 12672);
    CHECK(10 * bytes(true, false, false) == 5760 && 12 * bytes(true, false, false) == 6912);
    CHECK(strata::program::kve3_auto::host_kv_bytes_per_session(12, 5, 4, 576) == 12 * (8 * 576 + 64));

    bool seen[512]{};
    for (unsigned bits = 0; bits < 8; ++bits) {
        const int tag = kv::snapshot_flags(bits & 1, bits & 2, bits & 4);
        CHECK(tag >= 0 && tag < 512 && !(tag & 63) && !seen[tag]);
        seen[tag] = true;
    }
    CHECK(kv::snapshot_flags(false, true, false) == 64);
    CHECK(kv::snapshot_flags(false, false, true) == 128);
    for (unsigned c = 0; c <= 255; ++c) {
        if ((c & 127) == 127) continue;  // reserved NaNs
        const float value = k::kv_fp8_to_f32(static_cast<uint8_t>(c));
        const auto h = static_cast<uint16_t>(((c & 128) << 8) | ((c & 127) << 7));
        CHECK(256.0f * k::f32_from_f16(h) == value);
        CHECK(k::kv_fp8_from_f32(value) == (value == 0.0f ? 0 : c));
    }
    CHECK(k::kv_fp8_from_f32(1.0625f) == 0x38);
    CHECK(k::kv_fp8_from_f32(1.1875f) == 0x3a);
    CHECK(k::kv_fp8_from_f32(-500.0f) == 0xfe);
    std::puts("kv_type_test: OK");
}
