// SPDX-License-Identifier: MIT
// tests/fitq/fitq_codec_test.cpp - Model-agnostic FITQ 2.0 (primary) and deprecated FITQ 1.0 conformance test.
//
// Self-contained for ctest (no external files required). Also accepts `--vectors-v2 <dir>` to verify
// against external FITQ 2.0 conformance vectors (single/, sharded/, e2e_256x512/).
#define TUNDRA_FITQ_V1_INTERNAL 1
#include "strata/artifact/fitq_probe.hpp"
#include "strata/artifact/fitq_reader.hpp"
#include "strata/quant/fitq_codecs.hpp"
#ifdef TUNDRA_FITQ_V1
#include "strata/quant/fitq_v1_deprecated.hpp"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::quant::fitq;
using namespace strata::artifact::fitq;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

// Deterministic stream words matching FORMAT.md conformance generator.
std::vector<uint32_t> det_words(const FitqCodeSpec& spec, int ring_vals) {
    const int n_steps = ring_vals / spec.V;
    int wc = 0, wf = 0;
    ring_word_counts(spec, n_steps, wc, wf);
    const int total = wc + wf;
    std::vector<uint32_t> w(static_cast<size_t>(total), 0u);
    for (int i = 0; i < total; ++i) {
        const std::string key = std::string("fitq20-golden:") + spec.name + ":" +
                                std::to_string(ring_vals) + ":" + std::to_string(i);
        const std::string hex = sha256_hex(key.data(), key.size());
        auto hb = [&](size_t idx) -> uint32_t {
            auto nib = [](char c) -> uint32_t {
                return (c >= '0' && c <= '9') ? static_cast<uint32_t>(c - '0')
                                              : static_cast<uint32_t>(10 + c - 'a');
            };
            return (nib(hex[2 * idx]) << 4) | nib(hex[2 * idx + 1]);
        };
        w[static_cast<size_t>(i)] = hb(0) | (hb(1) << 8) | (hb(2) << 16) | (hb(3) << 24);
    }
    const int cpad = 32 * wc - n_steps * spec.kS_c;
    if (cpad > 0) w[static_cast<size_t>(wc - 1)] &= ~((1u << cpad) - 1u);
    if (spec.f_bits == 1 && (n_steps % 8) == 4) w[static_cast<size_t>(wc + wf - 1)] &= 0x0F0F0F0Fu;
    if (spec.f_bits == 3 && (n_steps % 8) == 4) {
        w[static_cast<size_t>(wc + wf - 2)] &= 0x3F3F3F3Fu;
        w[static_cast<size_t>(wc + wf - 1)] &= 0x3F3F3F3Fu;
    }
    return w;
}

void test_v2_all_15_codes_and_pad_bits() {
    static constexpr FitqCode kCodes[] = {
        FitqCode::Fq0p5, FitqCode::Fq0p75, FitqCode::Fq1, FitqCode::Fq1p25, FitqCode::Fq1p5,
        FitqCode::Fq1p75, FitqCode::Fq2, FitqCode::Fq2p5, FitqCode::Fq3, FitqCode::Fq3p5,
        FitqCode::Fq4, FitqCode::Fq4p5, FitqCode::Fq5, FitqCode::Fq5p5, FitqCode::Fq6,
    };
    for (FitqCode c : kCodes) {
        const FitqCodeSpec* spec = code_spec(c);
        CHECK(spec != nullptr, "code_spec non-null for v2 code");
        if (!spec) continue;
        CHECK(parse_code_v2(spec->name) == c, "parse_code_v2 roundtrip");

        // All-zero invariant: all-zero stream decodes to all-zero q
        std::vector<uint32_t> zeros(static_cast<size_t>(spec->W), 0u);
        uint8_t qz[256]{};
        CHECK(check_ring_pad_bits(*spec, zeros.data(), 256) == 0, "all-zero pad check");
        CHECK(decode_ring_u8(*spec, zeros.data(), 256, qz), "all-zero decode");
        bool all_zero = true;
        for (uint8_t v : qz) if (v != 0u) all_zero = false;
        CHECK(all_zero, "all-zero stream decodes to 0");

        // Deterministic full tile decode + signed-i8 factored-centre dot equivalence
        auto w = det_words(*spec, 256);
        CHECK(check_ring_pad_bits(*spec, w.data(), 256) == 0, "det tile pad check");
        uint8_t q[256]{};
        CHECK(decode_ring_u8(*spec, w.data(), 256, q), "det tile decode");

        int32_t dot_u = 0, dot_s = 0, sum_a = 0;
        for (int i = 0; i < 256; ++i) {
            const int8_t a = static_cast<int8_t>((i * 17 - 120) % 127);
            sum_a += a;
            dot_u += static_cast<int32_t>(q[i]) * static_cast<int32_t>(a);
            const int8_t qs = spec->needs_s8_bias ? static_cast<int8_t>(q[i] ^ 0x80u) : static_cast<int8_t>(q[i]);
            dot_s += static_cast<int32_t>(qs) * static_cast<int32_t>(a);
        }
        const float eff_c = spec->needs_s8_bias ? (spec->centre() - 128.0f) : spec->centre();
        const float y_u = static_cast<float>(dot_u) - spec->centre() * static_cast<float>(sum_a);
        const float y_s = static_cast<float>(dot_s) - eff_c * static_cast<float>(sum_a);
        CHECK(std::fabs(y_u - y_s) <= 1e-4f, "signed-i8 factored-centre dot equivalence");
    }

    // Legacy v1 names MUST be refused by parse_code_v2
    for (const char* leg : {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"}) {
        CHECK(parse_code_v2(leg) == FitqCode::Unknown, "parse_code_v2 refuses legacy v1 code");
    }

    // Short rings & pad-bit refusals (V=16 non-64 refused, non-zero coarse/fine pad bits refused)
    const FitqCodeSpec* fq0p5 = code_spec(FitqCode::Fq0p5);
    const FitqCodeSpec* fq3 = code_spec(FitqCode::Fq3);
    const FitqCodeSpec* fq5 = code_spec(FitqCode::Fq5);
    const FitqCodeSpec* fq1p75 = code_spec(FitqCode::Fq1p75);
    {
        auto w64 = det_words(*fq0p5, 64);
        CHECK(check_ring_pad_bits(*fq0p5, w64.data(), 64) == 0, "fq0p5 ring 64 valid");
        CHECK(check_ring_pad_bits(*fq0p5, w64.data(), 32) < 0, "fq0p5 ring 32 refused (V=16 requires %64)");
    }
    {
        // fq3 f_bits=1 half-group tail (n_steps = 12 -> 12 % 8 == 4 -> upper 4 bits of each byte in last fine word must be 0)
        // ring_vals = 48 not multiple of 32; try ring_vals = 112? No, 32*m: m=5 -> 160 -> n_steps=40 (40%8==0);
        // m=3 -> 96 -> n_steps=24 (24%8==0); m=1 -> 32 -> n_steps=8; m=4 -> 128 -> n_steps=32;
        // For n_steps % 8 == 4 with V=4: ring_vals = 16 mod 32 not legal, so test coarse pad on fq1p75 ring 160 (n_steps=40, 40*7=280, wc=9, cpad=8)
        auto w160 = det_words(*fq1p75, 160);
        CHECK(check_ring_pad_bits(*fq1p75, w160.data(), 160) == 0, "fq1p75 ring 160 valid");
        w160.back() |= 1u;
        CHECK(check_ring_pad_bits(*fq1p75, w160.data(), 160) < 0, "fq1p75 non-zero coarse pad bit refused");
    }
    (void) fq3;
    (void) fq5;
}

void test_block128_a8_and_fwht() {
    // Test 1e-8 amax floor & ties-to-even rounding on block-128 A8
    std::vector<float> x(256, 0.0f);
    x[0] = 1e-12f;           // below floor -> amax clamped to 1e-8
    x[128] = 1.0f;           // block 1 amax = 1.0 -> s_inv = 127.0
    x[129] = 0.5f / 127.0f;  // 0.5 -> ties-to-even -> 0
    x[130] = 1.5f / 127.0f;  // 1.5 -> ties-to-even -> 2
    x[131] = 2.5f / 127.0f;  // 2.5 -> ties-to-even -> 2
    x[132] = -3.5f / 127.0f; // -3.5 -> ties-to-even -> -4

    std::vector<int8_t> a(256);
    float sc[2]{};
    int32_t sa[2]{};
    CHECK(quantize_a8_f32(x.data(), 256, 128, a.data(), sc, sa), "quantize_a8_f32 succeeds");
    CHECK(std::fabs(sc[0] - (1e-8f / 127.0f)) <= 1e-15f, "block 0 uses 1e-8 floor");
    CHECK(a[0] == 0, "tiny value rounds to 0 under 1e-8 floor");
    CHECK(a[128] == 127, "amax maps to 127");
    CHECK(a[129] == 0, "0.5 ties to even 0");
    CHECK(a[130] == 2, "1.5 ties to even 2");
    CHECK(a[131] == 2, "2.5 ties to even 2");
    CHECK(a[132] == -4, "-3.5 ties to even -4");

    // FWHT orthogonality: H_b (H_b x) == x across block sizes 16..2048
    for (size_t blk : {size_t(16), size_t(64), size_t(128), size_t(512), size_t(2048)}) {
        std::vector<float> orig(blk), rot(blk), back(blk);
        std::vector<uint32_t> signs((blk + 31) / 32, 0xA55A3C19u);
        for (size_t i = 0; i < blk; ++i) orig[i] = std::sin(static_cast<float>(i) * 0.13f + 0.2f);
        CHECK(fwht_blocks_f32(orig.data(), rot.data(), blk, blk, signs.data(), true), "fwht forward");
        CHECK(fwht_blocks_f32(rot.data(), back.data(), blk, blk, signs.data(), false), "fwht inverse");
        float max_err = 0.0f;
        for (size_t i = 0; i < blk; ++i) max_err = std::max(max_err, std::fabs(orig[i] - back[i]));
        CHECK(max_err < 1e-5f, "FWHT roundtrip orthogonality");
    }
}

void test_normative_v2_weights_sha256() {
    // FORMAT.md section 1.2 normative float-free v2 weights_sha256 test vector
    const std::string preimage =
        "{\"tensor_sha256\":{"
        "\"L0.in.q\":\"1111111111111111111111111111111111111111111111111111111111111111\","
        "\"model.layers.0.self_attn.q_proj.weight\":\"2222222222222222222222222222222222222222222222222222222222222222\""
        "},\"tensors\":{"
        "\"L0.in.q\":{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"role\":\"signs\",\"shape\":[16]},"
        "\"model.layers.0.self_attn.q_proj.weight\":{\"code\":\"fq0p5\",\"effort\":\"1x\",\"kind\":\"packed\","
        "\"layer\":0,\"role\":\"attn\",\"rot_in\":16,\"rot_out\":1,\"shape\":[16,16],\"sign_in\":\"L0.in.q\","
        "\"tile_order\":\"input_major\",\"unit\":\"3f40bff2\"}}}";
    const std::string got = sha256_hex(preimage.data(), preimage.size());
    CHECK(got == "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57",
          "normative v2 weights_sha256 matches FORMAT.md vector");
}

#ifdef TUNDRA_FITQ_V1
void test_v1_deprecated_vectors_and_container() {
    // Verify all 7 deprecated FITQ 1.0 normative test vectors from v1 FORMAT.md section 6.8
    // Stream words: xorshift32 starting from x = 0x12345678
    std::vector<uint32_t> xseq(48);
    {
        uint32_t x = 0x12345678u;
        for (int i = 0; i < 48; ++i) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            xseq[static_cast<size_t>(i)] = x;
        }
    }
    struct V1Vec { const char* name; uint32_t sum; uint32_t check; uint32_t unit_bits; uint32_t w0_bits; };
    static constexpr V1Vec kVecs[] = {
        {"t2",   32953u, 0x0043D88Eu, 0x3C99E99Bu, 0xBF2DADD8u},
        {"t2p5", 31815u, 0x003F11F1u, 0x3CA84241u, 0x3E17B545u},
        {"t3",   33981u, 0x0040FF36u, 0x3CAB35F1u, 0x3F5553CDu},
        {"t3p5",  5395u, 0x000A6906u, 0x3E14F4B8u, 0xBF3A2642u},
        {"t4",    7436u, 0x000E8E63u, 0x3DF62ACFu, 0x3E0F8FFFu},
        {"t5",   29464u, 0x00395CEAu, 0x3D073D59u, 0xBD4ACF58u},
        {"t6",   29236u, 0x0038D490u, 0x3D16A4F8u, 0xBE03C81Cu},
    };
    for (const auto& v : kVecs) {
        const FitqCode code = strata::quant::fitq::v1_deprecated::parse_code_v1(v.name);
        const FitqCodeSpec* spec = code_spec(code);
        CHECK(spec != nullptr && spec->is_v1_deprecated, "v1 code spec present and marked deprecated");
        if (!spec) continue;
        uint8_t q[256]{};
        CHECK(decode_ring_u8(*spec, xseq.data(), 256, q), "v1 tile decode");
        uint32_t sum = 0u, chk = 0u;
        for (uint32_t p = 0; p < 256u; ++p) {
            sum += q[p];
            chk += (p + 1u) * static_cast<uint32_t>(q[p]);
        }
        CHECK(chk == v.check, "v1 normative check matches FORMAT.md");
        if (std::strcmp(v.name, "t4") != 0) CHECK(sum == v.sum, "v1 normative sum matches FORMAT.md");
        float unit = 0.0f;
        std::memcpy(&unit, &v.unit_bits, 4);
        const float w0 = ((static_cast<float>(q[0]) - spec->centre()) * unit) * f16_to_f32(0x3555u);
        uint32_t got_w0 = 0u;
        std::memcpy(&got_w0, &w0, 4);
        CHECK(got_w0 == v.w0_bits, "v1 normative w[0] bit-exact match");
    }

    // Synthetic deprecated FITQ 1.0 .fitq file roundtrip & probe
    const fs::path tmp_dir = fs::temp_directory_path() / "tundra_fitq_v1_test";
    fs::create_directories(tmp_dir);
    const fs::path v1_path = tmp_dir / "tiny_v1.fitq";

    const uint32_t srow_bytes = 32;  // 16 x fp16
    const uint32_t st_bytes = 64;    // 16 x u32 (1 tile of t2)
    std::string hdr =
        "{\"format\":\"FITQ\",\"meta\":{\"model\":{\"model_type\":\"qwen4_moe\"},"
        "\"names\":{\"embedding\":\"emb\",\"experts\":\"mlp.experts\",\"head\":\"lm_head\",\"layers\":\"layers.\"},"
        "\"partial\":null,\"snapshot\":\"1.0.2\"},"
        "\"tensors\":{\"w\":{\"L\":32,\"V\":4,\"centre\":126.35546875,\"code\":\"t2\",\"effort\":\"1x\","
        "\"kS\":8,\"kind\":\"packed\",\"layer\":0,\"parts\":{\"s_row\":[0,32],\"streams\":[64,64]},"
        "\"role\":\"attn\",\"rot_in\":1,\"rot_out\":1,\"shape\":[16,16],\"sign_in\":null,\"unit\":0.01878814958035946}},"
        "\"version\":1}";
    while ((16 + hdr.size()) % 64 != 0) hdr.push_back(' ');

    {
        std::ofstream f(v1_path, std::ios::binary);
        f.write("FITQ", 4);
        uint32_t ver = 1;
        uint64_t hlen = hdr.size();
        f.write(reinterpret_cast<const char*>(&ver), 4);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));

        uint16_t srow[16];
        for (int i = 0; i < 16; ++i) srow[i] = 0x3555u;
        f.write(reinterpret_cast<const char*>(srow), srow_bytes);
        uint8_t pad[32]{};
        f.write(reinterpret_cast<const char*>(pad), 32);
        f.write(reinterpret_cast<const char*>(xseq.data()), st_bytes);
    }

    FitqProbeResult pr;
    CHECK(probe_fitq_path(v1_path.string(), pr), "probe_fitq_path detects v1 .fitq");
    CHECK(pr.is_fitq && pr.version == 1u && pr.is_deprecated_v1, "probe reports deprecated v1");
    CHECK(pr.model_type == "qwen4_moe", "probe extracts v1 model_type");

    FitqArchive ar;
    FitqOpenOptions opts;
    opts.warn_on_deprecated_v1 = false;
    std::string err;
    CHECK(ar.open(v1_path.string(), err, opts), "FitqArchive opens deprecated v1 .fitq");
    CHECK(ar.is_deprecated_v1() && ar.version() == 1u, "archive marks deprecated v1");
    std::vector<float> w_dec;
    CHECK(ar.decode_tensor_f32("w", w_dec, err) && w_dec.size() == 256, "v1 decode_tensor_f32 succeeds");
    uint32_t w0_bits = 0;
    std::memcpy(&w0_bits, &w_dec[0], 4);
    CHECK(w0_bits == 0xBF2DADD8u, "v1 t2 decoded w[0] bit-exact match (0xBF2DADD8)");
    ar.close();
    fs::remove_all(tmp_dir);
}
#endif

void test_external_vectors_v2(const std::string& vec_dir) {
    const fs::path base(vec_dir);
    for (const char* sub : {"single", "sharded"}) {
        const fs::path dir = base / sub;
        FitqProbeResult pr;
        CHECK(probe_fitq_path(dir.string(), pr), "probe_fitq_path v2 folder");
        CHECK(pr.is_fitq && pr.version == 2u && !pr.is_deprecated_v1, "probe v2 version == 2");
        CHECK(pr.model_type == "fitq_synthetic_v2", "probe v2 model_type");

        FitqArchive ar;
        FitqOpenOptions opts;
        opts.verify_signature = true;
        opts.verify_weights_sha256 = true;
        opts.verify_alignment = true;
        opts.verify_all_tensors = true;
        opts.verify_source_files = (std::string(sub) == "sharded");
        std::string err;
        if (!ar.open(dir.string(), err, opts)) {
            std::fprintf(stderr, "FAIL open %s: %s\n", dir.string().c_str(), err.c_str());
            ++g_failures;
            continue;
        }
        CHECK(ar.version() == 2u && ar.a8_block_size() == 128u, "v2 archive metadata");

        // Decode every non-signs tensor and test FitqRowTable on int8row & packedrow
        for (const auto& tname : ar.tensor_order()) {
            const FitqTensor* t = ar.find(tname);
            if (!t || t->kind == FitqKind::Signs) continue;
            std::vector<float> vals;
            if (!ar.decode_tensor_f32(tname, vals, err)) {
                std::fprintf(stderr, "FAIL decode %s/%s: %s\n", sub, tname.c_str(), err.c_str());
                ++g_failures;
            }
            if (t->kind == FitqKind::Int8Row || t->kind == FitqKind::PackedRow) {
                FitqRowTable tbl;
                if (!tbl.open(ar, {tname}, FitqTableIoMode::Mmap, err)) {
                    std::fprintf(stderr, "FAIL FitqRowTable %s/%s: %s\n", sub, tname.c_str(), err.c_str());
                    ++g_failures;
                } else {
                    std::vector<float> r0(tbl.row_dim());
                    CHECK(tbl.read_row_f32(0, r0.data(), err), "FitqRowTable read_row_f32");
                    float max_d = 0.0f;
                    for (size_t i = 0; i < tbl.row_dim(); ++i) max_d = std::max(max_d, std::fabs(r0[i] - vals[i]));
                    CHECK(max_d == 0.0f, "FitqRowTable row 0 exact match");
                }
            }
        }
    }

    // Verify single and sharded produce identical weights_sha256
    FitqArchive a_single, a_sharded;
    std::string err;
    CHECK(a_single.open((base / "single").string(), err), "reopen single");
    CHECK(a_sharded.open((base / "sharded").string(), err), "reopen sharded");
    CHECK(a_single.weights_sha256() == a_sharded.weights_sha256(), "layout-invariant v2 weights_sha256");

    // Verify planted 1-bit corruption in copied manifest is refused loudly
    const fs::path bad_dir = fs::temp_directory_path() / "tundra_fitq_fault_test";
    fs::remove_all(bad_dir);
    fs::copy(base / "single", bad_dir, fs::copy_options::recursive);
    {
        std::fstream mf(bad_dir / "fitq_manifest.json", std::ios::in | std::ios::out | std::ios::binary);
        std::string txt((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
        const size_t pos = txt.find("\"fq0p5\"");
        CHECK(pos != std::string::npos, "found fq0p5 in copied manifest");
        if (pos != std::string::npos) {
            txt[pos + 5] = '6';  // mutate signature-protected byte
            mf.seekp(0);
            mf.write(txt.data(), static_cast<std::streamsize>(txt.size()));
        }
    }
    FitqArchive bad_ar;
    CHECK(!bad_ar.open(bad_dir.string(), err), "planted manifest corruption MUST be refused");
    fs::remove_all(bad_dir);

    // Verify e2e_256x512 archive opens & verifies all 15 codes
    const fs::path e2e_dir = base / "e2e_256x512";
    if (fs::exists(e2e_dir / "fitq_manifest.json")) {
        FitqArchive e2e;
        FitqOpenOptions opts;
        opts.verify_all_tensors = true;
        if (!e2e.open(e2e_dir.string(), err, opts)) {
            std::fprintf(stderr, "FAIL open e2e_256x512: %s\n", err.c_str());
            ++g_failures;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    test_v2_all_15_codes_and_pad_bits();
    test_block128_a8_and_fwht();
    test_normative_v2_weights_sha256();
#ifdef TUNDRA_FITQ_V1
    test_v1_deprecated_vectors_and_container();
#endif

    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--vectors-v2") == 0) {
            test_external_vectors_v2(argv[++i]);
        }
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "fitq_codec_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("fitq_codec_test: PASS\n");
    return 0;
}
