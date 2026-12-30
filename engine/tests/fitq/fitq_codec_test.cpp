// SPDX-License-Identifier: MIT
// tests/fitq/fitq_codec_test.cpp - Model-agnostic FITQ 2.0 codec, reader, row-table, and error-path tests.
//
// Self-contained for ctest (no external files required). Also accepts `--vectors-v2 <dir>` to verify
// against external FITQ 2.0 conformance vectors (single/, sharded/, e2e_256x512/).
#include "strata/artifact/fitq_probe.hpp"
#include "strata/artifact/fitq_reader.hpp"
#include "strata/quant/fitq_codecs.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace strata::quant::fitq;
using namespace strata::artifact::fitq;

namespace {

int g_failures = 0;

struct UniqueTempDir {
    fs::path path;

    explicit UniqueTempDir(const char* prefix) {
        const fs::path base = fs::temp_directory_path();
        std::error_code ec;
        fs::create_directories(base, ec);
#ifdef _WIN32
        const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
        static std::atomic<uint64_t> counter{0};
        std::random_device rd;
        std::mt19937_64 rng((static_cast<uint64_t>(rd()) << 32) ^
                            static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                            (static_cast<uint64_t>(pid) << 16));
        for (int attempt = 0; attempt < 256; ++attempt) {
            const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
            const uint64_t rnd = rng();
            std::ostringstream name;
            name << prefix << "_" << pid << "_" << seq << "_" << std::hex << rnd;
            const fs::path cand = base / name.str();
            ec.clear();
            if (fs::create_directory(cand, ec) && !ec) {
                path = cand;
                return;
            }
        }
    }

    ~UniqueTempDir() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }

    UniqueTempDir(const UniqueTempDir&) = delete;
    UniqueTempDir& operator=(const UniqueTempDir&) = delete;
};

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

// Deterministic stream words matching FORMAT.md conformance generator.
std::vector<uint32_t> det_words(const FitqCodeSpec& spec, int ring_vals, uint32_t salt = 0u) {
    const int n_steps = ring_vals / spec.V;
    int wc = 0, wf = 0;
    ring_word_counts(spec, n_steps, wc, wf);
    const int total = wc + wf;
    std::vector<uint32_t> w(static_cast<size_t>(total), 0u);
    for (int i = 0; i < total; ++i) {
        const std::string key = std::string("fitq20-golden:") + spec.name + ":" +
                                std::to_string(ring_vals) + ":" + std::to_string(i) +
                                (salt ? (":" + std::to_string(salt)) : "");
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

std::string f32_be_hex_str(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    char buf[9];
    std::snprintf(buf, sizeof(buf), "%08x", u);
    return std::string(buf);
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
        CHECK(is_v2_trellis_code(c), "is_v2_trellis_code true");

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
        CHECK(std::isfinite(y_u) && std::isfinite(y_s) && std::fabs(y_u - y_s) <= 1e-4f,
              "signed-i8 factored-centre dot equivalence");
    }

    // Independent known-answer vectors (KATs) for every FITQ 2.0 trellis code.
    // Derived independently from the FITQ 2.0 circular-ring bit-stream definition
    // using fixed input words w[i] = 0x13579BDF ^ (i * 0x9E3779B9) (pad bits zeroed),
    // verifying exact decoded bytes, full 256-byte tile SHA-256, and centered weighted
    // sum sum_i (256*q[i] - centre256) * ((i % 7) - 3) so a wrong decode or wrong centre
    // cannot pass by cancellation.
    struct KatEntry {
        FitqCode code;
        std::array<uint8_t, 8> first8;
        const char* tile_sha256;
        int64_t centered_dot256;
    };
    static constexpr KatEntry kKats[] = {
        {FitqCode::Fq0p5,  {  1,  3,  3,  0,  2,  2,  1,  0}, "9dbfc11db4a6ff581992a33894e2f99e1fa0406e7355e5269da01d8434dbe6c0",    3328LL},
        {FitqCode::Fq0p75, {  2,  1,  0,  1,  2,  2,  1,  2}, "5466ea0280392f575663f6de42b92ea45d0f2111441462f3e945e2c0550e3b2f",    -512LL},
        {FitqCode::Fq1,    {  9, 15,  4, 15, 10,  5,  6, 10}, "2149746b46c7acfa641130a5a29b5e029ea9fe1bf037a89d54347dbba538a868",  -45824LL},
        {FitqCode::Fq1p25, { 14, 11, 16, 17,  5,  6, 18, 15}, "f62062fcefc39f8a82f53b2ea78b64f0d808f0f032e14686f86f82461ef74107",  -54272LL},
        {FitqCode::Fq1p5,  { 25, 19, 16, 25, 23, 23, 17, 13}, "52a1a6b456fd17b59775f8b6fb66d53694129c330a1472d326e1c5ac218f0226",   39936LL},
        {FitqCode::Fq1p75, { 17, 26, 12, 16, 20, 17, 11, 17}, "149077e42615378e7c79108f234954e76c5b2742c64ce95af2aa00ca42e5619c",    2816LL},
        {FitqCode::Fq2,    { 30, 21, 15, 29, 18, 15, 24, 18}, "c200ae7107d8568b2dc14e209b1de8673acdc082f9877bbeaabd091967a47020",  -92416LL},
        {FitqCode::Fq2p5,  { 19, 26, 23, 29, 28, 12, 15, 17}, "509f4cc2624a4359dd53a34b8394d3fff2c832bf9ce8ff25cbb33405036cda63",  -49408LL},
        {FitqCode::Fq3,    { 27, 15,  7, 20, 25,  6, 13,  7}, "c007bcd5f56cc7e0bcf220fc0061e33f804b632c0bbfd9837f71abe53992f86f",  -75776LL},
        {FitqCode::Fq3p5,  { 28, 21, 25, 21, 22, 20, 22, 13}, "b8e8e9ced0418d6bc4da192a50f77f20ba164e7990c7544943972ce523e23165",  -14080LL},
        {FitqCode::Fq4,    { 42, 21, 15, 29, 30, 15, 24, 18}, "55262542e35d655a23ae4ac0db61aa99a5df1fef99f05fd01ee40ba6cd41ef4c",  -93440LL},
        {FitqCode::Fq4p5,  { 31, 30, 31, 41, 36, 20, 15, 29}, "2ee50310c9b6144742792c2bf2b2bdfdf179d034eb44a50424b5d9e3ae8519ff",  -57600LL},
        {FitqCode::Fq5,    {169, 84, 60,116, 79, 60,124,114}, "bb8926c0112490fde5b2feb81f797a0ecda6ce8cb236ae4c3223390d7cffdf0b", -419840LL},
        {FitqCode::Fq5p5,  { 72,114,128, 90,103, 56,111, 61}, "9ae64a3c38e0a44a23ad495f1732503ccaa8073a55575bba7795fb7117a768cc",  503552LL},
        {FitqCode::Fq6,    {165,105, 45, 90, 94, 75,113,120}, "d886c0e3e156077a216f5270e148bfaef39a6b58704952ffb366b9967d6744cb",  -29184LL},
    };
    for (const auto& kat : kKats) {
        const FitqCodeSpec* spec = code_spec(kat.code);
        CHECK(spec != nullptr, "KAT spec present");
        if (!spec) continue;
        const int n_steps = 256 / spec->V;
        int wc = 0, wf = 0;
        CHECK(ring_word_counts(*spec, n_steps, wc, wf), "KAT ring_word_counts");
        std::vector<uint32_t> words(static_cast<size_t>(spec->W), 0u);
        for (int i = 0; i < spec->W; ++i) {
            words[static_cast<size_t>(i)] = 0x13579BDFu ^ (static_cast<uint32_t>(i) * 0x9E3779B9u);
        }
        const int cpad = 32 * wc - n_steps * spec->kS_c;
        if (cpad > 0) words[static_cast<size_t>(wc - 1)] &= ~((1u << cpad) - 1u);
        CHECK(check_ring_pad_bits(*spec, words.data(), 256) == 0, "KAT pad check");
        uint8_t q[256]{};
        CHECK(decode_ring_u8(*spec, words.data(), 256, q), "KAT decode_ring_u8");
        for (size_t i = 0; i < 8; ++i) {
            CHECK(q[i] == kat.first8[i], "KAT first-8 byte exact match");
        }
        CHECK(sha256_hex(q, 256) == kat.tile_sha256, "KAT full 256-byte tile SHA-256 exact match");
        int64_t centered_dot256 = 0;
        for (int i = 0; i < 256; ++i) {
            centered_dot256 += (256LL * static_cast<int64_t>(q[i]) - static_cast<int64_t>(spec->centre256)) *
                               static_cast<int64_t>((i % 7) - 3);
        }
        CHECK(centered_dot256 == kat.centered_dot256, "KAT centered weighted sum matches spec");
    }

    // Legacy v1 and unknown code names MUST be refused by parse_code_v2
    for (const char* leg : {"", "plain8", "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "fq7"}) {
        CHECK(parse_code_v2(leg) == FitqCode::Unknown, "parse_code_v2 refuses non-v2 code");
    }
    CHECK(code_spec(FitqCode::Unknown) == nullptr, "code_spec(Unknown) is nullptr");
    CHECK(code_spec(FitqCode::Plain8) != nullptr && !is_v2_trellis_code(FitqCode::Plain8), "Plain8 spec present");

    // Short rings & pad-bit refusals (V=16 non-64 refused, non-zero coarse pad bits refused)
    const FitqCodeSpec* fq0p5 = code_spec(FitqCode::Fq0p5);
    const FitqCodeSpec* fq1p75 = code_spec(FitqCode::Fq1p75);
    {
        auto w64 = det_words(*fq0p5, 64);
        CHECK(check_ring_pad_bits(*fq0p5, w64.data(), 64) == 0, "fq0p5 ring 64 valid");
        CHECK(check_ring_pad_bits(*fq0p5, w64.data(), 32) < 0, "fq0p5 ring 32 refused (V=16 requires %64)");
        CHECK(check_ring_pad_bits(*fq0p5, nullptr, 64) < 0, "null words refused");
    }
    {
        auto w160 = det_words(*fq1p75, 160);
        CHECK(check_ring_pad_bits(*fq1p75, w160.data(), 160) == 0, "fq1p75 ring 160 valid");
        w160.back() |= 1u;
        CHECK(check_ring_pad_bits(*fq1p75, w160.data(), 160) < 0, "fq1p75 non-zero coarse pad bit refused");
    }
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

    // Invalid FWHT inputs refused
    float dummy[16]{};
    CHECK(!fwht_blocks_f32(dummy, dummy, 16, 12, nullptr, true), "non-pow2 FWHT block refused");
    CHECK(!fwht_blocks_f32(dummy, dummy, 16, 32, nullptr, true), "block > len FWHT refused");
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

struct SynthStPart {
    std::string st_name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
    uint64_t rel_begin = 0;
    uint64_t rel_end = 0;
};

struct BuiltShard {
    std::string filename;
    uint64_t data_offset = 0;
    uint64_t total_bytes = 0;
    std::string sha256;
};

BuiltShard write_aligned_safetensors(const fs::path& dir, const std::string& filename,
                                     std::vector<SynthStPart>& parts, bool align_16k = true) {
    uint64_t cursor = 0;
    for (auto& p : parts) {
        cursor = (cursor + 255ull) & ~255ull;
        p.rel_begin = cursor;
        p.rel_end = cursor + p.bytes.size();
        cursor = p.rel_end;
    }

    std::ostringstream hdr;
    hdr << "{";
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) hdr << ",";
        const auto& p = parts[i];
        hdr << "\"" << p.st_name << "\":{\"dtype\":\"" << p.dtype << "\",\"shape\":[";
        for (size_t j = 0; j < p.shape.size(); ++j) {
            if (j > 0) hdr << ",";
            hdr << p.shape[j];
        }
        hdr << "],\"data_offsets\":[" << p.rel_begin << "," << p.rel_end << "]}";
    }
    hdr << "}";
    std::string hdr_str = hdr.str();
    while ((8ull + hdr_str.size()) % 256ull != 0ull) hdr_str.push_back(' ');

    const uint64_t data_offset = 8ull + hdr_str.size();
    uint64_t total_bytes = data_offset + cursor;
    if (align_16k) {
        total_bytes = (total_bytes + 16383ull) & ~16383ull;
    }

    std::vector<uint8_t> img(static_cast<size_t>(total_bytes), 0u);
    const uint64_t hlen = hdr_str.size();
    std::memcpy(img.data(), &hlen, 8);
    std::memcpy(img.data() + 8, hdr_str.data(), hdr_str.size());
    for (const auto& p : parts) {
        if (!p.bytes.empty()) {
            std::memcpy(img.data() + data_offset + p.rel_begin, p.bytes.data(), p.bytes.size());
        }
    }

    std::ofstream out(dir / filename, std::ios::binary);
    out.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
    out.close();

    BuiltShard bs;
    bs.filename = filename;
    bs.data_offset = data_offset;
    bs.total_bytes = total_bytes;
    bs.sha256 = sha256_hex(img.data(), img.size());
    return bs;
}

void test_synthetic_v2_archive_rowtable_and_errors() {
    UniqueTempDir tmp_guard("tundra_fitq2_self_test");
    CHECK(!tmp_guard.path.empty(), "create unique temp dir");
    if (tmp_guard.path.empty()) return;
    const fs::path& tmp_dir = tmp_guard.path;
    std::error_code ec;

    // Prepare payload bytes for every FITQ 2.0 tensor kind:
    //   1. L0.in: signs [128] (4 u32)
    //   2. model.layers.0.proj.weight: packed fq4 [32, 128], rot_in=128, rot_out=32
    //   3. model.layers.0.plain.weight: plain8 [16, 128], rot_in=128, rot_out=1
    //   4. model.embed.weight: int8row [8, 64]
    //   5. model.ple.weight: packedrow fq3 [6, 256]
    //   6. model.norm.weight: exact F32 [32]
    const uint32_t sign_in_words[4] = {0xA55A3C19u, 0x13579BDFu, 0x2468ACE0u, 0xF0E1D2C3u};
    const uint32_t sign_out_word[1] = {0x5A3C96F1u};

    const FitqCodeSpec* fq4 = code_spec(FitqCode::Fq4);
    const FitqCodeSpec* fq3 = code_spec(FitqCode::Fq3);
    CHECK(fq4 != nullptr && fq3 != nullptr, "fq4 and fq3 specs present");

    const size_t N_p = 32, K_p = 128;
    const size_t n_tiles = (N_p / 16) * (K_p / 16);
    std::vector<uint32_t> packed_streams;
    packed_streams.reserve(n_tiles * static_cast<size_t>(fq4->W));
    for (size_t t = 0; t < n_tiles; ++t) {
        auto tw = det_words(*fq4, 256, static_cast<uint32_t>(t + 1));
        packed_streams.insert(packed_streams.end(), tw.begin(), tw.end());
    }
    std::vector<float> packed_srow(N_p);
    for (size_t r = 0; r < N_p; ++r) packed_srow[r] = 0.05f + 0.01f * static_cast<float>(r);
    const float unit_val = 0.125f;

    const size_t N_pl = 16, K_pl = 128;
    std::vector<uint8_t> plain_u8(N_pl * K_pl);
    for (size_t i = 0; i < plain_u8.size(); ++i) plain_u8[i] = static_cast<uint8_t>((i * 29 + 11) & 0xFFu);
    std::vector<float> plain_srow(N_pl);
    for (size_t r = 0; r < N_pl; ++r) plain_srow[r] = 0.02f + 0.005f * static_cast<float>(r);

    const size_t R_i8 = 8, D_i8 = 64;
    std::vector<uint8_t> i8_u8(R_i8 * D_i8);
    for (size_t i = 0; i < i8_u8.size(); ++i) i8_u8[i] = static_cast<uint8_t>((i * 37 + 7) & 0xFFu);
    std::vector<uint16_t> i8_sc(R_i8);
    for (size_t r = 0; r < R_i8; ++r) i8_sc[r] = f32_to_f16(0.01f * static_cast<float>(r + 1));

    const size_t R_pr = 6, D_pr = 256;
    const size_t pr_row_w = packedrow_row_words(*fq3, D_pr);
    CHECK(pr_row_w == static_cast<size_t>(fq3->W), "packedrow_row_words for d=256 equals W");
    std::vector<uint32_t> pr_streams;
    pr_streams.reserve(R_pr * pr_row_w);
    for (size_t r = 0; r < R_pr; ++r) {
        auto rw = det_words(*fq3, 256, static_cast<uint32_t>(100 + r));
        pr_streams.insert(pr_streams.end(), rw.begin(), rw.end());
    }
    std::vector<uint16_t> pr_sc(R_pr);
    for (size_t r = 0; r < R_pr; ++r) pr_sc[r] = f32_to_f16(0.03f * static_cast<float>(r + 1));

    std::vector<float> norm_f32(32);
    for (size_t i = 0; i < 32; ++i) norm_f32[i] = 1.0f + 0.025f * static_cast<float>(i);

    auto as_bytes = [](const auto* ptr, size_t count) {
        std::vector<uint8_t> b(count * sizeof(*ptr));
        std::memcpy(b.data(), ptr, b.size());
        return b;
    };

    std::vector<SynthStPart> parts;
    parts.push_back({"L0.in.bits", "U32", {4}, as_bytes(sign_in_words, 4)});
    parts.push_back({"model.layers.0.proj.weight.out_signs", "U32", {1}, as_bytes(sign_out_word, 1)});
    parts.push_back({"model.layers.0.proj.weight.s_row", "F32", {N_p}, as_bytes(packed_srow.data(), N_p)});
    parts.push_back({"model.layers.0.proj.weight.streams", "U32", {K_p / 16, N_p / 16, static_cast<uint64_t>(fq4->W)},
                     as_bytes(packed_streams.data(), packed_streams.size())});
    parts.push_back({"model.layers.0.plain.weight.s_row", "F32", {N_pl}, as_bytes(plain_srow.data(), N_pl)});
    parts.push_back({"model.layers.0.plain.weight.u8", "U8", {N_pl, K_pl}, plain_u8});
    parts.push_back({"model.embed.weight.scale", "F16", {R_i8}, as_bytes(i8_sc.data(), R_i8)});
    parts.push_back({"model.embed.weight.u8", "U8", {R_i8, D_i8}, i8_u8});
    parts.push_back({"model.ple.weight.scale", "F16", {R_pr}, as_bytes(pr_sc.data(), R_pr)});
    parts.push_back({"model.ple.weight.streams", "U32", {R_pr, pr_row_w},
                     as_bytes(pr_streams.data(), pr_streams.size())});
    parts.push_back({"model.norm.weight.data", "F32", {32}, as_bytes(norm_f32.data(), 32)});

    const BuiltShard sh = write_aligned_safetensors(tmp_dir, "model-00001-of-00001.safetensors", parts, true);

    // Compute per-tensor sha256 (concatenation of parts sorted by logical part name)
    auto hash_concat = [](const std::vector<std::vector<uint8_t>>& vecs) {
        std::vector<uint8_t> all;
        for (const auto& v : vecs) all.insert(all.end(), v.begin(), v.end());
        return sha256_hex(all.data(), all.size());
    };
    const std::string h_signs  = hash_concat({parts[0].bytes});
    const std::string h_packed = hash_concat({parts[1].bytes, parts[2].bytes, parts[3].bytes});  // out_signs, s_row, streams
    const std::string h_plain  = hash_concat({parts[4].bytes, parts[5].bytes});                  // s_row, u8
    const std::string h_embed  = hash_concat({parts[6].bytes, parts[7].bytes});                  // scale, u8
    const std::string h_ple    = hash_concat({parts[8].bytes, parts[9].bytes});                  // scale, streams
    const std::string h_norm   = hash_concat({parts[10].bytes});                                 // data

    const std::string unit_hex = f32_be_hex_str(unit_val);
    const std::string w_preimage =
        "{\"tensor_sha256\":{"
        "\"L0.in\":\"" + h_signs + "\","
        "\"model.embed.weight\":\"" + h_embed + "\","
        "\"model.layers.0.plain.weight\":\"" + h_plain + "\","
        "\"model.layers.0.proj.weight\":\"" + h_packed + "\","
        "\"model.norm.weight\":\"" + h_norm + "\","
        "\"model.ple.weight\":\"" + h_ple + "\""
        "},\"tensors\":{"
        "\"L0.in\":{\"block\":128,\"kind\":\"signs\",\"layer\":0,\"n\":128,\"role\":\"signs\",\"shape\":[128]},"
        "\"model.embed.weight\":{\"kind\":\"int8row\",\"layer\":-1,\"role\":\"embed\",\"shape\":[8,64]},"
        "\"model.layers.0.plain.weight\":{\"kind\":\"plain8\",\"layer\":0,\"role\":\"attn\",\"rot_in\":128,\"rot_out\":1,\"shape\":[16,128],\"sign_in\":\"L0.in\"},"
        "\"model.layers.0.proj.weight\":{\"code\":\"fq4\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,\"role\":\"attn\",\"rot_in\":128,\"rot_out\":32,\"shape\":[32,128],\"sign_in\":\"L0.in\",\"tile_order\":\"input_major\",\"unit\":\"" + unit_hex + "\"},"
        "\"model.norm.weight\":{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norm\",\"shape\":[32]},"
        "\"model.ple.weight\":{\"code\":\"fq3\",\"effort\":\"1x\",\"kind\":\"packedrow\",\"layer\":-1,\"role\":\"ple\",\"shape\":[6,256],\"unit\":\"" + unit_hex + "\"}"
        "}}";
    const std::string weights_sha = sha256_hex(w_preimage.data(), w_preimage.size());

    const std::string zero_sig(64, '0');
    auto make_manifest = [&](const std::string& sig, const std::string& wsha,
                             const BuiltShard& shard_info) {
        std::ostringstream m;
        m << "{"
          << "\"format\":\"FITQ\","
          << "\"meta\":{"
          << "\"a8_block_size\":128,"
          << "\"model\":{\"model_type\":\"fitq_unit_test\"},"
          << "\"names\":{\"embedding\":\"model.embed.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.layers.\"},"
          << "\"partial\":null,"
          << "\"shards\":[{\"bytes\":" << shard_info.total_bytes
          << ",\"data_offset\":" << shard_info.data_offset
          << ",\"file\":\"" << shard_info.filename
          << "\",\"sha256\":\"" << shard_info.sha256 << "\"}],"
          << "\"signature\":\"" << sig << "\","
          << "\"snapshot\":\"2.0\","
          << "\"tensor_sha256\":{"
          << "\"L0.in\":\"" << h_signs << "\","
          << "\"model.embed.weight\":\"" << h_embed << "\","
          << "\"model.layers.0.plain.weight\":\"" << h_plain << "\","
          << "\"model.layers.0.proj.weight\":\"" << h_packed << "\","
          << "\"model.norm.weight\":\"" << h_norm << "\","
          << "\"model.ple.weight\":\"" << h_ple << "\""
          << "},"
          << "\"weights_sha256\":\"" << wsha << "\""
          << "},"
          << "\"tensors\":{"
          << "\"L0.in\":{\"block\":128,\"kind\":\"signs\",\"layer\":0,\"n\":128,\"parts\":{\"bits\":\"L0.in.bits\"},\"role\":\"signs\",\"shape\":[128],\"shard\":0},"
          << "\"model.embed.weight\":{\"kind\":\"int8row\",\"layer\":-1,\"parts\":{\"scale\":\"model.embed.weight.scale\",\"u8\":\"model.embed.weight.u8\"},\"role\":\"embed\",\"shape\":[8,64],\"shard\":0},"
          << "\"model.layers.0.plain.weight\":{\"kind\":\"plain8\",\"layer\":0,\"parts\":{\"s_row\":\"model.layers.0.plain.weight.s_row\",\"u8\":\"model.layers.0.plain.weight.u8\"},\"role\":\"attn\",\"rot_in\":128,\"rot_out\":1,\"shape\":[16,128],\"shard\":0,\"sign_in\":\"L0.in\"},"
          << "\"model.layers.0.proj.weight\":{\"code\":\"fq4\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,\"parts\":{\"out_signs\":\"model.layers.0.proj.weight.out_signs\",\"s_row\":\"model.layers.0.proj.weight.s_row\",\"streams\":\"model.layers.0.proj.weight.streams\"},\"role\":\"attn\",\"rot_in\":128,\"rot_out\":32,\"shape\":[32,128],\"shard\":0,\"sign_in\":\"L0.in\",\"tile_order\":\"input_major\",\"unit\":0.125},"
          << "\"model.norm.weight\":{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{\"data\":\"model.norm.weight.data\"},\"role\":\"norm\",\"shape\":[32],\"shard\":0},"
          << "\"model.ple.weight\":{\"code\":\"fq3\",\"effort\":\"1x\",\"kind\":\"packedrow\",\"layer\":-1,\"parts\":{\"scale\":\"model.ple.weight.scale\",\"streams\":\"model.ple.weight.streams\"},\"role\":\"ple\",\"shape\":[6,256],\"shard\":0,\"unit\":0.125}"
          << "},"
          << "\"tile_order\":\"input_major\","
          << "\"version\":2"
          << "}";
        return m.str();
    };

    const std::string unsigned_mf = make_manifest(zero_sig, weights_sha, sh);
    const std::string real_sig = sha256_hex(unsigned_mf.data(), unsigned_mf.size());
    const std::string signed_mf = make_manifest(real_sig, weights_sha, sh);

    const fs::path mf_path = tmp_dir / "fitq_manifest.json";
    {
        std::ofstream f(mf_path, std::ios::binary);
        f.write(signed_mf.data(), static_cast<std::streamsize>(signed_mf.size()));
    }

    // 1. Probe (both directory and explicit manifest file, literal and \uXXXX escaped JSON strings)
    FitqProbeResult pr;
    CHECK(probe_fitq_path(tmp_dir.string(), pr), "probe_fitq_path directory");
    CHECK(pr.is_fitq && pr.version == 2u && pr.model_type == "fitq_unit_test", "probe v2 metadata");
    CHECK(probe_fitq_path(mf_path.string(), pr) && pr.version == 2u, "probe_fitq_path manifest file");

    // 1b. Equivalent escaped JSON string spellings MUST decode identically in probe and full reader
    {
        UniqueTempDir esc_guard("tundra_fitq2_escape_test");
        CHECK(!esc_guard.path.empty(), "create unique escape test temp dir");
        if (!esc_guard.path.empty()) {
            const fs::path esc_sh = esc_guard.path / sh.filename;
            fs::copy_file(tmp_dir / sh.filename, esc_sh, ec);
            // Replace literal "FITQ" -> "F\u0049TQ", "fitq_unit_test" -> "qwen4\u005fexp", and escape "format" key
            std::string esc_mf = unsigned_mf;
            auto replace_first = [](std::string& s, const std::string& from, const std::string& to) {
                const size_t p = s.find(from);
                if (p != std::string::npos) s.replace(p, from.size(), to);
            };
            replace_first(esc_mf, "\"format\":\"FITQ\"", "\"\\u0066ormat\":\"F\\u0049TQ\"");
            replace_first(esc_mf, "\"model_type\":\"fitq_unit_test\"", "\"model_type\":\"qwen4\\u005fexp\"");
            const fs::path esc_mf_path = esc_guard.path / "fitq_manifest.json";
            {
                std::ofstream ef(esc_mf_path, std::ios::binary);
                ef.write(esc_mf.data(), static_cast<std::streamsize>(esc_mf.size()));
            }
            FitqProbeResult epr;
            CHECK(probe_fitq_path(esc_guard.path.string(), epr), "probe accepts escaped F\\u0049TQ and \\u0066ormat");
            CHECK(epr.is_fitq && epr.version == 2u && epr.model_type == "qwen4_exp",
                  "probe decodes qwen4\\u005fexp to qwen4_exp");

            FitqArchive ear;
            FitqOpenOptions eopts;
            eopts.verify_signature = false;
            eopts.verify_weights_sha256 = true;
            eopts.verify_alignment = true;
            eopts.verify_all_tensors = false;
            std::string eerr;
            CHECK(ear.open(esc_guard.path.string(), eerr, eopts), "full reader opens escaped manifest");
            CHECK(ear.model().model_type == epr.model_type && ear.model().model_type == "qwen4_exp",
                  "probe and full reader agree on escaped model_type");

            // Invalid \u escape in format/model_type must fail both probe and full reader
            std::string bad_esc = unsigned_mf;
            replace_first(bad_esc, "\"fitq_unit_test\"", "\"qwen4\\u00ZZexp\"");
            {
                std::ofstream bf(esc_mf_path, std::ios::binary | std::ios::trunc);
                bf.write(bad_esc.data(), static_cast<std::streamsize>(bad_esc.size()));
            }
            FitqProbeResult bpr;
            FitqArchive bar;
            CHECK(!probe_fitq_path(esc_guard.path.string(), bpr) || bpr.model_type.empty(),
                  "probe rejects invalid \\u escape in model_type");
            CHECK(!bar.open(esc_guard.path.string(), eerr, eopts), "full reader rejects invalid \\u escape");

            // Direct shared decoder check: surrogate pair + literal vs escaped equivalence
            std::string dec_a, dec_b;
            size_t pa = 0, pb = 0;
            CHECK(decode_json_string("\"F\\u0049TQ:qwen4\\u005fexp\"", pa, &dec_a) && dec_a == "FITQ:qwen4_exp",
                  "decode_json_string decodes \\u0049 and \\u005f");
            CHECK(decode_json_string("\"\\uD83D\\uDE00\"", pb, &dec_b) && dec_b == "\xF0\x9F\x98\x80",
                  "decode_json_string decodes UTF-16 surrogate pair");
            size_t pbad = 0;
            CHECK(!decode_json_string("\"\\uD800\"", pbad, &dec_a),
                  "decode_json_string refuses unpaired surrogate");
        }
    }

    // 2. Open with full integrity checks (signature + weights_sha256 + alignment + all tensors)
    FitqArchive ar;
    FitqOpenOptions opts;
    opts.verify_signature = true;
    opts.verify_weights_sha256 = true;
    opts.verify_alignment = true;
    opts.verify_all_tensors = true;
    std::string err;
    if (!ar.open(tmp_dir.string(), err, opts)) {
        std::fprintf(stderr, "FAIL synthetic open: %s\n", err.c_str());
        ++g_failures;
        return;
    }
    CHECK(ar.version() == 2u && ar.a8_block_size() == 128u && ar.tensors().size() == 6u, "archive opened");

    // 3. Decode every tensor and verify linear_forward_ref_f32 vs unrotated FP32 matmul
    std::vector<float> w_proj, w_plain, w_embed, w_ple, w_norm;
    CHECK(ar.decode_tensor_f32("model.layers.0.proj.weight", w_proj, err) && w_proj.size() == N_p * K_p, "decode packed");
    CHECK(ar.decode_tensor_f32("model.layers.0.plain.weight", w_plain, err) && w_plain.size() == N_pl * K_pl, "decode plain8");
    CHECK(ar.decode_tensor_f32("model.embed.weight", w_embed, err) && w_embed.size() == R_i8 * D_i8, "decode int8row");
    CHECK(ar.decode_tensor_f32("model.ple.weight", w_ple, err) && w_ple.size() == R_pr * D_pr, "decode packedrow");
    CHECK(ar.decode_tensor_f32("model.norm.weight", w_norm, err) && w_norm.size() == 32, "decode exact F32");
    for (size_t i = 0; i < 32; ++i) {
        CHECK(w_norm[i] == norm_f32[i], "exact F32 roundtrip bit-exact");
    }

    // linear_forward_ref_f32 (rot_in=128, rot_out=32, M=3) matches dense unrotated W * X within A8 noise
    const size_t M = 3;
    std::vector<float> X(M * K_p), Y_ref(M * N_p), Y_dense(M * N_p, 0.0f);
    for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.17f + 0.3f);
    CHECK(linear_forward_ref_f32(*fq4, packed_streams.data(), packed_srow.data(), unit_val, TileOrder::InputMajor,
                                 M, N_p, K_p, 128, sign_in_words, 32, sign_out_word, 128, X.data(), Y_ref.data()),
          "linear_forward_ref_f32 packed");
    float max_y = 0.0f, max_diff = 0.0f;
    for (size_t m = 0; m < M; ++m) {
        for (size_t r = 0; r < N_p; ++r) {
            double acc = 0.0;
            for (size_t c = 0; c < K_p; ++c) acc += static_cast<double>(w_proj[r * K_p + c]) * X[m * K_p + c];
            Y_dense[m * N_p + r] = static_cast<float>(acc);
            CHECK(std::isfinite(Y_ref[m * N_p + r]) && std::isfinite(Y_dense[m * N_p + r]),
                  "linear_forward_ref_f32 outputs finite");
            max_y = std::max(max_y, std::fabs(Y_dense[m * N_p + r]));
            max_diff = std::max(max_diff, std::fabs(Y_ref[m * N_p + r] - Y_dense[m * N_p + r]));
        }
    }
    CHECK(std::isfinite(max_diff) && max_diff < 0.05f * max_y + 1e-3f,
          "linear_forward_ref_f32 matches unrotated FP32 matmul within A8 tolerance");

    // 4. FitqRowTable in both Mmap and Direct modes on int8row and packedrow
    for (FitqTableIoMode mode : {FitqTableIoMode::Mmap, FitqTableIoMode::Direct}) {
        FitqRowTable tbl_i8;
        CHECK(tbl_i8.open(ar, {"model.embed.weight"}, mode, err), "FitqRowTable open int8row");
        CHECK(tbl_i8.total_rows() == R_i8 && tbl_i8.row_dim() == D_i8, "FitqRowTable int8row dims");
        const uint64_t idx[3] = {0, 3, 7};
        tbl_i8.prefetch_rows_async(idx, 3);
        std::vector<float> rows_out(3 * D_i8);
        CHECK(tbl_i8.read_rows_f32(idx, 3, rows_out.data(), err), "FitqRowTable read_rows_f32 int8row");
        for (size_t k = 0; k < 3; ++k) {
            for (size_t j = 0; j < D_i8; ++j) {
                CHECK(rows_out[k * D_i8 + j] == w_embed[static_cast<size_t>(idx[k]) * D_i8 + j],
                      "FitqRowTable int8row exact match");
            }
        }
        std::vector<float> oob(D_i8);
        CHECK(!tbl_i8.read_row_f32(R_i8, oob.data(), err), "FitqRowTable refuses out-of-range row");

        FitqRowTable tbl_pr;
        CHECK(tbl_pr.open(ar, {"model.ple.weight"}, mode, err), "FitqRowTable open packedrow");
        std::vector<float> r_pr(D_pr);
        CHECK(tbl_pr.read_row_f32(4, r_pr.data(), err), "FitqRowTable read_row_f32 packedrow");
        for (size_t j = 0; j < D_pr; ++j) {
            CHECK(r_pr[j] == w_ple[4 * D_pr + j], "FitqRowTable packedrow exact match");
        }
    }
    ar.close();

    // 5. Error-path & malformed-input tests
    // 5a. Corrupt meta.signature
    {
        std::string bad_sig = real_sig;
        bad_sig[0] = (bad_sig[0] == '0') ? '1' : '0';
        const std::string bad_mf = make_manifest(bad_sig, weights_sha, sh);
        std::ofstream f(mf_path, std::ios::binary | std::ios::trunc);
        f.write(bad_mf.data(), static_cast<std::streamsize>(bad_mf.size()));
        f.close();
        FitqArchive bad;
        CHECK(!bad.open(tmp_dir.string(), err, opts), "corrupt meta.signature refused");
    }

    // 5b. Corrupt meta.weights_sha256 (even with re-signed manifest)
    {
        std::string bad_wsha = weights_sha;
        bad_wsha[0] = (bad_wsha[0] == 'a') ? 'b' : 'a';
        const std::string u = make_manifest(zero_sig, bad_wsha, sh);
        const std::string s = make_manifest(sha256_hex(u.data(), u.size()), bad_wsha, sh);
        std::ofstream f(mf_path, std::ios::binary | std::ios::trunc);
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
        f.close();
        FitqArchive bad;
        CHECK(!bad.open(tmp_dir.string(), err, opts), "corrupt meta.weights_sha256 refused");
    }

    // 5c. Restore valid manifest, flip 1 byte in shard payload -> tensor_sha256 fails
    {
        std::ofstream f(mf_path, std::ios::binary | std::ios::trunc);
        f.write(signed_mf.data(), static_cast<std::streamsize>(signed_mf.size()));
        f.close();
        const fs::path sh_path = tmp_dir / sh.filename;
        std::fstream sf(sh_path, std::ios::in | std::ios::out | std::ios::binary);
        sf.seekg(static_cast<std::streamoff>(sh.data_offset));
        char b = 0;
        sf.read(&b, 1);
        b ^= 0x01;
        sf.seekp(static_cast<std::streamoff>(sh.data_offset));
        sf.write(&b, 1);
        sf.close();
        FitqArchive bad;
        CHECK(!bad.open(tmp_dir.string(), err, opts), "1-bit shard corruption refused by verify_all_tensors");
    }

    // 5d. Missing shard file refused
    {
        fs::remove(tmp_dir / sh.filename, ec);
        FitqArchive bad;
        CHECK(!bad.open(tmp_dir.string(), err, opts), "missing shard file refused");
    }

    // 5e. Malformed JSON refused
    {
        std::ofstream f(mf_path, std::ios::binary | std::ios::trunc);
        f << "{\"format\":\"FITQ\",\"version\":2,";
        f.close();
        FitqArchive bad;
        CHECK(!bad.open(tmp_dir.string(), err, opts), "malformed JSON manifest refused");
    }

    // 5f. Legacy FITQ 1.0 binary container (.fitq) cleanly refused
    {
        const fs::path v1_path = tmp_dir / "legacy.fitq";
        std::ofstream f(v1_path, std::ios::binary);
        const std::string v1_hdr = "{\"format\":\"FITQ\",\"version\":1,\"tensors\":{}}";
        f.write("FITQ", 4);
        const uint32_t ver = 1u;
        const uint64_t hlen = v1_hdr.size();
        f.write(reinterpret_cast<const char*>(&ver), 4);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(v1_hdr.data(), static_cast<std::streamsize>(v1_hdr.size()));
        f.close();
        FitqProbeResult v1_pr;
        CHECK(!probe_fitq_path(v1_path.string(), v1_pr), "legacy FITQ 1.0 .fitq refused by probe_fitq_path");
        FitqArchive v1_ar;
        CHECK(!v1_ar.open(v1_path.string(), err, opts), "legacy FITQ 1.0 .fitq refused by FitqArchive::open");
    }

    // 5g. Non-existent path refused
    {
        FitqArchive missing;
        CHECK(!missing.open((tmp_dir / "does_not_exist").string(), err, opts), "non-existent path refused");
    }
}

void test_output_mask_feature() {
    UniqueTempDir tmp_guard("tundra_fitq2_outmask_test");
    CHECK(!tmp_guard.path.empty(), "create unique output_mask temp dir");
    if (tmp_guard.path.empty()) return;
    const fs::path& tmp_dir = tmp_guard.path;

    const FitqCodeSpec* fq4 = code_spec(FitqCode::Fq4);
    CHECK(fq4 != nullptr, "fq4 spec present for output_mask test");
    if (!fq4) return;

    static constexpr size_t N = 32, K = 128;
    const uint32_t sign_in_words[4] = {0xA55A3C19u, 0x13579BDFu, 0x2468ACE0u, 0xF0E1D2C3u};
    const uint32_t sign_out_word[1] = {0x5A3C96F1u};
    const size_t n_tiles = (N / 16) * (K / 16);
    std::vector<uint32_t> packed_streams;
    packed_streams.reserve(n_tiles * static_cast<size_t>(fq4->W));
    for (size_t t = 0; t < n_tiles; ++t) {
        auto tw = det_words(*fq4, 256, static_cast<uint32_t>(500 + t));
        packed_streams.insert(packed_streams.end(), tw.begin(), tw.end());
    }
    std::vector<float> srow(N);
    for (size_t r = 0; r < N; ++r) srow[r] = 0.04f + 0.01f * static_cast<float>(r);
    const float unit_val = 0.125f;

    std::vector<uint8_t> mask_u8(N, 1u);
    uint32_t expected_mask_word = 0u;
    for (size_t r = 0; r < N; ++r) {
        mask_u8[r] = ((r % 3 == 0) || (r == 17) || (r == 31)) ? 0u : 1u;
        if (mask_u8[r]) expected_mask_word |= (1u << r);
    }

    auto as_bytes = [](const auto* ptr, size_t count) {
        std::vector<uint8_t> b(count * sizeof(*ptr));
        std::memcpy(b.data(), ptr, b.size());
        return b;
    };
    auto hash_concat = [](const std::vector<std::vector<uint8_t>>& vecs) {
        std::vector<uint8_t> all;
        for (const auto& v : vecs) all.insert(all.end(), v.begin(), v.end());
        return sha256_hex(all.data(), all.size());
    };

    std::vector<SynthStPart> parts;
    parts.push_back({"L0.in.bits", "U32", {4}, as_bytes(sign_in_words, 4)});
    parts.push_back({"model.layers.0.mlp.w1.pre_mask.out_signs", "U32", {1}, as_bytes(sign_out_word, 1)});
    parts.push_back({"model.layers.0.mlp.w1.pre_mask.s_row", "F32", {N}, as_bytes(srow.data(), N)});
    parts.push_back({"model.layers.0.mlp.w1.pre_mask.streams", "U32", {K / 16, N / 16, static_cast<uint64_t>(fq4->W)},
                     as_bytes(packed_streams.data(), packed_streams.size())});
    parts.push_back({"model.layers.0.mlp.w1.output_mask.data", "U8", {N}, mask_u8});

    const BuiltShard sh = write_aligned_safetensors(tmp_dir, "model-00001-of-00001.safetensors", parts, true);
    const std::string h_signs = hash_concat({parts[0].bytes});
    const std::string h_w1 = hash_concat({parts[1].bytes, parts[2].bytes, parts[3].bytes});
    const std::string h_mask = hash_concat({parts[4].bytes});
    const std::string unit_hex = f32_be_hex_str(unit_val);
    const std::string w_preimage =
        "{\"tensor_sha256\":{"
        "\"L0.in\":\"" + h_signs + "\","
        "\"model.layers.0.mlp.w1.output_mask\":\"" + h_mask + "\","
        "\"model.layers.0.mlp.w1.pre_mask\":\"" + h_w1 + "\""
        "},\"tensors\":{"
        "\"L0.in\":{\"block\":128,\"kind\":\"signs\",\"layer\":0,\"n\":128,\"role\":\"signs\",\"shape\":[128]},"
        "\"model.layers.0.mlp.w1.output_mask\":{\"dtype\":\"U8\",\"kind\":\"exact\",\"layer\":0,\"role\":\"mlp\",\"shape\":[32]},"
        "\"model.layers.0.mlp.w1.pre_mask\":{\"code\":\"fq4\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,\"role\":\"mlp\",\"rot_in\":128,\"rot_out\":32,\"shape\":[32,128],\"sign_in\":\"L0.in\",\"tile_order\":\"input_major\",\"unit\":\"" + unit_hex + "\"}"
        "}}";
    const std::string weights_sha = sha256_hex(w_preimage.data(), w_preimage.size());
    const std::string zero_sig(64, '0');

    auto make_mask_manifest = [&](const std::string& sig, const std::string& req_feat_json,
                                  bool include_mask_tensor, bool include_pre_mask,
                                  bool include_collision, uint64_t mask_shape_n = 32) {
        std::ostringstream m;
        m << "{"
          << "\"format\":\"FITQ\","
          << "\"meta\":{"
          << "\"a8_block_size\":128,"
          << "\"model\":{\"model_type\":\"fitq_mask_test\"},"
          << "\"names\":{\"embedding\":\"model.embed.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.layers.\"},"
          << "\"partial\":null,";
        if (!req_feat_json.empty()) {
            m << "\"required_features\":" << req_feat_json << ",";
        }
        m << "\"shards\":[{\"bytes\":" << sh.total_bytes
          << ",\"data_offset\":" << sh.data_offset
          << ",\"file\":\"" << sh.filename
          << "\",\"sha256\":\"" << sh.sha256 << "\"}],"
          << "\"signature\":\"" << sig << "\","
          << "\"snapshot\":\"2.0\","
          << "\"tensor_sha256\":{"
          << "\"L0.in\":\"" << h_signs << "\"";
        if (include_collision) {
            m << ",\"model.layers.0.mlp.w1\":\"" << h_w1 << "\"";
        }
        if (include_mask_tensor) {
            m << ",\"model.layers.0.mlp.w1.output_mask\":\"" << h_mask << "\"";
        }
        if (include_pre_mask) {
            m << ",\"model.layers.0.mlp.w1.pre_mask\":\"" << h_w1 << "\"";
        }
        m << "},"
          << "\"weights_sha256\":\"" << weights_sha << "\""
          << "},"
          << "\"tensors\":{"
          << "\"L0.in\":{\"block\":128,\"kind\":\"signs\",\"layer\":0,\"n\":128,\"parts\":{\"bits\":\"L0.in.bits\"},\"role\":\"signs\",\"shape\":[128],\"shard\":0}";
        if (include_collision) {
            m << ",\"model.layers.0.mlp.w1\":{\"code\":\"fq4\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,"
              << "\"parts\":{\"out_signs\":\"model.layers.0.mlp.w1.pre_mask.out_signs\",\"s_row\":\"model.layers.0.mlp.w1.pre_mask.s_row\",\"streams\":\"model.layers.0.mlp.w1.pre_mask.streams\"},"
              << "\"role\":\"mlp\",\"rot_in\":128,\"rot_out\":32,\"shape\":[32,128],\"shard\":0,\"sign_in\":\"L0.in\",\"tile_order\":\"input_major\",\"unit\":0.125}";
        }
        if (include_mask_tensor) {
            m << ",\"model.layers.0.mlp.w1.output_mask\":{\"dtype\":\"U8\",\"kind\":\"exact\",\"layer\":0,"
              << "\"parts\":{\"data\":\"model.layers.0.mlp.w1.output_mask.data\"},\"role\":\"mlp\",\"shape\":[" << mask_shape_n << "],\"shard\":0}";
        }
        if (include_pre_mask) {
            m << ",\"model.layers.0.mlp.w1.pre_mask\":{\"code\":\"fq4\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,"
              << "\"parts\":{\"out_signs\":\"model.layers.0.mlp.w1.pre_mask.out_signs\",\"s_row\":\"model.layers.0.mlp.w1.pre_mask.s_row\",\"streams\":\"model.layers.0.mlp.w1.pre_mask.streams\"},"
              << "\"role\":\"mlp\",\"rot_in\":128,\"rot_out\":32,\"shape\":[32,128],\"shard\":0,\"sign_in\":\"L0.in\",\"tile_order\":\"input_major\",\"unit\":0.125}";
        }
        m << "},\"tile_order\":\"input_major\",\"version\":2}";
        return m.str();
    };

    const std::string u_mf = make_mask_manifest(zero_sig, "[\"output_mask\"]", true, true, false);
    const std::string sig = sha256_hex(u_mf.data(), u_mf.size());
    const std::string s_mf = make_mask_manifest(sig, "[\"output_mask\"]", true, true, false);
    const fs::path mf_path = tmp_dir / "fitq_manifest.json";
    {
        std::ofstream f(mf_path, std::ios::binary);
        f.write(s_mf.data(), static_cast<std::streamsize>(s_mf.size()));
    }

    FitqArchive ar;
    FitqOpenOptions opts;
    opts.verify_signature = true;
    opts.verify_weights_sha256 = true;
    opts.verify_alignment = true;
    opts.verify_all_tensors = true;
    std::string err;
    if (!ar.open(tmp_dir.string(), err, opts)) {
        std::fprintf(stderr, "FAIL output_mask valid open: %s\n", err.c_str());
        ++g_failures;
        return;
    }
    CHECK(ar.has_required_feature("output_mask"), "has_required_feature(output_mask)");
    const FitqTensor* tc = ar.find_canonical("model.layers.0.mlp.w1");
    CHECK(tc != nullptr && tc->name == "model.layers.0.mlp.w1.pre_mask", "find_canonical resolves .pre_mask");
    CHECK(tc != nullptr && tc->output_mask == "model.layers.0.mlp.w1.output_mask", "tensor.output_mask linked");

    std::vector<uint32_t> mask_bits;
    CHECK(tc != nullptr && ar.read_output_mask_bits(*tc, mask_bits, err), "read_output_mask_bits succeeds");
    CHECK(mask_bits.size() == 1u && mask_bits[0] == expected_mask_word, "mask_bits exact LSB-first match");

    // Canonical decode_tensor_f32 applies output_mask to zero masked rows; raw .pre_mask returns unmasked weights
    std::vector<float> w_canon, w_pre, w_unmasked_rot(N * K), w_unmasked(N * K);
    CHECK(ar.decode_tensor_f32("model.layers.0.mlp.w1", w_canon, err), "decode_tensor_f32 canonical");
    CHECK(ar.decode_tensor_f32("model.layers.0.mlp.w1.pre_mask", w_pre, err), "decode_tensor_f32 pre_mask");
    CHECK(decode_packed_matrix_rotated_f32(*fq4, packed_streams.data(), srow.data(), unit_val,
                                           TileOrder::InputMajor, N, K, w_unmasked_rot.data()), "raw rotated decode");
    CHECK(unrotate_matrix_f32(w_unmasked_rot.data(), N, K, 128, sign_in_words, 32, sign_out_word, w_unmasked.data()),
          "raw unrotate");
    CHECK(w_pre == w_unmasked, "raw .pre_mask decode matches unmasked weights identically");
    for (size_t r = 0; r < N; ++r) {
        for (size_t c = 0; c < K; ++c) {
            const float expected = mask_u8[r] ? w_unmasked[r * K + c] : 0.0f;
            CHECK(w_canon[r * K + c] == expected, "decode_tensor_f32 masked row exact match");
        }
    }

    // linear_forward_ref_f32 with output_mask matches unmasked * mask for both rot_in=128 and rot_in=1
    for (size_t rot_in : {size_t(128), size_t(1)}) {
        const size_t M = 3;
        std::vector<float> X(M * K), Y_unmasked(M * N), Y_masked(M * N);
        for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.23f + 0.1f);
        CHECK(linear_forward_ref_f32(*fq4, packed_streams.data(), srow.data(), unit_val, TileOrder::InputMajor,
                                     M, N, K, rot_in, (rot_in > 1) ? sign_in_words : nullptr,
                                     32, sign_out_word, 128, X.data(), Y_unmasked.data(), nullptr),
              "linear_forward_ref_f32 unmasked");
        CHECK(linear_forward_ref_f32(*fq4, packed_streams.data(), srow.data(), unit_val, TileOrder::InputMajor,
                                     M, N, K, rot_in, (rot_in > 1) ? sign_in_words : nullptr,
                                     32, sign_out_word, 128, X.data(), Y_masked.data(), mask_bits.data()),
              "linear_forward_ref_f32 masked");
        for (size_t m = 0; m < M; ++m) {
            for (size_t r = 0; r < N; ++r) {
                const float want = mask_u8[r] ? Y_unmasked[m * N + r] : 0.0f;
                CHECK(Y_masked[m * N + r] == want, "linear_forward_ref_f32 output_mask exact");
            }
        }
    }
    ar.close();

    // Error paths for output_mask validation
    FitqOpenOptions nsig_opts;
    nsig_opts.verify_signature = false;
    nsig_opts.verify_weights_sha256 = false;
    nsig_opts.verify_alignment = false;
    nsig_opts.verify_all_tensors = false;

    auto expect_open_fails = [&](const std::string& mf_txt, const char* label) {
        std::ofstream f(mf_path, std::ios::binary | std::ios::trunc);
        f.write(mf_txt.data(), static_cast<std::streamsize>(mf_txt.size()));
        f.close();
        FitqArchive bad;
        std::string berr;
        CHECK(!bad.open(tmp_dir.string(), berr, nsig_opts), label);
    };

    expect_open_fails(make_mask_manifest(zero_sig, "", true, true, false),
                      "output_mask tensors without required_features refused");
    expect_open_fails(make_mask_manifest(zero_sig, "[\"output_mask\"]", false, false, false),
                      "required_features=[output_mask] with zero masked pairs refused");
    expect_open_fails(make_mask_manifest(zero_sig, "[\"output_mask\"]", false, true, false),
                      "unpaired .pre_mask without .output_mask refused");
    expect_open_fails(make_mask_manifest(zero_sig, "[\"output_mask\"]", true, false, false),
                      "unpaired .output_mask without .pre_mask refused");
    expect_open_fails(make_mask_manifest(zero_sig, "[\"output_mask\"]", true, true, true),
                      "canonical stem collision with .pre_mask refused");
    expect_open_fails(make_mask_manifest(zero_sig, "[\"output_mask\"]", true, true, false, N - 1),
                      "mismatched .output_mask shape refused");
    expect_open_fails(make_mask_manifest(zero_sig, "[\"output_mask\",\"unknown_ext\"]", true, true, false),
                      "unknown required_features entry refused");

    // Non-binary mask byte (2) refused by read_output_mask_bits and verify_all_tensors
    {
        std::vector<uint8_t> bad_mask = mask_u8;
        bad_mask[5] = 2u;
        parts[4].bytes = bad_mask;
        const BuiltShard bad_sh = write_aligned_safetensors(tmp_dir, "model-00001-of-00001.safetensors", parts, true);
        const std::string bad_h_mask = hash_concat({bad_mask});
        std::string mf_nonbin = make_mask_manifest(zero_sig, "[\"output_mask\"]", true, true, false);
        const size_t p_sha = mf_nonbin.find(sh.sha256);
        if (p_sha != std::string::npos) mf_nonbin.replace(p_sha, sh.sha256.size(), bad_sh.sha256);
        const size_t p_hm = mf_nonbin.find(h_mask);
        if (p_hm != std::string::npos) mf_nonbin.replace(p_hm, h_mask.size(), bad_h_mask);
        std::ofstream f(mf_path, std::ios::binary | std::ios::trunc);
        f.write(mf_nonbin.data(), static_cast<std::streamsize>(mf_nonbin.size()));
        f.close();

        FitqArchive ar_nonbin;
        std::string berr;
        FitqOpenOptions v_opts = nsig_opts;
        v_opts.verify_all_tensors = true;
        CHECK(!ar_nonbin.open(tmp_dir.string(), berr, v_opts), "non-binary output_mask refused by verify_all_tensors");
        CHECK(ar_nonbin.open(tmp_dir.string(), berr, nsig_opts), "lazy open succeeds before reading non-binary mask");
        const FitqTensor* bt = ar_nonbin.find_canonical("model.layers.0.mlp.w1");
        std::vector<uint32_t> bits;
        CHECK(bt != nullptr && !ar_nonbin.read_output_mask_bits(*bt, bits, berr),
              "non-binary output_mask byte refused by read_output_mask_bits");
    }
}

void test_external_vectors_v2(const std::string& vec_dir) {
    const fs::path base(vec_dir);
    for (const char* sub : {"single", "sharded"}) {
        const fs::path dir = base / sub;
        FitqProbeResult pr;
        CHECK(probe_fitq_path(dir.string(), pr), "probe_fitq_path v2 folder");
        CHECK(pr.is_fitq && pr.version == 2u, "probe v2 version == 2");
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

    FitqArchive a_single, a_sharded;
    std::string err;
    CHECK(a_single.open((base / "single").string(), err), "reopen single");
    CHECK(a_sharded.open((base / "sharded").string(), err), "reopen sharded");
    CHECK(a_single.weights_sha256() == a_sharded.weights_sha256(), "layout-invariant v2 weights_sha256");

    UniqueTempDir fault_guard("tundra_fitq_fault_test");
    CHECK(!fault_guard.path.empty(), "create unique fault test temp dir");
    if (!fault_guard.path.empty()) {
        const fs::path& bad_dir = fault_guard.path;
        fs::copy(base / "single", bad_dir, fs::copy_options::recursive);
        {
            std::fstream mf(bad_dir / "fitq_manifest.json", std::ios::in | std::ios::out | std::ios::binary);
            std::string txt((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
            const size_t pos = txt.find("\"fq0p5\"");
            CHECK(pos != std::string::npos, "found fq0p5 in copied manifest");
            if (pos != std::string::npos) {
                txt[pos + 5] = '6';
                mf.seekp(0);
                mf.write(txt.data(), static_cast<std::streamsize>(txt.size()));
            }
        }
        FitqArchive bad_ar;
        CHECK(!bad_ar.open(bad_dir.string(), err), "planted manifest corruption MUST be refused");
    }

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
    test_synthetic_v2_archive_rowtable_and_errors();
    test_output_mask_feature();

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
