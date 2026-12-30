// SPDX-License-Identifier: MIT
// Host CPU tests for ISTA-DASLab Hy4.1-flash GSQ-RCO formats (Q1_0, Q2_K,
// asymmetric expert mixes, standalone Engram companion GGUF, and discovery).
#include "strata/artifact/gguf_reader.hpp"
#include "strata/hy41/companions.hpp"
#include "strata/hy41/cpu/own_rows.hpp"
#include "strata/hy41/cpu_experts.hpp"
#include "strata/hy41/model_file.hpp"
#include "strata/hy41/presets.hpp"
#include "strata/quant/fp16.hpp"
#include "own/act_format.hpp"
#include "own/lowbit.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace strata;
using namespace strata::hy41_flash;
using namespace strata::hy41_flash::cpu;

namespace {

void set_env_var(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

void unset_env_var(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

unsigned long current_pid() {
#ifdef _WIN32
    return static_cast<unsigned long>(_getpid());
#else
    return static_cast<unsigned long>(getpid());
#endif
}

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("hy41_gsq_rco_cpu_test failed: " + msg);
}

void dequant_q1_0_ref(const uint8_t* blk, double out[128]) {
    const uint16_t dh = static_cast<uint16_t>(blk[0] | (uint16_t(blk[1]) << 8));
    const double d = static_cast<double>(quant::fp16_to_fp32(dh));
    for (int j = 0; j < 128; ++j) {
        const int bit = (blk[2 + (j >> 3)] >> (j & 7)) & 1;
        out[j] = bit ? d : -d;
    }
}

void dequant_q2_k_ref(const uint8_t* blk, double out[256]) {
    const uint8_t* sc = blk;
    const uint8_t* qs = blk + 16;
    const double d = static_cast<double>(quant::fp16_to_fp32(static_cast<uint16_t>(blk[80] | (uint16_t(blk[81]) << 8))));
    const double dmin = static_cast<double>(quant::fp16_to_fp32(static_cast<uint16_t>(blk[82] | (uint16_t(blk[83]) << 8))));
    int idx = 0;
    int is = 0;
    for (int half = 0; half < 2; ++half) {
        for (int sh = 0; sh < 8; sh += 2) {
            const uint8_t s0 = sc[is++];
            const double d0 = d * (s0 & 15);
            const double m0 = dmin * (s0 >> 4);
            for (int l = 0; l < 16; ++l)
                out[idx++] = d0 * ((qs[l] >> sh) & 3) - m0;
            const uint8_t s1 = sc[is++];
            const double d1 = d * (s1 & 15);
            const double m1 = dmin * (s1 >> 4);
            for (int l = 0; l < 16; ++l)
                out[idx++] = d1 * ((qs[16 + l] >> sh) & 3) - m1;
        }
        qs += 32;
    }
}

void test_q1_0_and_q2_k_cpu_parity() {
    int elems = 0, bytes = 0;
    require(block_geometry(41, elems, bytes) && elems == 128 && bytes == 18, "Q1_0 block geometry");
    require(block_geometry(10, elems, bytes) && elems == 256 && bytes == 84, "Q2_K block geometry");
    require(own_rows::block_bytes(41) == 36 && own_rows::block_elems(41) == 256, "own_rows Q1_0 geometry");
    require(own_rows::block_bytes(10) == 84 && own_rows::block_elems(10) == 256, "own_rows Q2_K geometry");

    const auto& scalar = own_rows::scalar_kernels();
    const auto& best = own_rows::best();
    std::mt19937 rng(20261229);

    // 1. Exact Q1_0 edge cases: zero, negative, subnormal, all-0 bits, all-1 bits, alternating bits.
    {
        constexpr int K = 256;
        constexpr int R = 6;
        std::vector<uint8_t> w(R * 36, 0);
        auto set_blk = [&](int row, int sub, uint16_t dh, uint8_t pat) {
            uint8_t* p = w.data() + row * 36 + sub * 18;
            p[0] = static_cast<uint8_t>(dh & 0xffu);
            p[1] = static_cast<uint8_t>(dh >> 8);
            std::memset(p + 2, pat, 16);
        };
        set_blk(0, 0, quant::fp32_to_fp16(0.0f), 0xAA);
        set_blk(0, 1, quant::fp32_to_fp16(-0.0f), 0x55);
        set_blk(1, 0, quant::fp32_to_fp16(0.25f), 0x00);       // all -0.25
        set_blk(1, 1, quant::fp32_to_fp16(0.50f), 0xFF);       // all +0.50
        set_blk(2, 0, quant::fp32_to_fp16(-0.125f), 0xAA);     // negative scale
        set_blk(2, 1, 0x0001u, 0x55);                          // smallest positive subnormal fp16
        set_blk(3, 0, quant::fp32_to_fp16(1.5f), 0x0F);
        set_blk(3, 1, quant::fp32_to_fp16(-2.0f), 0xF0);
        for (int r = 4; r < R; ++r) {
            for (int sub = 0; sub < 2; ++sub) {
                uint8_t* p = w.data() + r * 36 + sub * 18;
                const uint16_t dh = quant::fp32_to_fp16((int(rng() % 200) - 100) / 500.f);
                p[0] = static_cast<uint8_t>(dh & 0xffu);
                p[1] = static_cast<uint8_t>(dh >> 8);
                for (int j = 0; j < 16; ++j) p[2 + j] = static_cast<uint8_t>(rng());
            }
        }

        std::vector<float> x(K);
        for (int i = 0; i < K; ++i) x[i] = (int(rng() % 201) - 100) / 64.f;
        std::vector<own::ActBlock> act(K / 32);
        scalar.quant(x.data(), K, act.data());

        // Reconstruct quantized x exactly for FP64 reference.
        std::vector<double> xq(K);
        for (int b = 0; b < K / 32; ++b)
            for (int j = 0; j < 32; ++j)
                xq[b * 32 + j] = static_cast<double>(act[b].d) * static_cast<double>(act[b].q[j]);

        std::vector<float> y_scalar(R), y_best(R);
        const void* act_ptrs[1] = {act.data()};
        float* out_s[1] = {y_scalar.data()};
        float* out_b[1] = {y_best.data()};
        scalar.for_type(41)(w.data(), 36, K, act_ptrs, 1, 0, R, out_s);
        best.for_type(41)(w.data(), 36, K, act_ptrs, 1, 0, R, out_b);

        for (int r = 0; r < R; ++r) {
            double ref = 0.0, w0[128], w1[128];
            dequant_q1_0_ref(w.data() + r * 36, w0);
            dequant_q1_0_ref(w.data() + r * 36 + 18, w1);
            for (int j = 0; j < 128; ++j) ref += w0[j] * xq[j] + w1[j] * xq[128 + j];
            require(std::isfinite(y_scalar[r]) && std::isfinite(y_best[r]), "Q1_0 finite output");
            require(std::memcmp(&y_scalar[r], &y_best[r], sizeof(float)) == 0,
                    "Q1_0 scalar vs AVX2 bit-exact mismatch at row " + std::to_string(r));
            const double tol = 1e-4 * std::max(1.0, std::fabs(ref));
            require(std::fabs(static_cast<double>(y_scalar[r]) - ref) <= tol,
                    "Q1_0 reference mismatch at row " + std::to_string(r));
        }
    }

    // 2. Exact Q2_K with distinct 16-element sub-block scales & mins across K=1536 and multiple tokens.
    {
        constexpr int K = 1536;
        constexpr int R = 8;
        constexpr int NT = 4;
        const size_t rb = (K / 256) * 84;
        std::vector<uint8_t> w(R * rb);
        for (int r = 0; r < R; ++r) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = w.data() + r * rb + sb * 84;
                for (int i = 0; i < 80; ++i) p[i] = static_cast<uint8_t>(rng());
                // Force distinct m0 != m1 on every 32-element group.
                for (int g = 0; g < 8; ++g) {
                    p[2 * g] = static_cast<uint8_t>((rng() & 15) | (((g + 1) & 15) << 4));
                    p[2 * g + 1] = static_cast<uint8_t>((rng() & 15) | (((15 - g) & 15) << 4));
                }
                const uint16_t d = quant::fp32_to_fp16((int(rng() % 100) - 50) / 500.f);
                const uint16_t dmin = quant::fp32_to_fp16((int(rng() % 100) - 50) / 500.f);
                p[80] = static_cast<uint8_t>(d & 0xffu);
                p[81] = static_cast<uint8_t>(d >> 8);
                p[82] = static_cast<uint8_t>(dmin & 0xffu);
                p[83] = static_cast<uint8_t>(dmin >> 8);
            }
        }
        std::vector<std::vector<own::ActBlock>> acts(NT, std::vector<own::ActBlock>(K / 32));
        std::vector<std::vector<double>> xqs(NT, std::vector<double>(K));
        const void* act_ptrs[NT];
        std::vector<std::vector<float>> ys(NT, std::vector<float>(R)), yb(NT, std::vector<float>(R));
        float* os[NT];
        float* ob[NT];
        for (int t = 0; t < NT; ++t) {
            std::vector<float> x(K);
            for (float& v : x) v = (int(rng() % 201) - 100) / 64.f;
            scalar.quant(x.data(), K, acts[t].data());
            for (int b = 0; b < K / 32; ++b)
                for (int j = 0; j < 32; ++j)
                    xqs[t][b * 32 + j] = static_cast<double>(acts[t][b].d) * static_cast<double>(acts[t][b].q[j]);
            act_ptrs[t] = acts[t].data();
            os[t] = ys[t].data();
            ob[t] = yb[t].data();
        }
        scalar.for_type(10)(w.data(), rb, K, act_ptrs, NT, 0, R, os);
        best.for_type(10)(w.data(), rb, K, act_ptrs, NT, 0, R, ob);

        for (int r = 0; r < R; ++r) {
            for (int t = 0; t < NT; ++t) {
                double ref = 0.0;
                for (int sb = 0; sb < K / 256; ++sb) {
                    double blk[256];
                    dequant_q2_k_ref(w.data() + r * rb + sb * 84, blk);
                    for (int j = 0; j < 256; ++j) ref += blk[j] * xqs[t][sb * 256 + j];
                }
                require(std::memcmp(&ys[t][r], &yb[t][r], sizeof(float)) == 0,
                        "Q2_K scalar vs AVX2 bit-exact mismatch");
                const double tol = 1e-4 * std::max(1.0, std::fabs(ref));
                require(std::fabs(static_cast<double>(ys[t][r]) - ref) <= tol, "Q2_K reference mismatch");
            }
        }
    }

    // 3. All 11 expert quant types used across the 4 GSQ-RCO builds: scalar == AVX2 bit-exact.
    const int all_types[] = {10, 11, 12, 13, 16, 17, 18, 21, 22, 23, 41};
    for (int type : all_types) {
        require(own_rows::type_supported(type), "type_supported(" + std::to_string(type) + ")");
        require(scalar.for_type(type) != nullptr && best.for_type(type) != nullptr,
                "kernel lookup for type " + std::to_string(type));
        constexpr int K = 1536, R = 4;
        const size_t rb = own_rows::row_bytes(type, K);
        std::vector<uint8_t> w(R * rb);
        for (uint8_t& byte : w) byte = static_cast<uint8_t>(rng());
        // Keep all fp16 scale fields finite.
        const size_t bb = own_rows::block_bytes(type);
        for (size_t off = 0; off < w.size(); off += bb) {
            if (type == 41) { w[off + 1] = 0x30; w[off + 19] = 0x30; }
            else if (type == 10) { w[off + 81] = 0x30; w[off + 83] = 0x30; }
            else if (type == 11) { w[off + 109] = 0x30; }
            else if (type == 12 || type == 13) { w[off + 1] = 0x30; w[off + 3] = 0x30; }
            else { w[off + 1] = 0x30; }
        }
        std::vector<float> x(K);
        for (float& v : x) v = (int(rng() % 201) - 100) / 64.f;
        std::vector<own::ActBlock> act(K / 32);
        scalar.quant(x.data(), K, act.data());
        std::vector<float> ys(R), yb(R);
        const void* ap[1] = {act.data()};
        float* os[1] = {ys.data()};
        float* ob[1] = {yb.data()};
        scalar.for_type(type)(w.data(), rb, K, ap, 1, 0, R, os);
        best.for_type(type)(w.data(), rb, K, ap, 1, 0, R, ob);
        for (int r = 0; r < R; ++r) {
            require(std::isfinite(ys[r]), "finite output for type " + std::to_string(type));
            require(std::memcmp(&ys[r], &yb[r], sizeof(float)) == 0,
                    "scalar vs best mismatch for type " + std::to_string(type));
        }
    }

    // 4. Every asymmetric (gate/up, down) pair across all 4 GSQ-RCO builds builds a valid NativeFmt.
    const std::pair<int, int> pairs[] = {
        {41, 16}, {16, 41}, {16, 17}, {17, 22}, {22, 18}, {18, 21},
        {10, 11}, {11, 10}, {11, 13}, {10, 13}, {11, 23}, {23, 12}, {23, 13}, {12, 13},
    };
    for (auto [gu, dn] : pairs) {
        cpu::NativeFmt fmt{};
        std::string err;
        require(CpuExperts::make_format(gu, dn, 1536, 1536, 10.f, fmt, err),
                "CpuExperts::make_format(" + std::to_string(gu) + "," + std::to_string(dn) + "): " + err);
    }
}

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void write_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type;
};

void write_synth_gguf(const std::filesystem::path& path, const std::string& arch,
                      const std::vector<SynthTensor>& tensors) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_u32(out, 3);
    write_u64(out, tensors.size());
    write_u64(out, arch.empty() ? 0 : 1);
    if (!arch.empty()) {
        write_str(out, "general.architecture");
        write_u32(out, 8); // STRING
        write_str(out, arch);
    }
    uint64_t off = 0;
    std::vector<uint64_t> sizes;
    for (const auto& t : tensors) {
        TensorInfo ti;
        ti.name = t.name;
        ti.shape = t.shape;
        ti.type = t.type;
        const uint64_t sz = tensor_payload_bytes(ti);
        require(sz > 0, "synthetic tensor payload size > 0 for " + t.name);
        write_str(out, t.name);
        write_u32(out, static_cast<uint32_t>(t.shape.size()));
        for (uint64_t d : t.shape) write_u64(out, d);
        write_u32(out, t.type);
        write_u64(out, off);
        sizes.push_back(sz);
        off += (sz + 31) & ~uint64_t(31);
    }
    while (out.size() % 32 != 0) out.push_back(0);
    out.resize(out.size() + static_cast<size_t>(off), 0);
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    require(f.good(), "write synthetic GGUF " + path.string());
}

void test_companion_engram_and_matrices() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    std::random_device rd;
    const std::string unique = "tundra_hy41_gsq_rco_cpu_test_" + std::to_string(current_pid()) +
                               "_" + std::to_string(stamp) + "_" + std::to_string(rd());
    const fs::path dir = fs::temp_directory_path() / unique;
    std::error_code ec;
    fs::create_directories(dir, ec);
    require(!ec && fs::is_directory(dir), "create unique temp dir " + dir.string());

    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            unset_env_var("STRATA_HY41_ENGRAM_SHARD");
            unset_env_var("TUNDRA_HY41_ENGRAM_SHARD");
            std::error_code e;
            fs::remove_all(p, e);
        }
    } guard{dir};

    const fs::path engram = dir / "Hy4.1-flash-Engram-BF16.gguf";
    write_synth_gguf(engram, "hy_v4_flash", {{"per_layer_token_embd.weight", {96, 64}, 30}});

    // Cover all 32 exact (gate/up, down) pairs across the 4 official GSQ-RCO manifests.
    struct MatrixCase {
        const char* file;
        std::vector<std::pair<uint32_t, uint32_t>> pairs;
        uint32_t attn_g, attn_o, head;
    };
    const MatrixCase cases[] = {
        {"Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf",
         {{41, 41}, {41, 16}, {16, 41}, {16, 16}, {16, 17}, {16, 22}, {17, 16}, {17, 17},
          {17, 22}, {22, 16}, {22, 17}, {22, 22}, {22, 18}, {18, 17}},
         23, 12, 21},
        {"Hy4.1-flash-GSQ-RCO-IQ2_S.gguf",
         {{41, 41}, {41, 16}, {16, 16}, {16, 17}, {17, 17}, {17, 22}, {17, 18}, {17, 21},
          {22, 17}, {22, 22}, {22, 18}, {22, 21}, {18, 22}, {18, 18}, {18, 21}, {21, 22},
          {21, 18}, {21, 21}},
         23, 12, 23},
        {"Hy4.1-flash-GSQ-RCO-Q2_K_XL.gguf",
         {{10, 10}, {10, 11}, {10, 13}, {11, 10}, {11, 11}},
         23, 12, 11},
        {"Hy4.1-flash-GSQ-RCO-Q3_K_S.gguf",
         {{10, 10}, {10, 11}, {11, 10}, {11, 11}, {11, 12}, {11, 23}, {23, 11}, {23, 23}},
         23, 13, 12},
    };
    for (const auto& c : cases) {
        const fs::path model = dir / c.file;
        std::vector<SynthTensor> tensors;
        for (std::size_t i = 0; i < c.pairs.size(); ++i) {
            const std::string pfx = "blk." + std::to_string(i + 1) + ".";
            tensors.push_back({pfx + "ffn_gate_exps.weight", {256, 256, 2}, c.pairs[i].first});
            tensors.push_back({pfx + "ffn_up_exps.weight",   {256, 256, 2}, c.pairs[i].first});
            tensors.push_back({pfx + "ffn_down_exps.weight", {256, 256, 2}, c.pairs[i].second});
        }
        tensors.push_back({"blk.1.attn_gate.weight",   {256, 256}, c.attn_g});
        tensors.push_back({"blk.1.attn_output.weight", {256, 256}, c.attn_o});
        tensors.push_back({"output.weight",            {256, 64},  c.head});
        write_synth_gguf(model, "hy_v4_flash", tensors);

        // Auto-discovery picks up sibling Hy4.1-flash-Engram-BF16.gguf.
        unset_env_var("STRATA_HY41_ENGRAM_SHARD");
        unset_env_var("TUNDRA_HY41_ENGRAM_SHARD");
        const auto discovered = engram_files(model);
        require(discovered.count("STRATA_HY41_ENGRAM_SHARD") == 1 &&
                fs::path(discovered.at("STRATA_HY41_ENGRAM_SHARD")) == engram,
                std::string("auto-discover Engram for ") + c.file);

        set_env_var("STRATA_HY41_ENGRAM_SHARD", engram.string());
        ModelFile mf(model.string());
        const auto* ple = mf.info("per_layer_token_embd.weight");
        require(ple != nullptr && ple->type == 30, "Engram tensor present in ModelFile");
        std::string phys_path;
        uint64_t phys_off = 0;
        require(mf.physical(mf.data_start() + ple->offset, tensor_payload_bytes(*ple), phys_path, phys_off),
                "ModelFile::physical resolves companion Engram");
        require(fs::path(phys_path) == engram, "physical path matches companion Engram");
        for (std::size_t i = 0; i < c.pairs.size(); ++i) {
            const std::string pfx = "blk." + std::to_string(i + 1) + ".";
            require(mf.info(pfx + "ffn_gate_exps.weight")->type == c.pairs[i].first, "gate_exps type");
            require(mf.info(pfx + "ffn_down_exps.weight")->type == c.pairs[i].second, "down_exps type");
        }
        require(mf.info("output.weight")->type == c.head, "output.weight type");

        // Presets for 2 and 4 cards resolve cleanly.
        const auto p2 = tp_defaults(2, model.string(), false);
        const auto p4 = tp_defaults(4, model.string(), false);
        require(p2.count("STRATA_HY4_FLASH_EP_SLOTS") == 1, "2-card slots preset");
        require(p4.at("STRATA_HY41_HC_TRANSITION") == "2", "4-card fast preset");
    }

    // Text execution on four ranks is independent of the GGUF filename.
    const auto renamed = tp_defaults(4, "model.gguf", false);
    require(renamed.at("STRATA_HY4_FLASH_EP_HEADS") == "129420015" &&
            renamed.at("STRATA_HY41_DFLY_LOCAL_KV") == "3" &&
            renamed.at("STRATA_HY41_ROUTER_TILE") == "1", "renamed TP4 model");

    // Error handling: companion with wrong tensor name must be refused.
    const fs::path bad_engram = dir / "bad-engram.gguf";
    write_synth_gguf(bad_engram, "hy_v4_flash", {{"not_engram.weight", {96, 64}, 30}});
    bool threw = false;
    try {
        GgufModel bad({(dir / cases[0].file).string(), bad_engram.string()});
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, "invalid companion GGUF must throw");

    // Error handling: duplicate per_layer_token_embd.weight must be refused.
    const fs::path dup_model = dir / "dup-model.gguf";
    write_synth_gguf(dup_model, "hy_v4_flash", {{"per_layer_token_embd.weight", {96, 64}, 30}});
    threw = false;
    try {
        GgufModel dup({dup_model.string(), engram.string()});
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, "duplicate Engram tensor must throw");

    // Error handling: missing companion path must throw cleanly.
    threw = false;
    try {
        GgufModel missing({(dir / cases[0].file).string(), (dir / "does-not-exist.gguf").string()});
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, "missing companion file must throw");

    // DFly2.1 discovery picks up ISTA-DASLab filename.
    const fs::path dfly = dir / "dfly-Hy4.1-flash-Q8_0.gguf";
    { std::ofstream f(dfly, std::ios::binary); f << "x"; }
    require(fs::path(find_dfly(dir / cases[0].file)) == dfly, "find_dfly finds dfly-Hy4.1-flash-Q8_0.gguf");
    unset_env_var("STRATA_HY41_ENGRAM_SHARD");
}

} // namespace

int main() {
    test_q1_0_and_q2_k_cpu_parity();
    test_companion_engram_and_matrices();
    std::printf("hy41_gsq_rco_cpu_test: ALL PASSED\n");
    return 0;
}
