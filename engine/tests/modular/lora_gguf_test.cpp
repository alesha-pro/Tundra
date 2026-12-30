// SPDX-License-Identifier: MIT
//
// Host unit tests for tundra::core GGUF LoRA loader and validator (lora.hpp).
// Runs without GPU or external model files; designed for ASan + UBSan.

#include "tundra/core/lora.hpp"
#include "../../src/nemochonk/sm86/nc_lora_tx.hpp"
#include "../../src/nemochonk/sm86/nc_safetensors.hpp"
#include "tundra/gpu_plugins/routed_activation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

using namespace tundra::core;

int g_checks = 0;
int g_failed = 0;

void report_fail(const char* expr, const char* file, int line, const std::string& msg = {}) {
    ++g_failed;
    std::fprintf(stderr, "FAIL %s:%d: %s%s%s\n",
                 file, line, expr, msg.empty() ? "" : " | ", msg.c_str());
}

#define CHECK(cond)                                              \
    do {                                                         \
        ++g_checks;                                              \
        if (!(cond)) report_fail(#cond, __FILE__, __LINE__);     \
    } while (false)

#define CHECK_MSG(cond, detail)                                          \
    do {                                                                 \
        ++g_checks;                                                      \
        if (!(cond)) report_fail(#cond, __FILE__, __LINE__, (detail));   \
    } while (false)

bool has_substr(std::string_view text, std::string_view needle) noexcept {
    return text.find(needle) != std::string_view::npos;
}

struct ByteBuf {
    std::vector<uint8_t> data;

    ByteBuf& u8(uint8_t v) {
        data.push_back(v);
        return *this;
    }
    ByteBuf& u16(uint16_t v) { return le(v, 2); }
    ByteBuf& u32(uint32_t v) { return le(v, 4); }
    ByteBuf& u64(uint64_t v) { return le(v, 8); }
    ByteBuf& f32(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return u32(bits);
    }
    ByteBuf& f64(double v) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return u64(bits);
    }
    ByteBuf& raw(std::string_view s) {
        data.insert(data.end(), s.begin(), s.end());
        return *this;
    }
    ByteBuf& raw_bytes(const std::vector<uint8_t>& b) {
        data.insert(data.end(), b.begin(), b.end());
        return *this;
    }
    ByteBuf& str(std::string_view s) {
        return u64(static_cast<uint64_t>(s.size())).raw(s);
    }
    ByteBuf& pad_to(std::size_t align) {
        while ((data.size() % align) != 0u) data.push_back(0u);
        return *this;
    }

private:
    ByteBuf& le(uint64_t v, int n) {
        for (int i = 0; i < n; ++i) {
            data.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
        }
        return *this;
    }
};

class LoraGgufBuilder {
public:
    explicit LoraGgufBuilder(uint32_t version = 3u) : version_(version) {}

    LoraGgufBuilder& kv_str(std::string_view key, std::string_view val) {
        kv_.str(key).u32(8u).str(val);
        ++n_kv_;
        return *this;
    }
    LoraGgufBuilder& kv_u32(std::string_view key, uint32_t val) {
        kv_.str(key).u32(4u).u32(val);
        ++n_kv_;
        return *this;
    }
    LoraGgufBuilder& kv_i32(std::string_view key, int32_t val) {
        kv_.str(key).u32(5u).u32(static_cast<uint32_t>(val));
        ++n_kv_;
        return *this;
    }
    LoraGgufBuilder& kv_f32(std::string_view key, float val) {
        kv_.str(key).u32(6u).f32(val);
        ++n_kv_;
        return *this;
    }
    LoraGgufBuilder& kv_f64(std::string_view key, double val) {
        kv_.str(key).u32(12u).f64(val);
        ++n_kv_;
        return *this;
    }
    LoraGgufBuilder& kv_bool(std::string_view key, bool val) {
        kv_.str(key).u32(7u).u8(val ? 1u : 0u);
        ++n_kv_;
        return *this;
    }
    LoraGgufBuilder& kv_u32_array(std::string_view key, const std::vector<uint32_t>& vals) {
        kv_.str(key).u32(9u).u32(4u).u64(static_cast<uint64_t>(vals.size()));
        for (uint32_t v : vals) kv_.u32(v);
        ++n_kv_;
        return *this;
    }
    LoraGgufBuilder& omit_arch() {
        omit_arch_ = true;
        return *this;
    }
    LoraGgufBuilder& alignment(uint32_t align) {
        align_ = align;
        return kv_u32("general.alignment", align);
    }

    LoraGgufBuilder& raw_tensor(std::string_view name,
                                const std::vector<uint64_t>& dims,
                                uint32_t raw_type,
                                std::vector<uint8_t> payload,
                                int64_t explicit_offset = -1) {
        tensors_.push_back(TensorSpec{std::string(name), dims, raw_type, std::move(payload), explicit_offset});
        return *this;
    }

    LoraGgufBuilder& typed_tensor(std::string_view name,
                                  const std::vector<uint64_t>& dims,
                                  LoraDType dt,
                                  const std::vector<float>& values) {
        ByteBuf buf;
        for (float v : values) {
            if (dt == LoraDType::F32) {
                buf.f32(v);
            } else if (dt == LoraDType::F16) {
                buf.u16(lora_f32_to_f16(v));
            } else {
                buf.u16(lora_f32_to_bf16(v));
            }
        }
        return raw_tensor(name, dims, static_cast<uint32_t>(dt), std::move(buf.data));
    }

    std::vector<uint8_t> build(bool trim_payload_bytes = false, std::size_t trim_count = 0) const {
        ByteBuf out;
        out.raw("GGUF").u32(version_).u64(static_cast<uint64_t>(tensors_.size())).u64(n_kv_);
        out.raw_bytes(kv_.data);

        const std::size_t align_sz = align_ > 0u ? static_cast<std::size_t>(align_) : 32u;
        uint64_t running = 0;
        std::vector<uint64_t> offsets;
        offsets.reserve(tensors_.size());
        for (const TensorSpec& t : tensors_) {
            if (t.explicit_offset >= 0) {
                offsets.push_back(static_cast<uint64_t>(t.explicit_offset));
            } else {
                running = ((running + align_sz - 1ULL) / align_sz) * align_sz;
                offsets.push_back(running);
                running += static_cast<uint64_t>(t.payload.size());
            }
        }

        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            const TensorSpec& t = tensors_[i];
            out.str(t.name).u32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) out.u64(d);
            out.u32(t.raw_type).u64(offsets[i]);
        }
        out.pad_to(align_sz);
        const std::size_t data_base = out.data.size();
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            if (tensors_[i].explicit_offset >= 0) {
                if (tensors_[i].payload.empty()) continue;
                const std::size_t dst = data_base + static_cast<std::size_t>(offsets[i]);
                if (out.data.size() < dst) out.data.resize(dst, 0u);
                out.raw_bytes(tensors_[i].payload);
            } else {
                out.data.resize(data_base + static_cast<std::size_t>(offsets[i]), 0u);
                out.raw_bytes(tensors_[i].payload);
            }
        }
        if (trim_payload_bytes && trim_count <= out.data.size()) {
            out.data.resize(out.data.size() - trim_count);
        }
        return out.data;
    }

private:
    struct TensorSpec {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t raw_type = 0;
        std::vector<uint8_t> payload;
        int64_t explicit_offset = -1;
    };

    uint32_t version_ = 3u;
    uint32_t align_ = 32u;
    uint64_t n_kv_ = 0;
    bool omit_arch_ = false;
    ByteBuf kv_;
    std::vector<TensorSpec> tensors_;
};

LoraGgufBuilder standard_lora_header(float alpha = 16.0f,
                                     std::string_view arch = "qwen4moe",
                                     uint32_t version = 3u) {
    LoraGgufBuilder b(version);
    b.kv_str("general.type", "adapter")
     .kv_str("adapter.type", "lora")
     .kv_str("general.architecture", arch)
     .kv_str("general.name", "unit-test-lora")
     .kv_f32("adapter.lora.alpha", alpha);
    return b;
}

LoraModelSchema make_test_schema() {
    LoraModelSchema s;
    s.n_layers = 4;
    s.n_experts = 8;
    s.add_layer_target(0, "ffn_gate_exps.weight", LoraTarget::MoeGateExps, 16, 32);
    s.add_layer_target(0, "ffn_up_exps.weight", LoraTarget::MoeUpExps, 16, 32);
    s.add_layer_target(0, "ffn_down_exps.weight", LoraTarget::MoeDownExps, 32, 16);
    s.n_mtp_layers = 1;
    s.accepted_architectures = {"qwen4moe", "qwen3next"};

    // Layer 0: GDN + MoE router + shared expert
    s.add_layer_target(0, "attn_qkv.weight", LoraTarget::GdnQkv, 16, 24);
    s.add_layer_target(0, "attn_gate.weight", LoraTarget::GdnGate, 16, 12);
    s.add_layer_target(0, "ssm_alpha.weight", LoraTarget::GdnSsmAlpha, 16, 4);
    s.add_layer_target(0, "ssm_beta.weight", LoraTarget::GdnSsmBeta, 16, 4);
    s.add_layer_target(0, "ssm_out.weight", LoraTarget::GdnSsmOut, 12, 16);
    s.add_layer_target(0, "ffn_gate_inp.weight", LoraTarget::MoeRouter, 16, 8);
    s.add_layer_target(0, "ffn_gate_shexp.weight", LoraTarget::SharedGate, 16, 10);
    s.add_layer_target(0, "ffn_up_shexp.weight", LoraTarget::SharedUp, 16, 10);
    s.add_layer_target(0, "ffn_down_shexp.weight", LoraTarget::SharedDown, 10, 16);
    s.add_layer_target(0, "ffn_gate_inp_shexp.weight", LoraTarget::SharedGateInp, 16, 1);

    // Layer 1: QSA + dense FFN
    s.add_layer_target(1, "attn_q.weight", LoraTarget::AttnQ, 16, 16);
    s.add_layer_target(1, "attn_k.weight", LoraTarget::AttnK, 16, 8);
    s.add_layer_target(1, "attn_v.weight", LoraTarget::AttnV, 16, 8);
    s.add_layer_target(1, "attn_output.weight", LoraTarget::AttnOutput, 8, 16);
    s.add_layer_target(1, "indexer.q_proj.weight", LoraTarget::IdxQProj, 16, 12);
    s.add_layer_target(1, "indexer.k_proj.weight", LoraTarget::IdxKProj, 16, 6);
    s.add_layer_target(1, "ffn_gate.weight", LoraTarget::FfnGate, 16, 32);
    s.add_layer_target(1, "ffn_up.weight", LoraTarget::FfnUp, 16, 32);
    s.add_layer_target(1, "ffn_down.weight", LoraTarget::FfnDown, 32, 16);

    // Layers 2 and 3 minimal targets
    s.add_layer_target(2, "attn_qkv.weight", LoraTarget::GdnQkv, 16, 24);
    s.add_layer_target(3, "attn_q.weight", LoraTarget::AttnQ, 16, 16);

    // Model output head
    s.add_target("output.weight", -1, LoraTarget::LmHead, 16, 20);
    return s;
}

std::vector<float> make_pattern(std::size_t n, float scale, int seed_offset) {
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        const int centered = static_cast<int>((i * 17u + static_cast<std::size_t>(seed_offset) * 31u) % 29u) - 14;
        out[i] = static_cast<float>(centered) * scale;
    }
    return out;
}

double decode_elem(const std::vector<uint8_t>& bytes, LoraDType dt, std::size_t idx) {
    if (dt == LoraDType::F32) {
        float v = 0.0f;
        std::memcpy(&v, bytes.data() + idx * 4u, 4u);
        return static_cast<double>(v);
    }
    uint16_t bits = 0;
    std::memcpy(&bits, bytes.data() + idx * 2u, 2u);
    if (dt == LoraDType::F16) return static_cast<double>(lora_f16_to_f32(bits));
    return static_cast<double>(lora_bf16_to_f32(bits));
}

// Host FP64 reference for y += (alpha / r) * user_scale * B(A(x)).
void apply_host_reference_f64(const LoraAdapterData& adapter,
                              int32_t layer,
                              LoraTarget target,
                              const std::vector<float>& x,
                              int n_tok,
                              std::vector<double>& y_accum) {
    if (adapter.user_scale == 0.0f) return;
    for (const LoraPairData& pair : adapter.pairs) {
        if (pair.layer != layer || pair.target != target) continue;
        const double eff_scale = static_cast<double>(adapter.pair_effective_scale(pair));
        if (eff_scale == 0.0) continue;
        for (int t = 0; t < n_tok; ++t) {
            std::vector<double> tmp(static_cast<std::size_t>(pair.rank), 0.0);
            for (int k = 0; k < pair.rank; ++k) {
                double sum = 0.0;
                for (int i = 0; i < pair.n_in; ++i) {
                    const double xv = static_cast<double>(
                        x[static_cast<std::size_t>(t * pair.n_in + i)]);
                    const double av = decode_elem(
                        pair.a_bytes, pair.a_type, static_cast<std::size_t>(k * pair.n_in + i));
                    sum += xv * av;
                }
                tmp[static_cast<std::size_t>(k)] = sum;
            }
            for (int o = 0; o < pair.n_out; ++o) {
                double sum = 0.0;
                for (int k = 0; k < pair.rank; ++k) {
                    const double bv = decode_elem(
                        pair.b_bytes, pair.b_type, static_cast<std::size_t>(o * pair.rank + k));
                    sum += bv * tmp[static_cast<std::size_t>(k)];
                }
                y_accum[static_cast<std::size_t>(t * pair.n_out + o)] += eff_scale * sum;
            }
        }
    }
}

struct TempDir {
    std::filesystem::path dir;
    TempDir() {
        static std::atomic<uint64_t> seq{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
#ifdef _WIN32
        const long pid = static_cast<long>(_getpid());
#else
        const long pid = static_cast<long>(::getpid());
#endif
        dir = std::filesystem::temp_directory_path() /
              ("tundra_lora_gguf_test_" + std::to_string(pid) + "_" +
               std::to_string(stamp) + "_" + std::to_string(++seq));
        std::filesystem::create_directories(dir);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string write_file(const std::string& name, const std::vector<uint8_t>& bytes) const {
        const std::filesystem::path p = dir / name;
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        return p.string();
    }
};

void test_ieee_helpers() {
    CHECK(lora_f32_bits_finite(0x00000000u));
    CHECK(lora_f32_bits_finite(0x80000000u));
    CHECK(lora_f32_bits_finite(0x3F800000u));
    CHECK(!lora_f32_bits_finite(0x7F800000u));
    CHECK(!lora_f32_bits_finite(0xFF800000u));
    CHECK(!lora_f32_bits_finite(0x7FC00001u));

    CHECK(lora_f16_bits_finite(0x0000u));
    CHECK(lora_f16_bits_finite(0x0001u)); // F16 subnormal
    CHECK(lora_f16_bits_finite(0x3C00u)); // 1.0
    CHECK(!lora_f16_bits_finite(0x7C00u));
    CHECK(!lora_f16_bits_finite(0xFC00u));
    CHECK(!lora_f16_bits_finite(0x7E00u));

    CHECK(lora_bf16_bits_finite(0x0000u));
    CHECK(lora_bf16_bits_finite(0x3F80u)); // 1.0
    CHECK(!lora_bf16_bits_finite(0x7F80u));
    CHECK(!lora_bf16_bits_finite(0xFF80u));
    CHECK(!lora_bf16_bits_finite(0x7FC0u));

    for (float v : {0.0f, -0.0f, 1.0f, -1.0f, 0.125f, -3.75f, 6.103515625e-5f, 1.0e-6f}) {
        const uint16_t h = lora_f32_to_f16(v);
        CHECK(lora_f16_bits_finite(h));
        CHECK(std::fabs(lora_f16_to_f32(h) - v) <= 1e-3f + 1e-2f * std::fabs(v));

        const uint16_t bf = lora_f32_to_bf16(v);
        CHECK(lora_bf16_bits_finite(bf));
        CHECK(std::fabs(lora_bf16_to_f32(bf) - v) <= 1e-3f + 1e-2f * std::fabs(v));
    }

    // P2-J: is_lora_payload_all_zero handles +0.0 and -0.0 across F32, F16, and BF16.
    {
        ByteBuf z32;
        z32.f32(0.0f).f32(-0.0f).f32(0.0f);
        CHECK(is_lora_payload_all_zero(z32.data, LoraDType::F32));
        z32.f32(1e-7f);
        CHECK(!is_lora_payload_all_zero(z32.data, LoraDType::F32));

        ByteBuf z16;
        z16.u16(0x0000u).u16(0x8000u);
        CHECK(is_lora_payload_all_zero(z16.data, LoraDType::F16));
        CHECK(is_lora_payload_all_zero(z16.data, LoraDType::BF16));
        z16.u16(0x0001u);
        CHECK(!is_lora_payload_all_zero(z16.data, LoraDType::F16));
        CHECK(!is_lora_payload_all_zero(z16.data, LoraDType::BF16));
    }
}

void test_valid_dtypes_and_file_io(const TempDir& tmp) {
    const LoraModelSchema schema = make_test_schema();

    for (LoraDType dt : {LoraDType::F32, LoraDType::F16, LoraDType::BF16}) {
        const int r = 8;
        LoraGgufBuilder b = standard_lora_header(16.0f, "qwen4moe", dt == LoraDType::F16 ? 2u : 3u);
        if (dt == LoraDType::BF16) b.alignment(64u);
        b.kv_bool("adapter.Flag", true).kv_u32_array("adapter.meta_list", {1u, 2u, 3u});

        // Unordered in file: output head, layer 1 shorthand without .weight, layer 0 1D shared gate_inp
        b.typed_tensor("output.weight.lora_a", {16, r}, dt, make_pattern(16 * r, 0.05f, 1));
        b.typed_tensor("output.weight.lora_b", {r, 20}, dt, make_pattern(r * 20, 0.04f, 2));

        // Shorthand without ".weight"
        b.typed_tensor("blk.1.attn_q.lora_a", {16, 4}, dt, make_pattern(16 * 4, 0.03f, 3));
        b.typed_tensor("blk.1.attn_q.lora_b", {4, 16}, dt, make_pattern(4 * 16, 0.02f, 4));

        // 1D lora_b when n_out == 1 (ffn_gate_inp_shexp.weight)
        b.typed_tensor("blk.0.ffn_gate_inp_shexp.weight.lora_a", {16, 4}, dt, make_pattern(16 * 4, 0.03f, 5));
        b.typed_tensor("blk.0.ffn_gate_inp_shexp.weight.lora_b", {4}, dt, make_pattern(4, 0.02f, 6));

        const std::vector<uint8_t> image = b.build();
        LoraAdapterData mem_out;
        std::string err;
        CHECK_MSG(load_lora_gguf_memory(image.data(), image.size(), "mem.lora.gguf", 0.75f, schema, mem_out, err), err);
        CHECK(mem_out.alpha == 16.0f);
        CHECK(mem_out.user_scale == 0.75f);
        CHECK(mem_out.max_rank == 8);
        CHECK(mem_out.digest != 0ULL);
        CHECK(mem_out.pairs.size() == 3u);

        // Ordered by (layer, target): (-1, LmHead), (0, SharedGateInp), (1, AttnQ)
        CHECK(mem_out.pairs[0].layer == -1 && mem_out.pairs[0].target == LoraTarget::LmHead);
        CHECK(mem_out.pairs[1].layer == 0 && mem_out.pairs[1].target == LoraTarget::SharedGateInp);
        CHECK(mem_out.pairs[2].layer == 1 && mem_out.pairs[2].target == LoraTarget::AttnQ &&
              mem_out.pairs[2].base_name == "blk.1.attn_q.weight");

        const std::string path = tmp.write_file(std::string("valid_") + lora_dtype_name(dt) + ".lora.gguf", image);
        LoraAdapterData file_out;
        CHECK_MSG(load_lora_gguf_file(path, 0.75f, schema, file_out, err), err);
        CHECK(file_out.digest == mem_out.digest);
        CHECK(file_out.pairs.size() == mem_out.pairs.size());
        for (std::size_t i = 0; i < file_out.pairs.size(); ++i) {
            CHECK(file_out.pairs[i].a_bytes == mem_out.pairs[i].a_bytes);
            CHECK(file_out.pairs[i].b_bytes == mem_out.pairs[i].b_bytes);
        }
    }
}

void test_multi_adapter_scales_and_math() {
    const LoraModelSchema schema = make_test_schema();

    // Adapter 1: F16 A + BF16 B, alpha = 16, r = 8
    LoraGgufBuilder b1;
    b1.kv_str("general.type", "adapter")
      .kv_str("adapter.type", "lora")
      .kv_str("general.architecture", "qwen3next")
      .kv_f64("adapter.lora.alpha", 16.0);
    const auto a1 = make_pattern(16 * 8, 0.0625f, 11);
    const auto b1_w = make_pattern(8 * 16, 0.0625f, 12);
    b1.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 8}, LoraDType::F16, a1);
    b1.typed_tensor("blk.1.attn_q.weight.lora_b", {8, 16}, LoraDType::BF16, b1_w);
    const auto img1 = b1.build();

    // Adapter 2: F32, integer alpha = 8, r = 4
    LoraGgufBuilder b2;
    b2.kv_str("general.type", "adapter")
      .kv_str("adapter.type", "lora")
      .kv_u32("adapter.lora.alpha", 8u);
    const auto a2 = make_pattern(16 * 4, 0.05f, 21);
    const auto b2_w = make_pattern(4 * 16, 0.05f, 22);
    b2.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, a2);
    b2.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, b2_w);
    const auto img2 = b2.build();

    std::string err;
    LoraAdapterData ad_zero, ad_pos, ad_neg, ad_two;
    CHECK_MSG(load_lora_gguf_memory(img1.data(), img1.size(), "a1_zero", 0.0f, schema, ad_zero, err), err);
    CHECK_MSG(load_lora_gguf_memory(img1.data(), img1.size(), "a1_pos", 1.0f, schema, ad_pos, err), err);
    CHECK_MSG(load_lora_gguf_memory(img1.data(), img1.size(), "a1_neg", -1.0f, schema, ad_neg, err), err);
    CHECK_MSG(load_lora_gguf_memory(img2.data(), img2.size(), "a2", 0.5f, schema, ad_two, err), err);

    CHECK(ad_zero.effective_scale_for_rank(8) == 0.0f);
    CHECK(std::fabs(ad_pos.effective_scale_for_rank(8) - 2.0f) < 1e-6f);
    CHECK(std::fabs(ad_neg.effective_scale_for_rank(8) + 2.0f) < 1e-6f);
    CHECK(std::fabs(ad_two.effective_scale_for_rank(4) - 1.0f) < 1e-6f);
    CHECK(ad_pos.digest != ad_neg.digest && ad_pos.digest != ad_zero.digest);

    const int n_tok = 5;
    const std::vector<float> x = make_pattern(n_tok * 16, 0.1f, 33);
    const std::vector<float> y_base_f32 = make_pattern(n_tok * 16, 0.25f, 44);

    // 1. scale = 0 produces zero delta
    std::vector<double> y_zero(y_base_f32.begin(), y_base_f32.end());
    apply_host_reference_f64(ad_zero, 1, LoraTarget::AttnQ, x, n_tok, y_zero);
    for (std::size_t i = 0; i < y_zero.size(); ++i) {
        CHECK(y_zero[i] == static_cast<double>(y_base_f32[i]));
    }

    // 2. Stacking +1.0 and -1.0 of the same adapter cancels out to y_base
    std::vector<double> y_cancel(y_base_f32.begin(), y_base_f32.end());
    apply_host_reference_f64(ad_pos, 1, LoraTarget::AttnQ, x, n_tok, y_cancel);
    bool changed = false;
    for (std::size_t i = 0; i < y_cancel.size(); ++i) {
        if (std::fabs(y_cancel[i] - static_cast<double>(y_base_f32[i])) > 1e-4) changed = true;
    }
    CHECK(changed);
    apply_host_reference_f64(ad_neg, 1, LoraTarget::AttnQ, x, n_tok, y_cancel);
    for (std::size_t i = 0; i < y_cancel.size(); ++i) {
        CHECK(std::fabs(y_cancel[i] - static_cast<double>(y_base_f32[i])) < 1e-12);
    }

    // 3. Multi-adapter stacking (ad_pos + ad_two) equals sum of individual deltas
    std::vector<double> y_stacked(y_base_f32.begin(), y_base_f32.end());
    apply_host_reference_f64(ad_pos, 1, LoraTarget::AttnQ, x, n_tok, y_stacked);
    apply_host_reference_f64(ad_two, 1, LoraTarget::AttnQ, x, n_tok, y_stacked);

    std::vector<double> d1(n_tok * 16, 0.0), d2(n_tok * 16, 0.0);
    apply_host_reference_f64(ad_pos, 1, LoraTarget::AttnQ, x, n_tok, d1);
    apply_host_reference_f64(ad_two, 1, LoraTarget::AttnQ, x, n_tok, d2);
    for (std::size_t i = 0; i < y_stacked.size(); ++i) {
        const double expected = static_cast<double>(y_base_f32[i]) + d1[i] + d2[i];
        CHECK(std::fabs(y_stacked[i] - expected) < 1e-12);
    }
}

void test_negative_cases(const TempDir& tmp) {
    const LoraModelSchema schema = make_test_schema();
    LoraAdapterData out;
    std::string err;

    auto expect_fail = [&](const std::vector<uint8_t>& img,
                           std::string_view expected_err,
                           float scale = 1.0f) {
        err.clear();
        const bool ok = load_lora_gguf_memory(img.data(), img.size(), "bad.lora.gguf", scale, schema, out, err);
        CHECK_MSG(!ok, "unexpectedly succeeded; wanted error containing: " + std::string(expected_err));
        if (!ok) {
            CHECK_MSG(has_substr(err, expected_err),
                      "got error '" + err + "', expected substring '" + std::string(expected_err) + "'");
        }
    };

    // Case 1: Empty / truncated / bad GGUF magic / bad version / big-endian
    expect_fail({}, "too small");
    expect_fail(std::vector<uint8_t>(16, 'G'), "too small");
    {
        ByteBuf bad_magic;
        bad_magic.raw("BAD!").u32(3u).u64(1u).u64(1u).raw(std::string(32, '\0'));
        expect_fail(bad_magic.data, "invalid GGUF magic");
    }
    {
        LoraGgufBuilder v1 = standard_lora_header(16.0f, "qwen4moe", 1u);
        v1.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        v1.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, std::vector<float>(64, 0.1f));
        expect_fail(v1.build(), "unsupported GGUF version");
    }
    {
        LoraGgufBuilder be = standard_lora_header(16.0f, "qwen4moe", 0x03000000u);
        be.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        be.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, std::vector<float>(64, 0.1f));
        expect_fail(be.build(), "big-endian");
    }

    // Case 2: Wrong general.type
    {
        LoraGgufBuilder b;
        b.kv_str("general.type", "model").kv_str("adapter.type", "lora").kv_f32("adapter.lora.alpha", 8.0f);
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, std::vector<float>(64, 0.1f));
        expect_fail(b.build(), "general.type == 'adapter'");
    }

    // Case 3: Wrong adapter.type
    {
        LoraGgufBuilder b;
        b.kv_str("general.type", "adapter").kv_str("adapter.type", "cvec").kv_f32("adapter.lora.alpha", 8.0f);
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, std::vector<float>(64, 0.1f));
        expect_fail(b.build(), "adapter.type == 'lora'");
    }

    // Case 4: Architecture mismatch
    {
        LoraGgufBuilder b = standard_lora_header(16.0f, "other_arch");
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, std::vector<float>(64, 0.1f));
        expect_fail(b.build(), "architecture mismatch");
    }

    // Case 5: NaN, Inf, zero, negative, or missing adapter.lora.alpha
    for (float bad_alpha : {0.0f, -4.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        LoraGgufBuilder b = standard_lora_header(bad_alpha);
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, std::vector<float>(64, 0.1f));
        expect_fail(b.build(), "adapter.lora.alpha");
    }

    // Case 6: Non-finite user scale or float32 effective-scale overflow
    {
        LoraGgufBuilder b = standard_lora_header(1.0e30f);
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, std::vector<float>(64, 0.1f));
        const auto img = b.build();
        expect_fail(img, "non-finite LoRA scale", std::numeric_limits<float>::quiet_NaN());
        expect_fail(img, "overflows float32", 1.0e20f);
    }

    // Case 7: Missing .lora_b (unpaired .lora_a) and duplicate .lora_a
    {
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        expect_fail(b.build(), "missing .lora_b");
    }
    {
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("blk.1.attn_q.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, std::vector<float>(64, 0.1f));
        expect_fail(b.build(), "duplicate LoRA A");
    }

    // Case 8: Rank mismatch between .lora_a and .lora_b, and rank > kMaxLoraRank
    {
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {8, 16}, LoraDType::F32, std::vector<float>(128, 0.1f));
        expect_fail(b.build(), "expected [4, 16]");
    }
    {
        const uint64_t big_r = static_cast<uint64_t>(kMaxLoraRank + 1);
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, big_r}, LoraDType::F16,
                       std::vector<float>(16 * static_cast<std::size_t>(big_r), 0.0f));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {big_r, 16}, LoraDType::F16,
                       std::vector<float>(static_cast<std::size_t>(big_r) * 16, 0.0f));
        expect_fail(b.build(), "unsupported LoRA rank");
    }

    // Case 9: Wrong n_in on .lora_a or wrong n_out on .lora_b
    {
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {32, 4}, LoraDType::F32, std::vector<float>(128, 0.1f));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, std::vector<float>(64, 0.1f));
        expect_fail(b.build(), "expected [16, r]");
    }
    {
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 32}, LoraDType::F32, std::vector<float>(128, 0.1f));
        expect_fail(b.build(), "expected [4, 16]");
    }

    // Case 10: NaN / Inf in F32, F16, and BF16 payloads
    {
        std::vector<float> vals(64, 0.1f);
        vals[19] = std::numeric_limits<float>::quiet_NaN();
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, vals);
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, std::vector<float>(64, 0.1f));
        expect_fail(b.build(), "contains NaN or Inf");
    }
    {
        ByteBuf f16_nan;
        for (int i = 0; i < 64; ++i) f16_nan.u16(i == 7 ? uint16_t{0x7E00u} : uint16_t{0x3C00u});
        LoraGgufBuilder b = standard_lora_header();
        b.raw_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, static_cast<uint32_t>(LoraDType::F16), f16_nan.data);
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F16, std::vector<float>(64, 0.1f));
        expect_fail(b.build(), "contains F16 NaN or Inf");
    }
    {
        ByteBuf bf16_inf;
        for (int i = 0; i < 64; ++i) bf16_inf.u16(i == 11 ? uint16_t{0xFF80u} : uint16_t{0x3F80u});
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::BF16, std::vector<float>(64, 0.1f));
        b.raw_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, static_cast<uint32_t>(LoraDType::BF16), bf16_inf.data);
        expect_fail(b.build(), "contains BF16 NaN or Inf");
    }

    // Case 11: Out-of-bounds tensor offset and unaligned tensor offset
    {
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, std::vector<float>(64, 0.1f));
        expect_fail(b.build(true, 16), "exceeds file bounds");
    }
    {
        LoraGgufBuilder b = standard_lora_header();
        b.raw_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, 0u, std::vector<uint8_t>(256, 0u), 8);
        b.raw_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, 0u, std::vector<uint8_t>(256, 0u), 320);
        expect_fail(b.build(), "not aligned");
    }

    // Case 12: Dimension multiplication overflow and quantized tensor type rejection
    {
        LoraGgufBuilder b = standard_lora_header();
        b.raw_tensor("blk.1.attn_q.weight.lora_a", {uint64_t{1} << 40, uint64_t{1} << 40}, 0u, {});
        expect_fail(b.build(), "overflowing dimensions");
    }
    {
        LoraGgufBuilder b = standard_lora_header();
        b.raw_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, 8u /* quantized Q8_0 id */, std::vector<uint8_t>(256, 0u));
        b.raw_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, 8u, std::vector<uint8_t>(256, 0u));
        expect_fail(b.build(), "unsupported GGUF tensor type");
    }

    // Routed pairs, mixed spans, disjoint zero slices and per-projection scaling.
    const std::string gate = "blk.0.ffn_gate_exps.weight";
    for (const auto dt : {LoraDType::F32, LoraDType::F16, LoraDType::BF16}) {
        auto b = standard_lora_header();
        b.kv_f32("adapter.lora.alpha." + gate, 12);
        std::vector<float> a(16 * 4 * 8, -0.0f), w(4 * 32 * 8);
        a[0] = w[128] = 1;
        b.typed_tensor(gate + ".lora_a", {16, 4, 8}, dt, a);
        b.typed_tensor(gate + ".lora_b", {4, 32, 8}, dt, w);
        b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, dt, make_pattern(64, 0.1f, 2));
        b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, dt, make_pattern(64, 0.1f, 3));
        const auto image = b.build();
        for (float scale : {0.7f, 0.5f}) {
            CHECK_MSG(load_lora_gguf_memory(image.data(), image.size(), "mixed", scale, schema, out, err), err);
            CHECK(out.pairs.size() == 2);
            for (const auto& pair : out.pairs) {
                if (pair.target != LoraTarget::MoeGateExps) continue;
                CHECK(pair.n_experts == 8);
                CHECK(out.pair_effective_scale(pair) == 3.0f * scale);
                CHECK(lora_active_slices(pair).empty());
            }
        }
    }
    for (int problem = 0; problem < 8; ++problem) {
        auto b = standard_lora_header();
        if (problem == 7) b.kv_f32(gate + ".lora_alpha", -1);
        const auto name = problem == 5 ? "blk.0.ssm_alpha.weight" : gate;
        b.raw_tensor(name + ".lora_a", {problem == 2 ? 15u : 16u, 4, 8}, 1u, std::vector<uint8_t>(1024));
        if (problem != 0)
            b.raw_tensor(name + ".lora_b", {problem == 3 ? 5u : 4u, 32, problem == 1 ? 7u : 8u},
                         1u, std::vector<uint8_t>(2560), problem == 4 ? 32 : -1);
        if (problem == 6) {
            b.raw_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, 1u, std::vector<uint8_t>(128), 512);
            b.raw_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, 1u, std::vector<uint8_t>(128), 3840);
        }
        const char* errors[] = {"incomplete", "expert count", "shape", "shape", "overlap",
                                "dimensions", "overlap", "alpha override"};
        expect_fail(b.build(), errors[problem]);
    }
    {
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("token_embd.weight.lora_a", {16, 4}, LoraDType::F16, std::vector<float>(64, 0.1f));
        b.typed_tensor("token_embd.weight.lora_b", {4, 100}, LoraDType::F16, std::vector<float>(400, 0.1f));
        expect_fail(b.build(), "unsupported token embedding LoRA tensor");
    }

    // Case 14: MTP drafter block and out-of-range block diagnostics
    {
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("blk.4.attn_q.weight.lora_a", {16, 4}, LoraDType::F16, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.4.attn_q.weight.lora_b", {4, 16}, LoraDType::F16, std::vector<float>(64, 0.1f));
        expect_fail(b.build(), "targets MTP drafter block 4");
    }
    {
        LoraGgufBuilder b = standard_lora_header();
        b.typed_tensor("blk.9.attn_q.weight.lora_a", {16, 4}, LoraDType::F16, std::vector<float>(64, 0.1f));
        b.typed_tensor("blk.9.attn_q.weight.lora_b", {4, 16}, LoraDType::F16, std::vector<float>(64, 0.1f));
        expect_fail(b.build(), "targets layer 9, model has 4 layers");
    }

    // Case 15: Missing file on disk
    CHECK(!load_lora_gguf_file((tmp.dir / "does_not_exist.lora.gguf").string(), 1.0f, schema, out, err));
    CHECK(has_substr(err, "cannot open"));
    CHECK(!load_lora_gguf_file("", 1.0f, schema, out, err));
    CHECK(!load_lora_gguf_memory(nullptr, 64, "null", 1.0f, schema, out, err));

    // Case 16 (P1-C): Strict general.architecture checks (empty "", qwen35moe, wrong geometry with matching shapes)
    {
        LoraModelSchema q4_schema = schema;
        q4_schema.accepted_architectures = {"qwen4exp", "qwen4_moe", "qwen4moe", "qwen4exp_q4_lite", "q4_lite"};

        LoraGgufBuilder empty_arch = standard_lora_header(16.0f, "");
        empty_arch.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F16, std::vector<float>(64, 0.1f));
        empty_arch.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F16, std::vector<float>(64, 0.1f));
        expect_fail(empty_arch.build(), "general.architecture must be a non-empty");

        for (const char* bad_arch : {"qwen35moe", "flash_next", "glimmer"}) {
            LoraGgufBuilder b = standard_lora_header(16.0f, bad_arch);
            b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F16, std::vector<float>(64, 0.1f));
            b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F16, std::vector<float>(64, 0.1f));
            CHECK(!load_lora_gguf_memory(b.build().data(), b.build().size(), "bad_arch", 1.0f, q4_schema, out, err));
            CHECK_MSG(has_substr(err, "architecture mismatch"), err);
        }

        // Absent general.architecture key remains valid when shapes match.
        LoraGgufBuilder no_arch;
        no_arch.kv_str("general.type", "adapter")
               .kv_str("adapter.type", "lora")
               .kv_f32("adapter.lora.alpha", 16.0f)
               .typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F16, std::vector<float>(64, 0.1f))
               .typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F16, std::vector<float>(64, 0.1f));
        const auto no_arch_img = no_arch.build();
        CHECK_MSG(load_lora_gguf_memory(no_arch_img.data(), no_arch_img.size(), "no_arch", 1.0f, q4_schema, out, err), err);
    }

    // Case 17 (P1-D): Tensor byte-range overlap checks (exact coincidence, partial overlap, cross-pair overlap, touching)
    {
        const std::vector<uint8_t> pay128(128, 0u);
        // Exact coincidence A.offset == B.offset == 0
        LoraGgufBuilder same_off = standard_lora_header();
        same_off.raw_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, 1u, pay128, 0);
        same_off.raw_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, 1u, {}, 0);
        expect_fail(same_off.build(), "overlapping tensor payload ranges");

        // Partial overlap [0, 128) and [64, 192)
        LoraGgufBuilder part_off = standard_lora_header();
        part_off.raw_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, 1u, std::vector<uint8_t>(192, 0u), 0);
        part_off.raw_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, 1u, {}, 64);
        expect_fail(part_off.build(), "overlapping tensor payload ranges");

        // Cross-pair overlap: pair 0 uses [0, 128) and [128, 256), pair 1 A starts at 192
        LoraGgufBuilder cross_off = standard_lora_header();
        cross_off.raw_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, 1u, std::vector<uint8_t>(384, 0u), 0);
        cross_off.raw_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, 1u, {}, 128);
        cross_off.raw_tensor("blk.3.attn_q.weight.lora_a", {16, 4}, 1u, {}, 192);
        cross_off.raw_tensor("blk.3.attn_q.weight.lora_b", {4, 16}, 1u, {}, 256);
        expect_fail(cross_off.build(), "overlapping tensor payload ranges");

        // Exact boundary touching [0, 128) and [128, 256) with alignment 32 is valid
        LoraGgufBuilder touch = standard_lora_header();
        touch.raw_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, 1u, pay128, 0);
        touch.raw_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, 1u, pay128, 128);
        const auto touch_img = touch.build();
        CHECK_MSG(load_lora_gguf_memory(touch_img.data(), touch_img.size(), "touch", 1.0f, schema, out, err), err);
    }

    // Case 18 (P2-G): Non-zero effective scale underflowing float32 to zero + header budget inside metadata arrays
    {
        LoraGgufBuilder tiny_alpha = standard_lora_header(1e-30f);
        tiny_alpha.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 16}, LoraDType::F16, std::vector<float>(256, 0.1f));
        tiny_alpha.typed_tensor("blk.1.attn_q.weight.lora_b", {16, 16}, LoraDType::F16, std::vector<float>(256, 0.1f));
        expect_fail(tiny_alpha.build(), "underflows float32 to zero", 1e-20f);

        // Virtual reader with > 128 MiB file size but a metadata array exceeding the 64 MiB header budget.
        class OversizedHeaderReader final : public lora_detail::LoraByteReader {
        public:
            explicit OversizedHeaderReader(std::vector<uint8_t> prefix) : prefix_(std::move(prefix)) {}
            uint64_t size() const noexcept override { return 160ULL << 20; }
            uint64_t tell() const noexcept override { return pos_; }
            bool seek(uint64_t pos) override {
                if (pos > size()) return false;
                pos_ = pos;
                return true;
            }
            bool read_bytes(void* dst, std::size_t n) override {
                if (static_cast<uint64_t>(n) > remaining()) return false;
                auto* out_p = static_cast<uint8_t*>(dst);
                for (std::size_t i = 0; i < n; ++i) {
                    const uint64_t at = pos_ + i;
                    out_p[i] = at < prefix_.size() ? prefix_[static_cast<std::size_t>(at)] : 0u;
                }
                pos_ += n;
                return true;
            }
        private:
            std::vector<uint8_t> prefix_;
            uint64_t pos_ = 0;
        };
        ByteBuf hdr;
        hdr.raw("GGUF").u32(3u).u64(2ULL).u64(2ULL);
        // Key 0: bool array of 80 MiB (> 64 MiB header budget, < 160 MiB file size)
        hdr.str("huge.bools").u32(9u).u32(7u).u64(80ULL << 20);
        OversizedHeaderReader vr(std::move(hdr.data));
        CHECK(!lora_detail::load_lora_gguf_reader(vr, "huge_hdr", 1.0f, schema, out, err));
    }

    // Case 19: Phase 2A Muse-Glimmer & Hy4.1-Flash schemas, SM86 RoPE row permutation, and dual-arch conflict checks
    {
        // Dual general.architecture + tundra.base.architecture conflict rejected in loader as well as manifest.
        LoraModelSchema q4_schema = schema;
        q4_schema.accepted_architectures = {"qwen4exp", "qwen4_moe", "qwen4moe", "qwen4exp_q4_lite", "q4_lite"};

        LoraGgufBuilder conflict = standard_lora_header(16.0f, "qwen35moe");
        conflict.kv_str("tundra.base.architecture", "qwen4moe");
        conflict.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F16, std::vector<float>(64, 0.1f));
        conflict.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F16, std::vector<float>(64, 0.1f));
        CHECK(!load_lora_gguf_memory(conflict.build().data(), conflict.build().size(), "conflict", 1.0f, q4_schema, out, err));

        LoraGgufBuilder bad_base_override = standard_lora_header(16.0f, "qwen4exp");
        bad_base_override.kv_str("tundra.base.architecture", "flash_next");
        bad_base_override.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F16, std::vector<float>(64, 0.1f));
        bad_base_override.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F16, std::vector<float>(64, 0.1f));
        CHECK(!load_lora_gguf_memory(bad_base_override.build().data(), bad_base_override.build().size(),
                                     "bad_base_override", 1.0f, q4_schema, out, err));
        CHECK_MSG(has_substr(err, "architecture mismatch"), err);

        // Muse-Glimmer miniature schema + SM86 split-half RoPE B-row permutation check (head_dim = 8, 2 heads -> n_out = 16).
        const LoraModelSchema gl_schema = make_glimmer_lora_schema(2, 16, 32, 2, 1, 8, 24);
        LoraGgufBuilder gl_b = standard_lora_header(16.0f, "muse-glimmer");
        std::vector<float> q_b_vals(4 * 16);
        for (int row = 0; row < 16; ++row) {
            for (int k = 0; k < 4; ++k) q_b_vals[static_cast<std::size_t>(row * 4 + k)] = static_cast<float>(row * 10 + k);
        }
        gl_b.typed_tensor("blk.0.attn_q.weight.lora_a", {16, 4}, LoraDType::F32, make_pattern(64, 0.1f, 1));
        gl_b.typed_tensor("blk.0.attn_q.weight.lora_b", {4, 16}, LoraDType::F32, q_b_vals);
        gl_b.typed_tensor("blk.0.attn_gate.weight.lora_a", {16, 4}, LoraDType::F16, make_pattern(64, 0.1f, 2));
        gl_b.typed_tensor("blk.0.attn_gate.weight.lora_b", {4, 16}, LoraDType::F16, make_pattern(64, 0.1f, 3));
        gl_b.typed_tensor("output.weight.lora_a", {16, 4}, LoraDType::BF16, make_pattern(64, 0.1f, 4));
        gl_b.typed_tensor("output.weight.lora_b", {4, 24}, LoraDType::BF16, make_pattern(96, 0.1f, 5));
        const auto gl_img = gl_b.build();
        LoraAdapterData gl_ad;
        CHECK_MSG(load_lora_gguf_memory(gl_img.data(), gl_img.size(), "glimmer.lora.gguf", 1.0f, gl_schema, gl_ad, err), err);
        CHECK(gl_ad.pairs.size() == 3u);
        CHECK(permute_glimmer_sm86_rope_lora_b(gl_ad, /*head_dim=*/8));
        // Head 0 (rows 0..7): dst 0..3 <- even src 0,2,4,6; dst 4..7 <- odd src 1,3,5,7.
        for (const LoraPairData& p : gl_ad.pairs) {
            if (p.target == LoraTarget::AttnQ) {
                for (int dst_r = 0; dst_r < 16; ++dst_r) {
                    const int src_r = (dst_r / 8) * 8 + (dst_r % 4) * 2 + (dst_r % 8) / 4;
                    float got0 = 0.0f;
                    std::memcpy(&got0, p.b_bytes.data() + static_cast<std::size_t>(dst_r * 4) * sizeof(float), sizeof(float));
                    CHECK(std::fabs(got0 - static_cast<float>(src_r * 10)) < 1e-6f);
                }
            }
        }

        // Hy4.1-Flash miniature schema covering block 0 (dense+sparse), block 1 (MoE+sparse+Engram), block 2 (MoE+sliding),
        // output_hc_fn.weight + output.weight, MTP block rejection, and 3D MLA / MoE rejection.
        const LoraModelSchema hy_schema = make_hy41_lora_schema(
            /*trunk_blocks=*/3, /*n_mtp_blocks=*/1, /*hidden_dim=*/16, /*hc_mult=*/4, /*vocab_size=*/32,
            /*dense_ff=*/24, /*n_experts=*/8, /*expert_dim=*/12, /*expert_ff=*/12, /*n_shared_experts=*/1,
            /*q_lora_rank=*/8, /*kv_a_width=*/10, /*qk_head_dim=*/4, /*v_head_dim=*/4,
            /*idx_heads=*/2, /*idx_key_dim=*/8, /*engram_heads=*/2, /*engram_head_dim=*/4);

        LoraGgufBuilder hy_b = standard_lora_header(16.0f, "hy_v4_flash");
        auto add_hy_pair = [&](std::string_view base, uint64_t nin, uint64_t nout) {
            hy_b.typed_tensor(std::string(base) + ".lora_a", {nin, 4}, LoraDType::F16,
                              make_pattern(static_cast<std::size_t>(nin * 4), 0.05f, 1));
            hy_b.typed_tensor(std::string(base) + ".lora_b", {4, nout}, LoraDType::F16,
                              make_pattern(static_cast<std::size_t>(4 * nout), 0.05f, 2));
        };
        add_hy_pair("output.weight", 16, 32);
        add_hy_pair("output_hc_fn.weight", 64, 4);
        // Block 0: sparse (heads = 32) + dense FFN
        add_hy_pair("blk.0.hc_attn_fn.weight", 64, 8);
        add_hy_pair("blk.0.attn_q_a.weight", 16, 8);
        add_hy_pair("blk.0.attn_q_b.weight", 8, 128);
        add_hy_pair("blk.0.attn_kv_a_mqa.weight", 16, 10);
        add_hy_pair("blk.0.attn_gate.weight", 16, 128);
        add_hy_pair("blk.0.attn_output.weight", 128, 16);
        add_hy_pair("blk.0.indexer.attn_k.weight", 16, 8);
        add_hy_pair("blk.0.indexer.attn_q_b.weight", 8, 16);
        add_hy_pair("blk.0.indexer.proj.weight", 16, 2);
        add_hy_pair("blk.0.indexer_compressor_gate.weight", 8, 8);
        add_hy_pair("blk.0.indexer_compressor_value.weight", 8, 8);
        add_hy_pair("blk.0.ffn_gate.weight", 16, 24);
        add_hy_pair("blk.0.ffn_up.weight", 16, 24);
        add_hy_pair("blk.0.ffn_down.weight", 24, 16);
        // Block 1: sparse (heads = 32) + Engram + latent MoE + shared expert
        add_hy_pair("blk.1.engram_kv.weight", 8, 80);
        add_hy_pair("blk.1.ffn_gate_inp.weight", 16, 8);
        add_hy_pair("blk.1.ffn_routed_down.weight", 16, 12);
        add_hy_pair("blk.1.ffn_routed_up.weight", 12, 16);
        add_hy_pair("blk.1.ffn_gate_shexp.weight", 16, 12);
        add_hy_pair("blk.1.ffn_up_shexp.weight", 16, 12);
        add_hy_pair("blk.1.ffn_down_shexp.weight", 12, 16);
        // Block 2: sliding (heads = 64 -> q_b / gate / output width = 256)
        add_hy_pair("blk.2.attn_q_b.weight", 8, 256);
        add_hy_pair("blk.2.attn_output.weight", 256, 16);
        const auto hy_img = hy_b.build();
        LoraAdapterData hy_ad;
        CHECK_MSG(load_lora_gguf_memory(hy_img.data(), hy_img.size(), "hy41.lora.gguf", 1.0f, hy_schema, hy_ad, err), err);
        CHECK(hy_ad.pairs.size() == 25u);

        // Hy4.1 negative checks: MTP block 3, 3D attn_k_b, per_layer_token_embd
        LoraGgufBuilder hy_mtp = standard_lora_header(16.0f, "hy_v4_flash");
        hy_mtp.typed_tensor("blk.3.attn_q_a.weight.lora_a", {16, 4}, LoraDType::F16, std::vector<float>(64, 0.1f));
        hy_mtp.typed_tensor("blk.3.attn_q_a.weight.lora_b", {4, 8}, LoraDType::F16, std::vector<float>(32, 0.1f));
        CHECK(!load_lora_gguf_memory(hy_mtp.build().data(), hy_mtp.build().size(), "hy_mtp", 1.0f, hy_schema, out, err));
        CHECK_MSG(has_substr(err, "targets MTP drafter block 3"), err);

        LoraGgufBuilder hy_3d_mla = standard_lora_header(16.0f, "hy_v4_flash");
        hy_3d_mla.raw_tensor("blk.0.attn_k_b.weight.lora_a", {16, 4, 8}, 1u, std::vector<uint8_t>(1024, 0u));
        hy_3d_mla.raw_tensor("blk.0.attn_k_b.weight.lora_b", {4, 16, 8}, 1u, std::vector<uint8_t>(1024, 0u));
        CHECK(!load_lora_gguf_memory(hy_3d_mla.build().data(), hy_3d_mla.build().size(), "hy_3d", 1.0f, hy_schema, out, err));
        CHECK_MSG(has_substr(err, "unsupported 3D LoRA tensor"), err);

        LoraGgufBuilder hy_3d_moe = standard_lora_header(16.0f, "hy_v4_flash");
        hy_3d_moe.raw_tensor("blk.1.ffn_gate_exps.weight.lora_a", {16, 4, 8}, 1u, std::vector<uint8_t>(1024, 0u));
        hy_3d_moe.raw_tensor("blk.1.ffn_gate_exps.weight.lora_b", {4, 12, 8}, 1u, std::vector<uint8_t>(768, 0u));
        CHECK(!load_lora_gguf_memory(hy_3d_moe.build().data(), hy_3d_moe.build().size(), "hy_3d_moe", 1.0f, hy_schema, out, err));
        CHECK_MSG(has_substr(err, "unsupported 3D MoE expert LoRA tensor"), err);

        LoraGgufBuilder gl_3d_moe = standard_lora_header(16.0f, "muse-glimmer");
        gl_3d_moe.raw_tensor("blk.0.ffn_gate_exps.weight.lora_a", {16, 4, 8}, 1u, std::vector<uint8_t>(1024, 0u));
        gl_3d_moe.raw_tensor("blk.0.ffn_gate_exps.weight.lora_b", {4, 32, 8}, 1u, std::vector<uint8_t>(2048, 0u));
        CHECK(!load_lora_gguf_memory(gl_3d_moe.build().data(), gl_3d_moe.build().size(), "gl_3d_moe", 1.0f, gl_schema, out, err));
        CHECK_MSG(has_substr(err, "unsupported 3D MoE expert LoRA tensor"), err);

        LoraGgufBuilder hy_ple = standard_lora_header(16.0f, "hy_v4_flash");
        hy_ple.typed_tensor("per_layer_token_embd.weight.lora_a", {16, 4}, LoraDType::F16, std::vector<float>(64, 0.1f));
        hy_ple.typed_tensor("per_layer_token_embd.weight.lora_b", {4, 64}, LoraDType::F16, std::vector<float>(256, 0.1f));
        CHECK(!load_lora_gguf_memory(hy_ple.build().data(), hy_ple.build().size(), "hy_ple", 1.0f, hy_schema, out, err));
        CHECK_MSG(has_substr(err, "unsupported token embedding LoRA tensor"), err);
    }
}

void test_truncation_and_fuzz_safety() {
    const LoraModelSchema schema = make_test_schema();
    LoraGgufBuilder b = standard_lora_header(16.0f);
    b.typed_tensor("blk.1.attn_q.weight.lora_a", {16, 4}, LoraDType::F16, make_pattern(64, 0.05f, 7));
    b.typed_tensor("blk.1.attn_q.weight.lora_b", {4, 16}, LoraDType::F16, make_pattern(64, 0.05f, 8));
    const std::vector<uint8_t> valid = b.build();

    LoraAdapterData out;
    std::string err;
    CHECK(load_lora_gguf_memory(valid.data(), valid.size(), "valid", 1.0f, schema, out, err));

    // Every strict prefix of a single-pair aligned file must be rejected without crashing.
    for (std::size_t cut = 0; cut < valid.size(); ++cut) {
        const bool ok = load_lora_gguf_memory(valid.data(), cut, "prefix", 1.0f, schema, out, err);
        CHECK(!ok);
    }

    // Random byte corruption and truncation under ASan / UBSan.
    std::mt19937 rng(20261230u);
    int rejected = 0;
    for (int iter = 0; iter < 2000; ++iter) {
        std::vector<uint8_t> mutated = valid;
        const int edits = 1 + static_cast<int>(rng() % 4u);
        for (int e = 0; e < edits && !mutated.empty(); ++e) {
            const std::size_t idx = rng() % mutated.size();
            switch (rng() % 4u) {
                case 0: mutated[idx] = static_cast<uint8_t>(rng() & 0xFFu); break;
                case 1: mutated[idx] ^= static_cast<uint8_t>(1u << (rng() % 8u)); break;
                case 2: mutated[idx] = 0xFFu; break;
                default: mutated.resize(idx); break;
            }
        }
        err.clear();
        if (!load_lora_gguf_memory(mutated.data(), mutated.size(), "fuzz", 1.0f, schema, out, err)) {
            ++rejected;
            CHECK(!err.empty());
        } else {
            // Any accepted mutation (e.g. finite weight bit flip) must keep finite payloads and exact sizes.
            for (const LoraPairData& p : out.pairs) {
                CHECK(p.a_bytes.size() == static_cast<std::size_t>(p.n_in * p.rank) * lora_dtype_bytes(p.a_type));
                CHECK(p.b_bytes.size() == static_cast<std::size_t>(p.rank * p.n_out) * lora_dtype_bytes(p.b_type));
            }
        }
    }
    CHECK(rejected > 500);
}

void test_phase2c_nano_dsv41_and_tp_sharding() {
    std::string err;

    // 1. Canonical adapter name, URL encoding, scale list parsing, and env scale application.
    CHECK(lora_canonical_adapter_name("/path/to/style.lora.gguf") == "style");
    CHECK(lora_canonical_adapter_name("C:\\dir\\code.GGUF") == "code");
    CHECK(lora_url_encode_token("a b:c,d%e") == "a%20b%3Ac%2Cd%25e");
    {
        std::vector<float> scales;
        CHECK_MSG(parse_lora_scales_delim("1.0, 0, -0.5, 0.25", ',', scales, err), err);
        CHECK(scales.size() == 4u && scales[0] == 1.0f && scales[1] == 0.0f &&
              scales[2] == -0.5f && scales[3] == 0.25f);
        CHECK(!parse_lora_scales_delim("1.0,nan", ',', scales, err));
        CHECK(!parse_lora_scales_delim("1.0,1e-50", ',', scales, err));
        std::vector<LoraArgSpec> specs = {
            {"a.lora.gguf", 1.0f, false},
            {"b.lora.gguf", 0.25f, true},
        };
        CHECK_MSG(apply_lora_scale_env("0.5;0.75", specs, 0u, err), err);
        CHECK(specs[0].scale == 0.5f && specs[0].scale_explicit &&
              specs[1].scale == 0.25f && specs[1].scale_explicit);
    }

    // 2. Mistral 5 Nano SM86 schema (GDP + DSA + Dense + 3D MoE experts + LmHead).
    {
        const std::vector<NemochonkLoraBlockDesc> blocks = {
            {/*is_dsa=*/true,  /*ffn_kind=*/1},
            {/*is_dsa=*/false, /*ffn_kind=*/2},
        };
        const LoraModelSchema nano_schema = make_nemochonk_lora_schema(
            blocks,
            /*dim=*/24, /*hidden_dim=*/36, /*vocab_size=*/32,
            /*n_heads=*/6, /*n_kv_heads=*/1, /*head_dim=*/4,
            /*dsa_n_heads=*/4, /*dsa_head_dim=*/4,
            /*gdp_q_dim=*/24, /*gdp_k_dim=*/24, /*gdp_v_dim=*/24, /*gdp_o_dim=*/12,
            /*gdp_n_v_heads=*/6, /*gdp_num_hh=*/2,
            /*num_experts=*/4, /*expert_latent_dim=*/12, /*expert_hidden_dim=*/24);
        LoraGgufBuilder b = standard_lora_header(8.0f, "nemochonk");
        auto add2d = [&](std::string_view name, int in_d, int out_d, int r, int seed) {
            b.typed_tensor(std::string(name) + ".lora_a", {static_cast<uint64_t>(in_d), static_cast<uint64_t>(r)},
                           LoraDType::F16, make_pattern(static_cast<std::size_t>(in_d * r), 0.05f, seed));
            b.typed_tensor(std::string(name) + ".lora_b", {static_cast<uint64_t>(r), static_cast<uint64_t>(out_d)},
                           LoraDType::F16, make_pattern(static_cast<std::size_t>(r * out_d), 0.04f, seed + 1));
        };
        auto add3d = [&](std::string_view name, int in_d, int out_d, int n_exp, int r, int seed) {
            b.typed_tensor(std::string(name) + ".lora_a",
                           {static_cast<uint64_t>(in_d), static_cast<uint64_t>(r), static_cast<uint64_t>(n_exp)},
                           LoraDType::F16, make_pattern(static_cast<std::size_t>(in_d * r * n_exp), 0.05f, seed));
            b.typed_tensor(std::string(name) + ".lora_b",
                           {static_cast<uint64_t>(r), static_cast<uint64_t>(out_d), static_cast<uint64_t>(n_exp)},
                           LoraDType::F16, make_pattern(static_cast<std::size_t>(r * out_d * n_exp), 0.04f, seed + 1));
        };
        // Block 0: DSA + dense FFN
        add2d("blk.0.attn_q.weight", 24, 24, 4, 1);
        add2d("blk.0.attn_k.weight", 24, 4, 4, 3);
        add2d("blk.0.attn_v.weight", 24, 4, 4, 5);
        add2d("blk.0.attn_output.weight", 24, 24, 4, 7);
        add2d("blk.0.ffn_up.weight", 24, 36, 4, 9);
        add2d("blk.0.ffn_down.weight", 36, 24, 4, 11);
        // Block 1: GDP + 3D MoE
        add2d("blk.1.attn_q.weight", 24, 24, 4, 13);
        add2d("blk.1.attn_gate.weight", 24, 12, 4, 15);
        add2d("blk.1.attn_output.weight", 12, 24, 4, 17);
        add2d("blk.1.ffn_gate_inp.weight", 24, 4, 4, 19);
        add2d("blk.1.ffn_latent_down.weight", 24, 12, 4, 21);
        add2d("blk.1.ffn_latent_up.weight", 12, 24, 4, 23);
        add3d("blk.1.ffn_up_exps.weight", 12, 24, 4, 4, 25);
        add3d("blk.1.ffn_down_exps.weight", 24, 12, 4, 4, 27);
        add2d("output.weight", 24, 32, 4, 29);

        const auto img = b.build();
        LoraAdapterData ad;
        CHECK_MSG(load_lora_gguf_memory(img.data(), img.size(), "nano.lora.gguf", 1.0f, nano_schema, ad, err), err);
        CHECK(ad.pairs.size() == 15u);

        // Verify TP2, TP3, TP4 sharding exactness (SliceOut concat == 1x, SliceIn sum across ranks == 1x!).
        for (int tp : {2, 3, 4}) {
            std::vector<LoraAdapterData> sharded(static_cast<std::size_t>(tp));
            for (int r = 0; r < tp; ++r) {
                auto slice_fn = [r, tp](const LoraPairData& pair, LoraTpSlice& sl, std::string& serr) -> bool {
                    switch (pair.target) {
                        case LoraTarget::AttnQ:
                        case LoraTarget::FfnUp:
                        case LoraTarget::MoeUpExps: {
                            if (pair.n_out % tp != 0) {
                                serr = "indivisible out";
                                return false;
                            }
                            const int32_t len = pair.n_out / tp;
                            sl = {LoraTpSlice::Mode::SliceOut, r * len, len};
                            return true;
                        }
                        case LoraTarget::AttnOutput:
                        case LoraTarget::FfnDown:
                        case LoraTarget::MoeDownExps: {
                            if (pair.n_in % tp != 0) {
                                serr = "indivisible in";
                                return false;
                            }
                            const int32_t len = pair.n_in / tp;
                            sl = {LoraTpSlice::Mode::SliceIn, r * len, len};
                            return true;
                        }
                        default:
                            sl = {LoraTpSlice::Mode::Keep, 0, 0};
                            return true;
                    }
                };
                std::vector<LoraAdapterData> one;
                CHECK_MSG(slice_lora_adapters_for_tp({ad}, slice_fn, one, err), err);
                CHECK(one.size() == 1u);
                sharded[static_cast<std::size_t>(r)] = std::move(one[0]);
            }

            // Row-parallel (SliceIn): sum_r delta_r(x_shard_r) == full 1x delta(x) with zero double-counting!
            const std::vector<float> x_down = make_pattern(36, 0.1f, 55);
            std::vector<double> y_ref(24, 0.0);
            apply_host_reference_f64(ad, 0, LoraTarget::FfnDown, x_down, 1, y_ref);
            std::vector<double> y_tp_sum(24, 0.0);
            const int in_per_rank = 36 / tp;
            for (int r = 0; r < tp; ++r) {
                std::vector<float> x_part(x_down.begin() + r * in_per_rank, x_down.begin() + (r + 1) * in_per_rank);
                apply_host_reference_f64(sharded[static_cast<std::size_t>(r)], 0, LoraTarget::FfnDown, x_part, 1, y_tp_sum);
            }
            for (std::size_t i = 0; i < 24; ++i) {
                CHECK(std::fabs(y_tp_sum[i] - y_ref[i]) < 1e-6);
            }

            // Column-parallel (SliceOut): concat_r delta_r(x) == full 1x delta(x)!
            const std::vector<float> x_up = make_pattern(24, 0.1f, 77);
            std::vector<double> y_up_ref(36, 0.0);
            apply_host_reference_f64(ad, 0, LoraTarget::FfnUp, x_up, 1, y_up_ref);
            const int out_per_rank = 36 / tp;
            for (int r = 0; r < tp; ++r) {
                std::vector<double> y_part(static_cast<std::size_t>(out_per_rank), 0.0);
                apply_host_reference_f64(sharded[static_cast<std::size_t>(r)], 0, LoraTarget::FfnUp, x_up, 1, y_part);
                for (int o = 0; o < out_per_rank; ++o) {
                    CHECK(std::fabs(y_part[static_cast<std::size_t>(o)] -
                                    y_up_ref[static_cast<std::size_t>(r * out_per_rank + o)]) < 1e-6);
                }
            }

            // 3D MoE SliceIn (MoeDownExps) + lora_apply_pair_cpu_f32 parity.
            const LoraPairData* full_moe = nullptr;
            for (const auto& p : ad.pairs) {
                if (p.layer == 1 && p.target == LoraTarget::MoeDownExps) full_moe = &p;
            }
            CHECK(full_moe != nullptr && full_moe->n_experts == 4);
            const std::vector<float> x_moe = make_pattern(24, 0.15f, 99);
            for (int e = 0; e < 4; ++e) {
                std::vector<float> y_full(12, 0.0f);
                lora_apply_pair_cpu_f32(*full_moe, ad.pair_effective_scale(*full_moe), e,
                                        x_moe.data(), y_full.data());
                std::vector<float> y_sum(12, 0.0f);
                const int m_per_rank = 24 / tp;
                for (int r = 0; r < tp; ++r) {
                    const LoraPairData* sp = nullptr;
                    for (const auto& p : sharded[static_cast<std::size_t>(r)].pairs) {
                        if (p.layer == 1 && p.target == LoraTarget::MoeDownExps) sp = &p;
                    }
                    CHECK(sp != nullptr && sp->n_in == m_per_rank && sp->n_out == 12);
                    lora_apply_pair_cpu_f32(*sp, sharded[static_cast<std::size_t>(r)].pair_effective_scale(*sp), e,
                                            x_moe.data() + r * m_per_rank, y_sum.data());
                }
                for (std::size_t i = 0; i < 12; ++i) {
                    CHECK(std::fabs(y_sum[i] - y_full[i]) < 1e-5f);
                }
            }
        }
    }

    // 3. DeepSeek-V4.1-Flash schema (MLA + Indexer + HC + Engram + Router + Shared + 3D MoE + LmHead).
    {
        const std::vector<Dsv41LoraLayerDesc> layers = {
            {/*kv_src=*/true, /*has_comp_gate=*/true, /*ix_src=*/true, /*owns_k=*/true, /*has_engram=*/false, /*n_exp=*/4},
            {/*kv_src=*/false, /*has_comp_gate=*/false, /*ix_src=*/false, /*owns_k=*/false, /*has_engram=*/true, /*n_exp=*/4},
        };
        const LoraModelSchema ds_schema = make_dsv41_lora_schema(
            layers,
            /*dim=*/32, /*vocab_size=*/48, /*heads=*/8, /*hd=*/8,
            /*q_lora=*/16, /*o_lora=*/8, /*o_groups=*/2, /*ff=*/16,
            /*hc=*/4, /*ix_heads=*/4, /*ix_hd=*/4, /*n_exp_default=*/4,
            /*eg_in_dim=*/8, /*n_mtp_layers=*/1);
        LoraGgufBuilder b = standard_lora_header(8.0f, "deepseek41");
        auto add2d = [&](std::string_view name, int in_d, int out_d, int r, int seed) {
            b.typed_tensor(std::string(name) + ".lora_a", {static_cast<uint64_t>(in_d), static_cast<uint64_t>(r)},
                           LoraDType::F16, make_pattern(static_cast<std::size_t>(in_d * r), 0.05f, seed));
            b.typed_tensor(std::string(name) + ".lora_b", {static_cast<uint64_t>(r), static_cast<uint64_t>(out_d)},
                           LoraDType::F16, make_pattern(static_cast<std::size_t>(r * out_d), 0.04f, seed + 1));
        };
        auto add3d = [&](std::string_view name, int in_d, int out_d, int n_exp, int r, int seed) {
            b.typed_tensor(std::string(name) + ".lora_a",
                           {static_cast<uint64_t>(in_d), static_cast<uint64_t>(r), static_cast<uint64_t>(n_exp)},
                           LoraDType::F16, make_pattern(static_cast<std::size_t>(in_d * r * n_exp), 0.05f, seed));
            b.typed_tensor(std::string(name) + ".lora_b",
                           {static_cast<uint64_t>(r), static_cast<uint64_t>(out_d), static_cast<uint64_t>(n_exp)},
                           LoraDType::F16, make_pattern(static_cast<std::size_t>(r * out_d * n_exp), 0.04f, seed + 1));
        };
        add2d("blk.0.attn_q_a.weight", 32, 16, 4, 1);
        add2d("blk.0.attn_q_b.weight", 16, 64, 4, 3);
        add2d("blk.0.attn_kv.weight", 32, 8, 4, 5);
        add2d("blk.0.attn_compressor_kv.weight", 32, 8, 4, 7);
        add2d("blk.0.attn_compressor_gate.weight", 32, 8, 4, 9);
        add2d("blk.0.attn_output_a.weight", 64, 16, 4, 11);
        add2d("blk.0.attn_output_b.weight", 16, 32, 4, 13);
        add2d("blk.0.indexer.attn_k.weight", 8, 4, 4, 15);
        add2d("blk.0.indexer.attn_q_b.weight", 16, 16, 4, 17);
        add2d("blk.0.indexer.proj.weight", 32, 4, 4, 19);
        add2d("blk.0.hc_attn_fn.weight", 128, 24, 4, 21);
        add2d("blk.0.hc_ffn_fn.weight", 128, 24, 4, 23);
        add2d("blk.1.engram_kv.weight", 8, 160, 4, 25);
        add2d("blk.1.ffn_gate_inp.weight", 32, 4, 4, 27);
        add2d("blk.1.ffn_gate_shexp.weight", 32, 16, 4, 29);
        add2d("blk.1.ffn_up_shexp.weight", 32, 16, 4, 31);
        add2d("blk.1.ffn_down_shexp.weight", 16, 32, 4, 33);
        add3d("blk.1.ffn_gate_exps.weight", 32, 16, 4, 4, 35);
        add3d("blk.1.ffn_up_exps.weight", 32, 16, 4, 4, 37);
        add3d("blk.1.ffn_down_exps.weight", 16, 32, 4, 4, 39);
        add2d("output.weight", 32, 48, 4, 41);

        const auto img = b.build();
        LoraAdapterData ad;
        CHECK_MSG(load_lora_gguf_memory(img.data(), img.size(), "dsv41.lora.gguf", 1.0f, ds_schema, ad, err), err);
        CHECK(ad.pairs.size() == 21u);
    }
}

void test_nano_tp_shared_and_routed_alignment() {
    using strata::nemochonk::SafetensorsDir;
    using strata::nemochonk::TensorLoc;

    constexpr int64_t kH = 3072;
    constexpr int64_t kI = 4096;
    constexpr int64_t kL = 768;
    constexpr int64_t kV = 262144;

    auto populate = [&](SafetensorsDir& st) {
        auto add = [&](const std::string& name, std::vector<int64_t> shape, uint64_t elem_bytes) {
            TensorLoc loc;
            loc.shard_idx = 0;
            loc.dtype = elem_bytes == 2 ? "BF16" : "U8";
            loc.shape = shape;
            loc.abs_offset = 1024;
            uint64_t elems = 1;
            for (int64_t d : shape) elems *= static_cast<uint64_t>(d);
            loc.nbytes = elems * elem_bytes;
            st.tensors.emplace(name, std::move(loc));
        };
        add("layers.3.feed_forward.shared_experts.w1.weight", {kI, kH}, 2);
        add("layers.3.feed_forward.shared_experts.w1.qscale_weight", {kI, kH / 32}, 1);
        add("layers.3.feed_forward.shared_experts.w2.weight", {kH, kI}, 2);
        add("layers.3.feed_forward.shared_experts.w2.qscale_weight", {kH, kI / 32}, 1);
        add("layers.3.feed_forward.experts.0.w1.weight", {kI, kL / 2}, 1);
        add("layers.3.feed_forward.experts.0.w2.weight", {kL, kI / 2}, 1);
        add("layers.3.feed_forward.experts.0.w2.qscale_weight", {kL, kI / 32}, 1);
        add("output.weight", {kV, kH}, 2);
    };

    // Build a synthetic Nano LoRA adapter with SharedUp, SharedDown, and LmHead for exact TP slice comparison.
    LoraAdapterData ad;
    {
        ad.name = "nano_tp_align";
        ad.alpha = 4.0f;
        ad.user_scale = 1.0f;
        auto add_pair = [&](int32_t layer, LoraTarget tgt, int32_t n_in, int32_t n_out) {
            LoraPairData p;
            p.layer = layer;
            p.target = tgt;
            p.rank = 4;
            p.n_in = n_in;
            p.n_out = n_out;
            p.a_type = LoraDType::F16;
            p.b_type = LoraDType::F16;
            p.a_bytes.assign(static_cast<std::size_t>(4 * n_in) * 2u, 0x3cu);
            p.b_bytes.assign(static_cast<std::size_t>(n_out * 4) * 2u, 0x3cu);
            ad.pairs.push_back(std::move(p));
        };
        add_pair(3, LoraTarget::SharedUp, static_cast<int32_t>(kH), static_cast<int32_t>(kI));
        add_pair(3, LoraTarget::SharedDown, static_cast<int32_t>(kI), static_cast<int32_t>(kH));
        add_pair(-1, LoraTarget::LmHead, static_cast<int32_t>(kH), static_cast<int32_t>(kV));
    }

    for (int tp : {2, 3, 4}) {
        int64_t sh_w1_sum = 0, sh_w2_sum = 0, sh_w2s_sum = 0, exp_w1_sum = 0, voc_sum = 0;
        for (int r = 0; r < tp; ++r) {
            SafetensorsDir st;
            populate(st);
            std::string err;
            CHECK_MSG(st.select_rank(r, /*replicated=*/false, err, tp), err);

            const auto moe_r = SafetensorsDir::tp_slice_range(kI, tp, r, 64);
            const auto voc_r = SafetensorsDir::tp_slice_range(kV, tp, r, 64);
            if (tp == 3) {
                const int64_t want_len = (r == 0) ? 1408 : 1344;
                const int64_t want_off = (r == 0) ? 0 : (r == 1 ? 1408 : 2752);
                CHECK(moe_r.first == want_off && moe_r.second == want_len);
            }

            const TensorLoc* sh_w1 = st.find("layers.3.feed_forward.shared_experts.w1.weight");
            const TensorLoc* sh_w1s = st.find("layers.3.feed_forward.shared_experts.w1.qscale_weight");
            const TensorLoc* sh_w2 = st.find("layers.3.feed_forward.shared_experts.w2.weight");
            const TensorLoc* sh_w2s = st.find("layers.3.feed_forward.shared_experts.w2.qscale_weight");
            const TensorLoc* ex_w1 = st.find("layers.3.feed_forward.experts.0.w1.weight");
            const TensorLoc* ex_w2 = st.find("layers.3.feed_forward.experts.0.w2.weight");
            const TensorLoc* ex_w2s = st.find("layers.3.feed_forward.experts.0.w2.qscale_weight");
            const TensorLoc* out_w = st.find("output.weight");
            CHECK(sh_w1 && sh_w1s && sh_w2 && sh_w2s && ex_w1 && ex_w2 && ex_w2s && out_w);

            // Shared experts sharded geometry MUST match routed expert 64-channel alignment across TP2/TP3/TP4.
            CHECK(sh_w1->shape[0] == moe_r.second && sh_w1->shape[1] == kH);
            CHECK(sh_w1->abs_offset == 1024u + static_cast<uint64_t>(moe_r.first) * static_cast<uint64_t>(kH) * 2u);
            CHECK(sh_w1s->shape[0] == moe_r.second && sh_w1s->shape[1] == kH / 32);
            CHECK(sh_w1s->abs_offset == 1024u + static_cast<uint64_t>(moe_r.first) * static_cast<uint64_t>(kH / 32));

            CHECK(sh_w2->shape[0] == kH && sh_w2->shape[1] == moe_r.second);
            CHECK(sh_w2->col_rank == r);
            CHECK(sh_w2->col_byte_off == static_cast<std::size_t>(moe_r.first) * 2u);
            CHECK(sh_w2s->shape[0] == kH && sh_w2s->shape[1] == moe_r.second / 32);
            CHECK(sh_w2s->col_byte_off == static_cast<std::size_t>(moe_r.first / 32));

            CHECK(ex_w1->shape[0] == moe_r.second);
            CHECK(ex_w2->shape[1] == moe_r.second / 2);
            CHECK(ex_w2->col_byte_off == static_cast<std::size_t>(moe_r.first / 2));
            CHECK(ex_w2s->shape[1] == moe_r.second / 32);
            CHECK(ex_w2s->col_byte_off == static_cast<std::size_t>(moe_r.first / 32));
            CHECK(out_w->shape[0] == voc_r.second);

            // Verify LoRA TP slicing matches the exact same intervals as SafetensorsDir::select_rank.
            auto slice_fn = [&](const LoraPairData& pair, LoraTpSlice& sl, std::string&) -> bool {
                if (pair.target == LoraTarget::SharedUp) {
                    sl = {LoraTpSlice::Mode::SliceOut, static_cast<int32_t>(moe_r.first), static_cast<int32_t>(moe_r.second)};
                } else if (pair.target == LoraTarget::SharedDown) {
                    sl = {LoraTpSlice::Mode::SliceIn, static_cast<int32_t>(moe_r.first), static_cast<int32_t>(moe_r.second)};
                } else if (pair.target == LoraTarget::LmHead) {
                    sl = {LoraTpSlice::Mode::SliceOut, static_cast<int32_t>(voc_r.first), static_cast<int32_t>(voc_r.second)};
                } else {
                    sl = {LoraTpSlice::Mode::Keep, 0, 0};
                }
                return true;
            };
            std::vector<LoraAdapterData> sliced;
            CHECK_MSG(slice_lora_adapters_for_tp({ad}, slice_fn, sliced, err), err);
            CHECK(sliced.size() == 1u && sliced[0].pairs.size() == 3u);
            CHECK(sliced[0].pairs[0].n_out == sh_w1->shape[0]);
            CHECK(sliced[0].pairs[1].n_in == sh_w2->shape[1]);
            CHECK(sliced[0].pairs[2].n_out == out_w->shape[0]);

            // Verify replicated=true leaves shared experts completely unsliced.
            SafetensorsDir st_rep;
            populate(st_rep);
            CHECK_MSG(st_rep.select_rank(r, /*replicated=*/true, err, tp), err);
            CHECK(st_rep.find("layers.3.feed_forward.shared_experts.w1.weight")->shape[0] == kI);
            CHECK(st_rep.find("layers.3.feed_forward.shared_experts.w2.weight")->shape[1] == kI);

            sh_w1_sum += sh_w1->shape[0];
            sh_w2_sum += sh_w2->shape[1];
            sh_w2s_sum += sh_w2s->shape[1];
            exp_w1_sum += ex_w1->shape[0];
            voc_sum += out_w->shape[0];
        }
        CHECK(sh_w1_sum == kI && sh_w2_sum == kI && sh_w2s_sum == kI / 32 && exp_w1_sum == kI && voc_sum == kV);
    }
}

void test_nano_lora_scales_tx_fault_injection() {
    using strata::nemochonk::NcLoraSyncTarget;
    using strata::nemochonk::nc_apply_single_lora_scales_tx;
    using strata::nemochonk::nc_apply_tp_lora_scales_tx;
    using strata::nemochonk::nc_lora_scales_equal;

    struct FakeExec {};
    struct FaultCudaOps {
        int set_dev_calls = 0;
        int sync_calls = 0;
        int destroy_calls = 0;
        int fail_set_dev_at = 0;   // 1-based call index to fail (0 = never)
        int fail_sync_at = 0;      // 1-based call index to fail (0 = never)
        int fail_destroy_at = 0;   // 1-based call index to fail (0 = never)
        std::vector<FakeExec*> destroyed;

        bool set_device(int dev_id, std::string& ce) {
            ++set_dev_calls;
            if (fail_set_dev_at > 0 && set_dev_calls == fail_set_dev_at) {
                ce = "injected set_device failure on dev " + std::to_string(dev_id);
                return false;
            }
            return true;
        }
        bool sync_stream(int stream_id, std::string& ce) {
            ++sync_calls;
            if (fail_sync_at > 0 && sync_calls == fail_sync_at) {
                ce = "injected sync failure on stream " + std::to_string(stream_id);
                return false;
            }
            return true;
        }
        bool destroy_graph_exec(FakeExec* ex, std::string& ce) {
            ++destroy_calls;
            if (fail_destroy_at > 0 && destroy_calls == fail_destroy_at) {
                ce = "injected destroy failure";
                return false;
            }
            destroyed.push_back(ex);
            return true;
        }
    };

    auto compute_bank_digest = [](const std::vector<float>& sc, uint64_t seed, bool has_pairs) -> uint64_t {
        if (!has_pairs) return 0ULL;
        uint64_t h = seed;
        bool nz = false;
        for (float v : sc) {
            if (v != 0.0f) nz = true;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            h ^= static_cast<uint64_t>(bits) * 0x9e3779b97f4a7c15ULL;
            h = (h << 7) | (h >> 57);
        }
        return nz ? h : 0ULL;
    };

    struct StubTpRank {
        int dev_id = 0;
        int stream_id = 0;
        uint64_t seed = 0x1111ULL;
        bool has_pairs = true;
        std::vector<float> bank_scales = {0.0f, 0.0f};
        uint64_t bank_digest = 0ULL;
        uint64_t active_lora_key = 0ULL;
        std::array<FakeExec*, 4> exec{};

        bool present() const noexcept { return true; }
        bool validate_scales(const std::vector<float>& sc, std::string& err) const {
            if (sc.size() != bank_scales.size()) {
                err = "scale count mismatch";
                return false;
            }
            for (float v : sc) {
                if (!std::isfinite(v) || !std::isfinite(v * 4.0f)) {
                    err = "non-finite effective scale";
                    return false;
                }
            }
            return true;
        }
        bool scales_or_key_differ(const std::vector<float>& sc) const {
            return !nc_lora_scales_equal(bank_scales, sc) || active_lora_key != bank_digest;
        }
        std::vector<NcLoraSyncTarget<int>> sync_targets() const { return {{dev_id, stream_id, false}}; }
        int graph_dev() const noexcept { return dev_id; }
        std::array<FakeExec*, 4>& graph_execs() noexcept { return exec; }
        bool commit_scales(const std::vector<float>& sc, std::string& err) {
            if (!validate_scales(sc, err)) return false;
            bank_scales = sc;
            uint64_t h = seed;
            bool nz = false;
            for (float v : sc) {
                if (v != 0.0f) nz = true;
                uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof(bits));
                h ^= static_cast<uint64_t>(bits) * 0x9e3779b97f4a7c15ULL;
                h = (h << 7) | (h >> 57);
            }
            bank_digest = (has_pairs && nz) ? h : 0ULL;
            active_lora_key = bank_digest;
            return true;
        }
    };

    struct StubTpGroup {
        std::vector<StubTpRank>* ranks = nullptr;
        uint64_t root_key = 0ULL;
        uint64_t root_active_key() const noexcept { return root_key; }
        uint64_t compute_group_digest() const noexcept {
            uint64_t h = 14695981039346656037ULL;
            bool any_nz = false;
            for (std::size_t r = 0; r < ranks->size(); ++r) {
                const uint64_t rk = (*ranks)[r].bank_digest;
                if (rk != 0ULL) any_nz = true;
                h ^= rk + 0x9e3779b97f4a7c15ULL + static_cast<uint64_t>(r) * 0xbf58476d1ce4e5b9ULL;
                h *= 1099511628211ULL;
            }
            return any_nz ? h : 0ULL;
        }
        void publish_group_key(uint64_t k) noexcept { root_key = k; }
    };

    // 1) Astra exact TP2 fault sequence: fail device select 1, 2, 3, 4; fail sync 1, 2; fail destroy 1, 2, 3.
    const std::vector<float> old_sc = {0.0f, 0.0f};
    const std::vector<float> new_sc = {1.0f, 0.0f};
    struct TpFaultCase {
        const char* label;
        int fail_dev;
        int fail_sync;
        int fail_destroy;
    };
    const TpFaultCase tp_cases[] = {
        {"set_device_1_sync_r0", 1, 0, 0},
        {"set_device_2_sync_r1", 2, 0, 0},
        {"sync_1_r0", 0, 1, 0},
        {"sync_2_r1", 0, 2, 0},
        {"set_device_3_cleanup_r0", 3, 0, 0},
        {"set_device_4_cleanup_r1", 4, 0, 0},
        {"destroy_1_r0_slot0", 0, 0, 1},
        {"destroy_2_r0_slot1", 0, 0, 2},
        {"destroy_3_r1_slot0", 0, 0, 3},
    };
    for (const TpFaultCase& fc : tp_cases) {
        FakeExec h00, h01, h10, h11;
        std::vector<StubTpRank> ranks(2);
        ranks[0] = StubTpRank{0, 10, 0x1111ULL, true, old_sc, 0ULL, 0ULL, {&h00, &h01, nullptr, nullptr}};
        ranks[1] = StubTpRank{1, 11, 0x2222ULL, true, old_sc, 0ULL, 0ULL, {&h10, &h11, nullptr, nullptr}};
        StubTpGroup grp{&ranks, 0ULL};
        const uint64_t want_r0 = compute_bank_digest(new_sc, 0x1111ULL, true);
        const uint64_t want_r1 = compute_bank_digest(new_sc, 0x2222ULL, true);

        FaultCudaOps ops;
        ops.fail_set_dev_at = fc.fail_dev;
        ops.fail_sync_at = fc.fail_sync;
        ops.fail_destroy_at = fc.fail_destroy;
        std::string err;
        CHECK_MSG(!nc_apply_tp_lora_scales_tx(ranks, grp, ops, new_sc, err), fc.label);
        CHECK_MSG(!err.empty(), fc.label);

        // Critical invariant: NEVER publish new rank or group keys or new bank scales on cleanup/sync failure.
        CHECK_MSG(ranks[0].bank_scales == old_sc && ranks[1].bank_scales == old_sc, fc.label);
        CHECK_MSG(ranks[0].active_lora_key == 0ULL && ranks[1].active_lora_key == 0ULL, fc.label);
        CHECK_MSG(grp.root_key == 0ULL, fc.label);

        // On Phase 3 failures, check partial cleanup never leaves both ranks claiming cached for a torn slot.
        if (fc.fail_dev == 3) {
            CHECK(ranks[0].exec[0] == &h00 && ranks[0].exec[1] == &h01);
            CHECK(ranks[1].exec[0] == nullptr && ranks[1].exec[1] == nullptr);
        } else if (fc.fail_dev == 4) {
            CHECK(ranks[0].exec[0] == nullptr && ranks[0].exec[1] == nullptr);
            CHECK(ranks[1].exec[0] == &h10 && ranks[1].exec[1] == &h11);
        } else if (fc.fail_destroy == 1) {
            CHECK(ranks[0].exec[0] == &h00 && ranks[0].exec[1] == nullptr);
            CHECK(ranks[1].exec[0] == nullptr && ranks[1].exec[1] == nullptr);
        }

        // Retrying the exact same new_sc MUST clean up every surviving handle and then publish new keys/scales.
        FaultCudaOps retry_ops;
        err.clear();
        CHECK_MSG(nc_apply_tp_lora_scales_tx(ranks, grp, retry_ops, new_sc, err), err);
        for (int r = 0; r < 2; ++r) {
            for (FakeExec* ex : ranks[static_cast<std::size_t>(r)].exec) CHECK_MSG(ex == nullptr, fc.label);
        }
        CHECK_MSG(ranks[0].bank_scales == new_sc && ranks[1].bank_scales == new_sc, fc.label);
        CHECK_MSG(ranks[0].active_lora_key == want_r0 && ranks[1].active_lora_key == want_r1, fc.label);
        CHECK_MSG(grp.root_key == grp.compute_group_digest() && grp.root_key != 0ULL, fc.label);
        // Combined unique handles destroyed across first attempt + retry must equal all 4 original handles.
        CHECK_MSG(ops.destroyed.size() + retry_ops.destroyed.size() == 4u, fc.label);

        // Steady-state repeat with same scales MUST NOT tear down freshly captured graphs or invoke CUDA.
        FakeExec fresh0, fresh1;
        ranks[0].exec[0] = &fresh0;
        ranks[1].exec[0] = &fresh1;
        FaultCudaOps noop_ops;
        CHECK_MSG(nc_apply_tp_lora_scales_tx(ranks, grp, noop_ops, new_sc, err), err);
        CHECK(noop_ops.set_dev_calls == 0 && noop_ops.sync_calls == 0 && noop_ops.destroy_calls == 0);
        CHECK(ranks[0].exec[0] == &fresh0 && ranks[1].exec[0] == &fresh1);
    }

    // 2) Asymmetric TP2 (rank 0 has no pairs, rank 1 has pairs): cleanup failure + retry still clears both ranks.
    {
        FakeExec a0, a1;
        std::vector<StubTpRank> ranks(2);
        ranks[0] = StubTpRank{0, 10, 0x1111ULL, false, old_sc, 0ULL, 0ULL, {&a0, nullptr, nullptr, nullptr}};
        ranks[1] = StubTpRank{1, 11, 0x2222ULL, true, old_sc, 0ULL, 0ULL, {&a1, nullptr, nullptr, nullptr}};
        StubTpGroup grp{&ranks, 0ULL};
        FaultCudaOps ops;
        ops.fail_set_dev_at = 3; // rank 0 cleanup fails
        std::string err;
        CHECK(!nc_apply_tp_lora_scales_tx(ranks, grp, ops, new_sc, err));
        CHECK(ranks[0].exec[0] == &a0 && ranks[1].exec[0] == nullptr);
        CHECK(ranks[1].active_lora_key == 0ULL && grp.root_key == 0ULL);

        FaultCudaOps retry_ops;
        CHECK_MSG(nc_apply_tp_lora_scales_tx(ranks, grp, retry_ops, new_sc, err), err);
        CHECK(ranks[0].exec[0] == nullptr && ranks[1].exec[0] == nullptr);
        CHECK(ranks[0].active_lora_key == 0ULL && ranks[1].active_lora_key != 0ULL && grp.root_key != 0ULL);
    }

    // 3) Invalid scale preflight does zero CUDA calls and preserves all keys/handles.
    {
        FakeExec p0, p1;
        std::vector<StubTpRank> ranks(2);
        ranks[0] = StubTpRank{0, 10, 0x1111ULL, true, old_sc, 0ULL, 0ULL, {&p0, nullptr, nullptr, nullptr}};
        ranks[1] = StubTpRank{1, 11, 0x2222ULL, true, old_sc, 0ULL, 0ULL, {&p1, nullptr, nullptr, nullptr}};
        StubTpGroup grp{&ranks, 0ULL};
        FaultCudaOps ops;
        std::string err;
        CHECK(!nc_apply_tp_lora_scales_tx(ranks, grp, ops, {1.0f, 3e38f}, err));
        CHECK(ops.set_dev_calls == 0 && ops.sync_calls == 0 && ops.destroy_calls == 0);
        CHECK(ranks[0].exec[0] == &p0 && ranks[1].exec[0] == &p1);
    }

    // 4) 1x Single-Engine fault sequence: steps[0..5] + multi-GPU segments + peer sync.
    struct StubSingleGpu {
        int dev_id = 0;
        int stream_id = 0;
        std::map<int, FakeExec*> segments;
    };
    struct StubSingle {
        std::vector<StubSingleGpu> gpus;
        bool peer_active = true;
        int peer_dev = 2;
        int peer_stream = 22;
        std::vector<float> bank_scales = {0.0f, 0.0f};
        uint64_t bank_digest = 0ULL;
        uint64_t active_lora_key = 0ULL;
        FakeExec* steps[6] = {};
        uint64_t replays[6] = {};

        bool validate_scales(const std::vector<float>& sc, std::string& err) const {
            if (sc.size() != bank_scales.size()) {
                err = "scale count mismatch";
                return false;
            }
            for (float v : sc) {
                if (!std::isfinite(v)) {
                    err = "non-finite scale";
                    return false;
                }
            }
            return true;
        }
        bool scales_or_key_differ(const std::vector<float>& sc) const {
            return !nc_lora_scales_equal(bank_scales, sc) || active_lora_key != bank_digest;
        }
        std::vector<NcLoraSyncTarget<int>> sync_targets() const {
            std::vector<NcLoraSyncTarget<int>> out;
            for (const auto& g : gpus) out.push_back({g.dev_id, g.stream_id, false});
            if (peer_active) out.push_back({peer_dev, peer_stream, true});
            return out;
        }
        int steps_dev() const noexcept { return gpus.empty() ? -1 : gpus.front().dev_id; }
        int step_count() const noexcept { return 6; }
        FakeExec** steps_ptr() noexcept { return steps; }
        uint64_t* replays_ptr() noexcept { return replays; }
        std::vector<StubSingleGpu>& gpu_states() noexcept { return gpus; }
        bool commit_scales(const std::vector<float>& sc, std::string& err) {
            if (!validate_scales(sc, err)) return false;
            bank_scales = sc;
            uint64_t h = 0x5555ULL;
            bool nz = false;
            for (float v : sc) {
                if (v != 0.0f) nz = true;
                uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof(bits));
                h ^= static_cast<uint64_t>(bits) * 0x9e3779b97f4a7c15ULL;
            }
            bank_digest = nz ? h : 0ULL;
            active_lora_key = bank_digest;
            return true;
        }
    };

    const TpFaultCase single_cases[] = {
        {"1x_peer_sync_dev_fail", 3, 0, 0},
        {"1x_peer_sync_stream_fail", 0, 3, 0},
        {"1x_step_cleanup_dev_fail", 4, 0, 0},
        {"1x_seg_gpu0_dev_fail", 5, 0, 0},
        {"1x_seg_gpu1_dev_fail", 6, 0, 0},
        {"1x_step_destroy_fail", 0, 0, 1},
        {"1x_seg_destroy_fail", 0, 0, 3},
    };
    for (const TpFaultCase& fc : single_cases) {
        FakeExec st0, st1, sg0, sg1;
        StubSingle eng;
        eng.gpus.push_back(StubSingleGpu{0, 100, {{1, &sg0}}});
        eng.gpus.push_back(StubSingleGpu{1, 101, {{2, &sg1}}});
        eng.steps[0] = &st0;
        eng.replays[0] = 42;
        eng.steps[2] = &st1;
        eng.replays[2] = 7;

        FaultCudaOps ops;
        ops.fail_set_dev_at = fc.fail_dev;
        ops.fail_sync_at = fc.fail_sync;
        ops.fail_destroy_at = fc.fail_destroy;
        std::string err;
        CHECK_MSG(!nc_apply_single_lora_scales_tx(eng, ops, new_sc, err), fc.label);
        CHECK_MSG(!err.empty(), fc.label);
        CHECK_MSG(eng.bank_scales == old_sc && eng.active_lora_key == 0ULL, fc.label);

        FaultCudaOps retry_ops;
        err.clear();
        CHECK_MSG(nc_apply_single_lora_scales_tx(eng, retry_ops, new_sc, err), err);
        for (int i = 0; i < 6; ++i) {
            CHECK_MSG(eng.steps[i] == nullptr && eng.replays[i] == 0u, fc.label);
        }
        CHECK_MSG(eng.gpus[0].segments.empty() && eng.gpus[1].segments.empty(), fc.label);
        CHECK_MSG(eng.bank_scales == new_sc && eng.active_lora_key != 0ULL, fc.label);
        CHECK_MSG(ops.destroyed.size() + retry_ops.destroyed.size() == 4u, fc.label);

        // Steady-state repeat preserves fresh 1x step + segment graphs with 0 CUDA calls.
        FakeExec f_st, f_sg;
        eng.steps[0] = &f_st;
        eng.replays[0] = 3;
        eng.gpus[0].segments[9] = &f_sg;
        FaultCudaOps noop_ops;
        CHECK_MSG(nc_apply_single_lora_scales_tx(eng, noop_ops, new_sc, err), err);
        CHECK(noop_ops.set_dev_calls == 0 && noop_ops.sync_calls == 0 && noop_ops.destroy_calls == 0);
        CHECK(eng.steps[0] == &f_st && eng.replays[0] == 3u && eng.gpus[0].segments[9] == &f_sg);
    }
}

void test_routed_activation() {
    using namespace tundra::gpu_plugins;
    CHECK(routed_blocks(8, 32) == 1);
    CHECK(routed_blocks(9, 32) == 2);
    CHECK(routed_blocks(67108863, 32) == 1024); // only the rounding addition would overflow
    auto span = [](int rows, int ff, int64_t expected) {
        const int64_t end = routed_offset(rows, ff);
        const int64_t stride = int64_t(routed_blocks(rows, ff)) * 256;
        CHECK(end == expected);
        CHECK(stride == 1024 * 256);
        CHECK(routed_offset(rows - 1, ff) == expected - ff);
        CHECK(end - 1 + stride > end);
    };
    span(2048 * 64, 16384, 2147483648LL);
    span(107550, 19968, 2147558400LL);
    span(2048 * 64, 19968, 2617245696LL);
}

} // namespace

int main() {
    test_routed_activation();
    const TempDir tmp;
    test_ieee_helpers();
    test_valid_dtypes_and_file_io(tmp);
    test_multi_adapter_scales_and_math();
    test_negative_cases(tmp);
    test_truncation_and_fuzz_safety();
    test_phase2c_nano_dsv41_and_tp_sharding();
    test_nano_tp_shared_and_routed_alignment();
    test_nano_lora_scales_tx_fault_injection();

    if (g_failed != 0) {
        std::fprintf(stderr, "lora_gguf_test: %d of %d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("lora_gguf_test: %d checks passed\n", g_checks);
    return 0;
}
