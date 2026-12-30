// SPDX-License-Identifier: MIT
//
// Host unit tests for tundra::core GGUF LoRA loader and validator (lora.hpp).
// Runs without GPU or external model files; designed for ASan + UBSan.

#include "tundra/core/lora.hpp"
#include "tundra/gpu_plugins/routed_activation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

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
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() / ("tundra_lora_gguf_test_" + std::to_string(stamp));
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

    if (g_failed != 0) {
        std::fprintf(stderr, "lora_gguf_test: %d of %d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("lora_gguf_test: %d checks passed\n", g_checks);
    return 0;
}
