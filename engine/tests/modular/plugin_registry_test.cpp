// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Alexey Fateev (alesha-pro)
//
// Host tests of tundra::plugins. No GPU, no model files, no network: every
// GGUF image is built in memory and every plugin is a host stand-in.
//
//   1. GGUF module manifests: valid modules, malformed and truncated files
//   2. base model / module compatibility
//   3. command line text (--cvec, --router-plugin)
//   4. ControlBank: composition of several control vectors
//   5. plugin registry
//   6. HookChain: attachment, layer filtering, the empty chain's cost
//   7. draft trees: ancestry masks and acceptance
//   8. PluginHost: from requests on disk to an attached chain

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS  // std::getenv
#endif

#include "tundra/plugins/gguf_module_manifest.hpp"
#include "tundra/plugins/hook_chain.hpp"
#include "tundra/plugins/plugin_api.hpp"

#if defined(__has_include)
#if __has_include("tundra/core/execution_config.hpp")
#include "tundra/plugins/core_bridge.hpp"
#define TUNDRA_TEST_HAS_CORE 1
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <string_view>
#include <vector>

// ---------------------------------------------------------------------------
// Allocation counter: every operator new of this program is counted, so a test
// can state that a hot path does not allocate.
// ---------------------------------------------------------------------------

namespace {
std::atomic<std::size_t> g_allocations{0};
}

#if defined(_MSC_VER)
#define TEST_NOINLINE __declspec(noinline)
#else
#define TEST_NOINLINE __attribute__((noinline))
#endif

// Kept out of line: a compiler that inlines a replaced operator delete into
// its callers reports the malloc/free pair below as a mismatch.
TEST_NOINLINE void* operator new(std::size_t size) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* block = std::malloc(size != 0 ? size : 1)) return block;
    throw std::bad_alloc();
}
TEST_NOINLINE void* operator new[](std::size_t size) { return ::operator new(size); }
TEST_NOINLINE void operator delete(void* block) noexcept { std::free(block); }
TEST_NOINLINE void operator delete[](void* block) noexcept { std::free(block); }
TEST_NOINLINE void operator delete(void* block, std::size_t) noexcept { std::free(block); }
TEST_NOINLINE void operator delete[](void* block, std::size_t) noexcept { std::free(block); }

namespace {

using namespace tundra::plugins;

// ---------------------------------------------------------------------------
// Minimal check harness (independent of NDEBUG)
// ---------------------------------------------------------------------------

int g_checks = 0;
int g_failures = 0;

void check_failed(const char* expr, const char* file, int line, const std::string& detail = {}) {
    ++g_failures;
    std::fprintf(stderr, "FAIL %s:%d: %s%s%s\n", file, line, expr, detail.empty() ? "" : " | ", detail.c_str());
}

#define CHECK(cond)                                              \
    do {                                                         \
        ++g_checks;                                              \
        if (!(cond)) check_failed(#cond, __FILE__, __LINE__);    \
    } while (false)

#define CHECK_MSG(cond, detail)                                          \
    do {                                                                 \
        ++g_checks;                                                      \
        if (!(cond)) check_failed(#cond, __FILE__, __LINE__, (detail));  \
    } while (false)

bool contains(const std::string& text, std::string_view needle) { return text.find(needle) != std::string::npos; }

// ---------------------------------------------------------------------------
// GGUF image builder
// ---------------------------------------------------------------------------

using Image = std::vector<std::uint8_t>;

struct Bytes {
    Image data;

    Bytes& u8(std::uint8_t v) {
        data.push_back(v);
        return *this;
    }
    Bytes& u16(std::uint16_t v) { return le(v, 2); }
    Bytes& u32(std::uint32_t v) { return le(v, 4); }
    Bytes& u64(std::uint64_t v) { return le(v, 8); }
    Bytes& f32(float v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return u32(bits);
    }
    Bytes& raw(std::string_view text) {
        data.insert(data.end(), text.begin(), text.end());
        return *this;
    }
    Bytes& raw(const Image& bytes) {
        data.insert(data.end(), bytes.begin(), bytes.end());
        return *this;
    }
    // A GGUF string: 64-bit length, then the bytes.
    Bytes& str(std::string_view text) { return u64(text.size()).raw(text); }
    Bytes& header(std::uint32_t version, std::uint64_t tensors, std::uint64_t kvs) {
        return raw("GGUF").u32(version).u64(tensors).u64(kvs);
    }
    Bytes& pad_to(std::size_t alignment) {
        while (data.size() % alignment != 0) data.push_back(0);
        return *this;
    }

private:
    Bytes& le(std::uint64_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) data.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
        return *this;
    }
};

constexpr std::uint32_t kU32 = 4, kI32 = 5, kF32 = 6, kBool = 7, kStr = 8, kArr = 9, kU64 = 10;

// Builds a well-formed GGUF v3 image.
class Gguf {
public:
    explicit Gguf(std::uint32_t version = 3) : version_(version) {}

    Gguf& str(std::string_view key, std::string_view value) {
        kv_.str(key).u32(kStr).str(value);
        ++kv_count_;
        return *this;
    }
    Gguf& u32(std::string_view key, std::uint32_t value) {
        kv_.str(key).u32(kU32).u32(value);
        ++kv_count_;
        return *this;
    }
    Gguf& i32(std::string_view key, std::int32_t value) {
        kv_.str(key).u32(kI32).u32(static_cast<std::uint32_t>(value));
        ++kv_count_;
        return *this;
    }
    Gguf& u64(std::string_view key, std::uint64_t value) {
        kv_.str(key).u32(kU64).u64(value);
        ++kv_count_;
        return *this;
    }
    Gguf& f32(std::string_view key, float value) {
        kv_.str(key).u32(kF32).f32(value);
        ++kv_count_;
        return *this;
    }
    Gguf& boolean(std::string_view key, bool value) {
        kv_.str(key).u32(kBool).u8(value ? 1 : 0);
        ++kv_count_;
        return *this;
    }
    Gguf& str_array(std::string_view key, std::uint64_t count) {
        kv_.str(key).u32(kArr).u32(kStr).u64(count);
        for (std::uint64_t i = 0; i < count; ++i) {
            std::string token = std::to_string(i);
            token.push_back('t');
            kv_.str(token);
        }
        ++kv_count_;
        return *this;
    }
    Gguf& u32_array(std::string_view key, const std::vector<std::uint32_t>& values) {
        kv_.str(key).u32(kArr).u32(kU32).u64(values.size());
        for (std::uint32_t v : values) kv_.u32(v);
        ++kv_count_;
        return *this;
    }
    Gguf& alignment(std::uint32_t value) {
        alignment_ = value;
        return u32("general.alignment", value);
    }
    Gguf& tensor(std::string_view name, const std::vector<std::uint64_t>& dims, std::uint32_t type, Image payload) {
        tensors_.push_back(Tensor{std::string(name), dims, type, std::move(payload)});
        return *this;
    }
    Gguf& f32_tensor(std::string_view name, const std::vector<std::uint64_t>& dims, const std::vector<float>& values) {
        Bytes payload;
        for (float v : values) payload.f32(v);
        return tensor(name, dims, kTensorF32, std::move(payload.data));
    }

    [[nodiscard]] Image build() const {
        Bytes out;
        out.header(version_, tensors_.size(), kv_count_).raw(kv_.data);
        std::uint64_t offset = 0;
        std::vector<std::uint64_t> offsets;
        for (const Tensor& t : tensors_) {
            offset = (offset + alignment_ - 1) / alignment_ * alignment_;
            offsets.push_back(offset);
            offset += t.payload.size();
        }
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            const Tensor& t = tensors_[i];
            out.str(t.name).u32(static_cast<std::uint32_t>(t.dims.size()));
            for (std::uint64_t d : t.dims) out.u64(d);
            out.u32(t.type).u64(offsets[i]);
        }
        out.pad_to(alignment_);
        const std::size_t data_start = out.data.size();
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            out.data.resize(data_start + static_cast<std::size_t>(offsets[i]), 0);
            out.raw(tensors_[i].payload);
        }
        return std::move(out.data);
    }

private:
    struct Tensor {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::uint32_t type;
        Image payload;
    };
    std::uint32_t version_;
    std::uint32_t alignment_ = 32;
    std::uint64_t kv_count_ = 0;
    Bytes kv_;
    std::vector<Tensor> tensors_;
};

ManifestResult inspect(const Image& image, ModuleManifest& out, const ManifestLimits& limits = {}) {
    return inspect_gguf_memory(image.data(), image.size(), out, limits);
}

ManifestError error_of(const Image& image, const ManifestLimits& limits = {}) {
    ModuleManifest manifest;
    const ManifestResult result = inspect(image, manifest, limits);
    if (!result.ok()) CHECK(!result.message.empty());
    return result.code;
}

// The base model every test attaches to: a 40-layer MoE.
ModelGeometry base_model() {
    ModelGeometry model;
    model.architecture = "qwen4moe";
    model.layer_count = 40;
    model.hidden_dim = 8;
    model.expert_count = 256;
    model.expert_used_count = 8;
    model.vocab_size = 1000;
    return model;
}

Gguf tagged(std::string_view kind) {
    Gguf g;
    g.str("general.architecture", "tundra-module").str("general.name", "test module");
    g.str("tundra.module_kind", kind).str("tundra.base.architecture", "qwen4moe");
    g.u32("tundra.base.layer_count", 40).u32("tundra.base.hidden_dim", 8);
    return g;
}

Gguf predictor_gguf() {
    Gguf g = tagged("expert_predictor");
    g.u32("tundra.base.expert_count", 256).u32("tundra.base.expert_used_count", 8);
    g.u32("tundra.predictor.lookahead", 2).u32("tundra.predictor.top_k", 16);
    g.f32_tensor("w1", {8, 4}, std::vector<float>(32, 0.5f));
    return g;
}

Gguf looped_gguf() {
    Gguf g = tagged("looped_adapter");
    g.u32("tundra.loop.core_begin", 16).u32("tundra.loop.core_end", 32).u32("tundra.loop.max_passes", 4);
    return g;
}

Gguf drafter_gguf() {
    Gguf g = tagged("spec_drafter");
    g.str("tundra.drafter.kind", "dflash2").u32("tundra.base.vocab_size", 1000);
    g.u32("tundra.drafter.max_nodes", 32).u32("tundra.drafter.max_depth", 8);
    return g;
}

// A control vector in the common community layout: no tundra tags at all.
Gguf cvec_gguf(const std::vector<std::pair<int, std::vector<float>>>& rows, std::string_view hint = "qwen4exp") {
    Gguf g;
    g.str("general.architecture", "controlvector").str("controlvector.model_hint", hint);
    g.u32("controlvector.layers", static_cast<std::uint32_t>(rows.size()));
    for (const auto& [layer, values] : rows) g.f32_tensor("direction." + std::to_string(layer), {values.size()}, values);
    return g;
}

std::vector<float> ramp(float first, float step, int count = 8) {
    std::vector<float> values;
    for (int i = 0; i < count; ++i) values.push_back(first + step * static_cast<float>(i));
    return values;
}

// A scratch directory that is removed again when the test ends.
class TempDir {
public:
    TempDir() {
        std::random_device seed;
        path_ = std::filesystem::temp_directory_path() / ("tundra_plugins_test_" + std::to_string(seed()) + "_" +
                                                         std::to_string(static_cast<std::uint64_t>(
                                                             std::chrono::steady_clock::now().time_since_epoch().count())));
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    std::string write(const std::string& file_name, const Image& image) const {
        const std::filesystem::path file = path_ / file_name;
        std::ofstream out(file, std::ios::binary);
        out.write(reinterpret_cast<const char*>(image.data()), static_cast<std::streamsize>(image.size()));
        return file.string();
    }
    [[nodiscard]] std::string path() const { return path_.string(); }

private:
    std::filesystem::path path_;
};

// ---------------------------------------------------------------------------
// 1. Manifests
// ---------------------------------------------------------------------------

void test_manifest_valid() {
    {
        ModuleManifest m;
        const Image image = predictor_gguf().build();
        const ManifestResult result = inspect(image, m);
        CHECK_MSG(result.ok(), result.message);
        CHECK(m.gguf_version == 3 && m.alignment == 32 && m.file_size == image.size());
        CHECK(m.kind == ModuleKind::ExpertPredictor && m.kind_tagged);
        CHECK(m.architecture == "tundra-module" && m.name == "test module");
        CHECK(m.base_architecture == "qwen4moe" && m.layer_count == 40 && m.hidden_dim == 8);
        CHECK(m.expert_count == 256 && m.expert_used_count == 8);
        CHECK(m.predictor_lookahead == 2 && m.predictor_top_k == 16);
        CHECK(m.tensors.size() == 1 && m.tensors[0].name == "w1" && m.tensors[0].byte_size == 128);
        CHECK(m.tensors[0].element_count() == 32 && m.data_offset % 32 == 0);
        CHECK(m.find("tundra.module_kind") != nullptr && m.find("nope") == nullptr);
        CHECK(m.find_tensor("w1") != nullptr && m.find_tensor("w2") == nullptr);
        CHECK(check_module_compatibility(m, ModuleKind::ExpertPredictor, base_model()).ok());
    }
    {
        // Untagged community control vector: the kind, the width and the layers are inferred.
        ModuleManifest m;
        CHECK(inspect(cvec_gguf({{3, ramp(1, 1)}, {1, ramp(0, 2)}, {7, ramp(5, 0)}}).build(), m).ok());
        CHECK(m.kind == ModuleKind::ControlVector && !m.kind_tagged);
        CHECK(m.hidden_dim == 8 && m.cvec_mode == "add" && m.cvec_model_hint == "qwen4exp");
        CHECK((m.cvec_layers == std::vector<std::int32_t>{1, 3, 7}));
        CHECK(check_module_compatibility(m, ModuleKind::ControlVector, base_model()).ok());
    }
    {
        // An ordinary model file describes itself.
        Gguf g;
        g.str("general.architecture", "qwen4moe").u32("qwen4moe.block_count", 40).u32("qwen4moe.embedding_length", 8);
        g.u32("qwen4moe.expert_count", 256).u32("qwen4moe.expert_used_count", 8);
        g.str_array("tokenizer.ggml.tokens", 1000).f32("general.temperature", 0.5f).boolean("general.flag", true);
        g.u32_array("qwen4moe.some_list", {1, 2, 3}).u64("general.big", 1ull << 40).i32("general.negative", -7);
        ModuleManifest m;
        CHECK(inspect(g.build(), m).ok());
        CHECK(m.kind == ModuleKind::BaseModel && !m.kind_tagged);
        const ModelGeometry geometry = geometry_from_manifest(m);
        CHECK(geometry.architecture == "qwen4moe" && geometry.layer_count == 40 && geometry.hidden_dim == 8);
        CHECK(geometry.expert_count == 256 && geometry.expert_used_count == 8 && geometry.vocab_size == 1000);
        CHECK(geometry.is_moe());
        const ManifestValue* tokens = m.find("tokenizer.ggml.tokens");
        CHECK(tokens != nullptr && tokens->type == GgufValueType::Array && tokens->array_count == 1000);
        const ManifestValue* negative = m.find("general.negative");
        std::int64_t number = 0;
        CHECK(negative != nullptr && negative->is_integer() && negative->to_int64(number) && number == -7);
        const ManifestValue* flag = m.find("general.flag");
        CHECK(flag != nullptr && flag->u64 == 1 && !flag->is_integer());
        // The same file is a valid external drafter for a model with the same vocabulary.
        CHECK(check_module_compatibility(m, ModuleKind::SpecDrafter, base_model()).ok());
    }
    {
        ModuleManifest m;
        CHECK(inspect(looped_gguf().build(), m).ok());
        CHECK(m.kind == ModuleKind::LoopedAdapter && m.loop_core_begin == 16 && m.loop_core_end == 32 && m.loop_max_passes == 4);
        CHECK(check_module_compatibility(m, ModuleKind::LoopedAdapter, base_model()).ok());
        CHECK(inspect(drafter_gguf().build(), m).ok());
        CHECK(m.kind == ModuleKind::SpecDrafter && m.drafter_kind == "dflash2" && m.vocab_size == 1000);
        CHECK(m.drafter_max_nodes == 32 && m.drafter_max_depth == 8);
        CHECK(check_module_compatibility(m, ModuleKind::SpecDrafter, base_model()).ok());
    }
    {
        // GGUF v2 and a non-default alignment.
        Gguf g(2);
        g.str("general.architecture", "controlvector").alignment(64);
        g.f32_tensor("direction.0", {8}, ramp(1, 1)).f32_tensor("direction.1", {8}, ramp(2, 1));
        ModuleManifest m;
        CHECK(inspect(g.build(), m).ok());
        CHECK(m.gguf_version == 2 && m.alignment == 64 && m.data_offset % 64 == 0);
        CHECK(m.tensors.size() == 2 && m.tensors[1].offset == 64);
    }
    {
        // A string longer than the limit is skipped, not an error.
        ManifestLimits limits;
        limits.max_string_bytes = 16;
        Gguf g = predictor_gguf();
        g.str("tokenizer.chat_template", std::string(500, 'x'));
        ModuleManifest m;
        CHECK(inspect(g.build(), m, limits).ok());
        const ManifestValue* tmpl = m.find("tokenizer.chat_template");
        CHECK(tmpl != nullptr && tmpl->str_skipped && tmpl->str.empty() && !tmpl->is_string());
    }
    CHECK(std::string(module_kind_name(ModuleKind::ExpertPredictor)) == "expert_predictor");
    CHECK(std::string(module_kind_name(ModuleKind::LoraAdapter)) == "lora_adapter");
    CHECK(module_kind_from_string("looped_adapter") == ModuleKind::LoopedAdapter);
    CHECK(module_kind_from_string("lora_adapter") == ModuleKind::LoraAdapter);
    CHECK(module_kind_from_string("nonsense") == ModuleKind::Unknown);
    CHECK(std::string(manifest_error_name(ManifestError::Truncated)) == "truncated");
    CHECK(std::string(compat_code_name(CompatCode::VocabMismatch)) == "vocab_mismatch");
}

void test_manifest_file(const TempDir& dir) {
    const Image image = predictor_gguf().build();
    const std::string path = dir.write("predictor.gguf", image);
    ModuleManifest from_file;
    ModuleManifest from_memory;
    const ManifestResult result = inspect_gguf_file(path, from_file);
    CHECK_MSG(result.ok(), result.message);
    CHECK(inspect(image, from_memory).ok());
    CHECK(from_file.file_size == from_memory.file_size && from_file.data_offset == from_memory.data_offset);
    CHECK(from_file.values.size() == from_memory.values.size() && from_file.kind == from_memory.kind);
    CHECK(from_file.tensors.size() == 1 && from_file.tensors[0].offset == from_memory.tensors[0].offset);

    // A file that is larger than the reader's buffer: 300,000 tokenizer strings.
    Gguf big;
    big.str("general.architecture", "qwen4moe").u32("qwen4moe.block_count", 40).str_array("tokenizer.ggml.tokens", 300000);
    ModuleManifest m;
    CHECK(inspect_gguf_file(dir.write("big.gguf", big.build()), m).ok());
    CHECK(m.vocab_size == 300000 && m.kind == ModuleKind::BaseModel);

    CHECK(inspect_gguf_file(dir.path() + "/missing.gguf", m).code == ManifestError::OpenFailed);
    CHECK(inspect_gguf_file(dir.path(), m).code == ManifestError::OpenFailed);  // a directory
    CHECK(inspect_gguf_file("", m).code == ManifestError::OpenFailed);

    // A file cut in the middle of its header.
    Image cut(image.begin(), image.begin() + 100);
    const ManifestResult truncated = inspect_gguf_file(dir.write("cut.gguf", cut), m);
    CHECK(truncated.code == ManifestError::Truncated && contains(truncated.message, "cut.gguf"));
    CHECK(inspect_gguf_file(dir.write("empty.gguf", {}), m).code == ManifestError::Truncated);
}

void test_manifest_malformed() {
    const std::uint64_t huge = std::numeric_limits<std::uint64_t>::max();

    // Not GGUF at all.
    CHECK(error_of({}) == ManifestError::Truncated);
    CHECK(error_of({'G', 'G', 'U'}) == ManifestError::Truncated);
    CHECK(error_of(Bytes().raw("GGML").u32(3).u64(0).u64(0).data) == ManifestError::BadMagic);
    CHECK(error_of(Bytes().raw(std::string(64, '\0')).data) == ManifestError::BadMagic);
    CHECK(error_of(Bytes().header(1, 0, 0).data) == ManifestError::UnsupportedVersion);
    CHECK(error_of(Bytes().header(4, 0, 0).data) == ManifestError::UnsupportedVersion);
    CHECK(error_of(Bytes().header(0x03000000u, 0, 0).data) == ManifestError::BigEndian);
    CHECK(error_of(Bytes().header(3, 0, 0).data) == ManifestError::None);  // the smallest valid file

    // Counts that cannot be true.
    CHECK(error_of(Bytes().header(3, 0, huge).data) == ManifestError::LimitExceeded);
    CHECK(error_of(Bytes().header(3, huge, 0).data) == ManifestError::LimitExceeded);
    CHECK(error_of(Bytes().header(3, 0, 60000).data) == ManifestError::Truncated);
    CHECK(error_of(Bytes().header(3, 500000, 0).data) == ManifestError::Truncated);
    CHECK(error_of(Bytes().header(3, 0, 1).data) == ManifestError::Truncated);

    // Keys.
    CHECK(error_of(Bytes().header(3, 0, 1).u64(huge).raw("abcdefgh").u32(kU32).u32(1).data) == ManifestError::Truncated);
    CHECK(error_of(Bytes().header(3, 0, 1).u64(0).u32(kU32).u32(1).u32(0).data) == ManifestError::Malformed);
    CHECK(error_of(Bytes().header(3, 0, 1).str(std::string(2000, 'k')).u32(kU32).u32(1).data) ==
          ManifestError::LimitExceeded);
    CHECK(error_of(Bytes().header(3, 0, 1).str(std::string("a\0b", 3)).u32(kU32).u32(1).u32(0).data) ==
          ManifestError::Malformed);
    CHECK(error_of(Bytes().header(3, 0, 2).str("same").u32(kU32).u32(1).str("same").u32(kU32).u32(2).data) ==
          ManifestError::Malformed);

    // Values.
    CHECK(error_of(Bytes().header(3, 0, 1).str("key").u32(13).u64(0).u64(0).data) == ManifestError::Malformed);
    CHECK(error_of(Bytes().header(3, 0, 1).str("key").u32(kBool).u8(2).u64(0).data) == ManifestError::Malformed);
    CHECK(error_of(Bytes().header(3, 0, 1).str("key").u32(kStr).u64(1ull << 62).raw("abc").data) ==
          ManifestError::Truncated);
    CHECK(error_of(Bytes().header(3, 0, 1).str("key").u32(kU64).u32(1).data) == ManifestError::Truncated);
    // Arrays: a count larger than the file, a count whose byte size overflows, nesting, a bad element type.
    CHECK(error_of(Bytes().header(3, 0, 1).str("key").u32(kArr).u32(kU64).u64(1ull << 61).u64(0).data) ==
          ManifestError::Truncated);
    CHECK(error_of(Bytes().header(3, 0, 1).str("key").u32(kArr).u32(kU64).u64(1ull << 63).u64(0).data) ==
          ManifestError::Truncated);
    CHECK(error_of(Bytes().header(3, 0, 1).str("key").u32(kArr).u32(kStr).u64(huge).u64(0).data) ==
          ManifestError::Truncated);
    CHECK(error_of(Bytes().header(3, 0, 1).str("key").u32(kArr).u32(kStr).u64(2).str("a").u64(huge).data) ==
          ManifestError::Truncated);
    CHECK(error_of(Bytes().header(3, 0, 1).str("key").u32(kArr).u32(kArr).u64(1).u64(0).data) == ManifestError::Malformed);
    CHECK(error_of(Bytes().header(3, 0, 1).str("key").u32(kArr).u32(99).u64(1).u64(0).data) == ManifestError::Malformed);

    // Tensor records. Each image carries the fixed 25-byte floor plus padding so that only the named fault remains.
    const auto tensor_image = [](std::uint32_t n_dims, const std::vector<std::uint64_t>& dims, std::uint32_t type,
                                 std::uint64_t offset, std::size_t payload_bytes, std::string_view name = "t") {
        Bytes b;
        b.header(3, 1, 0).str(name).u32(n_dims);
        for (std::uint64_t d : dims) b.u64(d);
        b.u32(type).u64(offset).pad_to(32);
        b.data.resize(b.data.size() + payload_bytes, 0);
        return b.data;
    };
    CHECK(error_of(tensor_image(1, {8}, kTensorF32, 0, 32)) == ManifestError::None);
    CHECK(error_of(tensor_image(5, {1, 1, 1, 1, 1}, kTensorF32, 0, 32)) == ManifestError::Malformed);  // rank
    CHECK(error_of(tensor_image(2, {8, 0}, kTensorF32, 0, 32)) == ManifestError::Malformed);            // empty dimension
    CHECK(error_of(tensor_image(2, {1ull << 40, 1ull << 40}, kTensorF32, 0, 32)) == ManifestError::Malformed);  // overflow
    CHECK(error_of(tensor_image(2, {1ull << 31, 1ull << 31}, kTensorF32, 0, 32)) == ManifestError::Malformed);  // bytes overflow
    CHECK(error_of(tensor_image(1, {8}, kTensorF32, 4, 64)) == ManifestError::Malformed);               // unaligned
    CHECK(error_of(tensor_image(1, {8}, kTensorF32, 64, 32)) == ManifestError::Truncated);              // starts past the end
    CHECK(error_of(tensor_image(1, {16}, kTensorF32, 0, 32)) == ManifestError::Truncated);              // extends past the end
    CHECK(error_of(tensor_image(1, {8}, kTensorF32, 0, 0)) == ManifestError::Truncated);                // no payload at all
    CHECK(error_of(tensor_image(1, {100}, 12, 0, 4096)) == ManifestError::Malformed);                   // Q4_K row not 256-aligned
    CHECK(error_of(tensor_image(1, {8}, 9999, 0, 32)) == ManifestError::None);                          // unknown type: start is checked
    CHECK(error_of(tensor_image(1, {8}, 9999, 64, 32)) == ManifestError::Truncated);
    CHECK(error_of(Bytes().header(3, 1, 0).u64(0).u32(0).u32(0).u64(0).pad_to(32).data) == ManifestError::Malformed);  // empty name
    {
        Bytes b;
        b.header(3, 2, 0);
        for (int i = 0; i < 2; ++i) b.str("twin").u32(1).u64(8).u32(kTensorF32).u64(0);
        b.pad_to(32);
        b.data.resize(b.data.size() + 32, 0);
        CHECK(error_of(b.data) == ManifestError::Malformed);  // duplicate tensor name
    }

    // Alignment.
    CHECK(error_of(Gguf().u32("general.alignment", 0).build()) == ManifestError::Malformed);
    CHECK(error_of(Gguf().u32("general.alignment", 24).build()) == ManifestError::Malformed);
    CHECK(error_of(Gguf().str("general.alignment", "32").build()) == ManifestError::Malformed);

    // Our own schema keys are strict about their types.
    CHECK(error_of(Gguf().u32("tundra.module_kind", 2).build()) == ManifestError::Malformed);
    CHECK(error_of(Gguf().str("tundra.base.layer_count", "40").build()) == ManifestError::Malformed);
    CHECK(error_of(Gguf().i32("tundra.base.hidden_dim", -8).build()) == ManifestError::Malformed);
    CHECK(error_of(Gguf().u64("tundra.base.expert_count", 1ull << 40).build()) == ManifestError::Malformed);
    CHECK(error_of(Gguf().f32("tundra.predictor.lookahead", 2.0f).build()) == ManifestError::Malformed);
    // A foreign key with an odd type is simply not used.
    {
        Gguf g;
        g.str("general.architecture", "qwen4moe").u32("qwen4moe.block_count", 40).str("qwen4moe.embedding_length", "wide");
        ModuleManifest m;
        CHECK(inspect(g.build(), m).ok() && m.layer_count == 40 && m.hidden_dim == -1);
    }

    // Limits.
    {
        ManifestLimits tight;
        tight.max_header_bytes = 64;
        CHECK(error_of(predictor_gguf().build(), tight) == ManifestError::LimitExceeded);
        ManifestLimits few;
        few.max_kv_count = 2;
        CHECK(error_of(predictor_gguf().build(), few) == ManifestError::LimitExceeded);
        ManifestLimits none;
        none.max_tensor_count = 0;
        CHECK(error_of(predictor_gguf().build(), none) == ManifestError::LimitExceeded);
        ManifestLimits short_names;
        short_names.max_tensor_name_bytes = 1;
        CHECK(error_of(predictor_gguf().build(), short_names) == ManifestError::LimitExceeded);
    }
    ModuleManifest m;
    CHECK(inspect_gguf_memory(nullptr, 16, m).code == ManifestError::OpenFailed);
}

// Every proper prefix of a valid file is rejected, and none of them crashes.
void test_manifest_truncation_sweep() {
    for (const Image& image : {predictor_gguf().build(), cvec_gguf({{1, ramp(0, 1)}, {2, ramp(1, 1)}}).build(),
                               looped_gguf().build()}) {
        ModuleManifest m;
        CHECK(inspect(image, m).ok());
        int accepted = 0;
        for (std::size_t cut = 0; cut < image.size(); ++cut) {
            const ManifestResult result = inspect_gguf_memory(image.data(), cut, m);
            if (result.ok()) ++accepted;
        }
        // A file without tensors stays valid when only trailing padding is cut.
        const std::size_t padding = image.size() - (m.tensors.empty() ? image.size() - 31 : image.size());
        CHECK_MSG(accepted <= static_cast<int>(padding), "prefixes accepted: " + std::to_string(accepted));
        if (!m.tensors.empty()) CHECK(accepted == 0);
    }
}

// Random corruption: the inspector must always return, never read out of
// bounds (run under a sanitizer to make that a hard failure).
void test_manifest_mutation_fuzz() {
    const Image seeds[] = {predictor_gguf().build(), cvec_gguf({{1, ramp(0, 1)}, {5, ramp(1, 1)}}).build(),
                           drafter_gguf().build()};
    std::mt19937 rng(20261227u);
    int accepted = 0;
    int rejected = 0;
    for (int round = 0; round < 30000; ++round) {
        Image image = seeds[rng() % 3];
        const int edits = 1 + static_cast<int>(rng() % 4);
        for (int e = 0; e < edits; ++e) {
            const std::size_t at = rng() % image.size();
            switch (rng() % 4) {
                case 0: image[at] = static_cast<std::uint8_t>(rng()); break;
                case 1: image[at] ^= static_cast<std::uint8_t>(1u << (rng() % 8)); break;
                case 2: image[at] = 0xff; break;
                default: image.resize(at); break;
            }
            if (image.empty()) break;
        }
        ModuleManifest m;
        const ManifestResult result = inspect(image, m);
        if (result.ok()) {
            ++accepted;
            // Whatever was accepted must be internally consistent.
            for (const ManifestTensor& t : m.tensors) {
                if (m.data_offset + t.offset + t.byte_size > image.size()) check_failed("tensor inside file", __FILE__, __LINE__);
            }
            (void)check_module_compatibility(m, ModuleKind::ExpertPredictor, base_model());
            (void)check_module_compatibility(m, ModuleKind::ControlVector, base_model());
            (void)check_module_compatibility(m, ModuleKind::SpecDrafter, base_model());
        } else {
            ++rejected;
        }
    }
    CHECK(accepted + rejected == 30000);
    CHECK_MSG(rejected > 5000, "rejected " + std::to_string(rejected));
}

// ---------------------------------------------------------------------------
// 2. Compatibility
// ---------------------------------------------------------------------------

CompatCode compat(const Gguf& g, ModuleKind expected, const ModelGeometry& model = base_model(),
                  std::string* message = nullptr) {
    ModuleManifest m;
    const ManifestResult parsed = inspect(g.build(), m);
    CHECK_MSG(parsed.ok(), parsed.message);
    const CompatReport report = check_module_compatibility(m, expected, model);
    if (!report.ok()) CHECK(!report.message.empty());
    if (message != nullptr) *message = report.message;
    return report.code;
}

void test_compatibility() {
    // Expert predictor.
    {
        std::string message;
        ModelGeometry other = base_model();
        other.layer_count = 42;
        CHECK(compat(predictor_gguf(), ModuleKind::ExpertPredictor, other, &message) == CompatCode::LayerCountMismatch);
        CHECK_MSG(contains(message, "40") && contains(message, "42"), message);
        other = base_model();
        other.hidden_dim = 16;
        CHECK(compat(predictor_gguf(), ModuleKind::ExpertPredictor, other) == CompatCode::HiddenDimMismatch);
        other = base_model();
        other.expert_count = 128;
        CHECK(compat(predictor_gguf(), ModuleKind::ExpertPredictor, other) == CompatCode::ExpertCountMismatch);
        other = base_model();
        other.expert_used_count = 4;
        CHECK(compat(predictor_gguf(), ModuleKind::ExpertPredictor, other) == CompatCode::ExpertCountMismatch);
        other = base_model();
        other.architecture = "glimmer";
        CHECK(compat(predictor_gguf(), ModuleKind::ExpertPredictor, other, &message) == CompatCode::ArchitectureMismatch);
        CHECK_MSG(contains(message, "qwen4moe") && contains(message, "glimmer"), message);
        other = base_model();
        other.expert_count = 0;  // a dense model
        CHECK(compat(predictor_gguf(), ModuleKind::ExpertPredictor, other) == CompatCode::ExpertCountMismatch);
        other = base_model();
        other.hidden_dim = 0;  // unknown base shape: fail closed
        CHECK(compat(predictor_gguf(), ModuleKind::ExpertPredictor, other) == CompatCode::InvalidField);

        CHECK(compat(tagged("expert_predictor"), ModuleKind::ExpertPredictor) == CompatCode::MissingField);
        Gguf bad_lookahead = tagged("expert_predictor");
        bad_lookahead.u32("tundra.base.expert_count", 256).u32("tundra.predictor.lookahead", 40);
        CHECK(compat(bad_lookahead, ModuleKind::ExpertPredictor) == CompatCode::InvalidField);
        Gguf zero_lookahead = tagged("expert_predictor");
        zero_lookahead.u32("tundra.base.expert_count", 256).u32("tundra.predictor.lookahead", 0);
        CHECK(compat(zero_lookahead, ModuleKind::ExpertPredictor) == CompatCode::InvalidField);
        Gguf bad_top_k = tagged("expert_predictor");
        bad_top_k.u32("tundra.base.expert_count", 256).u32("tundra.predictor.top_k", 300);
        CHECK(compat(bad_top_k, ModuleKind::ExpertPredictor) == CompatCode::InvalidField);

        // The wrong kind of file behind the flag.
        CHECK(compat(looped_gguf(), ModuleKind::ExpertPredictor, base_model(), &message) == CompatCode::KindMismatch);
        CHECK_MSG(contains(message, "looped_adapter"), message);
        CHECK(compat(cvec_gguf({{1, ramp(0, 1)}}), ModuleKind::ExpertPredictor) == CompatCode::KindMismatch);
        Gguf model_file;
        model_file.str("general.architecture", "qwen4moe").u32("qwen4moe.block_count", 40);
        CHECK(compat(model_file, ModuleKind::ExpertPredictor, base_model(), &message) == CompatCode::KindMismatch);
        CHECK_MSG(contains(message, "model file"), message);
        CHECK(compat(tagged("telepathy"), ModuleKind::ExpertPredictor) == CompatCode::KindMismatch);
        CHECK(compat(predictor_gguf(), ModuleKind::BaseModel) == CompatCode::KindMismatch);
    }
    // Control vectors.
    {
        std::string message;
        ModelGeometry other = base_model();
        other.hidden_dim = 16;
        CHECK(compat(cvec_gguf({{1, ramp(0, 1)}}), ModuleKind::ControlVector, other, &message) == CompatCode::HiddenDimMismatch);
        CHECK(compat(cvec_gguf({{1, ramp(0, 1)}, {40, ramp(0, 1)}}), ModuleKind::ControlVector, base_model(), &message) ==
              CompatCode::LayerCountMismatch);
        CHECK_MSG(contains(message, "layer 40"), message);
        CHECK(compat(cvec_gguf({}), ModuleKind::ControlVector) == CompatCode::MissingField);

        auto additive = [](std::string_view name, std::uint32_t type, std::vector<std::uint64_t> shape) {
            Gguf g(3);
            g.str("general.architecture", "tundra.controlvector.add").str("tundra.cvec.mode", "add");
            g.f32("tundra.cvec.scale", 1.0f).tensor(name, shape, type, Image(type == kTensorF32 ? 32 : 16, 1));
            return compat(g, ModuleKind::ControlVector);
        };
        CHECK(additive("direction_bf16.1", kTensorBF16, {8}) == CompatCode::Ok);
        CHECK(additive("direction.1", kTensorBF16, {8}) == CompatCode::Ok);
        CHECK(additive("direction.39", kTensorF32, {8}) == CompatCode::Ok);
        CHECK(additive("direction_bf16.1", kTensorF32, {8}) == CompatCode::InvalidTensor);
        CHECK(additive("direction.1", kTensorF32, {8, 1}) == CompatCode::InvalidTensor);
        CHECK(additive("direction.40", kTensorF32, {8}) == CompatCode::LayerCountMismatch);
        for (auto name : {"direction.0", "direction.01", "direction.1234567890", "direction_bf16.+1"}) {
            CHECK(additive(name, kTensorF32, {8}) != CompatCode::Ok);
            Gguf bad = cvec_gguf({{2, ramp(0, 1)}});
            bad.f32_tensor(name, {8}, ramp(0, 1));
            CHECK(compat(bad, ModuleKind::ControlVector) == CompatCode::InvalidTensor);
        }

        Gguf half;  // an F16 direction
        half.str("general.architecture", "controlvector").tensor("direction.1", {8}, kTensorF16, Image(16, 0));
        CHECK(compat(half, ModuleKind::ControlVector) == CompatCode::InvalidTensor);
        Gguf cube;  // three dimensions
        cube.str("general.architecture", "controlvector").f32_tensor("direction.1", {8, 1, 1}, ramp(0, 1));
        CHECK(compat(cube, ModuleKind::ControlVector) == CompatCode::InvalidTensor);
        Gguf mixed;  // the second direction has another width
        mixed.str("general.architecture", "controlvector").f32_tensor("direction.1", {8}, ramp(0, 1));
        mixed.f32_tensor("direction.2", {4}, ramp(0, 1, 4));
        CHECK(compat(mixed, ModuleKind::ControlVector) == CompatCode::InvalidTensor);
        Gguf mode = cvec_gguf({{1, ramp(0, 1)}});
        mode.str("tundra.cvec.mode", "twist");
        CHECK(compat(mode, ModuleKind::ControlVector) == CompatCode::InvalidField);
        Gguf ablate = cvec_gguf({{1, ramp(0, 1)}});
        ablate.str("tundra.cvec.mode", "ablate");
        CHECK(compat(ablate, ModuleKind::ControlVector) == CompatCode::Ok);

        // A different model hint is a remark, not a refusal: width and layers decide.
        ModuleManifest m;
        CHECK(inspect(cvec_gguf({{1, ramp(0, 1)}}, "llama").build(), m).ok());
        const CompatReport report = check_module_compatibility(m, ModuleKind::ControlVector, base_model());
        CHECK(report.ok() && report.notes.size() == 1 && contains(report.notes[0], "llama"));
        // A tagged control vector that names another base architecture is refused.
        Gguf strict = cvec_gguf({{1, ramp(0, 1)}});
        strict.str("tundra.module_kind", "control_vector").str("tundra.base.architecture", "glimmer");
        CHECK(compat(strict, ModuleKind::ControlVector) == CompatCode::ArchitectureMismatch);
    }
    // Looped adapters.
    {
        CHECK(compat(tagged("looped_adapter"), ModuleKind::LoopedAdapter) == CompatCode::MissingField);
        Gguf outside = tagged("looped_adapter");
        outside.u32("tundra.loop.core_begin", 30).u32("tundra.loop.core_end", 41);
        CHECK(compat(outside, ModuleKind::LoopedAdapter) == CompatCode::InvalidField);
        Gguf backwards = tagged("looped_adapter");
        backwards.u32("tundra.loop.core_begin", 20).u32("tundra.loop.core_end", 20);
        CHECK(compat(backwards, ModuleKind::LoopedAdapter) == CompatCode::InvalidField);
        Gguf single = tagged("looped_adapter");
        single.u32("tundra.loop.core_begin", 16).u32("tundra.loop.core_end", 32).u32("tundra.loop.max_passes", 1);
        CHECK(compat(single, ModuleKind::LoopedAdapter) == CompatCode::InvalidField);
        ModelGeometry other = base_model();
        other.layer_count = 48;
        CHECK(compat(looped_gguf(), ModuleKind::LoopedAdapter, other) == CompatCode::LayerCountMismatch);
    }
    // Drafters.
    {
        ModelGeometry other = base_model();
        other.vocab_size = 2000;
        CHECK(compat(drafter_gguf(), ModuleKind::SpecDrafter, other) == CompatCode::VocabMismatch);
        other = base_model();
        other.hidden_dim = 16;
        CHECK(compat(drafter_gguf(), ModuleKind::SpecDrafter, other) == CompatCode::HiddenDimMismatch);
        Gguf odd = tagged("spec_drafter");
        odd.str("tundra.drafter.kind", "oracle");
        CHECK(compat(odd, ModuleKind::SpecDrafter) == CompatCode::InvalidField);

        // An untagged drafter model of another width is fine; only the vocabulary must match.
        Gguf small;
        small.str("general.architecture", "tinydraft").u32("tinydraft.block_count", 4).u32("tinydraft.embedding_length", 2);
        small.str_array("tokenizer.ggml.tokens", 1000);
        CHECK(compat(small, ModuleKind::SpecDrafter) == CompatCode::Ok);
        Gguf other_vocab;
        other_vocab.str("general.architecture", "tinydraft").u32("tinydraft.block_count", 4).u32("tinydraft.vocab_size", 999);
        CHECK(compat(other_vocab, ModuleKind::SpecDrafter) == CompatCode::VocabMismatch);
        // An unknown vocabulary is reported as a remark.
        ModuleManifest m;
        Gguf silent;
        silent.str("general.architecture", "tinydraft").u32("tinydraft.block_count", 4);
        CHECK(inspect(silent.build(), m).ok());
        const CompatReport report = check_module_compatibility(m, ModuleKind::SpecDrafter, base_model());
        CHECK(report.ok() && !report.notes.empty());
    }
    // LoRA adapters.
    {
        auto lora_gguf = [](std::string_view arch = "qwen4moe", float alpha = 16.0f) {
            Gguf g;
            g.str("general.type", "adapter").str("adapter.type", "lora").str("general.architecture", arch);
            g.f32("adapter.lora.alpha", alpha);
            g.tensor("blk.0.attn_q.weight.lora_a", {8, 4}, kTensorF16, Image(64, 0));
            g.tensor("blk.0.attn_q.weight.lora_b", {4, 8}, kTensorBF16, Image(64, 0));
            return g;
        };
        ModuleManifest m;
        CHECK(inspect(lora_gguf().build(), m).ok());
        CHECK(m.kind == ModuleKind::LoraAdapter && !m.kind_tagged);
        CHECK(m.lora_alpha == 16.0 && m.lora_max_rank == 4 && m.base_architecture == "qwen4moe");
        CHECK(check_module_compatibility(m, ModuleKind::LoraAdapter, base_model()).ok());

        CHECK(compat(lora_gguf("glimmer"), ModuleKind::LoraAdapter) == CompatCode::ArchitectureMismatch);
        CHECK(compat(cvec_gguf({{1, ramp(0, 1)}}), ModuleKind::LoraAdapter) == CompatCode::KindMismatch);

        // Equivalent family names match the base geometry, while conflicting dual keys fail closed.
        CHECK(compat(lora_gguf("qwen4exp"), ModuleKind::LoraAdapter) == CompatCode::Ok);
        ModelGeometry glimmer_base = base_model();
        glimmer_base.architecture = "glimmer";
        glimmer_base.layer_count = 52;
        CHECK(compat(lora_gguf("muse-glimmer"), ModuleKind::LoraAdapter, glimmer_base) == CompatCode::Ok);
        CHECK(compat(lora_gguf("glimmer"), ModuleKind::LoraAdapter, glimmer_base) == CompatCode::Ok);
        ModelGeometry hy41_base = base_model();
        hy41_base.architecture = "hy41";
        hy41_base.layer_count = 42;
        CHECK(compat(lora_gguf("hy_v4_flash"), ModuleKind::LoraAdapter, hy41_base) == CompatCode::Ok);
        CHECK(compat(lora_gguf("hy41"), ModuleKind::LoraAdapter, hy41_base) == CompatCode::Ok);

        ModelGeometry fn_base = base_model();
        fn_base.architecture = "flash_next";
        fn_base.hidden_dim = 2560;
        CHECK(compat(lora_gguf("qwen4exp"), ModuleKind::LoraAdapter, fn_base) == CompatCode::Ok);
        CHECK(compat(lora_gguf("qwen4moe"), ModuleKind::LoraAdapter, fn_base) == CompatCode::ArchitectureMismatch);
        CHECK(compat(lora_gguf("flash_next"), ModuleKind::LoraAdapter, base_model()) == CompatCode::ArchitectureMismatch);

        for (const char* bad_general : {"qwen35moe", "flash_next", "glimmer", "tundra-module"}) {
            Gguf conflict = lora_gguf(bad_general);
            conflict.str("tundra.base.architecture", "qwen4moe");
            CHECK(compat(conflict, ModuleKind::LoraAdapter) == CompatCode::ArchitectureMismatch);
        }
        Gguf aligned_both = lora_gguf("qwen4exp");
        aligned_both.str("tundra.base.architecture", "qwen4moe");
        CHECK(compat(aligned_both, ModuleKind::LoraAdapter) == CompatCode::Ok);

        Gguf no_alpha;
        no_alpha.str("general.type", "adapter").str("adapter.type", "lora").str("general.architecture", "qwen4moe");
        no_alpha.tensor("blk.0.attn_q.weight.lora_a", {8, 4}, kTensorF16, Image(64, 0));
        no_alpha.tensor("blk.0.attn_q.weight.lora_b", {4, 8}, kTensorF16, Image(64, 0));
        CHECK(compat(no_alpha, ModuleKind::LoraAdapter) == CompatCode::MissingField);

        Gguf bad_alpha;
        bad_alpha.str("general.type", "adapter").str("adapter.type", "lora").f32("adapter.lora.alpha", -2.0f);
        CHECK(error_of(bad_alpha.build()) == ManifestError::Malformed);

        Gguf unpaired;
        unpaired.str("general.type", "adapter").str("adapter.type", "lora").f32("adapter.lora.alpha", 8.0f);
        unpaired.tensor("blk.0.attn_q.weight.lora_a", {8, 4}, kTensorF16, Image(64, 0));
        CHECK(compat(unpaired, ModuleKind::LoraAdapter) == CompatCode::InvalidTensor);

        Gguf rank_mismatch;
        rank_mismatch.str("general.type", "adapter").str("adapter.type", "lora").f32("adapter.lora.alpha", 8.0f);
        rank_mismatch.tensor("blk.0.attn_q.weight.lora_a", {8, 4}, kTensorF16, Image(64, 0));
        rank_mismatch.tensor("blk.0.attn_q.weight.lora_b", {8, 8}, kTensorF16, Image(128, 0));
        CHECK(compat(rank_mismatch, ModuleKind::LoraAdapter) == CompatCode::InvalidTensor);

        Gguf moe_3d;
        moe_3d.str("general.type", "adapter").str("adapter.type", "lora").f32("adapter.lora.alpha", 8.0f);
        moe_3d.tensor("blk.0.ffn_gate_exps.weight.lora_a", {8, 4, 2}, kTensorF16, Image(128, 0));
        moe_3d.tensor("blk.0.ffn_gate_exps.weight.lora_b", {4, 8, 2}, kTensorF16, Image(128, 0));
        CHECK(compat(moe_3d, ModuleKind::LoraAdapter) == CompatCode::InvalidTensor);
        auto two = base_model();
        two.expert_count = 2;
        two.expert_used_count = 1;
        two.expert_ff = 9;
        CHECK(compat(moe_3d, ModuleKind::LoraAdapter, two) == CompatCode::InvalidTensor);
        two.expert_ff = 8;
        moe_3d.f32("adapter.lora.alpha.blk.0.ffn_gate_exps.weight", 4.0f);
        CHECK(compat(moe_3d, ModuleKind::LoraAdapter, two) == CompatCode::Ok);
        ModelGeometry hy_base = two;
        hy_base.architecture = "hy_v4_flash";
        Gguf hy_moe_3d = moe_3d;
        hy_moe_3d.str("general.architecture", "hy_v4_flash");
        CHECK(compat(hy_moe_3d, ModuleKind::LoraAdapter, hy_base) == CompatCode::InvalidTensor);

        // P2 regression: when base_.architecture is empty, 3D MoE tensors must still be
        // rejected if the module itself targets a dense-2D-only family (hy_v4_flash,
        // hy41, muse-glimmer, glimmer) via either general.architecture or
        // tundra.base.architecture, while Qwen4 / Flash-Next remain accepted.
        ModelGeometry untagged_base = two;
        untagged_base.architecture.clear();
        for (const char* key : {"general.architecture", "tundra.base.architecture"}) {
            for (const char* forbidden : {"hy_v4_flash", "hy41", "muse-glimmer", "glimmer"}) {
                Gguf bad_3d = moe_3d;
                bad_3d.str(key, forbidden);
                CHECK(compat(bad_3d, ModuleKind::LoraAdapter, untagged_base) == CompatCode::InvalidTensor);
            }
            for (const char* allowed : {"qwen4moe", "qwen4exp", "flash_next"}) {
                Gguf ok_3d = moe_3d;
                ok_3d.str(key, allowed);
                CHECK(compat(ok_3d, ModuleKind::LoraAdapter, untagged_base) == CompatCode::Ok);
            }
        }
        auto duplicate_scale = moe_3d;
        duplicate_scale.f32("blk.0.ffn_gate_exps.weight.lora_alpha", 4.0f);
        CHECK(compat(duplicate_scale, ModuleKind::LoraAdapter, two) == CompatCode::InvalidTensor);
        CHECK(inspect(moe_3d.build(), m).ok() && m.lora_max_rank == 4);
        moe_3d.tensor("blk.0.attn_q.weight.lora_a", {8, 4, 2}, kTensorF16, Image(128, 0));
        moe_3d.tensor("blk.0.attn_q.weight.lora_b", {4, 8, 2}, kTensorF16, Image(128, 0));
        CHECK(compat(moe_3d, ModuleKind::LoraAdapter, two) == CompatCode::InvalidTensor);

        // P1-C: empty general.architecture key on a LoRA adapter is malformed.
        Gguf empty_arch;
        empty_arch.str("general.type", "adapter").str("adapter.type", "lora").str("general.architecture", "");
        empty_arch.f32("adapter.lora.alpha", 8.0f);
        empty_arch.tensor("blk.0.attn_q.weight.lora_a", {8, 4}, kTensorF16, Image(64, 0));
        empty_arch.tensor("blk.0.attn_q.weight.lora_b", {4, 8}, kTensorF16, Image(64, 0));
        CHECK(error_of(empty_arch.build()) == ManifestError::Malformed);

        // P1-D: overlapping LoRA tensor payload ranges are rejected.
        Bytes overlap;
        overlap.header(3, 2, 3);
        overlap.str("general.type").u32(kStr).str("adapter");
        overlap.str("adapter.type").u32(kStr).str("lora");
        overlap.str("adapter.lora.alpha").u32(kF32).f32(8.0f);
        overlap.str("blk.0.attn_q.weight.lora_a").u32(2).u64(8).u64(4).u32(kTensorF16).u64(0);
        overlap.str("blk.0.attn_q.weight.lora_b").u32(2).u64(4).u64(8).u32(kTensorF16).u64(0);
        overlap.pad_to(32).raw(Image(128, 0));
        ModuleManifest overlap_m;
        CHECK(inspect(overlap.data, overlap_m).ok());
        CHECK(check_module_compatibility(overlap_m, ModuleKind::LoraAdapter, base_model()).code ==
              CompatCode::InvalidTensor);
    }
    // Trained router modules.
    {
        Gguf router = tagged("router");
        router.u32("tundra.base.expert_count", 256);
        CHECK(compat(router, ModuleKind::Router) == CompatCode::Ok);
        CHECK(compat(tagged("router"), ModuleKind::Router) == CompatCode::MissingField);
    }
}

// ---------------------------------------------------------------------------
// 3. Command line text
// ---------------------------------------------------------------------------

void test_spec_parsing() {
    ControlVectorRequest request;
    std::string error;
    CHECK(parse_control_vector_spec("calm.gguf", request, &error) && request.path == "calm.gguf" && request.scale == 1.0f);
    CHECK(request.layer_begin == 0 && request.layer_end == -1);
    CHECK(parse_control_vector_spec("calm.gguf:0.5", request, &error) && request.path == "calm.gguf" && request.scale == 0.5f);
    CHECK(parse_control_vector_spec("dir/calm.gguf:-1.25", request, &error) && request.path == "dir/calm.gguf" &&
          request.scale == -1.25f);
    CHECK(parse_control_vector_spec("calm.gguf:+2", request, &error) && request.scale == 2.0f);
    CHECK(parse_control_vector_spec("calm.gguf:1e2", request, &error) && request.scale == 100.0f);
    CHECK(parse_control_vector_spec("calm.gguf:2.5E-1", request, &error) && request.scale == 0.25f);
    CHECK(parse_control_vector_spec("calm.gguf:.5", request, &error) && request.scale == 0.5f);
    CHECK(parse_control_vector_spec("calm.gguf:0.3", request, &error) && request.scale == 0.3f);
    CHECK(parse_control_vector_spec("calm.gguf:0", request, &error) && request.scale == 0.0f);
    // A Windows drive letter is not a scale.
    CHECK(parse_control_vector_spec("C:\\vectors\\calm.gguf", request, &error) && request.path == "C:\\vectors\\calm.gguf" &&
          request.scale == 1.0f);
    CHECK(parse_control_vector_spec("C:\\vectors\\calm.gguf:0.75", request, &error) &&
          request.path == "C:\\vectors\\calm.gguf" && request.scale == 0.75f);
    CHECK(parse_control_vector_spec("a:b", request, &error) && request.path == "a:b");
    CHECK(parse_control_vector_spec("calm.gguf:1.0x", request, &error) && request.path == "calm.gguf:1.0x");
    CHECK(!parse_control_vector_spec("", request, &error) && !error.empty());
    CHECK(!parse_control_vector_spec("calm.gguf:", request, &error));
    CHECK(!parse_control_vector_spec(":0.5", request, &error));
    CHECK(!parse_control_vector_spec("calm.gguf:1e999", request, &error));
    CHECK(!parse_control_vector_spec("calm.gguf:1e", request, nullptr) || request.path == "calm.gguf:1e");

    std::string plugin_name;
    std::string arg;
    CHECK(parse_router_plugin_spec("bias", plugin_name, arg, &error) && plugin_name == "bias" && arg.empty());
    CHECK(parse_router_plugin_spec("bias:alpha=0.1:x", plugin_name, arg, &error) && plugin_name == "bias" &&
          arg == "alpha=0.1:x");
    CHECK(parse_router_plugin_spec("my-router_2.v1:", plugin_name, arg, &error) && plugin_name == "my-router_2.v1" && arg.empty());
    CHECK(!parse_router_plugin_spec("", plugin_name, arg, &error));
    CHECK(!parse_router_plugin_spec(":arg", plugin_name, arg, &error));
    CHECK(!parse_router_plugin_spec("bad name", plugin_name, arg, &error));

    DrafterKind kind = DrafterKind::None;
    CHECK(drafter_kind_from_string("dflash2", kind) && kind == DrafterKind::DFlash2);
    CHECK(drafter_kind_from_string("dfly", kind) && kind == DrafterKind::DFly);
    CHECK(drafter_kind_from_string("dspark", kind) && kind == DrafterKind::DSpark);
    CHECK(drafter_kind_from_string("mtp", kind) && kind == DrafterKind::MTP);
    CHECK(drafter_kind_from_string("off", kind) && kind == DrafterKind::None);
    CHECK(!drafter_kind_from_string("auto", kind) && !drafter_kind_from_string("", kind));
    CHECK(std::string(drafter_kind_name(DrafterKind::DSpark)) == "dspark");
    CHECK(std::string(plugin_kind_name(PluginKind::LoopedAdapter)) == "looped_adapter");
    CHECK(module_kind_of(PluginKind::SpecDrafter) == ModuleKind::SpecDrafter);
}

// ---------------------------------------------------------------------------
// LayerSet and the compile-time facts of an empty chain
// ---------------------------------------------------------------------------

static_assert(HookChain{}.active_hooks_mask() == 0, "a new chain has no hooks");
static_assert(HookChain{}.empty() && !HookChain{}.has_predictor() && !HookChain{}.has_control_vector());
static_assert(!HookChain{}.has_drafter() && !HookChain{}.has_router() && !HookChain{}.has_looped_adapter());
static_assert(HookChain::mask_of(nullptr) == 0);
static_assert(!HookChain{}.steers_layer(0) && !HookChain{}.predictor_wants(0) && !HookChain{}.routes_layer(0));
static_assert(noexcept(HookChain{}.has_predictor()) && noexcept(HookChain::mask_of(nullptr)));
static_assert(kHookPredictor == 1u && kHookControlVector == 2u && kHookSpecDrafter == 4u && kHookRouter == 8u &&
              kHookLoopedAdapter == 16u);
static_assert(LayerSet::range(3, 6).test(3) && LayerSet::range(3, 6).test(5) && !LayerSet::range(3, 6).test(6));
static_assert(!LayerSet::range(3, 6).test(2) && LayerSet::range(3, 6).count() == 3);
static_assert(LayerSet::all().count() == kMaxHookLayers && LayerSet::all().test(255) && !LayerSet::all().test(256));
static_assert(!LayerSet{}.any() && !LayerSet{}.test(-1) && LayerSet::range(-5, 2).count() == 2);
static_assert(LayerSet::range(60, 70).test(63) && LayerSet::range(60, 70).test(64) && LayerSet::range(200, 999).count() == 56);
static_assert(ancestry_words(0) == 0 && ancestry_words(1) == 1 && ancestry_words(64) == 1 && ancestry_words(65) == 2);
static_assert(LoopPlan{}.visits(5) == 1 && !LoopPlan{}.loops());
static_assert((LoopPlan{16, 32, 3}.visits(16) == 3) && (LoopPlan{16, 32, 3}.visits(32) == 1) && (LoopPlan{16, 32, 3}.loops()));

void test_layer_set() {
    LayerSet set;
    set.set(0);
    set.set(64);
    set.set(255);
    set.set(256);  // ignored
    set.set(-1);   // ignored
    CHECK(set.count() == 3 && set.test(0) && set.test(64) && set.test(255) && !set.test(1));
    LayerSet other = LayerSet::range(10, 12);
    other.merge(set);
    CHECK(other.count() == 5 && other.any());
    CHECK(LayerSet::range(1, 3) == LayerSet::range(1, 3) && !(LayerSet::range(1, 3) == LayerSet::range(1, 4)));
}

// ---------------------------------------------------------------------------
// 4. ControlBank
// ---------------------------------------------------------------------------

ControlVector make_vector(const std::string& vector_name, const std::vector<std::pair<int, std::vector<float>>>& rows,
                          ControlMode mode = ControlMode::Add) {
    ControlVector v;
    v.name = vector_name;
    v.mode = mode;
    v.hidden_dim = rows.empty() ? 0 : static_cast<int>(rows.front().second.size());
    for (const auto& [layer, values] : rows) {
        v.layers.push_back(layer);
        v.rows.insert(v.rows.end(), values.begin(), values.end());
    }
    return v;
}

bool row_equals(const float* row, const std::vector<float>& expected) {
    if (row == nullptr) return false;
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (row[i] != expected[i]) return false;
    return true;
}

// What the bank must produce: the sum in double precision, rounded once.
std::vector<float> folded(const std::vector<std::pair<float, std::vector<float>>>& terms) {
    std::vector<double> sum(terms.front().second.size(), 0.0);
    for (const auto& [scale, values] : terms)
        for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += static_cast<double>(scale) * static_cast<double>(values[i]);
    std::vector<float> out;
    for (double v : sum) out.push_back(static_cast<float>(v));
    return out;
}

void test_control_bank() {
    const std::vector<float> a1 = ramp(1.0f, 0.25f), a2 = ramp(-2.0f, 0.5f), a3 = ramp(0.1f, 0.1f);
    const std::vector<float> b2 = ramp(3.0f, -1.0f), b3 = ramp(0.7f, 0.3f), b5 = ramp(-0.5f, 0.125f);
    std::string error;

    ControlBank bank(8, 8);
    CHECK(bank.empty() && bank.layer_count() == 8 && bank.hidden_dim() == 8 && !bank.layers().any());
    const std::uint64_t epoch0 = bank.epoch();

    CHECK_MSG(bank.add(make_vector("calm", {{1, a1}, {2, a2}, {3, a3}}), 0.5f, 0, -1, &error), error);
    CHECK(bank.size() == 1 && bank.epoch() != epoch0 && bank.scale(0) == 0.5f && bank.name(0) == "calm");
    CHECK(row_equals(bank.additive_row(1), folded({{0.5f, a1}})));
    CHECK(bank.additive_row(0) == nullptr && bank.additive_row(5) == nullptr);
    CHECK(bank.additive_row(-1) == nullptr && bank.additive_row(8) == nullptr);

    // A second vector, limited to layers 3..5: layer 2 of it stays out.
    CHECK_MSG(bank.add(make_vector("formal", {{2, b2}, {3, b3}, {5, b5}}), -2.0f, 3, 5, &error), error);
    CHECK(bank.size() == 2);
    CHECK(row_equals(bank.additive_row(1), folded({{0.5f, a1}})));
    CHECK(row_equals(bank.additive_row(2), folded({{0.5f, a2}})));
    CHECK(row_equals(bank.additive_row(3), folded({{0.5f, a3}, {-2.0f, b3}})));
    CHECK(row_equals(bank.additive_row(5), folded({{-2.0f, b5}})));
    CHECK(bank.additive_row(4) == nullptr);
    CHECK(bank.layers().count() == 4 && bank.layers().test(1) && bank.layers().test(2) && bank.layers().test(3) &&
          bank.layers().test(5));
    CHECK(bank.projection_count(3) == 0);

    // Scales change at run time. A muted vector steers nothing.
    const std::uint64_t epoch2 = bank.epoch();
    CHECK(bank.set_scale(0, 0.0f, &error));
    CHECK(bank.epoch() != epoch2 && bank.layers().count() == 2 && bank.additive_row(1) == nullptr);
    CHECK(row_equals(bank.additive_row(3), folded({{-2.0f, b3}})));
    CHECK(bank.set_scale(0, 1.5f, &error));
    CHECK(row_equals(bank.additive_row(3), folded({{1.5f, a3}, {-2.0f, b3}})));
    const std::uint64_t epoch3 = bank.epoch();
    CHECK(bank.set_scale(0, 1.5f, &error) && bank.epoch() == epoch3);  // no change, no new upload
    CHECK(!bank.set_scale(7, 1.0f, &error) && !bank.set_scale(0, std::numeric_limits<float>::quiet_NaN(), &error));
    CHECK(bank.scale(0) == 1.5f && bank.scale(9) == 0.0f && bank.name(9).empty());

    // The order of the files does not change the result.
    ControlBank reversed(8, 8);
    CHECK(reversed.add(make_vector("formal", {{2, b2}, {3, b3}, {5, b5}}), -2.0f, 3, 5, &error));
    CHECK(reversed.add(make_vector("calm", {{1, a1}, {2, a2}, {3, a3}}), 1.5f, 0, -1, &error));
    for (int layer = 0; layer < 8; ++layer) {
        const float* x = bank.additive_row(layer);
        const float* y = reversed.additive_row(layer);
        CHECK((x == nullptr) == (y == nullptr));
        if (x != nullptr && y != nullptr) CHECK(std::memcmp(x, y, 8 * sizeof(float)) == 0);
    }

    // Three vectors on one layer, and a layer that appears twice in one file.
    ControlBank three(8, 8);
    CHECK(three.add(make_vector("a", {{4, a1}}), 1.0f, 0, -1, &error));
    CHECK(three.add(make_vector("b", {{4, b2}}), 0.25f, 0, -1, &error));
    CHECK(three.add(make_vector("c", {{4, a3}, {4, b5}}), -3.0f, 4, 4, &error));
    CHECK(row_equals(three.additive_row(4), folded({{1.0f, a1}, {0.25f, b2}, {-3.0f, a3}, {-3.0f, b5}})));
    CHECK(three.layers().count() == 1);

    // Ablation directions are listed, not folded.
    ControlBank mixed(8, 8);
    CHECK(mixed.add(make_vector("refuse", {{2, a2}, {2, b2}, {6, a1}}, ControlMode::Ablate), 0.8f, 0, -1, &error));
    CHECK(mixed.add(make_vector("calm", {{2, a1}}), 2.0f, 0, -1, &error));
    CHECK(mixed.projection_count(2) == 2 && mixed.projection_count(6) == 1 && mixed.projection_count(3) == 0);
    CHECK(row_equals(mixed.projection(2, 0).direction, a2) && row_equals(mixed.projection(2, 1).direction, b2));
    CHECK(mixed.projection(2, 1).scale == 0.8f && mixed.projection(2, 2).direction == nullptr);
    CHECK(mixed.projection(-1, 0).direction == nullptr && mixed.projection_count(99) == 0);
    CHECK(row_equals(mixed.additive_row(2), folded({{2.0f, a1}})) && mixed.additive_row(6) == nullptr);
    CHECK(mixed.layers().count() == 2);

    // Refusals leave the bank as it was.
    const std::uint64_t before = bank.epoch();
    CHECK(!bank.add(make_vector("narrow", {{1, ramp(0, 1, 4)}}), 1.0f, 0, -1, &error) && contains(error, "narrow"));
    CHECK(!bank.add(make_vector("deep", {{8, a1}}), 1.0f, 0, -1, &error) && contains(error, "layer 8"));
    CHECK(!bank.add(make_vector("negative", {{-1, a1}}), 1.0f, 0, -1, &error));
    CHECK(!bank.add(make_vector("unsorted", {{3, a1}, {1, a2}}), 1.0f, 0, -1, &error));
    CHECK(!bank.add(make_vector("empty", {}), 1.0f, 0, -1, &error));
    CHECK(!bank.add(make_vector("nowhere", {{1, a1}}), 1.0f, 4, 6, &error) && contains(error, "4..6"));
    CHECK(!bank.add(make_vector("range", {{1, a1}}), 1.0f, 5, 2, &error));
    CHECK(!bank.add(make_vector("range", {{1, a1}}), 1.0f, 0, 8, &error));
    CHECK(!bank.add(make_vector("inf-scale", {{1, a1}}), std::numeric_limits<float>::infinity(), 0, -1, &error));
    std::vector<float> poisoned = a1;
    poisoned[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!bank.add(make_vector("nan", {{1, poisoned}}), 1.0f, 0, -1, &error) && contains(error, "finite"));
    ControlVector torn = make_vector("torn", {{1, a1}});
    torn.rows.pop_back();
    CHECK(!bank.add(std::move(torn), 1.0f, 0, -1, &error));
    CHECK(bank.size() == 2 && bank.epoch() == before);

    // Two finite vectors whose sum does not fit a float are refused together.
    const std::vector<float> giant(8, std::numeric_limits<float>::max());
    ControlBank overflow(8, 8);
    CHECK(overflow.add(make_vector("giant", {{1, giant}}), 1.0f, 0, -1, &error));
    const std::uint64_t overflow_epoch = overflow.epoch();
    CHECK(!overflow.add(make_vector("giant2", {{1, giant}}), 1.0f, 0, -1, &error) && contains(error, "overflow"));
    CHECK(overflow.size() == 1 && overflow.epoch() == overflow_epoch && row_equals(overflow.additive_row(1), giant));
    CHECK(!overflow.set_scale(0, 2.0f, &error) && overflow.scale(0) == 1.0f && row_equals(overflow.additive_row(1), giant));

    ControlBank shapeless;
    CHECK(!shapeless.add(make_vector("calm", {{1, a1}}), 1.0f, 0, -1, &error));
    ControlBank tall(300, 8);
    CHECK(!tall.add(make_vector("calm", {{1, a1}}), 1.0f, 0, -1, &error) && contains(error, "256"));

    bank.clear();
    CHECK(bank.empty() && !bank.layers().any() && bank.additive_row(1) == nullptr && bank.epoch() != before);
}

// ---------------------------------------------------------------------------
// Host stand-ins for plugins
// ---------------------------------------------------------------------------

struct Life {
    int created = 0;
    int destroyed = 0;
    [[nodiscard]] int alive() const { return created - destroyed; }
};

class FakePredictor final : public IExpertPredictorPlugin {
public:
    explicit FakePredictor(Life* life = nullptr, LayerSet layers = LayerSet::all(), int lookahead = 2)
        : life_(life), layers_(layers), lookahead_(lookahead) {
        if (life_ != nullptr) ++life_->created;
    }
    ~FakePredictor() override {
        if (life_ != nullptr) ++life_->destroyed;
    }
    [[nodiscard]] std::string_view name() const noexcept override { return "expertnet"; }
    [[nodiscard]] int lookahead() const noexcept override { return lookahead_; }
    [[nodiscard]] LayerSet trigger_layers() const noexcept override { return layers_; }
    void set_prefetch_sink(IExpertPrefetchSink* sink) noexcept override { sink_ = sink; }
    void on_reset(std::size_t keep_prefix) override { last_reset = static_cast<long long>(keep_prefix); }

    ExpertPrediction on_layer_lookahead(int layer_idx, const void* hidden, int num_tokens, void* stream) override {
        ++calls;
        last_layer = layer_idx;
        last_hidden = hidden;
        last_tokens = num_tokens;
        last_stream = stream;
        ExpertPrediction prediction;
        prediction.target_layer = layer_idx + lookahead_;
        if (submit_itself) {
            // A device predictor: the ids stay on the card and the prefetch is its own business.
            if (sink_ != nullptr) sink_->request_prefetch(prediction.target_layer, ids_, 2);
            prediction.prefetch_submitted = true;
            return prediction;
        }
        ids_[0] = layer_idx * 10;
        ids_[1] = layer_idx * 10 + 1;
        ids_[2] = layer_idx * 10 + 2;
        prediction.expert_ids = ids_;
        prediction.count = 3;
        return prediction;
    }

    int calls = 0;
    int last_layer = -1;
    int last_tokens = 0;
    long long last_reset = -1;
    const void* last_hidden = nullptr;
    void* last_stream = nullptr;
    bool submit_itself = false;
    [[nodiscard]] IExpertPrefetchSink* sink() const { return sink_; }

private:
    Life* life_;
    LayerSet layers_;
    int lookahead_;
    IExpertPrefetchSink* sink_ = nullptr;
    std::int32_t ids_[3] = {};
};

class RecordingSink final : public IExpertPrefetchSink {
public:
    void request_prefetch(int target_layer, const std::int32_t* expert_ids, int count) noexcept override {
        ++calls;
        last_layer = target_layer;
        last_count = count;
        last_first = count > 0 ? expert_ids[0] : -1;
    }
    int calls = 0;
    int last_layer = -1;
    int last_count = 0;
    std::int32_t last_first = -1;
};

// Applies a ControlBank to a residual stream that lives in host memory. The
// GPU backend does the same on the device; this is the reference the test
// checks composition against.
class HostControlPlugin final : public IControlVectorPlugin {
public:
    HostControlPlugin(const ControlBank* bank, Life* life = nullptr, std::vector<int>* order = nullptr, int id = 0)
        : bank_(bank), life_(life), order_(order), id_(id) {
        if (life_ != nullptr) ++life_->created;
    }
    ~HostControlPlugin() override {
        if (life_ != nullptr) ++life_->destroyed;
    }
    [[nodiscard]] std::string_view name() const noexcept override { return "controlbank"; }
    [[nodiscard]] LayerSet layers() const noexcept override { return bank_->layers(); }

    void on_layer_residual(int layer_idx, void* hidden, int num_tokens, int hidden_dim, int dtype, void*) override {
        ++calls;
        if (order_ != nullptr) order_->push_back(id_);
        if (dtype != kHiddenF32 || hidden_dim != bank_->hidden_dim()) {
            ++rejected;
            return;
        }
        auto* h = static_cast<float*>(hidden);
        const auto width = static_cast<std::size_t>(hidden_dim);
        if (const float* add = bank_->additive_row(layer_idx)) {
            for (int t = 0; t < num_tokens; ++t)
                for (std::size_t i = 0; i < width; ++i) h[static_cast<std::size_t>(t) * width + i] += add[i];
        }
    }

    int calls = 0;
    int rejected = 0;

private:
    const ControlBank* bank_;
    Life* life_;
    std::vector<int>* order_;
    int id_;
};

class FakeDrafter final : public ISpecDrafterPlugin {
public:
    explicit FakeDrafter(Life* life = nullptr, DrafterKind kind = DrafterKind::DFlash2) : life_(life), kind_(kind) {
        if (life_ != nullptr) ++life_->created;
    }
    ~FakeDrafter() override {
        if (life_ != nullptr) ++life_->destroyed;
    }
    [[nodiscard]] std::string_view name() const noexcept override { return drafter_kind_name(kind_); }
    [[nodiscard]] DrafterTraits traits() const noexcept override {
        DrafterTraits traits;
        traits.kind = kind_;
        traits.max_nodes = 8;
        traits.max_depth = 3;
        traits.is_tree = true;
        return traits;
    }
    // Proposes a fixed tree below the last committed token T:
    //   0: T+1        1: T+2
    //   2: T+11 (0)   3: T+12 (0)
    //   4: T+111 (2)
    int propose_tree(const DraftRequest& request, DraftTree* tree) override {
        if (request.history_len == 0 || tree->capacity < 5 || request.max_nodes < 5) return 0;
        const std::int32_t t = request.history[request.history_len - 1];
        const DraftNode nodes[5] = {{t + 1, -1, -0.1f, 1, 0}, {t + 2, -1, -2.0f, 1, 0}, {t + 11, 0, -0.2f, 2, 0},
                                    {t + 12, 0, -1.5f, 2, 0}, {t + 111, 2, -0.3f, 3, 0}};
        std::copy(std::begin(nodes), std::end(nodes), tree->nodes);
        tree->count = 5;
        return 5;
    }
    void commit_accepted(const DraftTree&, const std::int32_t* accepted_nodes, int accepted_count,
                         std::int32_t next_token) override {
        committed.assign(accepted_nodes, accepted_nodes + accepted_count);
        committed_next = next_token;
    }
    std::vector<std::int32_t> committed;
    std::int32_t committed_next = -1;

private:
    Life* life_;
    DrafterKind kind_;
};

class FakeRouter final : public IRouterPlugin {
public:
    explicit FakeRouter(Life* life = nullptr, LayerSet layers = LayerSet::all(), std::string arg = {})
        : arg_(std::move(arg)), life_(life), layers_(layers) {
        if (life_ != nullptr) ++life_->created;
    }
    ~FakeRouter() override {
        if (life_ != nullptr) ++life_->destroyed;
    }
    [[nodiscard]] std::string_view name() const noexcept override { return "bias"; }
    [[nodiscard]] LayerSet layers() const noexcept override { return layers_; }
    RouterAction on_router_scores(const RouterRequest& request, const RouterSelection&) override {
        ++calls;
        last_layer = request.layer_idx;
        return action;
    }
    int calls = 0;
    int last_layer = -1;
    RouterAction action = RouterAction::Biased;
    [[nodiscard]] const std::string& arg() const { return arg_; }

private:
    std::string arg_;
    Life* life_;
    LayerSet layers_;
};

class FakeLooped final : public ILoopedAdapterPlugin {
public:
    explicit FakeLooped(Life* life = nullptr) : life_(life) {
        if (life_ != nullptr) ++life_->created;
    }
    ~FakeLooped() override {
        if (life_ != nullptr) ++life_->destroyed;
    }
    [[nodiscard]] std::string_view name() const noexcept override { return "looped"; }
    [[nodiscard]] LoopPlan plan_loop(int requested_passes) const noexcept override {
        return LoopPlan{16, 32, requested_passes > 0 ? requested_passes : 2};
    }
    void on_block_residual(const LoopStep& step) override {
        ++calls;
        last_block = step.block_idx;
        last_pass = step.pass_idx;
    }
    int calls = 0;
    int last_block = -1;
    int last_pass = -1;

private:
    Life* life_;
};

// Claims to be a predictor without implementing the interface.
class Impostor final : public IPlugin {
public:
    [[nodiscard]] PluginKind kind() const noexcept override { return PluginKind::ExpertPredictor; }
    [[nodiscard]] std::string_view name() const noexcept override { return "impostor"; }
};

// ---------------------------------------------------------------------------
// 5. Registry
// ---------------------------------------------------------------------------

void test_registry() {
    PluginRegistry registry;
    std::string error;
    const PluginFactory make_predictor = [](const PluginCreateInfo&, std::string&) -> std::unique_ptr<IPlugin> {
        return std::make_unique<FakePredictor>();
    };
    CHECK(registry.add(PluginKind::ExpertPredictor, "expertnet", make_predictor, &error));
    CHECK(!registry.add(PluginKind::ExpertPredictor, "expertnet", make_predictor, &error) && contains(error, "already"));
    CHECK(!registry.add(PluginKind::ExpertPredictor, "", make_predictor, &error));
    CHECK(!registry.add(PluginKind::ExpertPredictor, "empty", PluginFactory{}, &error));
    // The same name under another kind is a different plugin.
    CHECK(registry.add(PluginKind::Router, "expertnet", [](const PluginCreateInfo&, std::string&) -> std::unique_ptr<IPlugin> {
        return std::make_unique<FakeRouter>();
    }));
    CHECK(registry.add(PluginKind::Router, "bias", [](const PluginCreateInfo&, std::string& why) -> std::unique_ptr<IPlugin> {
        why = "no device memory";
        return nullptr;
    }));
    CHECK(registry.add(PluginKind::LoopedAdapter, "liar", make_predictor));
    CHECK(registry.contains(PluginKind::ExpertPredictor, "expertnet") && !registry.contains(PluginKind::SpecDrafter, "expertnet"));
    CHECK((registry.list(PluginKind::Router) == std::vector<std::string>{"bias", "expertnet"}));
    CHECK(registry.list(PluginKind::SpecDrafter).empty());

    PluginCreateInfo info;
    info.kind = PluginKind::ExpertPredictor;
    info.impl = "expertnet";
    std::unique_ptr<IPlugin> plugin = registry.create(info, &error);
    CHECK(plugin != nullptr && plugin->kind() == PluginKind::ExpertPredictor && plugin->name() == "expertnet");

    info.impl = "nope";
    CHECK(registry.create(info, &error) == nullptr && contains(error, "nope"));
    info.kind = PluginKind::Router;
    info.impl = "bias";
    CHECK(registry.create(info, &error) == nullptr && error == "no device memory");
    info.kind = PluginKind::LoopedAdapter;
    info.impl = "liar";
    CHECK(registry.create(info, &error) == nullptr && contains(error, "registered as"));

    CHECK(&PluginRegistry::global() == &PluginRegistry::global());
    CHECK(default_plugin_impl(PluginKind::ExpertPredictor, nullptr, DrafterKind::None) == "expertnet");
    CHECK(default_plugin_impl(PluginKind::ControlVector, nullptr, DrafterKind::None) == "controlbank");
    CHECK(default_plugin_impl(PluginKind::SpecDrafter, nullptr, DrafterKind::DSpark) == "dspark");
    CHECK(default_plugin_impl(PluginKind::LoopedAdapter, nullptr, DrafterKind::None) == "looped");
    ModuleManifest custom;
    custom.impl = "expertnet-v2";
    CHECK(default_plugin_impl(PluginKind::ExpertPredictor, &custom, DrafterKind::None) == "expertnet-v2");
}

// ---------------------------------------------------------------------------
// 6. HookChain
// ---------------------------------------------------------------------------

void test_hook_chain_attach() {
    HookChain chain;
    std::string error;
    CHECK(chain.empty() && chain.active_hooks_mask() == 0 && HookChain::mask_of(&chain) == 0);
    CHECK(!chain.attach(nullptr, &error) && !error.empty());
    CHECK(!chain.detach(nullptr));

    FakePredictor predictor;
    FakeDrafter drafter;
    FakeRouter router;
    FakeLooped looped;
    ControlBank bank(40, 8);
    CHECK(bank.add(make_vector("calm", {{3, ramp(1, 1)}}), 1.0f, 0, -1, &error));
    HostControlPlugin control(&bank);

    CHECK(chain.attach(&predictor, &error) && chain.active_hooks_mask() == kHookPredictor && chain.has_predictor());
    CHECK(chain.has(PluginKind::ExpertPredictor) && !chain.has(PluginKind::Router));
    CHECK(chain.attach(&control, &error) && chain.has_control_vector() && chain.control_vector_count() == 1);
    CHECK(chain.attach(&drafter, &error) && chain.has_drafter() && chain.drafter() == &drafter);
    CHECK(chain.attach(&router, &error) && chain.has_router() && chain.router() == &router);
    CHECK(chain.attach(&looped, &error) && chain.has_looped_adapter() && chain.looped_adapter() == &looped);
    CHECK(chain.active_hooks_mask() == 31u && HookChain::mask_of(&chain) == 31u && !chain.empty());
    CHECK(chain.predictor() == &predictor && chain.control_vector(0) == &control);
    CHECK(chain.control_vector(1) == nullptr && chain.control_vector(-1) == nullptr);

    // One of each single-slot kind.
    FakePredictor second_predictor;
    FakeDrafter second_drafter;
    FakeRouter second_router;
    FakeLooped second_looped;
    CHECK(!chain.attach(&second_predictor, &error) && contains(error, "already"));
    CHECK(!chain.attach(&second_drafter, &error) && !chain.attach(&second_router, &error) &&
          !chain.attach(&second_looped, &error));
    CHECK(!chain.attach(&control, &error) && contains(error, "already"));
    CHECK(chain.active_hooks_mask() == 31u);

    // A plugin that lies about its kind is refused instead of miscast.
    Impostor impostor;
    HookChain fresh;
    CHECK(!fresh.attach(&impostor, &error) && contains(error, "IExpertPredictorPlugin") && fresh.empty());

    // Detach clears exactly one bit each.
    CHECK(chain.detach(&predictor) && !chain.has_predictor() && chain.predictor() == nullptr);
    CHECK(!chain.detach(&predictor) && !chain.detach(&second_router));
    CHECK(chain.detach(&router) && chain.detach(&drafter) && chain.detach(&looped));
    CHECK(chain.active_hooks_mask() == kHookControlVector);
    CHECK(chain.detach(&control) && chain.empty() && chain.control_vector_count() == 0 && !chain.steers_layer(3));

    // Control slots: a fixed number, attach order kept across a detach.
    std::vector<int> order;
    ControlBank banks[5] = {ControlBank(40, 8), ControlBank(40, 8), ControlBank(40, 8), ControlBank(40, 8), ControlBank(40, 8)};
    std::vector<std::unique_ptr<HostControlPlugin>> plugins;
    for (int i = 0; i < 5; ++i) {
        CHECK(banks[i].add(make_vector("v", {{3, ramp(1, 1)}, {5 + i, ramp(1, 1)}}), 1.0f, 0, -1, &error));
        plugins.push_back(std::make_unique<HostControlPlugin>(&banks[i], nullptr, &order, i));
    }
    for (int i = 0; i < kMaxControlVectorPlugins; ++i) CHECK(chain.attach(plugins[static_cast<std::size_t>(i)].get(), &error));
    CHECK(!chain.attach(plugins[4].get(), &error) && contains(error, "ControlBank"));
    CHECK(chain.control_vector_count() == kMaxControlVectorPlugins);
    float hidden[8] = {};
    chain.layer_residual(3, hidden, 1, 8, kHiddenF32, nullptr);
    CHECK((order == std::vector<int>{0, 1, 2, 3}));
    CHECK(chain.detach(plugins[1].get()) && chain.control_vector_count() == 3);
    order.clear();
    chain.layer_residual(3, hidden, 1, 8, kHiddenF32, nullptr);
    CHECK((order == std::vector<int>{0, 2, 3}));
    CHECK(!chain.steers_layer(6) && chain.steers_layer(5) && chain.steers_layer(7) && chain.steers_layer(8));
    order.clear();
    chain.layer_residual(7, hidden, 1, 8, kHiddenF32, nullptr);  // only plugin 2 steers layer 7
    CHECK((order == std::vector<int>{2}));
    CHECK(chain.attach(plugins[4].get(), &error));
    order.clear();
    chain.layer_residual(3, hidden, 1, 8, kHiddenF32, nullptr);
    CHECK((order == std::vector<int>{0, 2, 3, 4}));

    chain.clear();
    CHECK(chain.empty() && chain.control_vector_count() == 0 && chain.control_vector(0) == nullptr);
    order.clear();
    chain.layer_residual(3, hidden, 1, 8, kHiddenF32, nullptr);
    CHECK(order.empty());
}

void test_hook_chain_dispatch() {
    std::string error;
    float hidden[16] = {};
    int stream_tag = 0;

    // Predictor: layer filter, prefetch forwarding, both sink orders.
    {
        HookChain chain;
        LayerSet triggers;
        triggers.set(2);
        triggers.set(4);
        FakePredictor predictor(nullptr, triggers, 3);
        RecordingSink sink;
        chain.set_prefetch_sink(&sink);  // sink first, predictor second
        CHECK(chain.attach(&predictor, &error) && predictor.sink() == &sink && chain.prefetch_sink() == &sink);
        CHECK(chain.predictor_wants(2) && chain.predictor_wants(4) && !chain.predictor_wants(3));

        ExpertPrediction skipped = chain.layer_lookahead(3, hidden, 2, &stream_tag);
        CHECK(predictor.calls == 0 && skipped.count == 0 && skipped.target_layer == -1 && sink.calls == 0);
        ExpertPrediction hit = chain.layer_lookahead(4, hidden, 2, &stream_tag);
        CHECK(predictor.calls == 1 && predictor.last_layer == 4 && predictor.last_hidden == hidden);
        CHECK(predictor.last_tokens == 2 && predictor.last_stream == &stream_tag);
        CHECK(hit.count == 3 && hit.target_layer == 7 && hit.expert_ids[0] == 40 && hit.prefetch_submitted);
        CHECK(sink.calls == 1 && sink.last_layer == 7 && sink.last_count == 3 && sink.last_first == 40);

        // A predictor that submits on its own is not forwarded a second time.
        predictor.submit_itself = true;
        hit = chain.layer_lookahead(2, hidden, 1, nullptr);
        CHECK(hit.prefetch_submitted && hit.count == 0 && sink.calls == 2 && sink.last_layer == 5);

        // Without a sink the ids still come back to the caller.
        chain.set_prefetch_sink(nullptr);
        predictor.submit_itself = false;
        hit = chain.layer_lookahead(2, hidden, 1, nullptr);
        CHECK(predictor.sink() == nullptr && hit.count == 3 && !hit.prefetch_submitted && sink.calls == 2);

        CHECK(chain.detach(&predictor) && predictor.sink() == nullptr);
        HookChain late;
        CHECK(late.attach(&predictor, &error));
        late.set_prefetch_sink(&sink);  // predictor first, sink second
        CHECK(predictor.sink() == &sink);
        late.clear();
        CHECK(predictor.sink() == nullptr);
    }
    // Router: layer filter and the downgrade of an impossible selection.
    {
        HookChain chain;
        FakeRouter router(nullptr, LayerSet::range(10, 20));
        CHECK(chain.attach(&router, &error) && chain.routes_layer(10) && !chain.routes_layer(20));
        RouterRequest request;
        request.layer_idx = 5;
        CHECK(chain.router_scores(request, RouterSelection{}) == RouterAction::Unchanged && router.calls == 0);
        request.layer_idx = 12;
        CHECK(chain.router_scores(request, RouterSelection{}) == RouterAction::Biased && router.calls == 1);
        router.action = RouterAction::Selected;
        CHECK(chain.router_scores(request, RouterSelection{}) == RouterAction::Biased);  // nowhere to write a selection
        std::int32_t ids[4] = {};
        float weights[4] = {};
        RouterSelection selection;
        selection.expert_ids_device_ptr = ids;
        selection.weights_device_ptr = weights;
        CHECK(chain.router_scores(request, selection) == RouterAction::Selected);
        router.action = RouterAction::Unchanged;
        CHECK(chain.router_scores(request, selection) == RouterAction::Unchanged && router.last_layer == 12);
    }
    // Looped adapter.
    {
        HookChain chain;
        const LoopPlan stock = chain.plan_loop(4);
        CHECK(stock.passes == 1 && !stock.loops() && stock.visits(20) == 1);
        FakeLooped looped;
        LoopStep step;
        step.block_idx = 20;
        step.pass_idx = 1;
        chain.block_residual(step);
        CHECK(looped.calls == 0);
        CHECK(chain.attach(&looped, &error));
        const LoopPlan plan = chain.plan_loop(0);
        CHECK(plan.loops() && plan.passes == 2 && plan.visits(15) == 1 && plan.visits(16) == 2 && plan.visits(31) == 2);
        CHECK(chain.plan_loop(3).passes == 3);
        chain.block_residual(step);
        CHECK(looped.calls == 1 && looped.last_block == 20 && looped.last_pass == 1);
    }
    // A plugin that changes what it steers is picked up by refresh_layers.
    {
        HookChain chain;
        ControlBank bank(40, 8);
        CHECK(bank.add(make_vector("calm", {{3, ramp(1, 1)}}), 1.0f, 0, -1, &error));
        HostControlPlugin control(&bank);
        CHECK(chain.attach(&control, &error) && chain.steers_layer(3));
        CHECK(bank.set_scale(0, 0.0f, &error));
        CHECK(chain.steers_layer(3));  // the chain still holds the old set
        chain.refresh_layers();
        CHECK(!chain.steers_layer(3) && chain.has_control_vector());
        chain.layer_residual(3, hidden, 1, 8, kHiddenF32, nullptr);
        CHECK(control.calls == 0);
    }
}

// The layer loop of a model runner, reduced to its shape: real arithmetic per
// layer plus every hook a runner calls. `work` is opaque to the optimiser, as
// a kernel launch is, so the mask is read again on every layer.
TEST_NOINLINE void layer_work(float* hidden, int width, float gain) {
    for (int i = 0; i < width; ++i) hidden[i] = hidden[i] * gain + 0.001f;
}

TEST_NOINLINE float run_plain(float* hidden, int width, int layers, int steps) {
    for (int s = 0; s < steps; ++s)
        for (int layer = 0; layer < layers; ++layer) layer_work(hidden, width, 0.999f);
    return hidden[0];
}

TEST_NOINLINE float run_hooked(HookChain* hooks, float* hidden, int width, int layers, int steps) {
    for (int s = 0; s < steps; ++s) {
        const LoopPlan loop = hooks != nullptr ? hooks->plan_loop(0) : LoopPlan{};
        for (int layer = 0; layer < layers; ++layer) {
            if (hooks != nullptr && hooks->has_predictor()) hooks->layer_lookahead(layer, hidden, 1, nullptr);
            if (hooks != nullptr && hooks->has_router()) {
                RouterRequest request;
                request.layer_idx = layer;
                hooks->router_scores(request, RouterSelection{});
            }
            layer_work(hidden, width, 0.999f);
            if (hooks != nullptr) hooks->layer_residual(layer, hidden, 1, width, kHiddenF32, nullptr);
            if (loop.visits(layer) > 1) {
                LoopStep step;
                step.block_idx = layer;
                hooks->block_residual(step);
            }
        }
    }
    return hidden[0];
}

template <class Run>
double ns_per_layer(Run&& run, int layers, int steps) {
    const auto start = std::chrono::steady_clock::now();
    run();
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(stop - start).count() /
           (static_cast<double>(layers) * static_cast<double>(steps));
}

void test_hook_chain_zero_overhead() {
    constexpr int kWidth = 64;
    constexpr int kLayers = 48;
    std::vector<float> hidden(kWidth, 1.0f);
    HookChain empty;

    // Structural half: an empty chain makes no call and no allocation, and the
    // data it was handed is exactly what a run without hooks produces.
    std::vector<float> plain(kWidth, 1.0f);
    std::vector<float> hooked(kWidth, 1.0f);
    const std::size_t allocations_before = g_allocations.load();
    run_plain(plain.data(), kWidth, kLayers, 2000);
    run_hooked(&empty, hooked.data(), kWidth, kLayers, 2000);
    run_hooked(nullptr, hooked.data(), kWidth, kLayers, 0);
    CHECK(g_allocations.load() == allocations_before);
    CHECK(std::memcmp(plain.data(), hooked.data(), kWidth * sizeof(float)) == 0);
    CHECK(empty.layer_lookahead(0, hidden.data(), 1, nullptr).count == 0);
    CHECK(empty.router_scores(RouterRequest{}, RouterSelection{}) == RouterAction::Unchanged);

    // A full chain dispatches without allocating either.
    {
        std::string error;
        ControlBank bank(kLayers, kWidth);
        CHECK(bank.add(make_vector("calm", {{3, std::vector<float>(kWidth, 0.01f)}, {40, std::vector<float>(kWidth, 0.02f)}}),
                       0.5f, 0, -1, &error));
        FakePredictor predictor;
        RecordingSink sink;
        HostControlPlugin control(&bank);
        FakeRouter router;
        FakeLooped looped;
        FakeDrafter drafter;
        HookChain full;
        full.set_prefetch_sink(&sink);
        CHECK(full.attach(&predictor, &error) && full.attach(&control, &error) && full.attach(&router, &error) &&
              full.attach(&looped, &error) && full.attach(&drafter, &error));
        std::vector<float> steered(kWidth, 1.0f);
        const std::size_t before = g_allocations.load();
        run_hooked(&full, steered.data(), kWidth, kLayers, 200);
        CHECK(g_allocations.load() == before);
        CHECK(predictor.calls == 200 * kLayers && sink.calls == 200 * kLayers && router.calls == 200 * kLayers);
        CHECK(control.calls == 200 * 2 && looped.calls == 200 * 16 && control.rejected == 0);
    }

    // Timing half: the empty chain against no hooks at all. The loop above has
    // four hook sites per layer (lookahead, router, residual, loop visit), so
    // the difference divided by four is the price of one site. An inline mask
    // test costs about one CPU cycle; a call that was not inlined, or a
    // virtual call, costs several nanoseconds and fails this bound.
    //
    // Timing needs an optimised build without instrumentation and a machine
    // that can hold still: two series of the same plain loop are compared
    // first, and when they disagree the bound is reported but not asserted.
    // TUNDRA_TEST_SKIP_TIMING=1 turns the assertion off by hand.
    bool timed = true;
    const char* why_not = "";
#if !defined(NDEBUG) && !defined(__OPTIMIZE__)
    timed = false;
    why_not = "unoptimised build";
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    timed = false;
    why_not = "sanitizer build";
#endif
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
    timed = false;
    why_not = "sanitizer build";
#endif
#endif
    if (const char* skip = std::getenv("TUNDRA_TEST_SKIP_TIMING"); skip != nullptr && skip[0] == '1') {
        timed = false;
        why_not = "TUNDRA_TEST_SKIP_TIMING=1";
    }

    constexpr int kSteps = 10000;
    constexpr double kSites = 4.0;
    double plain_a = 1e30, plain_b = 1e30, empty_ns = 1e30;
    for (int round = 0; round < 15; ++round) {
        plain_a = std::min(plain_a, ns_per_layer([&] { run_plain(hidden.data(), kWidth, kLayers, kSteps); }, kLayers, kSteps));
        empty_ns = std::min(empty_ns,
                            ns_per_layer([&] { run_hooked(&empty, hidden.data(), kWidth, kLayers, kSteps); }, kLayers, kSteps));
        plain_b = std::min(plain_b, ns_per_layer([&] { run_plain(hidden.data(), kWidth, kLayers, kSteps); }, kLayers, kSteps));
    }
    const double plain_ns = std::min(plain_a, plain_b);
    const double noise_per_site = std::fabs(plain_a - plain_b) / kSites;
    const double per_site = (empty_ns - plain_ns) / kSites;
    if (timed && noise_per_site >= 0.25) {
        timed = false;
        why_not = "machine too busy to time";
    }
    std::printf("empty HookChain: %.3f ns/layer without hooks, %.3f ns/layer with an empty chain, %+.3f ns per hook site "
                "(timer noise %.3f ns)%s%s%s\n",
                plain_ns, empty_ns, per_site, noise_per_site, timed ? "" : " [not asserted: ", why_not, timed ? "" : "]");
    // One nanosecond per site on a free core. A core that is shared with other
    // work runs the plain loop slower as well, so the bound grows with it.
    const double bound = std::max(1.0, 0.15 * plain_ns);
    if (timed) CHECK_MSG(per_site < bound, "an empty hook site costs " + std::to_string(per_site) + " ns");
}

// ---------------------------------------------------------------------------
// 7. Draft trees
// ---------------------------------------------------------------------------

void test_draft_trees() {
    std::string error;
    FakeDrafter drafter;
    const std::int32_t history[] = {5, 9, 100};
    DraftNode storage[8];
    DraftTree tree;
    tree.nodes = storage;
    tree.capacity = 8;
    DraftRequest request;
    request.history = history;
    request.history_len = 3;
    request.max_nodes = 8;
    request.max_depth = 3;

    CHECK(drafter.propose_tree(request, &tree) == 5 && tree.count == 5);
    CHECK_MSG(validate_draft_tree(tree, 1000, &error), error);
    CHECK(!validate_draft_tree(tree, 150, &error) && contains(error, "token"));  // 211 is outside a 150-token vocabulary

    // Ancestry: a node sees itself and its ancestors, never its siblings.
    std::uint64_t mask[8] = {};
    CHECK(drafter.build_ancestry_mask(tree, mask, 1));
    CHECK(mask[0] == 0b00001 && mask[1] == 0b00010 && mask[2] == 0b00101 && mask[3] == 0b01001 && mask[4] == 0b10101);
    CHECK(!build_ancestry_mask(tree, mask, 0) && !build_ancestry_mask(tree, nullptr, 1));

    // The target agrees with 101, 111 and 211, then says 7.
    {
        const std::int32_t target[6] = {101, 111, 0, 211, 0, 7};
        std::int32_t accepted[8] = {};
        std::int32_t next = -1;
        const int count = select_accepted_path(tree, target, accepted, 8, &next);
        CHECK(count == 3 && accepted[0] == 0 && accepted[1] == 2 && accepted[2] == 4 && next == 7);
        drafter.commit_accepted(tree, accepted, count, next);
        CHECK((drafter.committed == std::vector<std::int32_t>{0, 2, 4}) && drafter.committed_next == 7);
    }
    // The second branch at depth 1, then a miss.
    {
        const std::int32_t target[6] = {102, 0, 555, 0, 0, 0};
        std::int32_t accepted[8] = {};
        std::int32_t next = -1;
        CHECK(select_accepted_path(tree, target, accepted, 8, &next) == 1 && accepted[0] == 1 && next == 555);
    }
    // Nothing accepted: the target's own token is the next one.
    {
        const std::int32_t target[6] = {42, 0, 0, 0, 0, 0};
        std::int32_t accepted[8] = {};
        std::int32_t next = -1;
        CHECK(select_accepted_path(tree, target, accepted, 8, &next) == 0 && next == 42);
        // A short output buffer stops the walk; the next token still follows what was accepted.
        const std::int32_t agree[6] = {101, 111, 0, 211, 0, 7};
        CHECK(select_accepted_path(tree, agree, accepted, 2, &next) == 2 && next == 211);
        CHECK(select_accepted_path(tree, agree, accepted, 0, &next) == 0 && next == 101);
        CHECK(select_accepted_path(tree, nullptr, accepted, 8, &next) == 0 && next == -1);
        DraftTree none;
        CHECK(select_accepted_path(none, agree, accepted, 8, &next) == 0 && next == 101);
    }

    // A chain longer than one mask word.
    {
        std::vector<DraftNode> chain(70);
        for (int i = 0; i < 70; ++i) chain[static_cast<std::size_t>(i)] = DraftNode{i, i - 1, 0.0f, static_cast<std::uint16_t>(i + 1), 0};
        DraftTree long_tree;
        long_tree.nodes = chain.data();
        long_tree.capacity = 70;
        long_tree.count = 70;
        CHECK(validate_draft_tree(long_tree, 0, &error));
        std::vector<std::uint64_t> rows(70 * 2, ~std::uint64_t{0});
        CHECK(!build_ancestry_mask(long_tree, rows.data(), 1));  // rows too narrow
        CHECK(build_ancestry_mask(long_tree, rows.data(), 2));
        CHECK(rows[0] == 1 && rows[1] == 0);
        CHECK(rows[63 * 2] == ~std::uint64_t{0} && rows[63 * 2 + 1] == 0);
        CHECK(rows[69 * 2] == ~std::uint64_t{0} && rows[69 * 2 + 1] == 0x3f);
    }

    // Malformed trees.
    {
        DraftNode bad[3] = {{1, -1, 0.0f, 1, 0}, {2, 2, 0.0f, 2, 0}, {3, 0, 0.0f, 2, 0}};  // node 1 names a later parent
        DraftTree t;
        t.nodes = bad;
        t.capacity = 3;
        t.count = 3;
        std::uint64_t rows[3] = {};
        CHECK(!validate_draft_tree(t, 0, &error) && !build_ancestry_mask(t, rows, 1));
        bad[1].parent = 0;
        bad[1].depth = 5;
        CHECK(!validate_draft_tree(t, 0, &error) && contains(error, "depth"));
        bad[1].depth = 2;
        bad[2].token = -4;
        CHECK(!validate_draft_tree(t, 0, &error));
        bad[2].token = 3;
        CHECK(validate_draft_tree(t, 0, &error) && build_ancestry_mask(t, rows, 1));
        t.count = 4;  // more nodes than storage
        CHECK(!validate_draft_tree(t, 0, &error) && !build_ancestry_mask(t, rows, 1));
        t.count = -1;
        CHECK(!validate_draft_tree(t, 0, &error));
        DraftTree hollow;
        hollow.capacity = 2;
        hollow.count = 2;
        CHECK(!validate_draft_tree(hollow, 0, &error) && !build_ancestry_mask(hollow, rows, 1));
        DraftTree empty_tree;
        CHECK(validate_draft_tree(empty_tree, 0, &error) && build_ancestry_mask(empty_tree, nullptr, 0));
    }
    const DrafterTraits traits = drafter.traits();
    CHECK(traits.kind == DrafterKind::DFlash2 && traits.max_nodes == 8 && traits.max_depth == 3 && traits.is_tree);
}

// ---------------------------------------------------------------------------
// 8. PluginHost
// ---------------------------------------------------------------------------

struct Backends {
    Life predictor, control, drafter, router, looped;
    int control_bank_seen = 0;
    std::string router_arg;
    std::string predictor_path;
    int predictor_devices = 0;
    void* context_seen = nullptr;
    bool fail_looped = false;

    [[nodiscard]] int alive() const {
        return predictor.alive() + control.alive() + drafter.alive() + router.alive() + looped.alive();
    }
    [[nodiscard]] int created() const {
        return predictor.created + control.created + drafter.created + router.created + looped.created;
    }

    // What a GPU backend does at start-up: one factory per implementation.
    void register_into(PluginRegistry& registry, bool with_predictor = true, bool with_drafter = true) {
        if (with_predictor) {
            CHECK(registry.add(PluginKind::ExpertPredictor, "expertnet",
                               [this](const PluginCreateInfo& info, std::string&) -> std::unique_ptr<IPlugin> {
                                   predictor_path = std::string(info.path);
                                   predictor_devices = info.device_count;
                                   context_seen = info.backend_context;
                                   const int lookahead = info.manifest != nullptr ? static_cast<int>(info.manifest->predictor_lookahead) : 1;
                                   return std::make_unique<FakePredictor>(&predictor, LayerSet::all(), lookahead);
                               }));
        }
        CHECK(registry.add(PluginKind::ControlVector, "controlbank",
                           [this](const PluginCreateInfo& info, std::string& why) -> std::unique_ptr<IPlugin> {
                               if (info.control_bank == nullptr) {
                                   why = "no control bank";
                                   return nullptr;
                               }
                               control_bank_seen = static_cast<int>(info.control_bank->size());
                               return std::make_unique<HostControlPlugin>(info.control_bank, &control);
                           }));
        if (with_drafter) {
            CHECK(registry.add(PluginKind::SpecDrafter, "dflash2",
                               [this](const PluginCreateInfo& info, std::string&) -> std::unique_ptr<IPlugin> {
                                   return std::make_unique<FakeDrafter>(&drafter, info.drafter);
                               }));
        }
        CHECK(registry.add(PluginKind::Router, "bias",
                           [this](const PluginCreateInfo& info, std::string&) -> std::unique_ptr<IPlugin> {
                               router_arg = std::string(info.arg);
                               return std::make_unique<FakeRouter>(&router, LayerSet::all(), std::string(info.arg));
                           }));
        CHECK(registry.add(PluginKind::LoopedAdapter, "looped",
                           [this](const PluginCreateInfo&, std::string& why) -> std::unique_ptr<IPlugin> {
                               if (fail_looped) {
                                   why = "out of device memory";
                                   return nullptr;
                               }
                               return std::make_unique<FakeLooped>(&looped);
                           }));
    }
};

void test_plugin_host(const TempDir& dir) {
    const ModelGeometry model = base_model();
    const std::vector<float> calm3 = ramp(1.0f, 0.5f), calm7 = ramp(-1.0f, 0.25f);
    const std::vector<float> formal3 = ramp(0.5f, -0.125f), formal9 = ramp(2.0f, 1.0f);

    const std::string predictor_path = dir.write("expertnet.gguf", predictor_gguf().build());
    const std::string calm_path = dir.write("calm.gguf", cvec_gguf({{3, calm3}, {7, calm7}}).build());
    const std::string formal_path = dir.write("formal.gguf", cvec_gguf({{9, formal9}, {3, formal3}}).build());
    const std::string looped_path = dir.write("looped.gguf", looped_gguf().build());
    const std::string drafter_path = dir.write("drafter.gguf", drafter_gguf().build());

    for (bool paired : {false, true}) {
        Gguf g(3);
        g.str("general.architecture", "tundra.controlvector.add").str("tundra.cvec.mode", "add");
        g.f32("tundra.cvec.scale", 2.0f).tensor("direction_bf16.1", {8}, kTensorBF16, Image(16, 0x3f));
        if (paired) g.f32_tensor("direction.1", {8}, calm3);
        const auto path = dir.write(paired ? "paired.gguf" : "alias.gguf", g.build());
        ModuleManifest manifest;
        ControlVector loaded;
        CHECK(inspect_gguf_file(path, manifest).ok());
        CHECK(check_module_compatibility(manifest, ModuleKind::ControlVector, model).ok());
        CHECK(load_control_vector(path, manifest, loaded, nullptr));
        CHECK(loaded.layers.size() == 1 && loaded.layers[0] == 1);
        CHECK(loaded.rows.size() == 8 && loaded.rows[0] == (paired ? calm3[0] : 0.74609375f));
    }

    ModuleRequests everything;
    everything.expert_predictor_path = predictor_path;
    ControlVectorRequest calm_request;
    CHECK(parse_control_vector_spec(calm_path + ":0.5", calm_request, nullptr));
    ControlVectorRequest formal_request;
    CHECK(parse_control_vector_spec(formal_path + ":-2", formal_request, nullptr));
    everything.control_vectors = {calm_request, formal_request};
    everything.drafter = DrafterKind::DFlash2;
    everything.drafter_path = drafter_path;
    everything.router_plugin_spec = "bias:alpha=0.1";
    everything.looped_adapter_path = looped_path;
    CHECK(!everything.empty() && ModuleRequests{}.empty());

    // The whole command line, end to end.
    {
        PluginRegistry registry;
        Backends backends;
        backends.register_into(registry);
        std::string error;
        int context = 0;
        const int devices[2] = {0, 1};
        {
            PluginHost host(registry);
            CHECK(host.hooks().empty() && host.plugin_count() == 0);

            // plan() reads headers and checks them. No plugin exists yet.
            CHECK_MSG(host.plan(everything, model, &error), error);
            CHECK(backends.created() == 0 && host.plugin_count() == 0 && host.hooks().empty());
            CHECK(host.planned().size() == 6);  // predictor, two control vectors, drafter, router, adapter
            CHECK(host.planned()[0].flag == "--expert-predictor" && host.planned()[0].impl == "expertnet");
            CHECK(host.planned()[0].has_manifest && host.planned()[0].manifest.predictor_lookahead == 2);
            CHECK(host.planned()[4].impl == "bias" && host.planned()[4].arg == "alpha=0.1" && !host.planned()[4].has_manifest);
            CHECK(host.control_bank().size() == 2);

            CHECK_MSG(host.instantiate(devices, 2, &context, &error), error);
            // Two --cvec files, one plugin.
            CHECK(host.plugin_count() == 5 && backends.created() == 5 && backends.control.created == 1);
            CHECK(backends.control_bank_seen == 2 && backends.router_arg == "alpha=0.1");
            CHECK(backends.predictor_path == predictor_path && backends.predictor_devices == 2 && backends.context_seen == &context);
            HookChain& hooks = host.hooks();
            CHECK(hooks.active_hooks_mask() == 31u && hooks.control_vector_count() == 1);
            CHECK(hooks.predictor() != nullptr && hooks.predictor()->lookahead() == 2);
            CHECK(hooks.drafter() != nullptr && hooks.drafter()->traits().kind == DrafterKind::DFlash2);
            CHECK(!host.instantiate(devices, 2, &context, &error) && contains(error, "already"));

            // Multi-vector steering through the chain, on a host residual stream of two tokens.
            std::vector<float> stream(16);
            const auto reset_stream = [&] {
                for (std::size_t i = 0; i < stream.size(); ++i) stream[i] = static_cast<float>(i) * 0.5f - 3.0f;
            };
            const auto expect = [&](int layer, const std::vector<std::pair<float, std::vector<float>>>& terms) {
                reset_stream();
                const std::vector<float> original = stream;
                hooks.layer_residual(layer, stream.data(), 2, 8, kHiddenF32, nullptr);
                const std::vector<float> delta = terms.empty() ? std::vector<float>(8, 0.0f) : folded(terms);
                bool same = true;
                for (std::size_t i = 0; i < 16; ++i) same = same && stream[i] == original[i] + delta[i % 8];
                CHECK_MSG(same, "layer " + std::to_string(layer));
            };
            CHECK(hooks.steers_layer(3) && hooks.steers_layer(7) && hooks.steers_layer(9) && !hooks.steers_layer(4));
            expect(3, {{0.5f, calm3}, {-2.0f, formal3}});  // both files meet on layer 3
            expect(7, {{0.5f, calm7}});
            expect(9, {{-2.0f, formal9}});
            expect(4, {});
            expect(0, {});

            // A scale changed while serving reaches the next token.
            CHECK(host.control_bank().set_scale(1, 0.0f, &error));
            hooks.refresh_layers();
            CHECK(!hooks.steers_layer(9));
            expect(3, {{0.5f, calm3}});
            expect(9, {});

            host.reset(128);
            auto* predictor = dynamic_cast<FakePredictor*>(hooks.predictor());
            CHECK(predictor != nullptr && predictor->last_reset == 128);

            host.unload();
            CHECK(host.hooks().empty() && host.plugin_count() == 0 && backends.alive() == 0);
            // The plan survives an unload and can be loaded again.
            CHECK_MSG(host.instantiate(devices, 2, &context, &error), error);
            CHECK(host.plugin_count() == 5 && host.hooks().active_hooks_mask() == 31u);
        }
        CHECK(backends.alive() == 0);  // the host destroys what it created
    }

    // No modules requested: nothing is planned, the chain stays empty.
    {
        PluginRegistry registry;
        PluginHost host(registry);
        std::string error;
        CHECK(host.load(ModuleRequests{}, model, nullptr, 0, nullptr, &error));
        CHECK(host.hooks().empty() && host.planned().empty() && host.plugin_count() == 0);
        ModelGeometry unknown;  // even an unknown model is fine when nothing is attached
        CHECK(host.load(ModuleRequests{}, unknown, nullptr, 0, nullptr, &error));
        ModuleRequests one;
        one.looped_adapter_path = looped_path;
        CHECK(!host.plan(one, unknown, &error) && contains(error, "shape"));
    }

    // Refusals happen in plan(), before any factory runs.
    {
        PluginRegistry registry;
        Backends backends;
        backends.register_into(registry);
        PluginHost host(registry);
        std::string error;

        const auto refused = [&](const ModuleRequests& requests, const ModelGeometry& geometry, std::string_view needle) {
            error.clear();
            const bool ok = host.load(requests, geometry, nullptr, 0, nullptr, &error);
            CHECK_MSG(!ok && contains(error, needle), error);
            CHECK(backends.created() == 0 && host.hooks().empty() && host.planned().empty() && host.control_bank().empty());
        };

        ModelGeometry taller = model;
        taller.layer_count = 48;
        ModuleRequests predictor_only;
        predictor_only.expert_predictor_path = predictor_path;
        refused(predictor_only, taller, "--expert-predictor");
        refused(predictor_only, taller, "48");

        ModelGeometry dense = model;
        dense.expert_count = 0;
        refused(predictor_only, dense, "no experts");

        ModuleRequests wrong_file;
        wrong_file.expert_predictor_path = calm_path;  // a control vector behind the predictor flag
        refused(wrong_file, model, "--expert-predictor");

        ModuleRequests missing;
        missing.expert_predictor_path = dir.path() + "/nowhere.gguf";
        refused(missing, model, "nowhere.gguf");

        Image cut = predictor_gguf().build();
        cut.resize(cut.size() / 2);
        ModuleRequests truncated;
        truncated.expert_predictor_path = dir.write("cut-predictor.gguf", cut);
        refused(truncated, model, "cut-predictor.gguf");

        ModuleRequests garbage;
        garbage.looped_adapter_path = dir.write("garbage.gguf", Image(4096, 0x5a));
        refused(garbage, model, "not a GGUF file");

        // The second control vector is bad: the first one must not stay behind.
        ModelGeometry wide = model;
        wide.hidden_dim = 16;
        ModuleRequests two;
        two.control_vectors = {calm_request, formal_request};
        refused(two, wide, "--cvec");
        ModuleRequests second_bad;
        ControlVectorRequest narrow;
        narrow.path = dir.write("narrow.gguf", cvec_gguf({{3, ramp(0, 1, 4)}}).build());
        second_bad.control_vectors = {calm_request, narrow};
        refused(second_bad, model, "narrow.gguf");
        ModuleRequests bad_range;
        ControlVectorRequest nowhere = calm_request;
        nowhere.layer_begin = 20;
        nowhere.layer_end = 30;
        bad_range.control_vectors = {nowhere};
        refused(bad_range, model, "20..30");
        ModuleRequests poisoned;
        std::vector<float> nan_row = ramp(1, 1);
        nan_row[2] = std::numeric_limits<float>::quiet_NaN();
        ControlVectorRequest nan_request;
        nan_request.path = dir.write("nan.gguf", cvec_gguf({{3, nan_row}}).build());
        poisoned.control_vectors = {nan_request};
        refused(poisoned, model, "finite");

        ModuleRequests router;
        router.router_plugin_spec = "telepathy:x";
        refused(router, model, "telepathy");
        refused(router, model, "bias");  // the message lists what exists
        router.router_plugin_spec = "bias";
        refused(router, dense, "MoE");
        router.router_plugin_spec = "bad name";
        refused(router, model, "--router-plugin");

        // A drafter file of another kind than the session asked for.
        ModuleRequests drafter;
        drafter.drafter = DrafterKind::DFly;
        drafter.drafter_path = drafter_path;
        refused(drafter, model, "dflash2");
        ModelGeometry other_vocab = model;
        other_vocab.vocab_size = 2000;
        drafter.drafter = DrafterKind::DFlash2;
        refused(drafter, other_vocab, "2000");
    }

    // A backend that is not built in.
    {
        PluginRegistry registry;
        Backends backends;
        backends.register_into(registry, /*with_predictor=*/false, /*with_drafter=*/false);
        PluginHost host(registry);
        std::string error;
        ModuleRequests predictor_only;
        predictor_only.expert_predictor_path = predictor_path;
        CHECK(!host.plan(predictor_only, model, &error) && contains(error, "expertnet") && contains(error, "none"));

        // A drafter without a file and without a plugin backend is left to the adapter.
        ModuleRequests native;
        native.drafter = DrafterKind::MTP;
        CHECK_MSG(host.load(native, model, nullptr, 0, nullptr, &error), error);
        CHECK(host.hooks().empty() && host.notes().size() == 1 && contains(host.notes()[0], "mtp"));
        // With a file it needs a backend.
        native.drafter = DrafterKind::DFlash2;
        native.drafter_path = drafter_path;
        CHECK(!host.plan(native, model, &error) && contains(error, "dflash2"));
        // --specdec off with a drafter file on the command line: the file is not loaded.
        ModuleRequests off;
        off.drafter_path = drafter_path;
        off.router_plugin_spec = "bias";
        CHECK_MSG(host.load(off, model, nullptr, 0, nullptr, &error), error);
        CHECK(host.hooks().active_hooks_mask() == kHookRouter && host.notes().size() == 1);
    }

    // A factory that fails half way: everything created so far is released.
    {
        PluginRegistry registry;
        Backends backends;
        backends.fail_looped = true;
        backends.register_into(registry);
        PluginHost host(registry);
        std::string error;
        CHECK(host.plan(everything, model, &error));
        CHECK(!host.instantiate(nullptr, 0, nullptr, &error));
        CHECK_MSG(contains(error, "--looped-adapter") && contains(error, "out of device memory"), error);
        CHECK(backends.created() == 4 && backends.alive() == 0 && host.hooks().empty() && host.plugin_count() == 0);
        // The fault is fixed (memory was freed): the same plan loads.
        backends.fail_looped = false;
        CHECK_MSG(host.instantiate(nullptr, 0, nullptr, &error), error);
        CHECK(host.hooks().active_hooks_mask() == 31u && backends.alive() == 5);
    }

    // A control vector file that changed on disk after it was inspected.
    {
        const Image image = cvec_gguf({{3, calm3}, {7, calm7}}).build();
        const std::string path = dir.write("shrinking.gguf", image);
        ModuleManifest manifest;
        CHECK(inspect_gguf_file(path, manifest).ok());
        ControlVector vector;
        std::string error;
        CHECK_MSG(load_control_vector(path, manifest, vector, &error), error);
        CHECK(vector.hidden_dim == 8 && vector.mode == ControlMode::Add && vector.name == "shrinking.gguf");
        CHECK((vector.layers == std::vector<std::int32_t>{3, 7}) && vector.rows.size() == 16);
        CHECK(row_equals(vector.rows.data(), calm3) && row_equals(vector.rows.data() + 8, calm7));
        Image shorter(image.begin(), image.end() - 8);
        dir.write("shrinking.gguf", shorter);
        CHECK(!load_control_vector(path, manifest, vector, &error) && contains(error, "past the end"));
        CHECK(!load_control_vector(dir.path() + "/gone.gguf", manifest, vector, &error));

        // Two rows per layer in one tensor, ablation mode.
        Gguf g;
        g.str("general.architecture", "controlvector").str("tundra.cvec.mode", "ablate");
        std::vector<float> two_rows = calm3;
        two_rows.insert(two_rows.end(), calm7.begin(), calm7.end());
        g.f32_tensor("direction.5", {8, 2}, two_rows);
        const std::string ablate_path = dir.write("ablate.gguf", g.build());
        CHECK(inspect_gguf_file(ablate_path, manifest).ok());
        CHECK_MSG(load_control_vector(ablate_path, manifest, vector, &error), error);
        CHECK(vector.mode == ControlMode::Ablate && (vector.layers == std::vector<std::int32_t>{5, 5}));
        CHECK(row_equals(vector.rows.data() + 8, calm7));
        Gguf rank3;
        rank3.str("general.architecture", "controlvector").str("controlvector.layers", "1:2");
        rank3.f32_tensor("direction.0", {8, 3}, ramp(1, 1, 24));
        rank3.f32_tensor("direction.1", {8, 3}, ramp(2, 1, 24));
        const auto rank_path = dir.write("rank3.gguf", rank3.build());
        CHECK(inspect_gguf_file(rank_path, manifest).ok() && manifest.cvec_mode == "ablate");
        CHECK_MSG(load_control_vector(rank_path, manifest, vector, &error), error);
        CHECK((vector.layers == std::vector<std::int32_t>{1,1,1}) && vector.rows[0] == 2);
        CHECK_MSG(load_control_vector_range(rank_path, manifest, 0, 0, vector, &error), error);
        CHECK((vector.layers == std::vector<std::int32_t>{0,0,0}) && vector.rows[0] == 1);
        Gguf packed;
        packed.str("general.architecture", "controlvector").str("tundra.cvec.mode", "project");
        auto rows = ramp(1, 1, 32);
        std::fill_n(rows.begin(), 16, 0.f);
        packed.f32_tensor("directions", {8,2,2}, rows);
        const auto packed_path = dir.write("visits.gguf", packed.build());
        CHECK(inspect_gguf_file(packed_path, manifest).ok() && manifest.cvec_mode == "ablate");
        CHECK_MSG(load_control_vector(packed_path, manifest, vector, &error), error);
        CHECK((vector.layers == std::vector<std::int32_t>{1,1}) && vector.rows.front()==17);
        Gguf bad_span;
        bad_span.str("general.architecture", "controlvector").str("controlvector.layers", "2:1");
        CHECK(!inspect(bad_span.build(),manifest).ok());
        ModuleManifest hollow;
        CHECK(!load_control_vector(ablate_path, hollow, vector, &error));
    }
}

#ifdef TUNDRA_TEST_HAS_CORE
void test_core_bridge() {
    namespace core = tundra::core;
    static_assert(resolve_drafter(core::SpecDecKind::Off, core::SpecDecKind::DFlash2) == DrafterKind::None);
    static_assert(resolve_drafter(core::SpecDecKind::Auto, core::SpecDecKind::DFlash2) == DrafterKind::DFlash2);
    static_assert(resolve_drafter(core::SpecDecKind::Auto, core::SpecDecKind::Off) == DrafterKind::None);
    static_assert(resolve_drafter(core::SpecDecKind::Auto, core::SpecDecKind::Auto) == DrafterKind::None);
    static_assert(resolve_drafter(core::SpecDecKind::MTP, core::SpecDecKind::DFlash2) == DrafterKind::MTP);
    static_assert(resolve_drafter(core::SpecDecKind::DFly, core::SpecDecKind::Off) == DrafterKind::DFly);
    static_assert(resolve_drafter(core::SpecDecKind::DSpark, core::SpecDecKind::Off) == DrafterKind::DSpark);

    core::ExecutionConfig config;
    CHECK(requests_from(config, core::SpecDecKind::Off).empty());  // the defaults ask for no module
    config.expert_predictor_path = "expertnet.gguf";
    core::ControlVecSpec calm;
    calm.path = "calm.gguf";
    calm.scale = 0.5f;
    calm.layer_begin = 4;
    calm.layer_end = 20;
    config.control_vectors.push_back(calm);
    config.control_vectors.push_back(core::ControlVecSpec{"formal.gguf", -2.0f, 0, -1});
    config.drafter_path = "drafter.gguf";
    config.router_plugin_spec = "bias:alpha=0.1";
    config.looped_adapter_path = "looped.gguf";
    const ModuleRequests requests = requests_from(config, core::SpecDecKind::DFlash2);
    CHECK(requests.expert_predictor_path == "expertnet.gguf" && requests.control_vectors.size() == 2);
    CHECK(requests.control_vectors[0].path == "calm.gguf" && requests.control_vectors[0].scale == 0.5f);
    CHECK(requests.control_vectors[0].layer_begin == 4 && requests.control_vectors[0].layer_end == 20);
    CHECK(requests.control_vectors[1].scale == -2.0f && requests.control_vectors[1].layer_end == -1);
    CHECK(requests.drafter == DrafterKind::DFlash2 && requests.drafter_path == "drafter.gguf");
    CHECK(requests.router_plugin_spec == "bias:alpha=0.1" && requests.looped_adapter_path == "looped.gguf");
    config.specdec_kind = core::SpecDecKind::Off;
    CHECK(requests_from(config, core::SpecDecKind::DFlash2).drafter == DrafterKind::None);

    // The chain a RuntimeContext carries is this library's HookChain.
    HookChain chain;
    core::RuntimeContext context;
    context.hooks = &chain;
    CHECK(HookChain::mask_of(context.hooks) == 0);
}
#endif

}  // namespace

int main() {
    const TempDir dir;
    test_manifest_valid();
    test_manifest_file(dir);
    test_manifest_malformed();
    test_manifest_truncation_sweep();
    test_manifest_mutation_fuzz();
    test_compatibility();
    test_spec_parsing();
    test_layer_set();
    test_control_bank();
    test_registry();
    test_hook_chain_attach();
    test_hook_chain_dispatch();
    test_hook_chain_zero_overhead();
    test_draft_trees();
    test_plugin_host(dir);
#ifdef TUNDRA_TEST_HAS_CORE
    test_core_bridge();
    std::printf("core bridge: checked against tundra/core/execution_config.hpp\n");
#else
    std::printf("core bridge: skipped (tundra/core/execution_config.hpp is not in this tree)\n");
#endif
    if (g_failures != 0) {
        std::fprintf(stderr, "plugin_registry_test: %d of %d checks FAILED\n", g_failures, g_checks);
        return 1;
    }
    std::printf("plugin_registry_test: %d checks passed\n", g_checks);
    return 0;
}
