// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Alexey Fateev (alesha-pro)
//
// GGUF header inspection for external modules. Own reader, written against the
// public file format: little-endian scalars decoded byte by byte, every length
// checked against the bytes that remain before it is used.

#include "tundra/core/cvec_schema.hpp"
#include "tundra/plugins/gguf_module_manifest.hpp"
#include "tundra/core/lora.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tundra::plugins {

namespace {

constexpr std::uint64_t kU64Max = std::numeric_limits<std::uint64_t>::max();
constexpr std::int64_t kIntFieldMax = std::numeric_limits<std::int32_t>::max();
// Counts come from the file, so a vector is never reserved beyond this many
// entries up front; it grows as entries are actually read.
constexpr std::uint64_t kReserveCap = 4096;

// Fixed byte size of a scalar metadata type, 0 for String and Array.
constexpr std::uint64_t scalar_size(GgufValueType type) noexcept {
    switch (type) {
        case GgufValueType::UInt8:
        case GgufValueType::Int8:
        case GgufValueType::Bool: return 1;
        case GgufValueType::UInt16:
        case GgufValueType::Int16: return 2;
        case GgufValueType::UInt32:
        case GgufValueType::Int32:
        case GgufValueType::Float32: return 4;
        case GgufValueType::UInt64:
        case GgufValueType::Int64:
        case GgufValueType::Float64: return 8;
        case GgufValueType::String:
        case GgufValueType::Array: return 0;
    }
    return 0;
}

// Block geometry of a tensor type: `elements` values are stored in `bytes`
// bytes. False for a type this table does not know; its extent is then not
// checked, only its start.
bool tensor_block(std::uint32_t type, std::uint64_t& elements, std::uint64_t& bytes) noexcept {
    struct Row {
        std::uint32_t type;
        std::uint16_t elements;
        std::uint16_t bytes;
    };
    static constexpr Row kRows[] = {
        {0, 1, 4},      // F32
        {1, 1, 2},      // F16
        {2, 32, 18},    // Q4_0
        {3, 32, 20},    // Q4_1
        {6, 32, 22},    // Q5_0
        {7, 32, 24},    // Q5_1
        {8, 32, 34},    // Q8_0
        {9, 32, 36},    // Q8_1
        {10, 256, 84},  // Q2_K
        {11, 256, 110}, // Q3_K
        {12, 256, 144}, // Q4_K
        {13, 256, 176}, // Q5_K
        {14, 256, 210}, // Q6_K
        {15, 256, 292}, // Q8_K
        {16, 256, 66},  // IQ2_XXS
        {17, 256, 74},  // IQ2_XS
        {18, 256, 98},  // IQ3_XXS
        {19, 256, 50},  // IQ1_S
        {20, 32, 18},   // IQ4_NL
        {21, 256, 110}, // IQ3_S
        {22, 256, 82},  // IQ2_S
        {23, 256, 136}, // IQ4_XS
        {24, 1, 1},     // I8
        {25, 1, 2},     // I16
        {26, 1, 4},     // I32
        {27, 1, 8},     // I64
        {28, 1, 8},     // F64
        {29, 256, 56},  // IQ1_M
        {30, 1, 2},     // BF16
    };
    for (const Row& row : kRows) {
        if (row.type == type) {
            elements = row.elements;
            bytes = row.bytes;
            return true;
        }
    }
    return false;
}

// A forward-only byte source with a known total size.
class Source {
public:
    virtual ~Source() = default;
    // Copy exactly `count` bytes. The caller checked `count <= remaining()`.
    virtual bool read(void* dst, std::size_t count) = 0;
    // Advance by `count` bytes. The caller checked `count <= remaining()`.
    virtual bool skip(std::uint64_t count) = 0;

    [[nodiscard]] std::uint64_t position() const noexcept { return position_; }
    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }
    [[nodiscard]] std::uint64_t remaining() const noexcept { return size_ - position_; }

protected:
    std::uint64_t position_ = 0;
    std::uint64_t size_ = 0;
};

class MemorySource final : public Source {
public:
    MemorySource(const void* data, std::size_t size) : data_(static_cast<const unsigned char*>(data)) {
        size_ = size;
    }
    bool read(void* dst, std::size_t count) override {
        if (count > remaining()) return false;
        if (count != 0) std::memcpy(dst, data_ + position_, count);
        position_ += count;
        return true;
    }
    bool skip(std::uint64_t count) override {
        if (count > remaining()) return false;
        position_ += count;
        return true;
    }

private:
    const unsigned char* data_;
};

class FileSource final : public Source {
public:
    FileSource(std::ifstream& stream, std::uint64_t size) : stream_(stream), buffer_(kBufferBytes) { size_ = size; }

    bool read(void* dst, std::size_t count) override {
        if (count > remaining()) return false;
        auto* out = static_cast<unsigned char*>(dst);
        while (count != 0) {
            if (cursor_ == filled_ && !refill()) return false;
            const std::size_t take = std::min(count, filled_ - cursor_);
            std::memcpy(out, buffer_.data() + cursor_, take);
            cursor_ += take;
            position_ += take;
            out += take;
            count -= take;
        }
        return true;
    }

    bool skip(std::uint64_t count) override {
        if (count > remaining()) return false;
        const std::uint64_t buffered = filled_ - cursor_;
        if (count <= buffered) {
            cursor_ += static_cast<std::size_t>(count);
            position_ += count;
            return true;
        }
        position_ += count;
        cursor_ = filled_ = 0;
        stream_.clear();
        stream_.seekg(static_cast<std::streamoff>(position_), std::ios::beg);
        return static_cast<bool>(stream_);
    }

private:
    static constexpr std::size_t kBufferBytes = 256u << 10;

    bool refill() {
        const std::uint64_t want = std::min<std::uint64_t>(kBufferBytes, remaining());
        if (want == 0) return false;
        stream_.read(reinterpret_cast<char*>(buffer_.data()), static_cast<std::streamsize>(want));
        // A short read means the file shrank after it was sized.
        if (static_cast<std::uint64_t>(stream_.gcount()) != want) return false;
        cursor_ = 0;
        filled_ = static_cast<std::size_t>(want);
        return true;
    }

    std::ifstream& stream_;
    std::vector<unsigned char> buffer_;
    std::size_t cursor_ = 0;
    std::size_t filled_ = 0;
};

bool mul_overflows(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a != 0 && b > kU64Max / a) return true;
    out = a * b;
    return false;
}

bool printable_key(const std::string& text) noexcept {
    return std::all_of(text.begin(), text.end(), [](char c) {
        const auto u = static_cast<unsigned char>(c);
        return u >= 0x20 && u != 0x7f;
    });
}

class Parser {
public:
    Parser(Source& source, const ManifestLimits& limits, ModuleManifest& out)
        : source_(source), limits_(limits), out_(out) {}

    ManifestResult run() {
        if (parse()) return {};
        return std::move(result_);
    }

private:
    bool fail(ManifestError code, const std::string& what) {
        result_.code = code;
        result_.message = what + " (byte " + std::to_string(source_.position()) + " of " +
                          std::to_string(source_.size()) + ")";
        return false;
    }

    // Reserve `count` header bytes: they must exist and fit the header budget.
    bool need(std::uint64_t count, const char* what) {
        if (count > source_.remaining())
            return fail(ManifestError::Truncated, std::string("file ends inside ") + what);
        if (count > limits_.max_header_bytes || source_.position() > limits_.max_header_bytes - count)
            return fail(ManifestError::LimitExceeded, std::string("header exceeds the size limit at ") + what);
        return true;
    }

    bool read_bytes(void* dst, std::size_t count, const char* what) {
        if (!need(count, what)) return false;
        if (!source_.read(dst, count)) return fail(ManifestError::Truncated, std::string("cannot read ") + what);
        return true;
    }

    bool skip_bytes(std::uint64_t count, const char* what) {
        if (!need(count, what)) return false;
        if (!source_.skip(count)) return fail(ManifestError::Truncated, std::string("cannot skip ") + what);
        return true;
    }

    template <class T>
    bool read_le(T& value, const char* what) {
        unsigned char raw[sizeof(T)];
        if (!read_bytes(raw, sizeof(T), what)) return false;
        std::uint64_t bits = 0;
        for (std::size_t i = 0; i < sizeof(T); ++i) bits |= static_cast<std::uint64_t>(raw[i]) << (8 * i);
        value = static_cast<T>(bits);
        return true;
    }

    // A length-prefixed string that must be kept whole and is at most `max_bytes`.
    bool read_name(std::string& text, std::uint64_t max_bytes, const char* what) {
        std::uint64_t length = 0;
        if (!read_le(length, what)) return false;
        if (length == 0) return fail(ManifestError::Malformed, std::string("empty ") + what);
        if (length > source_.remaining())
            return fail(ManifestError::Truncated, std::string("file ends inside ") + what);
        if (length > max_bytes) return fail(ManifestError::LimitExceeded, std::string(what) + " is too long");
        text.resize(static_cast<std::size_t>(length));
        if (!read_bytes(text.data(), text.size(), what)) return false;
        if (!printable_key(text))
            return fail(ManifestError::Malformed, std::string(what) + " holds control characters");
        return true;
    }

    bool read_scalar(ManifestValue& value) {
        switch (value.type) {
            case GgufValueType::UInt8: { std::uint8_t v = 0; if (!read_le(v, "a uint8 value")) return false; value.u64 = v; break; }
            case GgufValueType::Int8: { std::uint8_t v = 0; if (!read_le(v, "an int8 value")) return false; value.i64 = static_cast<std::int8_t>(v); break; }
            case GgufValueType::UInt16: { std::uint16_t v = 0; if (!read_le(v, "a uint16 value")) return false; value.u64 = v; break; }
            case GgufValueType::Int16: { std::uint16_t v = 0; if (!read_le(v, "an int16 value")) return false; value.i64 = static_cast<std::int16_t>(v); break; }
            case GgufValueType::UInt32: { std::uint32_t v = 0; if (!read_le(v, "a uint32 value")) return false; value.u64 = v; break; }
            case GgufValueType::Int32: { std::uint32_t v = 0; if (!read_le(v, "an int32 value")) return false; value.i64 = static_cast<std::int32_t>(v); break; }
            case GgufValueType::UInt64: { std::uint64_t v = 0; if (!read_le(v, "a uint64 value")) return false; value.u64 = v; break; }
            case GgufValueType::Int64: { std::uint64_t v = 0; if (!read_le(v, "an int64 value")) return false; value.i64 = static_cast<std::int64_t>(v); break; }
            case GgufValueType::Float32: {
                std::uint32_t bits = 0;
                if (!read_le(bits, "a float32 value")) return false;
                float f = 0.0f;
                std::memcpy(&f, &bits, sizeof(f));
                value.f64 = static_cast<double>(f);
                break;
            }
            case GgufValueType::Float64: {
                std::uint64_t bits = 0;
                if (!read_le(bits, "a float64 value")) return false;
                std::memcpy(&value.f64, &bits, sizeof(value.f64));
                break;
            }
            case GgufValueType::Bool: {
                std::uint8_t v = 0;
                if (!read_le(v, "a bool value")) return false;
                if (v > 1) return fail(ManifestError::Malformed, "bool value of key '" + value.key + "' is not 0 or 1");
                value.u64 = v;
                break;
            }
            case GgufValueType::String:
            case GgufValueType::Array: return fail(ManifestError::Malformed, "internal: not a scalar");
        }
        return true;
    }

    bool read_string_value(ManifestValue& value) {
        std::uint64_t length = 0;
        if (!read_le(length, "a string length")) return false;
        if (length > source_.remaining())
            return fail(ManifestError::Truncated, "file ends inside the string value of key '" + value.key + "'");
        if (length > limits_.max_string_bytes) {
            value.str_skipped = true;
            return skip_bytes(length, "a string value");
        }
        value.str.resize(static_cast<std::size_t>(length));
        return length == 0 || read_bytes(value.str.data(), value.str.size(), "a string value");
    }

    bool read_array_value(ManifestValue& value) {
        std::uint32_t element_type = 0;
        if (!read_le(element_type, "an array element type")) return false;
        if (element_type > static_cast<std::uint32_t>(GgufValueType::Float64))
            return fail(ManifestError::Malformed, "unknown array element type " + std::to_string(element_type) +
                                                      " in key '" + value.key + "'");
        value.array_type = static_cast<GgufValueType>(element_type);
        if (value.array_type == GgufValueType::Array)
            return fail(ManifestError::Malformed, "nested array in key '" + value.key + "' is not supported");
        if (!read_le(value.array_count, "an array length")) return false;

        if (value.array_type == GgufValueType::String) {
            // Every string costs at least its 8-byte length.
            if (value.array_count > source_.remaining() / 8)
                return fail(ManifestError::Truncated, "array of key '" + value.key + "' is longer than the file");
            for (std::uint64_t i = 0; i < value.array_count; ++i) {
                std::uint64_t length = 0;
                if (!read_le(length, "an array string length")) return false;
                if (!skip_bytes(length, "an array string")) return false;
            }
            return true;
        }
        std::uint64_t bytes = 0;
        if (mul_overflows(value.array_count, scalar_size(value.array_type), bytes) || bytes > source_.remaining())
            return fail(ManifestError::Truncated, "array of key '" + value.key + "' is longer than the file");
        return skip_bytes(bytes, "an array value");
    }

    bool parse_header() {
        if (source_.size() < 24)
            return fail(ManifestError::Truncated, "file is too small to be a GGUF file");
        unsigned char magic[4] = {};
        if (!read_bytes(magic, sizeof(magic), "the magic")) return false;
        if (std::memcmp(magic, "GGUF", 4) != 0) return fail(ManifestError::BadMagic, "not a GGUF file");

        std::uint32_t version = 0;
        if (!read_le(version, "the version")) return false;
        if (version != 2 && version != 3) {
            const std::uint32_t swapped = ((version & 0xffu) << 24) | ((version & 0xff00u) << 8) |
                                          ((version >> 8) & 0xff00u) | (version >> 24);
            if (swapped >= 1 && swapped <= 3)
                return fail(ManifestError::BigEndian, "big-endian GGUF files are not supported");
            return fail(ManifestError::UnsupportedVersion,
                        "GGUF version " + std::to_string(version) + " is not supported (need 2 or 3)");
        }
        out_.gguf_version = version;

        if (!read_le(out_.tensor_count, "the tensor count")) return false;
        if (!read_le(out_.kv_count, "the metadata count")) return false;
        if (out_.kv_count > limits_.max_kv_count)
            return fail(ManifestError::LimitExceeded, "too many metadata entries: " + std::to_string(out_.kv_count));
        if (out_.tensor_count > limits_.max_tensor_count)
            return fail(ManifestError::LimitExceeded, "too many tensors: " + std::to_string(out_.tensor_count));
        // The smallest metadata entry is 14 bytes, the smallest tensor record 25.
        const std::uint64_t left = source_.remaining();
        if (out_.kv_count > left / 14 || out_.tensor_count > (left - 14 * out_.kv_count) / 25)
            return fail(ManifestError::Truncated, "the header declares more entries than the file can hold");
        return true;
    }

    bool parse_metadata() {
        std::unordered_set<std::string> seen;
        out_.values.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(out_.kv_count, kReserveCap)));
        for (std::uint64_t i = 0; i < out_.kv_count; ++i) {
            ManifestValue value;
            if (!read_name(value.key, limits_.max_key_bytes, "a metadata key")) return false;
            if (!seen.insert(value.key).second)
                return fail(ManifestError::Malformed, "duplicate metadata key '" + value.key + "'");
            std::uint32_t type = 0;
            if (!read_le(type, "a value type")) return false;
            if (type > static_cast<std::uint32_t>(GgufValueType::Float64))
                return fail(ManifestError::Malformed,
                            "unknown value type " + std::to_string(type) + " for key '" + value.key + "'");
            value.type = static_cast<GgufValueType>(type);
            const bool ok = value.type == GgufValueType::String  ? read_string_value(value)
                            : value.type == GgufValueType::Array ? read_array_value(value)
                                                                 : read_scalar(value);
            if (!ok) return false;
            out_.values.push_back(std::move(value));
        }
        return true;
    }

    bool parse_tensor_table() {
        std::unordered_set<std::string> seen;
        out_.tensors.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(out_.tensor_count, kReserveCap)));
        for (std::uint64_t i = 0; i < out_.tensor_count; ++i) {
            ManifestTensor tensor;
            if (!read_name(tensor.name, limits_.max_tensor_name_bytes, "a tensor name")) return false;
            if (!seen.insert(tensor.name).second)
                return fail(ManifestError::Malformed, "duplicate tensor name '" + tensor.name + "'");
            if (!read_le(tensor.n_dims, "a tensor rank")) return false;
            if (tensor.n_dims > kManifestMaxDims)
                return fail(ManifestError::Malformed, "tensor '" + tensor.name + "' has " +
                                                          std::to_string(tensor.n_dims) + " dimensions (at most 4)");
            std::uint64_t elements = 1;
            for (std::uint32_t d = 0; d < tensor.n_dims; ++d) {
                if (!read_le(tensor.dims[d], "a tensor dimension")) return false;
                if (tensor.dims[d] == 0)
                    return fail(ManifestError::Malformed, "tensor '" + tensor.name + "' has a dimension of 0");
                if (mul_overflows(elements, tensor.dims[d], elements))
                    return fail(ManifestError::Malformed, "tensor '" + tensor.name + "' element count overflows");
            }
            if (!read_le(tensor.type, "a tensor type")) return false;
            if (!read_le(tensor.offset, "a tensor offset")) return false;

            std::uint64_t block_elements = 0;
            std::uint64_t block_bytes = 0;
            if (tensor_block(tensor.type, block_elements, block_bytes)) {
                if (tensor.dims[0] % block_elements != 0)
                    return fail(ManifestError::Malformed,
                                "tensor '" + tensor.name + "' row width is not a multiple of its block size");
                if (mul_overflows(elements / block_elements, block_bytes, tensor.byte_size))
                    return fail(ManifestError::Malformed, "tensor '" + tensor.name + "' byte size overflows");
            }
            out_.tensors.push_back(std::move(tensor));
        }
        return true;
    }

    bool place_tensors() {
        if (const ManifestValue* alignment = out_.find("general.alignment")) {
            if (alignment->type != GgufValueType::UInt32)
                return fail(ManifestError::Malformed, "general.alignment must be a uint32");
            const std::uint64_t value = alignment->u64;
            if (value == 0 || (value & (value - 1)) != 0)
                return fail(ManifestError::Malformed, "general.alignment must be a power of two");
            out_.alignment = static_cast<std::uint32_t>(value);
        }
        const std::uint64_t align = out_.alignment;
        const std::uint64_t end = source_.position();
        if (end > kU64Max - (align - 1)) return fail(ManifestError::Malformed, "tensor data offset overflows");
        out_.data_offset = (end + align - 1) / align * align;
        if (out_.tensors.empty()) return true;
        if (out_.data_offset > source_.size())
            return fail(ManifestError::Truncated, "file ends before its tensor data");

        const std::uint64_t data_bytes = source_.size() - out_.data_offset;
        for (const ManifestTensor& tensor : out_.tensors) {
            if (tensor.offset % align != 0)
                return fail(ManifestError::Malformed, "tensor '" + tensor.name + "' is not aligned");
            if (tensor.offset > data_bytes || tensor.byte_size > data_bytes - tensor.offset)
                return fail(ManifestError::Truncated, "tensor '" + tensor.name + "' lies past the end of the file");
        }
        return true;
    }

    // Our own schema keys are strict: present with a wrong type is an error.
    bool own_string(const char* key, std::string& out) {
        const ManifestValue* value = out_.find(key);
        if (value == nullptr) return true;
        if (!value->is_string()) return fail(ManifestError::Malformed, std::string(key) + " must be a short string");
        out = value->str;
        return true;
    }

    bool own_int(const char* key, std::int64_t& out) {
        const ManifestValue* value = out_.find(key);
        if (value == nullptr) return true;
        std::int64_t number = 0;
        if (!value->to_int64(number) || number < 0 || number > kIntFieldMax)
            return fail(ManifestError::Malformed, std::string(key) + " must be a non-negative 32-bit integer");
        out = number;
        return true;
    }

    // Keys of other writers are advisory: a usable integer is taken, anything
    // else is ignored.
    void foreign_int(const std::string& key, std::int64_t& out) const {
        if (out >= 0) return;
        const ManifestValue* value = out_.find(key);
        std::int64_t number = 0;
        if (value != nullptr && value->to_int64(number) && number >= 0 && number <= kIntFieldMax) out = number;
    }

    void collect_directions() {
        static constexpr std::string_view kPrefix = "direction.";
        for (const ManifestTensor& tensor : out_.tensors) {
            const std::string_view name = tensor.name;
            if (name == "directions" && tensor.n_dims == 3 && tensor.dims[2] <= 256) {
                // Packed [width, rank, visit] bank. Visits are hook indices,
                // not physical block numbers in a recurrent model.
                for (std::uint64_t i = 0; i < tensor.dims[2]; ++i)
                    out_.cvec_layers.push_back(static_cast<std::int32_t>(i));
                if (out_.hidden_dim < 0 && tensor.dims[0] <= static_cast<std::uint64_t>(kIntFieldMax))
                    out_.hidden_dim = static_cast<std::int64_t>(tensor.dims[0]);
                continue;
            }
            std::int32_t layer = 0;
            if (out_.cvec_mode == "add") {
                bool alias;
                layer = core::detail::additive_layer(name, alias);
                if (layer < 1) continue;
            } else {
                if (!name.starts_with(kPrefix)) continue;
                const auto suffix = name.substr(kPrefix.size());
                if (suffix.empty() || suffix.size() > 9 || suffix.front() == '-') continue;
                const auto end = suffix.data() + suffix.size();
                const auto r = std::from_chars(suffix.data(), end, layer);
                if (r.ec != std::errc{} || r.ptr != end) continue;
            }
            out_.cvec_layers.push_back(layer);
            if (out_.hidden_dim < 0 && tensor.dims[0] <= static_cast<std::uint64_t>(kIntFieldMax))
                out_.hidden_dim = static_cast<std::int64_t>(tensor.dims[0]);
        }
        auto& layers = out_.cvec_layers;
        std::sort(layers.begin(), layers.end());
        layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
    }

    bool derive() {
        if (const ManifestValue* v = out_.find("general.architecture"); v != nullptr && v->is_string())
            out_.architecture = v->str;
        if (const ManifestValue* v = out_.find("general.name"); v != nullptr && v->is_string()) out_.name = v->str;

        std::string kind_text;
        if (!own_string("tundra.module_kind", kind_text)) return false;
        out_.kind_tagged = out_.find("tundra.module_kind") != nullptr;
        if (out_.kind_tagged) out_.kind = module_kind_from_string(kind_text);

        if (!own_string("tundra.module_impl", out_.impl) || !own_int("tundra.module_version", out_.module_version) ||
            !own_string("tundra.base.architecture", out_.base_architecture) ||
            !own_int("tundra.base.layer_count", out_.layer_count) ||
            !own_int("tundra.base.hidden_dim", out_.hidden_dim) ||
            !own_int("tundra.base.expert_count", out_.expert_count) ||
            !own_int("tundra.base.expert_used_count", out_.expert_used_count) ||
            !own_int("tundra.base.vocab_size", out_.vocab_size) ||
            !own_int("tundra.predictor.lookahead", out_.predictor_lookahead) ||
            !own_int("tundra.predictor.top_k", out_.predictor_top_k) ||
            !own_string("tundra.cvec.mode", out_.cvec_mode) ||
            !own_int("tundra.loop.core_begin", out_.loop_core_begin) ||
            !own_int("tundra.loop.core_end", out_.loop_core_end) ||
            !own_int("tundra.loop.max_passes", out_.loop_max_passes) ||
            !own_string("tundra.drafter.kind", out_.drafter_kind) ||
            !own_int("tundra.drafter.max_nodes", out_.drafter_max_nodes) ||
            !own_int("tundra.drafter.max_depth", out_.drafter_max_depth))
            return false;

        const std::string& arch = out_.architecture;
        std::string general_type;
        if (const ManifestValue* v = out_.find("general.type"); v != nullptr && v->is_string())
            general_type = v->str;
        std::string adapter_type;
        if (const ManifestValue* v = out_.find("adapter.type"); v != nullptr && v->is_string())
            adapter_type = v->str;
        const bool is_lora_file = general_type == "adapter" && adapter_type == "lora";
        const bool is_cvec_file = arch == "controlvector" || arch == "tundra.controlvector.add";
        const bool is_model_file = !arch.empty() && out_.find(arch + ".block_count") != nullptr;

        if (!out_.kind_tagged) {
            if (is_lora_file) out_.kind = ModuleKind::LoraAdapter;
            else if (is_cvec_file) out_.kind = ModuleKind::ControlVector;
            else if (is_model_file) out_.kind = ModuleKind::BaseModel;
        }

        if (out_.kind == ModuleKind::LoraAdapter || is_lora_file) {
            if (const ManifestValue* arch_kv = out_.find("general.architecture"); arch_kv != nullptr) {
                if (!arch_kv->is_string() || arch_kv->str.empty() || !printable_key(arch_kv->str))
                    return fail(ManifestError::Malformed, "general.architecture must be a non-empty string");
            }
            if (const ManifestValue* base_arch_kv = out_.find("tundra.base.architecture"); base_arch_kv != nullptr) {
                if (!base_arch_kv->is_string() || base_arch_kv->str.empty() || !printable_key(base_arch_kv->str))
                    return fail(ManifestError::Malformed, "tundra.base.architecture must be a non-empty string");
            }
            if (out_.base_architecture.empty() && !arch.empty()) out_.base_architecture = arch;
            if (const ManifestValue* alpha = out_.find("adapter.lora.alpha"); alpha != nullptr) {
                double val = 0.0;
                std::int64_t ival = 0;
                if (alpha->type == GgufValueType::Float32 || alpha->type == GgufValueType::Float64) {
                    val = alpha->f64;
                } else if (alpha->to_int64(ival)) {
                    val = static_cast<double>(ival);
                } else {
                    return fail(ManifestError::Malformed, "adapter.lora.alpha must be a numeric scalar");
                }
                if (!std::isfinite(val) || !(val > 0.0))
                    return fail(ManifestError::Malformed, "adapter.lora.alpha must be finite and positive");
                out_.lora_alpha = val;
            }
            for (const ManifestTensor& tensor : out_.tensors) {
                if (tensor.name.size() > 7 &&
                    tensor.name.compare(tensor.name.size() - 7, 7, ".lora_a") == 0 &&
                    (tensor.n_dims == 2 || tensor.n_dims == 3) && tensor.dims[1] <= static_cast<std::uint64_t>(kIntFieldMax)) {
                    const auto r = static_cast<std::int32_t>(tensor.dims[1]);
                    if (r > out_.lora_max_rank) out_.lora_max_rank = r;
                }
            }
        }

        if (out_.kind == ModuleKind::ControlVector || is_cvec_file) {
            if (const ManifestValue* v = out_.find("controlvector.model_hint"); v != nullptr && v->is_string())
                out_.cvec_model_hint = v->str;
            const auto* layers = out_.find("controlvector.layers");
            if (layers && layers->type == GgufValueType::String) {
                const auto& s = layers->str;
                const auto sep = s.find(':');
                auto parse = [](const char* first, const char* last, int& dst) {
                    const auto r = std::from_chars(first, last, dst);
                    return r.ec == std::errc{} && r.ptr == last && dst >= 0;
                };
                if (sep == std::string::npos || !parse(s.data(), s.data()+sep, out_.cvec_begin) ||
                    !parse(s.data()+sep+1, s.data()+s.size(), out_.cvec_end) || out_.cvec_end < out_.cvec_begin)
                    return fail(ManifestError::Malformed, "controlvector.layers must be first:last");
            }
            if (out_.cvec_mode == "project" || out_.cvec_mode == "refusal") out_.cvec_mode = "ablate";
            if (arch == "tundra.controlvector.add") {
                out_.cvec_mode = "add";
            } else if (out_.cvec_mode.empty()) {
                // Qwen4 NHT uses an integer count, not a layer interval.
                const bool nht = out_.cvec_model_hint == "qwen4exp" && layers && layers->is_integer() &&
                    out_.name.find("refusal") == std::string::npos && !out_.find("maya.ablate.scope") &&
                    std::all_of(out_.tensors.begin(), out_.tensors.end(), [](const ManifestTensor& t) {
                        return (t.name.starts_with("direction.") || t.name.starts_with("direction_bf16.")) &&
                               t.n_dims == 1;
                    });
                out_.cvec_mode = is_cvec_file && !nht ? "ablate" : "add";
            }
            collect_directions();
        }

        if (out_.kind == ModuleKind::BaseModel) {
            // An ordinary model file describes itself.
            if (out_.base_architecture.empty()) out_.base_architecture = arch;
            foreign_int(arch + ".block_count", out_.layer_count);
            foreign_int(arch + ".embedding_length", out_.hidden_dim);
            foreign_int(arch + ".expert_count", out_.expert_count);
            foreign_int(arch + ".expert_used_count", out_.expert_used_count);
        }

        // The vocabulary of a file that carries a tokenizer (a base model, a
        // drafter that is a model of its own).
        if (!arch.empty()) foreign_int(arch + ".vocab_size", out_.vocab_size);
        if (out_.vocab_size < 0) {
            const ManifestValue* tokens = out_.find("tokenizer.ggml.tokens");
            if (tokens != nullptr && tokens->type == GgufValueType::Array &&
                tokens->array_count <= static_cast<std::uint64_t>(kIntFieldMax))
                out_.vocab_size = static_cast<std::int64_t>(tokens->array_count);
        }
        return true;
    }

    bool parse() { return parse_header() && parse_metadata() && parse_tensor_table() && place_tensors() && derive(); }

    Source& source_;
    const ManifestLimits& limits_;
    ModuleManifest& out_;
    ManifestResult result_;
};

int clamp_to_int(std::int64_t value) noexcept {
    return value <= 0 ? 0 : value > kIntFieldMax ? static_cast<int>(kIntFieldMax) : static_cast<int>(value);
}

std::string number(std::int64_t value) { return std::to_string(value); }

}  // namespace

// ---------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------

const char* module_kind_name(ModuleKind kind) noexcept {
    switch (kind) {
        case ModuleKind::BaseModel: return "base_model";
        case ModuleKind::ExpertPredictor: return "expert_predictor";
        case ModuleKind::ControlVector: return "control_vector";
        case ModuleKind::LoopedAdapter: return "looped_adapter";
        case ModuleKind::SpecDrafter: return "spec_drafter";
        case ModuleKind::Router: return "router";
        case ModuleKind::LoraAdapter: return "lora_adapter";
        case ModuleKind::Unknown: break;
    }
    return "unknown";
}

ModuleKind module_kind_from_string(std::string_view text) noexcept {
    for (ModuleKind kind : {ModuleKind::BaseModel, ModuleKind::ExpertPredictor, ModuleKind::ControlVector,
                            ModuleKind::LoopedAdapter, ModuleKind::SpecDrafter, ModuleKind::Router,
                            ModuleKind::LoraAdapter}) {
        if (text == module_kind_name(kind)) return kind;
    }
    return ModuleKind::Unknown;
}

const char* manifest_error_name(ManifestError code) noexcept {
    switch (code) {
        case ManifestError::None: return "ok";
        case ManifestError::OpenFailed: return "open_failed";
        case ManifestError::Truncated: return "truncated";
        case ManifestError::BadMagic: return "bad_magic";
        case ManifestError::BigEndian: return "big_endian";
        case ManifestError::UnsupportedVersion: return "unsupported_version";
        case ManifestError::LimitExceeded: return "limit_exceeded";
        case ManifestError::Malformed: return "malformed";
    }
    return "unknown";
}

const char* compat_code_name(CompatCode code) noexcept {
    switch (code) {
        case CompatCode::Ok: return "ok";
        case CompatCode::KindMismatch: return "kind_mismatch";
        case CompatCode::ArchitectureMismatch: return "architecture_mismatch";
        case CompatCode::LayerCountMismatch: return "layer_count_mismatch";
        case CompatCode::HiddenDimMismatch: return "hidden_dim_mismatch";
        case CompatCode::ExpertCountMismatch: return "expert_count_mismatch";
        case CompatCode::VocabMismatch: return "vocab_mismatch";
        case CompatCode::MissingField: return "missing_field";
        case CompatCode::InvalidField: return "invalid_field";
        case CompatCode::InvalidTensor: return "invalid_tensor";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Manifest accessors
// ---------------------------------------------------------------------------

bool ManifestValue::is_integer() const noexcept {
    switch (type) {
        case GgufValueType::UInt8:
        case GgufValueType::Int8:
        case GgufValueType::UInt16:
        case GgufValueType::Int16:
        case GgufValueType::UInt32:
        case GgufValueType::Int32:
        case GgufValueType::UInt64:
        case GgufValueType::Int64: return true;
        case GgufValueType::Float32:
        case GgufValueType::Bool:
        case GgufValueType::String:
        case GgufValueType::Array:
        case GgufValueType::Float64: break;
    }
    return false;
}

bool ManifestValue::to_int64(std::int64_t& out) const noexcept {
    switch (type) {
        case GgufValueType::UInt8:
        case GgufValueType::UInt16:
        case GgufValueType::UInt32:
        case GgufValueType::UInt64:
            if (u64 > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) return false;
            out = static_cast<std::int64_t>(u64);
            return true;
        case GgufValueType::Int8:
        case GgufValueType::Int16:
        case GgufValueType::Int32:
        case GgufValueType::Int64:
            out = i64;
            return true;
        case GgufValueType::Float32:
        case GgufValueType::Bool:
        case GgufValueType::String:
        case GgufValueType::Array:
        case GgufValueType::Float64: break;
    }
    return false;
}

const ManifestValue* ModuleManifest::find(std::string_view key) const noexcept {
    for (const ManifestValue& value : values)
        if (value.key == key) return &value;
    return nullptr;
}

const ManifestTensor* ModuleManifest::find_tensor(std::string_view tensor_name) const noexcept {
    for (const ManifestTensor& tensor : tensors)
        if (tensor.name == tensor_name) return &tensor;
    return nullptr;
}

// ---------------------------------------------------------------------------
// Inspection entry points
// ---------------------------------------------------------------------------

ManifestResult inspect_gguf_memory(const void* data, std::size_t size, ModuleManifest& out,
                                   const ManifestLimits& limits) {
    out = ModuleManifest{};
    if (data == nullptr && size != 0) return {ManifestError::OpenFailed, "null buffer"};
    out.file_size = size;
    MemorySource source(data, size);
    return Parser(source, limits, out).run();
}

ManifestResult inspect_gguf_file(const std::string& path, ModuleManifest& out, const ManifestLimits& limits) {
    out = ModuleManifest{};
    if (path.empty()) return {ManifestError::OpenFailed, "empty path"};

    const std::filesystem::path file(path);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file, ec) || ec)
        return {ManifestError::OpenFailed, "cannot open '" + path + "': not a regular file"};
    const std::uintmax_t size = std::filesystem::file_size(file, ec);
    if (ec) return {ManifestError::OpenFailed, "cannot size '" + path + "': " + ec.message()};

    std::ifstream stream(file, std::ios::binary);
    if (!stream) return {ManifestError::OpenFailed, "cannot open '" + path + "'"};

    out.file_size = static_cast<std::uint64_t>(size);
    FileSource source(stream, out.file_size);
    ManifestResult result = Parser(source, limits, out).run();
    if (!result.ok()) result.message = "'" + path + "': " + result.message;
    return result;
}

// ---------------------------------------------------------------------------
// Compatibility
// ---------------------------------------------------------------------------

ModelGeometry geometry_from_manifest(const ModuleManifest& base) {
    ModelGeometry geometry;
    geometry.architecture = base.architecture;
    geometry.layer_count = clamp_to_int(base.layer_count);
    geometry.hidden_dim = clamp_to_int(base.hidden_dim);
    geometry.expert_count = clamp_to_int(base.expert_count);
    geometry.expert_used_count = clamp_to_int(base.expert_used_count);
    geometry.vocab_size = clamp_to_int(base.vocab_size);
    if (const auto* width = base.find(base.architecture + ".expert_feed_forward_length")) {
        std::int64_t value = 0;
        if (width->to_int64(value)) geometry.expert_ff = clamp_to_int(value);
    }
    if (const auto* latent = base.find(base.architecture + ".expert_latent_dim")) {
        std::int64_t value = 0;
        if (latent->to_int64(value)) geometry.expert_latent_dim = clamp_to_int(value);
    }
    return geometry;
}

namespace {

class Checker {
public:
    Checker(const ModuleManifest& module, ModuleKind expected, const ModelGeometry& base)
        : module_(module), expected_(expected), base_(base), label_(module_kind_name(expected)) {
        std::replace(label_.begin(), label_.end(), '_', ' ');
    }

    CompatReport run() {
        if (check_kind() && check_architecture()) check_shape();
        return std::move(report_);
    }

private:
    bool fail(CompatCode code, std::string message) {
        report_.code = code;
        report_.message = std::move(message);
        return false;
    }

    void note(std::string text) { report_.notes.push_back(std::move(text)); }

    bool check_kind() {
        if (expected_ == ModuleKind::Unknown || expected_ == ModuleKind::BaseModel)
            return fail(CompatCode::KindMismatch, "a module must be checked as a concrete module kind");
        if (module_.kind == expected_) return true;
        // An ordinary model file is a valid external drafter.
        if (expected_ == ModuleKind::SpecDrafter && module_.kind == ModuleKind::BaseModel) return true;
        if (!module_.kind_tagged) {
            const char* what = module_.kind == ModuleKind::BaseModel     ? "is a model file"
                               : module_.kind == ModuleKind::LoraAdapter ? "is a LoRA adapter"
                                                                         : "has no tundra.module_kind tag";
            return fail(CompatCode::KindMismatch,
                        "the file " + std::string(what) + ", not a " + label_ + " module");
        }
        return fail(CompatCode::KindMismatch, "the file is tagged as a " + std::string(module_kind_name(module_.kind)) +
                                                  " module, expected " + module_kind_name(expected_));
    }

    static bool is_container_module_arch(std::string_view arch) noexcept {
        return arch == "tundra-module" || arch == "controlvector" || arch == "tundra.controlvector.add";
    }

    bool check_architecture() {
        if (module_.kind == ModuleKind::BaseModel) return true;  // a drafter model has its own architecture

        const int eff_hidden = base_.hidden_dim > 0 ? base_.hidden_dim : clamp_to_int(module_.hidden_dim);
        const bool check_general_arch =
            !module_.architecture.empty() &&
            (module_.kind == ModuleKind::LoraAdapter || !is_container_module_arch(module_.architecture));

        if (check_general_arch && !module_.base_architecture.empty() &&
            !tundra::core::lora_architectures_compatible(module_.architecture, module_.base_architecture, eff_hidden)) {
            return fail(CompatCode::ArchitectureMismatch,
                        "the " + label_ + " states conflicting architectures '" + module_.architecture +
                            "' and '" + module_.base_architecture + "'");
        }

        if (module_.base_architecture.empty() && !check_general_arch) {
            // Community control vectors carry a model hint instead; it is
            // compared with the vector's width and layers further down.
            if (module_.kind != ModuleKind::ControlVector) note("the module does not name its base architecture");
            return true;
        }
        if (base_.architecture.empty()) {
            note("the base model architecture is unknown; the module's base architecture was not checked");
            return true;
        }
        if (check_general_arch &&
            !tundra::core::lora_architectures_compatible(module_.architecture, base_.architecture, eff_hidden)) {
            return fail(CompatCode::ArchitectureMismatch,
                        "the " + label_ + " was made for '" + module_.architecture + "', the base model is '" +
                            base_.architecture + "'");
        }
        if (!module_.base_architecture.empty() &&
            !tundra::core::lora_architectures_compatible(module_.base_architecture, base_.architecture, eff_hidden)) {
            return fail(CompatCode::ArchitectureMismatch, "the " + label_ + " was made for '" +
                                                              module_.base_architecture + "', the base model is '" +
                                                              base_.architecture + "'");
        }
        return true;
    }

    // A dimension the module must state and that must equal the base model's.
    bool require_equal(std::int64_t stated, int base_value, const char* field, const char* noun, CompatCode code) {
        if (stated < 0)
            return fail(CompatCode::MissingField, "the " + label_ + " does not state " + field);
        if (base_value <= 0)
            return fail(CompatCode::InvalidField,
                        "the base model's " + std::string(noun) + " is unknown, so the " + label_ + " cannot be checked");
        if (stated != base_value)
            return fail(code, "the " + label_ + " expects " + number(stated) + " " + noun + ", the base model has " +
                                  number(base_value));
        return true;
    }

    // A dimension that is compared only when the module states it.
    bool equal_if_stated(std::int64_t stated, int base_value, const char* noun, CompatCode code) {
        if (stated < 0) return true;
        if (base_value <= 0) {
            note(std::string("the base model's ") + noun + " is unknown and was not checked");
            return true;
        }
        if (stated != base_value)
            return fail(code, "the " + label_ + " expects " + number(stated) + " " + noun + ", the base model has " +
                                  number(base_value));
        return true;
    }

    bool require_layers() {
        return require_equal(module_.layer_count, base_.layer_count, "tundra.base.layer_count", "layers",
                             CompatCode::LayerCountMismatch);
    }
    bool require_hidden() {
        return require_equal(module_.hidden_dim, base_.hidden_dim, "tundra.base.hidden_dim", "hidden dimensions",
                             CompatCode::HiddenDimMismatch);
    }
    bool require_experts() {
        if (!base_.is_moe())
            return fail(CompatCode::ExpertCountMismatch, "the base model has no experts; a " + label_ + " needs a MoE model");
        return require_equal(module_.expert_count, base_.expert_count, "tundra.base.expert_count", "experts",
                             CompatCode::ExpertCountMismatch) &&
               equal_if_stated(module_.expert_used_count, base_.expert_used_count, "experts per token",
                               CompatCode::ExpertCountMismatch);
    }

    void check_shape() {
        switch (expected_) {
            case ModuleKind::ExpertPredictor: check_predictor(); break;
            case ModuleKind::ControlVector: check_control_vector(); break;
            case ModuleKind::LoopedAdapter: check_looped(); break;
            case ModuleKind::SpecDrafter: check_drafter(); break;
            case ModuleKind::Router: check_router(); break;
            case ModuleKind::LoraAdapter: check_lora_adapter(); break;
            case ModuleKind::BaseModel:
            case ModuleKind::Unknown: break;
        }
    }

    void check_predictor() {
        if (!require_experts() || !require_layers() || !require_hidden()) return;
        if (module_.predictor_lookahead == 0 ||
            (module_.predictor_lookahead > 0 && module_.predictor_lookahead >= base_.layer_count)) {
            fail(CompatCode::InvalidField, "tundra.predictor.lookahead is " + number(module_.predictor_lookahead) +
                                               ", it must be between 1 and " + number(base_.layer_count - 1));
            return;
        }
        if (module_.predictor_top_k == 0 ||
            (module_.predictor_top_k > 0 && module_.predictor_top_k > base_.expert_count))
            fail(CompatCode::InvalidField, "tundra.predictor.top_k is " + number(module_.predictor_top_k) +
                                               ", it must be between 1 and " + number(base_.expert_count));
    }

    void check_control_vector() {
        if (module_.cvec_mode != "add" && module_.cvec_mode != "ablate") {
            fail(CompatCode::InvalidField, "tundra.cvec.mode is '" + module_.cvec_mode + "', expected add or ablate");
            return;
        }
        if (module_.cvec_layers.empty()) {
            fail(CompatCode::MissingField, "the control vector has no direction.<layer> tensors");
            return;
        }
        if (!module_.cvec_model_hint.empty() && !base_.architecture.empty() &&
            module_.cvec_model_hint != base_.architecture)
            note("the control vector was made with a '" + module_.cvec_model_hint + "' model, the base model is '" +
                 base_.architecture + "'");
        if (base_.hidden_dim <= 0 || base_.layer_count <= 0) {
            fail(CompatCode::InvalidField, "the base model's shape is unknown, so the control vector cannot be checked");
            return;
        }
        if (module_.hidden_dim != base_.hidden_dim) {
            fail(CompatCode::HiddenDimMismatch, "the control vector is " + number(module_.hidden_dim) +
                                                    " wide, the base model's hidden size is " + number(base_.hidden_dim));
            return;
        }
        for (const ManifestTensor& tensor : module_.tensors) {
            const bool packed = tensor.name == "directions";
            const bool add = module_.cvec_mode == "add" && !packed;
            if (!add && !packed && !tensor.name.starts_with("direction.")) continue;
            bool alias = false;
            const bool valid_name = !add || core::detail::additive_layer(tensor.name, alias) > 0;
            const bool ok_type = (!alias && tensor.type == kTensorF32) || (add && tensor.type == kTensorBF16);
            const bool ok_shape = packed ? tensor.n_dims == 3 && tensor.dims[2] <= 256 && module_.tensors.size() == 1 :
                                  add ? tensor.n_dims == 1 : tensor.n_dims >= 1 && tensor.n_dims <= 2;
            if (!valid_name || !ok_type || !ok_shape || (module_.cvec_mode == "ablate" && tensor.dims[1] > 64) ||
                tensor.dims[0] != static_cast<std::uint64_t>(base_.hidden_dim)) {
                fail(CompatCode::InvalidTensor, "tensor '" + tensor.name + "' must be F32/BF16 with " +
                                                    number(base_.hidden_dim) + " values per row");
                return;
            }
        }
        const std::int32_t last = module_.cvec_layers.back();
        if (last >= base_.layer_count)
            fail(CompatCode::LayerCountMismatch, "the control vector steers layer " + number(last) +
                                                     ", the base model has layers 0 to " + number(base_.layer_count - 1));
    }

    void check_looped() {
        if (!require_layers() || !require_hidden()) return;
        if (module_.loop_core_begin < 0 || module_.loop_core_end < 0) {
            fail(CompatCode::MissingField, "the looped adapter does not state tundra.loop.core_begin and core_end");
            return;
        }
        if (module_.loop_core_begin >= module_.loop_core_end || module_.loop_core_end > base_.layer_count) {
            fail(CompatCode::InvalidField, "the looped core [" + number(module_.loop_core_begin) + ", " +
                                               number(module_.loop_core_end) + ") does not fit a model of " +
                                               number(base_.layer_count) + " layers");
            return;
        }
        if (module_.loop_max_passes >= 0 && module_.loop_max_passes < 2)
            fail(CompatCode::InvalidField, "tundra.loop.max_passes is " + number(module_.loop_max_passes) +
                                               ", a looped adapter needs at least 2");
    }

    void check_drafter() {
        if (!module_.drafter_kind.empty()) {
            static constexpr std::string_view kKinds[] = {"dflash2", "dfly", "dspark", "mtp"};
            if (std::find(std::begin(kKinds), std::end(kKinds), module_.drafter_kind) == std::end(kKinds)) {
                fail(CompatCode::InvalidField, "tundra.drafter.kind is '" + module_.drafter_kind +
                                                   "', expected dflash2, dfly, dspark or mtp");
                return;
            }
        }
        if (module_.vocab_size < 0 || base_.vocab_size <= 0) {
            note("the vocabulary size of the drafter or of the base model is unknown and was not checked");
        } else if (module_.vocab_size != base_.vocab_size) {
            fail(CompatCode::VocabMismatch, "the drafter has " + number(module_.vocab_size) +
                                                " tokens, the base model has " + number(base_.vocab_size));
            return;
        }
        // A tagged drafter reads the target's hidden state and states its width.
        if (module_.kind == ModuleKind::SpecDrafter)
            (void)(equal_if_stated(module_.hidden_dim, base_.hidden_dim, "hidden dimensions",
                                   CompatCode::HiddenDimMismatch) &&
                   equal_if_stated(module_.layer_count, base_.layer_count, "layers", CompatCode::LayerCountMismatch));
    }

    void check_router() {
        (void)(require_experts() && require_layers() && require_hidden());
    }

    void check_lora_adapter() {
        if (!(module_.lora_alpha > 0.0) || !std::isfinite(module_.lora_alpha)) {
            fail(CompatCode::MissingField, "the lora adapter does not state a positive adapter.lora.alpha");
            return;
        }
        if (module_.tensors.empty()) {
            fail(CompatCode::MissingField, "the lora adapter has no tensors");
            return;
        }
        if (!equal_if_stated(module_.layer_count, base_.layer_count, "layers", CompatCode::LayerCountMismatch) ||
            !equal_if_stated(module_.hidden_dim, base_.hidden_dim, "hidden dimensions", CompatCode::HiddenDimMismatch))
            return;

        struct PairInfo {
            const ManifestTensor* a = nullptr;
            const ManifestTensor* b = nullptr;
        };
        std::unordered_map<std::string, PairInfo> pairs;
        std::uint64_t expert_ff = base_.expert_ff > 0 ? static_cast<std::uint64_t>(base_.expert_ff) : 0;
        for (const ManifestTensor& tensor : module_.tensors) {
            const bool ok_type = tensor.type == kTensorF32 || tensor.type == kTensorF16 || tensor.type == kTensorBF16;
            if (!ok_type) {
                fail(CompatCode::InvalidTensor,
                     "tensor '" + tensor.name + "' must be F32, F16 or BF16");
                return;
            }
            bool is_a = false;
            std::string base_name;
            if (tensor.name.size() > 7 && tensor.name.compare(tensor.name.size() - 7, 7, ".lora_a") == 0) {
                is_a = true;
                base_name = tensor.name.substr(0, tensor.name.size() - 7);
            } else if (tensor.name.size() > 7 && tensor.name.compare(tensor.name.size() - 7, 7, ".lora_b") == 0) {
                is_a = false;
                base_name = tensor.name.substr(0, tensor.name.size() - 7);
            } else {
                fail(CompatCode::InvalidTensor,
                     "tensor '" + tensor.name + "' must end with .lora_a or .lora_b");
                return;
            }
            int32_t layer = -1;
            const auto suffix = core::lora_detail::parse_blk_layer_prefix(base_name, layer)
                ? base_name.substr(base_name.find('.', 4) + 1) : std::string{};
            const bool down = suffix == "ffn_down_exps.weight" || suffix == "ffn_down_exps";
            const bool expert = down || suffix == "ffn_gate_exps.weight" || suffix == "ffn_up_exps.weight" ||
                                suffix == "ffn_gate_exps" || suffix == "ffn_up_exps";
            if (expert) {
                for (const std::string_view arch :
                     {std::string_view(base_.architecture),
                      std::string_view(module_.architecture),
                      std::string_view(module_.base_architecture)}) {
                    if (!arch.empty() && !core::lora_architecture_supports_routed_moe(arch)) {
                        fail(CompatCode::InvalidTensor,
                             "3D MoE expert LoRA tensor '" + tensor.name +
                                 "' is not supported for architecture '" + std::string(arch) + "'");
                        return;
                    }
                }
            }
            const int64_t expert_io_dim = base_.expert_latent_dim > 0
                ? static_cast<int64_t>(base_.expert_latent_dim)
                : (core::classify_lora_architecture(base_.architecture) == core::LoraArchGroup::Nemochonk
                       ? 0LL
                       : static_cast<int64_t>(base_.hidden_dim));
            if (expert != core::lora_detail::is_moe_expert_tensor_name(base_name) ||
                (expert ? (tensor.n_dims != 3 || base_.expert_count <= 0 ||
                           tensor.dims[2] != static_cast<uint64_t>(base_.expert_count) ||
                           (is_a != down && expert_io_dim > 0 &&
                            tensor.dims[is_a ? 0 : 1] != static_cast<uint64_t>(expert_io_dim)))
                        : (tensor.n_dims != 2 && (is_a || tensor.n_dims != 1)))) {
                fail(CompatCode::InvalidTensor, "invalid LoRA shape for '" + tensor.name + "'");
                return;
            }
            if (expert && is_a == down) {
                const auto ff = tensor.dims[is_a ? 0 : 1];
                if (expert_ff && ff != expert_ff) {
                    fail(CompatCode::InvalidTensor, "wrong expert feed-forward width for '" + tensor.name + "'");
                    return;
                }
                expert_ff = ff;
            }
            if (base_.layer_count > 0 && base_name.rfind("blk.", 0) == 0) {
                const std::size_t dot = base_name.find('.', 4);
                if (dot != std::string::npos && dot > 4) {
                    int blk = -1;
                    const auto res = std::from_chars(base_name.data() + 4, base_name.data() + dot, blk);
                    if (res.ec == std::errc{} && res.ptr == base_name.data() + dot && blk >= base_.layer_count) {
                        fail(CompatCode::LayerCountMismatch,
                             "tensor '" + tensor.name + "' targets layer " + number(blk) +
                                 ", the base model has " + number(base_.layer_count) + " layers");
                        return;
                    }
                }
            }
            if (expert && !base_name.ends_with(".weight")) base_name += ".weight";
            PairInfo& info = pairs[base_name];
            if ((is_a && info.a != nullptr) || (!is_a && info.b != nullptr)) {
                fail(CompatCode::InvalidTensor,
                     "duplicate LoRA tensor for target '" + base_name + "'");
                return;
            }
            if (is_a) info.a = &tensor;
            else info.b = &tensor;
        }
        std::unordered_set<std::string> overrides;
        for (const auto& value : module_.values) {
            std::string name;
            if (value.key.starts_with("adapter.lora.alpha.")) name = value.key.substr(19);
            else if (value.key.ends_with(".lora_alpha")) name = value.key.substr(0, value.key.size() - 11);
            else continue;
            if (!pairs.count(name) && !name.ends_with(".weight")) name += ".weight";
            std::int64_t ival = 0;
            double alpha = 0;
            if (value.type == GgufValueType::Float32 || value.type == GgufValueType::Float64) alpha = value.f64;
            else if ((value.type == GgufValueType::UInt32 || value.type == GgufValueType::Int32) &&
                     value.to_int64(ival)) alpha = static_cast<double>(ival);
            if (!pairs.count(name) || !overrides.insert(name).second || !(alpha > 0) ||
                alpha > (std::numeric_limits<float>::max)() || !(static_cast<float>(alpha) > 0)) {
                fail(CompatCode::InvalidTensor, "invalid LoRA alpha override for '" + name + "'");
                return;
            }
        }
        for (const auto& entry : pairs) {
            if (entry.second.a == nullptr || entry.second.b == nullptr) {
                fail(CompatCode::InvalidTensor,
                     "LoRA target '" + entry.first + "' is missing its companion .lora_a or .lora_b tensor");
                return;
            }
            const ManifestTensor& a = *entry.second.a;
            const ManifestTensor& b = *entry.second.b;
            if (a.dims[1] == 0 || a.dims[1] > core::kMaxLoraRank || b.dims[0] != a.dims[1]) {
                fail(CompatCode::InvalidTensor,
                     "LoRA pair '" + entry.first + "' has incompatible rank dimensions");
                return;
            }
        }
        struct Span {
            std::uint64_t begin;
            std::uint64_t end;
            const std::string* name;
        };
        std::vector<Span> spans;
        spans.reserve(module_.tensors.size());
        for (const ManifestTensor& tensor : module_.tensors) {
            spans.push_back(Span{tensor.offset, tensor.offset + tensor.byte_size, &tensor.name});
        }
        std::sort(spans.begin(), spans.end(), [](const Span& lhs, const Span& rhs) {
            if (lhs.begin != rhs.begin) return lhs.begin < rhs.begin;
            return lhs.end < rhs.end;
        });
        for (std::size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].begin < spans[i - 1].end) {
                fail(CompatCode::InvalidTensor,
                     "tensor '" + *spans[i].name + "' overlaps with tensor '" + *spans[i - 1].name + "'");
                return;
            }
        }
    }

    const ModuleManifest& module_;
    ModuleKind expected_;
    const ModelGeometry& base_;
    std::string label_;
    CompatReport report_;
};

}  // namespace

CompatReport check_module_compatibility(const ModuleManifest& module, ModuleKind expected,
                                        const ModelGeometry& base) {
    return Checker(module, expected, base).run();
}

}  // namespace tundra::plugins
