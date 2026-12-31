// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Alexey Fateev (alesha-pro)
#pragma once
// GGUF module manifest inspector.
//
// Reads only the header of a GGUF file (magic, version, metadata, tensor
// table) and never touches tensor payloads. It answers one question before any
// GPU memory is allocated: does this external module (--expert-predictor,
// --cvec, --looped-adapter, an external drafter) fit the base model?
//
// Every read is bounds checked against the real file size, every count is
// checked against the bytes that are left, and nothing is allocated from an
// untrusted length. A truncated or hostile file yields an error, not a crash.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tundra::plugins {

// What a GGUF file is, from the engine's point of view.
enum class ModuleKind : std::uint8_t {
    Unknown = 0,
    BaseModel = 1,        // an ordinary model file (also an untagged drafter)
    ExpertPredictor = 2,  // --expert-predictor
    ControlVector = 3,    // --cvec
    LoopedAdapter = 4,    // --looped-adapter
    SpecDrafter = 5,      // external speculative drafter
    Router = 6,           // --router-plugin with trained weights
    LoraAdapter = 7,      // --lora
};

// "expert_predictor", "control_vector", "looped_adapter", "spec_drafter",
// "router", "lora_adapter", "base_model", "unknown".
[[nodiscard]] const char* module_kind_name(ModuleKind kind) noexcept;
[[nodiscard]] ModuleKind module_kind_from_string(std::string_view text) noexcept;

// GGUF metadata value types, as stored in the file.
enum class GgufValueType : std::uint32_t {
    UInt8 = 0, Int8 = 1, UInt16 = 2, Int16 = 3, UInt32 = 4, Int32 = 5, Float32 = 6,
    Bool = 7, String = 8, Array = 9, UInt64 = 10, Int64 = 11, Float64 = 12,
};

// GGUF tensor types the module schema uses for residual-stream data.
inline constexpr std::uint32_t kTensorF32 = 0;
inline constexpr std::uint32_t kTensorF16 = 1;
inline constexpr std::uint32_t kTensorBF16 = 30;

// One metadata entry. Scalars and bounded strings are kept; arrays are
// summarised by element type and count (their payload is skipped).
struct ManifestValue {
    std::string key;
    GgufValueType type = GgufValueType::UInt32;
    GgufValueType array_type = GgufValueType::UInt32;  // valid when type == Array
    std::uint64_t array_count = 0;                     // valid when type == Array
    std::uint64_t u64 = 0;                             // unsigned integers and bool
    std::int64_t i64 = 0;                              // signed integers
    double f64 = 0.0;                                  // floats
    std::string str;                                   // strings up to ManifestLimits::max_string_bytes
    bool str_skipped = false;                          // the string was longer than the limit and not kept

    [[nodiscard]] bool is_integer() const noexcept;
    [[nodiscard]] bool is_string() const noexcept { return type == GgufValueType::String && !str_skipped; }
    // Integer value as int64. False for non-integers and for uint64 above INT64_MAX.
    [[nodiscard]] bool to_int64(std::int64_t& out) const noexcept;
};

inline constexpr std::uint32_t kManifestMaxDims = 4;

struct ManifestTensor {
    std::string name;
    std::uint32_t type = 0;                               // GGUF tensor type id
    std::uint32_t n_dims = 0;
    std::uint64_t dims[kManifestMaxDims] = {1, 1, 1, 1};  // dims[0] is the innermost (row width)
    std::uint64_t offset = 0;                             // relative to ModuleManifest::data_offset
    std::uint64_t byte_size = 0;                          // 0 when the type's block geometry is not known here
    [[nodiscard]] std::uint64_t element_count() const noexcept {
        return dims[0] * dims[1] * dims[2] * dims[3];     // checked for overflow at parse time
    }
};

// Hard ceilings of one inspection. The defaults fit real model files with
// room to spare; a file that exceeds one is rejected with LimitExceeded.
struct ManifestLimits {
    std::uint64_t max_header_bytes = 256ull << 20;  // metadata plus tensor table
    std::uint64_t max_kv_count = 1ull << 16;
    std::uint64_t max_tensor_count = 1ull << 20;
    std::uint64_t max_key_bytes = 1024;
    std::uint64_t max_string_bytes = 64ull << 10;   // longer strings are skipped, not an error
    std::uint64_t max_tensor_name_bytes = 1024;
};

struct ModuleManifest {
    // File facts.
    std::uint32_t gguf_version = 0;
    std::uint32_t alignment = 32;
    std::uint64_t file_size = 0;
    std::uint64_t data_offset = 0;   // first byte of tensor payloads
    std::uint64_t tensor_count = 0;
    std::uint64_t kv_count = 0;

    // Identity.
    std::string architecture;        // general.architecture
    std::string name;                // general.name
    ModuleKind kind = ModuleKind::Unknown;
    bool kind_tagged = false;        // true when tundra.module_kind is present, false when inferred
    std::string impl;                // tundra.module_impl, the backend that runs this module
    std::int64_t module_version = -1;

    // What the module expects of its base model. -1 or empty means "not
    // stated". For a BaseModel file these describe the file itself.
    std::string base_architecture;
    std::int64_t layer_count = -1;
    std::int64_t hidden_dim = -1;
    std::int64_t expert_count = -1;
    std::int64_t expert_used_count = -1;
    std::int64_t vocab_size = -1;

    // Expert predictor.
    std::int64_t predictor_lookahead = -1;
    std::int64_t predictor_top_k = -1;

    // Control vector: the layers that carry a "direction.<layer>" tensor, ascending.
    std::vector<std::int32_t> cvec_layers;
    std::string cvec_mode;           // normalized "add" or "ablate"
    int cvec_begin = 0, cvec_end = -1; // inclusive defaults, not a layer count
    std::string cvec_model_hint;     // controlvector.model_hint, advisory only

    // Looped adapter: the recurrent core [begin, end) and the trained pass limit.
    std::int64_t loop_core_begin = -1;
    std::int64_t loop_core_end = -1;
    std::int64_t loop_max_passes = -1;

    // Speculative drafter.
    std::string drafter_kind;        // "dflash2", "dfly", "dspark", "mtp"
    std::int64_t drafter_max_nodes = -1;
    std::int64_t drafter_max_depth = -1;

    // GGUF LoRA adapter (`general.type == "adapter"`, `adapter.type == "lora"`).
    double lora_alpha = -1.0;        // adapter.lora.alpha
    std::int32_t lora_max_rank = 0;

    std::vector<ManifestValue> values;
    std::vector<ManifestTensor> tensors;

    [[nodiscard]] const ManifestValue* find(std::string_view key) const noexcept;
    [[nodiscard]] const ManifestTensor* find_tensor(std::string_view tensor_name) const noexcept;
};

struct ControlVector;
[[nodiscard]] bool load_control_vector_range(const std::string& path, const ModuleManifest& manifest,
                                             int begin, int end, ControlVector& out, std::string* error);

enum class ManifestError : std::uint8_t {
    None = 0,
    OpenFailed,          // the file cannot be opened or sized
    Truncated,           // the file ends inside the header
    BadMagic,            // not a GGUF file
    BigEndian,           // a byte-swapped GGUF file; not supported
    UnsupportedVersion,  // GGUF v1 or a version newer than this reader
    LimitExceeded,       // a ManifestLimits ceiling was hit
    Malformed,           // an invalid type, count, offset, alignment or duplicate name
};

struct ManifestResult {
    ManifestError code = ManifestError::None;
    std::string message;  // empty on success; otherwise names the field and the byte offset
    [[nodiscard]] bool ok() const noexcept { return code == ManifestError::None; }
    explicit operator bool() const noexcept { return ok(); }
};

[[nodiscard]] const char* manifest_error_name(ManifestError code) noexcept;

// Inspect a file on disk. `out` is reset first and is only meaningful on success.
[[nodiscard]] ManifestResult inspect_gguf_file(const std::string& path, ModuleManifest& out,
                                               const ManifestLimits& limits = {});

// Inspect a complete GGUF image held in memory (tests, embedded modules).
[[nodiscard]] ManifestResult inspect_gguf_memory(const void* data, std::size_t size, ModuleManifest& out,
                                                 const ManifestLimits& limits = {});

// The shape of a base model, as an adapter or a base-model manifest states it.
struct ModelGeometry {
    std::string architecture;   // general.architecture of the base model
    int layer_count = 0;
    int hidden_dim = 0;
    int expert_count = 0;       // 0 for a dense model
    int expert_used_count = 0;  // experts routed per token
    int vocab_size = 0;         // 0 when unknown
    int expert_ff = 0;          // expert_feed_forward_length, 0 when unknown
    int expert_latent_dim = 0;  // expert_latent_dim (for latent-shortcut MoE), 0 when unknown
    [[nodiscard]] bool is_moe() const noexcept { return expert_count > 0; }
};

// Geometry of a base model from its own manifest. Fields the file does not
// state stay 0.
[[nodiscard]] ModelGeometry geometry_from_manifest(const ModuleManifest& base);

enum class CompatCode : std::uint8_t {
    Ok = 0,
    KindMismatch,
    ArchitectureMismatch,
    LayerCountMismatch,
    HiddenDimMismatch,
    ExpertCountMismatch,
    VocabMismatch,
    MissingField,   // a field this kind of module must state is absent
    InvalidField,   // a stated field is out of range for the base model
    InvalidTensor,  // a tensor has the wrong type or shape for this kind
};

struct CompatReport {
    CompatCode code = CompatCode::Ok;
    std::string message;             // one sentence a user can act on
    std::vector<std::string> notes;  // non-fatal remarks (fields that could not be checked)
    [[nodiscard]] bool ok() const noexcept { return code == CompatCode::Ok; }
    explicit operator bool() const noexcept { return ok(); }
};

[[nodiscard]] const char* compat_code_name(CompatCode code) noexcept;

// Decide whether `module` can be attached to a base model of shape `base` as
// an `expected` kind of module. Pure and cheap: no I/O, no GPU.
[[nodiscard]] CompatReport check_module_compatibility(const ModuleManifest& module, ModuleKind expected,
                                                      const ModelGeometry& base);

}  // namespace tundra::plugins
