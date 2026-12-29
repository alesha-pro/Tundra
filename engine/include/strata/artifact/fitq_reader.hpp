// SPDX-License-Identifier: MIT
// include/strata/artifact/fitq_reader.hpp - Model-agnostic FITQ 2.0 container reader and row-table interface.
//
// Primary container format: FITQ 2.0 (version = 2, sharded safetensors + fitq_manifest.json).
// Deprecated container format: FITQ 1.0 (version = 1, .fitq binary container), isolated in
// fitq_v1_deprecated.{hpp,cpp} behind TUNDRA_FITQ_V1 and normalized into the same FitqArchive API.
#pragma once

#include "strata/artifact/fitq_probe.hpp"
#include "strata/quant/fitq_codecs.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::artifact::fitq {

enum class FitqKind : uint8_t {
    Unknown   = 0,
    Packed    = 1,
    Plain8    = 2,
    Int8Row   = 3,
    PackedRow = 4,
    Exact     = 5,
    Signs     = 6,
};

struct FitqPartLoc {
    int32_t     shard_idx   = -1;   // index into FitqArchive::shards()
    uint64_t    file_offset = 0;    // absolute byte offset inside shard file
    uint64_t    size        = 0;    // exact byte length
    std::string st_name;            // safetensors tensor name (v2) or part key (v1)

    bool present() const noexcept { return shard_idx >= 0 && size > 0; }
};

struct FitqShardInfo {
    std::string file;               // relative filename (v2) or basename (v1)
    std::string full_path;          // resolved filesystem path
    std::string group;              // optional storage group (v2)
    std::string sha256;             // expected shard sha256 (v2)
    uint64_t    bytes       = 0;    // expected file size in bytes
    uint64_t    data_offset = 0;    // safetensors data start (v2) or payload base (v1)
};

struct FitqSourceFileInfo {
    uint64_t    bytes = 0;
    std::string sha256;
};

struct FitqNames {
    std::string embedding;
    std::string experts;
    std::string head;
    std::string layers;
};

struct FitqModelInfo {
    std::string model_type;
    std::string config_sha256;
    std::string config_json;        // embedded model config JSON if present
};

struct FitqDrafterInfo {
    bool        present = false;
    std::string target_model_type;
    std::string target_config_sha256;
    std::string target_weights_sha256;
    bool        has_hot_vocab = false;
};

struct FitqTensor {
    std::string               name;
    FitqKind                  kind          = FitqKind::Unknown;
    strata::quant::fitq::FitqCode code      = strata::quant::fitq::FitqCode::Unknown;
    strata::quant::fitq::TileOrder tile_order = strata::quant::fitq::TileOrder::InputMajor;
    int32_t                   layer         = -1;
    int32_t                   shard_idx     = 0;
    std::string               role;
    std::string               effort;
    std::vector<int64_t>      shape;
    std::string               dtype;        // exact tensors only ("BF16", "F32", "F16", "U32", "BOOL", ...)
    uint32_t                  rot_in        = 1;
    uint32_t                  rot_out       = 1;
    uint32_t                  block         = 0;     // signs only
    uint64_t                  n_signs       = 0;     // signs only
    std::string               sign_in;
    float                     unit          = 1.0f;  // exact FP32 unit from manifest
    bool                      s_row_is_fp32 = true;  // unconditional true in v2; false for default v1 fp16
    std::string               tensor_sha256;

    // Normalized logical parts across v2 and deprecated v1
    FitqPartLoc streams;
    FitqPartLoc s_row;
    FitqPartLoc out_signs;
    FitqPartLoc u8;
    FitqPartLoc scale;
    FitqPartLoc data;
    FitqPartLoc bits;

    // Ordered logical part names -> FitqPartLoc (sorted by logical part name for tensor_sha256)
    std::vector<std::pair<std::string, FitqPartLoc>> parts_sorted;
};

struct FitqOpenOptions {
    bool allow_partial          = false;  // allow non-null meta.partial
    bool allow_trim             = false;  // allow non-null meta.trim
    bool verify_signature       = true;   // verify meta.signature (v2)
    bool verify_weights_sha256  = true;   // verify float-free meta.weights_sha256 (v2)
    bool verify_alignment       = true;   // verify 256 B & 16 KiB safetensors alignment (v2)
    bool verify_all_tensors     = false;  // verify every meta.tensor_sha256 eagerly on open
    bool verify_source_files    = false;  // verify meta.source_files bytes & sha256 on open
    bool mmap_shards            = true;   // memory-map shards for zero-copy part_ptr()
    bool warn_on_deprecated_v1  = true;   // print stderr deprecation warning when opening v1
};

// Cleanroom SHA-256 helpers (64 lowercase hex chars).
std::string sha256_hex(const void* data, size_t bytes);
bool sha256_file_hex(const std::string& path, std::string& out_hex, std::string& err);

// Unified model-agnostic archive supporting FITQ 2.0 (primary) and deprecated FITQ 1.0.
class FitqArchive {
public:
    FitqArchive();
    ~FitqArchive();
    FitqArchive(const FitqArchive&) = delete;
    FitqArchive& operator=(const FitqArchive&) = delete;

    bool open(const std::string& path, std::string& err, const FitqOpenOptions& opts = FitqOpenOptions{});
    void close();

    bool is_open() const noexcept { return open_; }
    uint32_t version() const noexcept { return version_; }
    bool is_deprecated_v1() const noexcept { return version_ == 1u; }
    strata::quant::fitq::TileOrder default_tile_order() const noexcept { return tile_order_; }

    const std::string& root_dir() const noexcept { return root_dir_; }
    const std::string& manifest_path() const noexcept { return manifest_path_; }
    const std::string& snapshot() const noexcept { return snapshot_; }
    const std::string& weights_sha256() const noexcept { return weights_sha256_; }
    const std::string& signature() const noexcept { return signature_; }
    size_t a8_block_size() const noexcept { return a8_block_size_; } // 128 default for v2, 0 = whole-token

    const FitqNames& names() const noexcept { return names_; }
    const FitqModelInfo& model() const noexcept { return model_; }
    const FitqDrafterInfo& drafter() const noexcept { return drafter_; }
    const std::vector<FitqShardInfo>& shards() const noexcept { return shards_; }
    const std::unordered_map<std::string, FitqSourceFileInfo>& source_files() const noexcept { return source_files_; }
    const std::unordered_map<std::string, FitqTensor>& tensors() const noexcept { return tensors_; }
    const std::vector<std::string>& tensor_order() const noexcept { return tensor_order_; }

    const FitqTensor* find(const std::string& name) const noexcept;
    bool has(const std::string& name) const noexcept { return find(name) != nullptr; }

    // Zero-copy pointer into mmap'd shard (returns nullptr if mmap disabled or out of bounds).
    const uint8_t* part_ptr(const FitqPartLoc& part, std::string& err) const;

    // Positional read of any part into caller buffer (works with or without mmap).
    bool read_part(const FitqPartLoc& part, void* dst, std::string& err) const;
    bool read_part_bytes(const FitqPartLoc& part, std::vector<uint8_t>& out, std::string& err) const;

    // Lazy or full integrity checks.
    bool verify_tensor_sha256(const std::string& name, std::string& err) const;
    bool verify_all_tensor_sha256(std::string& err) const;
    bool verify_source_files(std::string& err) const;

    // Exact FP32 decode of any tensor (packed/plain8 with full unrotation, int8row, packedrow, exact).
    bool decode_tensor_f32(const std::string& name, std::vector<float>& out, std::string& err) const;

    // Map shards after metadata is populated (used by both v2 and deprecated v1 loaders).
    bool map_open_shards(bool mmap_enabled, std::string& err);

    // Internal populate accessors for fitq_v1_deprecated.cpp (not part of external stability).
    struct MutableState {
        uint32_t& version;
        strata::quant::fitq::TileOrder& tile_order;
        std::string& root_dir;
        std::string& manifest_path;
        std::string& snapshot;
        std::string& weights_sha256;
        std::string& signature;
        size_t& a8_block_size;
        FitqNames& names;
        FitqModelInfo& model;
        FitqDrafterInfo& drafter;
        std::vector<FitqShardInfo>& shards;
        std::unordered_map<std::string, FitqSourceFileInfo>& source_files;
        std::unordered_map<std::string, FitqTensor>& tensors;
        std::vector<std::string>& tensor_order;
    };
    MutableState mutable_state_internal() noexcept;

private:
    friend class FitqRowTable;
    struct MappedShard;

    bool open_v2(const std::string& manifest_file, const FitqOpenOptions& opts, std::string& err);

    bool open_ = false;
    uint32_t version_ = 0;
    strata::quant::fitq::TileOrder tile_order_ = strata::quant::fitq::TileOrder::InputMajor;
    std::string root_dir_;
    std::string manifest_path_;
    std::string snapshot_;
    std::string weights_sha256_;
    std::string signature_;
    size_t a8_block_size_ = 128;

    FitqNames names_{};
    FitqModelInfo model_{};
    FitqDrafterInfo drafter_{};
    std::vector<FitqShardInfo> shards_;
    std::unordered_map<std::string, FitqSourceFileInfo> source_files_;
    std::unordered_map<std::string, FitqTensor> tensors_;
    std::vector<std::string> tensor_order_;
    std::vector<std::unique_ptr<MappedShard>> mapped_;
};

// Model-agnostic lookup-table reader for any FITQ int8row or packedrow tensor (PLE, Engram, embeddings).
// Supports both mmap and O_DIRECT (via strata::platform::DirectFile) without hardcoded table dimensions.
enum class FitqTableIoMode : uint8_t {
    Mmap   = 0,
    Direct = 1,
};

class FitqRowTable {
public:
    FitqRowTable();
    ~FitqRowTable();
    FitqRowTable(const FitqRowTable&) = delete;
    FitqRowTable& operator=(const FitqRowTable&) = delete;

    // Open one or more table shard tensors (e.g. a single int8row/packedrow tensor or contiguous shards).
    bool open(const FitqArchive& archive, const std::vector<std::string>& tensor_names,
              FitqTableIoMode io_mode, std::string& err);
    void close();

    bool is_open() const noexcept;
    uint64_t total_rows() const noexcept;
    size_t row_dim() const noexcept;
    size_t row_bytes() const noexcept;
    FitqKind kind() const noexcept;
    FitqTableIoMode io_mode() const noexcept;
    const std::string& exact_dtype() const noexcept;

    // Decode a single row into FP32 [row_dim()].
    bool read_row_f32(uint64_t row_idx, float* out_f32, std::string& err) const;

    // Decode a batch of row indices into out_f32 [count * row_dim()].
    bool read_rows_f32(const uint64_t* row_indices, size_t count, float* out_f32, std::string& err) const;

    // Copy raw on-disk row bytes for uniform exact/int8row tables into out_raw [count * row_bytes()].
    bool read_rows_raw(const uint64_t* row_indices, size_t count, uint8_t* out_raw, std::string& err) const;

    // Non-blocking background prefetch of row indices into the in-RAM row cache (Direct mode only).
    void prefetch_rows_async(const uint64_t* row_indices, size_t count) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::artifact::fitq
