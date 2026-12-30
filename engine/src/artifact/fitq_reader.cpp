// SPDX-License-Identifier: MIT
// src/artifact/fitq_reader.cpp - Model-agnostic FITQ 2.0 container reader, verifier, and FitqRowTable.
#include "strata/artifact/fitq_reader.hpp"

#include "fitq_json_internal.hpp"
#include "../image/vae/safetensors_lite.hpp"
#include "strata/platform/direct_file.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <thread>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::artifact::fitq {

using internal::JParser;
using internal::JVal;
using internal::Sha256;
using strata::quant::fitq::FitqCode;
using strata::quant::fitq::FitqCodeSpec;
using strata::quant::fitq::TileOrder;

namespace {

constexpr uint64_t kAlignV2 = 256;
constexpr uint64_t kShardAlignV2 = 16384;

bool is_pow2_u64(uint64_t x) noexcept {
    return x >= 1 && (x & (x - 1)) == 0;
}

size_t exact_dtype_itemsize(std::string_view dt) noexcept {
    if (dt == "BOOL" || dt == "U8" || dt == "I8" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1;
    if (dt == "U16" || dt == "I16" || dt == "F16" || dt == "BF16") return 2;
    if (dt == "U32" || dt == "I32" || dt == "F32") return 4;
    if (dt == "U64" || dt == "I64" || dt == "F64") return 8;
    return 0;
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

float f8_e4m3_to_f32(uint8_t b) noexcept {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t man = b & 0x07u;
    if (exp == 15u && man == 7u) return std::numeric_limits<float>::quiet_NaN();
    if (exp == 0u) return sign * std::ldexp(static_cast<float>(man), -9);
    return sign * std::ldexp(static_cast<float>(8u + man), static_cast<int>(exp) - 10);
}

float f8_e5m2_to_f32(uint8_t b) noexcept {
    const uint16_t h = static_cast<uint16_t>(b) << 8;
    return strata::quant::fitq::f16_to_f32(h);
}

bool valid_source_filename(std::string_view name) noexcept {
    if (name.empty() || name == "." || name == ".." || name == "fitq_manifest.json") return false;
    auto ends_with = [](std::string_view s, std::string_view suf) {
        return s.size() >= suf.size() && s.substr(s.size() - suf.size()) == suf;
    };
    if (ends_with(name, ".safetensors") || ends_with(name, ".safetensors.index.json") ||
        ends_with(name, ".fitq") || ends_with(name, ".fitq.shard")) {
        return false;
    }
    for (char c : name) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool check_exact_keys(const JVal& obj, const std::set<std::string>& required,
                      const std::set<std::string>& allowed, std::string_view where, std::string& err) {
    if (!obj.is_obj()) {
        err = std::string(where) + ": expected JSON object";
        return false;
    }
    for (const auto& k : required) {
        if (obj.obj.find(k) == obj.obj.end()) {
            err = std::string(where) + ": missing required key '" + k + "'";
            return false;
        }
    }
    for (const auto& [k, _] : obj.obj) {
        if (allowed.find(k) == allowed.end()) {
            err = std::string(where) + ": unexpected or forbidden key '" + k + "'";
            return false;
        }
    }
    return true;
}

bool read_file_bytes(const std::string& path, std::string& out, std::string& err) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "cannot open file: " + path;
        return false;
    }
    const auto sz = in.tellg();
    if (sz < 0) {
        err = "cannot stat file: " + path;
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (sz > 0 && !in.read(out.data(), sz)) {
        err = "short read on file: " + path;
        return false;
    }
    return true;
}

bool read_file_slice(const std::string& path, uint64_t offset, void* dst, uint64_t bytes, std::string& err) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        err = "cannot open shard: " + path;
        return false;
    }
#if defined(_WIN32)
    const int rc = _fseeki64(fp, static_cast<__int64>(offset), SEEK_SET);
#else
    const int rc = fseeko(fp, static_cast<off_t>(offset), SEEK_SET);
#endif
    const size_t got = (rc == 0) ? std::fread(dst, 1, static_cast<size_t>(bytes), fp) : 0;
    std::fclose(fp);
    if (got != static_cast<size_t>(bytes)) {
        err = "short read in shard " + path + " at offset " + std::to_string(offset);
        return false;
    }
    return true;
}

bool validate_partial_v2(const JVal& v, std::string& err) {
    if (v.is_null()) return true;
    if (!v.is_obj()) {
        err = "meta.partial: must be null or object";
        return false;
    }
    const JVal* layers = v.get("layers");
    if (!layers || !layers->is_arr()) {
        err = "meta.partial.layers: must be array of sorted distinct non-negative integers";
        return false;
    }
    int64_t prev = -1;
    for (const auto& elem : layers->arr) {
        if (!elem.is_int() || elem.i < 0 || elem.i <= prev) {
            err = "meta.partial.layers: must be strictly increasing non-negative integers";
            return false;
        }
        prev = elem.i;
    }
    if (const JVal* ends = v.get("ends")) {
        if (!ends->is_bool()) {
            err = "meta.partial.ends: must be boolean";
            return false;
        }
    }
    for (const auto& [k, _] : v.obj) {
        if (k != "layers" && k != "ends") {
            err = "meta.partial: unexpected key '" + k + "'";
            return false;
        }
    }
    return true;
}

bool compute_weights_sha256_v2_from_dom(const JVal& tensor_sha_obj, const JVal& tensors_obj,
                                        std::string& out_hex, std::string& err) {
    if (!tensor_sha_obj.is_obj() || !tensors_obj.is_obj()) {
        err = "weights_sha256: expected object tensor_sha256 and tensors";
        return false;
    }
    JVal logical_tensors;
    logical_tensors.type = JVal::Object;
    for (const auto& [tname, rec] : tensors_obj.obj) {
        if (!rec.is_obj()) {
            err = "tensors." + tname + ": expected object";
            return false;
        }
        JVal lrec;
        lrec.type = JVal::Object;
        for (const auto& [k, v] : rec.obj) {
            if (k == "parts" || k == "shard") continue;
            if (k == "unit" && v.is_number()) {
                const float fv = static_cast<float>(v.as_double());
                if (!std::isfinite(fv)) {
                    err = "tensors." + tname + ".unit: non-finite";
                    return false;
                }
                JVal hs;
                hs.type = JVal::Str;
                hs.s = internal::f32_be_hex(fv);
                lrec.obj.emplace(k, std::move(hs));
            } else {
                lrec.obj.emplace(k, v);
            }
        }
        logical_tensors.obj.emplace(tname, std::move(lrec));
    }

    JVal root;
    root.type = JVal::Object;
    root.obj.emplace("tensor_sha256", tensor_sha_obj);
    root.obj.emplace("tensors", std::move(logical_tensors));

    std::string preimage;
    preimage.reserve(4096);
    internal::canon_encode_val(preimage, root);
    Sha256 h;
    h.update(preimage.data(), preimage.size());
    out_hex = h.hex();
    return true;
}

}  // namespace

std::string sha256_hex(const void* data, size_t bytes) {
    Sha256 h;
    if (bytes > 0) h.update(data, bytes);
    return h.hex();
}

bool sha256_file_hex(const std::string& path, std::string& out_hex, std::string& err) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        err = "cannot open file for sha256: " + path;
        return false;
    }
    Sha256 h;
    std::vector<uint8_t> buf(1u << 20);
    while (true) {
        const size_t n = std::fread(buf.data(), 1, buf.size(), fp);
        if (n > 0) h.update(buf.data(), n);
        if (n < buf.size()) {
            if (std::ferror(fp)) {
                std::fclose(fp);
                err = "read error while hashing: " + path;
                return false;
            }
            break;
        }
    }
    std::fclose(fp);
    out_hex = h.hex();
    return true;
}

struct FitqArchive::MappedShard {
    const uint8_t* ptr = nullptr;
    uint64_t size = 0;
#if defined(_WIN32)
    HANDLE file_handle = INVALID_HANDLE_VALUE;
    HANDLE map_handle = nullptr;
#else
    int fd = -1;
#endif

    ~MappedShard() { unmap(); }

    bool map_file(const std::string& path, uint64_t expected_size, std::string& err) {
        unmap();
#if defined(_WIN32)
        file_handle = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_handle == INVALID_HANDLE_VALUE) {
            err = "CreateFile failed for shard: " + path;
            return false;
        }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(file_handle, &li) || li.QuadPart < 0) {
            err = "GetFileSizeEx failed for shard: " + path;
            unmap();
            return false;
        }
        size = static_cast<uint64_t>(li.QuadPart);
        if (expected_size > 0 && size != expected_size) {
            err = "shard size mismatch for " + path;
            unmap();
            return false;
        }
        if (size > 0) {
            map_handle = CreateFileMappingA(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!map_handle) {
                err = "CreateFileMapping failed for shard: " + path;
                unmap();
                return false;
            }
            ptr = static_cast<const uint8_t*>(MapViewOfFile(map_handle, FILE_MAP_READ, 0, 0, 0));
            if (!ptr) {
                err = "MapViewOfFile failed for shard: " + path;
                unmap();
                return false;
            }
        }
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open shard " + path + ": " + std::strerror(errno);
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            err = "fstat failed for shard " + path;
            unmap();
            return false;
        }
        size = static_cast<uint64_t>(st.st_size);
        if (expected_size > 0 && size != expected_size) {
            err = "shard size mismatch for " + path + ": got " + std::to_string(size) +
                  ", expected " + std::to_string(expected_size);
            unmap();
            return false;
        }
        if (size > 0) {
            void* m = ::mmap(nullptr, static_cast<size_t>(size), PROT_READ, MAP_PRIVATE, fd, 0);
            if (m == MAP_FAILED) {
                err = "mmap failed for shard " + path + ": " + std::strerror(errno);
                unmap();
                return false;
            }
            ptr = static_cast<const uint8_t*>(m);
        }
#endif
        return true;
    }

    void unmap() noexcept {
#if defined(_WIN32)
        if (ptr) { UnmapViewOfFile(ptr); ptr = nullptr; }
        if (map_handle) { CloseHandle(map_handle); map_handle = nullptr; }
        if (file_handle != INVALID_HANDLE_VALUE) { CloseHandle(file_handle); file_handle = INVALID_HANDLE_VALUE; }
#else
        if (ptr && size > 0) {
            ::munmap(const_cast<uint8_t*>(ptr), static_cast<size_t>(size));
            ptr = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        size = 0;
    }
};

FitqArchive::FitqArchive() = default;
FitqArchive::~FitqArchive() { close(); }

void FitqArchive::close() {
    open_ = false;
    version_ = 0;
    tile_order_ = TileOrder::InputMajor;
    root_dir_.clear();
    manifest_path_.clear();
    snapshot_.clear();
    weights_sha256_.clear();
    signature_.clear();
    a8_block_size_ = 128;
    names_ = FitqNames{};
    model_ = FitqModelInfo{};
    drafter_ = FitqDrafterInfo{};
    required_features_.clear();
    shards_.clear();
    source_files_.clear();
    tensors_.clear();
    masked_stems_.clear();
    tensor_order_.clear();
    mapped_.clear();
}

bool FitqArchive::map_open_shards(bool mmap_enabled, std::string& err) {
    mapped_.clear();
    if (!mmap_enabled) return true;
    mapped_.reserve(shards_.size());
    for (const auto& s : shards_) {
        auto ms = std::make_unique<MappedShard>();
        if (!ms->map_file(s.full_path, s.bytes, err)) {
            mapped_.clear();
            return false;
        }
        mapped_.push_back(std::move(ms));
    }
    return true;
}

bool FitqArchive::open(const std::string& path, std::string& err, const FitqOpenOptions& opts) {
    close();
    FitqProbeResult probe;
    if (!probe_fitq_path(path, probe) || !probe.is_fitq || probe.version != 2u) {
        err = "not a valid FITQ 2.0 checkpoint directory or fitq_manifest.json: " + path;
        return false;
    }

    if (!open_v2(probe.manifest_path, opts, err)) {
        close();
        return false;
    }
    open_ = true;
    return true;
}

bool FitqArchive::open_v2(const std::string& manifest_file, const FitqOpenOptions& opts, std::string& err) {
    namespace fs = std::filesystem;
    std::string raw;
    if (!read_file_bytes(manifest_file, raw, err)) return false;

    JVal root;
    JParser parser(raw);
    if (!parser.parse(root, err)) {
        err = "fitq_manifest.json parse error: " + err;
        return false;
    }

    static const std::set<std::string> kTopKeys = {"format", "meta", "tensors", "tile_order", "version"};
    if (!check_exact_keys(root, kTopKeys, kTopKeys, "fitq_manifest", err)) return false;

    const JVal* j_fmt = root.get("format");
    const JVal* j_ver = root.get("version");
    const JVal* j_to  = root.get("tile_order");
    const JVal* j_meta = root.get("meta");
    const JVal* j_tensors = root.get("tensors");

    if (!j_fmt->is_str() || j_fmt->s != "FITQ") { err = "format: must be \"FITQ\""; return false; }
    if (!j_ver->is_int() || j_ver->i != 2) { err = "version: expected 2 for FITQ 2.0 manifest"; return false; }
    if (!j_to->is_str() || j_to->s != "input_major") { err = "tile_order: must be \"input_major\""; return false; }
    if (!j_meta->is_obj() || !j_tensors->is_obj()) { err = "meta/tensors: must be JSON objects"; return false; }

    // Forbidden meta keys in FITQ 2.0
    if (j_meta->get("sizes") != nullptr) { err = "meta.sizes: forbidden in FITQ 2.0 manifest"; return false; }
    if (j_meta->get("stats") != nullptr) { err = "meta.stats: forbidden in FITQ 2.0 manifest"; return false; }

    // Hard-fail on any unknown required_features (supported v2 features: "output_mask")
    bool has_output_mask_feature = false;
    if (const JVal* req = j_meta->get("required_features")) {
        if (!req->is_arr()) { err = "meta.required_features: must be an array"; return false; }
        std::string prev;
        for (const auto& f : req->arr) {
            if (!f.is_str() || f.s.empty() || (!prev.empty() && f.s <= prev)) {
                err = "meta.required_features: must be sorted distinct non-empty strings";
                return false;
            }
            prev = f.s;
            if (f.s == "output_mask") {
                has_output_mask_feature = true;
                required_features_.push_back(f.s);
            } else {
                err = "meta.required_features: unsupported required feature '" + f.s + "'";
                return false;
            }
        }
    }

    // meta.snapshot
    if (const JVal* snap = j_meta->get("snapshot")) {
        if (!snap->is_str() || snap->s.empty()) { err = "meta.snapshot: must be non-empty string"; return false; }
        snapshot_ = snap->s;
    }

    // meta.names (REQUIRED in FITQ 2.0)
    const JVal* j_names = j_meta->get("names");
    static const std::set<std::string> kNameKeys = {"embedding", "experts", "head", "layers"};
    if (!j_names || !check_exact_keys(*j_names, kNameKeys, kNameKeys, "meta.names", err)) return false;
    for (const auto& k : kNameKeys) {
        const JVal* v = j_names->get(k);
        if (!v->is_str() || v->s.empty()) {
            err = "meta.names." + k + ": must be a non-empty string";
            return false;
        }
    }
    names_.embedding = j_names->get("embedding")->s;
    names_.experts   = j_names->get("experts")->s;
    names_.head      = j_names->get("head")->s;
    names_.layers    = j_names->get("layers")->s;

    // meta.partial (REQUIRED in FITQ 2.0)
    const JVal* j_partial = j_meta->get("partial");
    if (!j_partial) { err = "meta.partial: required key missing"; return false; }
    if (!validate_partial_v2(*j_partial, err)) return false;
    if (!j_partial->is_null() && !opts.allow_partial) {
        err = "meta.partial: checkpoint is partial (pass allow_partial to open)";
        return false;
    }

    // meta.trim (optional non-complete marker)
    if (const JVal* j_trim = j_meta->get("trim")) {
        if (!j_trim->is_null()) {
            if (!j_trim->is_obj()) { err = "meta.trim: must be null or object"; return false; }
            if (!opts.allow_trim && !opts.allow_partial) {
                err = "meta.trim: checkpoint is trimmed/incomplete (pass allow_trim to open)";
                return false;
            }
        }
    }

    // meta.a8_block_size (optional, default 128)
    a8_block_size_ = 128;
    if (const JVal* j_a8 = j_meta->get("a8_block_size")) {
        if (j_a8->is_null()) {
            a8_block_size_ = 0;  // whole-token A8
        } else if (j_a8->is_int() && j_a8->i >= 16 && is_pow2_u64(static_cast<uint64_t>(j_a8->i))) {
            a8_block_size_ = static_cast<size_t>(j_a8->i);
        } else {
            err = "meta.a8_block_size: must be null or power-of-2 integer >= 16";
            return false;
        }
    }

    // meta.model / meta.drafter
    if (const JVal* j_model = j_meta->get("model")) {
        if (!j_model->is_obj()) { err = "meta.model: must be object"; return false; }
        if (const JVal* mt = j_model->get("model_type"); mt && mt->is_str()) model_.model_type = mt->s;
        if (const JVal* cs = j_model->get("config_sha256"); cs && cs->is_str()) model_.config_sha256 = cs->s;
        if (const JVal* cfg = j_model->get("config"); cfg && cfg->is_obj()) {
            model_.config_json.assign(raw.data() + cfg->raw_begin, cfg->raw_end - cfg->raw_begin);
            if (model_.model_type.empty()) {
                if (const JVal* mt = cfg->get("model_type"); mt && mt->is_str()) model_.model_type = mt->s;
            }
        }
    }
    if (const JVal* j_draft = j_meta->get("drafter")) {
        if (!j_draft->is_null()) {
            if (!j_draft->is_obj()) { err = "meta.drafter: must be object"; return false; }
            drafter_.present = true;
            const JVal* tgt = j_draft->get("target");
            if (!tgt || !tgt->is_obj()) { err = "meta.drafter.target: required object"; return false; }
            const JVal* tmt = tgt->get("model_type");
            const JVal* tcs = tgt->get("config_sha256");
            if (!tmt || !tmt->is_str() || tmt->s.empty() || !tcs || !tcs->is_str() || !internal::is_hex64(tcs->s)) {
                err = "meta.drafter.target: requires non-empty model_type and 64-hex config_sha256";
                return false;
            }
            drafter_.target_model_type = tmt->s;
            drafter_.target_config_sha256 = tcs->s;
            if (const JVal* tw = tgt->get("weights_sha256"); tw && !tw->is_null()) {
                if (!tw->is_str() || !internal::is_hex64(tw->s)) {
                    err = "meta.drafter.target.weights_sha256: invalid 64-hex digest";
                    return false;
                }
                drafter_.target_weights_sha256 = tw->s;
            }
            drafter_.has_hot_vocab = (j_draft->get("hot_vocab") != nullptr && !j_draft->get("hot_vocab")->is_null());
        }
    }

    // meta.signature verification
    const JVal* j_sig = j_meta->get("signature");
    if (!j_sig || !j_sig->is_str() || !internal::is_hex64(j_sig->s)) {
        err = "meta.signature: required 64-char lowercase hex string";
        return false;
    }
    signature_ = j_sig->s;
    if (opts.verify_signature) {
        if (j_sig->raw_end - j_sig->raw_begin != 66 || raw[j_sig->raw_begin] != '"' || raw[j_sig->raw_end - 1] != '"') {
            err = "meta.signature: raw span mismatch";
            return false;
        }
        std::string zeroed = raw;
        std::memset(zeroed.data() + j_sig->raw_begin + 1, '0', 64);
        const std::string got = sha256_hex(zeroed.data(), zeroed.size());
        if (got != signature_) {
            err = "meta.signature mismatch: expected " + signature_ + ", computed " + got;
            return false;
        }
    }

    // meta.tensor_sha256 & meta.weights_sha256
    const JVal* j_tsha = j_meta->get("tensor_sha256");
    const JVal* j_wsha = j_meta->get("weights_sha256");
    if (!j_tsha || !j_tsha->is_obj()) { err = "meta.tensor_sha256: required object"; return false; }
    if (!j_wsha || !j_wsha->is_str() || !internal::is_hex64(j_wsha->s)) {
        err = "meta.weights_sha256: required 64-char lowercase hex string";
        return false;
    }
    weights_sha256_ = j_wsha->s;
    if (opts.verify_weights_sha256) {
        std::string computed;
        if (!compute_weights_sha256_v2_from_dom(*j_tsha, *j_tensors, computed, err)) return false;
        if (computed != weights_sha256_) {
            err = "meta.weights_sha256 mismatch: expected " + weights_sha256_ + ", computed " + computed;
            return false;
        }
    }

    // meta.source_files
    if (const JVal* j_sf = j_meta->get("source_files")) {
        if (!j_sf->is_obj()) { err = "meta.source_files: must be object"; return false; }
        for (const auto& [fname, finfo] : j_sf->obj) {
            if (!valid_source_filename(fname)) {
                err = "meta.source_files: illegal filename '" + fname + "'";
                return false;
            }
            if (!finfo.is_obj()) { err = "meta.source_files." + fname + ": expected object"; return false; }
            const JVal* jb = finfo.get("bytes");
            const JVal* jh = finfo.get("sha256");
            if (!jb || !jb->is_int() || jb->i < 0 || !jh || !jh->is_str() || !internal::is_hex64(jh->s)) {
                err = "meta.source_files." + fname + ": requires non-negative integer bytes and 64-hex sha256";
                return false;
            }
            source_files_.emplace(fname, FitqSourceFileInfo{static_cast<uint64_t>(jb->i), jh->s});
        }
    }

    // meta.shards
    const JVal* j_shards = j_meta->get("shards");
    if (!j_shards || !j_shards->is_arr() || j_shards->arr.empty()) {
        err = "meta.shards: required non-empty array";
        return false;
    }
    const fs::path base_dir = fs::path(manifest_file).parent_path();
    root_dir_ = base_dir.string();
    manifest_path_ = manifest_file;
    version_ = 2u;
    tile_order_ = TileOrder::InputMajor;

    std::vector<strata::image::StFile> st_headers(j_shards->arr.size());
    shards_.reserve(j_shards->arr.size());
    for (size_t s = 0; s < j_shards->arr.size(); ++s) {
        const JVal& sh = j_shards->arr[s];
        if (!sh.is_obj()) { err = "meta.shards[" + std::to_string(s) + "]: expected object"; return false; }
        const JVal* jf = sh.get("file");
        const JVal* jb = sh.get("bytes");
        const JVal* jdo = sh.get("data_offset");
        const JVal* jh = sh.get("sha256");
        if (!jf || !jf->is_str() || jf->s.empty() || !jb || !jb->is_int() || jb->i <= 0 ||
            !jdo || !jdo->is_int() || jdo->i <= 0 || !jh || !jh->is_str() || !internal::is_hex64(jh->s)) {
            err = "meta.shards[" + std::to_string(s) + "]: malformed shard descriptor";
            return false;
        }
        if (jf->s.find('/') != std::string::npos || jf->s.find('\\') != std::string::npos) {
            err = "meta.shards[" + std::to_string(s) + "].file: must be a plain filename";
            return false;
        }
        FitqShardInfo info;
        info.file = jf->s;
        info.full_path = (base_dir / jf->s).string();
        if (const JVal* jg = sh.get("group"); jg && jg->is_str()) info.group = jg->s;
        info.sha256 = jh->s;
        info.bytes = static_cast<uint64_t>(jb->i);
        info.data_offset = static_cast<uint64_t>(jdo->i);

        std::error_code ec;
        const auto actual_sz = fs::file_size(info.full_path, ec);
        if (ec) {
            err = "missing safetensors shard: " + info.full_path;
            return false;
        }
        if (actual_sz != info.bytes) {
            err = "shard size mismatch for " + info.file + ": disk=" + std::to_string(actual_sz) +
                  " manifest=" + std::to_string(info.bytes);
            return false;
        }
        if (opts.verify_alignment) {
            if ((info.data_offset % kAlignV2) != 0) {
                err = "shard " + info.file + ": data_offset not 256-byte aligned";
                return false;
            }
            if ((info.bytes % kShardAlignV2) != 0) {
                err = "shard " + info.file + ": total file size not 16 KiB aligned";
                return false;
            }
        }
        const std::string st_err = strata::image::st_read_header(info.full_path, st_headers[s]);
        if (!st_err.empty()) {
            err = "safetensors header error in " + info.file + ": " + st_err;
            return false;
        }
        if (st_headers[s].data_start != info.data_offset) {
            err = "shard " + info.file + ": safetensors data_start mismatch";
            return false;
        }
        shards_.push_back(std::move(info));
    }

    // Parse and validate every tensor record in FITQ 2.0
    static const std::set<std::string> kRetiredKinds = {"plain6", "int6row", "packed4row", "nvfp4", "mxfp8"};
    static const std::set<std::string> kForbiddenV2TensorKeys = {"L", "kS", "V", "centre", "s_row_dtype"};

    tensor_order_.reserve(j_tensors->obj.size());
    for (const auto& [tname, rec] : j_tensors->obj) {
        if (!rec.is_obj()) { err = "tensors." + tname + ": expected object"; return false; }
        for (const auto& fk : kForbiddenV2TensorKeys) {
            if (rec.get(fk) != nullptr) {
                err = "tensors." + tname + ": forbidden FITQ 1.0 key '" + fk + "' in FITQ 2.0 manifest";
                return false;
            }
        }
        const JVal* j_kind  = rec.get("kind");
        const JVal* j_layer = rec.get("layer");
        const JVal* j_role  = rec.get("role");
        const JVal* j_shape = rec.get("shape");
        const JVal* j_shard = rec.get("shard");
        const JVal* j_parts = rec.get("parts");
        if (!j_kind || !j_kind->is_str() || !j_layer || !j_layer->is_int() ||
            !j_role || !j_role->is_str() || !j_shape || !j_shape->is_arr() ||
            !j_shard || !j_shard->is_int() || !j_parts || !j_parts->is_obj()) {
            err = "tensors." + tname + ": missing or invalid common fields";
            return false;
        }
        if (kRetiredKinds.count(j_kind->s) != 0) {
            err = "tensors." + tname + ": retired FITQ storage kind '" + j_kind->s + "' refused in v2";
            return false;
        }
        if (j_shard->i < 0 || static_cast<size_t>(j_shard->i) >= shards_.size()) {
            err = "tensors." + tname + ": shard index out of range";
            return false;
        }

        FitqTensor t;
        t.name = tname;
        t.layer = static_cast<int32_t>(j_layer->i);
        t.role = j_role->s;
        t.shard_idx = static_cast<int32_t>(j_shard->i);
        t.tile_order = TileOrder::InputMajor;
        for (const auto& d : j_shape->arr) {
            if (!d.is_int() || d.i < 0) {
                err = "tensors." + tname + ".shape: must contain non-negative integers";
                return false;
            }
            t.shape.push_back(d.i);
        }
        if (const JVal* tsh = j_tsha->get(tname); tsh && tsh->is_str()) {
            t.tensor_sha256 = tsh->s;
        }

        const auto& sh_info = shards_[static_cast<size_t>(t.shard_idx)];
        const auto& st_hdr  = st_headers[static_cast<size_t>(t.shard_idx)];

        auto resolve_part = [&](const std::string& logical, const char* expected_dtype,
                                uint64_t expected_bytes, bool require_256_align, FitqPartLoc& out_loc) -> bool {
            const JVal* p = j_parts->get(logical);
            if (!p || !p->is_str() || p->s.empty()) {
                err = "tensors." + tname + ".parts." + logical + ": missing part";
                return false;
            }
            const auto it = st_hdr.tensors.find(p->s);
            if (it == st_hdr.tensors.end()) {
                err = "tensors." + tname + ".parts." + logical + ": safetensors entry '" + p->s + "' not found in " + sh_info.file;
                return false;
            }
            const auto& st_t = it->second;
            if (expected_dtype != nullptr && st_t.dtype != expected_dtype) {
                err = "tensors." + tname + ".parts." + logical + ": dtype mismatch (got " + st_t.dtype + ", expected " + expected_dtype + ")";
                return false;
            }
            const uint64_t nbytes = st_t.end - st_t.begin;
            if (st_t.end < st_t.begin || nbytes != expected_bytes) {
                err = "tensors." + tname + ".parts." + logical + ": byte size mismatch (got " +
                      std::to_string(nbytes) + ", expected " + std::to_string(expected_bytes) + ")";
                return false;
            }
            const uint64_t abs_off = sh_info.data_offset + st_t.begin;
            if (abs_off + nbytes > sh_info.bytes) {
                err = "tensors." + tname + ".parts." + logical + ": exceeds shard file size";
                return false;
            }
            if (opts.verify_alignment && (require_256_align || nbytes >= kAlignV2) && (abs_off % kAlignV2) != 0) {
                err = "tensors." + tname + ".parts." + logical + ": not 256-byte aligned";
                return false;
            }
            out_loc.shard_idx = t.shard_idx;
            out_loc.file_offset = abs_off;
            out_loc.size = nbytes;
            out_loc.st_name = p->s;
            t.parts_sorted.emplace_back(logical, out_loc);
            return true;
        };

        const std::string& ks = j_kind->s;
        if (ks == "packed") {
            t.kind = FitqKind::Packed;
            static const std::set<std::string> kReq = {
                "kind", "layer", "parts", "role", "shape", "shard",
                "code", "effort", "rot_in", "rot_out", "sign_in", "tile_order", "unit"
            };
            if (!check_exact_keys(rec, kReq, kReq, "tensors." + tname, err)) return false;
            const JVal* j_code = rec.get("code");
            const JVal* j_eff  = rec.get("effort");
            const JVal* j_ri   = rec.get("rot_in");
            const JVal* j_ro   = rec.get("rot_out");
            const JVal* j_si   = rec.get("sign_in");
            const JVal* j_tto  = rec.get("tile_order");
            const JVal* j_unit = rec.get("unit");
            if (!j_code->is_str() || !j_eff->is_str() || !j_ri->is_int() || !j_ro->is_int() ||
                !j_tto->is_str() || j_tto->s != "input_major" || !j_unit->is_number()) {
                err = "tensors." + tname + ": invalid packed metadata";
                return false;
            }
            t.code = strata::quant::fitq::parse_code_v2(j_code->s);
            if (t.code == FitqCode::Unknown) {
                err = "tensors." + tname + ": unsupported or illegal FITQ 1.0 code '" + j_code->s + "' in v2 container";
                return false;
            }
            const FitqCodeSpec* spec = strata::quant::fitq::code_spec(t.code);
            if (!spec) { err = "tensors." + tname + ": missing code spec"; return false; }
            t.effort = j_eff->s;
            t.unit = static_cast<float>(j_unit->as_double());
            if (!std::isfinite(t.unit) || t.unit <= 0.0f) { err = "tensors." + tname + ".unit: must be finite positive"; return false; }
            if (t.shape.size() != 2 || t.shape[0] <= 0 || t.shape[1] <= 0 ||
                (t.shape[0] % 16) != 0 || (t.shape[1] % 16) != 0) {
                err = "tensors." + tname + ".shape: packed shape [N, K] must be positive multiples of 16";
                return false;
            }
            const uint64_t N = static_cast<uint64_t>(t.shape[0]);
            const uint64_t K = static_cast<uint64_t>(t.shape[1]);
            if (j_ri->i < 1 || j_ro->i < 1 || !is_pow2_u64(static_cast<uint64_t>(j_ri->i)) ||
                !is_pow2_u64(static_cast<uint64_t>(j_ro->i)) ||
                (K % static_cast<uint64_t>(j_ri->i)) != 0 || (N % static_cast<uint64_t>(j_ro->i)) != 0) {
                err = "tensors." + tname + ": invalid rot_in/rot_out";
                return false;
            }
            t.rot_in = static_cast<uint32_t>(j_ri->i);
            t.rot_out = static_cast<uint32_t>(j_ro->i);
            if (t.rot_in > 1) {
                if (!j_si->is_str() || j_si->s.empty()) { err = "tensors." + tname + ".sign_in: required when rot_in > 1"; return false; }
                t.sign_in = j_si->s;
            } else if (!j_si->is_null()) {
                err = "tensors." + tname + ".sign_in: must be null when rot_in == 1";
                return false;
            }
            const uint64_t stream_bytes = (N / 16) * (K / 16) * static_cast<uint64_t>(spec->W) * 4ull;
            const uint64_t srow_bytes = N * 4ull;
            if (!resolve_part("streams", "U32", stream_bytes, true, t.streams)) return false;
            if (!resolve_part("s_row", "F32", srow_bytes, true, t.s_row)) return false;
            if (t.rot_out > 1) {
                const uint64_t os_bytes = ((N + 31ull) / 32ull) * 4ull;
                if (!resolve_part("out_signs", "U32", os_bytes, false, t.out_signs)) return false;
            } else if (j_parts->get("out_signs") != nullptr) {
                err = "tensors." + tname + ": unexpected out_signs when rot_out == 1";
                return false;
            }
            if (j_parts->obj.size() != t.parts_sorted.size()) {
                err = "tensors." + tname + ".parts: unexpected extra part";
                return false;
            }
        } else if (ks == "plain8") {
            t.kind = FitqKind::Plain8;
            t.code = FitqCode::Plain8;
            static const std::set<std::string> kReq = {
                "kind", "layer", "parts", "role", "shape", "shard",
                "rot_in", "rot_out", "sign_in"
            };
            if (!check_exact_keys(rec, kReq, kReq, "tensors." + tname, err)) return false;
            const JVal* j_ri = rec.get("rot_in");
            const JVal* j_ro = rec.get("rot_out");
            const JVal* j_si = rec.get("sign_in");
            if (!j_ri->is_int() || !j_ro->is_int()) { err = "tensors." + tname + ": invalid rot_in/rot_out"; return false; }
            if (t.shape.size() != 2 || t.shape[0] <= 0 || t.shape[1] <= 0 ||
                (t.shape[0] % 16) != 0 || (t.shape[1] % 16) != 0) {
                err = "tensors." + tname + ".shape: plain8 shape [N, K] must be positive multiples of 16";
                return false;
            }
            const uint64_t N = static_cast<uint64_t>(t.shape[0]);
            const uint64_t K = static_cast<uint64_t>(t.shape[1]);
            if (j_ri->i < 1 || j_ro->i < 1 || !is_pow2_u64(static_cast<uint64_t>(j_ri->i)) ||
                !is_pow2_u64(static_cast<uint64_t>(j_ro->i)) ||
                (K % static_cast<uint64_t>(j_ri->i)) != 0 || (N % static_cast<uint64_t>(j_ro->i)) != 0) {
                err = "tensors." + tname + ": invalid rot_in/rot_out";
                return false;
            }
            t.rot_in = static_cast<uint32_t>(j_ri->i);
            t.rot_out = static_cast<uint32_t>(j_ro->i);
            if (t.rot_in > 1) {
                if (!j_si->is_str() || j_si->s.empty()) { err = "tensors." + tname + ".sign_in: required when rot_in > 1"; return false; }
                t.sign_in = j_si->s;
            } else if (!j_si->is_null()) {
                err = "tensors." + tname + ".sign_in: must be null when rot_in == 1";
                return false;
            }
            if (!resolve_part("u8", "U8", N * K, true, t.u8)) return false;
            if (!resolve_part("s_row", "F32", N * 4ull, true, t.s_row)) return false;
            if (t.rot_out > 1) {
                const uint64_t os_bytes = ((N + 31ull) / 32ull) * 4ull;
                if (!resolve_part("out_signs", "U32", os_bytes, false, t.out_signs)) return false;
            } else if (j_parts->get("out_signs") != nullptr) {
                err = "tensors." + tname + ": unexpected out_signs when rot_out == 1";
                return false;
            }
            if (j_parts->obj.size() != t.parts_sorted.size()) {
                err = "tensors." + tname + ".parts: unexpected extra part";
                return false;
            }
        } else if (ks == "int8row") {
            t.kind = FitqKind::Int8Row;
            static const std::set<std::string> kReq = {"kind", "layer", "parts", "role", "shape", "shard"};
            if (!check_exact_keys(rec, kReq, kReq, "tensors." + tname, err)) return false;
            if (t.shape.size() != 2 || t.shape[0] < 1 || t.shape[1] < 1) {
                err = "tensors." + tname + ".shape: int8row requires [R, d] with R, d >= 1";
                return false;
            }
            const uint64_t R = static_cast<uint64_t>(t.shape[0]);
            const uint64_t d = static_cast<uint64_t>(t.shape[1]);
            if (!resolve_part("scale", "F16", R * 2ull, true, t.scale)) return false;
            if (!resolve_part("u8", "U8", R * d, true, t.u8)) return false;
            if (j_parts->obj.size() != 2) { err = "tensors." + tname + ".parts: unexpected part"; return false; }
        } else if (ks == "packedrow") {
            t.kind = FitqKind::PackedRow;
            static const std::set<std::string> kReq = {
                "kind", "layer", "parts", "role", "shape", "shard", "code", "effort", "unit"
            };
            if (!check_exact_keys(rec, kReq, kReq, "tensors." + tname, err)) return false;
            const JVal* j_code = rec.get("code");
            const JVal* j_eff  = rec.get("effort");
            const JVal* j_unit = rec.get("unit");
            if (!j_code->is_str() || !j_eff->is_str() || !j_unit->is_number()) {
                err = "tensors." + tname + ": invalid packedrow metadata";
                return false;
            }
            t.code = strata::quant::fitq::parse_code_v2(j_code->s);
            if (t.code == FitqCode::Unknown) {
                err = "tensors." + tname + ": unsupported or illegal FITQ 1.0 code '" + j_code->s + "' in v2 container";
                return false;
            }
            const FitqCodeSpec* spec = strata::quant::fitq::code_spec(t.code);
            if (!spec) { err = "tensors." + tname + ": missing code spec"; return false; }
            t.effort = j_eff->s;
            t.unit = static_cast<float>(j_unit->as_double());
            if (!std::isfinite(t.unit) || t.unit <= 0.0f) { err = "tensors." + tname + ".unit: must be finite positive"; return false; }
            if (t.shape.size() != 2 || t.shape[0] < 1 || t.shape[1] < 1) {
                err = "tensors." + tname + ".shape: packedrow requires [R, d]";
                return false;
            }
            const uint64_t R = static_cast<uint64_t>(t.shape[0]);
            const size_t d = static_cast<size_t>(t.shape[1]);
            const size_t rw = strata::quant::fitq::packedrow_row_words(*spec, d);
            if (rw == 0) {
                err = "tensors." + tname + ".shape: invalid packedrow width " + std::to_string(d) + " for " + spec->name;
                return false;
            }
            if (!resolve_part("scale", "F16", R * 2ull, true, t.scale)) return false;
            if (!resolve_part("streams", "U32", R * static_cast<uint64_t>(rw) * 4ull, true, t.streams)) return false;
            if (j_parts->obj.size() != 2) { err = "tensors." + tname + ".parts: unexpected part"; return false; }
        } else if (ks == "exact") {
            t.kind = FitqKind::Exact;
            static const std::set<std::string> kReq = {"kind", "layer", "parts", "role", "shape", "shard", "dtype"};
            if (!check_exact_keys(rec, kReq, kReq, "tensors." + tname, err)) return false;
            const JVal* j_dt = rec.get("dtype");
            if (!j_dt->is_str()) { err = "tensors." + tname + ".dtype: must be string"; return false; }
            const size_t isz = exact_dtype_itemsize(j_dt->s);
            if (isz == 0) { err = "tensors." + tname + ".dtype: unsupported exact dtype '" + j_dt->s + "'"; return false; }
            t.dtype = j_dt->s;
            uint64_t numel = 1;
            for (int64_t d : t.shape) {
                if (d < 1 || numel > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d)) {
                    err = "tensors." + tname + ".shape: invalid exact shape";
                    return false;
                }
                numel *= static_cast<uint64_t>(d);
            }
            if (!resolve_part("data", t.dtype.c_str(), numel * isz, false, t.data)) return false;
            if (j_parts->obj.size() != 1) { err = "tensors." + tname + ".parts: unexpected part"; return false; }
        } else if (ks == "signs") {
            t.kind = FitqKind::Signs;
            static const std::set<std::string> kReq = {"kind", "layer", "parts", "role", "shape", "shard", "block", "n"};
            if (!check_exact_keys(rec, kReq, kReq, "tensors." + tname, err)) return false;
            const JVal* j_blk = rec.get("block");
            const JVal* j_n   = rec.get("n");
            if (!j_blk->is_int() || !j_n->is_int() || j_n->i < 1 || j_blk->i < 1 ||
                !is_pow2_u64(static_cast<uint64_t>(j_blk->i)) ||
                (static_cast<uint64_t>(j_n->i) % static_cast<uint64_t>(j_blk->i)) != 0 ||
                t.shape.size() != 1 || t.shape[0] != j_n->i) {
                err = "tensors." + tname + ": invalid signs block/n/shape";
                return false;
            }
            t.block = static_cast<uint32_t>(j_blk->i);
            t.n_signs = static_cast<uint64_t>(j_n->i);
            const uint64_t b_bytes = ((t.n_signs + 31ull) / 32ull) * 4ull;
            if (!resolve_part("bits", "U32", b_bytes, false, t.bits)) return false;
            if (j_parts->obj.size() != 1) { err = "tensors." + tname + ".parts: unexpected part"; return false; }
        } else {
            err = "tensors." + tname + ": unknown storage kind '" + ks + "'";
            return false;
        }

        std::sort(t.parts_sorted.begin(), t.parts_sorted.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        tensor_order_.push_back(tname);
        tensors_.emplace(tname, std::move(t));
    }

    // Validate sign_in references exist and match (n == K, block == rot_in), and validate output_mask pairing.
    constexpr std::string_view kPreMaskSuffix = ".pre_mask";
    constexpr std::string_view kOutMaskSuffix = ".output_mask";
    std::set<std::string> pre_mask_stems;
    std::set<std::string> out_mask_stems;
    for (const auto& [tname, t] : tensors_) {
        if ((t.kind == FitqKind::Packed || t.kind == FitqKind::Plain8) && t.rot_in > 1) {
            const FitqTensor* s = find(t.sign_in);
            if (!s || s->kind != FitqKind::Signs || s->n_signs != static_cast<uint64_t>(t.shape[1]) ||
                s->block != t.rot_in) {
                err = "tensors." + tname + ".sign_in: '" + t.sign_in + "' missing or incompatible";
                return false;
            }
        }
        if (tname.size() > kPreMaskSuffix.size() &&
            std::string_view(tname).substr(tname.size() - kPreMaskSuffix.size()) == kPreMaskSuffix) {
            pre_mask_stems.insert(tname.substr(0, tname.size() - kPreMaskSuffix.size()));
        } else if (tname.size() > kOutMaskSuffix.size() &&
                   std::string_view(tname).substr(tname.size() - kOutMaskSuffix.size()) == kOutMaskSuffix) {
            out_mask_stems.insert(tname.substr(0, tname.size() - kOutMaskSuffix.size()));
        }
    }
    if (!has_output_mask_feature) {
        if (!pre_mask_stems.empty() || !out_mask_stems.empty()) {
            err = "output_mask tensors present without \"output_mask\" in meta.required_features";
            return false;
        }
    } else {
        if (pre_mask_stems.empty() || pre_mask_stems != out_mask_stems) {
            err = "meta.required_features \"output_mask\": .pre_mask and .output_mask stems must be non-empty and match 1-to-1";
            return false;
        }
        for (const auto& stem : pre_mask_stems) {
            if (tensors_.find(stem) != tensors_.end()) {
                err = "output_mask collision: both unmasked '" + stem + "' and '" + stem + ".pre_mask' exist";
                return false;
            }
            const std::string pre_name = stem + ".pre_mask";
            const std::string mask_name = stem + ".output_mask";
            auto& pre_t = tensors_.at(pre_name);
            const auto& mask_t = tensors_.at(mask_name);
            if ((pre_t.kind != FitqKind::Packed && pre_t.kind != FitqKind::Plain8) || pre_t.shape.size() != 2) {
                err = "tensors." + pre_name + ": output_mask target must be 2D packed or plain8";
                return false;
            }
            if (mask_t.kind != FitqKind::Exact || mask_t.dtype != "U8" ||
                mask_t.shape.size() != 1 || mask_t.shape[0] != pre_t.shape[0]) {
                err = "tensors." + mask_name + ": must be exact 1D U8 matching output dimension N";
                return false;
            }
            pre_t.output_mask = mask_name;
            masked_stems_.emplace(stem, pre_name);
        }
    }

    if (!map_open_shards(opts.mmap_shards, err)) return false;
    if (opts.verify_all_tensors) {
        if (!verify_all_tensor_sha256(err)) return false;
        std::vector<uint32_t> mask_bits;
        for (const auto& [stem, pre_name] : masked_stems_) {
            (void) stem;
            if (!read_output_mask_bits(tensors_.at(pre_name), mask_bits, err)) return false;
        }
    }
    if (opts.verify_source_files && !verify_source_files(err)) return false;
    return true;
}

bool FitqArchive::has_required_feature(std::string_view feat) const noexcept {
    for (const auto& f : required_features_) {
        if (f == feat) return true;
    }
    return false;
}

const FitqTensor* FitqArchive::find(const std::string& name) const noexcept {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const FitqTensor* FitqArchive::find_canonical(const std::string& name) const noexcept {
    if (const FitqTensor* t = find(name)) return t;
    const auto mit = masked_stems_.find(name);
    if (mit == masked_stems_.end()) return nullptr;
    return find(mit->second);
}

bool FitqArchive::read_output_mask_bits(const FitqTensor& t, std::vector<uint32_t>& out_bits, std::string& err) const {
    out_bits.clear();
    if (t.output_mask.empty()) return true;
    const FitqTensor* mt = find(t.output_mask);
    if (!mt || mt->kind != FitqKind::Exact || mt->dtype != "U8" || mt->shape.size() != 1) {
        err = "invalid companion output_mask tensor '" + t.output_mask + "' for '" + t.name + "'";
        return false;
    }
    const size_t N = static_cast<size_t>(mt->shape[0]);
    std::vector<uint8_t> raw;
    const uint8_t* ptr = nullptr;
    if (!mapped_.empty() && static_cast<size_t>(mt->data.shard_idx) < mapped_.size() &&
        mapped_[static_cast<size_t>(mt->data.shard_idx)]) {
        ptr = part_ptr(mt->data, err);
        if (!ptr) return false;
    } else {
        if (!read_part_bytes(mt->data, raw, err)) return false;
        ptr = raw.data();
    }
    if (mt->data.size != N) {
        err = "output_mask byte length mismatch for '" + mt->name + "'";
        return false;
    }
    out_bits.assign((N + 31u) / 32u, 0u);
    for (size_t i = 0; i < N; ++i) {
        const uint8_t v = ptr[i];
        if (v > 1u) {
            err = "output_mask '" + mt->name + "' contains non-binary value " + std::to_string(v) +
                  " at index " + std::to_string(i);
            out_bits.clear();
            return false;
        }
        if (v == 1u) {
            out_bits[i >> 5] |= (1u << (i & 31u));
        }
    }
    return true;
}

const uint8_t* FitqArchive::part_ptr(const FitqPartLoc& part, std::string& err) const {
    if (!part.present()) {
        err = "FITQ part is empty or absent";
        return nullptr;
    }
    if (static_cast<size_t>(part.shard_idx) >= mapped_.size() || !mapped_[static_cast<size_t>(part.shard_idx)]) {
        err = "FITQ shards are not memory-mapped";
        return nullptr;
    }
    const auto& ms = *mapped_[static_cast<size_t>(part.shard_idx)];
    if (part.file_offset > ms.size || part.size > ms.size - part.file_offset) {
        err = "FITQ part offset out of shard bounds";
        return nullptr;
    }
    return ms.ptr + part.file_offset;
}

bool FitqArchive::read_part(const FitqPartLoc& part, void* dst, std::string& err) const {
    if (!part.present()) {
        err = "FITQ part is empty or absent";
        return false;
    }
    if (static_cast<size_t>(part.shard_idx) >= shards_.size()) {
        err = "FITQ part shard index out of bounds";
        return false;
    }
    if (!mapped_.empty() && static_cast<size_t>(part.shard_idx) < mapped_.size() &&
        mapped_[static_cast<size_t>(part.shard_idx)]) {
        const uint8_t* p = part_ptr(part, err);
        if (!p) return false;
        std::memcpy(dst, p, static_cast<size_t>(part.size));
        return true;
    }
    return read_file_slice(shards_[static_cast<size_t>(part.shard_idx)].full_path,
                           part.file_offset, dst, part.size, err);
}

bool FitqArchive::read_part_bytes(const FitqPartLoc& part, std::vector<uint8_t>& out, std::string& err) const {
    if (!part.present()) {
        err = "FITQ part is empty or absent";
        return false;
    }
    out.resize(static_cast<size_t>(part.size));
    return read_part(part, out.data(), err);
}

bool FitqArchive::verify_tensor_sha256(const std::string& name, std::string& err) const {
    const FitqTensor* t = find(name);
    if (!t) {
        err = "tensor not found: " + name;
        return false;
    }
    if (t->tensor_sha256.empty()) return true;
    Sha256 h;
    std::vector<uint8_t> tmp;
    for (const auto& [pname, loc] : t->parts_sorted) {
        (void) pname;
        if (!mapped_.empty()) {
            const uint8_t* p = part_ptr(loc, err);
            if (!p) return false;
            h.update(p, static_cast<size_t>(loc.size));
        } else {
            if (!read_part_bytes(loc, tmp, err)) return false;
            h.update(tmp.data(), tmp.size());
        }
    }
    const std::string got = h.hex();
    if (got != t->tensor_sha256) {
        err = "tensor_sha256 mismatch for '" + name + "': expected " + t->tensor_sha256 + ", got " + got;
        return false;
    }
    return true;
}

bool FitqArchive::verify_all_tensor_sha256(std::string& err) const {
    for (const auto& name : tensor_order_) {
        if (!verify_tensor_sha256(name, err)) return false;
    }
    return true;
}

bool FitqArchive::verify_source_files(std::string& err) const {
    namespace fs = std::filesystem;
    for (const auto& [fname, info] : source_files_) {
        const fs::path p = fs::path(root_dir_) / fname;
        std::error_code ec;
        const auto actual = fs::file_size(p, ec);
        if (ec) {
            err = "source_files missing: " + p.string();
            return false;
        }
        if (actual != info.bytes) {
            err = "source_files size mismatch for " + fname;
            return false;
        }
        std::string got;
        if (!sha256_file_hex(p.string(), got, err)) return false;
        if (got != info.sha256) {
            err = "source_files sha256 mismatch for " + fname;
            return false;
        }
    }
    return true;
}

bool FitqArchive::decode_tensor_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
    bool apply_mask = false;
    const FitqTensor* t = find(name);
    if (!t) {
        const auto mit = masked_stems_.find(name);
        if (mit != masked_stems_.end()) {
            t = find(mit->second);
            apply_mask = (t != nullptr);
        }
    }
    if (!t) {
        err = "tensor not found: " + name;
        return false;
    }
    auto maybe_apply_mask = [&](size_t N, size_t K) -> bool {
        if (!apply_mask || t->output_mask.empty()) return true;
        std::vector<uint32_t> mask_bits;
        if (!read_output_mask_bits(*t, mask_bits, err)) return false;
        for (size_t r = 0; r < N; ++r) {
            if (((mask_bits[r >> 5] >> (r & 31u)) & 1u) == 0u) {
                std::memset(out.data() + r * K, 0, K * sizeof(float));
            }
        }
        return true;
    };
    if (t->kind == FitqKind::Packed) {
        const FitqCodeSpec* spec = strata::quant::fitq::code_spec(t->code);
        if (!spec) { err = "unsupported code for " + name; return false; }
        const size_t N = static_cast<size_t>(t->shape[0]);
        const size_t K = static_cast<size_t>(t->shape[1]);
        std::vector<uint8_t> s_raw, sr_raw, sin_raw, sout_raw;
        if (!read_part_bytes(t->streams, s_raw, err)) return false;
        if (!read_part_bytes(t->s_row, sr_raw, err)) return false;
        const uint32_t* sign_in_ptr = nullptr;
        const uint32_t* sign_out_ptr = nullptr;
        if (t->rot_in > 1) {
            const FitqTensor* st = find(t->sign_in);
            if (!st || !read_part_bytes(st->bits, sin_raw, err)) return false;
            sign_in_ptr = reinterpret_cast<const uint32_t*>(sin_raw.data());
        }
        if (t->rot_out > 1) {
            if (!read_part_bytes(t->out_signs, sout_raw, err)) return false;
            sign_out_ptr = reinterpret_cast<const uint32_t*>(sout_raw.data());
        }
        std::vector<float> w_tilde(N * K);
        const auto* s_fp32 = reinterpret_cast<const float*>(sr_raw.data());
        if (!strata::quant::fitq::decode_packed_matrix_rotated_f32(
                *spec, reinterpret_cast<const uint32_t*>(s_raw.data()), s_fp32, t->unit,
                t->tile_order, N, K, w_tilde.data())) {
            err = "failed to decode packed tensor " + name;
            return false;
        }
        out.resize(N * K);
        if (!strata::quant::fitq::unrotate_matrix_f32(
                w_tilde.data(), N, K, t->rot_in, sign_in_ptr, t->rot_out, sign_out_ptr, out.data())) {
            err = "failed to unrotate packed tensor " + name;
            return false;
        }
        return maybe_apply_mask(N, K);
    }
    if (t->kind == FitqKind::Plain8) {
        const size_t N = static_cast<size_t>(t->shape[0]);
        const size_t K = static_cast<size_t>(t->shape[1]);
        std::vector<uint8_t> u8_raw, sr_raw, sin_raw, sout_raw;
        if (!read_part_bytes(t->u8, u8_raw, err)) return false;
        if (!read_part_bytes(t->s_row, sr_raw, err)) return false;
        const uint32_t* sign_in_ptr = nullptr;
        const uint32_t* sign_out_ptr = nullptr;
        if (t->rot_in > 1) {
            const FitqTensor* st = find(t->sign_in);
            if (!st || !read_part_bytes(st->bits, sin_raw, err)) return false;
            sign_in_ptr = reinterpret_cast<const uint32_t*>(sin_raw.data());
        }
        if (t->rot_out > 1) {
            if (!read_part_bytes(t->out_signs, sout_raw, err)) return false;
            sign_out_ptr = reinterpret_cast<const uint32_t*>(sout_raw.data());
        }
        std::vector<float> w_tilde(N * K);
        const auto* s_fp32 = reinterpret_cast<const float*>(sr_raw.data());
        if (!strata::quant::fitq::decode_plain8_matrix_rotated_f32(
                u8_raw.data(), s_fp32, N, K, w_tilde.data())) {
            err = "failed to decode plain8 tensor " + name;
            return false;
        }
        out.resize(N * K);
        if (!strata::quant::fitq::unrotate_matrix_f32(
                w_tilde.data(), N, K, t->rot_in, sign_in_ptr, t->rot_out, sign_out_ptr, out.data())) {
            err = "failed to unrotate plain8 tensor " + name;
            return false;
        }
        return maybe_apply_mask(N, K);
    }
    if (t->kind == FitqKind::Int8Row) {
        const size_t R = static_cast<size_t>(t->shape[0]);
        const size_t d = static_cast<size_t>(t->shape[1]);
        std::vector<uint8_t> u8_raw, sc_raw;
        if (!read_part_bytes(t->u8, u8_raw, err)) return false;
        if (!read_part_bytes(t->scale, sc_raw, err)) return false;
        const auto* scales = reinterpret_cast<const uint16_t*>(sc_raw.data());
        out.resize(R * d);
        for (size_t r = 0; r < R; ++r) {
            strata::quant::fitq::decode_int8row_f32(u8_raw.data() + r * d, scales[r], d, out.data() + r * d);
        }
        return true;
    }
    if (t->kind == FitqKind::PackedRow) {
        const FitqCodeSpec* spec = strata::quant::fitq::code_spec(t->code);
        if (!spec) { err = "unsupported packedrow code for " + name; return false; }
        const size_t R = static_cast<size_t>(t->shape[0]);
        const size_t d = static_cast<size_t>(t->shape[1]);
        const size_t rw = strata::quant::fitq::packedrow_row_words(*spec, d);
        std::vector<uint8_t> st_raw, sc_raw;
        if (!read_part_bytes(t->streams, st_raw, err)) return false;
        if (!read_part_bytes(t->scale, sc_raw, err)) return false;
        const auto* words = reinterpret_cast<const uint32_t*>(st_raw.data());
        const auto* scales = reinterpret_cast<const uint16_t*>(sc_raw.data());
        out.resize(R * d);
        for (size_t r = 0; r < R; ++r) {
            if (!strata::quant::fitq::decode_packedrow_f32(
                    *spec, words + r * rw, scales[r], t->unit, d, out.data() + r * d)) {
                err = "packedrow pad-bit or decode error in " + name + " row " + std::to_string(r);
                return false;
            }
        }
        return true;
    }
    if (t->kind == FitqKind::Exact) {
        std::vector<uint8_t> raw;
        if (!read_part_bytes(t->data, raw, err)) return false;
        const size_t isz = exact_dtype_itemsize(t->dtype);
        if (isz == 0 || (raw.size() % isz) != 0) { err = "invalid exact dtype/size for " + name; return false; }
        const size_t n = raw.size() / isz;
        out.resize(n);
        if (t->dtype == "F32") {
            std::memcpy(out.data(), raw.data(), raw.size());
        } else if (t->dtype == "BF16") {
            const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
        } else if (t->dtype == "F16") {
            const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = strata::quant::fitq::f16_to_f32(p[i]);
        } else if (t->dtype == "F64") {
            const auto* p = reinterpret_cast<const double*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (t->dtype == "F8_E4M3") {
            for (size_t i = 0; i < n; ++i) out[i] = f8_e4m3_to_f32(raw[i]);
        } else if (t->dtype == "F8_E5M2") {
            for (size_t i = 0; i < n; ++i) out[i] = f8_e5m2_to_f32(raw[i]);
        } else if (t->dtype == "BOOL" || t->dtype == "U8") {
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(raw[i]);
        } else if (t->dtype == "I8") {
            const auto* p = reinterpret_cast<const int8_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (t->dtype == "U16") {
            const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (t->dtype == "I16") {
            const auto* p = reinterpret_cast<const int16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (t->dtype == "U32") {
            const auto* p = reinterpret_cast<const uint32_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (t->dtype == "I32") {
            const auto* p = reinterpret_cast<const int32_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (t->dtype == "U64") {
            const auto* p = reinterpret_cast<const uint64_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (t->dtype == "I64") {
            const auto* p = reinterpret_cast<const int64_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else {
            err = "unsupported exact dtype " + t->dtype;
            return false;
        }
        return true;
    }
    err = "decode_tensor_f32 unsupported for signs tensor " + name;
    return false;
}

// ---- Model-Agnostic FitqRowTable (int8row & packedrow, mmap or O_DIRECT) ----
struct FitqRowTable::Impl {
    struct Segment {
        uint64_t row_begin = 0;
        uint64_t row_count = 0;
        std::string file_path;
        uint64_t data_offset = 0;
        size_t row_bytes = 0;
        const uint8_t* mmap_data = nullptr;
        FitqCode code = FitqCode::Unknown;
        std::string exact_dtype;
        float unit = 1.0f;
        std::vector<uint16_t> scales_fp16;
        size_t direct_idx = SIZE_MAX;
        uint32_t direct_align = 4096;
    };

    static bool decode_exact_row_f32(const uint8_t* raw, const std::string& dtype, size_t dim, float* out) noexcept {
        if (dtype == "BF16") {
            const auto* p = reinterpret_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < dim; ++i) out[i] = bf16_to_f32(p[i]);
            return true;
        }
        if (dtype == "F16") {
            const auto* p = reinterpret_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < dim; ++i) out[i] = strata::quant::fitq::f16_to_f32(p[i]);
            return true;
        }
        if (dtype == "F32") {
            std::memcpy(out, raw, dim * sizeof(float));
            return true;
        }
        if (dtype == "F8_E4M3") {
            for (size_t i = 0; i < dim; ++i) out[i] = f8_e4m3_to_f32(raw[i]);
            return true;
        }
        if (dtype == "F8_E5M2") {
            for (size_t i = 0; i < dim; ++i) out[i] = f8_e5m2_to_f32(raw[i]);
            return true;
        }
        return false;
    }

    bool decode_row_f32(const Segment& seg, uint64_t local, const uint8_t* raw, float* out, std::string& err) const {
        if (kind == FitqKind::Exact) {
            if (!decode_exact_row_f32(raw, seg.exact_dtype, row_dim, out)) {
                err = "FitqRowTable: exact row decode failed";
                return false;
            }
            return true;
        }
        if (kind == FitqKind::Int8Row) {
            const uint16_t sc = seg.scales_fp16[static_cast<size_t>(local)];
            strata::quant::fitq::decode_int8row_f32(raw, sc, row_dim, out);
            return true;
        }
        const uint16_t sc = seg.scales_fp16[static_cast<size_t>(local)];
        const FitqCodeSpec* spec = strata::quant::fitq::code_spec(seg.code);
        if (!spec || !strata::quant::fitq::decode_packedrow_f32(
                         *spec, reinterpret_cast<const uint32_t*>(raw), sc, seg.unit, row_dim, out)) {
            err = "FitqRowTable: packedrow decode failed";
            return false;
        }
        return true;
    }

    const Segment* find_seg(uint64_t row_idx) const noexcept {
        if (row_idx >= total_rows || segments.empty()) return nullptr;
        auto it = std::upper_bound(
            segments.begin(), segments.end(), row_idx,
            [](uint64_t r, const Segment& s) { return r < s.row_begin; });
        if (it == segments.begin()) return nullptr;
        --it;
        if (row_idx >= it->row_begin && row_idx < it->row_begin + it->row_count) return &(*it);
        return nullptr;
    }

    static constexpr size_t kWaveMax = 1024;
    static constexpr uint64_t kEmptyTag = ~0ull;

    bool open = false;
    FitqKind kind = FitqKind::Unknown;
    FitqTableIoMode io_mode = FitqTableIoMode::Mmap;
    std::string exact_dtype;
    size_t row_dim = 0;
    size_t uniform_row_bytes = 0;
    uint64_t total_rows = 0;
    std::vector<Segment> segments;
    std::vector<std::unique_ptr<FitqArchive::MappedShard>> owned_maps;
    std::vector<std::unique_ptr<strata::platform::DirectFile>> direct_files;

    struct DirectMiss {
        uint64_t row_idx = 0;
        const Segment* seg = nullptr;
        uint64_t local = 0;
        size_t first_out = 0;
    };

    // Flat open-addressing dedup map (reused across calls, zero per-entry heap allocations).
    bool dedup_insert_or_find(uint64_t key, uint32_t out_idx, uint32_t& existing_out) const {
        const size_t mask = dedup_keys.size() - 1u;
        size_t pos = static_cast<size_t>((key * 0x9E3779B97F4A7C15ull) >> dedup_shift) & mask;
        for (;;) {
            const uint64_t k = dedup_keys[pos];
            if (k == kEmptyTag) {
                dedup_keys[pos] = key;
                dedup_vals[pos] = out_idx;
                return false;
            }
            if (k == key) {
                existing_out = dedup_vals[pos];
                return true;
            }
            pos = (pos + 1u) & mask;
        }
    }

    void dedup_reset(size_t expected) const {
        size_t cap = 64u;
        while (cap < expected * 2u) cap <<= 1;
        uint32_t bits = 0u;
        for (size_t s = cap; s > 1u; s >>= 1) ++bits;
        dedup_shift = 64u - bits;
        dedup_keys.assign(cap, kEmptyTag);
        dedup_vals.resize(cap);
    }

    // Continuous sliding-window multi-file O_DIRECT reader (keeps every active shard queue full without wave drains).
    template <typename OnRowFn>
    bool drain_misses_direct(const std::vector<DirectMiss>& misses, OnRowFn&& on_row, std::string& err) const {
        if (misses.empty()) return true;
        const size_t n_files = direct_files.size();
        auto* slab = static_cast<uint8_t*>(slab_buf);
        const bool use_cache = (cache_slots > 0);
        const size_t rb = uniform_row_bytes;

        const size_t n_slots = std::min<size_t>(kWaveMax, misses.size());
        std::vector<uint32_t> free_slots(n_slots);
        for (size_t i = 0; i < n_slots; ++i) free_slots[i] = static_cast<uint32_t>(n_slots - 1u - i);
        std::vector<size_t> slot_miss(n_slots, 0);
        std::vector<size_t> slot_inner(n_slots, 0);
        std::vector<size_t> file_inflight(n_files, 0);
        std::vector<strata::platform::Completion> comps(64);

        size_t next_miss = 0;
        size_t total_inflight = 0;
        uint32_t empty_polls = 0;

        auto handle_comp = [&](const strata::platform::Completion& c, size_t fi) -> bool {
            if (c.tag == strata::platform::DirectFile::WAKE_TAG) return true;
            if (!c.ok || c.tag >= n_slots) {
                err = "FitqRowTable: DirectFile read failed";
                return false;
            }
            const uint32_t sl = static_cast<uint32_t>(c.tag);
            const auto& m = misses[slot_miss[sl]];
            const size_t inner = slot_inner[sl];
            if (c.bytes < inner + m.seg->row_bytes) {
                err = "FitqRowTable: short direct read";
                return false;
            }
            const uint8_t* raw = slab + static_cast<size_t>(sl) * slab_stride + inner;
            if (use_cache && m.seg->row_bytes == rb) {
                const size_t cslot = static_cast<size_t>((m.row_idx * 0x9E3779B97F4A7C15ull) >> cache_shift);
                cache_tags[cslot] = m.row_idx;
                std::memcpy(cache_raw.data() + cslot * rb, raw, rb);
            }
            if (!on_row(m, raw, err)) return false;
            free_slots.push_back(sl);
            --file_inflight[fi];
            --total_inflight;
            return true;
        };

        while (next_miss < misses.size() || total_inflight > 0) {
            while (next_miss < misses.size() && !free_slots.empty()) {
                const uint32_t sl = free_slots.back();
                free_slots.pop_back();
                const auto& m = misses[next_miss];
                const uint64_t abs_off = m.seg->data_offset + m.local * m.seg->row_bytes;
                const uint64_t align = m.seg->direct_align;
                const uint64_t aligned_off = abs_off & ~(align - 1ull);
                const size_t inner = static_cast<size_t>(abs_off - aligned_off);
                const uint64_t aligned_len =
                    ((static_cast<uint64_t>(inner) + m.seg->row_bytes + align - 1ull) / align) * align;
                slot_miss[sl] = next_miss;
                slot_inner[sl] = inner;
                void* buf = slab + static_cast<size_t>(sl) * slab_stride;
                if (!direct_files[m.seg->direct_idx]->submit(
                        aligned_off, buf, static_cast<uint32_t>(aligned_len), sl, err)) {
                    return false;
                }
                ++file_inflight[m.seg->direct_idx];
                ++total_inflight;
                ++next_miss;
            }

            size_t got_any = 0;
            size_t busiest_fi = 0;
            size_t busiest_n = 0;
            for (size_t fi = 0; fi < n_files; ++fi) {
                if (file_inflight[fi] == 0) continue;
                if (file_inflight[fi] > busiest_n) {
                    busiest_n = file_inflight[fi];
                    busiest_fi = fi;
                }
                const int n = direct_files[fi]->wait(comps.data(), static_cast<int>(comps.size()), 0);
                if (n < 0) {
                    err = "FitqRowTable: DirectFile wait error";
                    return false;
                }
                for (int k = 0; k < n; ++k) {
                    if (!handle_comp(comps[k], fi)) return false;
                    ++got_any;
                }
            }

            if (got_any > 0) {
                empty_polls = 0;
            } else if (total_inflight > 0) {
                if (n_files == 1u) {
                    const int n = direct_files[busiest_fi]->wait(comps.data(), static_cast<int>(comps.size()), -1);
                    if (n < 0) {
                        err = "FitqRowTable: DirectFile wait error";
                        return false;
                    }
                    for (int k = 0; k < n; ++k) {
                        if (!handle_comp(comps[k], busiest_fi)) return false;
                    }
                } else if (++empty_polls < 256u) {
                    std::this_thread::yield();
                } else {
                    empty_polls = 0;
                    const int n = direct_files[busiest_fi]->wait(comps.data(), static_cast<int>(comps.size()), 1);
                    if (n < 0) {
                        err = "FitqRowTable: DirectFile wait error";
                        return false;
                    }
                    for (int k = 0; k < n; ++k) {
                        if (!handle_comp(comps[k], busiest_fi)) return false;
                    }
                }
            }
        }
        return true;
    }

    void run_prefetch_loop() {
        std::vector<uint64_t> batch;
        std::vector<DirectMiss> misses;
        std::string ignored_err;
        for (;;) {
            batch.clear();
            {
                std::unique_lock<std::mutex> lk(pf_mu);
                pf_cv.wait(lk, [&]() { return pf_stop || !pf_queue.empty(); });
                if (pf_stop) break;
                // Coalesce all queued token prefetches into one parallel O_DIRECT batch.
                while (!pf_queue.empty() && batch.size() < kWaveMax) {
                    auto& front = pf_queue.front();
                    batch.insert(batch.end(), front.begin(), front.end());
                    pf_queue.pop_front();
                }
            }
            std::lock_guard<std::mutex> iolk(io_mu);
            if (!open || io_mode != FitqTableIoMode::Direct || cache_slots == 0) continue;
            misses.clear();
            misses.reserve(batch.size());
            const size_t rb = uniform_row_bytes;
            for (uint64_t r : batch) {
                const Segment* seg = find_seg(r);
                if (!seg || seg->direct_idx >= direct_files.size() || seg->row_bytes != rb) continue;
                const size_t cslot = static_cast<size_t>((r * 0x9E3779B97F4A7C15ull) >> cache_shift);
                if (cache_tags[cslot] == r) continue;
                misses.push_back(DirectMiss{r, seg, r - seg->row_begin, 0});
            }
            if (!misses.empty()) {
                (void)drain_misses_direct(
                    misses,
                    [](const DirectMiss&, const uint8_t*, std::string&) { return true; },
                    ignored_err);
            }
        }
    }

    void stop_prefetch_thread() {
        {
            std::lock_guard<std::mutex> lk(pf_mu);
            pf_stop = true;
            pf_queue.clear();
        }
        pf_cv.notify_all();
        if (pf_thread.joinable()) pf_thread.join();
        pf_stop = false;
    }

    // Reusable aligned staging slab & direct-mapped in-RAM row cache for Direct mode (protected by io_mu).
    mutable std::mutex io_mu;
    void* slab_buf = nullptr;
    size_t slab_stride = 0;
    size_t cache_slots = 0;   // power of 2 when enabled
    uint32_t cache_shift = 0;
    mutable std::vector<uint64_t> cache_tags;
    mutable std::vector<uint8_t> cache_raw;
    mutable std::vector<uint64_t> dedup_keys;
    mutable std::vector<uint32_t> dedup_vals;
    mutable uint32_t dedup_shift = 0;

    // Background async prefetch queue & thread for Direct mode (eliminates decode NVMe stalls).
    mutable std::mutex pf_mu;
    mutable std::condition_variable pf_cv;
    mutable std::deque<std::vector<uint64_t>> pf_queue;
    mutable std::thread pf_thread;
    mutable bool pf_stop = false;
};

FitqRowTable::FitqRowTable() : impl_(std::make_unique<Impl>()) {}
FitqRowTable::~FitqRowTable() { close(); }

void FitqRowTable::close() {
    if (!impl_) return;
    impl_->stop_prefetch_thread();
    std::lock_guard<std::mutex> lk(impl_->io_mu);
    if (impl_->slab_buf) {
        strata::platform::DirectFile::free_aligned(impl_->slab_buf);
        impl_->slab_buf = nullptr;
    }
    impl_->slab_stride = 0;
    impl_->cache_slots = 0;
    impl_->cache_tags.clear();
    impl_->cache_raw.clear();
    impl_->dedup_keys.clear();
    impl_->dedup_vals.clear();
    impl_->open = false;
    impl_->kind = FitqKind::Unknown;
    impl_->exact_dtype.clear();
    impl_->row_dim = 0;
    impl_->uniform_row_bytes = 0;
    impl_->total_rows = 0;
    impl_->segments.clear();
    impl_->direct_files.clear();
    impl_->owned_maps.clear();
}

bool FitqRowTable::is_open() const noexcept { return impl_ && impl_->open; }
uint64_t FitqRowTable::total_rows() const noexcept { return impl_ ? impl_->total_rows : 0; }
size_t FitqRowTable::row_dim() const noexcept { return impl_ ? impl_->row_dim : 0; }
size_t FitqRowTable::row_bytes() const noexcept { return impl_ ? impl_->uniform_row_bytes : 0; }
FitqKind FitqRowTable::kind() const noexcept { return impl_ ? impl_->kind : FitqKind::Unknown; }
FitqTableIoMode FitqRowTable::io_mode() const noexcept { return impl_ ? impl_->io_mode : FitqTableIoMode::Mmap; }
const std::string& FitqRowTable::exact_dtype() const noexcept {
    static const std::string kEmpty;
    return impl_ ? impl_->exact_dtype : kEmpty;
}

bool FitqRowTable::open(const FitqArchive& archive, const std::vector<std::string>& tensor_names,
                        FitqTableIoMode io_mode, std::string& err) {
    close();
    if (!archive.is_open() || tensor_names.empty()) {
        err = "FitqRowTable::open: archive not open or empty tensor list";
        return false;
    }

    impl_->io_mode = io_mode;
    std::unordered_map<std::string, const uint8_t*> mapped_by_path;
    std::unordered_map<std::string, size_t> direct_by_path;
    uint64_t cursor = 0;
    size_t max_read_stride = 4096;
    bool row_bytes_uniform = true;

    for (const auto& name : tensor_names) {
        const FitqTensor* t = archive.find(name);
        if (!t) {
            err = "FitqRowTable: tensor not found: " + name;
            close();
            return false;
        }
        if (t->kind != FitqKind::Int8Row && t->kind != FitqKind::PackedRow && t->kind != FitqKind::Exact) {
            err = "FitqRowTable: tensor '" + name + "' is not int8row, packedrow, or exact";
            close();
            return false;
        }
        if (t->shape.size() != 2 || t->shape[0] < 1 || t->shape[1] < 1) {
            err = "FitqRowTable: invalid shape on '" + name + "'";
            close();
            return false;
        }
        const uint64_t rows = static_cast<uint64_t>(t->shape[0]);
        const size_t dim = static_cast<size_t>(t->shape[1]);
        if (impl_->row_dim == 0) {
            impl_->row_dim = dim;
            impl_->kind = t->kind;
        } else if (impl_->row_dim != dim || impl_->kind != t->kind) {
            err = "FitqRowTable: inconsistent row_dim or kind across table shards";
            close();
            return false;
        }

        const FitqPartLoc& data_loc = (t->kind == FitqKind::Exact)
                                          ? t->data
                                          : ((t->kind == FitqKind::Int8Row) ? t->u8 : t->streams);
        if (!data_loc.present() || (t->kind != FitqKind::Exact && !t->scale.present())) {
            err = "FitqRowTable: missing data or scale part on '" + name + "'";
            close();
            return false;
        }

        Impl::Segment seg;
        seg.row_begin = cursor;
        seg.row_count = rows;
        seg.file_path = archive.shards()[static_cast<size_t>(data_loc.shard_idx)].full_path;
        seg.data_offset = data_loc.file_offset;
        seg.code = t->code;
        seg.exact_dtype = t->dtype;
        seg.unit = t->unit;
        if (t->kind == FitqKind::Exact) {
            const size_t isz = exact_dtype_itemsize(t->dtype);
            if (isz == 0 || (t->dtype != "BF16" && t->dtype != "F16" && t->dtype != "F32" &&
                             t->dtype != "F8_E4M3" && t->dtype != "F8_E5M2")) {
                err = "FitqRowTable: unsupported exact table dtype '" + t->dtype + "'";
                close();
                return false;
            }
            if (impl_->exact_dtype.empty()) impl_->exact_dtype = t->dtype;
            else if (impl_->exact_dtype != t->dtype) impl_->exact_dtype = "MIXED";
            seg.row_bytes = dim * isz;
        } else if (t->kind == FitqKind::Int8Row) {
            seg.row_bytes = dim;
        } else {
            const FitqCodeSpec* spec = strata::quant::fitq::code_spec(t->code);
            if (!spec) { err = "FitqRowTable: invalid packedrow code"; close(); return false; }
            seg.row_bytes = strata::quant::fitq::packedrow_row_words(*spec, dim) * 4u;
        }

        if (t->kind != FitqKind::Exact) {
            // Load compact FP16 row scales into RAM (2 B per row)
            seg.scales_fp16.resize(static_cast<size_t>(rows));
            if (!archive.read_part(t->scale, seg.scales_fp16.data(), err)) {
                close();
                return false;
            }
        }

        if (impl_->uniform_row_bytes == 0) {
            impl_->uniform_row_bytes = seg.row_bytes;
        } else if (impl_->uniform_row_bytes != seg.row_bytes) {
            row_bytes_uniform = false;
        }

        if (io_mode == FitqTableIoMode::Direct) {
            auto dit = direct_by_path.find(seg.file_path);
            if (dit == direct_by_path.end()) {
                auto df = std::make_unique<strata::platform::DirectFile>();
                if (!df->open(seg.file_path, err)) {
                    close();
                    return false;
                }
                const size_t idx = impl_->direct_files.size();
                impl_->direct_files.push_back(std::move(df));
                dit = direct_by_path.emplace(seg.file_path, idx).first;
            }
            seg.direct_idx = dit->second;
            seg.direct_align = impl_->direct_files[seg.direct_idx]->sector_alignment();
            const size_t worst = static_cast<size_t>(
                ((seg.row_bytes + 2ull * seg.direct_align - 1ull) / seg.direct_align) * seg.direct_align);
            if (worst > max_read_stride) max_read_stride = worst;
        } else {
            auto it = mapped_by_path.find(seg.file_path);
            if (it == mapped_by_path.end()) {
                auto ms = std::make_unique<FitqArchive::MappedShard>();
                if (!ms->map_file(seg.file_path, 0, err)) {
                    close();
                    return false;
                }
                const uint8_t* base = ms->ptr;
                impl_->owned_maps.push_back(std::move(ms));
                it = mapped_by_path.emplace(seg.file_path, base).first;
            }
            seg.mmap_data = it->second + seg.data_offset;
        }

        cursor += rows;
        impl_->segments.push_back(std::move(seg));
    }

    if (io_mode == FitqTableIoMode::Direct) {
        impl_->slab_stride = max_read_stride;
        impl_->slab_buf = strata::platform::DirectFile::alloc_aligned(Impl::kWaveMax * impl_->slab_stride);
        if (!impl_->slab_buf) {
            close();
            err = "FitqRowTable: failed to allocate aligned I/O staging slab";
            return false;
        }
        // Bounded direct-mapped in-RAM row cache (up to 1M rows matching Tundra's --ple-row-cache default).
        if (row_bytes_uniform && impl_->uniform_row_bytes > 0 && cursor > 1024) {
            size_t slots = (impl_->uniform_row_bytes <= 512) ? (1u << 20) : (1u << 16);  // 1,048,576 or 65,536
            while (slots > 1024 && slots > cursor) slots >>= 1;
            uint32_t bits = 0;
            for (size_t s = slots; s > 1; s >>= 1) ++bits;
            impl_->cache_slots = slots;
            impl_->cache_shift = 64u - bits;
            impl_->cache_tags.assign(slots, Impl::kEmptyTag);
            impl_->cache_raw.resize(slots * impl_->uniform_row_bytes);
        }
    }

    impl_->total_rows = cursor;
    impl_->open = true;
    return true;
}

bool FitqRowTable::read_row_f32(uint64_t row_idx, float* out_f32, std::string& err) const {
    return read_rows_f32(&row_idx, 1, out_f32, err);
}

bool FitqRowTable::read_rows_f32(const uint64_t* row_indices, size_t count, float* out_f32, std::string& err) const {
    if (!is_open()) {
        err = "FitqRowTable is not open";
        return false;
    }
    if (count == 0) return true;
    if (row_indices == nullptr || out_f32 == nullptr) {
        err = "FitqRowTable: null buffer";
        return false;
    }

    const size_t dim = impl_->row_dim;

    if (impl_->io_mode == FitqTableIoMode::Mmap) {
        for (size_t i = 0; i < count; ++i) {
            const Impl::Segment* seg = impl_->find_seg(row_indices[i]);
            if (!seg) {
                err = "FitqRowTable: row index out of range: " + std::to_string(row_indices[i]);
                return false;
            }
            const uint64_t local = row_indices[i] - seg->row_begin;
            const uint8_t* raw = seg->mmap_data + local * seg->row_bytes;
            if (!impl_->decode_row_f32(*seg, local, raw, out_f32 + i * dim, err)) return false;
        }
        return true;
    }

    // Direct I/O batch path:
    //   1) Serve hot rows directly from the bounded direct-mapped RAM row cache.
    //   2) Deduplicate cache misses via a flat open-addressing hash table (zero heap node allocs).
    //   3) Drain misses with a continuous sliding window across all active DirectFiles (no wave-drain stalls).
    {
        std::lock_guard<std::mutex> plk(impl_->pf_mu);
        impl_->pf_queue.clear();
    }
    std::lock_guard<std::mutex> lk(impl_->io_mu);

    const bool use_cache = (impl_->cache_slots > 0);
    const size_t rb = impl_->uniform_row_bytes;

    struct DupCopy {
        size_t dst_out = 0;
        size_t src_out = 0;
    };

    std::vector<Impl::DirectMiss> misses;
    std::vector<DupCopy> dups;
    const bool do_dedup = (count >= 16);
    if (do_dedup) {
        misses.reserve(count / 2 + 16);
        impl_->dedup_reset(count);
    } else {
        misses.reserve(count);
    }

    for (size_t i = 0; i < count; ++i) {
        const uint64_t r = row_indices[i];
        const Impl::Segment* seg = impl_->find_seg(r);
        if (!seg || seg->direct_idx >= impl_->direct_files.size()) {
            err = "FitqRowTable: row index out of range: " + std::to_string(r);
            return false;
        }
        const uint64_t local = r - seg->row_begin;
        if (use_cache) {
            const size_t slot = static_cast<size_t>((r * 0x9E3779B97F4A7C15ull) >> impl_->cache_shift);
            if (impl_->cache_tags[slot] == r) {
                if (!impl_->decode_row_f32(*seg, local, impl_->cache_raw.data() + slot * rb, out_f32 + i * dim, err)) {
                    return false;
                }
                continue;
            }
        }
        if (do_dedup) {
            uint32_t prev_out = 0;
            if (impl_->dedup_insert_or_find(r, static_cast<uint32_t>(i), prev_out)) {
                dups.push_back(DupCopy{i, prev_out});
                continue;
            }
        }
        misses.push_back(Impl::DirectMiss{r, seg, local, i});
    }

    if (!impl_->drain_misses_direct(
            misses,
            [&](const Impl::DirectMiss& m, const uint8_t* raw, std::string& e) -> bool {
                return impl_->decode_row_f32(*m.seg, m.local, raw, out_f32 + m.first_out * dim, e);
            },
            err)) {
        return false;
    }

    for (const auto& d : dups) {
        std::memcpy(out_f32 + d.dst_out * dim, out_f32 + d.src_out * dim, dim * sizeof(float));
    }
    return true;
}

bool FitqRowTable::read_rows_raw(const uint64_t* row_indices, size_t count, uint8_t* out_raw, std::string& err) const {
    if (!is_open()) {
        err = "FitqRowTable is not open";
        return false;
    }
    if (count == 0) return true;
    const size_t rb = impl_->uniform_row_bytes;
    if (row_indices == nullptr || out_raw == nullptr || rb == 0) {
        err = "FitqRowTable::read_rows_raw: null buffer or non-uniform row bytes";
        return false;
    }

    if (impl_->io_mode == FitqTableIoMode::Mmap) {
        for (size_t i = 0; i < count; ++i) {
            const Impl::Segment* seg = impl_->find_seg(row_indices[i]);
            if (!seg || seg->row_bytes != rb) {
                err = "FitqRowTable: row index out of range: " + std::to_string(row_indices[i]);
                return false;
            }
            const uint64_t local = row_indices[i] - seg->row_begin;
            std::memcpy(out_raw + i * rb, seg->mmap_data + local * rb, rb);
        }
        return true;
    }

    {
        std::lock_guard<std::mutex> plk(impl_->pf_mu);
        impl_->pf_queue.clear();
    }
    std::lock_guard<std::mutex> lk(impl_->io_mu);
    const bool use_cache = (impl_->cache_slots > 0);

    struct DupCopy {
        size_t dst_out = 0;
        size_t src_out = 0;
    };

    std::vector<Impl::DirectMiss> misses;
    std::vector<DupCopy> dups;
    const bool do_dedup = (count >= 16);
    if (do_dedup) {
        misses.reserve(count / 2 + 16);
        impl_->dedup_reset(count);
    } else {
        misses.reserve(count);
    }

    for (size_t i = 0; i < count; ++i) {
        const uint64_t r = row_indices[i];
        const Impl::Segment* seg = impl_->find_seg(r);
        if (!seg || seg->direct_idx >= impl_->direct_files.size() || seg->row_bytes != rb) {
            err = "FitqRowTable: row index out of range: " + std::to_string(r);
            return false;
        }
        const uint64_t local = r - seg->row_begin;
        if (use_cache) {
            const size_t slot = static_cast<size_t>((r * 0x9E3779B97F4A7C15ull) >> impl_->cache_shift);
            if (impl_->cache_tags[slot] == r) {
                std::memcpy(out_raw + i * rb, impl_->cache_raw.data() + slot * rb, rb);
                continue;
            }
        }
        if (do_dedup) {
            uint32_t prev_out = 0;
            if (impl_->dedup_insert_or_find(r, static_cast<uint32_t>(i), prev_out)) {
                dups.push_back(DupCopy{i, prev_out});
                continue;
            }
        }
        misses.push_back(Impl::DirectMiss{r, seg, local, i});
    }

    if (!impl_->drain_misses_direct(
            misses,
            [&](const Impl::DirectMiss& m, const uint8_t* raw, std::string&) -> bool {
                std::memcpy(out_raw + m.first_out * rb, raw, rb);
                return true;
            },
            err)) {
        return false;
    }

    for (const auto& d : dups) {
        std::memcpy(out_raw + d.dst_out * rb, out_raw + d.src_out * rb, rb);
    }
    return true;
}

void FitqRowTable::prefetch_rows_async(const uint64_t* row_indices, size_t count) const {
    if (!is_open() || impl_->io_mode != FitqTableIoMode::Direct || impl_->cache_slots == 0 ||
        row_indices == nullptr || count == 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(impl_->pf_mu);
    if (impl_->pf_stop) return;
    if (!impl_->pf_thread.joinable()) {
        impl_->pf_thread = std::thread([this]() { impl_->run_prefetch_loop(); });
    }
    if (impl_->pf_queue.size() >= 64u) return;
    impl_->pf_queue.emplace_back(row_indices, row_indices + count);
    impl_->pf_cv.notify_one();
}

}  // namespace strata::artifact::fitq
