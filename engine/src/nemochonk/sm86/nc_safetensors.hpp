// engine/src/nemochonk/nc_safetensors.hpp - Fast multi-shard safetensors reader reusing Strata safetensors_lite.hpp.
#pragma once

#include "../../image/vae/safetensors_lite.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

struct TensorLoc {
    int shard_idx = -1;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t abs_offset = 0;  // byte offset from start of shard file
    uint64_t nbytes = 0;
    int col_rank = -1;        // >=0 when column-sliced across TP ranks
    uint64_t full_nbytes = 0; // original un-sliced tensor byte size (when col_rank >= 0)
    size_t col_byte_off = 0;  // byte offset inside each row (when col_rank >= 0)
};

struct SafetensorsDir {
    std::string dir;
    std::vector<std::string> shard_paths;
    std::vector<int> shard_fds;  // persistent read-only fds for fast thread-safe pread()
    std::unordered_map<std::string, TensorLoc> tensors;

    SafetensorsDir() = default;
    ~SafetensorsDir() { close(); }
    SafetensorsDir(const SafetensorsDir&) = delete;
    SafetensorsDir& operator=(const SafetensorsDir&) = delete;

    void close() {
#if !defined(_WIN32)
        for (int fd : shard_fds) {
            if (fd >= 0) ::close(fd);
        }
#endif
        shard_fds.clear();
        shard_paths.clear();
        tensors.clear();
    }

    bool open(const std::string& model_dir, std::string& err) {
        close();
        dir = model_dir;
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) {
            err = "model path is not a directory: " + dir;
            return false;
        }
        std::vector<std::string> files;
        for (auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            std::string fn = ent.path().filename().string();
            if (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
                files.push_back(ent.path().string());
            }
        }
        if (files.empty()) {
            err = "no .safetensors files in " + dir;
            return false;
        }
        std::sort(files.begin(), files.end());
        shard_paths = std::move(files);
        shard_fds.assign(shard_paths.size(), -1);
        tensors.reserve(65536);

        for (size_t s = 0; s < shard_paths.size(); ++s) {
            strata::image::StFile st;
            std::string serr = strata::image::st_read_header(shard_paths[s], st);
            if (!serr.empty()) {
                err = "safetensors header error (" + shard_paths[s] + "): " + serr;
                close();
                return false;
            }
#if !defined(_WIN32)
            int fd = ::open(shard_paths[s].c_str(), O_RDONLY);
            if (fd < 0) {
                err = "cannot open shard: " + shard_paths[s];
                close();
                return false;
            }
            shard_fds[s] = fd;
#endif
            for (const auto& kv : st.tensors) {
                TensorLoc loc;
                loc.shard_idx = (int)s;
                loc.dtype = kv.second.dtype;
                loc.shape = kv.second.shape;
                loc.abs_offset = st.data_start + kv.second.begin;
                loc.nbytes = kv.second.end - kv.second.begin;
                tensors.emplace(kv.first, std::move(loc));
            }
        }
        return true;
    }

    const TensorLoc* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    // Exact aligned partition for TP2, TP3, TP4.
    // Returns {offset, length} along an axis of `total` elements with unit granularity `align`.
    static std::pair<int64_t, int64_t> tp_slice_range(int64_t total, int tp_size, int rank, int64_t align) {
        if (total % tp_size == 0) {
            int64_t len = total / tp_size;
            return {static_cast<int64_t>(rank) * len, len};
        }
        int64_t units = total / align;
        int64_t base = units / tp_size;
        int64_t rem = units % tp_size;
        int64_t u_off = static_cast<int64_t>(rank) * base + std::min<int64_t>(rank, rem);
        int64_t u_len = base + (rank < rem ? 1 : 0);
        return {u_off * align, u_len * align};
    }

    // Apply exactly once, to a private Nano checkpoint index per rank (tp_size in {2, 3, 4}).
    // W1 and head slices are contiguous. W2 columns include the scale columns.
    bool select_rank(int rank, bool replicated, std::string& err, int tp_size = 4) {
        if (tp_size < 2 || tp_size > 4 || rank < 0 || rank >= tp_size) {
            err = "invalid tp_size/rank";
            return false;
        }
        for (auto& item : tensors) {
            auto& name = item.first;
            // The root encodes a photograph once, then broadcasts the full
            // embedding rows. Do not slice Pixtral QKV with the text trunk.
            if (name.rfind("vision_encoder.", 0) == 0) continue;
            auto& loc = item.second;
            auto has = [&](const char* s) { return name.find(s) != std::string::npos; };
            int axis = -1;
            int64_t align = 1;
            if (name == "output.weight") {
                axis = 0;
                align = 64;
            }
            if (has(".attention.") && !has(".indexer.")) {
                if (has(".wo.")) {
                    axis = 1;
                    // DSA wo has shape [3072, 4096] (16 heads x 256) or scale [3072, 128] (16 heads x 8).
                    // GDP wo has shape [3072, 1536] (24 heads x 64) or scale [3072, 48] (divisible by 2,3,4).
                    if (loc.shape.size() > 1 && loc.shape[1] == 4096) align = 256;
                    else if (loc.shape.size() > 1 && loc.shape[1] == 128) align = 8;
                } else if ((has(".wk.") || has(".wv.")) && loc.shape.at(0) == 256) {
                    continue;
                } else {
                    axis = 0;
                    // DSA wq has shape [4096, 3072] (16 heads x 256); GDP shapes are divisible by 2,3,4.
                    if (!loc.shape.empty() && loc.shape[0] == 4096 && has(".wq.")) align = 256;
                }
            }
            if (has(".experts.") || has(".ffn.ffn.") || (!replicated && has(".shared_experts."))) {
                const bool align_moe = has(".experts.") || (!replicated && has(".shared_experts."));
                if (has(".w1.")) {
                    axis = 0;
                    if (align_moe) align = 64;
                }
                if (has(".w2.")) {
                    axis = 1;
                    if (align_moe) {
                        // w2 packed [*, 2048] -> align 32 bytes (64 cols); w2 scale [*, 128] -> align 2 bytes (64 cols)
                        if (loc.shape.size() > 1 && loc.shape[1] == 2048) align = 32;
                        else if (loc.shape.size() > 1 && loc.shape[1] == 128) align = 2;
                        else align = 64;
                    }
                }
            }
            if (axis < 0) continue;
            if (loc.shape.size() <= static_cast<size_t>(axis)) {
                err = "invalid rank slice rank: " + name;
                return false;
            }
            const int64_t total_dim = loc.shape[axis];
            if (total_dim % tp_size != 0 && (align <= 0 || total_dim % align != 0)) {
                err = "invalid rank slice align: " + name;
                return false;
            }
            auto [off, len] = tp_slice_range(total_dim, tp_size, rank, align);
            if (loc.nbytes % static_cast<uint64_t>(total_dim) != 0) {
                err = "invalid rank slice bytes: " + name;
                return false;
            }
            const uint64_t elem_stride_bytes = loc.nbytes / static_cast<uint64_t>(total_dim);
            const uint64_t full_bytes = loc.nbytes;
            loc.shape[axis] = len;
            loc.nbytes = static_cast<uint64_t>(len) * elem_stride_bytes;
            if (axis == 0) {
                loc.abs_offset += static_cast<uint64_t>(off) * elem_stride_bytes;
            } else {
                loc.col_rank = rank;
                loc.full_nbytes = full_bytes;
                // elem_stride_bytes is across ALL rows; divide by rows for per-row byte offset
                const uint64_t rows = static_cast<uint64_t>(loc.shape[0]);
                const uint64_t row_bytes = full_bytes / rows;
                loc.col_byte_off = static_cast<size_t>((static_cast<uint64_t>(off) * row_bytes) / static_cast<uint64_t>(total_dim));
            }
        }
        return true;
    }

    bool read_into(const TensorLoc& loc, void* dst, size_t expected_bytes, std::string& err) const {
        if (loc.col_rank >= 0 && loc.nbytes == expected_bytes) {
            TensorLoc all = loc;
            all.nbytes = loc.full_nbytes;
            all.col_rank = -1;
            std::unique_ptr<uint8_t[]> tmp(new uint8_t[all.nbytes]);
            if (!read_into(all, tmp.get(), all.nbytes, err)) return false;
            const size_t rows = static_cast<size_t>(loc.shape[0]);
            const size_t full_pitch = static_cast<size_t>(all.nbytes / rows);
            const size_t slice_pitch = static_cast<size_t>(loc.nbytes / rows);
            const size_t byte_off = loc.col_byte_off;
            for (size_t row = 0; row < rows; ++row) {
                std::memcpy(static_cast<uint8_t*>(dst) + row * slice_pitch,
                            tmp.get() + row * full_pitch + byte_off, slice_pitch);
            }
            return true;
        }
        if (loc.nbytes != expected_bytes) {
            err = "size mismatch: got " + std::to_string(loc.nbytes) + " expected " + std::to_string(expected_bytes);
            return false;
        }
#if !defined(_WIN32)
        int fd = shard_fds[(size_t)loc.shard_idx];
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = expected_bytes;
        uint64_t off = loc.abs_offset;
        while (rem > 0) {
            ssize_t r = ::pread(fd, p, rem, (off_t)off);
            if (r <= 0) {
                err = "pread failed in " + shard_paths[(size_t)loc.shard_idx];
                return false;
            }
            p += r;
            off += (uint64_t)r;
            rem -= (size_t)r;
        }
        return true;
#else
        FILE* f = std::fopen(shard_paths[(size_t)loc.shard_idx].c_str(), "rb");
        if (!f) { err = "fopen failed"; return false; }
        if (_fseeki64(f, (long long)loc.abs_offset, SEEK_SET) != 0) { std::fclose(f); err = "seek failed"; return false; }
        size_t got = std::fread(dst, 1, expected_bytes, f);
        std::fclose(f);
        if (got != expected_bytes) { err = "short fread"; return false; }
        return true;
#endif
    }

    bool read_named_raw(const std::string& name, void* dst, size_t expected_bytes, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) {
            err = "missing tensor: " + name;
            return false;
        }
        if (!read_into(*loc, dst, expected_bytes, err)) {
            err = name + ": " + err;
            return false;
        }
        return true;
    }

    bool read_as_f32(const std::string& name, std::vector<float>& out, size_t expected_elems, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) { err = "missing tensor: " + name; return false; }
        out.resize(expected_elems);
        if (loc->dtype == "F32") {
            return read_into(*loc, out.data(), expected_elems * sizeof(float), err);
        } else if (loc->dtype == "BF16") {
            std::vector<uint16_t> raw(expected_elems);
            if (!read_into(*loc, raw.data(), expected_elems * sizeof(uint16_t), err)) return false;
            for (size_t i = 0; i < expected_elems; ++i) {
                uint32_t u = (uint32_t)raw[i] << 16;
                std::memcpy(&out[i], &u, sizeof(float));
            }
            return true;
        } else {
            err = name + ": unsupported dtype for f32 load: " + loc->dtype;
            return false;
        }
    }

    // A linear weight trained in FP8 is stored as its BF16 master copy and one power of two for
    // every 32 values of a row (qscale_weight). The model only ever ran with the rounded values,
    // so BF16, Q8 and Q6 have to start from them too. FP8 gets the same codes back.
    bool round_as_trained(const std::string& name, const TensorLoc& loc, uint16_t* w, std::string& err) const {
        if (name.size() < 7 || name.compare(name.size() - 7, 7, ".weight") != 0) return true;
        const TensorLoc* sloc = find(name.substr(0, name.size() - 7) + ".qscale_weight");
        if (!sloc) return true;
        if (sloc->dtype != "F32" || loc.shape.size() != 2 || loc.shape[1] % 32 ||
            sloc->shape != std::vector<int64_t>{loc.shape[0], loc.shape[1] / 32}) {
            err = "invalid qscale: " + name;
            return false;
        }
        std::vector<float> scales(sloc->nbytes / 4);
        if (!read_into(*sloc, scales.data(), sloc->nbytes, err)) return false;
        const auto bits = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return int(u >> 16); };
        const auto value = [](int b) { const uint32_t u = uint32_t(b) << 16; float x; std::memcpy(&x, &u, 4); return x; };
        for (float s : scales) {
            int e;
            if (!std::isnormal(s) || std::frexp(s, &e) != 0.5f) { err = "invalid UE8M0 value in " + name; return false; }
            // E4M3 has steps of 2^-9 below 2^-6. Few weights are that small.
            const int least = bits(s / 64), most = bits(s * 448);
            for (int i = 0; i < 32; ++i) {
                const int mag = w[i] & 0x7fff;
                if (mag < least) w[i] = uint16_t((w[i] & 0x8000) | bits(std::nearbyint(value(mag) / s * 512) * (s / 512)));
            }
            // From there up it keeps three mantissa bits, ties to even, and stops at 448.
            for (int i = 0; i < 32; ++i) {
                const int mag = w[i] & 0x7fff, near = (mag + 7 + (mag >> 4 & 1)) & ~15;
                w[i] = uint16_t((w[i] & 0x8000) | (near < most ? near : most));
            }
            w += 32;
        }
        return true;
    }

    bool read_bf16(const std::string& name, void* dst, size_t expected_elems, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) { err = "missing tensor: " + name; return false; }
        if (loc->dtype == "BF16") {
            return read_into(*loc, dst, expected_elems * 2, err) &&
                   round_as_trained(name, *loc, static_cast<uint16_t*>(dst), err);
        }
        if (loc->dtype == "F32") {
            std::vector<float> f32(expected_elems);
            if (!read_into(*loc, f32.data(), expected_elems * 4, err)) return false;
            auto* out = static_cast<uint16_t*>(dst);
            for (size_t i = 0; i < expected_elems; ++i) {
                uint32_t u;
                std::memcpy(&u, &f32[i], 4);
                uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
                out[i] = static_cast<uint16_t>((u + round_bias) >> 16);
            }
            return true;
        }
        err = name + ": expected BF16/F32, got " + loc->dtype;
        return false;
    }
};

}  // namespace strata::nemochonk
