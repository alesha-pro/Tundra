// SPDX-License-Identifier: MIT
// include/strata/artifact/fitq_probe.hpp - Lightweight, dependency-free FITQ 2.0 checkpoint probe.
//
// Usable from standalone tundra_core and any engine binary without linking strata_fitq.
// Reads only fitq_manifest.json (FITQ 2.0) to report format version and meta.model.model_type.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace strata::artifact::fitq {

struct FitqProbeResult {
    bool        is_fitq          = false;
    uint32_t    version          = 0;      // 2 for FITQ 2.0
    bool        is_drafter       = false;
    std::string root_dir;
    std::string manifest_path;             // fitq_manifest.json
    std::string model_type;                // meta.model.model_type (or meta.drafter.target.model_type)
    std::string snapshot;                  // meta.snapshot
};

namespace probe_detail {

inline void skip_ws(std::string_view s, size_t& i) noexcept {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

inline bool skip_string(std::string_view s, size_t& i, std::string* decoded = nullptr) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    if (decoded) decoded->clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= s.size()) return false;
            const char e = s[i++];
            if (decoded) {
                switch (e) {
                    case '"': decoded->push_back('"'); break;
                    case '\\': decoded->push_back('\\'); break;
                    case '/': decoded->push_back('/'); break;
                    case 'b': decoded->push_back('\b'); break;
                    case 'f': decoded->push_back('\f'); break;
                    case 'n': decoded->push_back('\n'); break;
                    case 'r': decoded->push_back('\r'); break;
                    case 't': decoded->push_back('\t'); break;
                    default: decoded->push_back(e); break;
                }
            }
            if (e == 'u') {
                if (i + 4 > s.size()) return false;
                i += 4;
            }
        } else if (decoded) {
            decoded->push_back(c);
        }
    }
    return false;
}

inline bool skip_value(std::string_view s, size_t& i, int depth = 0) {
    if (depth > 32) return false;
    skip_ws(s, i);
    if (i >= s.size()) return false;
    const char c = s[i];
    if (c == '"') return skip_string(s, i);
    if (c == '{') {
        ++i;
        skip_ws(s, i);
        if (i < s.size() && s[i] == '}') { ++i; return true; }
        while (i < s.size()) {
            skip_ws(s, i);
            if (!skip_string(s, i)) return false;
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') return false;
            ++i;
            if (!skip_value(s, i, depth + 1)) return false;
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            return false;
        }
        return false;
    }
    if (c == '[') {
        ++i;
        skip_ws(s, i);
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        while (i < s.size()) {
            if (!skip_value(s, i, depth + 1)) return false;
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            return false;
        }
        return false;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') {
        ++i;
    }
    return true;
}

inline bool find_object_member(std::string_view obj, std::string_view target_key, std::string_view& val_out) {
    size_t i = 0;
    skip_ws(obj, i);
    if (i >= obj.size() || obj[i] != '{') return false;
    ++i;
    skip_ws(obj, i);
    if (i < obj.size() && obj[i] == '}') return false;
    std::string key;
    while (i < obj.size()) {
        skip_ws(obj, i);
        if (!skip_string(obj, i, &key)) return false;
        skip_ws(obj, i);
        if (i >= obj.size() || obj[i] != ':') return false;
        ++i;
        skip_ws(obj, i);
        const size_t vs = i;
        if (!skip_value(obj, i)) return false;
        if (key == target_key) {
            val_out = obj.substr(vs, i - vs);
            return true;
        }
        skip_ws(obj, i);
        if (i < obj.size() && obj[i] == ',') { ++i; continue; }
        break;
    }
    return false;
}

inline bool extract_string(std::string_view raw, std::string& out) {
    size_t i = 0;
    skip_ws(raw, i);
    return skip_string(raw, i, &out);
}

inline bool extract_uint(std::string_view raw, uint32_t& out) {
    size_t i = 0;
    skip_ws(raw, i);
    if (i >= raw.size() || raw[i] < '0' || raw[i] > '9') return false;
    uint64_t v = 0;
    while (i < raw.size() && raw[i] >= '0' && raw[i] <= '9') {
        v = v * 10u + static_cast<uint64_t>(raw[i] - '0');
        if (v > 0xFFFFFFFFull) return false;
        ++i;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

inline bool parse_header_probe(std::string_view json, FitqProbeResult& out) {
    std::string_view fmt_v, ver_v, meta_v;
    if (!find_object_member(json, "format", fmt_v)) return false;
    std::string fmt;
    if (!extract_string(fmt_v, fmt) || fmt != "FITQ") return false;
    if (!find_object_member(json, "version", ver_v)) return false;
    uint32_t ver = 0;
    if (!extract_uint(ver_v, ver) || ver != 2u) return false;

    out.is_fitq = true;
    out.version = ver;

    if (find_object_member(json, "meta", meta_v)) {
        std::string_view v;
        if (find_object_member(meta_v, "snapshot", v)) {
            extract_string(v, out.snapshot);
        }
        if (find_object_member(meta_v, "drafter", v) && !v.empty() && v[0] == '{') {
            out.is_drafter = true;
            std::string_view target_v, mt_v;
            if (find_object_member(v, "target", target_v) &&
                find_object_member(target_v, "model_type", mt_v)) {
                extract_string(mt_v, out.model_type);
            }
        }
        if (out.model_type.empty() && find_object_member(meta_v, "model", v) && !v.empty() && v[0] == '{') {
            std::string_view mt_v;
            if (find_object_member(v, "model_type", mt_v)) {
                extract_string(mt_v, out.model_type);
            }
            if (out.model_type.empty()) {
                std::string_view cfg_v;
                if (find_object_member(v, "config", cfg_v) &&
                    find_object_member(cfg_v, "model_type", mt_v)) {
                    extract_string(mt_v, out.model_type);
                }
            }
        }
    }
    return true;
}

inline bool probe_v2_manifest_file(const std::filesystem::path& manifest_path, FitqProbeResult& out) {
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(manifest_path, ec);
    if (ec || fsize == 0 || fsize > 128u * 1024u * 1024u) return false;
    std::ifstream in(manifest_path, std::ios::binary);
    if (!in) return false;
    std::string text(static_cast<size_t>(fsize), '\0');
    if (!in.read(text.data(), static_cast<std::streamsize>(fsize))) return false;
    FitqProbeResult tmp;
    if (!parse_header_probe(text, tmp) || tmp.version != 2u) return false;
    tmp.manifest_path = manifest_path.string();
    tmp.root_dir = manifest_path.parent_path().string();
    out = std::move(tmp);
    return true;
}

}  // namespace probe_detail

// Probe a file or directory path for a FITQ 2.0 checkpoint (fitq_manifest.json).
inline bool probe_fitq_path(std::string_view raw_path, FitqProbeResult& out) {
    out = FitqProbeResult{};
    if (raw_path.empty()) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p{std::string(raw_path)};
    if (fs::is_directory(p, ec) && !ec) {
        const fs::path mf = p / "fitq_manifest.json";
        if (fs::is_regular_file(mf, ec) && !ec) {
            return probe_detail::probe_v2_manifest_file(mf, out);
        }
        return false;
    }
    if (fs::is_regular_file(p, ec) && !ec) {
        if (p.filename() == "fitq_manifest.json" || p.extension() == ".json") {
            return probe_detail::probe_v2_manifest_file(p, out);
        }
        return false;
    }
    return false;
}

}  // namespace strata::artifact::fitq
