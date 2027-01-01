// SPDX-License-Identifier: MIT
#pragma once
#include "strata/hy41/presets.hpp"
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

namespace strata::hy41_flash {
inline const char* launch_env(const char* suffix) {
    for (const char* prefix : {"TUNDRA_", "STRATA_"})
        if (const auto* s = std::getenv((std::string(prefix) + suffix).c_str()); s && *s) return s;
    return nullptr;
}

inline std::string find_dfly(const std::filesystem::path& model) {
    namespace fs = std::filesystem;
    auto dir = fs::absolute(model).parent_path();
    for (int i = 0; i < 3 && dir != dir.root_path(); ++i, dir = dir.parent_path())
        for (const auto& root : {dir, dir / "strata-engine"})
            for (const char* name : {"Hy4.1-flash-DFly2.1-Q8_0.gguf",
                                     "dfly-Hy4.1-flash-Q8_0.gguf",
                                     "dfly-Hy4.1-flash-BF16.gguf"}) {
                const auto file = root / name;
                if (fs::is_regular_file(file)) return file.string();
            }
    return {};
}

// Keep lexical parents: in a kit Maya-S and the shared Engram directory
// are often independent symlinks. A conventional sibling shard wins.
inline Settings engram_files(const std::filesystem::path& model) {
    namespace fs = std::filesystem;
    Settings files;
    auto& shard = files["STRATA_HY41_ENGRAM_SHARD"];
    auto& scales = files["STRATA_HY41_ENGRAM_SCALES"];
    if (auto* v = launch_env("HY41_ENGRAM_SHARD")) shard = v;
    if (auto* v = launch_env("HY41_ENGRAM_SCALES")) scales = v;
    const auto abs_model = fs::absolute(model);
    const auto dir = abs_model.parent_path();
    const auto name = model.filename().string();
    constexpr std::string_view first = "-00001-of-00002.gguf";
    if (name.ends_with(first) && name.find("Maya-") != name.npos) {
        const auto sibling = dir / (name.substr(0, name.size() - first.size()) + "-00002-of-00002.gguf");
        if (shard.empty() && fs::is_regular_file(sibling)) shard = sibling.string();
        auto probe = [&](const fs::path& root) {
            std::error_code ec;
            for (auto file : {"Hy4.1-Flash-engram-00002-of-00002.gguf",
                              "Hy4.1-Flash-engram-00002-of-00002.gguf_file"})
                if (shard.empty() && fs::is_regular_file(root / file, ec)) shard = (root / file).string();
            const auto scale = root / "Hy4.1-Flash-engram-scales.bf16";
            if (scales.empty() && fs::is_regular_file(scale, ec)) scales = scale.string();
        };
        if (!shard.empty()) probe(fs::path(shard).parent_path());
        if (!scales.empty()) probe(fs::path(scales).parent_path());
        for (const auto& root : {dir, dir / "Engram", dir.parent_path() / "Engram"}) probe(root);
        // Split-volume installs mirror models/<family>/<publisher>/Engram
        // on a sibling disk. Never search recursively or guess the quant.
        const auto publisher = dir.parent_path();
        const auto models = publisher.parent_path().parent_path();
        if ((shard.empty() || scales.empty()) && models.filename() == "models" &&
            models.parent_path().parent_path() == "/mnt") {
            std::error_code ec;
            for (fs::directory_iterator it(models.parent_path().parent_path(), ec), end;
                 !ec && it != end; it.increment(ec)) {
                probe(it->path() / publisher.lexically_relative(models.parent_path()) / "Engram");
                if (!shard.empty() && !scales.empty()) break;
            }
        }
    } else if (shard.empty() && !name.ends_with(first)) {
        // Standalone companion Engram file (for example ISTA-DASLab GSQ-RCO builds).
        auto probe_standalone = [&](const fs::path& root) {
            std::error_code ec;
            for (const char* file : {"Hy4.1-flash-Engram-BF16.gguf", "Hy4.1-Flash-Engram-BF16.gguf"}) {
                const auto candidate = root / file;
                if (shard.empty() && candidate != abs_model && fs::is_regular_file(candidate, ec))
                    shard = candidate.string();
            }
        };
        for (const auto& root : {dir, dir / "Engram", dir.parent_path() / "Engram"}) probe_standalone(root);
    }
    std::erase_if(files, [](const auto& pair) { return pair.second.empty(); });
    return files;
}
} // namespace strata::hy41_flash
