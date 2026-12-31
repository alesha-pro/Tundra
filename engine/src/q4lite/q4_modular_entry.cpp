// SPDX-License-Identifier: MIT
// Host launch only. The native process retains its CUDA graph, sampling,
// image protocol, checkpoint journal and prompt-cache ownership.
#include "qwen4_adapter.hpp"
#ifdef TUNDRA_FROST_RUNNER
#include "strata/artifact/gguf_reader.hpp"
#include <optional>
#endif
#include "tundra/core/adapter_registry.hpp"
#include "tundra/core/cli_parser.hpp"

#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

int tundra_qwen4_native_main(int, char**);

#ifdef TUNDRA_FROST_RUNNER
static void bind_frost_books(const std::vector<std::string>& args) {
    const std::string* model = nullptr;
    for (size_t i = 0; i < args.size() && args[i] != "--"; ++i) {
        if (args[i] == "--hy41-direct") return;
        if (args[i] == "--native" && i + 1 < args.size()) model = &args[i + 1];
    }
    if (!model) return;

    std::string path;
    std::optional<strata::GgufFile> head;
    try {
        path = strata::gguf_split_paths(*model).front();
        head.emplace(path);
    } catch (const std::runtime_error&) {
        // Native dispatch handles Maya-S with a shared Engram sidecar and
        // diagnoses missing shards for models that need the complete set.
        if (path.empty()) return;
        const auto arch = tundra::core::read_gguf_architecture(path);
        if (!arch || !tundra::adapters::Qwen4Adapter{}.probe_gguf(*arch, path)) return;
        throw;
    }
    if (const auto* books = head->frost_books()) tundra::frost::books(books);
}
#endif

#ifndef TUNDRA_FROST_BIND_ONLY
int main(int argc, char** argv) {
    using namespace tundra;
    std::vector<std::string_view> raw;
    if (argc > 1) {
        raw.reserve(static_cast<std::size_t>(argc - 1));
        for (int i = 1; i < argc; ++i) raw.emplace_back(argv[i]);
    }
    std::vector<std::string> args;
    std::vector<std::string> errors;
    if (!adapters::qwen4_translate_entry_args(raw, core::process_environment(), args, errors)) {
        for (const auto& err : errors) std::fprintf(stderr, "qwen4: %s\n", err.c_str());
        return 2;
    }
#ifdef TUNDRA_FROST_RUNNER
    // Only the selected native model may bind the process-wide codebooks.
    // Metadata probes and argument translation may inspect other models.
    try {
        bind_frost_books(args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4: %s\n", e.what());
        return 2;
    }
#endif
    std::vector<char*> translated{argv[0]};
    translated.reserve(args.size() + 2u);
    for (auto& arg : args) translated.push_back(arg.data());
    translated.push_back(nullptr);
    return tundra_qwen4_native_main(static_cast<int>(args.size() + 1), translated.data());
}
#endif
