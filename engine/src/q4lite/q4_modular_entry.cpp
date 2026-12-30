// SPDX-License-Identifier: MIT
// Host launch only. The native process retains its CUDA graph, sampling,
// image protocol, checkpoint journal and prompt-cache ownership.
#include "qwen4_adapter.hpp"
#include "tundra/core/adapter_registry.hpp"
#include "tundra/core/cli_parser.hpp"

#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

int tundra_qwen4_native_main(int, char**);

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
    std::vector<char*> translated{argv[0]};
    translated.reserve(args.size() + 2u);
    for (auto& arg : args) translated.push_back(arg.data());
    translated.push_back(nullptr);
    return tundra_qwen4_native_main(static_cast<int>(args.size() + 1), translated.data());
}
