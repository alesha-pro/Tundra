// SPDX-License-Identifier: MIT
#pragma once
#include "control.hpp"
#include "tundra/core/lora.hpp"
#include <memory>

namespace glimmer {
int runner_main(int argc, char** argv);

// Same resident session as the stdio runner. The first token comes from
// prefill; subsequent calls each replay one captured target or draft round.
struct TokenStream {
    virtual ~TokenStream() = default;
    virtual int start(const std::vector<int>& ids, bool reuse) = 0;
    virtual bool next(std::vector<int>& ids) = 0;
    virtual void clear() = 0;
};

using ResidualHook = bool (*)(void*, int, void*, int, void*);
std::unique_ptr<TokenStream> open_stream(const std::string& model, const std::string& draft,
                                         const std::vector<int>& devices, int attention_ranks,
                                         const Control& control, void* user, ResidualHook residual,
                                         int capacity = 262144,
                                         const std::vector<tundra::core::LoraArgSpec>& lora_specs = {});
} // namespace glimmer
