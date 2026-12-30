// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string_view>

namespace tundra::core::detail {

inline bool parse_strict_layer_suffix(std::string_view suffix, int32_t& layer) noexcept {
    if (suffix.empty() || suffix.size() > 9 || (suffix.size() > 1 && suffix.front() == '0')) return false;
    int32_t n = 0;
    for (char c : suffix) {
        if (c < '0' || c > '9') return false;
        n = n * 10 + (c - '0');
    }
    layer = n;
    return true;
}

inline int32_t additive_layer(std::string_view name, bool& alias) noexcept {
    constexpr std::string_view dir = "direction.", bf16 = "direction_bf16.";
    alias = name.substr(0, bf16.size()) == bf16;
    if (!alias && name.substr(0, dir.size()) != dir) return -1;
    int32_t layer = 0;
    return parse_strict_layer_suffix(name.substr(alias ? bf16.size() : dir.size()), layer) && layer > 0 ? layer : -1;
}

} // namespace tundra::core::detail
