// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>
#include <vector>

namespace strata::ds4::plan {
inline bool list(std::string_view text, std::vector<int>& out) {
    const char* p = text.data();
    const char* end = p + text.size();
    std::vector<int> values;
    for (;;) {
        int v = 0;
        const auto r = std::from_chars(p, end, v);
        if (r.ec != std::errc{} || v < 0) return false;
        values.push_back(v);
        if (r.ptr == end) break;
        if (*r.ptr != ',') return false;
        p = r.ptr + 1;
    }
    out.swap(values);
    return true;
}
inline bool devices(std::vector<int>& ids, int cards, int visible) {
    if (cards < 0 || cards > 4 || cards > visible || visible <= 0) return false;
    if (ids.empty())
        for (int i = 0; i < (cards ? cards : visible); ++i) ids.push_back(i);
    if (cards && int(ids.size()) != cards) return false;
    for (auto it = ids.begin(); it != ids.end(); ++it)
        if (*it < 0 || *it >= visible || std::find(ids.begin(), it, *it) != it) return false;
    return true;
}
inline bool partition(const std::vector<int>& split, int groups, int layers) {
    if (int(split.size()) != groups) return false;
    for (int n : split) {
        if (n < 1 || n > layers) return false;
        layers -= n;
    }
    return layers == 0;
}
constexpr int attention_width(int width, int heads, int groups) {
    while (width > 1 && (heads % width || groups % width)) --width;
    return width;
}
// Quant blocks must stay whole. TP3 can split nine blocks three ways
// while only two members take attention heads. Never silently use 3+1.
constexpr int width(int requested, int cards, int ff, int block, int alignment) {
    if (block <= 0 || alignment <= 0 || ff <= 0) return 0;
    for (int w = std::min(requested, cards); w > 1; --w)
        if (requested % w == 0 && ff % w == 0 && (ff / w) % block == 0 && (ff / w) % alignment == 0) return w;
    return 1;
}
constexpr bool fits(uint64_t available, uint64_t need, uint64_t reserve) {
    return available != UINT64_MAX && available >= reserve && need <= available - reserve;
}
// Compressed and index rows grow from the front. Aligned expert slots
// occupy only the unused suffix. Leave a complete extra row for rollback.
constexpr int64_t base = 32768;
struct Tail {
    uint8_t* ptr;
    size_t end, row;
    int ratio;
    size_t capacity(size_t slot) const {
        if (!slot || !row || ratio <= 0) return 0;
        const size_t first = (((base + ratio - 1) / ratio + 1) * row + 255) & ~size_t(255);
        return end > first ? (end - first) / slot : 0;
    }
    uint8_t* take(size_t count, size_t slot, int64_t& limit) {
        if (!count || count > capacity(slot)) return nullptr;
        end -= count * slot;
        limit = std::min(limit, (int64_t(end / row) - 1) * ratio);
        return ptr + end;
    }
};
}
