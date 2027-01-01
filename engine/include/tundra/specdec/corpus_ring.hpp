// SPDX-License-Identifier: MIT
// Recent reply lookup inspired by bpx03/QEngine.
// Copyright (c) 2026 Krzysztof Jagus. See notices/QENGINE-BPX03-MIT.txt.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tundra::specdec {

// Use absolute positions so wrap cannot resurrect an evicted match.
// A negative sentinel keeps both a match and its continuation in one reply.
class CorpusRing {
    static constexpr int minimum = 12;
    std::vector<int32_t> tokens_;
    uint64_t end_ = 0;
    int cooldown_ = 0;
    int32_t at(uint64_t i) const { return tokens_[i % tokens_.size()]; }
public:
    explicit CorpusRing(int capacity = 32768) : tokens_(std::max(2, capacity)) {}

    void remember(const int32_t* ids, size_t count) {
        if (count <= minimum) return;
        for (size_t i = count > tokens_.size() ? count - tokens_.size() : 0; i < count; ++i)
            tokens_[end_++ % tokens_.size()] = ids[i];
        tokens_[end_++ % tokens_.size()] = -1;
    }

    void observe(int offered, int accepted) {
        if (2 * accepted < offered) cooldown_ = 4;
    }

    int propose(const int32_t* history, size_t count, int cap, int32_t* drafts, int& match) {
        match = 0;
        if (cooldown_) { --cooldown_; return 0; }
        if (count < minimum || cap < 1 || end_ == 0) return 0;
        const auto begin = end_ - std::min<uint64_t>(end_, tokens_.size());
        const int limit = int(std::min<size_t>(32, count));
        uint64_t next = 0;
        // Prefer the most recent of equally long matches.
        for (uint64_t j = end_ - 1; j >= begin + minimum; --j) {
            if (at(j - 1) != history[count - 1] || at(j) < 0) continue;
            int n = 0;
            while (n < limit && j - begin > uint64_t(n) && at(j - n - 1) >= 0 &&
                   at(j - n - 1) == history[count - n - 1]) ++n;
            if (n >= minimum && n > match) {
                next = j;
                match = n;
                if (n == limit) break;
            }
        }
        int k = 0;
        while (next && k < cap && next < end_ && at(next) >= 0) drafts[k++] = at(next++);
        return k;
    }
};

} // namespace tundra::specdec
