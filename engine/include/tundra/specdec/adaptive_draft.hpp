// SPDX-License-Identifier: MIT
// Confidence calibration and rate selection adapted from bpx03/QEngine.
// Copyright (c) 2026 Krzysztof Jagus. See notices/QENGINE-BPX03-MIT.txt.
#pragma once

#include <algorithm>
#include <cmath>

namespace tundra::specdec {

// The selector already returns the softmax mass of the winner among 16 candidates.
// Conditional acceptance given that all preceding drafts matched, by draft position.
inline double acceptance(int row, float probability) {
    static constexpr double q[7][11] = {
        {.050, .062, .098, .188, .290, .353, .445, .535, .625, .804, .919},
        {.050, .060, .096, .185, .252, .324, .434, .532, .643, .816, .935},
        {.050, .060, .069, .075, .202, .367, .440, .497, .641, .853, .950},
        {.050, .060, .088, .162, .256, .320, .422, .539, .665, .842, .936},
        {.050, .060, .088, .166, .260, .339, .441, .539, .641, .827, .953},
        {.050, .060, .088, .166, .260, .339, .441, .539, .641, .826, .950},
        {.050, .060, .088, .166, .260, .339, .441, .539, .641, .828, .954}
    };
    if (row < 0 || row >= 7 || !(probability > 0) || !std::isfinite(probability)) return 0;
    const double x = 10.0 * std::min(1.0f, probability);
    const int i = std::min(9, int(x));
    return q[row][i] + (x - i) * (q[row][i + 1] - q[row][i]);
}

// Width includes the anchor. Missing or invalid timings cannot win. Never
// propose a row beyond the number actually returned by the drafter.
template<class Cost>
int draft_width(const float* probs, int cap, Cost cost_ms) {
    double survival = 1, expected = 1, best = 0;
    int width = 1;
    for (int t = 1; t <= std::min(8, cap); ++t) {
        if (t > 1) {
            survival *= acceptance(t - 2, probs[t - 2]);
            if (survival == 0) break;
            expected += survival;
        }
        const double ms = cost_ms(t);
        if (ms > 0 && std::isfinite(ms) && expected > best * ms) {
            best = expected / ms;
            width = t;
        }
    }
    return width;
}

// Keep DFlash2 timings separate from lookup windows and MTP. A single
// transfer stall must not price a width out of future observations.
class WidthCosts {
    double ms_[8]{};
public:
    void seed(int width, double a, double b, double c) {
        if (width < 1 || width > 8 || !(a > 0 && b > 0 && c > 0)) return;
        if (a > b) std::swap(a, b);
        const double median = std::max(a, std::min(b, c));
        if (median > 0 && std::isfinite(median)) ms_[width - 1] = median;
    }
    void observe(int width, double elapsed) {
        if (width < 1 || width > 8 || !(elapsed > 0) || !std::isfinite(elapsed)) return;
        auto& ms = ms_[width - 1];
        // Track sustained changes while limiting a single update to 10%.
        if (ms > 0) ms += 0.25 * (std::clamp(elapsed, 0.6 * ms, 1.4 * ms) - ms);
        else ms = elapsed;
    }
    double measured(int width) const { return width >= 1 && width <= 8 ? ms_[width - 1] : 0; }

    template<class Cost>
    int choose(const float* probs, int cap, Cost fallback, int confident = 0) const {
        if (cap <= 1) return 1;
        double anchor = 0, previous = 0;
        const int width = draft_width(probs, cap, [&](int t) {
            const double ms = measured(t) > 0 ? measured(t) : fallback(t);
            if (!(ms > 0) || !std::isfinite(ms)) return 0.0;
            if (anchor == 0) anchor = ms;
            // Limit the relative price of unused widths when the expert
            // cache warms and one-row windows suddenly get cheaper.
            previous = std::clamp(ms, previous, anchor * (1.0 + 0.20 * (t - 1)));
            return previous;
        });
        // Each extra offloaded row may fetch more experts. Respect the confidence
        // ceiling and trim at most one row, keeping the first two confident guesses.
        if (confident <= 0) return width;
        const int ref = std::min({confident, cap, 8});
        return std::clamp(width, std::max(ref - 1, std::min(3, ref)), ref);
    }
};

// Compare complete steps (draft, verification and commit), excluding
// independent lookup windows. Sample both sources before settling on one.
class DraftPicker {
    struct Rate {
        double tokens = 0, ms = 0;
        int steps = 0;
        void add(int n, double elapsed) {
            const double alpha = 1.0 / std::min(12, ++steps);
            tokens += alpha * (n - tokens);
            ms += alpha * (elapsed - ms);
        }
    } rates_[2];
    int dwell_ = 0;
public:
    bool next(bool df2, int committed, double ms) {
        if (committed < 1 || !(ms > 0) || !std::isfinite(ms)) return df2;
        auto& current = rates_[df2];
        const auto& other = rates_[!df2];
        current.add(committed, ms);
        if (++dwell_ < (df2 ? 12 : 6)) return df2;
        if (!other.steps || dwell_ >= 48 || other.tokens * current.ms > 1.08 * current.tokens * other.ms) {
            dwell_ = 0;
            return !df2;
        }
        return df2;
    }
    int steps(bool df2) const { return rates_[df2].steps; }
};

} // namespace tundra::specdec
