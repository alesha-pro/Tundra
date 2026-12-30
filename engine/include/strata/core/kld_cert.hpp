// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::core::kld {

struct Norms {
    double r2 = 0, r1 = 0;
};

struct Result {
    double kl, span, bound;  // KL(p || q) in nats, range of q-p logits after temperature, range bound
};

namespace detail {

inline void require(bool valid) {
    if (!valid) throw std::invalid_argument("invalid KL input");
}

// Non-negative operations, IEEE round-to-nearest without fast math. Preserve
// exact zero. Float inputs are widened before differences and products.
inline double up(double x) {
    return x == 0 ? 0 : std::nextafter(x, std::numeric_limits<double>::infinity());
}

inline double product(double a, double b) {
    if (a == 0 || b == 0) return 0;
    return std::nextafter(a * b, std::numeric_limits<double>::infinity());
}

struct Sum {
    double value = 0, correction = 0;
    void add(double x) {
        const double y = x - correction;
        const double t = value + y;
        correction = (t - value) - y;
        value = t;
    }
};

// exp(x)-1-x without losing the quadratic term for adjacent logits.
inline double tail(double x) {
    if (std::abs(x) > 1e-3) return std::expm1(x) - x;
    return x * x * (0.5 + x * (1.0/6 + x * (1.0/24 + x * (1.0/120 + x / 720))));
}

}  // namespace detail

inline double envelope(double span) {
    detail::require(span >= 0);
    if (span == 0 || span >= 8) return span;
    return std::nextafter(detail::product(span, span) / 8, std::numeric_limits<double>::infinity());
}

// Two scans of a repeatable FP32 row source. The computed mean is a common
// shift, so rounding it cannot invalidate the bound. Round its radii outwards.
template<class Row>
Norms centered_norms(size_t vocab, size_t width, Row row) {
    using namespace detail;
    require(vocab && width);
    std::vector<double> mean(width);
    for (size_t i = 0; i < vocab; ++i) {
        const auto* w = row(i);
        for (size_t j = 0; j < width; ++j) {
            require(std::isfinite(w[j]));
            mean[j] += double(w[j]);
        }
    }
    for (double& v : mean) v /= double(vocab);
    Norms r;
    for (size_t i = 0; i < vocab; ++i) {
        const auto* w = row(i);
        double ss = 0, sum = 0;
        for (size_t j = 0; j < width; ++j) {
            const double a = up(std::abs(double(w[j]) - mean[j]));
            ss = up(ss + product(a, a));
            sum = up(sum + a);
        }
        r.r2 = std::max(r.r2, up(std::sqrt(ss)));
        r.r1 = std::max(r.r1, sum);
    }
    return r;
}

// Same linear head, bias and token support. No intervening softcap or top-k.
// Supply upper bounds on both radii and on the extra logit difference eta
// (including input quantization and both GEMVs), before division by T.
inline double certify(const float* ref, const float* test, size_t width, Norms r, double eta, double temperature) {
    using namespace detail;
    require(ref && test && width && temperature > 0 && std::isfinite(temperature) &&
            eta >= 0 && std::isfinite(eta) && r.r1 >= 0 && r.r2 >= 0);
    double ss = 0, peak = 0;
    for (size_t j = 0; j < width; ++j) {
        require(std::isfinite(ref[j]) && std::isfinite(test[j]));
        const double a = up(std::abs(double(test[j]) - double(ref[j])));
        ss = up(ss + product(a, a));
        peak = std::max(peak, a);
    }
    const double err = std::min(product(r.r2, up(std::sqrt(ss))), product(r.r1, peak));
    if (err == 0 && eta == 0) return 0;
    const double eps = std::nextafter(up(err + eta) / temperature, std::numeric_limits<double>::infinity());
    return envelope(2 * eps);
}

// Exact full-support comparison, two streaming passes and constant storage.
// logits(i) returns the two unscaled logits, from arrays or a head row.
// Independent maxima keep both partitions finite even on disjoint peaks.
template<class Logits>
Result compare(size_t vocab, double temperature, Logits logits) {
    using namespace detail;
    require(vocab && temperature > 0 && std::isfinite(temperature));
    double a = -std::numeric_limits<double>::infinity(), b = a, lo = -a, hi = a;
    for (size_t i = 0; i < vocab; ++i) {
        const auto [x, y] = logits(i);
        require(std::isfinite(x) && std::isfinite(y));
        a = std::max(a, double(x));
        b = std::max(b, double(y));
        const double d = double(y) - double(x);
        lo = std::min(lo, d);
        hi = std::max(hi, d);
    }
    const double span = (hi - lo) / temperature;
    require(std::isfinite(span));
    if (span == 0) return {0, 0, 0};
    Sum zp, zq, mean, remainder;
    for (size_t i = 0; i < vocab; ++i) {
        const auto [x, y] = logits(i);
        const double w = std::exp((double(x) - a) / temperature);
        zp.add(w);
        if (span < 0.5) {
            const double d = (double(y) - double(x) - lo) / temperature;
            mean.add(w * d);
            remainder.add(w * tail(d));
        } else {
            zq.add(std::exp((double(y) - b) / temperature));
            mean.add(w * (((double(y) - double(x)) - (b - a)) / temperature));
        }
    }
    double kl;
    if (span < 0.5) {
        // log E exp(d) - E d = E tail(d) - tail(log E exp(d)).
        const double log_moment = std::log1p((mean.value + remainder.value) / zp.value);
        kl = remainder.value / zp.value - tail(log_moment);
    } else {
        kl = std::log(zq.value / zp.value) - mean.value / zp.value;
    }
    require(std::isfinite(kl));
    return {std::max(0.0, kl), span, envelope(up(span))};
}

template<class Row>
Result project(size_t vocab, size_t width, Row row, const float* ref, const float* test, double temperature) {
    detail::require(width && ref && test);
    return compare(vocab, temperature, [&](size_t i) {
        const auto* w = row(i);
        double x = 0, y = 0;
        for (size_t j = 0; j < width; ++j) {
            x += double(w[j]) * ref[j];
            y += double(w[j]) * test[j];
        }
        return std::pair{x, y};
    });
}

}  // namespace strata::core::kld
