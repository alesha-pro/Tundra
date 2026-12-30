// SPDX-License-Identifier: MIT
// With no arguments run the host checks. Binary inputs are native FP32 rows.
// --taps reads two standalone --dump-pre-head files from the same prefix.
// Include both runs' activation and head arithmetic errors in eta.
#include "strata/core/kld_cert.hpp"
#include "strata/core/pre_head_tap.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string_view>

namespace {

using namespace strata::core::kld;
using strata::core::PreHeadRow;

void check(bool ok) {
    if (!ok) throw std::runtime_error("KL check failed or incompatible inputs");
}

void test() {
    const float ref[] = {0, 0, 0}, alt[] = {0, 3, 4};
    const double bound = certify(ref, alt, 3, {0.125, 1}, 0, 1);
    check(bound >= 0.1953125 && bound < 0.19531250000001);
    check(certify(ref, alt, 3, {1, 0.125}, 0.5, 2) >= 0.125);
    check(certify(ref, alt, 3, {1, 0.125}, 0.5, 2) < 0.12500000000001);
    check(certify(alt, alt, 3, {1, 1}, 0, 1) == 0);
    check(envelope(16) == 16);
    const float w[][3] = {{8, 4, -2}, {8, 2, -2}, {8, 3, -2}};
    auto row = [&](size_t i) { return w[i]; };
    const Norms r = centered_norms(3, 3, row);
    check(r.r1 >= 1 && r.r1 < 1.000000000001 && r.r2 >= 1 && r.r2 < 1.000000000001);
    for (double t : {0.01, 1.0, 16.0, 1e5}) {
        const auto result = project(3, 3, row, ref, alt, t);
        const double expected = std::log1p(4 * std::pow(std::sinh(1.5 / t), 2) / 3);
        check(std::abs(result.kl - expected) < 1e-12 * expected);
        check(result.kl <= result.bound && result.bound <= certify(ref, alt, 3, r, 0, t));
    }
    const auto shifted = compare(4, 1, [](size_t i) { return std::pair{double(i), double(i) + 1e6}; });
    check(shifted.kl == 0 && shifted.bound == 0);
    const auto peaks = compare(2, 1, [](size_t i) { return std::pair{i ? 1000 : 0, i ? 0 : 1000}; });
    check(peaks.kl == 1000);
    const auto tiny = compare(2, 1, [](size_t i) { return std::pair{0., i ? 1e-10 : 0.}; });
    check(std::abs(tiny.kl - 1.25e-21) < 1e-33);
    const auto asymmetric = compare(2, 1, [](size_t i) { return std::pair{i ? std::log(3.) : 0., 0.}; });
    check(std::abs(asymmetric.kl - (0.75 * std::log(1.5) + 0.25 * std::log(0.5))) < 1e-14);
    for (double t : {0., -1., std::numeric_limits<double>::infinity()}) {
        try {
            (void) certify(ref, alt, 3, r, 0, t);
            check(false);
        } catch (const std::invalid_argument&) {}
    }
    std::stringstream data;
    PreHeadRow a{248000, 42, 0.7f, 0.2f, "native", "model shard", {1, -0.123456789f}}, b;
    check(a.write(data));
    a.hidden[0] = 9;
    check(b.read(data) && a.matches(b) && b.hidden[0] == 1 && b.hidden[1] == a.hidden[1]);
    ++b.pos;
    check(!a.matches(b));
    std::printf("PASS kld_cert_test: synthetic certificate %.17g nats\n", bound);
}

double number(const char* arg) {
    char* end = nullptr;
    const double x = std::strtod(arg, &end);
    check(end != arg && !*end && std::isfinite(x));
    return x;
}

std::vector<float> read_row(const char* path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = in.tellg();
    check(bytes > 0 && bytes % sizeof(float) == 0);
    std::vector<float> v(size_t(bytes) / sizeof(float));
    in.seekg(0);
    check(bool(in.read(reinterpret_cast<char*>(v.data()), bytes)));
    return v;
}

void taps(const char* left, const char* right, Norms r, double eta) {
    std::ifstream f(left), g(right);
    check(f && g);
    PreHeadRow a, b;
    size_t rows = 0;
    while ((f >> std::ws).peek() != EOF) {
        check(a.read(f) && b.read(g) && a.matches(b));
        const double bound = certify(a.hidden.data(), b.hidden.data(), a.hidden.size(), r, eta, a.temperature);
        std::printf("pos=%lld token=%lld bound=%.17g\n", (long long) a.pos, (long long) a.token, bound);
        ++rows;
    }
    check(rows && !f.bad() && (g >> std::ws).peek() == EOF && !g.bad());
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    if (argc == 1) {
        test();
    } else if (argc == 7 && mode == "--taps") {
        taps(argv[2], argv[3], {number(argv[4]), number(argv[5])}, number(argv[6]));
    } else if ((argc == 5 && mode == "--logits") || ((argc == 7 || argc == 8) && mode == "--certify") ||
               (argc == 6 && mode == "--head")) {
        const auto a = read_row(argv[2]), b = read_row(argv[3]);
        check(a.size() == b.size());
        const double t = number(argv[argc - 1]);
        if (mode == "--certify") {
            const Norms r{number(argv[4]), argc == 8 ? number(argv[5]) : std::numeric_limits<double>::infinity()};
            std::printf("bound=%.17g\n", certify(a.data(), b.data(), a.size(), r, number(argv[argc - 2]), t));
        } else if (mode == "--head") {
            std::ifstream head(argv[4], std::ios::binary | std::ios::ate);
            const std::streamoff bytes = head.tellg();
            const auto stride = std::streamoff(a.size() * sizeof(float));
            check(bytes > 0 && bytes % stride == 0);
            const size_t n = size_t(bytes / stride);
            std::vector<float> w(a.size());
            auto row = [&](size_t i) {
                if (i == 0) head.seekg(0);
                check(bool(head.read(reinterpret_cast<char*>(w.data()), stride)));
                return w.data();
            };
            const Norms r = centered_norms(n, a.size(), row);
            const auto result = project(n, a.size(), row, a.data(), b.data(), t);
            std::printf("KL=%.17g span_bound=%.17g R2=%.17g R1=%.17g ideal_bound=%.17g\n",
                        result.kl, result.bound, r.r2, r.r1, certify(a.data(), b.data(), a.size(), r, 0, t));
        } else {
            const auto result = compare(a.size(), t, [&](size_t i) { return std::pair{a[i], b[i]}; });
            std::printf("KL=%.17g span=%.17g bound=%.17g\n", result.kl, result.span, result.bound);
        }
    } else {
        std::fprintf(stderr, "usage: kld_cert_test [--logits a b T | --head a b W T | --certify a b R2 [R1] eta T | --taps a b R2 R1 eta]\n");
        return 2;
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
