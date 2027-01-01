// SPDX-License-Identifier: MIT
// CPU unit tests for glimmer::sampling exact filtered Philox Gumbel-max sampler.
#include "glimmer/kernels/filtered_gumbel.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace glimmer::sampling;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void test_ordered_u32_bijection() {
    const std::vector<float> vals = {
        -20.0f, -19.9999f, -10.5f, -1.0f, -1e-6f, -1e-30f, -0.0f, 0.0f,
        1e-30f, 1e-6f, 0.5f, 1.0f, 10.5f, 19.9999f, 20.0f
    };
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint32_t u = f32_to_ordered_u32(vals[i]);
        const float rt = ordered_u32_to_f32(u);
        const float canon = (vals[i] == 0.0f) ? 0.0f : vals[i];
        require(rt == canon, "ordered_u32 round-trip mismatch");
        if (i > 0) {
            const float prev = (vals[i - 1] == 0.0f) ? 0.0f : vals[i - 1];
            const uint32_t up = f32_to_ordered_u32(prev);
            if (prev == canon) {
                require(up == u, "-0.0f and +0.0f must map to identical key");
            } else {
                require(up < u, "ordered_u32 must be strictly monotonic");
            }
        }
    }
}

void verify_radix_matches_sort(const std::vector<float>& z, uint64_t abs_pos,
                               const FilteredParams& params, const std::string& label) {
    std::vector<int> sup_sort, sup_radix;
    const int tok_sort = filtered_gumbel_cpu_ref_softcapped(
        z.data(), int(z.size()), abs_pos, params, &sup_sort);
    const int tok_radix = filtered_gumbel_radix_cpu_ref_softcapped(
        z.data(), int(z.size()), abs_pos, params, &sup_radix);
    std::sort(sup_sort.begin(), sup_sort.end());
    std::sort(sup_radix.begin(), sup_radix.end());
    require(sup_sort == sup_radix, "support mismatch in " + label);
    require(tok_sort == tok_radix, "sampled token mismatch in " + label);
}

void test_randomized_and_adversarial_filters() {
    std::mt19937 rng(20261231u);
    std::normal_distribution<float> norm(0.0f, 4.0f);

    const std::vector<FilteredParams> configs = {
        {11ULL, 1.0, 1.0, 0.0, 1, 0},
        {22ULL, 1.0, 1.0, 0.0, 16, 0},
        {33ULL, 1.0, 1.0, 0.0, 64, 0},
        {44ULL, 1.0, 1.0, 0.0, 256, 0},
        {55ULL, 1.0, 1.0, 0.05, 0, 0},
        {66ULL, 1.0, 1.0, 0.25, 0, 0},
        {77ULL, 1.0, 1.0, 1.0, 0, 0},
        {88ULL, 1.0, 0.05, 0.0, 0, 0},
        {99ULL, 1.0, 0.50, 0.0, 0, 0},
        {101ULL, 1.0, 0.95, 0.0, 0, 0},
        {102ULL, 1.0, 0.95, 0.0, 64, 0},      // Meta official default
        {103ULL, 0.8, 0.95, 0.05, 0, 0},      // pure nucleus + min_p
        {104ULL, 0.8, 0.90, 0.05, 40, 0},     // combined top_k + min_p + top_p
        {105ULL, 0.2, 0.80, 0.10, 20, 0},     // low temp combined
        {106ULL, 1.8, 0.92, 0.02, 128, 0},    // high temp combined
    };

    // 1. Continuous softcapped random logits (2048 vocab)
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<float> z(2048);
        for (float& v : z) v = softcap_raw_host(norm(rng) * 5.0f);
        for (size_t c = 0; c < configs.size(); ++c) {
            FilteredParams p = configs[c];
            p.seed += uint64_t(trial * 97);
            verify_radix_matches_sort(z, uint64_t(100 + trial), p,
                                      "random_trial_" + std::to_string(trial) + "_cfg_" + std::to_string(c));
        }
    }

    // 2. Adversarial: all identical logits (including -0.0f / +0.0f mix)
    {
        std::vector<float> z(1024);
        for (int i = 0; i < 1024; ++i) z[i] = (i & 1) ? -0.0f : 0.0f;
        for (size_t c = 0; c < configs.size(); ++c) {
            verify_radix_matches_sort(z, 777ULL, configs[c], "all_zero_ties_cfg_" + std::to_string(c));
        }
    }

    // 3. Adversarial: quantized plateaus straddling top_k and top_p boundaries
    {
        std::vector<float> z(1500);
        for (int i = 0; i < 1500; ++i) {
            const int bucket = (i * 17) % 12;
            z[i] = softcap_raw_host(float(bucket - 6) * 4.0f);
        }
        for (size_t c = 0; c < configs.size(); ++c) {
            verify_radix_matches_sort(z, 999ULL, configs[c], "plateaus_cfg_" + std::to_string(c));
        }
    }

    // 4. Edge cases: NaN/Inf, top_k=1, top_k=V, min_p=1.0, tiny temp/top_p, near-1 top_p, prime n=17
    {
        std::vector<float> z_nan(17);
        for (int i = 0; i < 17; ++i) z_nan[i] = (i % 4 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                              : (i % 5 == 0) ? std::numeric_limits<float>::infinity()
                                              : softcap_raw_host(float(i - 8) * 3.5f);
        const std::vector<FilteredParams> edge_cfgs = {
            {201ULL, 1.0, 1.0, 0.0, 1, 0},
            {202ULL, 1.0, 1.0, 0.0, 17, 0},
            {203ULL, 1.0, 1.0, 1.0, 0, 0},
            {204ULL, 1e-4, 0.95, 0.0, 0, 0},
            {205ULL, 1.0, 1e-9, 0.0, 0, 0},
            {206ULL, 1.0, 0.99999999, 0.0, 0, 0},
            {207ULL, 0.5, 0.5, 0.5, 5, 0},
        };
        for (size_t c = 0; c < edge_cfgs.size(); ++c) {
            verify_radix_matches_sort(z_nan, 321ULL, edge_cfgs[c], "nan_prime17_cfg_" + std::to_string(c));
        }
        std::vector<float> all_nan(32, std::numeric_limits<float>::quiet_NaN());
        verify_radix_matches_sort(all_nan, 444ULL, edge_cfgs[0], "all_nan");
    }
}

void test_chi_squared_exactness() {
    // 16-token distribution tested under combined top_k=8, min_p=0.05, top_p=0.90, T=0.8.
    const std::vector<float> z = {
        3.2f, 2.9f, 2.6f, 2.1f, 1.8f, 1.5f, 1.1f, 0.7f,
        0.5f, 0.2f, -0.5f, -1.0f, -2.0f, -3.0f, -5.0f, -8.0f
    };
    FilteredParams p{};
    p.seed = 424242ULL;
    p.temp = 0.8;
    p.top_k = 8;
    p.min_p = 0.05;
    p.top_p = 0.90;

    std::vector<int> support;
    filtered_gumbel_cpu_ref_softcapped(z.data(), int(z.size()), 0ULL, p, &support);
    require(support.size() >= 3 && support.size() <= 8, "expected nontrivial filtered support");

    double peak = -1e300;
    for (int id : support) peak = std::max(peak, double(z[id]));
    std::vector<double> probs(z.size(), 0.0);
    double sum = 0.0;
    for (int id : support) {
        probs[id] = std::exp((double(z[id]) - peak) / p.temp);
        sum += probs[id];
    }
    for (int id : support) probs[id] /= sum;

    constexpr int kDraws = 60000;
    std::vector<int> counts(z.size(), 0);
    for (int step = 0; step < kDraws; ++step) {
        const int tok = filtered_gumbel_radix_cpu_ref_softcapped(z.data(), int(z.size()), uint64_t(step), p);
        require(probs[tok] > 0.0, "sampled token outside filtered support");
        ++counts[tok];
    }

    double chi2 = 0.0;
    for (int id : support) {
        const double expected = double(kDraws) * probs[id];
        const double diff = double(counts[id]) - expected;
        chi2 += (diff * diff) / expected;
    }
    const int df = int(support.size()) - 1;
    // Generous 99.9% upper critical bound (df + 6*sqrt(2*df)) to avoid flakiness while catching bias.
    const double bound = double(df) + 6.0 * std::sqrt(2.0 * double(df));
    require(chi2 < bound, "chi-squared goodness-of-fit failed: chi2=" + std::to_string(chi2) +
                              " df=" + std::to_string(df));
    std::cout << "chi2=" << chi2 << " df=" << df << " support=" << support.size() << "\n";
}
}  // namespace

int main() try {
    test_ordered_u32_bijection();
    test_randomized_and_adversarial_filters();
    test_chi_squared_exactness();
    std::cout << "PASS glimmer86_filtered_gumbel\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL glimmer86_filtered_gumbel: " << e.what() << "\n";
    return 1;
}
