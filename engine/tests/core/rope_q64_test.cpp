// SPDX-License-Identifier: MIT
#include "strata/kernels/rope_q64.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

#ifdef STRATA_Q64_QUAD_REFERENCE
#include <boost/multiprecision/cpp_bin_float.hpp>
using Real = boost::multiprecision::cpp_bin_float_quad;
#else
using Real = long double;
#endif

namespace {

int64_t ordered(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const int64_t mag = bits & 0x7fffffffu;
    return bits >> 31 ? -mag : mag;
}

struct Error {
    int64_t ulp = 0;
    double radians = 0;

    void add(float c, float s, double ref_c, double ref_s) {
        ulp = std::max({ulp, std::abs(ordered(c) - ordered(float(ref_c))),
                             std::abs(ordered(s) - ordered(float(ref_s)))});
        radians = std::max(radians, std::abs(std::atan2(s * ref_c - c * ref_s, c * ref_c + s * ref_s)));
    }
};

template<int N>
bool check(const char* name, int base, const uint64_t (&steps)[N]) {
    using std::pow;
    using std::cos;
    using std::sin;
    Real omega[N];
    for (int i = 0; i < N; ++i) {
        omega[i] = pow(Real(base), -Real(i) / N);
#ifdef STRATA_Q64_QUAD_REFERENCE
        const Real scaled = omega[i] * pow(Real(2), 63) / acos(Real(-1));
        if (abs(scaled - Real(steps[i])) >= Real(0.5)) return false;
#endif
    }
    bool ok = true;
    for (int p : {0, 4096, 32768, 131072, 248000, 262144, 1048576, 10000000}) {
        Error stock, q64;
        for (int i = 0; i < N; ++i) {
            const Real angle = p * omega[i];
            const double rc = double(cos(angle)), rs = double(sin(angle));
            const float freq = N == 32 ? powf(powf(float(base), -1.f / N), float(i))
                                       : 1.f / powf(float(base), float(i) / N);
            const float a = float(p) * freq;
            stock.add(cosf(a), sinf(a), rc, rs);
            float c, s;
            strata::kernels::rope_q64::rotate(steps[i], p, c, s);
            q64.add(c, s, rc, rs);
        }
        std::printf("%s p=%d stock %.7g rad %lld ULP, Q64 %.7g rad %lld ULP\n",
                    name, p, stock.radians, (long long) stock.ulp, q64.radians, (long long) q64.ulp);
        ok &= q64.ulp <= 2 && q64.radians < 8e-8;
        if (p >= 4096) ok &= q64.radians < stock.radians;
    }
    return ok;
}

}  // namespace

int main() {
    using namespace strata::kernels::rope_q64;
    std::printf("Reference mantissa: %d bits\n", std::numeric_limits<Real>::digits);
    bool ok = check("Qwen4", 10000000, qwen4);
    ok &= check("Muse-Glimmer", 500000, glimmer);
    for (int p = -4; p <= 4; ++p) {
        float c, s;
        rotate(uint64_t(1) << 62, p, c, s);
        constexpr int cosines[] = {1, 0, -1, 0};
        ok &= c == cosines[(p + 4) % 4] && s == cosines[(p + 7) % 4];
    }
    std::puts(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
