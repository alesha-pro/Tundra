// SPDX-License-Identifier: MIT
// Compiled three times. Keep the eight integer lanes and the final FP32
// reduction identical, including signed-byte wrap for an activation of -128.
#include "ds4_lane.hpp"
#include "../quant/x86/tier_common.hpp"

namespace strata::ds4::gguf {
namespace {
template<bool Three>
inline __m256i codes(const uint8_t* p) {
    if constexpr (Three)
        return _mm256_set_epi32(iq3xxs_grid[p[7]], iq3xxs_grid[p[6]], iq3xxs_grid[p[5]], iq3xxs_grid[p[4]],
                                iq3xxs_grid[p[3]], iq3xxs_grid[p[2]], iq3xxs_grid[p[1]], iq3xxs_grid[p[0]]);
    return _mm256_set_epi64x(iq2xxs_grid[p[3]], iq2xxs_grid[p[2]], iq2xxs_grid[p[1]], iq2xxs_grid[p[0]]);
}
inline __m256i signs(uint32_t s) {
    return _mm256_set_epi64x(ksigns64[(s >> 21) & 127], ksigns64[(s >> 14) & 127],
                             ksigns64[(s >> 7) & 127], ksigns64[s & 127]);
}
template<bool Three>
float dot(int n, const uint8_t* x, const uint8_t* y) {
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < n / 256; ++b, x += Three ? 98 : 66, y += 292) {
        uint16_t h;
        float dy;
        std::memcpy(&h, x, 2);
        std::memcpy(&dy, y, 4);
#if DS4_WIDTH == 256
        __m256i sum = _mm256_setzero_si256();
#else
        __m512i wide = _mm512_setzero_si512();
#endif
        for (int j = 0; j < 8; j += DS4_WIDTH / 256) {
            const uint8_t* p = x + 2 + j * 8;
            const uint8_t* s = Three ? x + 66 + j * 4 : p + 4;
            uint32_t a;
            std::memcpy(&a, s, 4);
            const int scale = 1 + 2 * (a >> 28);
            const uint8_t* q = y + 4 + j * 32;
#if DS4_WIDTH == 256
            const auto mask = signs(a);
            const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
            const auto act = _mm256_sub_epi8(_mm256_xor_si256(v, mask), mask);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(codes<Three>(p), act),
                                                          _mm256_set1_epi16(scale)));
#else
            uint32_t c;
            std::memcpy(&c, s + (Three ? 4 : 8), 4);
            const int scale2 = 1 + 2 * (c >> 28);
            const auto mask = _mm512_inserti64x4(_mm512_castsi256_si512(signs(a)), signs(c), 1);
            const auto w = _mm512_inserti64x4(_mm512_castsi256_si512(codes<Three>(p)), codes<Three>(p + 8), 1);
            const auto act = _mm512_sub_epi8(_mm512_xor_si512(_mm512_loadu_si512(q), mask), mask);
#if DS4_VNNI
            const auto mul = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(scale), _mm512_set1_epi32(scale2));
            const auto prod = _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w, act), mul);
#else
            const auto mul = _mm512_mask_blend_epi16(0xffff0000u, _mm512_set1_epi16(scale), _mm512_set1_epi16(scale2));
            const auto prod = _mm512_madd_epi16(_mm512_maddubs_epi16(w, act), mul);
#endif
            wide = _mm512_add_epi32(wide, prod);
#endif
        }
#if DS4_WIDTH == 512
        const auto sum = _mm256_add_epi32(_mm512_castsi512_si256(wide), _mm512_extracti64x4_epi64(wide, 1));
#endif
        const float d = quant::h2f(h) * dy;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(Three ? d * 0.25f : d), _mm256_cvtepi32_ps(sum), acc);
    }
    const auto lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    const auto pair = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    const float v = _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
    return Three ? v : v * 0.125f;
}
}
void DS4_DOT(int type, int n, float* dst, const void* w, const void* act) {
    const auto* x = static_cast<const uint8_t*>(w);
    const auto* y = static_cast<const uint8_t*>(act);
    *dst = type == 16 ? dot<false>(n, x, y) : dot<true>(n, x, y);
}
}
