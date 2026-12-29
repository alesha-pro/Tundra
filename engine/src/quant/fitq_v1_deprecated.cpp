// SPDX-License-Identifier: MIT
// src/quant/fitq_v1_deprecated.cpp - DEPRECATED FITQ 1.0 legacy codecs (t2..t6).
//
// Compiled only when TUNDRA_FITQ_V1 is enabled. Delete this file and fitq_v1_deprecated.hpp
// once FITQ 1.0 checkpoints are retired in favor of FITQ 2.0.
#define TUNDRA_FITQ_V1_INTERNAL 1
#include "strata/quant/fitq_v1_deprecated.hpp"

#include <cstring>

namespace strata::quant::fitq::v1_deprecated {
namespace {

constexpr FitqCodeSpec kV1Specs[] = {
    {FitqCode::V1_T2,   "t2",   FitqFamily::V1SyAv, 4, 32,  8, 0, 1u, 0u, 16, 32347, 0u, true,  true},
    {FitqCode::V1_T2p5, "t2p5", FitqFamily::V1SyAv, 4, 32, 10, 0, 1u, 0u, 20, 32347, 0u, true,  true},
    {FitqCode::V1_T3,   "t3",   FitqFamily::V1SyAv, 4, 32, 12, 0, 1u, 0u, 24, 32347, 0u, true,  true},
    {FitqCode::V1_T3p5, "t3p5", FitqFamily::Q2,     4, 24,  6, 2, 1u, 4u, 28,  5376, 0u, false, true},
    {FitqCode::V1_T4,   "t4",   FitqFamily::Q3,     4, 32,  8, 2, 1u, 4u, 32,  7296, 0u, false, true},
    {FitqCode::V1_T5,   "t5",   FitqFamily::Q3,     4, 32,  8, 3, 4u, 7u, 40, 29312, 0u, true,  true},
    {FitqCode::V1_T6,   "t6",   FitqFamily::Q3,     4, 32,  8, 4, 4u, 3u, 48, 28800, 0u, true,  true},
};

inline uint32_t get_bit_msb(const uint32_t* w, int bit_pos) noexcept {
    return (w[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1u;
}

inline uint32_t extract_window_msb(const uint32_t* w, int B, int end_bit, int L) noexcept {
    uint32_t s = 0;
    for (int i = 0; i < L; ++i) {
        int pos = (end_bit - L + i) % B;
        if (pos < 0) pos += B;
        s = (s << 1) | get_bit_msb(w, pos);
    }
    return s;
}

inline uint32_t word_syav(uint32_t x, int t) noexcept {
    const uint32_t r1 = x * kSyAvK[t & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

inline uint32_t coarse_q2(uint32_t x, int phase) noexcept {
    const uint32_t A = x * kHashK0[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

inline uint32_t coarse_q3(uint32_t x, int phase) noexcept {
    const uint32_t A = x * kHashK0[phase & 3];
    const uint32_t B = x * kHashK1[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

inline uint32_t fine_word_v1(const uint32_t* wf, int t, int f_bits) noexcept {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 3) {
        const int g = t >> 3;
        const int s = t & 7;
        switch (s) {
            case 0: return wf[3 * g + 0] & 0x07070707u;
            case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
            case 2: return wf[3 * g + 1] & 0x07070707u;
            case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
            case 4: return wf[3 * g + 2] & 0x07070707u;
            case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
            case 6: return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
            default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        const uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

}  // namespace

const FitqCodeSpec* code_spec_v1(FitqCode code) noexcept {
    for (const auto& s : kV1Specs) {
        if (s.code == code) return &s;
    }
    return nullptr;
}

FitqCode parse_code_v1(std::string_view name) noexcept {
    for (const auto& s : kV1Specs) {
        if (name == s.name) return s.code;
    }
    return FitqCode::Unknown;
}

int check_ring_pad_bits_v1(const FitqCodeSpec& spec, const uint32_t* words, int n_vals) noexcept {
    if (words == nullptr || !spec.is_v1_deprecated) return -1;
    if (n_vals <= 0 || n_vals > 256 || (n_vals & 31) != 0) return -1;
    const int n_steps = n_vals / spec.V;
    if (n_steps * spec.kS_c < spec.L) return -1;
    const int B_c = n_steps * spec.kS_c;
    const int wc = (B_c + 31) / 32;
    const int cpad = 32 * wc - B_c;
    if (cpad > 0 && (words[wc - 1] & ((1u << cpad) - 1u)) != 0u) return -2;
    return 0;
}

bool decode_ring_v1_u8(const FitqCodeSpec& spec, const uint32_t* words, int n_vals, uint8_t* out_q) noexcept {
    if (words == nullptr || out_q == nullptr || !spec.is_v1_deprecated) return false;
    if (n_vals <= 0 || n_vals > 256 || (n_vals & 31) != 0) return false;
    const int n_steps = n_vals / spec.V;
    if (n_steps * spec.kS_c < spec.L) return false;

    const int B_c = n_steps * spec.kS_c;
    const int wc = (B_c + 31) / 32;

    if (spec.family == FitqFamily::V1SyAv) {
        for (int t = 0; t < n_steps; ++t) {
            const uint32_t st = extract_window_msb(words, B_c, (t + 1) * spec.kS_c, spec.L);
            const uint32_t r = word_syav(st, t);
            for (int v = 0; v < 4; ++v) out_q[4 * t + v] = static_cast<uint8_t>(r >> (8 * v));
        }
        return true;
    }

    const uint32_t* wf = words + wc;
    for (int t = 0; t < n_steps; ++t) {
        const uint32_t st = extract_window_msb(words, B_c, (t + 1) * spec.kS_c, spec.L);
        const uint32_t cv = (spec.family == FitqFamily::Q2) ? coarse_q2(st, t) : coarse_q3(st, t);
        const uint32_t fv = fine_word_v1(wf, t, spec.f_bits);
        const uint32_t r = spec.sc * cv + spec.delta * fv;
        for (int v = 0; v < 4; ++v) out_q[4 * t + v] = static_cast<uint8_t>(r >> (8 * v));
    }
    return true;
}

}  // namespace strata::quant::fitq::v1_deprecated
