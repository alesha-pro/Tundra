// SPDX-License-Identifier: MIT
// src/kernels/cuda/fitq/fitq_dev_codes.cuh - Zero-spill device decoders for all 15 FITQ 2.0 codes + plain8.
//
// Reads a 16x16 tile's words from shared memory (`s_w[0..W-1]`) so dynamic indexing never spills to local memory.
// Each lane in a 32-lane warp decodes 8 consecutive columns of one tile row:
//   row_in_tile = lane >> 1 (0..15), half = lane & 1 (0 -> cols 0..7, 1 -> cols 8..15).
// Returns two packed uint32_t words (q0 = cols 0..3, q1 = cols 4..7) of unsigned uint8 q values (or s8 if xor80).
#pragma once

#include "strata/quant/fitq_codecs.hpp"

#include <cstdint>

#ifdef TUNDRA_FITQ_V1
#include "fitq_v1_dev_codes.cuh"
#endif

namespace strata::kernels::fitq::dev {

using strata::quant::fitq::FitqCode;

__device__ __forceinline__ uint32_t hash_k0(int ph) {
    return (ph == 0) ? 0xA4B0A0D3u : (ph == 1) ? 0x56A38BFBu : (ph == 2) ? 0x67BC822Du : 0xED744423u;
}

__device__ __forceinline__ uint32_t hash_k1(int ph) {
    return (ph == 0) ? 0xCA260199u : (ph == 1) ? 0xE0A3BAE7u : (ph == 2) ? 0x30541CA5u : 0x6764AA37u;
}

// Fast branch-free circular MSB-first L-bit window from shared memory s_w[0..wc-1] where B = 32 * wc.
__device__ __forceinline__ uint32_t win_msb_smem(const uint32_t* s_w, int wc, int end_bit, int L) {
    const int B = wc << 5;
    int start = end_bit - L;
    if (start < 0) start += B;
    const int i0 = start >> 5;
    const int off = start & 31;
    const int i1 = (i0 + 1 == wc) ? 0 : (i0 + 1);
    const uint32_t v = (off == 0) ? s_w[i0] : __funnelshift_l(s_w[i1], s_w[i0], static_cast<unsigned>(off));
    return (L == 32) ? v : (v >> (32 - L));
}

__device__ __forceinline__ uint32_t fine_word_smem(const uint32_t* pw, int t, int f_bits) {
    if (f_bits == 1) {
        return (pw[t >> 3] >> (t & 7)) & 0x01010101u;
    }
    if (f_bits == 2) {
        return (pw[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    }
    if (f_bits == 3) {
        const int g = t >> 3;
        const int s = t & 7;
        if (s == 0) return pw[3 * g + 0] & 0x07070707u;
        if (s == 1) return (pw[3 * g + 0] >> 3) & 0x07070707u;
        if (s == 2) return pw[3 * g + 1] & 0x07070707u;
        if (s == 3) return (pw[3 * g + 1] >> 3) & 0x07070707u;
        if (s == 4) return pw[3 * g + 2] & 0x07070707u;
        if (s == 5) return (pw[3 * g + 2] >> 3) & 0x07070707u;
        if (s == 6) return ((pw[3 * g + 0] >> 6) & 0x03030303u) | ((pw[3 * g + 1] >> 4) & 0x04040404u);
        return ((pw[3 * g + 1] >> 7) & 0x01010101u) | ((pw[3 * g + 2] >> 5) & 0x06060606u);
    }
    if (f_bits == 4) {
        const uint32_t u = pw[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

__device__ __forceinline__ uint32_t q2_word(uint32_t X) {
    return X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t q3_word(uint32_t A, uint32_t B) {
    return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t q4_word(uint32_t A, uint32_t B) {
    return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
}

// Tile word count W for any FITQ 2.0 or deprecated FITQ 1.0 code (64 for plain8).
__host__ __device__ __forceinline__ int tile_words_for_code(uint8_t code_u8) {
    switch (static_cast<FitqCode>(code_u8)) {
        case FitqCode::Fq0p5:  return 4;
        case FitqCode::Fq0p75: return 6;
        case FitqCode::Fq1:    return 8;
        case FitqCode::Fq1p25: return 10;
        case FitqCode::Fq1p5:  return 12;
        case FitqCode::Fq1p75: return 14;
        case FitqCode::Fq2:    return 16;
        case FitqCode::Fq2p5:  return 20;
        case FitqCode::Fq3:    return 24;
        case FitqCode::Fq3p5:  return 28;
        case FitqCode::Fq4:    return 32;
        case FitqCode::Fq4p5:  return 36;
        case FitqCode::Fq5:    return 40;
        case FitqCode::Fq5p5:  return 44;
        case FitqCode::Fq6:    return 48;
        case FitqCode::Plain8: return 64;
#ifdef TUNDRA_FITQ_V1
        case FitqCode::V1_T2:   return 16;
        case FitqCode::V1_T2p5: return 20;
        case FitqCode::V1_T3:   return 24;
        case FitqCode::V1_T3p5: return 28;
        case FitqCode::V1_T4:   return 32;
        case FitqCode::V1_T5:   return 40;
        case FitqCode::V1_T6:   return 48;
#endif
        default: return 0;
    }
}

// Decode 8 consecutive weights (2 packed uint32 words of 4 uint8 values each) for (row_in_tile, half)
// from a 16x16 tile loaded in shared memory `s_w`.
// Returns raw unsigned uint8 values in q0 (cols 0..3) and q1 (cols 4..7).
__device__ __forceinline__ void decode_half_row_smem(
    uint8_t code_u8,
    const uint32_t* s_w,
    int row_in_tile,
    int half,
    uint32_t& q0,
    uint32_t& q1) {
    const FitqCode code = static_cast<FitqCode>(code_u8);

    // V=16 codes (1 step = entire 16-col row)
    if (code == FitqCode::Fq0p5 || code == FitqCode::Fq0p75) {
        const int t = row_in_tile;
        const int wc = (code == FitqCode::Fq0p5) ? 4 : 6;
        const int ksc = (code == FitqCode::Fq0p5) ? 8 : 12;
        const uint32_t st = win_msb_smem(s_w, wc, (t + 1) * ksc, 32);
        const uint32_t A = st * hash_k0(t & 3);
        const uint32_t src = (code == FitqCode::Fq0p5) ? A : (A - ((A >> 1) & 0x55555555u));
        const int s0 = half * 4;
        q0 = (src >> s0) & 0x03030303u;
        q1 = (src >> (s0 + 2)) & 0x03030303u;
        return;
    }

    // V=8 codes (1 step = 8 cols = one half-row)
    if (code == FitqCode::Fq1 || code == FitqCode::Fq1p25 || code == FitqCode::Fq1p5) {
        const int t = 2 * row_in_tile + half;
        const int wc = (code == FitqCode::Fq1) ? 8 : (code == FitqCode::Fq1p25) ? 10 : 12;
        const int ksc = (code == FitqCode::Fq1) ? 8 : (code == FitqCode::Fq1p25) ? 10 : 12;
        const uint32_t st = win_msb_smem(s_w, wc, (t + 1) * ksc, 32);
        const int ph = t & 3;
        const uint32_t A = st * hash_k0(ph);
        if (code == FitqCode::Fq1) {
            q0 = A & 0x0F0F0F0Fu;
            q1 = (A >> 4) & 0x0F0F0F0Fu;
        } else {
            const uint32_t B = st * hash_k1(ph);
            q0 = q2_word(A);
            q1 = q2_word(B);
        }
        return;
    }

#ifdef TUNDRA_FITQ_V1
    // Deprecated FITQ 1.0 legacy codes (t2..t6)
    if (code_u8 >= static_cast<uint8_t>(FitqCode::V1_T2) && code_u8 <= static_cast<uint8_t>(FitqCode::V1_T6)) {
        v1_deprecated::decode_half_row_v1_smem(code_u8, s_w, row_in_tile, half, q0, q1);
        return;
    }
#endif

    // V=4 FITQ 2.0 codes (2 steps = 8 cols = one half-row)
    int wc = 16, ksc = 8, L = 32, fb = 0, mode = 2; // mode: 1=Q2, 2=Q3, 3=Q4
    uint32_t sc = 1u, delta = 0u;
    switch (code) {
        case FitqCode::Fq1p75: wc = 14; ksc = 7;  L = 32; fb = 0; mode = 1; sc = 1u; delta = 0u; break;
        case FitqCode::Fq2:    wc = 16; ksc = 8;  L = 32; fb = 0; mode = 2; sc = 1u; delta = 0u; break;
        case FitqCode::Fq2p5:  wc = 20; ksc = 10; L = 32; fb = 0; mode = 2; sc = 1u; delta = 0u; break;
        case FitqCode::Fq3:    wc = 16; ksc = 8;  L = 32; fb = 1; mode = 1; sc = 1u; delta = 8u; break;
        case FitqCode::Fq3p5:  wc = 12; ksc = 6;  L = 24; fb = 2; mode = 1; sc = 1u; delta = 4u; break;
        case FitqCode::Fq4:    wc = 16; ksc = 8;  L = 32; fb = 2; mode = 2; sc = 1u; delta = 4u; break;
        case FitqCode::Fq4p5:  wc = 20; ksc = 10; L = 32; fb = 2; mode = 2; sc = 1u; delta = 4u; break;
        case FitqCode::Fq5:    wc = 16; ksc = 8;  L = 32; fb = 3; mode = 2; sc = 4u; delta = 7u; break;
        case FitqCode::Fq5p5:  wc = 12; ksc = 6;  L = 24; fb = 4; mode = 2; sc = 3u; delta = 4u; break;
        case FitqCode::Fq6:    wc = 16; ksc = 8;  L = 32; fb = 4; mode = 3; sc = 3u; delta = 4u; break;
        default: q0 = 0u; q1 = 0u; return;
    }

    const int t0 = 4 * row_in_tile + 2 * half;
    const uint32_t* pw = s_w + wc;

    auto eval_step = [&](int t) -> uint32_t {
        const uint32_t st = win_msb_smem(s_w, wc, (t + 1) * ksc, L);
        const int ph = t & 3;
        const uint32_t A = st * hash_k0(ph);
        uint32_t cw = 0u;
        if (mode == 1) {
            cw = q2_word(A);
        } else {
            const uint32_t B = st * hash_k1(ph);
            cw = (mode == 2) ? q3_word(A, B) : q4_word(A, B);
        }
        if (fb == 0) return cw;
        const uint32_t fw = fine_word_smem(pw, t, fb);
        return sc * cw + delta * fw;
    };

    q0 = eval_step(t0);
    q1 = eval_step(t0 + 1);
}

// Compact hoisted code parameters computed ONCE outside the K-loop (zero per-tile switch overhead).
struct HoistedCode {
    uint8_t kind;    // 0=V16Lin, 1=V16Tern, 2=U4V8, 3=V8Q2, 4=V4Q2, 5=V4Q3, 6=V4Q4, 7=V1SyAv, 8=V1SpQ2, 9=V1SpQ3
    uint8_t wc;
    uint8_t ksc;
    uint8_t L;
    uint8_t fb;
    uint8_t sc;
    uint8_t delta;
    uint8_t w_words;
};

__device__ __forceinline__ HoistedCode hoist_code(uint8_t code_u8) {
    HoistedCode h{5, 16, 8, 32, 0, 1, 0, 16};
    switch (static_cast<FitqCode>(code_u8)) {
        case FitqCode::Fq0p5:  h = {0,  4,  8, 32, 0, 1, 0,  4}; break;
        case FitqCode::Fq0p75: h = {1,  6, 12, 32, 0, 1, 0,  6}; break;
        case FitqCode::Fq1:    h = {2,  8,  8, 32, 0, 1, 0,  8}; break;
        case FitqCode::Fq1p25: h = {3, 10, 10, 32, 0, 1, 0, 10}; break;
        case FitqCode::Fq1p5:  h = {3, 12, 12, 32, 0, 1, 0, 12}; break;
        case FitqCode::Fq1p75: h = {4, 14,  7, 32, 0, 1, 0, 14}; break;
        case FitqCode::Fq2:    h = {5, 16,  8, 32, 0, 1, 0, 16}; break;
        case FitqCode::Fq2p5:  h = {5, 20, 10, 32, 0, 1, 0, 20}; break;
        case FitqCode::Fq3:    h = {4, 16,  8, 32, 1, 1, 8, 24}; break;
        case FitqCode::Fq3p5:  h = {4, 12,  6, 24, 2, 1, 4, 28}; break;
        case FitqCode::Fq4:    h = {5, 16,  8, 32, 2, 1, 4, 32}; break;
        case FitqCode::Fq4p5:  h = {5, 20, 10, 32, 2, 1, 4, 36}; break;
        case FitqCode::Fq5:    h = {5, 16,  8, 32, 3, 4, 7, 40}; break;
        case FitqCode::Fq5p5:  h = {5, 12,  6, 24, 4, 3, 4, 44}; break;
        case FitqCode::Fq6:    h = {6, 16,  8, 32, 4, 3, 4, 48}; break;
#ifdef TUNDRA_FITQ_V1
        case FitqCode::V1_T2:   h = {7, 16,  8, 32, 0, 1, 0, 16}; break;
        case FitqCode::V1_T2p5: h = {7, 20, 10, 32, 0, 1, 0, 20}; break;
        case FitqCode::V1_T3:   h = {7, 24, 12, 32, 0, 1, 0, 24}; break;
        case FitqCode::V1_T3p5: h = {8, 12,  6, 24, 2, 1, 4, 28}; break;
        case FitqCode::V1_T4:   h = {9, 16,  8, 32, 2, 1, 4, 32}; break;
        case FitqCode::V1_T5:   h = {9, 16,  8, 32, 3, 4, 7, 40}; break;
        case FitqCode::V1_T6:   h = {9, 16,  8, 32, 4, 4, 3, 48}; break;
#endif
        default: break;
    }
    return h;
}

__device__ __forceinline__ void decode_half_row_hoisted(
    const HoistedCode& h,
    const uint32_t* s_w,
    int row_in_tile,
    int half,
    uint32_t& q0,
    uint32_t& q1) {
    if (h.kind <= 1u) {
        const int t = row_in_tile;
        const uint32_t st = win_msb_smem(s_w, h.wc, (t + 1) * h.ksc, 32);
        const uint32_t A = st * hash_k0(t & 3);
        const uint32_t src = (h.kind == 0u) ? A : (A - ((A >> 1) & 0x55555555u));
        const int s0 = half * 4;
        q0 = (src >> s0) & 0x03030303u;
        q1 = (src >> (s0 + 2)) & 0x03030303u;
        return;
    }
    if (h.kind <= 3u) {
        const int t = 2 * row_in_tile + half;
        const uint32_t st = win_msb_smem(s_w, h.wc, (t + 1) * h.ksc, 32);
        const int ph = t & 3;
        const uint32_t A = st * hash_k0(ph);
        if (h.kind == 2u) {
            q0 = A & 0x0F0F0F0Fu;
            q1 = (A >> 4) & 0x0F0F0F0Fu;
        } else {
            const uint32_t B = st * hash_k1(ph);
            q0 = q2_word(A);
            q1 = q2_word(B);
        }
        return;
    }
    const int t0 = 4 * row_in_tile + 2 * half;
#ifdef TUNDRA_FITQ_V1
    if (h.kind == 7u) {
        auto sy = [&](int t) -> uint32_t {
            const uint32_t st = win_msb_smem(s_w, h.wc, (t + 1) * h.ksc, 32);
            const uint32_t r1 = st * v1_deprecated::syav_k(t & 3);
            return (r1 & 0x87878787u) * 0x11u + r1;
        };
        q0 = sy(t0);
        q1 = sy(t0 + 1);
        return;
    }
#endif
    const uint32_t* pw = s_w + h.wc;
    auto eval_v4 = [&](int t) -> uint32_t {
        const uint32_t st = win_msb_smem(s_w, h.wc, (t + 1) * h.ksc, h.L);
        const int ph = t & 3;
        const uint32_t A = st * hash_k0(ph);
        uint32_t cw = 0u;
        if (h.kind == 4u || h.kind == 8u) {
            cw = q2_word(A);
        } else {
            const uint32_t B = st * hash_k1(ph);
            cw = (h.kind == 6u) ? q4_word(A, B) : q3_word(A, B);
        }
        if (h.fb == 0u) return cw;
        return static_cast<uint32_t>(h.sc) * cw + static_cast<uint32_t>(h.delta) * fine_word_smem(pw, t, h.fb);
    };
    q0 = eval_v4(t0);
    q1 = eval_v4(t0 + 1);
}

__device__ __forceinline__ void load_tile_smem(const uint32_t* __restrict__ src, uint32_t* __restrict__ sw,
                                               int w_words, uint32_t lane) {
    if ((w_words & 3) == 0 && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0)) {
        const uint32_t n4 = static_cast<uint32_t>(w_words >> 2);
        if (lane < n4) {
            reinterpret_cast<uint4*>(sw)[lane] = reinterpret_cast<const uint4*>(src)[lane];
        }
    } else {
        for (int i = static_cast<int>(lane); i < w_words; i += 32) sw[i] = src[i];
    }
    __syncwarp();
}

// Compile-time specialized inner-loop tile dot for zero runtime branching and minimal register pressure.
template <int KIND, int WC, int KSC, int L, int FB, uint32_t SC, uint32_t DELTA, int W_WORDS>
__device__ __forceinline__ void decode_half_row_const(
    const uint32_t* __restrict__ s_w,
    int row_in_tile,
    int half,
    uint32_t& q0,
    uint32_t& q1) {
    if constexpr (KIND <= 1) {
        const int t = row_in_tile;
        const uint32_t st = win_msb_smem(s_w, WC, (t + 1) * KSC, 32);
        const uint32_t A = st * hash_k0(t & 3);
        const uint32_t src = (KIND == 0) ? A : (A - ((A >> 1) & 0x55555555u));
        const int s0 = half * 4;
        q0 = (src >> s0) & 0x03030303u;
        q1 = (src >> (s0 + 2)) & 0x03030303u;
    } else if constexpr (KIND <= 3) {
        const int t = 2 * row_in_tile + half;
        const uint32_t st = win_msb_smem(s_w, WC, (t + 1) * KSC, 32);
        const int ph = t & 3;
        const uint32_t A = st * hash_k0(ph);
        if constexpr (KIND == 2) {
            q0 = A & 0x0F0F0F0Fu;
            q1 = (A >> 4) & 0x0F0F0F0Fu;
        } else {
            const uint32_t B = st * hash_k1(ph);
            q0 = q2_word(A);
            q1 = q2_word(B);
        }
    } else if constexpr (KIND == 7) {
#ifdef TUNDRA_FITQ_V1
        const int t0 = 4 * row_in_tile + 2 * half;
        auto sy = [&](int t) -> uint32_t {
            const uint32_t st = win_msb_smem(s_w, WC, (t + 1) * KSC, 32);
            const uint32_t r1 = st * v1_deprecated::syav_k(t & 3);
            return (r1 & 0x87878787u) * 0x11u + r1;
        };
        q0 = sy(t0);
        q1 = sy(t0 + 1);
#else
        q0 = 0u; q1 = 0u;
#endif
    } else {
        const int t0 = 4 * row_in_tile + 2 * half;
        const uint32_t* pw = s_w + WC;
        auto eval_v4 = [&](int t) -> uint32_t {
            const uint32_t st = win_msb_smem(s_w, WC, (t + 1) * KSC, L);
            const int ph = t & 3;
            const uint32_t A = st * hash_k0(ph);
            uint32_t cw = 0u;
            if constexpr (KIND == 4 || KIND == 8) {
                cw = q2_word(A);
            } else if constexpr (KIND == 6) {
                cw = q4_word(A, st * hash_k1(ph));
            } else {
                cw = q3_word(A, st * hash_k1(ph));
            }
            if constexpr (FB == 0) {
                return cw;
            } else {
                return SC * cw + DELTA * fine_word_smem(pw, t, FB);
            }
        };
        q0 = eval_v4(t0);
        q1 = eval_v4(t0 + 1);
    }
}

// Lane-invariant precomputed metadata for all planar V=4 FITQ 2.0 codes with fb in {0,1,2,4}
// (fq2p5, fq3, fq3p5, fq4, fq4p5, fq5p5, fq6) and deprecated v1 t3p5, t4, t6.
// Computed ONCE per warp lane before the K-loop so every 16x16 tile decodes in ~14 ALU ops with zero branches.
struct PrecomputedV4Lane {
    uint32_t k0_0, k1_0, k0_1, k1_1;
    uint32_t xor_mask;
    uint32_t fw_mask;
    uint8_t  i0_a, i0_b, i1_a, i1_b;
    uint8_t  off0, off1, rshift, q_mode;  // q_mode: 0=Q2, 1=Q3, 2=Q4
    uint8_t  fw_idx, fs0, fs1, delta_sh;  // t0=even, t1=t0+1 share fw_idx for fb in {0,1,2,4}; base for fb==3
    uint8_t  sc_mode;                     // 0: sc=1, 1: sc=3, 2: fb3 (sc=4, delta=7)
    uint8_t  w_words;
    uint8_t  valid;
};

__host__ __device__ __forceinline__ bool is_precomputed_v4_code(uint8_t code_u8) {
    switch (static_cast<FitqCode>(code_u8)) {
        case FitqCode::Fq2p5: case FitqCode::Fq3: case FitqCode::Fq3p5:
        case FitqCode::Fq4:   case FitqCode::Fq4p5: case FitqCode::Fq5:
        case FitqCode::Fq5p5: case FitqCode::Fq6:
#ifdef TUNDRA_FITQ_V1
        case FitqCode::V1_T3p5: case FitqCode::V1_T4: case FitqCode::V1_T5: case FitqCode::V1_T6:
#endif
            return true;
        default:
            return false;
    }
}

__device__ __forceinline__ PrecomputedV4Lane precompute_v4_lane(uint8_t code_u8, int row_in_tile, int half) {
    PrecomputedV4Lane p{};
    int wc = 0, ksc = 0, L = 0, fb = 0;
    uint32_t xor_m = 0u;
    uint8_t qm = 0u, ww = 0u, dsh = 0u, scm = 0u;
    switch (static_cast<FitqCode>(code_u8)) {
        case FitqCode::Fq2p5:  qm = 1u; wc = 20; ksc = 10; L = 32; fb = 0; scm = 0u; dsh = 0u; ww = 20u; break;
        case FitqCode::Fq3:    qm = 0u; wc = 16; ksc = 8;  L = 32; fb = 1; scm = 0u; dsh = 3u; ww = 24u; break;
        case FitqCode::Fq3p5:  qm = 0u; wc = 12; ksc = 6;  L = 24; fb = 2; scm = 0u; dsh = 2u; ww = 28u; break;
        case FitqCode::Fq4:    qm = 1u; wc = 16; ksc = 8;  L = 32; fb = 2; scm = 0u; dsh = 2u; ww = 32u; break;
        case FitqCode::Fq4p5:  qm = 1u; wc = 20; ksc = 10; L = 32; fb = 2; scm = 0u; dsh = 2u; ww = 36u; break;
        case FitqCode::Fq5:    qm = 1u; wc = 16; ksc = 8;  L = 32; fb = 3; scm = 2u; dsh = 0u; ww = 40u; xor_m = 0x80808080u; break;
        case FitqCode::Fq5p5:  qm = 1u; wc = 12; ksc = 6;  L = 24; fb = 4; scm = 1u; dsh = 2u; ww = 44u; xor_m = 0x80808080u; break;
        case FitqCode::Fq6:    qm = 2u; wc = 16; ksc = 8;  L = 32; fb = 4; scm = 1u; dsh = 2u; ww = 48u; xor_m = 0x80808080u; break;
#ifdef TUNDRA_FITQ_V1
        case FitqCode::V1_T3p5: qm = 0u; wc = 12; ksc = 6; L = 24; fb = 2; scm = 0u; dsh = 2u; ww = 28u; break;
        case FitqCode::V1_T4:   qm = 1u; wc = 16; ksc = 8; L = 32; fb = 2; scm = 0u; dsh = 2u; ww = 32u; break;
        case FitqCode::V1_T5:   qm = 1u; wc = 16; ksc = 8; L = 32; fb = 3; scm = 2u; dsh = 0u; ww = 40u; xor_m = 0x80808080u; break;
        case FitqCode::V1_T6:   qm = 1u; wc = 16; ksc = 8; L = 32; fb = 4; scm = 3u; dsh = 0u; ww = 48u; xor_m = 0x80808080u; break;
#endif
        default:
            p.valid = 0u;
            return p;
    }

    const int B = wc << 5;
    const int t0 = 4 * row_in_tile + 2 * half;  // always even
    const int t1 = t0 + 1;
    int s0 = (t0 + 1) * ksc - L; if (s0 < 0) s0 += B;
    int s1 = (t1 + 1) * ksc - L; if (s1 < 0) s1 += B;
    const int i0a = s0 >> 5, i0b = (i0a + 1 == wc) ? 0 : (i0a + 1);
    const int i1a = s1 >> 5, i1b = (i1a + 1 == wc) ? 0 : (i1a + 1);

    p.i0_a = static_cast<uint8_t>(i0a);
    p.i0_b = static_cast<uint8_t>(i0b);
    p.i1_a = static_cast<uint8_t>(i1a);
    p.i1_b = static_cast<uint8_t>(i1b);
    p.off0 = static_cast<uint8_t>(s0 & 31);
    p.off1 = static_cast<uint8_t>(s1 & 31);
    p.rshift = static_cast<uint8_t>(32 - L);
    p.q_mode = qm;
    p.w_words = ww;
    p.sc_mode = scm;
    p.delta_sh = dsh;
    p.xor_mask = xor_m;

    const int ph0 = half ? 2 : 0;
    const int ph1 = half ? 3 : 1;
    p.k0_0 = hash_k0(ph0);
    p.k1_0 = hash_k1(ph0);
    p.k0_1 = hash_k0(ph1);
    p.k1_1 = hash_k1(ph1);

    if (fb == 0) {
        p.fw_idx = 0u; p.fs0 = 0u; p.fs1 = 0u; p.fw_mask = 0u;
    } else if (fb == 1) {
        p.fw_idx = static_cast<uint8_t>(wc + (t0 >> 3));
        p.fs0 = static_cast<uint8_t>(t0 & 7);
        p.fs1 = static_cast<uint8_t>(t1 & 7);
        p.fw_mask = 0x01010101u;
    } else if (fb == 2) {
        p.fw_idx = static_cast<uint8_t>(wc + (t0 >> 2));
        p.fs0 = static_cast<uint8_t>(2 * (t0 & 3));
        p.fs1 = static_cast<uint8_t>(2 * (t1 & 3));
        p.fw_mask = 0x03030303u;
    } else if (fb == 3) {
        p.fw_idx = static_cast<uint8_t>(wc + 3 * (t0 >> 3));
        p.fs0 = static_cast<uint8_t>(t0 & 7);  // always 0, 2, 4, or 6
        p.fs1 = 0u;
        p.fw_mask = 0x07070707u;
    } else {
        p.fw_idx = static_cast<uint8_t>(wc + (t0 >> 1));
        p.fs0 = 0u;
        p.fs1 = 4u;
        p.fw_mask = 0x0F0F0F0Fu;
    }
    p.valid = 1u;
    return p;
}

__device__ __forceinline__ void decode_half_row_precomputed(
    const PrecomputedV4Lane& p,
    const uint32_t* __restrict__ sw,
    uint32_t& q0,
    uint32_t& q1) {
    const uint32_t st0 = __funnelshift_l(sw[p.i0_b], sw[p.i0_a], p.off0) >> p.rshift;
    const uint32_t st1 = __funnelshift_l(sw[p.i1_b], sw[p.i1_a], p.off1) >> p.rshift;
    const uint32_t A0 = st0 * p.k0_0;
    const uint32_t A1 = st1 * p.k0_1;
    uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu);
    uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu);
    if (p.sc_mode == 0u) {
        // Fast path for >96% of experts (fq2p5, fq3, fq3p5, fq4, fq4p5, v1 t3p5, t4): sc=1, xor=0, no q4/fb3.
        if (p.q_mode != 0u) {
            c0 += (st0 * p.k1_0) & 0x0F0F0F0Fu;
            c1 += (st1 * p.k1_1) & 0x0F0F0F0Fu;
        }
        const uint32_t fw = sw[p.fw_idx];
        q0 = c0 + (((fw >> p.fs0) & p.fw_mask) << p.delta_sh);
        q1 = c1 + (((fw >> p.fs1) & p.fw_mask) << p.delta_sh);
        return;
    }
    if (p.q_mode != 0u) {
        const uint32_t B0 = st0 * p.k1_0;
        const uint32_t B1 = st1 * p.k1_1;
        c0 += (B0 & 0x0F0F0F0Fu);
        c1 += (B1 & 0x0F0F0F0Fu);
        if (p.q_mode == 2u) {
            c0 += ((B0 >> 4) & 0x0F0F0F0Fu);
            c1 += ((B1 >> 4) & 0x0F0F0F0Fu);
        }
    }
    if (p.sc_mode == 2u) {
        const uint32_t g0 = sw[p.fw_idx + 0u];
        const uint32_t g1 = sw[p.fw_idx + 1u];
        const uint32_t g2 = sw[p.fw_idx + 2u];
        uint32_t f0, f1;
        if (p.fs0 == 0u)      { f0 = g0 & 0x07070707u; f1 = (g0 >> 3) & 0x07070707u; }
        else if (p.fs0 == 2u) { f0 = g1 & 0x07070707u; f1 = (g1 >> 3) & 0x07070707u; }
        else if (p.fs0 == 4u) { f0 = g2 & 0x07070707u; f1 = (g2 >> 3) & 0x07070707u; }
        else {
            f0 = ((g0 >> 6) & 0x03030303u) | ((g1 >> 4) & 0x04040404u);
            f1 = ((g1 >> 7) & 0x01010101u) | ((g2 >> 5) & 0x06060606u);
        }
        q0 = ((c0 << 2) + 7u * f0) ^ p.xor_mask;
        q1 = ((c1 << 2) + 7u * f1) ^ p.xor_mask;
        return;
    }
    const uint32_t fw = sw[p.fw_idx];
    if (p.sc_mode == 3u) {
        const uint32_t f0 = (fw >> p.fs0) & p.fw_mask;
        const uint32_t f1 = (fw >> p.fs1) & p.fw_mask;
        q0 = ((c0 << 2) + f0 + (f0 << 1)) ^ p.xor_mask;
        q1 = ((c1 << 2) + f1 + (f1 << 1)) ^ p.xor_mask;
        return;
    }
    c0 += (c0 << 1);
    c1 += (c1 << 1);
    q0 = (c0 + (((fw >> p.fs0) & p.fw_mask) << p.delta_sh)) ^ p.xor_mask;
    q1 = (c1 + (((fw >> p.fs1) & p.fw_mask) << p.delta_sh)) ^ p.xor_mask;
}

}  // namespace strata::kernels::fitq::dev
