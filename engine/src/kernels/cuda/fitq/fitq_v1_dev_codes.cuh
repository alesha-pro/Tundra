// SPDX-License-Identifier: MIT
// src/kernels/cuda/fitq/fitq_v1_dev_codes.cuh - DEPRECATED FITQ 1.0 legacy device decoders (t2..t6).
//
// Included only when TUNDRA_FITQ_V1 is defined. Delete this file alongside the other fitq_v1_deprecated.*
// files once FITQ 1.0 support is retired.
#pragma once

#include "strata/quant/fitq_codecs.hpp"

#include <cstdint>

namespace strata::kernels::fitq::dev::v1_deprecated {

using strata::quant::fitq::FitqCode;

__device__ __forceinline__ uint32_t syav_k(int ph) {
    return (ph == 0) ? 0x229C08B7u : (ph == 1) ? 0x1721C301u : (ph == 2) ? 0x1CBE79B1u : 0xEF93FDEDu;
}

__device__ __forceinline__ uint32_t v1_k0(int ph) {
    return (ph == 0) ? 0xA4B0A0D3u : (ph == 1) ? 0x56A38BFBu : (ph == 2) ? 0x67BC822Du : 0xED744423u;
}

__device__ __forceinline__ uint32_t v1_k1(int ph) {
    return (ph == 0) ? 0xCA260199u : (ph == 1) ? 0xE0A3BAE7u : (ph == 2) ? 0x30541CA5u : 0x6764AA37u;
}

__device__ __forceinline__ uint32_t v1_win_msb(const uint32_t* s_w, int wc, int end_bit, int L) {
    const int B = wc << 5;
    int start = end_bit - L;
    if (start < 0) start += B;
    const int i0 = start >> 5;
    const int off = start & 31;
    const int i1 = (i0 + 1 == wc) ? 0 : (i0 + 1);
    const uint32_t v = (off == 0) ? s_w[i0] : __funnelshift_l(s_w[i1], s_w[i0], static_cast<unsigned>(off));
    return (L == 32) ? v : (v >> (32 - L));
}

__device__ __forceinline__ uint32_t v1_fine(const uint32_t* pw, int t, int fb) {
    if (fb == 2) return (pw[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (fb == 3) {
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
    if (fb == 4) {
        const uint32_t u = pw[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

__device__ __forceinline__ void decode_half_row_v1_smem(
    uint8_t code_u8,
    const uint32_t* s_w,
    int row_in_tile,
    int half,
    uint32_t& q0,
    uint32_t& q1) {
    const FitqCode code = static_cast<FitqCode>(code_u8);
    const int t0 = 4 * row_in_tile + 2 * half;

    // Monolithic SyAv (t2, t2p5, t3)
    if (code == FitqCode::V1_T2 || code == FitqCode::V1_T2p5 || code == FitqCode::V1_T3) {
        const int wc = (code == FitqCode::V1_T2) ? 16 : (code == FitqCode::V1_T2p5) ? 20 : 24;
        const int ks = (code == FitqCode::V1_T2) ? 8 : (code == FitqCode::V1_T2p5) ? 10 : 12;
        auto sy = [&](int t) -> uint32_t {
            const uint32_t st = v1_win_msb(s_w, wc, (t + 1) * ks, 32);
            const uint32_t r1 = st * syav_k(t & 3);
            return (r1 & 0x87878787u) * 0x11u + r1;
        };
        q0 = sy(t0);
        q1 = sy(t0 + 1);
        return;
    }

    // Split-trellis v1 (t3p5, t4, t5, t6)
    int wc = 16, ksc = 8, L = 32, fb = 2;
    bool is_q2 = false;
    uint32_t sc = 1u, delta = 4u;
    switch (code) {
        case FitqCode::V1_T3p5: wc = 12; ksc = 6; L = 24; fb = 2; is_q2 = true;  sc = 1u; delta = 4u; break;
        case FitqCode::V1_T4:   wc = 16; ksc = 8; L = 32; fb = 2; is_q2 = false; sc = 1u; delta = 4u; break;
        case FitqCode::V1_T5:   wc = 16; ksc = 8; L = 32; fb = 3; is_q2 = false; sc = 4u; delta = 7u; break;
        case FitqCode::V1_T6:   wc = 16; ksc = 8; L = 32; fb = 4; is_q2 = false; sc = 4u; delta = 3u; break;
        default: q0 = 0u; q1 = 0u; return;
    }
    const uint32_t* pw = s_w + wc;
    auto sp = [&](int t) -> uint32_t {
        const uint32_t st = v1_win_msb(s_w, wc, (t + 1) * ksc, L);
        const int ph = t & 3;
        const uint32_t A = st * v1_k0(ph);
        uint32_t cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        if (!is_q2) {
            const uint32_t B = st * v1_k1(ph);
            cw += (B & 0x0F0F0F0Fu);
        }
        return sc * cw + delta * v1_fine(pw, t, fb);
    };
    q0 = sp(t0);
    q1 = sp(t0 + 1);
}

}  // namespace strata::kernels::fitq::dev::v1_deprecated
