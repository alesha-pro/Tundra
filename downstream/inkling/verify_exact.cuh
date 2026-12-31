// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
#include "iq4_split.cuh"
inline void configure(InkLayerMoeInfo& info, uint32_t gu, uint32_t down, bool ampere) {
    info.gguf_gu_t = gu;
    info.gguf_dn_t = down;
    const char* verify = std::getenv("STRATA_INK_VERIFY_IQ");
    const char* m1 = std::getenv("TUNDRA_INK_M1_IQ_TC");
    const char* dense = std::getenv("TUNDRA_INK_PLANAR_DENSE");
    const bool automatic = ampere && !(dense && (!std::strcmp(dense,"0") || !std::strcmp(dense,"off")));
    const bool tc = m1 && *m1 ? m1[0] == '1' : automatic;
    info.verify_iq = requested(verify ? verify : (tc ? "1" : nullptr), info.gguf_gu_t, info.gguf_dn_t);
    info.tc_iq = info.verify_iq && tc;
}
// The FP16 oracle above is not interchangeable with a G32 target. In
// particular, quantize again *after* the nonlinearity, from the FP32 result.
// The IQ4_NL down matrix has one scale per 32 weights. Its integer MMA
// preserves the eight lanes of partial sums in the scalar implementation.
// For Q2_0 and gate/up, keep the independent eight-weight lane sums.
template<int N>
inline void exact_rows(cudaStream_t st, int T, int groups, const uint8_t* base,
                       const InkExpertDev* ex, const InkLayerMoeInfo& info,
                       const float* x, InkMoeWorkspace& ws) {
    const dim3 gu(kInkInter / 4, groups);
    auto gate = [&](auto type) {
        k_ink_moe_gu_gguf_dp4a<N, decltype(type)::value><<<gu, 128, 0, st>>>(
            base, ex, ws.tb, ws.xq_g32, x, ws.h_f32, 0);
    };
    switch (info.gguf_gu_t) {
        case 16: gate(std::integral_constant<int, 16>{}); break;
        case 17: gate(std::integral_constant<int, 17>{}); break;
        case 18: gate(std::integral_constant<int, 18>{}); break;
        case 19: gate(std::integral_constant<int, 19>{}); break;
        case 21: gate(std::integral_constant<int, 21>{}); break;
        case 22: gate(std::integral_constant<int, 22>{}); break;
        case 29: gate(std::integral_constant<int, 29>{}); break;
    }
    const int pairs = T * kInkTopK;
    k_ink_quant_q8_1_g32<<<(pairs * (kInkInter / 32) + 7) / 8, 256, 0, st>>>(
        ws.h_f32, ws.hq_g32, pairs, kInkInter);
    if (info.gguf_dn_t == 20)
        ink_iq4_split<<<dim3(kInkHidden / 16, groups), 128, 0, st>>>(
            base, ex, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
    else
        k_ink_moe_dn_gguf_dp4a<N, 42><<<dim3(kInkHidden / 4, groups), 128, 0, st>>>(
            base, ex, ws.tb, ws.hq_g32, ws.h_f32, ws.topk_w, ws.y_pair, 0);
}

inline bool launch(cudaStream_t st, int T, int groups, const uint8_t* base, const InkExpertDev* ex,
                   const InkLayerMoeInfo& info, const float* x, InkMoeWorkspace& ws, bool packed = false) {
    if (T < 1 || !info.verify_iq) return false;
    // Both paths must use the same limbs, split reductions and down scaling.
    if (info.tc_iq) return launch_fp16(st, T, groups, base, ex, info, x, ws);
    if (T > 8) return false;
    if (!packed)
        k_ink_quant_q8_1_g32<<<T * (kInkHidden / 256), 256, 0, st>>>(x, ws.xq_g32, T, kInkHidden);
    if (T == 1 && !ws.batch_invar) exact_rows<1>(st, T, groups, base, ex, info, x, ws);
    else exact_rows<2>(st, T, groups, base, ex, info, x, ws);
    return true;
}
