// SPDX-License-Identifier: MIT
// ISA policy and DSpark format inspired by bpx03/QEngine, MIT,
// Copyright (c) 2026 Krzysztof Jagus. Tundra uses its own quant tables.
#pragma once
#include <cstdint>
#include <string_view>

namespace strata::ds4::gguf {
enum class Lane { base, avx2, skx, avx512 };
constexpr Lane select_lane(std::string_view request, bool ymm, bool bw, bool zen) {
    if (!ymm) return Lane::base;
    if (request == "avx2") return Lane::avx2;
    if (request == "skx" || request == "avx512bw") return bw ? Lane::skx : Lane::avx2;
    return bw && zen ? Lane::avx512 : Lane::avx2;
}
Lane cpu_lane() noexcept;
using IqDot = void(int type, int n, float* dst, const void* weights, const void* act);
IqDot iq_dot_avx2, iq_dot_skx, iq_dot_avx512;
IqDot* iq_lane_dot() noexcept;
} // namespace strata::ds4::gguf
