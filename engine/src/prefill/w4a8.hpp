// SPDX-License-Identifier: MIT
#pragma once

#include "strata/prefill/moe_fused_iq.hpp"

namespace strata::prefill::fused {
void quantize_w4a8(const float* x, int64_t rows, void* dst, void* stream);
bool experts_w4a8(const Batch& batch, const NativeGeom& geo, int experts, const void* groups, const void* x,
                  const int32_t* src, void* h, float* y, void* stream);
}
