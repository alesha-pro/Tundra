// SPDX-License-Identifier: MIT
#pragma once

#include "strata/core/kv_kvarn.hpp"

namespace strata::core::kvarn_detail {

// One thread owns an entire row. The padded shared stride keeps
// corresponding butterfly operands in different banks across lanes.
__device__ inline void fwht_cuda(float* x) {
    for (int d = 1; d < N; d *= 2) {
        for (int j = 0; j < N/2; ++j) {
            const int i = j + (j & ~(d-1));
            const float a = x[i], b = x[i+d];
            float sum, diff;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(sum) : "f"(a), "f"(b));
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(diff) : "f"(a), "f"(b));
            x[i] = sum;
            x[i+d] = diff;
        }
    }
    for (int i = 0; i < N; ++i) {
        float y;
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(x[i]), "f"(norm));
        x[i] = y;
    }
}

}  // namespace strata::core::kvarn_detail
