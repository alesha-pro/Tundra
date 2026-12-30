// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace tundra::gpu_plugins {

// Row ids fit in int32, flattened activation offsets need not.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int64_t routed_offset(int row, int ff) noexcept {
    return int64_t(row) * ff;
}

constexpr int routed_blocks(int rows, int ff) noexcept {
    const int64_t blocks = (routed_offset(rows, ff) + 255) / 256;
    return blocks < 1024 ? int(blocks) : 1024;
}

} // namespace tundra::gpu_plugins
