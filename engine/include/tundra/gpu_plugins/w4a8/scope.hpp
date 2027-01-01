// SPDX-License-Identifier: MIT
#pragma once

#include <cstdlib>
#include <cstdint>

namespace tundra::w4a8 {

// A prompt can run on a different device from the previous one. Never cache
// hardware or adapter eligibility process-wide. Only cache the user's choice.
inline bool requested() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("TUNDRA_W4A8_PREFILL");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

// Count routed rows, not prompt tokens. The grouping tables are on the
// device: use their mean load without reading a counter back to the host.
constexpr bool medium(int64_t rows, int64_t experts) noexcept {
    return experts > 0 && rows >= 8 * experts && rows <= 384 * experts;
}

} // namespace tundra::w4a8
