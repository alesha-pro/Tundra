// SPDX-License-Identifier: MIT
// include/strata/quant/fitq_v1_deprecated.hpp - DEPRECATED FITQ 1.0 legacy codecs (t2..t6).
//
// Isolated behind TUNDRA_FITQ_V1 so FITQ 1.0 support can be deleted cleanly once FITQ 2.0
// checkpoints replace legacy .fitq v1 files. Do not add new features here.
#pragma once

#include "strata/quant/fitq_codecs.hpp"

#include <cstdint>
#include <string_view>

#if defined(__cplusplus) && !defined(TUNDRA_FITQ_V1_INTERNAL)
#define TUNDRA_FITQ_V1_DEPRECATED \
    [[deprecated("FITQ 1.0 is deprecated; migrate checkpoints to FITQ 2.0 sharded safetensors")]]
#else
#define TUNDRA_FITQ_V1_DEPRECATED
#endif

namespace strata::quant::fitq::v1_deprecated {

// Frozen FITQ 1.0 monolithic SyAv multipliers (t2, t2p5, t3).
inline constexpr uint32_t kSyAvK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};

// Descriptor lookup for deprecated FITQ 1.0 trellis codes (V1_T2 .. V1_T6).
TUNDRA_FITQ_V1_DEPRECATED
const FitqCodeSpec* code_spec_v1(FitqCode code) noexcept;

// Parse a deprecated FITQ 1.0 code name ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6").
// Never valid inside a FITQ 2.0 container.
TUNDRA_FITQ_V1_DEPRECATED
FitqCode parse_code_v1(std::string_view name) noexcept;

// Validate ring width and zero pad bits for a deprecated FITQ 1.0 ring.
TUNDRA_FITQ_V1_DEPRECATED
int check_ring_pad_bits_v1(const FitqCodeSpec& spec, const uint32_t* words, int n_vals) noexcept;

// Decode one deprecated FITQ 1.0 ring (256-value tile or packedrow tail ring of 32*m values).
TUNDRA_FITQ_V1_DEPRECATED
bool decode_ring_v1_u8(const FitqCodeSpec& spec, const uint32_t* words, int n_vals, uint8_t* out_q) noexcept;

}  // namespace strata::quant::fitq::v1_deprecated
