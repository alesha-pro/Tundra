// SPDX-License-Identifier: MIT
// include/strata/quant/fitq_codecs.hpp - Model-agnostic FITQ 2.0 quantization codecs,
// Sylvester Hadamard rotation, block-128 dynamic INT8 activation quantization, and reference math.
//
// Legacy FITQ 1.0 codes (t2..t6) live in fitq_v1_deprecated.hpp and are guarded by TUNDRA_FITQ_V1
// so FITQ 1.0 can be removed cleanly once FITQ 2.0 adoption is complete.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strata::quant::fitq {

enum class TileOrder : uint8_t {
    InputMajor  = 0,  // FITQ 2.0 canonical: [K/16, N/16, W]
    OutputMajor = 1,  // Deprecated FITQ 1.0: [N/16, K/16, W]
};

enum class FitqFamily : uint8_t {
    None     = 0,
    V16Lin   = 1,   // fq0p5
    V16Tern  = 2,   // fq0p75
    U4V8     = 3,   // fq1
    Q2       = 4,   // fq1p25, fq1p5, fq1p75, fq3, fq3p5 (and deprecated v1 t3p5)
    Q3       = 5,   // fq2, fq2p5, fq4, fq4p5, fq5, fq5p5 (and deprecated v1 t4, t5, t6)
    Q4       = 6,   // fq6
    Plain8   = 7,   // uncoded u8 (q = u - 128)
    V1SyAv   = 8,   // Deprecated FITQ 1.0 monolithic SyAv (t2, t2p5, t3)
};

enum class FitqCode : uint8_t {
    Unknown = 0,

    // FITQ 2.0 unified 15-code fq ladder (0.50 .. 6.00 bpw)
    Fq0p5   = 1,
    Fq0p75  = 2,
    Fq1     = 3,
    Fq1p25  = 4,
    Fq1p5   = 5,
    Fq1p75  = 6,
    Fq2     = 7,
    Fq2p5   = 8,
    Fq3     = 9,
    Fq3p5   = 10,
    Fq4     = 11,
    Fq4p5   = 12,
    Fq5     = 13,
    Fq5p5   = 14,
    Fq6     = 15,

    // Direct 8-bit linear matrix (both FITQ 2.0 and deprecated FITQ 1.0)
    Plain8  = 16,

    // Deprecated FITQ 1.0 legacy trellis codes (isolated behind TUNDRA_FITQ_V1)
    V1_T2   = 32,
    V1_T2p5 = 33,
    V1_T3   = 34,
    V1_T3p5 = 35,
    V1_T4   = 36,
    V1_T5   = 37,
    V1_T6   = 38,
};

struct FitqCodeSpec {
    FitqCode    code;
    const char* name;
    FitqFamily  family;
    int         V;               // values per step (4, 8, or 16)
    int         L;               // circular state window bits (24 or 32)
    int         kS_c;            // coarse bits per step
    int         f_bits;          // planar fine bits per lane (0..4)
    uint32_t    sc;              // coarse scale multiplier
    uint32_t    delta;           // fine scale multiplier
    int         W;               // uint32 words per 16x16 (256-value) tile
    int32_t     centre256;       // exact centre * 256
    uint32_t    default_unit_f32;// informative default unit fp32 bits (0 for Plain8/v1)
    bool        needs_s8_bias;   // true iff q can exceed 127 (apply q ^ 0x80 for s8 dot)
    bool        is_v1_deprecated;

    constexpr float centre() const noexcept { return static_cast<float>(centre256) / 256.0f; }
    constexpr int   kS_total() const noexcept { return kS_c + V * f_bits; }
};

// Frozen FITQ 32-bit hash multiplier tables shared by all 15 FITQ 2.0 codes (and v1 split-trellis).
inline constexpr uint32_t kHashK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
inline constexpr uint32_t kHashK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// Descriptor lookup (returns nullptr for Unknown or disabled deprecated v1 codes).
const FitqCodeSpec* code_spec(FitqCode code) noexcept;

// Parse a FITQ 2.0 code name ("fq0p5" .. "fq6"). Strictly refuses legacy v1 names ("t2".."t6").
FitqCode parse_code_v2(std::string_view name) noexcept;

// True iff code is one of the 15 FITQ 2.0 trellis codes.
constexpr bool is_v2_trellis_code(FitqCode c) noexcept {
    const uint8_t v = static_cast<uint8_t>(c);
    return v >= static_cast<uint8_t>(FitqCode::Fq0p5) && v <= static_cast<uint8_t>(FitqCode::Fq6);
}

// True iff code is a deprecated FITQ 1.0 trellis code.
constexpr bool is_v1_deprecated_code(FitqCode c) noexcept {
    const uint8_t v = static_cast<uint8_t>(c);
    return v >= static_cast<uint8_t>(FitqCode::V1_T2) && v <= static_cast<uint8_t>(FitqCode::V1_T6);
}

// Exact IEEE-754 binary16 -> binary32 conversion (subnormals, inf, NaN preserved).
float f16_to_f32(uint16_t bits) noexcept;

// Exact IEEE-754 binary32 -> binary16 (round to nearest even).
uint16_t f32_to_f16(float value) noexcept;

// Coarse and planar fine uint32 word counts (w_c, w_f) for a ring of n_steps steps.
bool ring_word_counts(const FitqCodeSpec& spec, int n_steps, int& w_c, int& w_f) noexcept;

// Total uint32 words per row of width d in packedrow format (0 if invalid).
size_t packedrow_row_words(const FitqCodeSpec& spec, size_t d) noexcept;

// Validate ring width divisibility, minimum ring bits (n_steps * kS_c >= L), and zero pad bits.
// Returns 0 on valid ring, negative error code on refusal.
int check_ring_pad_bits(const FitqCodeSpec& spec, const uint32_t* words, int n_vals) noexcept;

// Decode one ring of n_vals values (256 for a 16x16 tile, or packedrow tail ring) into uint8 q[n_vals].
bool decode_ring_u8(const FitqCodeSpec& spec, const uint32_t* words, int n_vals, uint8_t* out_q) noexcept;

// Decode an entire packed matrix [N, K] (N, K positive multiples of 16) into rotated-basis FP32 W_tilde [N, K].
// s_row_fp32: non-null for FITQ 2.0 (or v1 with fp32 s_row); s_row_fp16: non-null for deprecated v1 fp16 s_row.
bool decode_packed_matrix_rotated_f32(
    const FitqCodeSpec& spec,
    const uint32_t* streams,
    const float* s_row_fp32,
    const uint16_t* s_row_fp16,
    float unit,
    TileOrder tile_order,
    size_t N,
    size_t K,
    float* out_w_tilde) noexcept;

// Decode a plain8 matrix [N, K] into rotated-basis FP32 W_tilde [N, K]: s_row[r] * float(u - 128).
bool decode_plain8_matrix_rotated_f32(
    const uint8_t* u8_data,
    const float* s_row_fp32,
    const uint16_t* s_row_fp16,
    size_t N,
    size_t K,
    float* out_w_tilde) noexcept;

// Decode a single int8row table row [d] into FP32: fp32(scale_fp16) * fp32(u - 128).
void decode_int8row_f32(const uint8_t* row_u8, uint16_t scale_fp16, size_t d, float* out_f32) noexcept;

// Decode a single packedrow table row [d] into FP32 (validates pad bits on every piece).
bool decode_packedrow_f32(
    const FitqCodeSpec& spec,
    const uint32_t* row_words,
    uint16_t scale_fp16,
    float unit,
    size_t d,
    float* out_f32) noexcept;

// Normalized Sylvester Hadamard transform (H_b / sqrt(b)) on consecutive blocks of block_size (power of 2).
// If signs != nullptr (LSB-first bit 1 = multiply by -1):
//   pre_sign = true  applies H_b * diag(signs) * x  (input rotation U)
//   pre_sign = false applies diag(signs) * H_b * x  (output unrotation V^T)
bool fwht_blocks_f32(
    const float* in,
    float* out,
    size_t len,
    size_t block_size,
    const uint32_t* signs,
    bool pre_sign) noexcept;

bool fwht_blocks_f64(
    const double* in,
    double* out,
    size_t len,
    size_t block_size,
    const uint32_t* signs,
    bool pre_sign) noexcept;

// Unrotate a full [N, K] matrix from rotated basis W_tilde to original basis W = V^T W_tilde U
// in FP64, rounded once to FP32 (matches FORMAT.md normative unrotation).
bool unrotate_matrix_f32(
    const float* w_tilde,
    size_t N,
    size_t K,
    size_t rot_in,
    const uint32_t* sign_in,
    size_t rot_out,
    const uint32_t* sign_out,
    float* w_out) noexcept;

// Effective A8 block width for input dimension K and configured block size (0 = whole-token -> returns K).
size_t effective_a8_block_size(size_t K, size_t configured_a8_block) noexcept;

// Normative FP32 ties-to-even block-A8 quantization (amax floor 1e-8f, clamp [-127, 127]).
// Produces int8 a_out[K], float scale_out[K / b], and optional int32 sum_a_out[K / b].
bool quantize_a8_f32(
    const float* x_rot,
    size_t K,
    size_t block_size,
    int8_t* a_out,
    float* scale_out,
    int32_t* sum_a_out) noexcept;

// Exact CPU reference forward pass for one [N, K] FITQ matrix (packed or plain8) over M rows of X [M, K]:
//   1. Input rotation U_in(X) (skipped when rot_in == 1)
//   2. Dynamic block-A8 quantization (or A16 when rot_in == 1)
//   3. Integer dot product (with signed-i8 q^0x80 lowering when spec.needs_s8_bias) + factored-centre epilogue
//   4. Output unrotation V_out^T(Y_rot) (skipped when rot_out == 1)
bool linear_forward_ref_f32(
    const FitqCodeSpec& spec,
    const void* weight_data,     // uint32_t* streams for packed, uint8_t* for plain8
    const float* s_row_fp32,
    const uint16_t* s_row_fp16,
    float unit,
    TileOrder tile_order,
    size_t M,
    size_t N,
    size_t K,
    size_t rot_in,
    const uint32_t* sign_in,
    size_t rot_out,
    const uint32_t* sign_out,
    size_t a8_block_size,        // 128 for FITQ 2.0 default, 0 for whole-token
    const float* x_in,           // [M, K]
    float* y_out) noexcept;      // [M, N]

}  // namespace strata::quant::fitq
