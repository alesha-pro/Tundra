// SPDX-License-Identifier: MIT
// src/quant/fitq_codecs.cpp - Model-agnostic FITQ 2.0 codec, FWHT, block-128 A8, and reference math.
#define TUNDRA_FITQ_V1_INTERNAL 1
#include "strata/quant/fitq_codecs.hpp"
#ifdef TUNDRA_FITQ_V1
#include "strata/quant/fitq_v1_deprecated.hpp"
#endif

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <vector>

namespace strata::quant::fitq {
namespace {

constexpr FitqCodeSpec kV2Specs[] = {
    {FitqCode::Fq0p5,  "fq0p5",  FitqFamily::V16Lin,  16, 32,  8, 0, 1u, 0u,  4,   384, 0x3F40BFF2u, false, false},
    {FitqCode::Fq0p75, "fq0p75", FitqFamily::V16Tern, 16, 32, 12, 0, 1u, 0u,  6,   256, 0x3FA43882u, false, false},
    {FitqCode::Fq1,    "fq1",    FitqFamily::U4V8,     8, 32,  8, 0, 1u, 0u,  8,  1920, 0x3E56958Au, false, false},
    {FitqCode::Fq1p25, "fq1p25", FitqFamily::Q2,       8, 32, 10, 0, 1u, 0u, 10,  3840, 0x3E18AD25u, false, false},
    {FitqCode::Fq1p5,  "fq1p5",  FitqFamily::Q2,       8, 32, 12, 0, 1u, 0u, 12,  3840, 0x3E19EED5u, false, false},
    {FitqCode::Fq1p75, "fq1p75", FitqFamily::Q2,       4, 32,  7, 0, 1u, 0u, 14,  3840, 0x3E24ED9Bu, false, false},
    {FitqCode::Fq2,    "fq2",    FitqFamily::Q3,       4, 32,  8, 0, 1u, 0u, 16,  5760, 0x3E004030u, false, false},
    {FitqCode::Fq2p5,  "fq2p5",  FitqFamily::Q3,       4, 32, 10, 0, 1u, 0u, 20,  5760, 0x3E05617Au, false, false},
    {FitqCode::Fq3,    "fq3",    FitqFamily::Q2,       4, 32,  8, 1, 1u, 8u, 24,  4864, 0x3E18A01Cu, false, false},
    {FitqCode::Fq3p5,  "fq3p5",  FitqFamily::Q2,       4, 24,  6, 2, 1u, 4u, 28,  5376, 0x3E14F4B8u, false, false},
    {FitqCode::Fq4,    "fq4",    FitqFamily::Q3,       4, 32,  8, 2, 1u, 4u, 32,  7296, 0x3DF62ACFu, false, false},
    {FitqCode::Fq4p5,  "fq4p5",  FitqFamily::Q3,       4, 32, 10, 2, 1u, 4u, 36,  7296, 0x3DFCE181u, false, false},
    {FitqCode::Fq5,    "fq5",    FitqFamily::Q3,       4, 32,  8, 3, 4u, 7u, 40, 29312, 0x3D073D59u, true,  false},
    {FitqCode::Fq5p5,  "fq5p5",  FitqFamily::Q3,       4, 24,  6, 4, 3u, 4u, 44, 24960, 0x3D1DDC2Bu, true,  false},
    {FitqCode::Fq6,    "fq6",    FitqFamily::Q4,       4, 32,  8, 4, 3u, 4u, 48, 30720, 0x3D116618u, true,  false},
    {FitqCode::Plain8, "plain8", FitqFamily::Plain8,   4,  0,  0, 0, 1u, 0u, 64, 32768, 0x00000000u, true,  false},
};

inline bool is_pow2_size(size_t x) noexcept {
    return x >= 1 && (x & (x - 1)) == 0;
}

inline uint32_t get_bit_msb(const uint32_t* w, int bit_pos) noexcept {
    return (w[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1u;
}

inline uint32_t extract_window_msb(const uint32_t* w, int B, int end_bit, int L) noexcept {
    uint32_t st = 0;
    for (int i = 0; i < L; ++i) {
        int pos = (end_bit - L + i) % B;
        if (pos < 0) pos += B;
        st = (st << 1) | get_bit_msb(w, pos);
    }
    return st;
}

inline void unpack_planar_fine_words(const uint32_t* pw, int n_steps, int f_bits, uint32_t* fw) noexcept {
    if (f_bits == 1) {
        const int ng = n_steps / 8;
        const int rem = n_steps % 8;
        for (int g = 0; g < ng; ++g) {
            const uint32_t u = pw[g];
            for (int s = 0; s < 8; ++s) fw[8 * g + s] = (u >> s) & 0x01010101u;
        }
        if (rem == 4) {
            const uint32_t u = pw[ng];
            for (int s = 0; s < 4; ++s) fw[8 * ng + s] = (u >> s) & 0x01010101u;
        }
    } else if (f_bits == 2) {
        for (int g = 0; g < n_steps / 4; ++g) {
            const uint32_t u = pw[g];
            for (int s = 0; s < 4; ++s) fw[4 * g + s] = (u >> (2 * s)) & 0x03030303u;
        }
    } else if (f_bits == 3) {
        const int ng = n_steps / 8;
        const int rem = n_steps % 8;
        for (int g = 0; g < ng; ++g) {
            const uint32_t u0 = pw[3 * g + 0];
            const uint32_t u1 = pw[3 * g + 1];
            const uint32_t u2 = pw[3 * g + 2];
            fw[8 * g + 0] = u0 & 0x07070707u;
            fw[8 * g + 1] = (u0 >> 3) & 0x07070707u;
            fw[8 * g + 2] = u1 & 0x07070707u;
            fw[8 * g + 3] = (u1 >> 3) & 0x07070707u;
            fw[8 * g + 4] = u2 & 0x07070707u;
            fw[8 * g + 5] = (u2 >> 3) & 0x07070707u;
            fw[8 * g + 6] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            fw[8 * g + 7] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
        if (rem == 4) {
            const uint32_t u0 = pw[3 * ng + 0];
            const uint32_t u1 = pw[3 * ng + 1];
            fw[8 * ng + 0] = u0 & 0x07070707u;
            fw[8 * ng + 1] = (u0 >> 3) & 0x07070707u;
            fw[8 * ng + 2] = u1 & 0x07070707u;
            fw[8 * ng + 3] = (u1 >> 3) & 0x07070707u;
        }
    } else if (f_bits == 4) {
        for (int g = 0; g < n_steps / 2; ++g) {
            const uint32_t u = pw[g];
            fw[2 * g + 0] = u & 0x0F0F0F0Fu;
            fw[2 * g + 1] = (u >> 4) & 0x0F0F0F0Fu;
        }
    }
}

inline float load_srow(const float* s_fp32, const uint16_t* s_fp16, size_t r) noexcept {
    if (s_fp32 != nullptr) return s_fp32[r];
    if (s_fp16 != nullptr) return f16_to_f32(s_fp16[r]);
    return 1.0f;
}

template <typename Real>
bool fwht_blocks_impl(
    const Real* in,
    Real* out,
    size_t len,
    size_t block_size,
    const uint32_t* signs,
    bool pre_sign) noexcept {
    if (in == nullptr || out == nullptr || len == 0 || !is_pow2_size(block_size) || (len % block_size) != 0) {
        return false;
    }
    if (in != out) {
        std::memcpy(out, in, len * sizeof(Real));
    }
    if (block_size == 1) {
        if (signs != nullptr) {
            for (size_t i = 0; i < len; ++i) {
                if ((signs[i >> 5] >> (i & 31)) & 1u) out[i] = -out[i];
            }
        }
        return true;
    }
    if (pre_sign && signs != nullptr) {
        for (size_t i = 0; i < len; ++i) {
            if ((signs[i >> 5] >> (i & 31)) & 1u) out[i] = -out[i];
        }
    }
    const Real inv_sqrt = static_cast<Real>(1.0 / std::sqrt(static_cast<double>(block_size)));
    for (size_t base = 0; base < len; base += block_size) {
        Real* p = out + base;
        for (size_t h = 1; h < block_size; h <<= 1) {
            for (size_t i = 0; i < block_size; i += (h << 1)) {
                for (size_t j = 0; j < h; ++j) {
                    const Real a = p[i + j];
                    const Real b = p[i + j + h];
                    p[i + j]     = a + b;
                    p[i + j + h] = a - b;
                }
            }
        }
        for (size_t i = 0; i < block_size; ++i) {
            p[i] *= inv_sqrt;
        }
    }
    if (!pre_sign && signs != nullptr) {
        for (size_t i = 0; i < len; ++i) {
            if ((signs[i >> 5] >> (i & 31)) & 1u) out[i] = -out[i];
        }
    }
    return true;
}

}  // namespace

const FitqCodeSpec* code_spec(FitqCode code) noexcept {
    for (const auto& s : kV2Specs) {
        if (s.code == code) return &s;
    }
#ifdef TUNDRA_FITQ_V1
    if (is_v1_deprecated_code(code)) {
        return v1_deprecated::code_spec_v1(code);
    }
#endif
    return nullptr;
}

FitqCode parse_code_v2(std::string_view name) noexcept {
    for (const auto& s : kV2Specs) {
        if (s.code == FitqCode::Plain8) continue;
        if (name == s.name) return s.code;
    }
    return FitqCode::Unknown;
}

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t f = 0;
    if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else if (e != 0u) {
        f = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        f = s;
    } else {
        e = 113u;
        while ((m & 1024u) == 0u) {
            m <<= 1;
            --e;
        }
        f = s | (e << 23) | ((m & 1023u) << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

uint16_t f32_to_f16(float value) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u) {
        const uint32_t mant = u & 0x007FFFFFu;
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
    }
    if (abs_u > 0x477FEFFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t shift = 125u - (abs_u >> 23);
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rounded = (mant + half - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    const uint32_t mant = abs_u & 0x007FFFFFu;
    const uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    return static_cast<uint16_t>(sign | (exp + (rounded >> 13)));
}

bool ring_word_counts(const FitqCodeSpec& spec, int n_steps, int& w_c, int& w_f) noexcept {
    if (n_steps <= 0 || spec.kS_c <= 0) return false;
    w_c = (n_steps * spec.kS_c + 31) / 32;
    switch (spec.f_bits) {
        case 0: w_f = 0; break;
        case 1: w_f = (n_steps + 7) / 8; break;
        case 2: w_f = n_steps / 4; break;
        case 3: w_f = (3 * n_steps + 7) / 8; break;
        case 4: w_f = n_steps / 2; break;
        default: return false;
    }
    return true;
}

size_t packedrow_row_words(const FitqCodeSpec& spec, size_t d) noexcept {
    if (spec.family == FitqFamily::None || spec.family == FitqFamily::Plain8) return 0;
    if (d == 0 || (d % 32) != 0) return 0;
    if (spec.V == 16 && (d % 64) != 0) return 0;
    const size_t full = d / 256;
    const size_t rem = d % 256;
    size_t words = full * static_cast<size_t>(spec.W);
    if (rem > 0) {
        const int n_steps = static_cast<int>(rem) / spec.V;
        if (n_steps * spec.kS_c < spec.L) return 0;
        if ((n_steps % 4) != 0) return 0;
        int wc = 0, wf = 0;
        if (!ring_word_counts(spec, n_steps, wc, wf)) return 0;
        words += static_cast<size_t>(wc + wf);
    }
    return words;
}

int check_ring_pad_bits(const FitqCodeSpec& spec, const uint32_t* words, int n_vals) noexcept {
    if (words == nullptr) return -1;
#ifdef TUNDRA_FITQ_V1
    if (spec.is_v1_deprecated) {
        return v1_deprecated::check_ring_pad_bits_v1(spec, words, n_vals);
    }
#endif
    if (n_vals <= 0 || n_vals > 256 || (n_vals % 32) != 0) return -1;
    if (spec.V == 16 && (n_vals % 64) != 0) return -1;
    const int n_steps = n_vals / spec.V;
    if (n_steps * spec.kS_c < spec.L) return -1;
    if ((n_steps % 4) != 0) return -1;
    int wc = 0, wf = 0;
    if (!ring_word_counts(spec, n_steps, wc, wf)) return -1;
    const int cpad = 32 * wc - n_steps * spec.kS_c;
    if (cpad > 0 && (words[wc - 1] & ((1u << cpad) - 1u)) != 0u) return -2;
    if (spec.f_bits == 1 && (n_steps % 8) == 4) {
        if ((words[wc + wf - 1] & 0xF0F0F0F0u) != 0u) return -3;
    } else if (spec.f_bits == 3 && (n_steps % 8) == 4) {
        if (((words[wc + wf - 2] | words[wc + wf - 1]) & 0xC0C0C0C0u) != 0u) return -3;
    }
    return 0;
}

bool decode_ring_u8(const FitqCodeSpec& spec, const uint32_t* words, int n_vals, uint8_t* out_q) noexcept {
    if (words == nullptr || out_q == nullptr) return false;
#ifdef TUNDRA_FITQ_V1
    if (spec.is_v1_deprecated) {
        return v1_deprecated::decode_ring_v1_u8(spec, words, n_vals, out_q);
    }
#endif
    if (n_vals <= 0 || n_vals > 256 || (n_vals % 32) != 0) return false;
    if (spec.V == 16 && (n_vals % 64) != 0) return false;
    const int n_steps = n_vals / spec.V;
    if (n_steps * spec.kS_c < spec.L || (n_steps % 4) != 0) return false;

    int wc = 0, wf = 0;
    if (!ring_word_counts(spec, n_steps, wc, wf)) return false;
    const int B = n_steps * spec.kS_c;

    uint32_t fw[64];
    std::memset(fw, 0, sizeof(fw));
    if (spec.f_bits > 0) {
        unpack_planar_fine_words(words + wc, n_steps, spec.f_bits, fw);
    }

    const int nq = spec.V / 4;
    for (int t = 0; t < n_steps; ++t) {
        const uint32_t st = extract_window_msb(words, B, (t + 1) * spec.kS_c, spec.L);
        const int ph = t & 3;
        const uint32_t A = st * kHashK0[ph];
        const uint32_t Bw = st * kHashK1[ph];
        for (int q = 0; q < nq; ++q) {
            uint32_t cw = 0;
            switch (spec.family) {
                case FitqFamily::V16Lin:
                    cw = (A >> (2 * q)) & 0x03030303u;
                    break;
                case FitqFamily::V16Tern: {
                    const uint32_t S = A - ((A >> 1) & 0x55555555u);
                    cw = (S >> (2 * q)) & 0x03030303u;
                    break;
                }
                case FitqFamily::U4V8:
                    cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
                    break;
                case FitqFamily::Q2: {
                    const uint32_t X = (q == 0) ? A : Bw;
                    cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
                    break;
                }
                case FitqFamily::Q3:
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
                    break;
                case FitqFamily::Q4:
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
                    break;
                default:
                    return false;
            }
            for (int e = 0; e < 4; ++e) {
                const int v = 4 * q + e;
                const uint32_t cv = (cw >> (8 * e)) & 0xFFu;
                const uint32_t fv = (spec.f_bits > 0 && v < 4) ? ((fw[t] >> (8 * v)) & 0xFFu) : 0u;
                out_q[t * spec.V + v] = static_cast<uint8_t>(spec.sc * cv + spec.delta * fv);
            }
        }
    }
    return true;
}

bool decode_packed_matrix_rotated_f32(
    const FitqCodeSpec& spec,
    const uint32_t* streams,
    const float* s_row_fp32,
    const uint16_t* s_row_fp16,
    float unit,
    TileOrder tile_order,
    size_t N,
    size_t K,
    float* out_w_tilde) noexcept {
    if (streams == nullptr || out_w_tilde == nullptr) return false;
    if (s_row_fp32 == nullptr && s_row_fp16 == nullptr) return false;
    if (N == 0 || K == 0 || (N % 16) != 0 || (K % 16) != 0) return false;

    const size_t nt = N / 16;
    const size_t kt = K / 16;
    const float centre = spec.centre();
    uint8_t qtile[256];

    for (size_t i = 0; i < nt; ++i) {
        for (size_t j = 0; j < kt; ++j) {
            const size_t tile_idx = (tile_order == TileOrder::InputMajor)
                                        ? (j * nt + i)
                                        : (i * kt + j);
            const uint32_t* tw = streams + tile_idx * static_cast<size_t>(spec.W);
            if (!decode_ring_u8(spec, tw, 256, qtile)) return false;
            for (size_t r = 0; r < 16; ++r) {
                const size_t row = i * 16 + r;
                const float sr = load_srow(s_row_fp32, s_row_fp16, row);
                float* dst = out_w_tilde + row * K + j * 16;
                const uint8_t* src = qtile + r * 16;
                for (size_t c = 0; c < 16; ++c) {
                    const float v = (static_cast<float>(src[c]) - centre) * unit;
                    dst[c] = v * sr;
                }
            }
        }
    }
    return true;
}

bool decode_plain8_matrix_rotated_f32(
    const uint8_t* u8_data,
    const float* s_row_fp32,
    const uint16_t* s_row_fp16,
    size_t N,
    size_t K,
    float* out_w_tilde) noexcept {
    if (u8_data == nullptr || out_w_tilde == nullptr) return false;
    if (s_row_fp32 == nullptr && s_row_fp16 == nullptr) return false;
    if (N == 0 || K == 0 || (N % 16) != 0 || (K % 16) != 0) return false;

    for (size_t r = 0; r < N; ++r) {
        const float sr = load_srow(s_row_fp32, s_row_fp16, r);
        const uint8_t* src = u8_data + r * K;
        float* dst = out_w_tilde + r * K;
        for (size_t c = 0; c < K; ++c) {
            dst[c] = sr * static_cast<float>(static_cast<int>(src[c]) - 128);
        }
    }
    return true;
}

void decode_int8row_f32(const uint8_t* row_u8, uint16_t scale_fp16, size_t d, float* out_f32) noexcept {
    const float sc = f16_to_f32(scale_fp16);
    for (size_t i = 0; i < d; ++i) {
        out_f32[i] = sc * static_cast<float>(static_cast<int>(row_u8[i]) - 128);
    }
}

bool decode_packedrow_f32(
    const FitqCodeSpec& spec,
    const uint32_t* row_words,
    uint16_t scale_fp16,
    float unit,
    size_t d,
    float* out_f32) noexcept {
    if (row_words == nullptr || out_f32 == nullptr) return false;
    if (packedrow_row_words(spec, d) == 0) return false;

    const float sc = f16_to_f32(scale_fp16);
    const float centre = spec.centre();
    const size_t full = d / 256;
    const size_t rem = d % 256;
    uint8_t qbuf[256];

    const uint32_t* wp = row_words;
    size_t pos = 0;
    for (size_t p = 0; p < full; ++p) {
        if (check_ring_pad_bits(spec, wp, 256) != 0) return false;
        if (!decode_ring_u8(spec, wp, 256, qbuf)) return false;
        for (size_t i = 0; i < 256; ++i) {
            out_f32[pos + i] = ((static_cast<float>(qbuf[i]) - centre) * unit) * sc;
        }
        wp += spec.W;
        pos += 256;
    }
    if (rem > 0) {
        const int rvals = static_cast<int>(rem);
        if (check_ring_pad_bits(spec, wp, rvals) != 0) return false;
        if (!decode_ring_u8(spec, wp, rvals, qbuf)) return false;
        for (size_t i = 0; i < rem; ++i) {
            out_f32[pos + i] = ((static_cast<float>(qbuf[i]) - centre) * unit) * sc;
        }
    }
    return true;
}

bool fwht_blocks_f32(
    const float* in,
    float* out,
    size_t len,
    size_t block_size,
    const uint32_t* signs,
    bool pre_sign) noexcept {
    return fwht_blocks_impl<float>(in, out, len, block_size, signs, pre_sign);
}

bool fwht_blocks_f64(
    const double* in,
    double* out,
    size_t len,
    size_t block_size,
    const uint32_t* signs,
    bool pre_sign) noexcept {
    return fwht_blocks_impl<double>(in, out, len, block_size, signs, pre_sign);
}

bool unrotate_matrix_f32(
    const float* w_tilde,
    size_t N,
    size_t K,
    size_t rot_in,
    const uint32_t* sign_in,
    size_t rot_out,
    const uint32_t* sign_out,
    float* w_out) noexcept {
    if (w_tilde == nullptr || w_out == nullptr || N == 0 || K == 0) return false;
    if (!is_pow2_size(rot_in) || (K % rot_in) != 0) return false;
    if (!is_pow2_size(rot_out) || (N % rot_out) != 0) return false;
    if (rot_in > 1 && sign_in == nullptr) return false;
    if (rot_out > 1 && sign_out == nullptr) return false;

    if (rot_in == 1 && rot_out == 1) {
        if (w_out != w_tilde) std::memcpy(w_out, w_tilde, N * K * sizeof(float));
        return true;
    }

    std::vector<double> buf(N * K);
    for (size_t i = 0; i < N * K; ++i) buf[i] = static_cast<double>(w_tilde[i]);

    // Right multiply by U_in = blockdiag(H_{rot_in} / sqrt(rot_in)) * diag(sign_in):
    // Since H is symmetric, applying H to each row of W_tilde and then post-multiplying by sign_in
    // equals (W_tilde * H) * diag(sign_in).
    if (rot_in > 1) {
        for (size_t r = 0; r < N; ++r) {
            if (!fwht_blocks_f64(buf.data() + r * K, buf.data() + r * K, K, rot_in, sign_in, false)) {
                return false;
            }
        }
    }

    // Left multiply by V_out^T = diag(sign_out) * blockdiag(H_{rot_out} / sqrt(rot_out)):
    // Transform each column of length N with H_{rot_out}, then multiply by sign_out.
    if (rot_out > 1) {
        std::vector<double> col(N);
        for (size_t c = 0; c < K; ++c) {
            for (size_t r = 0; r < N; ++r) col[r] = buf[r * K + c];
            if (!fwht_blocks_f64(col.data(), col.data(), N, rot_out, sign_out, false)) {
                return false;
            }
            for (size_t r = 0; r < N; ++r) buf[r * K + c] = col[r];
        }
    }

    for (size_t i = 0; i < N * K; ++i) w_out[i] = static_cast<float>(buf[i]);
    return true;
}

size_t effective_a8_block_size(size_t K, size_t configured_a8_block) noexcept {
    if (K == 0) return 0;
    if (configured_a8_block == 0) return K;
    const size_t lpow2 = K & (~K + 1u);
    return std::min(configured_a8_block, lpow2);
}

bool quantize_a8_f32(
    const float* x_rot,
    size_t K,
    size_t block_size,
    int8_t* a_out,
    float* scale_out,
    int32_t* sum_a_out) noexcept {
    if (x_rot == nullptr || a_out == nullptr || scale_out == nullptr || K == 0) return false;
    const size_t blk = effective_a8_block_size(K, block_size);
    if (blk == 0 || (K % blk) != 0) return false;

    const int prev_round = std::fegetround();
    std::fesetround(FE_TONEAREST);

    const size_t n_blocks = K / blk;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* src = x_rot + b * blk;
        int8_t* dst = a_out + b * blk;
        float amax = 0.0f;
        for (size_t i = 0; i < blk; ++i) {
            const float av = std::fabs(src[i]);
            if (av > amax) amax = av;
        }
        if (amax < 1e-8f) amax = 1e-8f;
        const float s_inv = 127.0f / amax;
        scale_out[b] = amax / 127.0f;
        int32_t s_a = 0;
        for (size_t i = 0; i < blk; ++i) {
            float r = std::nearbyintf(src[i] * s_inv);
            if (r < -127.0f) r = -127.0f;
            if (r > 127.0f) r = 127.0f;
            const int8_t qi = static_cast<int8_t>(static_cast<int>(r));
            dst[i] = qi;
            s_a += static_cast<int32_t>(qi);
        }
        if (sum_a_out != nullptr) sum_a_out[b] = s_a;
    }

    std::fesetround(prev_round);
    return true;
}

bool linear_forward_ref_f32(
    const FitqCodeSpec& spec,
    const void* weight_data,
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
    size_t a8_block_size,
    const float* x_in,
    float* y_out) noexcept {
    if (weight_data == nullptr || x_in == nullptr || y_out == nullptr) return false;
    if (s_row_fp32 == nullptr && s_row_fp16 == nullptr) return false;
    if (M == 0 || N == 0 || K == 0 || (N % 16) != 0 || (K % 16) != 0) return false;
    if (!is_pow2_size(rot_in) || (K % rot_in) != 0) return false;
    if (!is_pow2_size(rot_out) || (N % rot_out) != 0) return false;
    if (rot_in > 1 && sign_in == nullptr) return false;
    if (rot_out > 1 && sign_out == nullptr) return false;

    const bool is_plain8 = (spec.code == FitqCode::Plain8);
    const float eff_unit = is_plain8 ? 1.0f : unit;

    // Unrotated tensors (rot_in == 1) execute in A16/FP32 per FORMAT.md section 4.
    if (rot_in == 1) {
        std::vector<float> w_tilde(N * K);
        const bool ok = is_plain8
                            ? decode_plain8_matrix_rotated_f32(
                                  static_cast<const uint8_t*>(weight_data), s_row_fp32, s_row_fp16, N, K, w_tilde.data())
                            : decode_packed_matrix_rotated_f32(
                                  spec, static_cast<const uint32_t*>(weight_data), s_row_fp32, s_row_fp16, eff_unit,
                                  tile_order, N, K, w_tilde.data());
        if (!ok) return false;
        std::vector<float> y_rot(N);
        for (size_t m = 0; m < M; ++m) {
            const float* xm = x_in + m * K;
            for (size_t r = 0; r < N; ++r) {
                double acc = 0.0;
                const float* wr = w_tilde.data() + r * K;
                for (size_t c = 0; c < K; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(xm[c]);
                y_rot[r] = static_cast<float>(acc);
            }
            if (rot_out > 1) {
                if (!fwht_blocks_f32(y_rot.data(), y_out + m * N, N, rot_out, sign_out, false)) return false;
            } else {
                std::memcpy(y_out + m * N, y_rot.data(), N * sizeof(float));
            }
        }
        return true;
    }

    // Decode all q values into [N, K] uint8.
    std::vector<uint8_t> q_mat(N * K);
    if (is_plain8) {
        std::memcpy(q_mat.data(), weight_data, N * K);
    } else {
        const auto* streams = static_cast<const uint32_t*>(weight_data);
        const size_t nt = N / 16;
        const size_t kt = K / 16;
        uint8_t qtile[256];
        for (size_t i = 0; i < nt; ++i) {
            for (size_t j = 0; j < kt; ++j) {
                const size_t idx = (tile_order == TileOrder::InputMajor) ? (j * nt + i) : (i * kt + j);
                if (!decode_ring_u8(spec, streams + idx * static_cast<size_t>(spec.W), 256, qtile)) return false;
                for (size_t r = 0; r < 16; ++r) {
                    std::memcpy(q_mat.data() + (i * 16 + r) * K + j * 16, qtile + r * 16, 16);
                }
            }
        }
    }

    const size_t blk = effective_a8_block_size(K, a8_block_size);
    if (blk == 0 || (K % blk) != 0) return false;
    const size_t n_blocks = K / blk;

    const float eff_centre = spec.needs_s8_bias ? (spec.centre() - 128.0f) : spec.centre();

    std::vector<float> x_rot(K);
    std::vector<int8_t> a_q(K);
    std::vector<float> a_scale(n_blocks);
    std::vector<int32_t> a_sum(n_blocks);
    std::vector<float> y_rot(N);

    for (size_t m = 0; m < M; ++m) {
        if (!fwht_blocks_f32(x_in + m * K, x_rot.data(), K, rot_in, sign_in, true)) return false;
        if (!quantize_a8_f32(x_rot.data(), K, blk, a_q.data(), a_scale.data(), a_sum.data())) return false;

        float scaled_sum_a = 0.0f;
        for (size_t b = 0; b < n_blocks; ++b) {
            scaled_sum_a += a_scale[b] * static_cast<float>(a_sum[b]);
        }
        const float centre_term = eff_centre * scaled_sum_a;

        for (size_t r = 0; r < N; ++r) {
            const uint8_t* qr = q_mat.data() + r * K;
            float scaled_dot = 0.0f;
            for (size_t b = 0; b < n_blocks; ++b) {
                int32_t acc = 0;
                const uint8_t* qb = qr + b * blk;
                const int8_t* ab = a_q.data() + b * blk;
                if (spec.needs_s8_bias) {
                    for (size_t i = 0; i < blk; ++i) {
                        const int8_t qs = static_cast<int8_t>(qb[i] ^ 0x80u);
                        acc += static_cast<int32_t>(qs) * static_cast<int32_t>(ab[i]);
                    }
                } else {
                    for (size_t i = 0; i < blk; ++i) {
                        acc += static_cast<int32_t>(qb[i]) * static_cast<int32_t>(ab[i]);
                    }
                }
                scaled_dot += a_scale[b] * static_cast<float>(acc);
            }
            const float sr = load_srow(s_row_fp32, s_row_fp16, r);
            y_rot[r] = (sr * eff_unit) * (scaled_dot - centre_term);
        }

        if (rot_out > 1) {
            if (!fwht_blocks_f32(y_rot.data(), y_out + m * N, N, rot_out, sign_out, false)) return false;
        } else {
            std::memcpy(y_out + m * N, y_rot.data(), N * sizeof(float));
        }
    }
    return true;
}

}  // namespace strata::quant::fitq
