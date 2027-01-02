#pragma once
// Native packed Q4_K (type 12) token embedding lookup: GPU kernel and CPU fallback.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
#define GLIMMER_Q4K_HD __host__ __device__ __forceinline__
#else
#include "../../../nc_iq_tables.hpp"
#define GLIMMER_Q4K_HD inline
#endif

namespace glimmer {

constexpr int kQ4kSuperblockElems = 256;
constexpr int kQ4kSuperblockBytes = 144;
constexpr int kQ4kEmbedHidden = 6656;
constexpr int kQ4kEmbedSuperblocks = kQ4kEmbedHidden / kQ4kSuperblockElems;
constexpr int kQ4kEmbedRowBytes = kQ4kEmbedSuperblocks * kQ4kSuperblockBytes;
constexpr int kIq3xxsSuperblockBytes = 98;
constexpr int kIq3xxsEmbedSuperblocks = kQ4kEmbedHidden / kQ4kSuperblockElems;
constexpr int kIq3xxsEmbedRowBytes = kIq3xxsEmbedSuperblocks * kIq3xxsSuperblockBytes;

#ifdef __CUDACC__
const uint32_t* host_iq3xxs_grid();
const uint8_t* host_ksigns_iq2xs();
#endif

inline const uint32_t* iq3xxs_grid_host() noexcept {
#ifdef __CUDACC__
    return host_iq3xxs_grid();
#else
    return strata::nemochonk::iq::iq3xxs_grid;
#endif
}

inline const uint8_t* ksigns_iq2xs_host() noexcept {
#ifdef __CUDACC__
    return host_ksigns_iq2xs();
#else
    return strata::nemochonk::iq::ksigns_iq2xs;
#endif
}

GLIMMER_Q4K_HD void decode_q4k_scale_min(
    const uint8_t* scales, int subblock, int& sc, int& mn) noexcept {
    if (subblock < 4) {
        sc = static_cast<int>(scales[subblock] & 63u);
        mn = static_cast<int>(scales[subblock + 4] & 63u);
    } else {
        sc = static_cast<int>((scales[subblock + 4] & 15u) |
                              ((scales[subblock - 4] >> 6) << 4));
        mn = static_cast<int>((scales[subblock + 4] >> 4) |
                              ((scales[subblock] >> 6) << 4));
    }
}

inline float fp16_bits_to_f32_host(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    uint32_t exp = static_cast<uint32_t>((bits >> 10) & 0x1Fu);
    uint32_t mant = static_cast<uint32_t>(bits & 0x03FFu);
    uint32_t f32_bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            f32_bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f32_bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f32_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f32_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_bf16_rn_host(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x00007FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_bits_to_f32_host(uint16_t bits) noexcept {
    const uint32_t f32_bits = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return out;
}

inline bool dequant_q4k_row_f32(const uint8_t* row, int n_embd, float* out) noexcept {
    if (!row || !out || n_embd <= 0 || (n_embd % kQ4kSuperblockElems) != 0) {
        return false;
    }
    const int n_blocks = n_embd / kQ4kSuperblockElems;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * kQ4kSuperblockBytes;
        const uint16_t d_bits =
            static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const uint16_t m_bits =
            static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
        const float d = fp16_bits_to_f32_host(d_bits);
        const float dmin = fp16_bits_to_f32_host(m_bits);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        float* dst = out + static_cast<size_t>(b) * kQ4kSuperblockElems;
        for (int sub = 0; sub < 8; ++sub) {
            int sc = 0;
            int mn = 0;
            decode_q4k_scale_min(scales, sub, sc, mn);
            const float a = d * static_cast<float>(sc);
            const float c = dmin * static_cast<float>(mn);
            const uint8_t* qg = qs + static_cast<size_t>(sub >> 1) * 32u;
            const bool hi = (sub & 1) != 0;
            float* sub_dst = dst + static_cast<size_t>(sub) * 32u;
            for (int lane = 0; lane < 32; ++lane) {
                const int nib = hi ? static_cast<int>(qg[lane] >> 4)
                                   : static_cast<int>(qg[lane] & 0x0Fu);
                sub_dst[lane] = a * static_cast<float>(nib) - c;
            }
        }
    }
    return true;
}

inline bool embed_lookup_q4k_host_f32(
    const uint8_t* table, const int* ids, int count, int vocab, int n_embd,
    float* out, bool raw = false, float rms_eps = 1e-5f) {
    if (!table || !ids || !out || count < 0 || vocab <= 0 ||
        n_embd <= 0 || (n_embd % kQ4kSuperblockElems) != 0) {
        return false;
    }
    const size_t row_bytes =
        static_cast<size_t>(n_embd / kQ4kSuperblockElems) * kQ4kSuperblockBytes;
    for (int r = 0; r < count; ++r) {
        const int token = ids[r];
        if (static_cast<unsigned>(token) >= static_cast<unsigned>(vocab)) {
            continue;
        }
        const uint8_t* row = table + static_cast<size_t>(token) * row_bytes;
        float* dst = out + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
        if (!dequant_q4k_row_f32(row, n_embd, dst)) {
            return false;
        }
        if (!raw) {
            double sum = 0.0;
            for (int i = 0; i < n_embd; ++i) {
                sum += static_cast<double>(dst[i]) * static_cast<double>(dst[i]);
            }
            const float inv =
                1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(n_embd)) + rms_eps);
            for (int i = 0; i < n_embd; ++i) {
                dst[i] *= inv;
            }
        }
    }
    return true;
}

inline bool embed_lookup_q4k_host_bf16(
    const uint8_t* table, const int* ids, int count, int vocab, int n_embd,
    uint16_t* out, bool raw = false, float rms_eps = 1e-5f) {
    if (!table || !ids || !out || count < 0 || vocab <= 0 ||
        n_embd <= 0 || (n_embd % kQ4kSuperblockElems) != 0) {
        return false;
    }
    const size_t row_bytes =
        static_cast<size_t>(n_embd / kQ4kSuperblockElems) * kQ4kSuperblockBytes;
    std::vector<float> scratch(static_cast<size_t>(n_embd));
    for (int r = 0; r < count; ++r) {
        const int token = ids[r];
        if (static_cast<unsigned>(token) >= static_cast<unsigned>(vocab)) {
            continue;
        }
        const uint8_t* row = table + static_cast<size_t>(token) * row_bytes;
        if (!dequant_q4k_row_f32(row, n_embd, scratch.data())) {
            return false;
        }
        float inv = 1.0f;
        if (!raw) {
            double sum = 0.0;
            for (int i = 0; i < n_embd; ++i) {
                sum += static_cast<double>(scratch[i]) * static_cast<double>(scratch[i]);
            }
            inv = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(n_embd)) + rms_eps);
        }
        uint16_t* dst = out + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
        for (int i = 0; i < n_embd; ++i) {
            dst[i] = f32_to_bf16_rn_host(raw ? scratch[i] : (scratch[i] * inv));
        }
    }
    return true;
}

inline bool dequant_iq3xxs_row_f32(const uint8_t* row, int n_embd, float* out) noexcept {
    if (!row || !out || n_embd <= 0 || (n_embd % kQ4kSuperblockElems) != 0) {
        return false;
    }
    const int n_blocks = n_embd / kQ4kSuperblockElems;
    const uint32_t* grid = iq3xxs_grid_host();
    const uint8_t* signs = ksigns_iq2xs_host();
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * kIq3xxsSuperblockBytes;
        const uint16_t d_bits =
            static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = fp16_bits_to_f32_host(d_bits);
        const uint8_t* qs = blk + 2;
        const uint8_t* ss = blk + 66;
        float* y = out + static_cast<size_t>(b) * kQ4kSuperblockElems;
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux = static_cast<uint32_t>(ss[ib * 4 + 0]) |
                                 (static_cast<uint32_t>(ss[ib * 4 + 1]) << 8) |
                                 (static_cast<uint32_t>(ss[ib * 4 + 2]) << 16) |
                                 (static_cast<uint32_t>(ss[ib * 4 + 3]) << 24);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t sgn = signs[(aux >> (7 * l)) & 127u];
                const uint32_t g0 = grid[qs[l * 2 + 0]];
                const uint32_t g1 = grid[qs[l * 2 + 1]];
                for (int j = 0; j < 4; ++j) {
                    const float m0 = db * static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                    const float m1 = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    y[j] = ((sgn >> j) & 1u) ? -m0 : m0;
                    y[j + 4] = ((sgn >> (j + 4)) & 1u) ? -m1 : m1;
                }
                y += 8;
            }
            qs += 8;
        }
    }
    return true;
}

inline bool embed_lookup_iq3xxs_host_f32(
    const uint8_t* table, const int* ids, int count, int vocab, int n_embd,
    float* out, bool raw = false, float rms_eps = 1e-5f) {
    if (!table || !ids || !out || count < 0 || vocab <= 0 ||
        n_embd <= 0 || (n_embd % kQ4kSuperblockElems) != 0) {
        return false;
    }
    const size_t row_bytes =
        static_cast<size_t>(n_embd / kQ4kSuperblockElems) * kIq3xxsSuperblockBytes;
    for (int r = 0; r < count; ++r) {
        const int token = ids[r];
        if (static_cast<unsigned>(token) >= static_cast<unsigned>(vocab)) {
            continue;
        }
        const uint8_t* row = table + static_cast<size_t>(token) * row_bytes;
        float* dst = out + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
        if (!dequant_iq3xxs_row_f32(row, n_embd, dst)) {
            return false;
        }
        if (!raw) {
            double sum = 0.0;
            for (int i = 0; i < n_embd; ++i) {
                sum += static_cast<double>(dst[i]) * static_cast<double>(dst[i]);
            }
            const float inv =
                1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(n_embd)) + rms_eps);
            for (int i = 0; i < n_embd; ++i) {
                dst[i] *= inv;
            }
        }
    }
    return true;
}

inline bool embed_lookup_iq3xxs_host_bf16(
    const uint8_t* table, const int* ids, int count, int vocab, int n_embd,
    uint16_t* out, bool raw = false, float rms_eps = 1e-5f) {
    if (!table || !ids || !out || count < 0 || vocab <= 0 ||
        n_embd <= 0 || (n_embd % kQ4kSuperblockElems) != 0) {
        return false;
    }
    const size_t row_bytes =
        static_cast<size_t>(n_embd / kQ4kSuperblockElems) * kIq3xxsSuperblockBytes;
    std::vector<float> scratch(static_cast<size_t>(n_embd));
    for (int r = 0; r < count; ++r) {
        const int token = ids[r];
        if (static_cast<unsigned>(token) >= static_cast<unsigned>(vocab)) {
            continue;
        }
        const uint8_t* row = table + static_cast<size_t>(token) * row_bytes;
        if (!dequant_iq3xxs_row_f32(row, n_embd, scratch.data())) {
            return false;
        }
        float inv = 1.0f;
        if (!raw) {
            double sum = 0.0;
            for (int i = 0; i < n_embd; ++i) {
                sum += static_cast<double>(scratch[i]) * static_cast<double>(scratch[i]);
            }
            inv = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(n_embd)) + rms_eps);
        }
        uint16_t* dst = out + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
        for (int i = 0; i < n_embd; ++i) {
            dst[i] = f32_to_bf16_rn_host(raw ? scratch[i] : (scratch[i] * inv));
        }
    }
    return true;
}

#ifdef __CUDACC__
// Zero-spill, CUDA-Graph-safe Q4_K row lookup for Muse-Glimmer (H = 6656 = 26 * 256).
// Grid: (T), Block: (512) = 16 warps (2 superblocks per step, 1 warp per 32-elem sub-block).
// Negative or out-of-range token IDs are skipped to preserve scattered vision embeddings.
static __global__ void __launch_bounds__(512) embed_lookup_q4k(
    const uint8_t* __restrict__ table,
    const int* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ pos_ptr,
    int vocab,
    bool raw) {
    const int r = static_cast<int>(blockIdx.x);
    const int token = ids[(pos_ptr ? *pos_ptr : 0) + r];
    if (static_cast<unsigned>(token) >= static_cast<unsigned>(vocab)) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int half_blk = warp >> 3;
    const int sub = warp & 7;
    const int lane = tid & 31;
    const uint8_t* row =
        table + static_cast<size_t>(token) * static_cast<size_t>(kQ4kEmbedRowBytes);

    float v[13];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        const uint8_t* blk =
            row + static_cast<size_t>(2 * j + half_blk) * static_cast<size_t>(kQ4kSuperblockBytes);
        const uint32_t dm_bits = *reinterpret_cast<const uint32_t*>(blk);
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(dm_bits & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(dm_bits >> 16)));
        int sc = 0;
        int mn = 0;
        decode_q4k_scale_min(blk + 4, sub, sc, mn);
        const uint8_t qb = blk[16 + 32 * (sub >> 1) + lane];
        const int nib = (sub & 1) ? static_cast<int>(qb >> 4) : static_cast<int>(qb & 0x0Fu);
        const float a = __fmul_rn(d, static_cast<float>(sc));
        const float c = __fmul_rn(dmin, static_cast<float>(mn));
        const float val = __fsub_rn(__fmul_rn(a, static_cast<float>(nib)), c);
        v[j] = val;
        sum = fmaf(val, val, sum);
    }

    __nv_bfloat16* dst = out + static_cast<size_t>(r) * static_cast<size_t>(kQ4kEmbedHidden);
    if (raw) {
#pragma unroll
        for (int j = 0; j < 13; ++j) {
            dst[512 * j + tid] = __float2bfloat16(v[j]);
        }
        return;
    }

    __shared__ float warp_sums[16];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 16) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, offset);
        }
        if (lane == 0) {
            warp_sums[0] = 1.0f / sqrtf(tot / static_cast<float>(kQ4kEmbedHidden) + 1e-5f);
        }
    }
    __syncthreads();
    const float inv = warp_sums[0];
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        dst[512 * j + tid] = __float2bfloat16(v[j] * inv);
    }
}

static __global__ void __launch_bounds__(512) embed_lookup_iq3xxs(
    const uint8_t* __restrict__ table,
    const int* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ pos_ptr,
    int vocab,
    bool raw) {
    const int r = static_cast<int>(blockIdx.x);
    const int token = ids[(pos_ptr ? *pos_ptr : 0) + r];
    if (static_cast<unsigned>(token) >= static_cast<unsigned>(vocab)) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int half_blk = warp >> 3;
    const int sub = warp & 7;
    const int lane = tid & 31;
    const int el = sub * 32 + lane;
    const uint8_t* row =
        table + static_cast<size_t>(token) * static_cast<size_t>(kIq3xxsEmbedRowBytes);

    float v[13];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        const uint8_t* blk =
            row + static_cast<size_t>(2 * j + half_blk) * static_cast<size_t>(kIq3xxsSuperblockBytes);
        const uint16_t d_bits =
            static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = __half2float(__ushort_as_half(d_bits));
        const uint8_t* ss = blk + 66 + 4 * sub;
        const uint32_t aux = static_cast<uint32_t>(ss[0]) |
                             (static_cast<uint32_t>(ss[1]) << 8) |
                             (static_cast<uint32_t>(ss[2]) << 16) |
                             (static_cast<uint32_t>(ss[3]) << 24);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t grid = ::iq3xxs_grid[blk[2 + (el >> 2)]];
        const uint8_t sgn = ::ksigns_iq2xs[(aux >> (7 * ((el >> 3) & 3))) & 127u];
        const float mag = db * static_cast<float>((grid >> (8 * (el & 3))) & 0xFFu);
        const float val = ((sgn >> (el & 7)) & 1u) ? -mag : mag;
        v[j] = val;
        sum = fmaf(val, val, sum);
    }

    __nv_bfloat16* dst = out + static_cast<size_t>(r) * static_cast<size_t>(kQ4kEmbedHidden);
    if (raw) {
#pragma unroll
        for (int j = 0; j < 13; ++j) {
            dst[512 * j + tid] = __float2bfloat16(v[j]);
        }
        return;
    }

    __shared__ float warp_sums[16];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 16) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, offset);
        }
        if (lane == 0) {
            warp_sums[0] = 1.0f / sqrtf(tot / static_cast<float>(kQ4kEmbedHidden) + 1e-5f);
        }
    }
    __syncthreads();
    const float inv = warp_sums[0];
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        dst[512 * j + tid] = __float2bfloat16(v[j] * inv);
    }
}
#endif

} // namespace glimmer

#undef GLIMMER_Q4K_HD
