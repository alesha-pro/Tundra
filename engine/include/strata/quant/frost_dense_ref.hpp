// SPDX-License-Identifier: MIT
#pragma once

#include "strata/quant/fp16.hpp"
#include "strata/quant/frost.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tundra::frost::ref {

inline void store_u16(uint8_t *p, uint16_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

inline void store_u32(uint8_t *p, uint32_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

// Host IEEE-754 FP32 -> FP16 round-to-nearest-even (clean-room).
inline uint16_t fp32_to_fp16(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  const uint32_t exp = (u >> 23) & 0xFFu;
  const uint32_t man = u & 0x7FFFFFu;
  if (exp == 255u) {
    return static_cast<uint16_t>(sign | (man ? 0x7E00u : 0x7C00u));
  }
  int new_exp = static_cast<int>(exp) - 127 + 15;
  if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (new_exp <= 0) {
    if (new_exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = man | 0x800000u;
    const int shift = 14 - new_exp;
    uint32_t mant = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (mant & 1u))) ++mant;
    return static_cast<uint16_t>(sign | mant);
  }
  uint32_t mant = man >> 13;
  const uint32_t rem = man & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
    ++mant;
    if (mant == 0x400u) {
      mant = 0u;
      ++new_exp;
      if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | mant);
}

// Pack one 16x128 tile from row-major codes [16, 128], K8 table IDs [16, 16],
// and signed FP16 scales [16] (sign bit selects bank 0/1, magnitude is scale).
inline void pack_tile(int type, const uint8_t *codes_16x128,
                      const uint8_t *table_ids_16x16, const uint16_t *scales_16,
                      uint8_t *out_tile) {
  if (!known(type)) {
    throw std::invalid_argument("FROST pack_tile: unsupported type");
  }
  const bool three = (type == FROST3);
  const int tb = tile_bytes(type);
  std::memset(out_tile, 0, static_cast<size_t>(tb));
  for (int lane = 0; lane < 32; ++lane) {
    const int r = lane / 4;
    const int cg = lane % 4;
    uint8_t hi = 0;
    for (int half = 0; half < 2; ++half) {
      uint32_t a[4] = {};
      uint16_t low = 0;
      for (int j = 0; j < 4; ++j) {
        const int row = r + 8 * (j & 1);
        const int col0 = half * 64 + (j / 2) * 32 + cg * 8;
        uint32_t word = 0;
        for (int v = 0; v < 8; ++v) {
          const uint32_t c = codes_16x128[row * 128 + col0 + v];
          if (three && c > 7u) {
            throw std::invalid_argument("FROST3 code out of [0..7]");
          }
          if (!three && c > 15u) {
            throw std::invalid_argument("FROST4 code out of [0..15]");
          }
          word |= (c & 15u) << (4 * v);
        }
        a[j] = word;
        const uint32_t tid = table_ids_16x16[row * 16 + (col0 / 8)];
        if (three && tid >= 32u) {
          throw std::invalid_argument("FROST3 table id out of [0..31]");
        }
        if (!three && tid >= 16u) {
          throw std::invalid_argument("FROST4 table id out of [0..15]");
        }
        low |= static_cast<uint16_t>((tid & 15u) << (4 * j));
        if (three) {
          hi |= static_cast<uint8_t>(((tid >> 4) & 1u) << (half * 4 + j));
        }
      }
      uint8_t *part = out_tile + half * (three ? 448 : 576);
      if (three) {
        const uint32_t x = a[0] | ((a[3] & 0x11111111u) << 3);
        const uint32_t y = a[1] | ((a[3] & 0x22222222u) << 2);
        const uint32_t z = a[2] | ((a[3] & 0x44444444u) << 1);
        store_u32(part + 8 * lane, x);
        store_u32(part + 8 * lane + 4, y);
        store_u32(part + 256 + 4 * lane, z);
        store_u16(part + 384 + 2 * lane, low);
      } else {
        for (int j = 0; j < 4; ++j) {
          store_u32(part + 16 * lane + 4 * j, a[j]);
        }
        store_u16(part + 512 + 2 * lane, low);
      }
    }
    if (three) {
      out_tile[896 + lane] = hi;
    }
  }
  uint8_t *s_dst = out_tile + tb - 32;
  for (int r = 0; r < 8; ++r) {
    store_u16(s_dst + 4 * r, scales_16[r]);
    store_u16(s_dst + 4 * r + 2, scales_16[r + 8]);
  }
}

// Independently decode one 16x128 tile into integer levels [16, 128] and FP32 scales [16].
inline void decode_tile_levels(const uint8_t *tile, int type, const Books &b,
                               int *levels_16x128, float *scales_16) {
  if (!known(type)) {
    throw std::invalid_argument("FROST decode_tile_levels: unsupported type");
  }
  for (int r = 0; r < 16; ++r) {
    float s = 0.0f;
    for (int c = 0; c < 128; ++c) {
      levels_16x128[r * 128 + c] = decode(tile, type, r, c, b, s);
    }
    scales_16[r] = s;
  }
}

// Independently decode one 16x128 tile into dequantized FP32 values [16, 128].
inline void decode_tile_fp32(const uint8_t *tile, int type, const Books &b,
                             float *out_16x128) {
  std::array<int, 16 * 128> levels{};
  std::array<float, 16> scales{};
  decode_tile_levels(tile, type, b, levels.data(), scales.data());
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < 128; ++c) {
      out_16x128[r * 128 + c] = static_cast<float>(levels[r * 128 + c]) * scales[r];
    }
  }
}

// Reference dense dot product for one output row using K32 activation scales
// (a32). Never adds integer sums across unequal K32 scales.
inline double dot_row_a32(const uint8_t *row_group_tiles, int type,
                          int row_in_group, int K, const Books &b,
                          const int8_t *q_act, const float *d_k32) {
  if (!known(type) || row_in_group < 0 || row_in_group >= 16 || K <= 0 ||
      (K % 128) != 0) {
    throw std::invalid_argument("FROST dot_row_a32: invalid geometry");
  }
  const size_t tb = static_cast<size_t>(tile_bytes(type));
  const int n_tiles = K / 128;
  double acc = 0.0;
  for (int kt = 0; kt < n_tiles; ++kt) {
    const uint8_t *tile = row_group_tiles + static_cast<size_t>(kt) * tb;
    float w_scale = 0.0f;
    for (int sub = 0; sub < 4; ++sub) {
      int64_t isum = 0;
      const int col_base = sub * 32;
      const int g_col_base = kt * 128 + col_base;
      for (int i = 0; i < 32; ++i) {
        const int lv = decode(tile, type, row_in_group, col_base + i, b, w_scale);
        isum += static_cast<int64_t>(lv) * static_cast<int64_t>(q_act[g_col_base + i]);
      }
      const double d_a = static_cast<double>(d_k32[kt * 4 + sub]);
      acc += static_cast<double>(isum) * (d_a * static_cast<double>(w_scale));
    }
  }
  return acc;
}

// Reference dense dot product for one output row using K64 activation scales
// (a64). Never adds integer sums across unequal K64 scales.
inline double dot_row_a64(const uint8_t *row_group_tiles, int type,
                          int row_in_group, int K, const Books &b,
                          const int8_t *q_act, const float *d_k64) {
  if (!known(type) || row_in_group < 0 || row_in_group >= 16 || K <= 0 ||
      (K % 128) != 0) {
    throw std::invalid_argument("FROST dot_row_a64: invalid geometry");
  }
  const size_t tb = static_cast<size_t>(tile_bytes(type));
  const int n_tiles = K / 128;
  double acc = 0.0;
  for (int kt = 0; kt < n_tiles; ++kt) {
    const uint8_t *tile = row_group_tiles + static_cast<size_t>(kt) * tb;
    float w_scale = 0.0f;
    for (int half = 0; half < 2; ++half) {
      int64_t isum = 0;
      const int col_base = half * 64;
      const int g_col_base = kt * 128 + col_base;
      for (int i = 0; i < 64; ++i) {
        const int lv = decode(tile, type, row_in_group, col_base + i, b, w_scale);
        isum += static_cast<int64_t>(lv) * static_cast<int64_t>(q_act[g_col_base + i]);
      }
      const double d_a = static_cast<double>(d_k64[kt * 2 + half]);
      acc += static_cast<double>(isum) * (d_a * static_cast<double>(w_scale));
    }
  }
  return acc;
}

// Extract a 2D TP shard [row0:row0+n, col0:col0+k] from a dense [N, K] FROST matrix.
// Requires row0, n divisible by 16 and col0, k divisible by 128.
inline std::vector<uint8_t> slice_dense_matrix(const uint8_t *src, int type,
                                               int N, int K, int row0, int n,
                                               int col0, int k) {
  if (!dense_shape(type, N, K) || !dense_shape(type, n, k) || row0 < 0 ||
      col0 < 0 || (row0 % 16) != 0 || (col0 % 128) != 0 || row0 + n > N ||
      col0 + k > K) {
    throw std::invalid_argument("FROST slice_dense_matrix: invalid shard geometry");
  }
  const size_t tb = static_cast<size_t>(tile_bytes(type));
  const size_t src_pitch = static_cast<size_t>(K / 128) * tb;
  const size_t dst_pitch = static_cast<size_t>(k / 128) * tb;
  const size_t row_groups = static_cast<size_t>(n / 16);
  std::vector<uint8_t> dst(row_groups * dst_pitch);
  const uint8_t *base = src + static_cast<size_t>(row0 / 16) * src_pitch +
                        static_cast<size_t>(col0 / 128) * tb;
  if (k == K) {
    std::memcpy(dst.data(), base, dst.size());
  } else {
    for (size_t rg = 0; rg < row_groups; ++rg) {
      std::memcpy(dst.data() + rg * dst_pitch, base + rg * src_pitch, dst_pitch);
    }
  }
  return dst;
}

} // namespace tundra::frost::ref
