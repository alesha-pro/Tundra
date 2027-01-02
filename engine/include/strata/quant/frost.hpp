// SPDX-License-Identifier: MIT
#pragma once
#include "strata/quant/fp16.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace tundra::frost {
constexpr int FROST3 = 160, FROST4 = 161;
constexpr bool known(int t) { return t == 160 || t == 161; }
constexpr int bytes(int t) { return t == 160 ? 60 : t == 161 ? 74 : 0; }
constexpr bool pair(int g, int d, int64_t n, int64_t ff) {
  return known(g) && known(d) && n == 2048 && ff == 512;
}
constexpr bool routed_lora_supported(int gu_type, int d_type) noexcept {
  return !known(gu_type) && !known(d_type);
}

// Version 1. One tile is 16 output rows by K128. Each K64 half starts
// with 32 lane records, then 32 packed four-bit selectors. For three
// bits, the fourth code word lives in the spare bit of each nibble in
// the first three words. Selector bit 4 follows the two halves.
// The final 32 bytes are pairs of signed scales for rows r and r+8.
struct alignas(8) Books {
  std::array<int8_t, 512> three;
  std::array<int8_t, 256> four;
};
inline constexpr Books defaults = {
    {-69, -35,  -19,  -5,   7,   21,   38,   74,   -8,  -6,   -3,   0,    1,
     3,   5,    9,    -15,  -9,  -4,   -1,   1,    4,   8,    13,   -18,  -12,
     -6,  -2,   1,    6,    11,  17,   -21,  -13,  -7,  -2,   3,    7,    13,
     20,  -24,  -16,  -9,   -3,  2,    8,    16,   24,  -28,  -17,  -9,   -1,
     5,   10,   18,   28,   -31, -20,  -11,  -4,   2,   11,   20,   32,   -38,
     -22, -11,  -3,   3,    12,  22,   34,   -37,  -25, -13,  -3,   6,    15,
     26,  39,   -47,  -26,  -16, -7,   2,    13,   26,  41,   -43,  -30,  -16,
     -4,  8,    19,   31,   46,  -50,  -34,  -17,  -4,  4,    15,   29,   53,
     -53, -32,  -20,  -8,   7,   19,   36,   50,   -54, -35,  -17,  -6,   4,
     21,  37,   62,   -64,  -41, -22,  -9,   5,    18,  34,   55,   -59,  -43,
     -25, -4,   11,   26,   41,  61,   -66,  -42,  -28, -12,  3,    23,   47,
     65,  -74,  -50,  -21,  -3,  13,   29,   46,   68,  -72,  -47,  -27,  -12,
     3,   22,   43,   88,   -85, -43,  -24,  -5,   10,  24,   53,   77,   -84,
     -56, -31,  -12,  12,   28,  46,   74,   -79,  -56, -36,  -12,  8,    34,
     60,  84,   -88,  -54,  -25, -11,  5,    27,   58,  97,   -106, -60,  -29,
     -7,  13,   31,   50,   85,  -111, -47,  -26,  -8,  7,    25,   52,   123,
     -92, -68,  -31,  -2,   18,  39,   59,   110,  -97, -58,  -39,  -13,  16,
     43,  69,   98,   -108, -75, -43,  -19,  3,    30,  67,   105,  -127, -59,
     -34, -15,  11,   35,   66,  111,  -122, -67,  -33, -9,   11,   45,   77,
     127, -114, -80,  -43,  -11, 18,   42,   83,   117, -74,  -38,  -21,  -7,
     5,   19,   35,   69,   -11, -6,   -2,   -1,   0,   3,    6,    10,   -13,
     -8,  -4,   -1,   1,    4,   9,    14,   -17,  -11, -6,   -1,   2,    6,
     12,  18,   -20,  -13,  -7,  -3,   2,    7,    13,  21,   -24,  -16,  -8,
     -2,  3,    9,    16,   24,  -28,  -18,  -10,  -5,  1,    9,    17,   28,
     -32, -20,  -11,  -2,   4,   11,   20,   31,   -34, -22,  -12,  -3,   3,
     11,  22,   37,   -39,  -26, -15,  -6,   3,    13,  25,   37,   -41,  -26,
     -13, -2,   7,    16,   26,  46,   -46,  -31,  -19, -8,   4,    16,   30,
     43,  -53,  -29,  -15,  -4,  4,    17,   34,   50,  -50,  -36,  -19,  -7,
     8,   20,   32,   53,   -63, -37,  -21,  -4,   6,   17,   35,   54,   -55,
     -34, -18,  -5,   9,    22,  41,   64,   -61,  -41, -26,  -11,  4,    25,
     43,  59,   -65,  -47,  -23, -3,   12,   28,   42,  66,   -68,  -46,  -28,
     -13, 3,    21,   50,   74,  -89,  -44,  -22,  -3,  12,   27,   47,   72,
     -77, -53,  -24,  -10,  5,   24,   42,   85,   -74, -46,  -28,  -12,  12,
     31,  56,   84,   -84,  -60, -34,  -8,   12,   36,  56,   78,   -97,  -58,
     -27, -5,   11,   25,   54,  89,   -83,  -50,  -31, -13,  7,    29,   60,
     108, -125, -52,  -25,  -7,  8,    26,   47,   111, -101, -59,  -39,  -18,
     2,   31,   70,   93,   -98, -69,  -43,  -16,  13,  39,   58,   96,   -110,
     -67, -32,  -3,   19,   43,  75,   107,  -111, -60, -35,  -12,  15,   34,
     61,  127,  -127, -77,  -45, -13,  8,    35,   65,  127,  -117, -84,  -42,
     -18, 16,   43,   82,   114},
    {1, 4,  7,  11, 15, 20, 26, 33, 3, 11, 19, 29, 39, 50, 68,  82,
     2, 5,  9,  13, 18, 24, 31, 38, 4, 12, 21, 31, 41, 55, 74,  88,
     2, 6,  11, 16, 22, 29, 37, 45, 4, 12, 21, 32, 44, 62, 79,  95,
     2, 7,  12, 18, 25, 33, 42, 51, 4, 13, 23, 34, 47, 58, 83,  104,
     2, 8,  13, 20, 27, 37, 48, 57, 4, 15, 25, 35, 48, 70, 87,  112,
     3, 8,  15, 22, 30, 40, 53, 63, 6, 15, 26, 38, 51, 70, 93,  114,
     3, 9,  16, 24, 33, 44, 57, 69, 4, 14, 25, 38, 52, 68, 101, 127,
     3, 10, 18, 26, 35, 48, 63, 76, 7, 18, 29, 42, 59, 76, 113, 127,
     1, 5,  8,  11, 15, 21, 25, 34, 2, 9,  19, 31, 40, 51, 69,  83,
     1, 4,  10, 14, 18, 23, 29, 40, 5, 13, 21, 33, 41, 55, 74,  87,
     1, 6,  11, 16, 24, 30, 36, 46, 3, 13, 22, 31, 42, 64, 79,  97,
     3, 8,  13, 17, 24, 33, 42, 49, 4, 11, 24, 35, 49, 59, 80,  113,
     2, 7,  14, 19, 26, 37, 48, 56, 4, 13, 26, 35, 47, 67, 87,  113,
     4, 8,  14, 24, 31, 41, 51, 62, 7, 17, 27, 40, 53, 67, 95,  113,
     2, 10, 17, 23, 35, 42, 57, 67, 5, 15, 26, 39, 52, 70, 101, 127,
     3, 10, 18, 26, 33, 46, 62, 74, 7, 19, 30, 42, 61, 76, 104, 126}};
// The native runner uses one model per process. Do not replace a book
// under an already captured graph or a CPU worker.
inline const Books &books(const Books *requested = nullptr) {
  if (requested) {
    for (int8_t v : requested->three) {
      if (v < -127)
        throw std::runtime_error("FROST: invalid level in codebook3");
    }
    for (int8_t v : requested->four) {
      if (v < 0)
        throw std::runtime_error("FROST: invalid level in codebook4");
    }
  }
  static const Books active = requested ? *requested : defaults;
  if (requested &&
      (active.three != requested->three || active.four != requested->four))
    throw std::runtime_error("FROST: conflicting books in one runner");
  return active;
}
template <typename T> inline T load(const uint8_t *p) {
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
inline int decode(const uint8_t *tile, int type, int row, int col,
                  const Books &b, float &scale) {
  const int r = row % 8, lane = 4 * r + (col % 32) / 8, half = col / 64,
            j = (col % 64) / 32 * 2 + row / 8;
  const bool three = type == 160;
  const auto *part = tile + half * (three ? 448 : 576);
  const uint16_t s =
      load<uint16_t>(tile + 16 * bytes(type) - 32 + 4 * r + 2 * (row / 8));
  scale = strata::quant::fp16_to_fp32(s & 32767);
  int t =
      (load<uint16_t>(part + (three ? 384 : 512) + lane * 2) >> (4 * j)) & 15;
  unsigned q;
  if (three) {
    t |= ((tile[896 + lane] >> (4 * half + j)) & 1) << 4;
    const unsigned x = load<unsigned>(part + 8 * lane),
                   y = load<unsigned>(part + 8 * lane + 4),
                   z = load<unsigned>(part + 256 + 4 * lane);
    q = j == 0   ? x
        : j == 1 ? y
        : j == 2 ? z
                 : ((x >> 3) & 0x11111111u) | ((y >> 2) & 0x22222222u) |
                       ((z >> 1) & 0x44444444u);
  } else
    q = load<unsigned>(part + 16 * lane + 4 * j);
  const int code = (q >> (4 * (col % 8))) & 15;
  const int idx = 8 * (t + (s >> 15) * (three ? 32 : 16)) + (code & 7);
  return three ? b.three[idx] : (code & 8 ? -b.four[idx] : b.four[idx]);
}
} // namespace tundra::frost
