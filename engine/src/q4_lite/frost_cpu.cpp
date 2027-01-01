// SPDX-License-Identifier: MIT
#include "strata/kernels/cpu/native_asym.hpp"
#include "strata/quant/frost.hpp"
#include <cmath>

namespace strata::kernels::cpu {
namespace frost = tundra::frost;
decltype(native_fmt) stock_native_fmt;
decltype(native_fmt_asym) stock_native_fmt_asym;
decltype(native_gu_rows) stock_native_gu_rows, stock_native_gu_rows_invariant;
decltype(native_down_rows) stock_native_down_rows,
    stock_native_down_rows_invariant;

bool native_fmt(int g, int d, int64_t n, int64_t k, NativeFmt &f,
                std::string &error) {
  if (!frost::known(g) && !frost::known(d))
    return stock_native_fmt(g, d, n, k, f, error);
  if (!frost::pair(g, d, n, k)) {
    error = "Unsupported FROST geometry or expert pair";
    return false;
  }
  f = NativeFmt{};
  f.gu_type = g;
  f.d_type = d;
  f.n_embd = n;
  f.n_ff = k;
  f.gu_act = f.d_act = 8;
  f.act_bytes = n / 32 * 34;
  f.h_bytes = k / 32 * 34;
  f.gu_row = n / 128 * frost::bytes(g);
  f.d_row = k / 128 * frost::bytes(d);
  f.up_off = k * f.gu_row;
  f.down_off = 2 * f.up_off;
  f.bytes = f.down_off + n * f.d_row;
  return true;
}
bool native_fmt_asym(int g, int up, int d, int64_t n, int64_t k, NativeFmt &f,
                     NativeAsymFmt &a, std::string &error) {
  if (!frost::known(g) && !frost::known(up) && !frost::known(d))
    return stock_native_fmt_asym(g, up, d, n, k, f, a, error);
  if (g != up) {
    error = "FROST requires matching gate and up formats";
    return false;
  }
  if (!native_fmt(g, d, n, k, f, error))
    return false;
  a = {g, f.gu_act, f.gu_row, false};
  return true;
}
namespace {
float dot(const uint8_t *w, int t, int r, int k, const uint8_t *x) {
  float result = 0;
  for (int i = 0; i < k; i += 32, x += 34) {
    const auto *tile =
        w + ((r / 16) * (k / 128) + i / 128) * (16 * frost::bytes(t));
    float scale = 0;
    int v = 0;
    for (int j = 0; j < 32; j++)
      v += frost::decode(tile, t, r % 16, i % 128 + j, frost::books(), scale) *
           int(int8_t(x[2 + j]));
    result += v * (scale * strata::quant::fp16_to_fp32(frost::load<uint16_t>(x)));
  }
  return result;
}
template <bool gu>
void rows(const NativeFmt &f, const uint8_t *w, const void *const *act, int nt,
          float *const *y, int first, int last) {
  for (int i = 0; i < nt; i++) {
    auto *x = static_cast<const uint8_t *>(act[i]);
    for (int r = first; r < last; r++) {
      if constexpr (gu) {
        float gate = dot(w, f.gu_type, r, f.n_embd, x);
        y[i][r] = gate / (1.f + std::exp(-gate)) *
                  dot(w + f.up_off, f.gu_type, r, f.n_embd, x);
      } else
        y[i][r] = dot(w + f.down_off, f.d_type, r, f.n_ff, x);
    }
  }
}
} // namespace
void native_gu_rows(const NativeFmt &f, const uint8_t *w, const void *const *a,
                    int nt, float *const *out, int r0, int r1) {
  if (frost::known(f.gu_type))
    rows<true>(f, w, a, nt, out, r0, r1);
  else
    stock_native_gu_rows(f, w, a, nt, out, r0, r1);
}
void native_gu_rows_invariant(const NativeFmt &f, const uint8_t *w,
                              const void *const *a, int nt, float *const *out,
                              int r0, int r1) {
  if (frost::known(f.gu_type))
    rows<true>(f, w, a, nt, out, r0, r1);
  else
    stock_native_gu_rows_invariant(f, w, a, nt, out, r0, r1);
}
void native_down_rows(const NativeFmt &f, const uint8_t *w,
                      const void *const *a, int nt, float *const *out, int r0,
                      int r1) {
  if (frost::known(f.gu_type))
    rows<false>(f, w, a, nt, out, r0, r1);
  else
    stock_native_down_rows(f, w, a, nt, out, r0, r1);
}
void native_down_rows_invariant(const NativeFmt &f, const uint8_t *w,
                                const void *const *a, int nt, float *const *out,
                                int r0, int r1) {
  if (frost::known(f.gu_type))
    rows<false>(f, w, a, nt, out, r0, r1);
  else
    stock_native_down_rows_invariant(f, w, a, nt, out, r0, r1);
}
} // namespace strata::kernels::cpu
