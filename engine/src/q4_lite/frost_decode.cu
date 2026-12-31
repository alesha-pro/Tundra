// SPDX-License-Identifier: MIT
#include "strata/kernels/iq_kernels.hpp"
#include "frost_kernel.cuh"
namespace strata::kernels {
namespace frost = tundra::frost;
decltype(native_expert_supported) stock_native_expert_supported;
decltype(native_expert_layout) stock_native_expert_layout;
decltype(native_expert_grouped) stock_native_expert_grouped;
decltype(iq_row_bytes) stock_iq_row_bytes;

bool native_expert_supported(int g, int d, int64_t n, int64_t k) noexcept {
  if (!frost::known(g) && !frost::known(d))
    return stock_native_expert_supported(g, d, n, k);
  return frost::pair(g, d, n, k);
}
size_t iq_row_bytes(int t, int64_t n) noexcept {
  if (!frost::known(t))
    return stock_iq_row_bytes(t, n);
  return n > 0 && n % 128 == 0 ? size_t(n / 128) * frost::bytes(t) : 0;
}
NativeExpertLayout native_expert_layout(int g, int d, int64_t n, int64_t k) {
  if (!frost::known(g) && !frost::known(d))
    return stock_native_expert_layout(g, d, n, k);
  if (!frost::pair(g, d, n, k))
    throw std::invalid_argument("Invalid FROST expert pair");
  // The layout API has no stream to query. Staging is safe even if the
  // first layout request is inside capture on a nonblocking stream.
  frost::prepare();
  NativeExpertLayout l{};
  l.gu_type = g;
  l.d_type = d;
  l.n_embd = n;
  l.n_ff = k;
  l.gu_row = iq_row_bytes(g, n);
  l.d_row = iq_row_bytes(d, k);
  l.up_off = k * l.gu_row;
  l.down_off = 2 * l.up_off;
  l.bytes = l.down_off + n * l.d_row;
  return l;
}
void native_expert_grouped(const NativeExpertLayout &l,
                           const unsigned long long *ptr, const int *start,
                           const int *count, const int *dst, const int *tok,
                           int64_t groups, int64_t entries, const void *x,
                           void *scratch, float *out, void *stream,
                           int64_t grid) {
  if (!frost::known(l.gu_type)) {
    stock_native_expert_grouped(l, ptr, start, count, dst, tok, groups, entries,
                                x, scratch, out, stream, grid);
    return;
  }
  if (groups <= 0 || entries <= 0)
    return;
  frost::prepare();
  frost::Groups route{ptr, start, count, dst, tok};
  auto s = static_cast<cudaStream_t>(stream);
  auto *gu = static_cast<float *>(scratch);
  auto *h = reinterpret_cast<frost::Q8Blk *>(gu + 1024 * entries);
  // Keep the K reduction order identical for one-token decode and every
  // speculative verification window. A different partial-sum order here
  // changes the next activation codes near a rounding boundary.
  auto launch = [&]<bool Single>() {
    frost::dispatch<false, false, 4, 1, Single>(l.gu_type, route, groups, 1, x, gu,
                                            0, s);
    frost::swiglu<<<dim3(1, groups), 256, 0, s>>>(route, gu, h, 1024);
    frost::check(cudaGetLastError());
    frost::dispatch<true, false, 1, 1, Single>(l.d_type, route, groups, 1, h, out,
                                           l.down_off, s);
  };
  // One token routes to eight experts. A group with repeated entries
  // remains valid, since the single-column kernel loops over its rows.
  if (entries <= 8)
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
}
} // namespace strata::kernels
