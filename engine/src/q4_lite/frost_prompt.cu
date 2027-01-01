// SPDX-License-Identifier: MIT
#include "strata/prefill/moe_fused_iq.hpp"
#include "frost_kernel.cuh"
namespace strata::prefill::fused {
namespace frost = tundra::frost;
decltype(native_supported) stock_native_supported;
bool native_supported(int g, int d) {
  if (!frost::known(g) && !frost::known(d))
    return stock_native_supported(g, d);
  return frost::pair(g, d, kMoeEmbd, kMoeFF);
}
void stock_experts_native(const Batch &b, const NativeGeom &g, int e, int64_t n,
                          const void *scratch, const void *x, const int *src,
                          void *h, float *y, void *stream);
template <class B>
void frost_prompt(const B &b, const NativeGeom &g, int experts, int64_t n,
                const void *scratch, const void *xa, const int *src, void *ha,
                float *dm, void *stream) {
  // The narrow batch entry clears both thread-local output flags before
  // returning for zero rows. FROST always writes FP32, even after a layer
  // that selected a half precision down projection.
  static const Batch empty{};
  stock_experts_native(empty, g, experts, 0, scratch, xa, src, ha, dm, stream);
  if (n == 0 || b.e0 == b.e1)
    return;
  frost::prepare();
  frost::Prompt route{};
  route.count = b.e1 - b.e0;
  if (b.e0 < 0 || b.e1 > experts || route.count < 0 || route.count > 256)
    throw std::invalid_argument("FROST prompt range");
  for (int i = 0; i < route.count; i++)
    route.ptr[i] = b.blob[i];
  // group() and group_bounds() place offsets immediately after counts.
  route.start = static_cast<const int *>(scratch) + experts + b.e0;
  route.tok = src;
  auto s = static_cast<cudaStream_t>(stream);
  auto launch = [&]<int J>() {
    constexpr int rows = J * 8;
    // A few experts can receive most of a prompt. Give those groups
    // more concurrent tiles without launching a full grid per token.
    const int batches =
        std::min<int64_t>(64, (J >= 2 ? 4 : 1) * (1 + n / (rows * experts)));
    // Use the first 1024 floats of each output row until H is quantized.
    frost::dispatch<false, true, 1, J>(g.gu_type, route, route.count, batches, xa,
                                   dm, 0, s);
    frost::swiglu<<<dim3(std::min<int64_t>(128, 1 + n / experts), route.count), 256,
                0, s>>>(route, dm, static_cast<frost::Q8Blk *>(ha), 2048);
    frost::check(cudaGetLastError());
    frost::dispatch<true, true, 1, J>(g.d_type, route, route.count, batches, ha, dm,
                                  g.down_off, s);
  };
  if (n >= 24LL * experts)
    launch.template operator()<4>();
  else if (n >= 12LL * experts)
    launch.template operator()<2>();
  else
    launch.template operator()<1>();
}
void experts_native(const Batch &b, const NativeGeom &g, int e, int64_t n,
                    const void *scratch, const void *x, const int *src, void *h,
                    float *y, void *stream) {
  if (frost::known(g.gu_type))
    frost_prompt(b, g, e, n, scratch, x, src, h, y, stream);
  else
    stock_experts_native(b, g, e, n, scratch, x, src, h, y, stream);
}
void stock_experts_native(const WideBatch &b, const NativeGeom &g, int e,
                          int64_t n, const void *scratch, const void *x,
                          const int *src, void *h, float *y, void *stream);
void experts_native(const WideBatch &b, const NativeGeom &g, int e, int64_t n,
                    const void *scratch, const void *x, const int *src, void *h,
                    float *y, void *stream) {
  if (frost::known(g.gu_type))
    frost_prompt(b, g, e, n, scratch, x, src, h, y, stream);
  else
    stock_experts_native(b, g, e, n, scratch, x, src, h, y, stream);
}
} // namespace strata::prefill::fused
