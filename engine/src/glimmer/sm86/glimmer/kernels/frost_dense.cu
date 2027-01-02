// SPDX-License-Identifier: MIT
#include "glimmer/kernels/frost_dense.cuh"
#include <algorithm>
#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace glimmer::frost {
namespace {

using U = unsigned;
using Byte = unsigned char;
using bf = linear::bf;

struct alignas(16) Triple {
  uint2 xy[32];
  U z[32];
  unsigned short t[32];
};

struct alignas(16) Four {
  uint4 q[32];
  unsigned short t[32];
};

template <int Bits> struct Tile;
template <> struct Tile<3> {
  Triple b[2];
  Byte hi[32];
  U s[8];
};
template <> struct Tile<4> {
  Four b[2];
  U s[8];
};
static_assert(sizeof(Tile<3>) == 960 && sizeof(Tile<4>) == 1184);

void check_cuda(cudaError_t s) {
  if (s != cudaSuccess) {
    throw std::runtime_error(std::string("FROST dense CUDA error: ") +
                             cudaGetErrorString(s));
  }
}

struct RelaxCapture {
  cudaStreamCaptureMode previous = cudaStreamCaptureModeRelaxed;
  RelaxCapture() { check_cuda(cudaThreadExchangeStreamCaptureMode(&previous)); }
  ~RelaxCapture() { (void)cudaThreadExchangeStreamCaptureMode(&previous); }
  RelaxCapture(const RelaxCapture &) = delete;
  RelaxCapture &operator=(const RelaxCapture &) = delete;
};

struct UploadStream {
  cudaStream_t stream{};
  UploadStream() {
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  ~UploadStream() { (void)cudaStreamDestroy(stream); }
  UploadStream(const UploadStream &) = delete;
  UploadStream &operator=(const UploadStream &) = delete;
};

#define DF_INLINE __device__ __forceinline__

DF_INLINE float fp16_bits(U bits) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

DF_INLINE U prmt_b32(uint2 t, U q) {
  U v;
  asm("prmt.b32 %0,%1,%2,%3;" : "=r"(v) : "r"(t.x), "r"(t.y), "r"(q));
  return v;
}

template <int Bits> DF_INLINE U expand_nibble(uint2 t, U q) {
  if constexpr (Bits == 3) {
    return prmt_b32(t, q);
  }
  return ((prmt_b32(t, q) + 0x80808080u - prmt_b32(t, q ^ 0x8888u)) ^
          0x80808080u);
}

DF_INLINE int4 imma_s8(uint4 a, uint2 x, int4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w)
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x.x), "r"(x.y));
#elif defined(__CUDA_ARCH__)
  __trap();
#endif
  return v;
}

template <int Bits, bool UseLdg>
DF_INLINE void unpack_tile(const Tile<Bits> &w, int h, int lane, U scales,
                           const uint2 *lut, uint4 &a, uint4 &b) {
  const auto &p = w.b[h];
  U q[4], hi = 0;
  const U t = UseLdg ? __ldg(&p.t[lane]) : p.t[lane];
  if constexpr (Bits == 3) {
    const uint2 u = UseLdg ? __ldg(&p.xy[lane]) : p.xy[lane];
    const U z = UseLdg ? __ldg(&p.z[lane]) : p.z[lane];
    q[0] = u.x & 0x77777777u;
    q[1] = u.y & 0x77777777u;
    q[2] = z & 0x77777777u;
    q[3] = ((u.x >> 3) & 0x11111111u) | ((u.y >> 2) & 0x22222222u) |
           ((z >> 1) & 0x44444444u);
    hi = (UseLdg ? __ldg(&w.hi[lane]) : w.hi[lane]) >> (4 * h);
  } else {
    const uint4 u = UseLdg ? __ldg(&p.q[lane]) : p.q[lane];
    q[0] = u.x;
    q[1] = u.y;
    q[2] = u.z;
    q[3] = u.w;
  }
  U y[8];
  U indices = 0;
  if constexpr (UseLdg) {
    indices = prmt_b32({t, t >> 4}, 0x5140u) & 0x0f0f0f0fu;
    const U banks = prmt_b32({scales, 0u}, 0xb9b9u);
    if constexpr (Bits == 3) {
      indices |= ((hi & 15u) * 0x02040810u) & 0x10101010u;
      indices |= banks & 0x20202020u;
    } else {
      indices |= banks & 0x10101010u;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    U idx;
    if constexpr (UseLdg) {
      idx = (indices >> (j * 8)) & 255u;
    } else {
      idx = ((t >> (j * 4)) & 15u) | (((hi >> j) & 1u) << 4);
      idx |= ((scales >> (15 + 16 * (j & 1))) & 1u) << (Bits == 3 ? 5 : 4);
    }
    const uint2 entry = lut[idx];
    y[2 * j] = expand_nibble<Bits>(entry, q[j]);
    y[2 * j + 1] = expand_nibble<Bits>(entry, q[j] >> 16);
  }
  a = {y[0], y[2], y[1], y[3]};
  b = {y[4], y[6], y[5], y[7]};
}

template <bool Single>
DF_INLINE void accumulate_scaled(float4 &acc, int4 v, float even, float odd,
                                 U s) {
  const float left = fp16_bits(s & 32767u);
  const float right = fp16_bits((s >> 16) & 32767u);
  acc.x += v.x * (even * left);
  if constexpr (!Single) acc.y += v.y * (odd * left);
  acc.z += v.z * (even * right);
  if constexpr (!Single) acc.w += v.w * (odd * right);
}

template <bool Single, bool Wide>
DF_INLINE void add_scaled(float4 &acc, int4 v, float ds, U s) {
  const int col = (threadIdx.x & 3) * 8;
  if constexpr (Wide) __syncwarp();
  const float even = Single ? ds : __shfl_sync(~0u, ds, col);
  const float odd = Single ? 0.f : __shfl_sync(~0u, ds, col + 4);
  accumulate_scaled<Single>(acc, v, even, odd, s);
}

// Quantize BF16 [M, K] into K32-scaled Q8Pair [M, K/64] (A32).
// Grid: (K / 128, M), Block: 128 (4 warps = 2 K64 blocks = 4 K32 sub-blocks).
__global__ __launch_bounds__(128, 8) void quantize_bf16_a32_kernel(
    const bf *__restrict__ x, Q8Pair *__restrict__ dst, int K) {
  const int row = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk64 = blockIdx.x * 2 + (warp >> 1);
  const int half32 = warp & 1;
  const int k_steps = K >> 6;
  const int col = blk64 * 64 + half32 * 32 + lane;
  const float v = __bfloat162float(x[size_t(row) * size_t(K) + col]);
  float peak = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, off));
  }
  const half dh = __float2half_rn(fminf(peak / 127.f, 65504.f));
  const float d = __half2float(dh);
  const float inv = (d > 0.f) ? (1.f / d) : 0.f;
  const int q = max(-127, min(127, __float2int_rn(v * inv)));
  Q8Pair &out = dst[size_t(row) * size_t(k_steps) + blk64];
  reinterpret_cast<signed char *>(out.q)[half32 * 32 + lane] =
      static_cast<signed char>(q);
  if (lane == 0) {
    if (half32 == 0) {
      out.d0 = d;
    } else {
      out.d1 = d;
    }
  }
}

// Quantize BF16 [M, K] into K64-scaled Q8Pair [M, K/64] (A64).
// Grid: ((K / 64 + 3) / 4, M), Block: 128 (1 warp per K64 block).
__global__ __launch_bounds__(128, 8) void quantize_bf16_a64_kernel(
    const bf *__restrict__ x, Q8Pair *__restrict__ dst, int K) {
  const int row = blockIdx.y;
  const int k_steps = K >> 6;
  const int blk64 = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (blk64 >= k_steps) return;
  const int lane = threadIdx.x & 31;
  const size_t base = size_t(row) * size_t(K) + size_t(blk64) * 64 + lane;
  const float a = __bfloat162float(x[base]);
  const float b = __bfloat162float(x[base + 32]);
  float peak = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, off));
  }
  const float d = peak / 127.f;
  const float inv = (d > 0.f) ? (1.f / d) : 0.f;
  const int qa = max(-127, min(127, __float2int_rn(a * inv)));
  const int qb = max(-127, min(127, __float2int_rn(b * inv)));
  Q8Pair &out = dst[size_t(row) * size_t(k_steps) + blk64];
  auto *codes = reinterpret_cast<signed char *>(out.q);
  codes[lane] = static_cast<signed char>(qa);
  codes[lane + 32] = static_cast<signed char>(qb);
  if (lane == 0) {
    out.d0 = d;
    out.d1 = d;
  }
}

template <bool InBf16, bool SingleSilu>
__global__ __launch_bounds__(128, 8) void swiglu_to_a64_kernel(
    const void *__restrict__ gate_ptr, const void *__restrict__ up_ptr,
    Q8Pair *__restrict__ dst_q8, bf *__restrict__ out_bf16, int FF) {
  const int row = blockIdx.y;
  const int k_steps = FF >> 6;
  const int blk64 = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (blk64 >= k_steps) return;
  const int lane = threadIdx.x & 31;
  const size_t base = size_t(row) * size_t(FF) + size_t(blk64) * 64 + lane;
  float g0, g1, u0, u1;
  if constexpr (InBf16) {
    const auto *gp = static_cast<const bf *>(gate_ptr);
    const auto *up = static_cast<const bf *>(up_ptr);
    g0 = __bfloat162float(gp[base]);
    g1 = __bfloat162float(gp[base + 32]);
    u0 = __bfloat162float(up[base]);
    u1 = __bfloat162float(up[base + 32]);
  } else {
    const auto *gp = static_cast<const float *>(gate_ptr);
    const auto *up = static_cast<const float *>(up_ptr);
    g0 = gp[base];
    g1 = gp[base + 32];
    u0 = up[base];
    u1 = up[base + 32];
  }
  auto eval_glu = [](float g, float u) -> float {
    if constexpr (SingleSilu) {
      return (g * (1.f / (1.f + expf(-g)))) * u;
    } else {
      const bf sg = __float2bfloat16_rn(g / (1.f + expf(-g)));
      return __bfloat162float(sg) * u;
    }
  };
  float a = eval_glu(g0, u0);
  float b = eval_glu(g1, u1);
  if (out_bf16) {
    const bf ba = __float2bfloat16_rn(a);
    const bf bb = __float2bfloat16_rn(b);
    out_bf16[base] = ba;
    out_bf16[base + 32] = bb;
    if constexpr (InBf16) {
      a = __bfloat162float(ba);
      b = __bfloat162float(bb);
    }
  }
  if (dst_q8) {
    float peak = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, off));
    }
    const float d = peak / 127.f;
    const float inv = (d > 0.f) ? (1.f / d) : 0.f;
    const int qa = max(-127, min(127, __float2int_rn(a * inv)));
    const int qb = max(-127, min(127, __float2int_rn(b * inv)));
    Q8Pair &out = dst_q8[size_t(row) * size_t(k_steps) + blk64];
    auto *codes = reinterpret_cast<signed char *>(out.q);
    codes[lane] = static_cast<signed char>(qa);
    codes[lane + 32] = static_cast<signed char>(qb);
    if (lane == 0) {
      out.d0 = d;
      out.d1 = d;
    }
  }
}

// Dense FROST GEMV (Single=true, Split=4), Verify (Single=false, J=1, Split=4),
// and Prefill GEMM (Single=false, J=4, Split=1).
// Guarantees 0-ULP parity between M=1 and M=2..16 by using identical Split and
// K-step accumulation order across Single=true and Single=false (J=1).
template <int Bits, bool ActA64, int Split, int J, bool Single, bool OutBf16>
__global__ __launch_bounds__(128, 8) void dense_product_kernel(
    const Tile<Bits> *__restrict__ w0, const Tile<Bits> *__restrict__ w1,
    const Q8Pair *__restrict__ x, const uint2 *__restrict__ books,
    void *__restrict__ y0, void *__restrict__ y1, int M, int N, int K, int ld0,
    int ld1) {
  static_assert(Split == 1 || Split == 2 || Split == 4);
  static_assert(J == 1 || (J == 2 && !Single && (Split == 1 || Split == 4)) ||
                (J == 4 && Split == 1 && !Single));
  static_assert(!Single || J == 1);
  constexpr int table = (Bits == 3) ? 64 : 32;
  constexpr bool UseLdg = !Single && (J == 1);
  constexpr int tile_m = Single ? 1 : (8 * J);

  // For wide prefill (Split == 1), map token tiles along blockIdx.x so adjacent
  // CTAs share the same 64 weight rows in L2 instead of re-reading HBM per M-tile.
  const int m_block = (Split == 1) ? static_cast<int>(blockIdx.x)
                                   : static_cast<int>(blockIdx.y);
  const int n_block = (Split == 1) ? static_cast<int>(blockIdx.y)
                                   : static_cast<int>(blockIdx.x);
  const int first = m_block * tile_m;
  if (first >= M) return;
  const int hi = min(first + tile_m, M);

  __shared__ uint2 lut[table];
  if (threadIdx.x < table) {
    lut[threadIdx.x] = books[(Bits == 3 ? 0 : 64) + threadIdx.x];
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row_group = n_block * (4 / Split) + (warp / Split);
  const int n_groups = N >> 4;
  if constexpr (Split == 1 || Split == 4) {
    if (row_group >= n_groups) return;
  }
  const bool active_row = (row_group < n_groups);
  const int row = row_group * 16;

  const Tile<Bits> *w_mat = blockIdx.z ? w1 : w0;
  void *y_mat = blockIdx.z ? y1 : y0;
  const int ld = blockIdx.z ? ld1 : ld0;
  const int k_tiles = K >> 7;
  const int k_steps = K >> 6;
  const Tile<Bits> *base = w_mat + size_t(row_group) * size_t(k_tiles);

  float4 acc[J] = {};
  if (active_row) {
    const Q8Pair *x_row[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int tok =
          Single ? first : min(first + 8 * j + (lane >> 2), hi - 1);
      x_row[j] = x + size_t(tok) * size_t(k_steps);
    }

#pragma unroll 1
    for (int h = warp % Split; h < k_steps; h += Split) {
      const Tile<Bits> &tile = base[h >> 1];
      const U scales = UseLdg ? __ldg(&tile.s[lane >> 2]) : tile.s[lane >> 2];
      uint4 a, b;
      unpack_tile<Bits, UseLdg>(tile, h & 1, lane, scales, lut, a, b);
      const int l = lane & 3;
#pragma unroll
      for (int j = 0; j < J; ++j) {
        const Q8Pair &v = x_row[j][h];
        if constexpr (ActA64) {
          int4 sum = imma_s8(a, v.q[l], {});
          sum = imma_s8(b, v.q[l + 4], sum);
          add_scaled<Single, J >= 2>(acc[j], sum, v.d0, scales);
        } else {
          const float2 d = {v.d0, v.d1};
          add_scaled<Single, J >= 2>(acc[j], imma_s8(a, v.q[l], {}), d.x,
                                     scales);
          add_scaled<Single, J >= 2>(acc[j], imma_s8(b, v.q[l + 4], {}), d.y,
                                     scales);
        }
      }
    }
  }

  if constexpr (Split > 1) {
    using Partial = std::conditional_t<Single, float2, float4>;
    __shared__ Partial partial[J][128];
#pragma unroll
    for (int j = 0; j < J; ++j) {
      if constexpr (Single) {
        partial[j][threadIdx.x] = {acc[j].x, acc[j].z};
      } else {
        partial[j][threadIdx.x] = acc[j];
      }
    }
    __syncthreads();
    if (warp % Split == 0) {
#pragma unroll
      for (int j = 0; j < J; ++j) {
#pragma unroll
        for (int i = 1; i < Split; ++i) {
          const Partial p = partial[j][threadIdx.x + i * 32];
          acc[j].x += p.x;
          if constexpr (Single) {
            acc[j].z += p.y;
          } else {
            acc[j].y += p.y;
            acc[j].z += p.z;
            acc[j].w += p.w;
          }
        }
      }
    }
  }

  if (active_row && (warp % Split == 0)) {
    const int r0 = row + (lane >> 2);
    const int r8 = r0 + 8;
#pragma unroll
    for (int j = 0; j < J; ++j) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int entry = first + 8 * j + 2 * (lane & 3) + i;
        if (Single ? (i == 0 && (lane & 3) == 0) : (entry < hi)) {
          const float v0 = i ? acc[j].y : acc[j].x;
          const float v8 = i ? acc[j].w : acc[j].z;
          if constexpr (OutBf16) {
            auto *dst = static_cast<bf *>(y_mat) + size_t(entry) * size_t(ld);
            dst[r0] = __float2bfloat16_rn(v0);
            dst[r8] = __float2bfloat16_rn(v8);
          } else {
            auto *dst =
                static_cast<float *>(y_mat) + size_t(entry) * size_t(ld);
            dst[r0] = v0;
            dst[r8] = v8;
          }
        }
      }
    }
  }
}

#undef DF_INLINE

template <int Bits, bool ActA64, bool OutBf16>
void launch_typed(const uint8_t *w0, const uint8_t *w1, const Q8Pair *x_q8,
                  const uint2 *d_books, void *y0, void *y1, int m, int n, int k,
                  int ld0, int ld1, cudaStream_t st) {
  const auto *tw0 = reinterpret_cast<const Tile<Bits> *>(w0);
  const auto *tw1 = reinterpret_cast<const Tile<Bits> *>(w1);
  const int n_groups = n >> 4;
  const int z_dim = (w1 != nullptr) ? 2 : 1;
  if (m == 1) {
    // Split=4 gives 416 CTAs for D=6656 (5+ CTAs/SM on SM86) and matches M=2..16 order.
    const dim3 grid(static_cast<unsigned>(n_groups), 1u,
                    static_cast<unsigned>(z_dim));
    dense_product_kernel<Bits, ActA64, 4, 1, true, OutBf16>
        <<<grid, 128, 0, st>>>(tw0, tw1, x_q8, d_books, y0, y1, m, n, k, ld0,
                               ld1);
  } else if (m <= 8) {
    // Exact same Split=4 K-step order as M=1 for 0-ULP decode/verify parity.
    const dim3 grid(static_cast<unsigned>(n_groups), 1u,
                    static_cast<unsigned>(z_dim));
    dense_product_kernel<Bits, ActA64, 4, 1, false, OutBf16>
        <<<grid, 128, 0, st>>>(tw0, tw1, x_q8, d_books, y0, y1, m, n, k, ld0,
                               ld1);
  } else if (m <= 16) {
    // PASTree-16 verify: Split=4, J=2 reads each weight tile once across all
    // 16 tokens while keeping identical K-step and reduction order to M=1.
    const dim3 grid(static_cast<unsigned>(n_groups), 1u,
                    static_cast<unsigned>(z_dim));
    dense_product_kernel<Bits, ActA64, 4, 2, false, OutBf16>
        <<<grid, 128, 0, st>>>(tw0, tw1, x_q8, d_books, y0, y1, m, n, k, ld0,
                               ld1);
  } else {
    // Wide prefill GEMM: 64 output rows x (8*WideJ) tokens per CTA, Split=1.
    // A64 fits J=4 (32 tokens/CTA) at <= 64 regs with 0 spills; A32 uses J=2
    // (16 tokens/CTA) to keep dual K32 activation scales strictly spill-free.
    // Grid maps M-tiles along x so concurrent CTAs share weight slabs in L2.
    constexpr int WideJ = ActA64 ? 4 : 2;
    constexpr int tile_m = 8 * WideJ;
    const int x_tiles = (n_groups + 3) / 4;
    const int y_tiles = (m + tile_m - 1) / tile_m;
    const dim3 grid(static_cast<unsigned>(y_tiles),
                    static_cast<unsigned>(x_tiles),
                    static_cast<unsigned>(z_dim));
    dense_product_kernel<Bits, ActA64, 1, WideJ, false, OutBf16>
        <<<grid, 128, 0, st>>>(tw0, tw1, x_q8, d_books, y0, y1, m, n, k, ld0,
                               ld1);
  }
  check_cuda(cudaGetLastError());
}

inline size_t align256(size_t n) noexcept {
  return (n + 255u) & ~size_t(255u);
}

} // namespace

size_t dense_workspace_bytes(int m, int k_in, bool swiglu, int n_out) noexcept {
  if (m <= 0 || k_in <= 0 || (k_in % 128) != 0) return 0;
  const size_t q_bytes =
      align256(size_t(m) * size_t(k_in / 64) * sizeof(Q8Pair));
  if (!swiglu) return q_bytes;
  if (n_out <= 0 || (n_out % 16) != 0) return 0;
  return q_bytes + align256(size_t(m) * size_t(n_out) * 2 * sizeof(bf));
}

DenseCompute::DenseCompute(const tundra::frost::Books &books) : books_(books) {
  check_cuda(cudaGetDevice(&device_));
  int major = 0;
  check_cuda(
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_));
  if (major < 8) {
    throw std::runtime_error("FROST dense requires CUDA compute capability 8.0+");
  }
}

DenseCompute::~DenseCompute() {
  if (d_books_) {
    int prev = -1;
    const bool restore =
        (cudaGetDevice(&prev) == cudaSuccess && prev != device_);
    if (restore) (void)cudaSetDevice(device_);
    (void)cudaFree(d_books_);
    d_books_ = nullptr;
    if (restore) (void)cudaSetDevice(prev);
  }
}

void DenseCompute::prepare() {
  std::call_once(staged_, [this] {
    static_assert(sizeof(tundra::frost::Books) == 96 * sizeof(uint2));
    RelaxCapture relaxed;
    int prev = -1;
    const bool restore =
        (cudaGetDevice(&prev) == cudaSuccess && prev != device_);
    if (restore) check_cuda(cudaSetDevice(device_));
    try {
      check_cuda(cudaMalloc(&d_books_, sizeof(tundra::frost::Books)));
      UploadStream upload;
      check_cuda(cudaMemcpyAsync(d_books_, &books_,
                                 sizeof(tundra::frost::Books),
                                 cudaMemcpyHostToDevice, upload.stream));
      check_cuda(cudaStreamSynchronize(upload.stream));
    } catch (...) {
      if (d_books_) {
        (void)cudaFree(d_books_);
        d_books_ = nullptr;
      }
      if (restore) (void)cudaSetDevice(prev);
      throw;
    }
    if (restore) check_cuda(cudaSetDevice(prev));
  });
}

void DenseCompute::quantize_bf16_a32(const bf *x, int m, int k, Q8Pair *dst,
                                     cudaStream_t st) {
  if (!x || !dst || m <= 0 || k <= 0 || (k % 128) != 0) {
    throw std::invalid_argument("FROST quantize_bf16_a32: invalid arguments");
  }
  const dim3 grid(static_cast<unsigned>(k / 128), static_cast<unsigned>(m));
  quantize_bf16_a32_kernel<<<grid, 128, 0, st>>>(x, dst, k);
  check_cuda(cudaGetLastError());
}

void DenseCompute::quantize_bf16_a64(const bf *x, int m, int k, Q8Pair *dst,
                                     cudaStream_t st) {
  if (!x || !dst || m <= 0 || k <= 0 || (k % 128) != 0) {
    throw std::invalid_argument("FROST quantize_bf16_a64: invalid arguments");
  }
  const int k_steps = k / 64;
  const dim3 grid(static_cast<unsigned>((k_steps + 3) / 4),
                  static_cast<unsigned>(m));
  quantize_bf16_a64_kernel<<<grid, 128, 0, st>>>(x, dst, k);
  check_cuda(cudaGetLastError());
}

void DenseCompute::swiglu_bf16_to_a64(const bf *gate, const bf *up, int m,
                                      int ff, bool single_silu, Q8Pair *dst_q8,
                                      bf *out_bf16, cudaStream_t st) {
  if (!gate || !up || (!dst_q8 && !out_bf16) || m <= 0 || ff <= 0 ||
      (ff % 128) != 0) {
    throw std::invalid_argument("FROST swiglu_bf16_to_a64: invalid arguments");
  }
  const int k_steps = ff / 64;
  const dim3 grid(static_cast<unsigned>((k_steps + 3) / 4),
                  static_cast<unsigned>(m));
  if (single_silu) {
    swiglu_to_a64_kernel<true, true>
        <<<grid, 128, 0, st>>>(gate, up, dst_q8, out_bf16, ff);
  } else {
    swiglu_to_a64_kernel<true, false>
        <<<grid, 128, 0, st>>>(gate, up, dst_q8, out_bf16, ff);
  }
  check_cuda(cudaGetLastError());
}

void DenseCompute::swiglu_f32_to_a64(const float *gate, const float *up, int m,
                                     int ff, bool single_silu, Q8Pair *dst_q8,
                                     bf *out_bf16, cudaStream_t st) {
  if (!gate || !up || (!dst_q8 && !out_bf16) || m <= 0 || ff <= 0 ||
      (ff % 128) != 0) {
    throw std::invalid_argument("FROST swiglu_f32_to_a64: invalid arguments");
  }
  const int k_steps = ff / 64;
  const dim3 grid(static_cast<unsigned>((k_steps + 3) / 4),
                  static_cast<unsigned>(m));
  if (single_silu) {
    swiglu_to_a64_kernel<false, true>
        <<<grid, 128, 0, st>>>(gate, up, dst_q8, out_bf16, ff);
  } else {
    swiglu_to_a64_kernel<false, false>
        <<<grid, 128, 0, st>>>(gate, up, dst_q8, out_bf16, ff);
  }
  check_cuda(cudaGetLastError());
}

void DenseCompute::matmul_q8(int type, const uint8_t *w0, const uint8_t *w1,
                             const Q8Pair *x_q8, void *y0, void *y1, int m,
                             int n, int k, int ld0, int ld1, ActMode act_mode,
                             bool out_bf16, cudaStream_t st) {
  if (!tundra::frost::dense_shape(type, n, k) || !w0 || !x_q8 || !y0 ||
      m <= 0 || ld0 < n || (w1 && (!y1 || ld1 < n))) {
    throw std::invalid_argument("FROST dense matmul_q8: invalid arguments");
  }
  prepare();
  const bool is_a64 = (act_mode == ActMode::A64);
  if (type == tundra::frost::FROST3) {
    if (is_a64) {
      if (out_bf16)
        launch_typed<3, true, true>(w0, w1, x_q8, d_books_, y0, y1, m, n, k,
                                    ld0, ld1, st);
      else
        launch_typed<3, true, false>(w0, w1, x_q8, d_books_, y0, y1, m, n, k,
                                     ld0, ld1, st);
    } else {
      if (out_bf16)
        launch_typed<3, false, true>(w0, w1, x_q8, d_books_, y0, y1, m, n, k,
                                     ld0, ld1, st);
      else
        launch_typed<3, false, false>(w0, w1, x_q8, d_books_, y0, y1, m, n, k,
                                      ld0, ld1, st);
    }
  } else {
    if (is_a64) {
      if (out_bf16)
        launch_typed<4, true, true>(w0, w1, x_q8, d_books_, y0, y1, m, n, k,
                                    ld0, ld1, st);
      else
        launch_typed<4, true, false>(w0, w1, x_q8, d_books_, y0, y1, m, n, k,
                                     ld0, ld1, st);
    } else {
      if (out_bf16)
        launch_typed<4, false, true>(w0, w1, x_q8, d_books_, y0, y1, m, n, k,
                                     ld0, ld1, st);
      else
        launch_typed<4, false, false>(w0, w1, x_q8, d_books_, y0, y1, m, n, k,
                                      ld0, ld1, st);
    }
  }
}

void DenseCompute::run(const linear::Job &j, void *scratch, size_t bytes,
                       cudaStream_t st) {
  if (j.a.a || j.head != linear::Head::none || !j.x || j.m <= 0 ||
      j.count < 1 || j.count > 4) {
    throw std::invalid_argument("FROST dense run: invalid linear::Job");
  }
  const int k = j.w[0].l.k;
  if (k <= 0 || (k % 128) != 0) {
    throw std::invalid_argument("FROST dense run: K must be a multiple of 128");
  }
  for (int i = 0; i < j.count; ++i) {
    if (!j.w[i].codes ||
        !tundra::frost::dense_shape(j.w[i].l.ggml, j.w[i].l.n, j.w[i].l.k) ||
        j.w[i].l.k != k || j.w[i].l.phase != 0) {
      throw std::invalid_argument("FROST dense run: invalid weight geometry");
    }
  }

  const size_t q_bytes = align256(size_t(j.m) * size_t(k / 64) * sizeof(Q8Pair));
  if (!scratch || bytes < q_bytes) {
    throw std::invalid_argument("FROST dense run: insufficient scratch workspace");
  }
  auto *q_buf = static_cast<Q8Pair *>(scratch);

  // Caller specifies A64 explicitly for FFN down (SwiGLU output) vs A32 for
  // gate/up so TP3 (K=6656 == hidden) and arbitrary dense shapes never collide.
  const bool use_a64 = j.frost_a64;
  if (use_a64 && j.swiglu) {
    throw std::invalid_argument(
        "FROST dense run: fused SwiGLU job requires A32 input mode");
  }
  if (use_a64) {
    quantize_bf16_a64(j.x, j.m, k, q_buf, st);
  } else {
    quantize_bf16_a32(j.x, j.m, k, q_buf, st);
  }
  const ActMode mode = use_a64 ? ActMode::A64 : ActMode::A32;

  if (j.swiglu) {
    if (j.count != 2 || !j.rounded || j.w[0].l.n != j.w[1].l.n) {
      throw std::invalid_argument("FROST dense run: invalid fused SwiGLU job");
    }
    const int n = j.w[0].l.n;
    const size_t rem = bytes - q_bytes;
    const size_t row_pair_bytes = size_t(n) * 2 * sizeof(bf);
    if (rem < row_pair_bytes) {
      throw std::invalid_argument(
          "FROST dense run: insufficient scratch for fused SwiGLU");
    }
    const int chunk_m =
        std::min(j.m, static_cast<int>(rem / row_pair_bytes));
    auto *tmp_g =
        reinterpret_cast<bf *>(static_cast<char *>(scratch) + q_bytes);
    auto *tmp_u = tmp_g + size_t(chunk_m) * size_t(n);
    const int k_steps = k / 64;
    for (int m0 = 0; m0 < j.m; m0 += chunk_m) {
      const int cm = std::min(chunk_m, j.m - m0);
      const Q8Pair *q_slice = q_buf + size_t(m0) * size_t(k_steps);
      if (j.w[0].l.ggml == j.w[1].l.ggml) {
        matmul_q8(j.w[0].l.ggml, j.w[0].codes, j.w[1].codes, q_slice, tmp_g,
                  tmp_u, cm, n, k, n, n, mode, true, st);
      } else {
        matmul_q8(j.w[0].l.ggml, j.w[0].codes, nullptr, q_slice, tmp_g, nullptr,
                  cm, n, k, n, 0, mode, true, st);
        matmul_q8(j.w[1].l.ggml, j.w[1].codes, nullptr, q_slice, tmp_u, nullptr,
                  cm, n, k, n, 0, mode, true, st);
      }
      swiglu_bf16_to_a64(tmp_g, tmp_u, cm, n, j.single_silu, nullptr,
                         j.rounded + size_t(m0) * size_t(n), st);
    }
    return;
  }

  // Fused dual launch when gate + up share FROST type and output width.
  if (j.count == 2 && j.w[0].l.ggml == j.w[1].l.ggml &&
      j.w[0].l.n == j.w[1].l.n) {
    const int n = j.w[0].l.n;
    if (j.direct[0] && j.direct[1]) {
      matmul_q8(j.w[0].l.ggml, j.w[0].codes, j.w[1].codes, q_buf, j.direct[0],
                j.direct[1], j.m, n, k, n, n, mode, true, st);
      return;
    }
    if (j.rounded) {
      matmul_q8(j.w[0].l.ggml, j.w[0].codes, j.w[1].codes, q_buf, j.rounded,
                j.rounded + n, j.m, n, k, 2 * n, 2 * n, mode, true, st);
    }
    if (j.out) {
      matmul_q8(j.w[0].l.ggml, j.w[0].codes, j.w[1].codes, q_buf, j.out,
                j.out + n, j.m, n, k, 2 * n, 2 * n, mode, false, st);
    }
    return;
  }

  int total_width = 0;
  for (int i = 0; i < j.count; ++i) total_width += j.w[i].l.n;
  int offset = 0;
  for (int i = 0; i < j.count; ++i) {
    const auto &w = j.w[i];
    if (j.direct[i]) {
      matmul_q8(w.l.ggml, w.codes, nullptr, q_buf, j.direct[i], nullptr, j.m,
                w.l.n, k, w.l.n, 0, mode, true, st);
    } else {
      if (j.rounded) {
        matmul_q8(w.l.ggml, w.codes, nullptr, q_buf, j.rounded + offset,
                  nullptr, j.m, w.l.n, k, total_width, 0, mode, true, st);
      }
      if (j.out) {
        matmul_q8(w.l.ggml, w.codes, nullptr, q_buf, j.out + offset, nullptr,
                  j.m, w.l.n, k, total_width, 0, mode, false, st);
      }
    }
    offset += w.l.n;
  }
}

void DenseCompute::run_dense_ffn(const linear::Weight &w_gate,
                                 const linear::Weight &w_up,
                                 const linear::Weight &w_down, const bf *x,
                                 int m, bool single_silu, bf *out_bf16,
                                 float *out_f32, void *scratch, size_t bytes,
                                 cudaStream_t st) {
  const int hidden = w_gate.l.k;
  const int ffn = w_gate.l.n;
  if (!x || m <= 0 || (!out_bf16 && !out_f32) ||
      !tundra::frost::dense_ffn_pair(w_gate.l.ggml, w_up.l.ggml, w_down.l.ggml,
                                     hidden, ffn) ||
      w_up.l.n != ffn || w_up.l.k != hidden || w_down.l.n != hidden ||
      w_down.l.k != ffn) {
    throw std::invalid_argument("FROST run_dense_ffn: invalid FFN geometry");
  }
  const size_t q_in_bytes =
      align256(size_t(m) * size_t(hidden / 64) * sizeof(Q8Pair));
  const size_t q_mid_bytes =
      align256(size_t(m) * size_t(ffn / 64) * sizeof(Q8Pair));
  const size_t gu_row_bytes = size_t(ffn) * 2 * sizeof(float);
  if (!scratch || bytes < q_in_bytes + q_mid_bytes + gu_row_bytes) {
    throw std::invalid_argument("FROST run_dense_ffn: insufficient scratch");
  }
  auto *base = static_cast<char *>(scratch);
  auto *q_in = reinterpret_cast<Q8Pair *>(base);
  auto *q_mid = reinterpret_cast<Q8Pair *>(base + q_in_bytes);
  const size_t rem = bytes - q_in_bytes - q_mid_bytes;
  const int chunk_m = std::min(m, static_cast<int>(rem / gu_row_bytes));
  auto *g_f32 = reinterpret_cast<float *>(base + q_in_bytes + q_mid_bytes);
  auto *u_f32 = g_f32 + size_t(chunk_m) * size_t(ffn);

  quantize_bf16_a32(x, m, hidden, q_in, st);
  for (int m0 = 0; m0 < m; m0 += chunk_m) {
    const int cm = std::min(chunk_m, m - m0);
    const Q8Pair *qi = q_in + size_t(m0) * size_t(hidden / 64);
    Q8Pair *qm = q_mid + size_t(m0) * size_t(ffn / 64);
    if (w_gate.l.ggml == w_up.l.ggml) {
      matmul_q8(w_gate.l.ggml, w_gate.codes, w_up.codes, qi, g_f32, u_f32, cm,
                ffn, hidden, ffn, ffn, ActMode::A32, false, st);
    } else {
      matmul_q8(w_gate.l.ggml, w_gate.codes, nullptr, qi, g_f32, nullptr, cm,
                ffn, hidden, ffn, 0, ActMode::A32, false, st);
      matmul_q8(w_up.l.ggml, w_up.codes, nullptr, qi, u_f32, nullptr, cm, ffn,
                hidden, ffn, 0, ActMode::A32, false, st);
    }
    swiglu_f32_to_a64(g_f32, u_f32, cm, ffn, single_silu, qm, nullptr, st);
  }
  if (out_bf16) {
    matmul_q8(w_down.l.ggml, w_down.codes, nullptr, q_mid, out_bf16, nullptr, m,
              hidden, ffn, hidden, 0, ActMode::A64, true, st);
  }
  if (out_f32) {
    matmul_q8(w_down.l.ggml, w_down.codes, nullptr, q_mid, out_f32, nullptr, m,
              hidden, ffn, hidden, 0, ActMode::A64, false, st);
  }
}

} // namespace glimmer::frost
