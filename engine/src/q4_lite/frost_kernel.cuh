// SPDX-License-Identifier: MIT
#pragma once
#include "strata/quant/frost.hpp"
#include "frost_parallel.hpp"
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mutex>
#include <type_traits>

namespace tundra::frost {
using U = unsigned;
using Byte = unsigned char;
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
struct alignas(8) Q8Blk {
  uint2 q[8];
  float d, sum;
};
static_assert(sizeof(Q8Blk) == 72);

inline void check(cudaError_t s) {
  if (s != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(s));
}
// Device storage is initialized on the owning device. Once staged by the
// CTA prologue, all divergent table reads are shared memory instructions.
static __device__ uint2 bank[96];

// First use may be inside graph capture. Initialize outside the captured
// stream and publish readiness only after the device copy has completed.
struct RelaxCapture {
  cudaStreamCaptureMode previous = cudaStreamCaptureModeRelaxed;
  RelaxCapture() { check(cudaThreadExchangeStreamCaptureMode(&previous)); }
  ~RelaxCapture() { (void)cudaThreadExchangeStreamCaptureMode(&previous); }
  RelaxCapture(const RelaxCapture &) = delete;
  RelaxCapture &operator=(const RelaxCapture &) = delete;
};

struct UploadStream {
  cudaStream_t stream{};
  UploadStream() {
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  ~UploadStream() { (void)cudaStreamDestroy(stream); }
  UploadStream(const UploadStream &) = delete;
  UploadStream &operator=(const UploadStream &) = delete;
};

static void stage() {
  static std::once_flag ready[64];
  int d;
  check(cudaGetDevice(&d));
  if (d < 0 || d >= 64)
    throw std::runtime_error("FROST: invalid CUDA device");
  std::call_once(ready[d], [d] {
    static_assert(sizeof(Books) == 768);
    RelaxCapture relaxed;
    int major;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d));
    if (major < 8)
      throw std::runtime_error("FROST requires CUDA compute capability 8.0 or newer");
    UploadStream upload;
    check(cudaMemcpyToSymbolAsync(bank, &books(), sizeof(Books), 0,
                                  cudaMemcpyHostToDevice, upload.stream));
    check(cudaStreamSynchronize(upload.stream));
  });
}

// Two ranks compute disjoint output rows of each routed projection. Rank
// zero owns the cache, input and destination. Rank one uses peer addressing
// for these buffers. The event pair makes the fork and join graph nodes.
struct Peer {
  cudaStream_t stream{};
  cudaEvent_t start{}, done{};
  struct Select {
    Select() { check(cudaSetDevice(1)); }
    ~Select() { (void)cudaSetDevice(0); }
  };
  Peer() {
    RelaxCapture relaxed;
    int owner, available;
    check(cudaGetDevice(&owner));
    check(cudaDeviceCanAccessPeer(&available, 1, 0));
    if (owner || !available)
      throw std::runtime_error(
          "FROST TP2 needs a primary CUDA0 with peer access from CUDA1");
    check(cudaEventCreateWithFlags(&start, cudaEventDisableTiming));
    Select rank;
    auto rc = cudaDeviceEnablePeerAccess(0, 0);
    if (rc == cudaErrorPeerAccessAlreadyEnabled)
      (void)cudaGetLastError();
    else
      check(rc);
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    std::fprintf(stderr, "FROST TP2: routed output rows split equally on CUDA0 "
                         "and CUDA1, cache on CUDA0\n");
  }
  ~Peer() {
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(done);
    (void)cudaStreamDestroy(stream);
  }
};
inline Peer &peer() {
  static thread_local Peer p;
  return p;
}
static void prepare() {
  stage();
  if (split_rows) {
    (void)peer();
    Peer::Select rank;
    stage();
  }
}

#define FROST_INLINE __device__ __forceinline__
FROST_INLINE float fp(U bits) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}
FROST_INLINE U perm(uint2 t, U q) {
  U v;
  asm("prmt.b32 %0,%1,%2,%3;" : "=r"(v) : "r"(t.x), "r"(t.y), "r"(q));
  return v;
}
template <int Bits> FROST_INLINE U expand(uint2 t, U q) {
  if constexpr (Bits == 3)
    return perm(t, q);
  // With nonnegative levels, sign replication selects zero. Bias keeps
  // subtraction independent in the four bytes, including negative codes.
  return ((perm(t, q) + 0x80808080u - perm(t, q ^ 0x8888u)) ^ 0x80808080u);
}
FROST_INLINE int4 mma(uint4 a, uint2 x, int4 v) {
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

// Each lane reads the group at 8*l for both A and B. Its two words
// implement pi(4*l+i+16*v)=8*l+4*v+i without a cross-lane exchange.
template <int Bits, bool Verify>
FROST_INLINE void unpack(const Tile<Bits> &w, int h, int lane, U scales,
                const uint2 *lut, uint4 &a, uint4 &b) {
  const auto &p = w.b[h];
  U q[4], hi = 0, t = (Verify ? __ldg(&p.t[lane]) : p.t[lane]);
  if constexpr (Bits == 3) {
    const uint2 u = (Verify ? __ldg(&p.xy[lane]) : p.xy[lane]);
    const U z = (Verify ? __ldg(&p.z[lane]) : p.z[lane]);
    q[0] = u.x & 0x77777777u;
    q[1] = u.y & 0x77777777u;
    q[2] = z & 0x77777777u;
    q[3] = ((u.x >> 3) & 0x11111111u) | ((u.y >> 2) & 0x22222222u) |
           ((z >> 1) & 0x44444444u);
    hi = (Verify ? __ldg(&w.hi[lane]) : w.hi[lane]) >> (4 * h);
  } else {
    uint4 u = (Verify ? __ldg(&p.q[lane]) : p.q[lane]);
    q[0] = u.x;
    q[1] = u.y;
    q[2] = u.z;
    q[3] = u.w;
  }
  U y[8], indices = 0;
  if constexpr (Verify) {
    // Pack all four selector bytes. PRMT's sign replication supplies
    // alternating codebook bank bits from the two FP16 signs.
    indices = perm({t, t >> 4}, 0x5140) & 0x0f0f0f0fu;
    U banks = perm({scales, 0}, 0xb9b9);
    if constexpr (Bits == 3) {
      indices |= ((hi & 15) * 0x02040810u) & 0x10101010u;
      indices |= banks & 0x20202020u;
    } else {
      indices |= banks & 0x10101010u;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    U i;
    if constexpr (Verify) {
      i = (indices >> (j * 8)) & 255;
    } else {
      i = ((t >> (j * 4)) & 15) | (((hi >> j) & 1) << 4);
      i |= ((scales >> (15 + 16 * (j & 1))) & 1) << (Bits == 3 ? 5 : 4);
    }
    uint2 entry = lut[i];
    y[2 * j] = expand<Bits>(entry, q[j]);
    y[2 * j + 1] = expand<Bits>(entry, q[j] >> 16);
  }
  a = {y[0], y[2], y[1], y[3]};
  b = {y[4], y[6], y[5], y[7]};
}

struct Groups {
  const unsigned long long *ptr;
  const int *start;
  const int *count;
  const int *dst;
  const int *tok;
  FROST_INLINE int size() const { return *count; }
  FROST_INLINE const Byte *weights(int g) const {
    return reinterpret_cast<const Byte *>(ptr[g]);
  }
  FROST_INLINE int output(int i) const { return dst[i]; }
};
struct Prompt {
  const Byte *ptr[256];
  const int *start;
  const int *tok;
  int count;
  FROST_INLINE int size() const { return count; }
  FROST_INLINE const Byte *weights(int g) const { return ptr[g]; }
  FROST_INLINE int output(int i) const { return i; }
};

template <bool Single>
FROST_INLINE void accumulate(float4 &acc, int4 v, float even, float odd, U s) {
  float left = fp(s & 32767), right = fp((s >> 16) & 32767);
  acc.x += v.x * (even * left);
  if constexpr (!Single)
    acc.y += v.y * (odd * left);
  acc.z += v.z * (even * right);
  if constexpr (!Single)
    acc.w += v.w * (odd * right);
}
template <bool Single, bool Wide = false>
FROST_INLINE void add(float4 &acc, int4 v, float ds, U s) {
  // B fragments were loaded by token lane / 4. Accumulators are returned
  // for tokens 2 * (lane % 4) and its successor. Only the scales need a
  // broadcast. Keep both packed code words in the lane that loaded them.
  int col = (threadIdx.x % 4) * 8;
  // Keep the 32-token tile's broadcasts together. On sm_86, CUDA
  // 12.8 otherwise schedules across fragments and spills registers.
  if constexpr (Wide)
    __syncwarp();
  float even = Single ? ds : __shfl_sync(~0u, ds, col);
  float odd = Single ? 0 : __shfl_sync(~0u, ds, col + 4);
  accumulate<Single>(acc, v, even, odd, s);
}
template <int Bits, bool Down, bool Prefill, int Split, int J, bool Single,
          class Route>
__global__ __launch_bounds__(128, 8) void product(Route route,
                                                  const Byte *input,
                                                  float *result, int offset,
                                                  int row_base) {
  constexpr bool Verify = !Single && !Prefill && !Down;
  static_assert(Split == 1 || Split == 2 || Split == 4);
  constexpr int k = Down ? 512 : 2048;
  constexpr int table = Bits == 3 ? 64 : 32;
  static_assert(J == 1 || ((J == 2 || J == 4) && Prefill && Split == 1));
  static_assert(!Single || (!Prefill && J == 1));
  constexpr int rows = Single ? 1 : 8 * J;
  // Adjacent prompt tiles for one expert reuse the same cache lines.
  const int g = Prefill ? blockIdx.z : blockIdx.y;
  const int batch = Prefill ? blockIdx.y : blockIdx.z;
  const int batches = Prefill ? gridDim.y : gridDim.z;
  if (g >= route.size())
    return;
  int lo = route.start[g] + rows * batch, hi = route.start[g + 1];
  if (lo >= hi)
    return;
  __shared__ uint2 lut[table];
  if (threadIdx.x < table)
    lut[threadIdx.x] = bank[(Bits == 3 ? 0 : 64) + threadIdx.x];
  __syncthreads();
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int row = row_base + (blockIdx.x * (4 / Split) + warp / Split) * 16;
  const auto *base =
      reinterpret_cast<const Tile<Bits> *>(route.weights(g) + offset) +
      row / 16 * (k / 128);
  for (int first = lo; first < hi; first += rows * batches) {
    float4 acc[J] = {};
    const Byte *x[J];
#pragma unroll
    for (int j = 0; j < J; j++) {
      int token = Single ? first : min(first + 8 * j + lane / 4, hi - 1);
      if constexpr (!Down)
        token = route.tok[token];
      x[j] = input + size_t(token) * (k / 64) * (!Down && Prefill ? 80 : 72);
    }
    // Reuse each unpacked K64 fragment for J sets of eight tokens.
    // Keep verify K rolled so only one fragment is live across the shuffles.
#pragma unroll(Prefill || !Down ? 1 : 2)
    for (int step = Verify ? 0 : warp % Split; step < k / 64; step += Split) {
      const int h = Verify ? step + warp % Split : step;
      const auto &tile = base[Verify ? step / 2 + (warp % Split) / 2 : h / 2];
      U scales = (Verify ? __ldg(&tile.s[lane / 4]) : tile.s[lane / 4]);
      uint4 a, b;
      unpack<Bits, Verify>(tile, h & 1, lane, scales, lut, a, b);
#pragma unroll
      for (int j = 0; j < J; j++) {
        const int l = lane % 4;
        if constexpr (Down) {
          const Q8Blk &v = reinterpret_cast<const Q8Blk *>(x[j])[h];
          int4 sum = mma(a, v.q[l], {});
          sum = mma(b, v.q[l + 4], sum);
          add<Single>(acc[j], sum, v.d, scales);
        } else {
          // Reuse the runner's gate input, including fused residual
          // quantization. Its K32 scales are independent. Never add across
          // unequal scales.
          const Byte *block = x[j] + h * (Prefill ? 80 : 72);
          if constexpr (Prefill) {
            // The prompt producer pads every pair of K32 blocks to 80
            // bytes. Read complete lane words and their scales together.
            const auto *q = reinterpret_cast<const uint2 *>(block);
            const auto d = *reinterpret_cast<const float2 *>(block + 64);
            add<Single, J == 4>(acc[j], mma(a, q[l], {}), d.x, scales);
            add<Single, J == 4>(acc[j], mma(b, q[l + 4], {}), d.y, scales);
          } else {
            const auto *u = reinterpret_cast<const U *>(block) + 1 + 2 * l;
            const auto *v = u + 9;
            U da = *reinterpret_cast<const U *>(block);
            U db = *reinterpret_cast<const U *>(block + 36);
            if constexpr (Single) {
              add<true>(acc[j], mma(a, {u[0], u[1]}, {}), fp(da), scales);
              add<true>(acc[j], mma(b, {v[0], v[1]}, {}), fp(db), scales);
            } else {
              // Both K32 scales occupy the low half of their own word.
              // Exchange them together, then apply each to its own MMA.
              U pair = perm({da, db}, 0x5410);
              U even = __shfl_sync(~0u, pair, 8 * l);
              U odd = __shfl_sync(~0u, pair, 8 * l + 4);
              accumulate<false>(acc[j], mma(a, {u[0], u[1]}, {}), fp(even),
                                fp(odd), scales);
              accumulate<false>(acc[j], mma(b, {v[0], v[1]}, {}), fp(even >> 16),
                                fp(odd >> 16), scales);
            }
          }
        }
      }
    }
    if constexpr (Split > 1) {
      // One-token decode only consumes the first column. Avoid writing
      // the other two accumulators to shared memory for that case.
      using Partial = std::conditional_t<Single, float2, float4>;
      __shared__ Partial partial[128];
      if constexpr (Single)
        partial[threadIdx.x] = {acc[0].x, acc[0].z};
      else
        partial[threadIdx.x] = acc[0];
      __syncthreads();
      if (warp % Split == 0) {
#pragma unroll
        for (int i = 1; i < Split; i++) {
          auto v = partial[threadIdx.x + i * 32];
          acc[0].x += v.x;
          if constexpr (Single) {
            acc[0].z += v.y;
          } else {
            acc[0].y += v.y;
            acc[0].z += v.z;
            acc[0].w += v.w;
          }
        }
      }
      __syncthreads();
    }
    if (warp % Split == 0) {
#pragma unroll
      for (int j = 0; j < J; j++) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
          int entry = first + 8 * j + 2 * (lane % 4) + i;
          if (Single ? (i == 0 && lane % 4 == 0) : entry < hi) {
            int dest = Down ? route.output(entry) : entry;
            float *y = result + size_t(dest) * (Down || Prefill ? 2048 : 1024) +
                       row + lane / 4;
            y[0] = i ? acc[j].y : acc[j].x;
            y[8] = i ? acc[j].w : acc[j].z;
          }
        }
      }
    }
  }
}

// One warp quantizes 64 SwiGLU outputs. A group may own zero entries.
template <class Route>
__global__ void swiglu(Route route, const float *gu, Q8Blk *h, int stride) {
  int g = blockIdx.y;
  if (g >= route.size())
    return;
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int lane = threadIdx.x % 32;
  for (int i = route.start[g] + warp / 8; i < route.start[g + 1];
       i += gridDim.x) {
    int col = warp % 8 * 64;
    const float *x = gu + size_t(i) * stride + col + lane;
    float a = x[0] / (1.f + expf(-x[0])) * x[512];
    float b = x[32] / (1.f + expf(-x[32])) * x[544];
    float peak = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int j = 16; j; j >>= 1)
      peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, j));
    float d = peak / 127.f, inv = d > 0 ? 1.f / d : 0;
    int qa = max(-127, min(127, __float2int_rn(a * inv)));
    int qb = max(-127, min(127, __float2int_rn(b * inv)));
    Q8Blk &v = h[i * 8 + warp % 8];
    auto *codes = reinterpret_cast<signed char *>(v.q);
    codes[lane] = qa;
    codes[lane + 32] = qb;
    // Only the codes and scale enter the signed down product.
    if (!lane) {
      v.d = d;
      v.sum = 0;
    }
  }
}
#undef FROST_INLINE

template <bool Down, bool Prefill, int Split, int J = 1, bool Single = false,
          class Route>
void dispatch(int type, Route route, int groups, int batches, const void *x,
              float *y, int off, cudaStream_t stream) {
  int rows = Down ? 2048 : 1024;
  int width = split_rows ? rows / 2 : rows;
  dim3 grid(width / 64 * Split, Prefill ? batches : groups,
            Prefill ? groups : batches);
  auto launch = [&](cudaStream_t s, int first) {
    if (type == 160)
      product<3, Down, Prefill, Split, J, Single><<<grid, 128, 0, s>>>(
          route, static_cast<const Byte *>(x), y, off, first);
    else
      product<4, Down, Prefill, Split, J, Single><<<grid, 128, 0, s>>>(
          route, static_cast<const Byte *>(x), y, off, first);
    check(cudaGetLastError());
  };
  if (!split_rows) {
    launch(stream, 0);
    return;
  }
  auto &p = peer();
  check(cudaEventRecord(p.start, stream));
  {
    Peer::Select rank;
    check(cudaStreamWaitEvent(p.stream, p.start, 0));
    launch(p.stream, width);
    check(cudaEventRecord(p.done, p.stream));
  }
  launch(stream, 0);
  check(cudaStreamWaitEvent(stream, p.done, 0));
}
} // namespace tundra::frost
