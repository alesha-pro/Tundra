// SPDX-License-Identifier: MIT
// Offline table search. Each lane owns one contiguous eight element subgroup.
// CUDA implementation of weighted least squares and block error compensation.
#include <cuda_runtime.h>

#include <cuda_fp16.h>
#include <math.h>

using U = unsigned;
using C = unsigned char;
#define F __device__ __forceinline__
struct Lut {
  float m[7];
  uint2 q;
};
template <int n> F float sum(float x) {
#pragma unroll
  for (int j = n / 2; j; j >>= 1)
    x += __shfl_xor_sync(~0, x, j);
  return x;
}
template <int n> F float mx(float x) {
#pragma unroll
  for (int j = n / 2; j; j >>= 1)
    x = fmaxf(x, __shfl_xor_sync(~0, x, j));
  return x;
}
// Signed levels for 3 bits, folded magnitudes for 4 bits.
template <int P> F int nearest(float x, const Lut &r, int &c) {
  float v = P == 0 ? x : fabsf(x);
  int k = (v > r.m[0]) + (v > r.m[1]) + (v > r.m[2]) + (v > r.m[3]) +
          (v > r.m[4]) + (v > r.m[5]) + (v > r.m[6]);
  int q = (signed char)__byte_perm(r.q.x, r.q.y, k);
  bool neg = P == 1 && x < 0;
  c = neg ? k + 8 : k;
  return neg ? -q : q;
}
struct X {
  const float *x, *wt, *corr, *R, *H;
  const signed char *book;
  half *sc;
  C *ids, *codes;
  int rows, K, n, levels, rounds;
  bool margin;
};
template <int P, int G, int S> __global__ void solve(X x) {
  constexpr int D = S / G;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ Lut lut[64];
  if (threadIdx.x < 2 * x.levels) {
    const signed char *row = x.book + 8 * threadIdx.x;
    Lut &entry = lut[threadIdx.x];
    entry.q = *reinterpret_cast<const uint2 *>(row);
    for (int k = 0; k < 7; ++k)
      entry.m[k] = .5f * (row[k] + row[k + 1]);
  }
  __syncthreads();
  if (j >= x.n)
    return;
  constexpr float starts[] = {1.f, .91f, .82f, .71f, 1.12f, .6f};
  int p = j * G, col = p % x.K, e = p / (x.K * x.rows);
  float v[G], a[G], m = 0;
#pragma unroll
  for (int i = 0; i < G; i++) {
    v[i] = x.x[p + i];
    a[i] = x.wt[e * x.K + col + i];
    m = fmaxf(m, fabsf(v[i]) / 127.f);
  }
  float m_max = mx<D>(m);
  float base = fminf(65504.f, fmaxf(isfinite(m_max) ? m_max : 0x1p-24f, 0x1p-24f));
  float best = INFINITY, bs = base;
  int bt = 0;
  // Each half warp chooses one bank and scale for 128 weights.
  const int trials = x.margin ? 5 : 6;
  for (int q = 0; q < 2 * trials + x.rounds; q++) {
    bool refit = q >= 2 * trials;
    int bank = refit ? bt / x.levels : q / trials;
    float s = bs;
    if (refit) {
      float cross = 0, sq = 0;
      Lut b = lut[bt];
#pragma unroll
      for (int i = 0; i < G; i++) {
        int c;
        float t = nearest<P>(v[i] / bs, b, c);
        if (x.margin) {
          cross += v[i] * t * a[i];
          sq += t * t * a[i];
        } else {
          cross += a[i] * v[i] * t;
          sq += a[i] * t * t;
        }
      }
      s = sum<D>(cross) / fmaxf(x.margin ? 1.e-24f : 1.e-30f, sum<D>(sq));
    } else
      s = base * (x.margin ? .64f + .115f * (q % 5) : starts[q % 6]);
    if (!isfinite(s))
      s = base;
    s = float(__float2half_rn(fminf(65504.f, fmaxf(0x1p-24f, s))));
    float vs[G];
#pragma unroll
    for (int i = 0; i < G; i++) {
      vs[i] = v[i] / s;
    }
    int from = bank * x.levels, end = from + x.levels;

    int pick = from;
    float cost = INFINITY;
#pragma unroll 1
    for (int id = from; id < end; id++) {
      Lut b = lut[id];
      float err = 0;
#pragma unroll
      for (int i = 0; i < G; i++) {
        int code;
        float qi = nearest<P>(vs[i], b, code);
        float d = vs[i] - qi;
        err += a[i] * d * d;
      }
      if (isfinite(err) && err < cost) {
        cost = err;
        pick = id;
      }
    }
    cost = sum<D>(cost) * s * s;
    if (isfinite(cost) && cost < best) {
      best = cost;
      bs = s;
      bt = pick;
    }
  }
  Lut b = lut[bt];
  if (j % D == 0)
    x.sc[j / D] = __float2half_rn(bt >= x.levels ? -bs : bs);
  x.ids[j] = C(bt % x.levels);
#pragma unroll
  for (int l = 0; l < G; l += 8) {
    float orig[8], newv[8], target[8], adj[8];
    U old_codes = 0, new_codes = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      int code;
      orig[i] = bs * nearest<P>(v[l + i] / bs, b, code);
      old_codes |= U(code) << (4 * i);
    }
    bool take = false;
    if (x.R) {
      int off = (e * x.K + col + l) * 8;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float z = v[l + i];
#pragma unroll
        for (int h = 0; h < 8; h++)
          z += v[l + h] * x.corr[off + 8 * h + i];
        adj[i] = target[i] = z;
      }
#pragma unroll
      for (int i = 0; i < 8; i++) {
        int code;
        newv[i] = bs * nearest<P>(adj[i] / bs, b, code);
        new_codes |= U(code) << (4 * i);
        float err = adj[i] - newv[i];
#pragma unroll
        for (int h = i + 1; h < 8; h++)
          adj[h] -= err * x.R[off + 8 * i + h];
      }
      float both[8], delta[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        both[i] = orig[i] + newv[i] - 2 * target[i];
        delta[i] = newv[i] - orig[i];
      }
      float loss = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float tr = 0;
#pragma unroll
        for (int h = 0; h < 8; h++)
          tr += x.H[off + i * 8 + h] * both[h];
        loss += delta[i] * tr;
      }
      take = loss < 0;
    }
    U packed = take ? new_codes : old_codes;
#pragma unroll
    for (int i = 0; i < 8; i++)
      x.codes[p + l + i] = C((packed >> (4 * i)) & 15);
  }
}

struct alignas(16) Triple {
  uint2 xy[32];
  U z[32];
  unsigned short t[32];
};
struct alignas(16) Four {
  uint4 q[32];
  unsigned short t[32];
};
template <int P> struct Tile;
template <> struct Tile<3> {
  Triple b[2];
  C hi[32];
  U s[8];
};
template <> struct Tile<4> {
  Four b[2];
  U s[8];
};
static_assert(sizeof(Tile<3>) == 960 && sizeof(Tile<4>) == 1184);
template <int P>
__global__ void packw(const C *codes, const C *index,
                      const unsigned short *scales, Tile<P> *dest, int K,
                      int dest_tiles) {
  constexpr int D = 2;
  int wt = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x & 31,
      G = K / (64 * D);
  if (wt >= dest_tiles)
    return;
  int n = (wt / G) * 16 + l / 4, h = wt % G;
  auto &w = dest[wt];
  U high = 0;
#pragma unroll
  for (int d = 0; d < D; d++) {
    U a[4], low = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int z = (n + 8 * (j % 2)) * K + h * 64 * D + d * 64 + j / 2 * 32 +
              (l % 4) * 8;
      U r = 0;
#pragma unroll
      for (int v = 0; v < 8; v++) {
        int i = v;
        r |= U(codes[z + v]) << (4 * i);
      }
      a[j] = r;
      if constexpr (P > 0) {
        int t = index[z / 8];
        low |= (t & 15) << (4 * j);
        if constexpr (P == 3)
          high |= ((t >> 4) & 1) << (d * 4 + j);
      }
    }
    if constexpr (P == 3) {
      auto &b = w.b[d];
      b.t[l] = low;
      b.xy[l] = {a[0] | ((a[3] & 0x11111111u) << 3),
                 a[1] | ((a[3] & 0x22222222u) << 2)};
      b.z[l] = a[2] | ((a[3] & 0x44444444u) << 1);
    } else {
      uint4 q = {a[0], a[1], a[2], a[3]};
      w.b[d].q[l] = q;
      w.b[d].t[l] = low;
    }
  }
  if constexpr (P == 3)
    w.hi[l] = high;
  if (l % 4 == 0)
    w.s[l / 4] = U(scales[n * G + h]) | (U(scales[(n + 8) * G + h]) << 16);
}

extern "C" int quantize(int bits, int rows, int k, int groups, int rounds,
                        int margin, const float *v, const float *weights, const float *corr,
                        const float *r, const float *h, const signed char *book,
                        half *sc, C *ids, C *codes, void *dst,
                        cudaStream_t stream) {
  X x = {v,
         weights,
         corr,
         r,
         h,
         book,
         sc,
         ids,
         codes,
         rows,
         k,
         groups,
         bits == 3 ? 32 : 16,
         rounds,
         margin != 0};
  if ((bits != 3 && bits != 4) || rows <= 0 || (rows % 16) != 0 ||
      k <= 0 || (k % 128) != 0 || groups <= 0 || (groups % 256) != 0 ||
      ((long long)groups * 8) % ((long long)rows * k) != 0)
    return cudaErrorInvalidValue;
  const int solve_blocks = (groups - 1) / 128 + 1;
  const int dest_tiles = groups / 256;
  const int pack_blocks = (dest_tiles - 1) / 4 + 1;
  if (bits == 3)
    solve<0, 8, 128><<<solve_blocks, 128, 0, stream>>>(x);
  else
    solve<1, 8, 128><<<solve_blocks, 128, 0, stream>>>(x);
  int error = cudaGetLastError();
  if (error)
    return error;
  auto scales = reinterpret_cast<const unsigned short *>(sc);
  if (bits == 3)
    packw<3><<<pack_blocks, 128, 0, stream>>>(codes, ids, scales,
                                              static_cast<Tile<3> *>(dst), k,
                                              dest_tiles);
  else
    packw<4><<<pack_blocks, 128, 0, stream>>>(codes, ids, scales,
                                              static_cast<Tile<4> *>(dst), k,
                                              dest_tiles);
  return cudaGetLastError();
}
