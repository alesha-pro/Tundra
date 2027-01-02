// SPDX-License-Identifier: MIT
// Dense K128 FROST3/FROST4 weighted least-squares codebook fitter for sm_86+.
// Each half-warp (16 lanes, one K8 subgroup per lane) cooperatively fits one
// [128]-element row across both codebook banks, 6 initial scale multipliers,
// and `rounds` alternating least-squares scale refit passes.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

using U = unsigned int;
using B = unsigned char;

#define FIT_INLINE __device__ __forceinline__

template <int N> FIT_INLINE float half_warp_sum(float x, U mask) {
#pragma unroll
  for (int off = N / 2; off > 0; off >>= 1) {
    x += __shfl_xor_sync(mask, x, off);
  }
  return x;
}

template <int N> FIT_INLINE float half_warp_max(float x, U mask) {
#pragma unroll
  for (int off = N / 2; off > 0; off >>= 1) {
    x = fmaxf(x, __shfl_xor_sync(mask, x, off));
  }
  return x;
}

struct Lut {
  float m[7];
  uint2 q;
};

// Bits==3: signed codebook levels (codes 0..7).
// Bits==4: folded magnitude codebook levels + sign bit 3 (codes 0..15).
template <int Bits> FIT_INLINE int nearest_level(float x, const Lut &r, int &code) {
  const float v = (Bits == 3) ? x : fabsf(x);
  const int k = (v > r.m[0]) + (v > r.m[1]) + (v > r.m[2]) + (v > r.m[3]) +
                (v > r.m[4]) + (v > r.m[5]) + (v > r.m[6]);
  const int q = static_cast<signed char>(__byte_perm(r.q.x, r.q.y, k));
  if constexpr (Bits == 4) {
    const bool neg = x < 0.0f;
    code = neg ? (k + 8) : k;
    return neg ? -q : q;
  } else {
    code = k;
    return q;
  }
}

template <int Bits>
__global__ __launch_bounds__(128, 6) void fit_k128_kernel(
    const float *__restrict__ w_block,
    const float *__restrict__ diag_weights,
    const signed char *__restrict__ book,
    float *__restrict__ q_out,
    B *__restrict__ codes_out,
    B *__restrict__ tids_out,
    unsigned short *__restrict__ scales_u16_out,
    int n_out,
    int rounds) {
  constexpr int kLevels = (Bits == 3) ? 32 : 16;
  constexpr int kTotalTables = 2 * kLevels;
  constexpr float kStarts[6] = {1.0f, 0.91f, 0.82f, 0.71f, 1.12f, 0.60f};

  __shared__ Lut lut[64];
  __shared__ float s_wt[128];
  if (threadIdx.x < kTotalTables) {
    const signed char *row_ptr = book + 8 * threadIdx.x;
    Lut &entry = lut[threadIdx.x];
    entry.q = *reinterpret_cast<const uint2 *>(row_ptr);
#pragma unroll
    for (int k = 0; k < 7; ++k) {
      entry.m[k] = 0.5f * (static_cast<float>(row_ptr[k]) +
                           static_cast<float>(row_ptr[k + 1]));
    }
  }
  s_wt[threadIdx.x] =
      (diag_weights != nullptr) ? fmaxf(diag_weights[threadIdx.x], 1e-12f) : 1.0f;
  __syncthreads();

  const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
  const int sg = threadIdx.x & 15;
  if (row >= n_out) {
    return;
  }
  const U hw_mask = 0xffffu << (threadIdx.x & 16);

  const size_t base = static_cast<size_t>(row) * 128 + static_cast<size_t>(sg) * 8;
  const float *wt_ptr = s_wt + sg * 8;
  float v[8];
  const float4 v0 = *reinterpret_cast<const float4 *>(w_block + base);
  const float4 v1 = *reinterpret_cast<const float4 *>(w_block + base + 4);
  v[0] = v0.x; v[1] = v0.y; v[2] = v0.z; v[3] = v0.w;
  v[4] = v1.x; v[5] = v1.y; v[6] = v1.z; v[7] = v1.w;

  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    peak = fmaxf(peak, fabsf(v[i]));
  }
  const float base_s = fmaxf(half_warp_max<16>(peak, hw_mask) / 127.0f, 0x1p-24f);

  float best_cost = 1e35f;
  float best_s = base_s;
  int best_tid = 0;

  const int total_trials = 12 + rounds;
  for (int q = 0; q < total_trials; ++q) {
    const bool refit = (q >= 12);
    const int bank = refit ? (best_tid >= kLevels ? 1 : 0) : (q / 6);
    float s = best_s;
    if (refit) {
      float cross = 0.0f;
      float sq = 0.0f;
      const Lut b = lut[best_tid];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int code;
        const float qi = static_cast<float>(nearest_level<Bits>(v[i] / best_s, b, code));
        const float wi = wt_ptr[i];
        cross += wi * v[i] * qi;
        sq += wi * qi * qi;
      }
      s = half_warp_sum<16>(cross, hw_mask) / fmaxf(1e-30f, half_warp_sum<16>(sq, hw_mask));
    } else {
      s = base_s * kStarts[q % 6];
    }
    s = __half2float(__float2half_rn(fminf(65504.0f, fmaxf(0x1p-24f, s))));

    float vs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vs[i] = v[i] / s;
    }

    const int from = bank * kLevels;
    const int end = from + kLevels;
    int pick = from;
    float local_best = 1e35f;
#pragma unroll 1
    for (int id = from; id < end; ++id) {
      const Lut b = lut[id];
      float err = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int code;
        const float qi = static_cast<float>(nearest_level<Bits>(vs[i], b, code));
        const float d = vs[i] - qi;
        err += wt_ptr[i] * d * d;
      }
      if (err < local_best) {
        local_best = err;
        pick = id;
      }
    }
    const float row_cost = half_warp_sum<16>(local_best, hw_mask) * (s * s);
    if (row_cost < best_cost) {
      best_cost = row_cost;
      best_s = s;
      best_tid = pick;
    }
  }

  const Lut b = lut[best_tid];
  tids_out[static_cast<size_t>(row) * 16 + sg] = static_cast<B>(best_tid % kLevels);
  if (sg == 0) {
    const unsigned short mag = __half_as_ushort(__float2half_rn(best_s)) & 0x7FFFu;
    const unsigned short bank_bit = (best_tid >= kLevels) ? 0x8000u : 0x0000u;
    scales_u16_out[row] = static_cast<unsigned short>(mag | bank_bit);
  }

  float qv[8];
  B cv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int code;
    const int qi = nearest_level<Bits>(v[i] / best_s, b, code);
    qv[i] = static_cast<float>(qi) * best_s;
    cv[i] = static_cast<B>(code);
  }
  *reinterpret_cast<float4 *>(q_out + base) = make_float4(qv[0], qv[1], qv[2], qv[3]);
  *reinterpret_cast<float4 *>(q_out + base + 4) = make_float4(qv[4], qv[5], qv[6], qv[7]);
  *reinterpret_cast<uint2 *>(codes_out + base) = make_uint2(
      static_cast<U>(cv[0]) | (static_cast<U>(cv[1]) << 8) |
          (static_cast<U>(cv[2]) << 16) | (static_cast<U>(cv[3]) << 24),
      static_cast<U>(cv[4]) | (static_cast<U>(cv[5]) << 8) |
          (static_cast<U>(cv[6]) << 16) | (static_cast<U>(cv[7]) << 24));
}

}  // namespace

extern "C" int tundra_fit_k128_block(
    int bits,
    int n_out,
    int rounds,
    const float *w_block,
    const float *diag_weights,
    const signed char *book,
    float *q_out,
    unsigned char *codes_out,
    unsigned char *tids_out,
    unsigned short *scales_u16_out,
    cudaStream_t stream) {
  if ((bits != 3 && bits != 4) || n_out <= 0 || rounds < 0 ||
      !w_block || !book || !q_out || !codes_out || !tids_out || !scales_u16_out) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int grid = (n_out + 7) / 8;
  if (bits == 3) {
    fit_k128_kernel<3><<<grid, 128, 0, stream>>>(
        w_block, diag_weights, book, q_out, codes_out, tids_out, scales_u16_out,
        n_out, rounds);
  } else {
    fit_k128_kernel<4><<<grid, 128, 0, stream>>>(
        w_block, diag_weights, book, q_out, codes_out, tids_out, scales_u16_out,
        n_out, rounds);
  }
  return static_cast<int>(cudaGetLastError());
}
