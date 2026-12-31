// SPDX-License-Identifier: MIT
// One warp per group. Keep the portable Q8_0 and Q4_0 layout: FP16
// scale first, then 32 signed bytes or 16 (low i, high i+16) byte pairs.
#pragma once
#include "nc_kv.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::nemochonk::nc_kv {
using B = __nv_bfloat16;

// E4M3FN, round-to-nearest-even and saturate to finite. No FP8 ISA required.
__device__ __forceinline__ uint8_t encode_fp8(float x) {
    const unsigned bits = __float_as_uint(x), a = bits & 0x7fffffffu;
    const unsigned sign = (bits >> 24) & 128;
    if (a >= 0x43e00000u) return uint8_t(sign | 126u);
    const unsigned q = a < (121u << 23) ? unsigned(__float2int_rn(fabsf(x) * 512.f))
        : ((a + 0x7ffffu + ((a >> 20) & 1u)) >> 20) - (120u << 3);
    return uint8_t(sign | q);
}

__device__ __forceinline__ float decode_fp8(uint8_t b) {
    // Same significand as a half with its exponent bias adjusted by 8.
    return __half2float(__ushort_as_half(uint16_t(((b & 128u) << 8) | ((b & 127u) << 7)))) * 256.f;
}

template<NcKvType F>
__device__ __forceinline__ void pack(uint8_t* dst, size_t group, int lane, float x) {
    if constexpr (F == NcKvType::FP8) {
        dst[32 * group + lane] = encode_fp8(x);
    } else {
        constexpr bool q8 = F == NcKvType::Q8_0;
        dst += group * (q8 ? 34 : 18);
        // Sanitize before the warp reduction: a bad lane must not poison
        // the other 31 values. Clip before inversion as well as FP16 storage.
        constexpr float limit = 65504.f * (q8 ? 127.f : 8.f);
        x = (__float_as_uint(x) & 0x7fffffffu) < 0x7f800000u ? fminf(limit, fmaxf(-limit, x)) : 0.f;
        float peak = q8 ? fabsf(x) : x;
        #pragma unroll
        for (int i = 16; i; i >>= 1) {
            const float peer = __shfl_xor_sync(0xffffffffu, peak, i);
            if constexpr (q8) peak = fmaxf(peak, peer);
            else if (fabsf(peer) > fabsf(peak) || (fabsf(peer) == fabsf(peak) && peer > peak)) peak = peer;
        }
        const float d = peak * (q8 ? (1.f / 127.f) : -0.125f);
        if (!lane) *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        if constexpr (q8) {
            const int q = __float2int_rn(x * (peak > 0 ? 127.f / peak : 0.f));
            dst[2 + lane] = uint8_t(max(-127, min(127, q)));
        } else {
            const int q = max(0, min(15, __float2int_rn(x * (d != 0 ? 1.f / d : 0.f) + 8.f)));
            const int hi = __shfl_down_sync(0xffffffffu, q, 16);
            if (lane < 16) dst[2 + lane] = uint8_t(q | (hi << 4));
        }
    }
}

template<NcKvType F>
static __global__ void append_kernel(const B* k, const B* v, uint8_t* kc, uint8_t* vc,
                                     int pos, int T, int dim, const int* live) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    const size_t group = (size_t(live ? *live : pos) * dim + i) / 32;
    const int lane = threadIdx.x & 31;
    pack<F>(kc, group, lane, __bfloat162float(k[i]));
    if (v) pack<F>(vc, group, lane, __bfloat162float(v[i]));
}

inline void append(NcKvType fmt, const B* k, const B* v, void* kc, void* vc, int pos, int T,
                   int dim, cudaStream_t stream, const int* live = nullptr) {
    const unsigned grid = unsigned((size_t(T) * dim + 255) / 256);
    auto* x = static_cast<uint8_t*>(kc);
    auto* y = static_cast<uint8_t*>(vc);
    if (fmt == NcKvType::FP8)
        append_kernel<NcKvType::FP8><<<grid, 256, 0, stream>>>(k, v, x, y, pos, T, dim, live);
    else if (fmt == NcKvType::Q8_0)
        append_kernel<NcKvType::Q8_0><<<grid, 256, 0, stream>>>(k, v, x, y, pos, T, dim, live);
    else
        append_kernel<NcKvType::Q4_0><<<grid, 256, 0, stream>>>(k, v, x, y, pos, T, dim, live);
}

template<NcKvType F>
__device__ __forceinline__ float load(const void* buf, size_t i) {
    const auto* bytes = static_cast<const uint8_t*>(buf);
    if constexpr (F == NcKvType::FP8) return decode_fp8(bytes[i]);
    constexpr bool q8 = F == NcKvType::Q8_0;
    const auto* p = bytes + (i >> 5) * (q8 ? 34 : 18);
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
    if constexpr (q8) return d * reinterpret_cast<const int8_t*>(p + 2)[i & 31];
    const int nibble = (p[2 + (i & 15)] >> ((i & 16) ? 4 : 0)) & 15;
    return d * (nibble - 8);
}

// Blocks for the index scores of T rows, a warp for each key. A graph replays the grid it was
// captured with, so a recorded step would launch a block for every four keys of --ctx, not of the
// conversation. It takes 2048 blocks a row at most, as many as 8192 keys need, and each one walks
// its share of the live keys.
inline dim3 score_grid(int keys, int T, bool recorded) {
    const int blocks = (keys + 3) / 4;
    return dim3(recorded && blocks > 2048 ? 2048 : blocks, T);
}

// Keep the original BF16 scorers (including portable WMMA) unchanged.
// For packed rows a warp reads a key once and reuses it across index heads.
template<NcKvType F>
static __global__ void score_kernel(const B* q, const B* w, const void* keys, float* scores,
                                    int pos, int stride, int heads, float scale, const int* live) {
    const int t = blockIdx.y, lane = threadIdx.x & 31, last = (live ? *live : pos) + t;
    for (int j = blockIdx.x * 4 + threadIdx.x / 32; j <= last; j += gridDim.x * 4) {
        const size_t base = size_t(j) * 128 + lane;
        const float k0 = load<F>(keys, base), k1 = load<F>(keys, base + 32);
        const float k2 = load<F>(keys, base + 64), k3 = load<F>(keys, base + 96);
        float total = 0;
        for (int h = 0; h < heads; ++h) {
            const B* a = q + (t * heads + h) * 128 + lane;
            float dot = __bfloat162float(a[0]) * k0 + __bfloat162float(a[32]) * k1
                      + __bfloat162float(a[64]) * k2 + __bfloat162float(a[96]) * k3;
            #pragma unroll
            for (int i = 16; i; i >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, i);
            if (!lane) total = fmaf(__bfloat162float(w[t * heads + h]) * scale, fmaxf(dot, 0.f), total);
        }
        if (!lane) scores[size_t(t) * stride + j] = total;
    }
}

inline void score(NcKvType fmt, const B* q, const B* w, const void* keys, float* scores, int pos,
                  int T, int stride, int heads, float scale, cudaStream_t stream, const int* live = nullptr) {
    const dim3 grid = score_grid(stride, T, live);
    if (fmt == NcKvType::FP8)
        score_kernel<NcKvType::FP8><<<grid,128,0,stream>>>(q,w,keys,scores,pos,stride,heads,scale,live);
    else if (fmt == NcKvType::Q8_0)
        score_kernel<NcKvType::Q8_0><<<grid,128,0,stream>>>(q,w,keys,scores,pos,stride,heads,scale,live);
    else
        score_kernel<NcKvType::Q4_0><<<grid,128,0,stream>>>(q,w,keys,scores,pos,stride,heads,scale,live);
}
} // namespace strata::nemochonk::nc_kv
