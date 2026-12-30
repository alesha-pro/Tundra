// SPDX-License-Identifier: MIT
// Tile scheduling and L2-only activation staging inspired by bpx03/QEngine
// (MIT, Copyright (c) 2026 Krzysztof Jagus). Native 32-value scales and layout.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace tundra::w4a8 {

// Per 64 values: 64 signed bytes, two FP32 scales, two exact code sums.
// One octet handles a group of 32. A half warp may be absent at the tail.
template<class Input>
__global__ void quant64(const Input* __restrict__ x, int64_t blocks, uint8_t* __restrict__ dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 15, i = lane & 7;
    const unsigned mask = 0xffu << (threadIdx.x & 24);
    for (int64_t b = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 16;
         b < blocks; b += int64_t(gridDim.x) * (blockDim.x / 16)) {
        const Input* src = x + b * 64 + 4 * lane;
        float v[4], peak = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float f = float(src[j]);
            v[j] = isfinite(f) ? f : 0.f;
            peak = fmaxf(peak, fabsf(v[j]));
        }
#pragma unroll
        for (int j = 4; j; j >>= 1) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, j, 8));
        const float inv = peak > 0 ? 127.f / peak : 0.f;
        unsigned packed = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = max(-127, min(127, __float2int_rn(v[j] * inv)));
            packed |= (unsigned(q) & 255u) << (8 * j);
        }
        uint8_t* row = dst + b * 80;
        reinterpret_cast<unsigned*>(row)[lane] = packed;
        int sum = __dp4a(int(packed), 0x01010101, 0);
#pragma unroll
        for (int j = 4; j; j >>= 1) sum += __shfl_xor_sync(mask, sum, j, 8);
        if (!i) {
            float* scales = reinterpret_cast<float*>(row + 64);
            scales[lane / 8] = peak / 127.f;
            scales[2 + lane / 8] = float(sum);
        }
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void fragment(uint32_t (&a)[4], const void* tile) {
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(unsigned(__cvta_generic_to_shared(tile))));
}

// The product fits in 20 bits. The integer bias makes conversion exact.
__device__ __forceinline__ void dot(int (&d)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(0x4b400000));
}

// 64 output rows by one or two live 8-token tiles. Each 80-byte row
// advances five 16-byte banks, so eight rows of a fragment never collide.
// The scale record is copied through L2 with the codes, never via L1.
template<int Tiles, bool Affine>
__device__ __forceinline__ void step(float (&acc)[4][2][4], const uint8_t* w, const float* scales,
                                     const uint8_t* x, int wr, int token) {
    const int lane = threadIdx.x & 31, g = lane >> 2, pair = (lane & 3) * 2;
    const int lr = lane & 7, half = (lane >> 3) & 1;
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        float dx[Tiles][2], sx[Tiles][2];
#pragma unroll
        for (int n = 0; n < Tiles; ++n) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto* p = reinterpret_cast<const float*>(x + 80 * (token + n * 8 + pair + j) + 64);
                dx[n][j] = p[h];
                if constexpr (Affine) sx[n][j] = p[2 + h] * p[h];
            }
        }
        uint32_t b[4];
        const int r = token + lr + (Tiles == 2 ? 8 * (lane >> 4) : 0);
        fragment(b, x + 80 * r + 16 * half + 32 * h);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t a[4];
            const int base = wr + i * 16;
            fragment(a, w + 80 * (base + lr + 8 * half) + 16 * (lane >> 4) + 32 * h);
            const auto* s = reinterpret_cast<const float2*>(scales + 4 * (base + g) + 2 * h);
            const float2 s0 = s[0], s1 = s[16];
#pragma unroll
            for (int n = 0; n < Tiles; ++n) {
                int d[4];
                dot(d, a, b[2 * n], b[2 * n + 1]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 weight = q < 2 ? s0 : s1;
                    const float factor = weight.x * dx[n][q & 1];
                    float v = fmaf(factor, __int_as_float(d[q]) - 12582912.f, acc[i][n][q]);
                    if constexpr (Affine) v = fmaf(weight.y, sx[n][q & 1], v);
                    acc[i][n][q] = v;
                }
            }
        }
    }
}
#endif
} // namespace tundra::w4a8
