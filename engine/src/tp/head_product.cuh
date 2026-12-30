// SPDX-License-Identifier: MIT
#pragma once
#include "head_rows.cuh"
#include "strata/tp/lowbit.hpp"

namespace strata::tp {
namespace {
namespace low = strata::quant::lowbit;

template<int T, int NC>
__global__ void product(const char* weights, const char* x, float* out, int width, int vocab,
                        size_t pitch, size_t stride, int count) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= vocab) return;
    const int lane = threadIdx.x % 32;
    const int first = blockIdx.y * NC;
    const int n = min(NC, count - first);
    x += first * pitch;
    const char* w[1] = {weights + row * stride};
    float acc[1][NC] = {};
    if constexpr (T == 8 || T == 12 || T == 14) {
        rows::row_dot<T, NC, 1>(w, width, (pitch - width) / 2, x, pitch, n, lane, acc);
    } else {
        // Each group of eight lanes covers one 32-value activation block.
        const int i = lane % 8;
        for (int sb = 0; sb < width/256; ++sb) {
            const auto* p = reinterpret_cast<const uint8_t*>(w[0]) + sb * low::bytes(T);
            const float d = T == 41 ? 0.f : rows::h2f(low::d<T>(p)) * low::unit<T>();
            const float dmin = T == 10 ? rows::h2f(low::u16(p + 82)) : 0.f;
#pragma unroll
            for (int g = lane/8; g < 8; g += 4) {
                const int b = 8*sb + g;
                const int q = int(low::word<T>(p, g, i));
                const float dg = T == 41 ? rows::h2f(low::q1_d(p, g)) : d;
#pragma unroll
                for (int j = 0; j < NC; ++j) if (j < n) {
                    const auto* a = x + j * pitch;
                    const auto* scales = reinterpret_cast<const float*>(a + width);
                    const int h = rows::ld_i32(a + 32*b + 4*i);
                    const int dot = rows::dp4a_s8(q, h, 0);
                    const int scaled = dot * low::scale<T>(p, g, i/4);
                    acc[0][j] = __fmaf_rn(float(scaled), __fmul_rn(dg, scales[b]), acc[0][j]);
                    if constexpr (T == 10) {
                        const int qsum = rows::dp4a_s8(0x01010101, h, 0);
                        acc[0][j] = __fmaf_rn(float(-qsum * low::q2_min(p, g, i/4)),
                                              __fmul_rn(dmin, scales[b]), acc[0][j]);
                    }
                    if constexpr (T == 13) if (!i) {
                        const float bias = -rows::h2f(low::u16(p+2)) * low::q5_min(p,g);
                        acc[0][j] = __fmaf_rn(bias, scales[width/32+b], acc[0][j]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) if (j < n) {
        const float sum = rows::butterfly1(acc[0][j]);
        if (!lane) out[(first+j)*vocab+row] = sum;
    }
}

// Four consecutive rows share each vector activation load. Reuse the
// original warp lane assignment and the ordered eight-element FMA chains.
template<int T, int NC>
__global__ void product_fp(const uint4* w, const float4* x, float* logits,
                           int width, int vocab, int count) {
    const int row = blockIdx.x * 16 + (threadIdx.x / 32) * 4;
    const int lane = threadIdx.x % 32;
    const int first = blockIdx.y * NC;
    const int n = min(NC, count-first);
    if (row >= vocab) return;
    float sums[4][NC] = {};
    for (int i=lane; i<width/8; i+=32) {
        uint4 bits[4];
#pragma unroll
        for (int r=0; r<4; ++r)
            bits[r] = __ldg(w + size_t(min(row+r,vocab-1)) * (width/8) + i);
#pragma unroll
        for (int j=0; j<NC; ++j) {
            const auto* v = x + size_t(first+min(j,n-1)) * (width/4) + 2*i;
            const float4 a = __ldg(v), b = __ldg(v+1);
            const float y[8] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
#pragma unroll
            for (int r=0; r<4; ++r) {
                const unsigned words[4] = {bits[r].x,bits[r].y,bits[r].z,bits[r].w};
#pragma unroll
                for (int k=0; k<8; ++k) {
                    const unsigned short u = words[k/2] >> (16*(k%2));
                    const float f = T==30 ? __uint_as_float(unsigned(u)<<16) : rows::h2f(u);
                    sums[r][j] = __fmaf_rn(f,y[k],sums[r][j]);
                }
            }
        }
    }
#pragma unroll
    for (int j=0; j<NC; ++j) if (j<n) {
#pragma unroll
        for (int r=0; r<4; ++r) if (row+r<vocab) {
            const float f = rows::butterfly1(sums[r][j]);
            if (!lane) logits[(first+j)*vocab+row+r] = f;
        }
    }
}

template<int T>
void project_head(const void* weights, const void* x, float* out,
                  int width, int vocab, int n, cudaStream_t stream) {
    const auto pitch = head_input_bytes(T, width);
    const auto stride = row_bytes(T, width);
    const auto* w = static_cast<const char*>(weights);
    const auto* a = static_cast<const char*>(x);
    if constexpr (T==30 || T==1) {
        const auto* data = static_cast<const uint4*>(weights);
        const auto* act = static_cast<const float4*>(x);
        const int grid = (vocab+15)/16;
        if (n==1) product_fp<T,1><<<grid,128,0,stream>>>(data,act,out,width,vocab,n);
        else if (n<=4) product_fp<T,4><<<grid,128,0,stream>>>(data,act,out,width,vocab,n);
        else product_fp<T,8><<<dim3(grid,(n+7)/8),128,0,stream>>>(data,act,out,width,vocab,n);
    } else if (n == 1)
        product<T,1><<<(vocab+3)/4,128,0,stream>>>(w,a,out,width,vocab,pitch,stride,n);
    else
        product<T,8><<<dim3((vocab+3)/4,(n+7)/8),128,0,stream>>>(w,a,out,width,vocab,pitch,stride,n);
}
using Product = void (*)(const void*, const void*, float*, int, int, int, cudaStream_t);
Product lookup(int type) {
#define STRATA_HEAD(T) case T: return project_head<T>
    switch (type) {
        STRATA_HEAD(1); STRATA_HEAD(8); STRATA_HEAD(10); STRATA_HEAD(11); STRATA_HEAD(12);
        STRATA_HEAD(13); STRATA_HEAD(14); STRATA_HEAD(16); STRATA_HEAD(17);
        STRATA_HEAD(18); STRATA_HEAD(21); STRATA_HEAD(22); STRATA_HEAD(23);
        STRATA_HEAD(30); STRATA_HEAD(41);
        default: return nullptr;
    }
#undef STRATA_HEAD
}
}  // namespace

bool head_supported(int type) { return lookup(type) != nullptr; }
void head_product(int type, const void* weights, const void* input, float* logits,
                  int width, int vocab, int n, void* stream) {
    const auto fn = lookup(type);
    if (!fn || !weights || !input || !logits || width <= 0 || width % 256 || vocab <= 0 || n <= 0)
        throw std::invalid_argument("invalid vocabulary projection");
    fn(weights,input,logits,width,vocab,n,static_cast<cudaStream_t>(stream));
}
}  // namespace strata::tp
