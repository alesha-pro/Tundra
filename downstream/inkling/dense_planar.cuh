// MIT License
// Copyright (c) 2026 alesha-pro
// Planar Q8_0 (fmt 106) dense attention (fused QKV+R+Gate+Sink+dyn, WO+sconv) and unembed CUDA kernels.
// Based on the MIT planar Q8_0 layout & kernels in maya-inkling-mini (262540e4).
#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace strata::ink {

inline constexpr int kFmtQ8_0P = 106;

#include "grouped_prefill.cuh"

inline bool ink_q8p_scalar() {
    static const bool scalar = [] {
        const char* e = std::getenv("TUNDRA_INK_PLANAR_SCALAR");
        return e && e[0] == '1';
    }();
    return scalar;
}

__device__ __forceinline__ uint32_t q8p_h2_sub(uint32_t a, uint32_t b) {
    const __half2 ha = *reinterpret_cast<const __half2*>(&a);
    const __half2 hb = *reinterpret_cast<const __half2*>(&b);
    const __half2 hr = __hsub2(ha, hb);
    return *reinterpret_cast<const uint32_t*>(&hr);
}

__device__ __forceinline__ uint32_t q8p_h2_mul(uint32_t a, uint32_t b) {
    const __half2 ha = *reinterpret_cast<const __half2*>(&a);
    const __half2 hb = *reinterpret_cast<const __half2*>(&b);
    const __half2 hr = __hmul2(ha, hb);
    return *reinterpret_cast<const uint32_t*>(&hr);
}

__device__ __forceinline__ uint32_t q8p_pair(uint32_t w) {
    const uint32_t u = __byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4140);
    return q8p_h2_sub(u, 0x64806480u);
}

__device__ __forceinline__ uint32_t q8p_h2(uint32_t w, uint32_t scale) {
    return q8p_h2_mul(q8p_pair(w), scale);
}

__device__ __forceinline__ float q8p_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ void q8p_mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ float q8p_wsum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float q8p_dot8_f32(uint2 w, float4 xa, float4 xb) {
    float s0 = fmaf((float)(int8_t)(w.x & 0xFFu), xa.x,
               fmaf((float)(int8_t)((w.x >> 8) & 0xFFu), xa.y,
               fmaf((float)(int8_t)((w.x >> 16) & 0xFFu), xa.z,
                    (float)(int8_t)(w.x >> 24) * xa.w)));
    float s1 = fmaf((float)(int8_t)(w.y & 0xFFu), xb.x,
               fmaf((float)(int8_t)((w.y >> 8) & 0xFFu), xb.y,
               fmaf((float)(int8_t)((w.y >> 16) & 0xFFu), xb.z,
                    (float)(int8_t)(w.y >> 24) * xb.w)));
    return s0 + s1;
}

__global__ void __launch_bounds__(256) k_q8p_f32_to_f16_vec4(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n4) {
    const size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    reinterpret_cast<uint2*>(dst)[i] = u;
}

__global__ void __launch_bounds__(256) k_q8p_decode_f16_vec8(
    const int8_t* __restrict__ q,
    const uint16_t* __restrict__ d,
    size_t n8,
    __half* __restrict__ out) {
    const size_t i8 = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i8 >= n8) return;
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(q) + i8);
    const uint32_t dv = __ldg(d + (i8 >> 2));
    const uint32_t s = dv | (dv << 16);
    reinterpret_cast<uint4*>(out)[i8] = make_uint4(
        q8p_h2(w.x,s), q8p_h2(w.x >> 16,s), q8p_h2(w.y,s), q8p_h2(w.y >> 16,s));
}

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32) k_q8p_mv_m1(
    const int8_t* __restrict__ q,
    const uint16_t* __restrict__ d,
    int N, int K,
    const float* __restrict__ x,
    float* __restrict__ y,
    const float* __restrict__ sconv_w,
    float* __restrict__ hslot,
    float* __restrict__ blk_save,
    float softcap) {
    const int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * 2;
    const int row1 = row0 + 1;
    const int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    x += blockIdx.y * K;
    y += blockIdx.y * N;
    const bool has1 = (row1 < N);
    const int nblk = K >> 5;
    const uint16_t* dr0 = d + (size_t)row0 * nblk;
    const uint16_t* dr1 = has1 ? (d + (size_t)row1 * nblk) : dr0;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc0 = 0.0f, acc1 = 0.0f;
    if ((K & 255) == 0) {
        const uint2* q0 = reinterpret_cast<const uint2*>(q + (size_t)row0 * K);
        const uint2* q1 = has1 ? reinterpret_cast<const uint2*>(q + (size_t)row1 * K) : q0;
        for (int it = 0, n_it = K >> 8; it < n_it; ++it) {
            const uint2 w0 = __ldg(q0 + it * 32 + lane);
            const uint2 w1 = __ldg(q1 + it * 32 + lane);
            const float4 xa = __ldg(x4 + (it * 32 + lane) * 2);
            const float4 xb = __ldg(x4 + (it * 32 + lane) * 2 + 1);
            const float d0 = f16_to_f32(__ldg(dr0 + it * 8 + (lane >> 2)));
            const float d1 = f16_to_f32(__ldg(dr1 + it * 8 + (lane >> 2)));
            acc0 = fmaf(d0, q8p_dot8_f32(w0, xa, xb), acc0);
            acc1 = fmaf(d1, q8p_dot8_f32(w1, xa, xb), acc1);
        }
    } else {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + (size_t)row0 * K);
        const uint32_t* q1 = has1 ? reinterpret_cast<const uint32_t*>(q + (size_t)row1 * K) : q0;
        for (int it = 0, n_it = K >> 7; it < n_it; ++it) {
            const uint32_t w0 = __ldg(q0 + it * 32 + lane);
            const uint32_t w1 = __ldg(q1 + it * 32 + lane);
            const float4 xv = __ldg(x4 + it * 32 + lane);
            const float d0 = f16_to_f32(__ldg(dr0 + it * 4 + (lane >> 3)));
            const float d1 = f16_to_f32(__ldg(dr1 + it * 4 + (lane >> 3)));
            acc0 = fmaf(d0, fmaf((float)(int8_t)(w0 & 0xFFu), xv.x, fmaf((float)(int8_t)((w0 >> 8) & 0xFFu), xv.y, fmaf((float)(int8_t)((w0 >> 16) & 0xFFu), xv.z, (float)(int8_t)(w0 >> 24) * xv.w))), acc0);
            acc1 = fmaf(d1, fmaf((float)(int8_t)(w1 & 0xFFu), xv.x, fmaf((float)(int8_t)((w1 >> 8) & 0xFFu), xv.y, fmaf((float)(int8_t)((w1 >> 16) & 0xFFu), xv.z, (float)(int8_t)(w1 >> 24) * xv.w))), acc1);
        }
    }
    acc0 = q8p_wsum(acc0);
    acc1 = q8p_wsum(acc1);
    if (lane == 0) {
        auto emit = [&](int r, float acc) {
            if (sconv_w) {
                const float4 sw = reinterpret_cast<const float4*>(sconv_w)[r];
                const float h0 = hslot[0 * N + r];
                const float h1 = hslot[1 * N + r];
                const float h2 = hslot[2 * N + r];
                const float4 dt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (blk_save) {
                    blk_save[r] = y[r];
                    y[r] = ink_sconv_step(h0, h1, h2, acc, sw, false, dt, 0.44721359549995793f, 0.0f, false);
                } else {
                    y[r] = ink_sconv_step(h0, h1, h2, acc, sw, false, dt, 0.44721359549995793f, y[r], true);
                }
                hslot[0 * N + r] = h1;
                hslot[1 * N + r] = h2;
                hslot[2 * N + r] = acc;
            } else if (softcap > 0.0f) {
                y[r] = softcap * tanhf(acc / softcap);
            } else {
                y[r] = acc;
            }
        };
        emit(row0, acc0);
        if (has1) emit(row1, acc1);
    }
}

#include "dense_window.cuh"
#include "merge_window.cuh"

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32) k_q8p_qkv_m1(
    const int8_t* __restrict__ q,
    const uint16_t* __restrict__ d,
    int n_q8_valid,
    int n_total,
    int K,
    const float* __restrict__ in_q,
    const float* __restrict__ in_k,
    const float* __restrict__ in_v,
    float* __restrict__ out_q,
    float* __restrict__ out_r,
    float* __restrict__ out_gate,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    float* __restrict__ out_sink,
    const uint16_t* __restrict__ w_sink_bf16,
    const uint16_t* __restrict__ w_kd_bf16,
    const uint16_t* __restrict__ w_vd_bf16,
    float* __restrict__ out_kd,
    float* __restrict__ out_vd, Q8pWindow digits = {}, int pack_ctas = 0) {
    if (blockIdx.x < pack_ctas) {
        const int ix = blockIdx.x * (WARPS * 32) + threadIdx.x;
        const int part = ix / 2304;
        const int i = blockIdx.y * 2304 + ix % 2304;
        const float* src = part == 0 ? in_q : part == 1 ? in_k : in_v;
        q8p_pack(digits, (part * gridDim.y * 2304 + i) / 32, src[i]);
        return;
    }
    const int row0 = ((blockIdx.x-pack_ctas) * WARPS + (threadIdx.x >> 5)) * 2;
    const int lane = threadIdx.x & 31;
    if (row0 >= n_total) return;
    in_q += blockIdx.y * K;
    in_k += blockIdx.y * K;
    in_v += blockIdx.y * K;
    out_q += blockIdx.y * 3072;
    out_r += blockIdx.y * 384;
    out_gate += blockIdx.y * 3072;
    out_k += blockIdx.y * 1024;
    out_v += blockIdx.y * 1024;
    out_sink += blockIdx.y * 24;
    if (out_kd) out_kd += blockIdx.y * 32;
    if (out_vd) out_vd += blockIdx.y * 32;

    if (row0 >= n_q8_valid) {
        const int tail = row0 - n_q8_valid;
        const uint16_t* wr0 = nullptr;
        const float* x_ptr = in_q;
        float* y_ptr = out_sink;
        int y_idx = 0;
        const int sink_rows = w_sink_bf16 ? 24 : 0;
        if (tail < sink_rows) {
            wr0 = w_sink_bf16 + (size_t)tail * K;
            x_ptr = in_q; y_ptr = out_sink; y_idx = tail;
        } else if (tail < sink_rows + 32) {
            const int r2 = tail - sink_rows;
            wr0 = w_kd_bf16 + (size_t)r2 * K;
            x_ptr = in_k; y_ptr = out_kd; y_idx = r2;
        } else {
            const int r2 = tail - sink_rows - 32;
            wr0 = w_vd_bf16 + (size_t)r2 * K;
            x_ptr = in_v; y_ptr = out_vd; y_idx = r2;
        }
        const uint2* w0 = reinterpret_cast<const uint2*>(wr0);
        const uint2* w1 = reinterpret_cast<const uint2*>(wr0 + K);
        const float4* x4 = reinterpret_cast<const float4*>(x_ptr);
        float a0 = 0.0f, a1 = 0.0f;
        for (int it = 0, n_it = K >> 7; it < n_it; ++it) {
            const uint2 b0 = __ldg(w0 + it * 32 + lane);
            const uint2 b1 = __ldg(w1 + it * 32 + lane);
            const float4 xv = __ldg(x4 + it * 32 + lane);
            a0 = fmaf(q8p_bf16_to_f32((uint16_t)(b0.x & 0xFFFFu)), xv.x, a0);
            a0 = fmaf(q8p_bf16_to_f32((uint16_t)(b0.x >> 16)),     xv.y, a0);
            a0 = fmaf(q8p_bf16_to_f32((uint16_t)(b0.y & 0xFFFFu)), xv.z, a0);
            a0 = fmaf(q8p_bf16_to_f32((uint16_t)(b0.y >> 16)),     xv.w, a0);
            a1 = fmaf(q8p_bf16_to_f32((uint16_t)(b1.x & 0xFFFFu)), xv.x, a1);
            a1 = fmaf(q8p_bf16_to_f32((uint16_t)(b1.x >> 16)),     xv.y, a1);
            a1 = fmaf(q8p_bf16_to_f32((uint16_t)(b1.y & 0xFFFFu)), xv.z, a1);
            a1 = fmaf(q8p_bf16_to_f32((uint16_t)(b1.y >> 16)),     xv.w, a1);
        }
        a0 = q8p_wsum(a0);
        a1 = q8p_wsum(a1);
        if (lane == 0) { y_ptr[y_idx] = a0; y_ptr[y_idx + 1] = a1; }
        return;
    }

    const float* x_ptr = in_q;
    float* y_ptr = out_q;
    int y_idx = row0;
    if (row0 >= 3072) {
        if (row0 < 3456) {
            y_ptr = out_r; y_idx = row0 - 3072;
        } else if (row0 < 6528) {
            y_ptr = out_gate; y_idx = row0 - 3456;
        } else if (row0 < 7552) {
            x_ptr = in_k; y_ptr = out_k; y_idx = row0 - 6528;
        } else if (row0 < 8576) {
            x_ptr = in_v; y_ptr = out_v; y_idx = row0 - 7552;
        } else {
            y_ptr = out_sink; y_idx = row0 - 8576;
        }
    }
    const int nblk = K >> 5;
    const uint16_t* dr0 = d + (size_t)row0 * nblk;
    const uint16_t* dr1 = dr0 + nblk;
    const float4* x4 = reinterpret_cast<const float4*>(x_ptr);
    float acc0 = 0.0f, acc1 = 0.0f;
    if ((K & 255) == 0) {
        const uint2* q0 = reinterpret_cast<const uint2*>(q + (size_t)row0 * K);
        const uint2* q1 = reinterpret_cast<const uint2*>(q + (size_t)(row0 + 1) * K);
        for (int it = 0, n_it = K >> 8; it < n_it; ++it) {
            const uint2 w0 = __ldg(q0 + it * 32 + lane);
            const uint2 w1 = __ldg(q1 + it * 32 + lane);
            const float4 xa = __ldg(x4 + (it * 32 + lane) * 2);
            const float4 xb = __ldg(x4 + (it * 32 + lane) * 2 + 1);
            const float d0 = f16_to_f32(__ldg(dr0 + it * 8 + (lane >> 2)));
            const float d1 = f16_to_f32(__ldg(dr1 + it * 8 + (lane >> 2)));
            acc0 = fmaf(d0, q8p_dot8_f32(w0, xa, xb), acc0);
            acc1 = fmaf(d1, q8p_dot8_f32(w1, xa, xb), acc1);
        }
    } else {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + (size_t)row0 * K);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + (size_t)(row0 + 1) * K);
        for (int it = 0, n_it = K >> 7; it < n_it; ++it) {
            const uint32_t w0 = __ldg(q0 + it * 32 + lane);
            const uint32_t w1 = __ldg(q1 + it * 32 + lane);
            const float4 xv = __ldg(x4 + it * 32 + lane);
            const float d0 = f16_to_f32(__ldg(dr0 + it * 4 + (lane >> 3)));
            const float d1 = f16_to_f32(__ldg(dr1 + it * 4 + (lane >> 3)));
            acc0 = fmaf(d0, fmaf((float)(int8_t)(w0 & 0xFFu), xv.x, fmaf((float)(int8_t)((w0 >> 8) & 0xFFu), xv.y, fmaf((float)(int8_t)((w0 >> 16) & 0xFFu), xv.z, (float)(int8_t)(w0 >> 24) * xv.w))), acc0);
            acc1 = fmaf(d1, fmaf((float)(int8_t)(w1 & 0xFFu), xv.x, fmaf((float)(int8_t)((w1 >> 8) & 0xFFu), xv.y, fmaf((float)(int8_t)((w1 >> 16) & 0xFFu), xv.z, (float)(int8_t)(w1 >> 24) * xv.w))), acc1);
        }
    }
    acc0 = q8p_wsum(acc0);
    acc1 = q8p_wsum(acc1);
    if (lane == 0) { y_ptr[y_idx] = acc0; y_ptr[y_idx + 1] = acc1; }
}

template <int Splits>
__global__ void __launch_bounds__(Splits * 32) k_q8p_mma_tile(
    const int8_t* __restrict__ q,
    const uint16_t* __restrict__ scales,
    int N, int K,
    const __half* __restrict__ x,
    int T,
    float* __restrict__ out,
    int ldy) {
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row = 16 * blockIdx.x + g;
    const int token = 8 * blockIdx.y + g;
    const int row0 = min(row, N - 1), row1 = min(row + 8, N - 1);
    const int blocks = K >> 5;
    float acc[4] = {};
    struct QStep {
        uint2 a0, a1;
        uint32_t s0, s1;
        uint4 v;
    };
    const int tok_c = min(token, T - 1);
    auto ld = [&](int i) {
        const int col = i * 32 + t * 8;
        QStep r;
        r.a0 = __ldg(reinterpret_cast<const uint2*>(q + (size_t)row0 * K + col));
        r.a1 = __ldg(reinterpret_cast<const uint2*>(q + (size_t)row1 * K + col));
        r.s0 = __ldg(scales + (size_t)row0 * blocks + i);
        r.s1 = __ldg(scales + (size_t)row1 * blocks + i);
        r.v = *reinterpret_cast<const uint4*>(x + (size_t)tok_c * K + col);
        return r;
    };
    auto mma = [&](const QStep& r) {
        const uint32_t s0 = r.s0 | (r.s0 << 16), s1 = r.s1 | (r.s1 << 16);
        uint32_t a[4] = {q8p_h2(r.a0.x, s0), q8p_h2(r.a1.x, s1), q8p_h2(r.a0.x >> 16, s0), q8p_h2(r.a1.x >> 16, s1)};
        q8p_mma16816(acc, a, r.v.x, r.v.y);
        a[0] = q8p_h2(r.a0.y, s0); a[1] = q8p_h2(r.a1.y, s1);
        a[2] = q8p_h2(r.a0.y >> 16, s0); a[3] = q8p_h2(r.a1.y >> 16, s1);
        q8p_mma16816(acc, a, r.v.z, r.v.w);
    };
    if (split < blocks) {
        QStep cur = ld(split);
        for (int i = split + Splits; i < blocks; i += Splits) {
            const QStep nxt = ld(i);
            mma(cur);
            cur = nxt;
        }
        mma(cur);
    }

    __shared__ float sm[Splits][128];
    const int tc = 8 * blockIdx.y + 2 * t;
    const int r_base = 16 * blockIdx.x;
    if (Splits == 1) {
        if (row < N) {
            if (tc < T)     out[(size_t)tc * ldy + row] = acc[0];
            if (tc + 1 < T) out[(size_t)(tc + 1) * ldy + row] = acc[1];
        }
        if (row + 8 < N) {
            if (tc < T)     out[(size_t)tc * ldy + row + 8] = acc[2];
            if (tc + 1 < T) out[(size_t)(tc + 1) * ldy + row + 8] = acc[3];
        }
        return;
    }
    sm[split][g * 8 + 2 * t + 0] = acc[0];
    sm[split][g * 8 + 2 * t + 1] = acc[1];
    sm[split][(g + 8) * 8 + 2 * t + 0] = acc[2];
    sm[split][(g + 8) * 8 + 2 * t + 1] = acc[3];
    __syncthreads();
    const int tid = threadIdx.x;
    if (tid < 128) {
        const int lr = tid >> 3, lt = tid & 7;
        const int gr = r_base + lr, gt = 8 * blockIdx.y + lt;
        if (gr < N && gt < T) {
            float sum = sm[0][tid];
#pragma unroll
            for (int s = 1; s < Splits; ++s) sum += sm[s][tid];
            out[(size_t)gt * ldy + gr] = sum;
        }
    }
}

template <int Splits>
__global__ void __launch_bounds__(Splits * 32) k_q8p_qkv_mma_tile(
    const int8_t* __restrict__ q,
    const uint16_t* __restrict__ scales,
    int N_pad, int K,
    const __half* __restrict__ x_q,
    const __half* __restrict__ x_k,
    const __half* __restrict__ x_v,
    int T,
    float* __restrict__ out_q,
    float* __restrict__ out_r,
    float* __restrict__ out_gate,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    float* __restrict__ out_sink) {
    const int r_base = 16 * blockIdx.x;
    const __half* x = x_q;
    float* out = out_q;
    int seg_off = 0, seg_n = 3072;
    if (r_base >= 3072) {
        if (r_base < 3456) {
            out = out_r; seg_off = 3072; seg_n = 384;
        } else if (r_base < 6528) {
            out = out_gate; seg_off = 3456; seg_n = 3072;
        } else if (r_base < 7552) {
            x = x_k; out = out_k; seg_off = 6528; seg_n = 1024;
        } else if (r_base < 8576) {
            x = x_v; out = out_v; seg_off = 7552; seg_n = 1024;
        } else {
            out = out_sink; seg_off = 8576; seg_n = 24;
        }
    }
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = min(r_base + g, N_pad - 1), row1 = min(r_base + g + 8, N_pad - 1);
    const int tok_c = min(8 * blockIdx.y + g, T - 1);
    const int blocks = K >> 5;
    float acc[4] = {};
    struct QStep {
        uint2 a0, a1;
        uint32_t s0, s1;
        uint4 v;
    };
    auto ld = [&](int i) {
        const int col = i * 32 + t * 8;
        QStep r;
        r.a0 = __ldg(reinterpret_cast<const uint2*>(q + (size_t)row0 * K + col));
        r.a1 = __ldg(reinterpret_cast<const uint2*>(q + (size_t)row1 * K + col));
        r.s0 = __ldg(scales + (size_t)row0 * blocks + i);
        r.s1 = __ldg(scales + (size_t)row1 * blocks + i);
        r.v = *reinterpret_cast<const uint4*>(x + (size_t)tok_c * K + col);
        return r;
    };
    auto mma = [&](const QStep& r) {
        const uint32_t s0 = r.s0 | (r.s0 << 16), s1 = r.s1 | (r.s1 << 16);
        uint32_t a[4] = {q8p_h2(r.a0.x, s0), q8p_h2(r.a1.x, s1), q8p_h2(r.a0.x >> 16, s0), q8p_h2(r.a1.x >> 16, s1)};
        q8p_mma16816(acc, a, r.v.x, r.v.y);
        a[0] = q8p_h2(r.a0.y, s0); a[1] = q8p_h2(r.a1.y, s1);
        a[2] = q8p_h2(r.a0.y >> 16, s0); a[3] = q8p_h2(r.a1.y >> 16, s1);
        q8p_mma16816(acc, a, r.v.z, r.v.w);
    };
    if (split < blocks) {
        QStep cur = ld(split);
        for (int i = split + Splits; i < blocks; i += Splits) {
            const QStep nxt = ld(i);
            mma(cur);
            cur = nxt;
        }
        mma(cur);
    }

    __shared__ float sm[Splits][128];
    sm[split][g * 8 + 2 * t + 0] = acc[0];
    sm[split][g * 8 + 2 * t + 1] = acc[1];
    sm[split][(g + 8) * 8 + 2 * t + 0] = acc[2];
    sm[split][(g + 8) * 8 + 2 * t + 1] = acc[3];
    __syncthreads();
    const int tid = threadIdx.x;
    if (tid < 128) {
        const int lr = tid >> 3, lt = tid & 7;
        const int out_r_idx = (r_base - seg_off) + lr;
        const int gt = 8 * blockIdx.y + lt;
        if (out_r_idx < seg_n && gt < T) {
            float sum = sm[0][tid];
#pragma unroll
            for (int s = 1; s < Splits; ++s) sum += sm[s][tid];
            out[(size_t)gt * seg_n + out_r_idx] = sum;
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(256) k_q8p_argmax_p1(
    const int8_t* __restrict__ q,
    const uint16_t* __restrict__ d,
    int V, int K,
    const float* __restrict__ x,
    int M,
    float* __restrict__ blk_val,
    int32_t* __restrict__ blk_idx) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = blockIdx.x * 8 + warp;
    const int stride = gridDim.x * 8;
    float best_v[MAX_M];
    int32_t best_i[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { best_v[m] = -1e30f; best_i[m] = 0; }

    const int nblk = K >> 5;
    const int n_it8 = K >> 8;
    for (int row = wid; row < V; row += stride) {
        const uint2* q2 = reinterpret_cast<const uint2*>(q + (size_t)row * K);
        const uint16_t* dr = d + (size_t)row * nblk;
        float acc[MAX_M] = {};
        for (int it = 0; it < n_it8; ++it) {
            const uint2 w = __ldg(q2 + it * 32 + lane);
            const float dv = f16_to_f32(__ldg(dr + it * 8 + (lane >> 2)));
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)m * K);
                    const float4 xa = __ldg(x4 + (it * 32 + lane) * 2);
                    const float4 xb = __ldg(x4 + (it * 32 + lane) * 2 + 1);
                    acc[m] = fmaf(dv, q8p_dot8_f32(w, xa, xb), acc[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float s = q8p_wsum(acc[m]);
                if (lane == 0 && s > best_v[m]) {
                    best_v[m] = s;
                    best_i[m] = row;
                }
            }
        }
    }

    __shared__ float sv[MAX_M][8];
    __shared__ int32_t si[MAX_M][8];
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            sv[m][warp] = best_v[m];
            si[m][warp] = best_i[m];
        }
    }
    __syncthreads();
    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        float bv = sv[m][0];
        int32_t bi = si[m][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[m][w] > bv || (sv[m][w] == bv && si[m][w] < bi)) {
                bv = sv[m][w];
                bi = si[m][w];
            }
        }
        blk_val[(size_t)m * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)m * gridDim.x + blockIdx.x] = bi;
    }
}

__global__ void __launch_bounds__(256) k_q8p_argmax_p2(
    const float* __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    int n_blk,
    int32_t* __restrict__ out_ids) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    float bv = -1e30f;
    int32_t bi = 0;
    for (int i = tid; i < n_blk; i += 256) {
        const float v = blk_val[(size_t)m * n_blk + i];
        const int32_t idx = blk_idx[(size_t)m * n_blk + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[m] = si[0];
}

__global__ void __launch_bounds__(256) k_q8p_build_unembed_screen(
    const int8_t* __restrict__ q,
    const uint16_t* __restrict__ d,
    int V, int K,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_sc) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= V) return;
    const int nblk = K >> 5;
    const int8_t* qr = q + (size_t)row * K;
    const uint16_t* dr = d + (size_t)row * nblk;
    float amax = 0.0f;
    for (int i = lane; i < K; i += 32) {
        const float v = fabsf(f16_to_f32(dr[i >> 5]) * (float)qr[i]);
        if (v > amax) amax = v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    if (lane == 0) out_sc[row] = sc;
    int8_t* dst = out_q8 + (size_t)row * K;
    for (int i = lane; i < K; i += 32) {
        const float v = f16_to_f32(dr[i >> 5]) * (float)qr[i];
        int qi = __float2int_rn(v * inv);
        qi = max(-127, min(127, qi));
        dst[i] = (int8_t)qi;
    }
}

inline void ink_q8p_build_screen_host(
    const uint8_t* w_base, int V, int V_pad_src, int K,
    int8_t*& out_q8, float*& out_sc, float*& out_eps, int& out_V, int& out_V_pad, bool& out_borrowed, bool& out_ready) {
    const int V_pad = (V + 3) & ~3;
    cudaMalloc(&out_q8, (size_t)V_pad * K);
    cudaMalloc(&out_sc, (size_t)V_pad * sizeof(float));
    cudaMemset(out_q8, 0, (size_t)V_pad * K);
    cudaMemset(out_sc, 0, (size_t)V_pad * sizeof(float));
    const int8_t* q = reinterpret_cast<const int8_t*>(w_base);
    const uint16_t* d = reinterpret_cast<const uint16_t*>(w_base + (size_t)V_pad_src * K);
    k_q8p_build_unembed_screen<<<(V + 7) / 8, 256>>>(q, d, V, K, out_q8, out_sc);
    cudaDeviceSynchronize();
    out_eps = nullptr;
    out_V = V;
    out_V_pad = V_pad;
    out_borrowed = false;
    out_ready = true;
}

inline bool ink_q8p_gemm_f16_tn_ldc(
    void* cb_v, cudaStream_t st, int N, int M, int K,
    const __half* A, const __half* B, float* C, int ldc) {
    cublasHandle_t cb = reinterpret_cast<cublasHandle_t>(cb_v);
    const float alpha = 1.0f, beta = 0.0f;
    return cublasGemmEx(
        cb, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        A, CUDA_R_16F, K,
        B, CUDA_R_16F, K,
        &beta, C, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
}

inline void ink_q8p_linear(
    cublasHandle_t cublas, cudaStream_t st,
    const uint8_t* W, int N_pad, int N_out, int K,
    const float* X, float* Y, int M,
    __half* w_scr, size_t w_scr_elems, __half* x_scr,
    bool exact_verify = false) {
    const int8_t* q = reinterpret_cast<const int8_t*>(W);
    const uint16_t* d = reinterpret_cast<const uint16_t*>(W + (size_t)N_pad * K);
    if (M <= 8 && ink_q8p_scalar()) {
        k_q8p_mv_m1<4><<<dim3((N_out + 7) / 8, M), 128, 0, st>>>(q, d, N_out, K, X, Y, nullptr, nullptr, nullptr, 0.0f);
        return;
    }
    if (K == 3072 && N_out == 2304 && (M <= 8 || (exact_verify && M <= 64))) {
        if (M <= 8) {
            if (q8p_window<3072>(st, q, d, N_out, M, w_scr, w_scr_elems,
                    X, nullptr, nullptr, true, {Y, nullptr, nullptr, nullptr, nullptr, nullptr})) return;
        } else {
            bool all_ok = true;
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = std::min(8, M - m0);
                if (!q8p_window<3072>(st, q, d, N_out, mc, w_scr, w_scr_elems,
                        X + (size_t)m0 * K, nullptr, nullptr, true,
                        {Y + (size_t)m0 * N_out, nullptr, nullptr, nullptr, nullptr, nullptr})) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) return;
        }
    }
    const size_t x4 = ((size_t)M * K) >> 2;
    k_q8p_f32_to_f16_vec4<<<(unsigned)((x4 + 255u) / 256u), 256, 0, st>>>(X, x_scr, x4);
    if (M <= 16 || exact_verify) {
        k_q8p_mma_tile<8><<<dim3((N_out + 15) / 16, (M + 7) / 8), 256, 0, st>>>(
            q, d, N_out, K, x_scr, M, Y, N_out);
        return;
    }
    const int l2_cap = std::max(16, (int)((2359296u) / (size_t)K));
    const int chunk = std::min(l2_cap, std::max(16, (int)(w_scr_elems / (size_t)K)));
    const float alpha = 1.0f, beta = 0.0f;
    for (int r0 = 0; r0 < N_out; r0 += chunk) {
        const int rc = std::min(chunk, N_out - r0);
        const size_t n8 = ((size_t)rc * K) >> 3;
        k_q8p_decode_f16_vec8<<<(unsigned)((n8 + 255u) / 256u), 256, 0, st>>>(
            q + (size_t)r0 * K, d + (size_t)r0 * (K >> 5), n8, w_scr);
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            rc, M, K, &alpha,
            w_scr, CUDA_R_16F, K,
            x_scr, CUDA_R_16F, K,
            &beta, Y + r0, CUDA_R_32F, N_out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

inline void ink_q8p_unembed_m1(
    cudaStream_t st,
    const uint8_t* W, int N_pad, int V, int K,
    const float* X, float* d_logits, float softcap) {
    const int8_t* q = reinterpret_cast<const int8_t*>(W);
    const uint16_t* d = reinterpret_cast<const uint16_t*>(W + (size_t)N_pad * K);
    k_q8p_mv_m1<4><<<(V + 7) / 8, 128, 0, st>>>(q, d, V, K, X, d_logits, nullptr, nullptr, nullptr, softcap);
}

struct Q8pSconv {
    const float* w;
    float* h;
    float* save;
    __device__ __forceinline__ void operator()(float* y, int r, float acc) const {
        const float4 sw = reinterpret_cast<const float4*>(w)[r];
        const float a = h[r], b = h[2304+r], c = h[4608+r];
        const float old = y[r];
        if (save) save[r] = old;
        y[r] = ink_sconv_step(a,b,c,acc,sw,false,make_float4(0,0,0,0),
                              0.44721359549995793f,save ? 0.f : old,!save);
        h[r]=b; h[2304+r]=c; h[4608+r]=acc;
    }
};
inline bool ink_q8p_wo_sconv_m1(
    cudaStream_t st,
    const uint8_t* W, int N, int K,
    const float* X, float* d_cur,
    const float* sconv_w, float* hslot, float* blk_save, void* packed) {
    const int8_t* q = reinterpret_cast<const int8_t*>(W);
    const uint16_t* d = reinterpret_cast<const uint16_t*>(W + (size_t)N * K);
    if (packed && N==2304 && K==3072) {
        const Q8pWindow x = q8p_wo_input(packed);
        const Q8pSconv op{sconv_w,hslot,blk_save};
        if (q8p_digits_mode()==2)
            k_q8p_digit_tile<3072,Q8pSconv><<<N/16,256,0,st>>>(q,d,x,{d_cur},1,true,N,op);
        else
            k_q8p_window<3072,1,Q8pSconv><<<N/4,128,0,st>>>(q,d,x,{d_cur},1,true,N,op);
        return true;
    }
    if (!ink_q8p_scalar()) return false;
    k_q8p_mv_m1<4><<<(N + 7) / 8, 128, 0, st>>>(q, d, N, K, X, d_cur, sconv_w, hslot, blk_save, 0.0f);
    return true;
}

// Returns bitmask: bit 0 = sink done, bit 1 = k/v dyn sconv projections done.
inline int ink_q8p_qkv(
    cublasHandle_t cublas, cudaStream_t st,
    const uint8_t* W, int N_pad, int K,
    const float* in_q, const float* in_k, const float* in_v, bool share_qkv,
    float* out_q, float* out_r, float* out_gate,
    float* out_k, float* out_v, float* out_sink,
    const uint16_t* w_sink_bf16,
    const uint16_t* w_kd_bf16,
    const uint16_t* w_vd_bf16,
    float* out_kd,
    float* out_vd,
    int M, __half* w_scr, size_t w_scr_elems, __half* x_scr,
    bool exact_verify = false) {
    const bool has_q8_sink = (N_pad > 8576);
    const int n_q8_valid = has_q8_sink ? 8600 : 8576;
    const int8_t* q = reinterpret_cast<const int8_t*>(W);
    const uint16_t* d = reinterpret_cast<const uint16_t*>(W + (size_t)N_pad * K);

    if (M <= 8 && ink_q8p_scalar()) {
        const uint16_t* sb = has_q8_sink ? nullptr : w_sink_bf16;
        const bool do_dyn = (w_kd_bf16 != nullptr && w_vd_bf16 != nullptr);
        const int n_total = n_q8_valid + (sb ? 24 : 0) + (do_dyn ? 64 : 0);
        k_q8p_qkv_m1<4><<<dim3((n_total + 7) / 8, M), 128, 0, st>>>(
            q, d, n_q8_valid, n_total, K, in_q, in_k, in_v,
            out_q, out_r, out_gate, out_k, out_v, out_sink,
            sb, do_dyn ? w_kd_bf16 : nullptr, do_dyn ? w_vd_bf16 : nullptr, out_kd, out_vd);
        return ((has_q8_sink || sb != nullptr) ? 1 : 0) | (do_dyn ? 2 : 0);
    }

    // The default BF16 GEMV switches to a reduced-precision GEMM at
    // width eight. Keep sink and dynamic taps on a single row reduction, and
    // tile M in [9..32] into exact <=8-row q8p_window chunks ONLY in explicit verify mode.
    int done = has_q8_sink ? 1 : 0;
    if (M <= 8 || (exact_verify && M <= 64 && K == 2304)) {
        const int tail = (w_sink_bf16 ? 24 : 0) + (w_kd_bf16 ? 64 : 0);
        bool all_ok = true;
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = std::min(8, M - m0);
            const float* iq = in_q + (size_t)m0 * K;
            const float* ik = share_qkv ? iq : (in_k + (size_t)m0 * K);
            const float* iv = share_qkv ? iq : (in_v + (size_t)m0 * K);
            float* oq = out_q + (size_t)m0 * 3072;
            float* oR = out_r + (size_t)m0 * 384;
            float* og = out_gate + (size_t)m0 * 3072;
            float* ok = out_k + (size_t)m0 * 1024;
            float* ov = out_v + (size_t)m0 * 1024;
            float* os = out_sink ? (out_sink + (size_t)m0 * 24) : nullptr;
            float* okd = out_kd ? (out_kd + (size_t)m0 * 32) : nullptr;
            float* ovd = out_vd ? (out_vd + (size_t)m0 * 32) : nullptr;
            const int plane_rows = (share_qkv ? 1 : 3) * mc;
            const bool pack = K == 2304 && w_scr && q8p_digits_mode() &&
                              w_scr_elems >= size_t(plane_rows)*72*34;
            const int extra = pack ? (share_qkv ? 18 : 54) : 0;
            Q8pWindow x{};
            if (pack) x = {reinterpret_cast<uint4*>(w_scr),reinterpret_cast<float*>(w_scr+plane_rows*K)};
            if (tail || pack) k_q8p_qkv_m1<4><<<dim3(tail / 8 + extra, mc), 128, 0, st>>>(
                q, d, 0, tail, K, iq, ik, iv,
                oq, oR, og, ok, ov, os,
                w_sink_bf16, w_kd_bf16, w_vd_bf16, okd, ovd, x, extra);
            done = 1 | (w_kd_bf16 ? 2 : 0);
            if (!(K == 2304 && q8p_window<2304>(st, q, d, n_q8_valid, mc, w_scr, w_scr_elems,
                    iq, ik, iv, share_qkv, {oq, oR, og, ok, ov, os}, pack))) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) return done;
    }

    const size_t x_rows = (size_t)M * (size_t)K;
    const unsigned x_gr = (unsigned)(((x_rows >> 2) + 255u) / 256u);
    if (M <= 16) {
        __half* x16_q = x_scr;
        __half* x16_k = share_qkv ? x16_q : (x_scr + x_rows);
        __half* x16_v = share_qkv ? x16_q : (x_scr + 2 * x_rows);
        k_q8p_f32_to_f16_vec4<<<x_gr, 256, 0, st>>>(in_q, x16_q, x_rows >> 2);
        if (!share_qkv) {
            k_q8p_f32_to_f16_vec4<<<x_gr, 256, 0, st>>>(in_k, x16_k, x_rows >> 2);
            k_q8p_f32_to_f16_vec4<<<x_gr, 256, 0, st>>>(in_v, x16_v, x_rows >> 2);
        }
        k_q8p_qkv_mma_tile<8><<<dim3(N_pad / 16, (M + 7) / 8), 256, 0, st>>>(
            q, d, N_pad, K, x16_q, x16_k, x16_v, M,
            out_q, out_r, out_gate, out_k, out_v, out_sink);
        return done;
    }

    const float alpha = 1.0f, beta = 0.0f;
    const int max_tile = std::min(1024, std::max(16, (int)(w_scr_elems / (size_t)K)));
    auto do_sl = [&](int r_base, int nr, const __half* xb, float* yb) {
        for (int off = 0; off < nr; off += max_tile) {
            const int rc = std::min(max_tile, nr - off);
            const size_t sn8 = ((size_t)rc * K) >> 3;
            k_q8p_decode_f16_vec8<<<(unsigned)((sn8 + 255u) / 256u), 256, 0, st>>>(
                q + (size_t)(r_base + off) * K, d + (size_t)(r_base + off) * (K >> 5), sn8, w_scr);
            cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                rc, M, K, &alpha,
                w_scr, CUDA_R_16F, K,
                xb, CUDA_R_16F, K,
                &beta, yb + off, CUDA_R_32F, nr,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    };
    k_q8p_f32_to_f16_vec4<<<x_gr, 256, 0, st>>>(in_q, x_scr, x_rows >> 2);
    do_sl(0,    3072, x_scr, out_q);
    do_sl(3072,  384, x_scr, out_r);
    do_sl(3456, 3072, x_scr, out_gate);
    if (has_q8_sink) do_sl(8576, 24, x_scr, out_sink);
    if (!share_qkv) k_q8p_f32_to_f16_vec4<<<x_gr, 256, 0, st>>>(in_k, x_scr, x_rows >> 2);
    do_sl(6528, 1024, x_scr, out_k);
    if (!share_qkv) k_q8p_f32_to_f16_vec4<<<x_gr, 256, 0, st>>>(in_v, x_scr, x_rows >> 2);
    do_sl(7552, 1024, x_scr, out_v);
    return has_q8_sink ? 1 : 0;
}

inline bool ink_q8p_argmax(
    cudaStream_t st,
    const uint8_t* W, int V_pad, int V, int K,
    const float* d_h, int M,
    float* d_scratch,
    int32_t* d_argmax,
    int32_t* h_out_ids) {
    if (M < 1 || M > 8 || (K & 255) != 0) return false;
    const int8_t* q = reinterpret_cast<const int8_t*>(W);
    const uint16_t* d = reinterpret_cast<const uint16_t*>(W + (size_t)V_pad * K);
    constexpr int n_blk = 256;
    float* blk_val = d_scratch;
    int32_t* blk_idx = reinterpret_cast<int32_t*>(d_scratch + (size_t)M * n_blk);
    if (M == 1)      k_q8p_argmax_p1<1><<<n_blk, 256, 0, st>>>(q, d, V, K, d_h, M, blk_val, blk_idx);
    else if (M <= 4) k_q8p_argmax_p1<4><<<n_blk, 256, 0, st>>>(q, d, V, K, d_h, M, blk_val, blk_idx);
    else             k_q8p_argmax_p1<8><<<n_blk, 256, 0, st>>>(q, d, V, K, d_h, M, blk_val, blk_idx);
    k_q8p_argmax_p2<<<M, 256, 0, st>>>(blk_val, blk_idx, n_blk, d_argmax);
    cudaMemcpyAsync(h_out_ids, d_argmax, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return true;
}

}  // namespace strata::ink
