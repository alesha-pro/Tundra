// SPDX-License-Identifier: MIT
// Opt-in INT8 group-128 quantization and SM86 kernels (DP4A decode GEMV + m16n8k32 IMMA prefill GEMM)
// for the 32 recurrent GDP layers of Mistral 5 Nano.
// Ideas adapted from QEngine (commit f5d940ad, MIT License, Copyright (c) 2026 Krzysztof Jagus).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::nemochonk::sm86::gdp_i8 {

// Decode FP8 E4M3FN byte to FP32 (bit-exact IEEE E4M3FN without NaN propagation).
__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b) {
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 15u;
    uint32_t m = b & 7u;
    float v = 0.0f;
    if (e == 0u) {
        v = static_cast<float>(m) * (1.0f / 512.0f);
    } else if (e == 15u && m == 7u) {
        v = 0.0f;
    } else {
        uint32_t bits = ((e + 120u) << 23) | (m << 20);
        v = __uint_as_float(bits);
    }
    return s ? -v : v;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return (e == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ int4 ldcs_int4(const void* p) {
    int4 v;
    asm volatile("ld.global.cs.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async_cg_16(void* dst_smem, const void* src_gmem, int bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    unsigned sh = static_cast<unsigned>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(sh), "l"(src_gmem), "r"(bytes) : "memory");
#else
    (void)dst_smem; (void)src_gmem; (void)bytes;
#endif
}

// ============================================================================
// Load-time weight quantization to INT8 group-128
// Layout:
//   q:     [N, K]     signed int8_t in [-127, 127]
//   scale: [K/128, N] float (group-major for coalesced IMMA loads and cached GEMV loads)
// ============================================================================
static __global__ void k_quant_bf16_to_i8_g128(const __nv_bfloat16* __restrict__ src,
                                        int8_t* __restrict__ dst_q,
                                        float* __restrict__ dst_s,
                                        int N, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int g = blockIdx.y;
    if (row >= N) return;

    const size_t base = static_cast<size_t>(row) * K + static_cast<size_t>(g) * 128;
    uint2 u = reinterpret_cast<const uint2*>(src + base)[lane];
    float v[4];
    v[0] = __uint_as_float(u.x << 16);
    v[1] = __uint_as_float(u.x & 0xFFFF0000u);
    v[2] = __uint_as_float(u.y << 16);
    v[3] = __uint_as_float(u.y & 0xFFFF0000u);

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float sc = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
    reinterpret_cast<char4*>(dst_q + base)[lane] = make_char4(
        static_cast<signed char>(q0), static_cast<signed char>(q1),
        static_cast<signed char>(q2), static_cast<signed char>(q3));
    if (lane == 0) {
        dst_s[static_cast<size_t>(g) * N + row] = sc;
    }
}

static __global__ void k_quant_fp8_to_i8_g128(const uint8_t* __restrict__ src_fp8,
                                       const uint8_t* __restrict__ src_e8m0,
                                       int8_t* __restrict__ dst_q,
                                       float* __restrict__ dst_s,
                                       int N, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int g = blockIdx.y;
    if (row >= N) return;

    const size_t base = static_cast<size_t>(row) * K + static_cast<size_t>(g) * 128;
    const int sb = lane >> 3;  // 0..3 sub-blocks of 32 within group 128
    const float es = ue8m0_to_f32(src_e8m0[static_cast<size_t>(row) * (K / 32) + g * 4 + sb]);
    const uint32_t raw = reinterpret_cast<const uint32_t*>(src_fp8 + base)[lane];

    float v[4];
    v[0] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(raw & 0xFFu)) * es;
    v[1] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw >> 8) & 0xFFu)) * es;
    v[2] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw >> 16) & 0xFFu)) * es;
    v[3] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw >> 24) & 0xFFu)) * es;

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float sc = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
    reinterpret_cast<char4*>(dst_q + base)[lane] = make_char4(
        static_cast<signed char>(q0), static_cast<signed char>(q1),
        static_cast<signed char>(q2), static_cast<signed char>(q3));
    if (lane == 0) {
        dst_s[static_cast<size_t>(g) * N + row] = sc;
    }
}

inline void quant_bf16_to_i8_g128(const __nv_bfloat16* src, int8_t* dst_q, float* dst_s,
                                  int N, int K, cudaStream_t stream) {
    dim3 grid((N + 3) / 4, K / 128);
    k_quant_bf16_to_i8_g128<<<grid, 128, 0, stream>>>(src, dst_q, dst_s, N, K);
}

inline void quant_fp8_to_i8_g128(const uint8_t* src_fp8, const uint8_t* src_e8m0,
                                 int8_t* dst_q, float* dst_s, int N, int K, cudaStream_t stream) {
    dim3 grid((N + 3) / 4, K / 128);
    k_quant_fp8_to_i8_g128<<<grid, 128, 0, stream>>>(src_fp8, src_e8m0, dst_q, dst_s, N, K);
}

// ============================================================================
// Dynamic activation quantization BF16 [M, K] -> INT8 [M, K] + FP32 scale [M, K/128]
// ============================================================================
static __global__ void k_quant_act_bf16_to_i8_g128(const __nv_bfloat16* __restrict__ A,
                                            int8_t* __restrict__ A_q,
                                            float* __restrict__ A_s,
                                            int M, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x;
    int m = blockIdx.y * 4 + warp;
    if (m >= M) return;

    const int G = K / 128;
    const size_t base = static_cast<size_t>(m) * K + static_cast<size_t>(g) * 128;
    uint2 u = reinterpret_cast<const uint2*>(A + base)[lane];
    float v[4];
    v[0] = __uint_as_float(u.x << 16);
    v[1] = __uint_as_float(u.x & 0xFFFF0000u);
    v[2] = __uint_as_float(u.y << 16);
    v[3] = __uint_as_float(u.y & 0xFFFF0000u);

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float sc = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
    reinterpret_cast<char4*>(A_q + base)[lane] = make_char4(
        static_cast<signed char>(q0), static_cast<signed char>(q1),
        static_cast<signed char>(q2), static_cast<signed char>(q3));
    if (lane == 0) {
        A_s[static_cast<size_t>(m) * G + g] = sc;
    }
}

// ============================================================================
// Decode / MTP-Verify Multi-Row DP4A GEMV (M = 1..6)
// 8 lanes/row x 16 bytes (int4) = 128 elements = exact 1 group-128 per step.
// Zero shuffles inside the K-loop; single weight stream reused across all M rows.
// ============================================================================
template <int M_ROWS, typename OutT>
__launch_bounds__(128, 4)
static __global__ void k_gemv_i8_g128_sm86(const int8_t* __restrict__ A_q,
                                    const float* __restrict__ A_s,
                                    const int8_t* __restrict__ W_q,
                                    const float* __restrict__ W_s,
                                    OutT* __restrict__ C,
                                    int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_warp = lane >> 3;  // 0..3
    const int sub = lane & 7;           // 0..7
    const int row = blockIdx.x * 16 + warp * 4 + row_in_warp;
    if (row >= N) return;

    const int G = K / 128;
    const int8_t* w_row = W_q + static_cast<size_t>(row) * K + sub * 16;
    float acc[M_ROWS];
    #pragma unroll
    for (int m = 0; m < M_ROWS; ++m) acc[m] = 0.0f;

    for (int g = 0; g < G; ++g) {
        int4 wv = ldcs_int4(w_row + g * 128);
        float ws = W_s[static_cast<size_t>(g) * N + row];
        #pragma unroll
        for (int m = 0; m < M_ROWS; ++m) {
            int4 xv = *reinterpret_cast<const int4*>(A_q + static_cast<size_t>(m) * K + g * 128 + sub * 16);
            int d = 0;
            d = __dp4a(wv.x, xv.x, d);
            d = __dp4a(wv.y, xv.y, d);
            d = __dp4a(wv.z, xv.z, d);
            d = __dp4a(wv.w, xv.w, d);
            acc[m] = fmaf(static_cast<float>(d), ws * A_s[static_cast<size_t>(m) * G + g], acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_ROWS; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (sub == 0) {
            if constexpr (sizeof(OutT) == 2) {
                C[static_cast<size_t>(m) * N + row] = __float2bfloat16(v);
            } else {
                C[static_cast<size_t>(m) * N + row] = v;
            }
        }
    }
}

// ============================================================================
// Prefill Direct SM86 m16n8k32 INT8 Tensor Core GEMM (M > 6)
// Tile: BM = 64, BN = 64, BK = 128 (exact 1 INT8 quantization group!)
// 256 threads (8 warps = 4x2), double-buffered cp.async.cg, XOR-swizzled SMEM
// (33.8 KB < 48 KB static SMEM limit), 4 back-to-back m16n8k32 per FP32 scale.
// ============================================================================
template <typename OutT>
__launch_bounds__(256, 2)
static __global__ void k_gemm_i8_g128_sm86(const int8_t* __restrict__ A_q,
                                    const float* __restrict__ A_s,
                                    const int8_t* __restrict__ W_q,
                                    const float* __restrict__ W_s,
                                    OutT* __restrict__ C,
                                    int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;
    if (m0 >= M || n0 >= N) return;

    __shared__ __align__(16) int8_t smA[2][64][128];
    __shared__ __align__(16) int8_t smB[2][64][128];
    __shared__ float smAs[2][64];
    __shared__ float smBs[2][64];

    const int t = threadIdx.x;
    const int warp = t >> 5;   // 0..7
    const int lane = t & 31;
    const int wm = warp >> 1;  // 0..3 -> 16 M-rows per warp
    const int wn = warp & 1;   // 0..1 -> 32 N-cols per warp (4 x 8)
    const int gid = lane >> 2; // 0..7
    const int tid = lane & 3;  // 0..3
    const int G = K / 128;

    auto load_stage = [&](int buf, int g) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = t + pass * 256;       // 0..511 (64 rows x 8 chunks of 16B)
            int row = idx >> 3;             // 0..63
            int c16 = idx & 7;              // 0..7
            int sc16 = c16 ^ (row & 7);     // bank-conflict-free XOR swizzle

            bool ok_m = (m0 + row < M);
            const int8_t* src_a = A_q + static_cast<size_t>(ok_m ? (m0 + row) : 0) * K + g * 128 + c16 * 16;
            cp_async_cg_16(&smA[buf][row][sc16 * 16], src_a, ok_m ? 16 : 0);

            bool ok_n = (n0 + row < N);
            const int8_t* src_b = W_q + static_cast<size_t>(ok_n ? (n0 + row) : 0) * K + g * 128 + c16 * 16;
            cp_async_cg_16(&smB[buf][row][sc16 * 16], src_b, ok_n ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (t < 64) {
            smAs[buf][t] = (m0 + t < M) ? A_s[static_cast<size_t>(m0 + t) * G + g] : 0.0f;
            smBs[buf][t] = (n0 + t < N) ? W_s[static_cast<size_t>(g) * N + n0 + t] : 0.0f;
        }
    };

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int r0 = wm * 16 + gid;
    const int r1 = r0 + 8;

    load_stage(0, 0);
    for (int g = 0; g < G; ++g) {
        const int cur = g & 1;
        const int nxt = cur ^ 1;
        if (g + 1 < G) {
            load_stage(nxt, g + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        int id[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            id[nt][0] = 0; id[nt][1] = 0; id[nt][2] = 0; id[nt][3] = 0;
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c_lo = ks * 2;
            const int c_hi = c_lo + 1;
            const unsigned a0 = *reinterpret_cast<const unsigned*>(&smA[cur][r0][(c_lo ^ (r0 & 7)) * 16 + tid * 4]);
            const unsigned a1 = *reinterpret_cast<const unsigned*>(&smA[cur][r1][(c_lo ^ (r1 & 7)) * 16 + tid * 4]);
            const unsigned a2 = *reinterpret_cast<const unsigned*>(&smA[cur][r0][(c_hi ^ (r0 & 7)) * 16 + tid * 4]);
            const unsigned a3 = *reinterpret_cast<const unsigned*>(&smA[cur][r1][(c_hi ^ (r1 & 7)) * 16 + tid * 4]);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nr = wn * 32 + nt * 8 + gid;
                const unsigned b0 = *reinterpret_cast<const unsigned*>(&smB[cur][nr][(c_lo ^ (nr & 7)) * 16 + tid * 4]);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(&smB[cur][nr][(c_hi ^ (nr & 7)) * 16 + tid * 4]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(id[nt][0]), "+r"(id[nt][1]), "+r"(id[nt][2]), "+r"(id[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        const float sa0 = smAs[cur][r0];
        const float sa1 = smAs[cur][r1];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = wn * 32 + nt * 8 + tid * 2;
            const float sb0 = smBs[cur][c0];
            const float sb1 = smBs[cur][c0 + 1];
            acc[nt][0] = fmaf(static_cast<float>(id[nt][0]), sa0 * sb0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(id[nt][1]), sa0 * sb1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(id[nt][2]), sa1 * sb0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(id[nt][3]), sa1 * sb1, acc[nt][3]);
        }
        __syncthreads();
    }

    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int gn0 = n0 + wn * 32 + nt * 8 + tid * 2;
        if (gn0 < N) {
            if (gm0 < M) {
                if constexpr (sizeof(OutT) == 2) C[static_cast<size_t>(gm0) * N + gn0] = __float2bfloat16(acc[nt][0]);
                else C[static_cast<size_t>(gm0) * N + gn0] = acc[nt][0];
            }
            if (gm1 < M) {
                if constexpr (sizeof(OutT) == 2) C[static_cast<size_t>(gm1) * N + gn0] = __float2bfloat16(acc[nt][2]);
                else C[static_cast<size_t>(gm1) * N + gn0] = acc[nt][2];
            }
        }
        if (gn0 + 1 < N) {
            if (gm0 < M) {
                if constexpr (sizeof(OutT) == 2) C[static_cast<size_t>(gm0) * N + gn0 + 1] = __float2bfloat16(acc[nt][1]);
                else C[static_cast<size_t>(gm0) * N + gn0 + 1] = acc[nt][1];
            }
            if (gm1 < M) {
                if constexpr (sizeof(OutT) == 2) C[static_cast<size_t>(gm1) * N + gn0 + 1] = __float2bfloat16(acc[nt][3]);
                else C[static_cast<size_t>(gm1) * N + gn0 + 1] = acc[nt][3];
            }
        }
    }
#else
    (void)A_q; (void)A_s; (void)W_q; (void)W_s; (void)C; (void)M; (void)N; (void)K;
#endif
}

// Unified launcher: requires scratch >= M * K + align16(M * (K/128) * 4) bytes (easily fits in d_fp8_deq!).
template <typename OutT>
inline void linear_i8_g128_sm86(const __nv_bfloat16* A,
                                const int8_t* W_q,
                                const float* W_s,
                                OutT* C,
                                int M, int N, int K,
                                void* scratch,
                                cudaStream_t stream) {
    int8_t* A_q = static_cast<int8_t*>(scratch);
    const size_t q_bytes = (static_cast<size_t>(M) * K + 255u) & ~size_t(255u);
    float* A_s = reinterpret_cast<float*>(A_q + q_bytes);

    dim3 qgrid(K / 128, (M + 3) / 4);
    k_quant_act_bf16_to_i8_g128<<<qgrid, 128, 0, stream>>>(A, A_q, A_s, M, K);

    if (M <= 6) {
        int blocks = (N + 15) / 16;
        switch (M) {
            case 1: k_gemv_i8_g128_sm86<1, OutT><<<blocks, 128, 0, stream>>>(A_q, A_s, W_q, W_s, C, N, K); break;
            case 2: k_gemv_i8_g128_sm86<2, OutT><<<blocks, 128, 0, stream>>>(A_q, A_s, W_q, W_s, C, N, K); break;
            case 3: k_gemv_i8_g128_sm86<3, OutT><<<blocks, 128, 0, stream>>>(A_q, A_s, W_q, W_s, C, N, K); break;
            case 4: k_gemv_i8_g128_sm86<4, OutT><<<blocks, 128, 0, stream>>>(A_q, A_s, W_q, W_s, C, N, K); break;
            case 5: k_gemv_i8_g128_sm86<5, OutT><<<blocks, 128, 0, stream>>>(A_q, A_s, W_q, W_s, C, N, K); break;
            case 6: k_gemv_i8_g128_sm86<6, OutT><<<blocks, 128, 0, stream>>>(A_q, A_s, W_q, W_s, C, N, K); break;
        }
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        k_gemm_i8_g128_sm86<OutT><<<grid, 256, 0, stream>>>(A_q, A_s, W_q, W_s, C, M, N, K);
    }
}

}  // namespace strata::nemochonk::sm86::gdp_i8
