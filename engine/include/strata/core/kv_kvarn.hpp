// SPDX-License-Identifier: MIT
#pragma once

#include "strata/kernels/f16_bits.hpp"
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>
#endif
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define KVARN_HD __host__ __device__
#else
#define KVARN_HD
#endif

namespace strata::core {

inline constexpr int kKvarnTileTokens = 128;
inline constexpr int kKvarnSliceDim = 128;
inline constexpr int kKvarnHeaderBytes = 768;

KVARN_HD constexpr int kvarn_slice_bytes(int bits) noexcept {
    return bits >= 2 && bits <= 8 ? kKvarnHeaderBytes + 2048 * bits : 0;
}

KVARN_HD constexpr int kvarn_tile_bytes(int head_dim, int bits) noexcept {
    return head_dim == 128 || head_dim == 256 ? head_dim / 128 * kvarn_slice_bytes(bits) : 0;
}

// Each slice starts with little-endian FP16 col_scale[128], row_min[128],
// row_step[128]. Both K and V use token-major rows of 16*bits bytes.
// Channel c starts at bit c*bits, least significant bit first.
namespace kvarn_detail {
inline constexpr int N = kKvarnSliceDim;
inline constexpr float norm = 0.08838834764831845f;  // 1/sqrt(128)

KVARN_HD inline float store_half(uint8_t* dst, int i, float x) {
    const auto h = kernels::f16_from_f32(x);
    dst[2*i] = uint8_t(h);
    dst[2*i+1] = uint8_t(h >> 8);
    return kernels::f32_from_f16(h);
}

inline float load_half(const uint8_t* src, int i) {
    return kernels::f32_from_f16(uint16_t(src[2*i] | (src[2*i+1] << 8)));
}

inline void fwht(float* x) {
    for (int d = 1; d < N; d *= 2)
        for (int i = 0; i < N; ++i) {
            if (i & d) continue;
            const float a = x[i], b = x[i+d];
            x[i] = a + b;
            x[i+d] = a - b;
        }
    for (int i = 0; i < N; ++i) x[i] *= norm;
}

// Sinkhorn on squared coefficients. Each axis divisor is the RMS
// after dividing out the other axis. Clamp in linear space:
// exp(clamp(log(rms), -.3, 10)), including the zero-energy limit.
KVARN_HD inline float fit(const float* x, int stride, const float* other) {
    float sum = 0;
    for (int i = 0; i < N; ++i) {
        const float y = x[i*stride] / other[i];
        // Round the product before adding even on contracting hosts.
#ifdef __CUDA_ARCH__
        sum = __fadd_rn(sum, __fmul_rn(y, y));
#else
        volatile float square = y * y;
        sum += square;
#endif
    }
    const float rms = sqrtf(sum / N);
    return rms <= 0.74081822068f ? 0.74081822068f :
           rms <= 22026.465795f ? rms : 22026.465795f;
}

KVARN_HD inline unsigned rtn(float x, unsigned limit) {
    if (x <= 0) return 0;
    if (limit <= x) return limit;
    const unsigned i = unsigned(x);
    const float fraction = x - i;
    return fraction <= 0.5f ? i + (fraction == 0.5f && (i & 1u)) : i + 1;
}

// The positive row divisor cancels in affine RTN. Fold it into the
// stored minimum and step by fitting directly on x / col_scale.
KVARN_HD inline void pack_row(float* x, const float* cols, int t, int bits, uint8_t* dst) {
    float lo = 0, hi = 0;
    for (int i = 0; i < N; ++i) {
        x[i] /= cols[i];
        if (!i || x[i] <= lo) lo = x[i];
        if (!i || hi <= x[i]) hi = x[i];
    }
    const unsigned limit = (1u << bits) - 1;
    const float step = (hi - lo) / limit;
    store_half(dst, N+t, lo);
    store_half(dst, 2*N+t, step);
    auto* p = dst + kKvarnHeaderBytes + t * 16 * bits;
    unsigned buffer = 0;
    int used = 0;
    for (int i = 0; i < N; ++i) {
        const unsigned code = step > 0 ? rtn((x[i] - lo) / step, limit) : 0;
        buffer |= code << used;
        used += bits;
        if (used >= 8) {
            *p++ = uint8_t(buffer);
            buffer >>= 8;
            used -= 8;
        }
    }
}
}  // namespace kvarn_detail
#undef KVARN_HD

// One full [128, head_dim] FP32 head, with independent 128-wide slices.
inline bool kv_kvarn_encode_tile_cpu(const float* input, uint8_t* dst, int head_dim,
                                     int bits, int iters = 16) {
    using namespace kvarn_detail;
    if (!input || !dst || !kvarn_tile_bytes(head_dim, bits) || (iters != 8 && iters != 16))
        return false;
    for (int base = 0; base < head_dim; base += N, dst += kvarn_slice_bytes(bits)) {
        float x[N*N], rows[N], cols[N];
        for (int t = 0; t < N; ++t) {
            for (int i = 0; i < N; ++i) x[t*N+i] = input[t*head_dim+base+i];
            fwht(x+t*N);
            rows[t] = 1;
        }
        for (int j = 0; j < iters; ++j) {
            for (int i = 0; i < N; ++i) cols[i] = fit(x+i, N, rows);
            for (int t = 0; t < N; ++t) rows[t] = fit(x+t*N, 1, cols);
        }
        for (int i = 0; i < N; ++i) cols[i] = store_half(dst, i, cols[i]);
        for (int t = 0; t < N; ++t) pack_row(x+t*N, cols, t, bits, dst);
    }
    return true;
}

inline bool kv_kvarn_decode_tile_cpu(const uint8_t* src, float* output, int head_dim, int bits) {
    using namespace kvarn_detail;
    if (!src || !output || !kvarn_tile_bytes(head_dim, bits)) return false;
    for (int base = 0; base < head_dim; base += N, src += kvarn_slice_bytes(bits)) {
        for (int t = 0; t < N; ++t) {
            float* x = output + t*head_dim + base;
            const auto* p = src + kKvarnHeaderBytes + t * 16 * bits;
            const float lo = load_half(src, N+t), step = load_half(src, 2*N+t);
            for (int i = 0; i < N; ++i) {
                const int byte = i*bits / 8, shift = i*bits % 8;
                unsigned word = p[byte];
                if (shift + bits > 8) word |= unsigned(p[byte+1]) << 8;
                const unsigned code = (word >> shift) & ((1u << bits) - 1);
                x[i] = load_half(src, i) * (lo + code * step);
            }
            fwht(x);
        }
    }
    return true;
}

#if defined(__CUDACC__) || __has_include(<cuda_runtime_api.h>)
cudaError_t kv_kvarn_encode_slices_cuda(const float* input, uint8_t* dst, int head_dim,
                                        int bits, int iters = 16, cudaStream_t stream = nullptr);
#endif
}  // namespace strata::core
