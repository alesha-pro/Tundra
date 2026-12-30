// SPDX-License-Identifier: MIT
// Reuse the native block readers and the routing table layout. The decode-only
// include is the same interface used by the native block golden test.
#define STRATA_FUSED_DECODE_ONLY 1
#include "moe_fused_iq.cu"
#undef STRATA_FUSED_DECODE_ONLY
#include "w4a8.hpp"
#include "tundra/gpu_plugins/w4a8/tile.cuh"

namespace strata::prefill::fused {
namespace {

// Each CTA handles one nonempty, grouped 64-token tile and 128 weight rows.
// Gate and up are interleaved by groups of eight features in shared memory.
// Keep both projections together so the intermediate never leaves as FP32.
template<int Type, bool Gate>
__global__ void __launch_bounds__(256, 1) w4a8_experts(
        Batch b, NativeGeom geo, Tables tb, const uint8_t* x, const int32_t* src, uint8_t* h, float* y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int width = Gate ? kMoeEmbd : kMoeFF;
    constexpr int bands = (Gate ? 2 * kMoeFF : kMoeEmbd) / 128;
    constexpr int steps = width / 64;
    constexpr bool small = Type == T_IQ4_NL || Type == T_Q5_0 || Type == T_Q5_1;
    static_assert(kTileRows == 64 && !per16(Type) && (small || width % 256 == 0));
    __shared__ __align__(16) uint8_t xs[4][64 * 80], ws[2][128 * 80];
    __shared__ __align__(16) float scales[2][4 * 128];
    __shared__ __align__(16) uint8_t lut[grid_bytes(Type) ? grid_bytes(Type) : 16];
    const int tid = threadIdx.x, lane = tid & 31, row = tid >> 1, half = tid & 1;
    const int warp = tid >> 5, wf = warp & 1, t0 = (warp >> 1) * 16;
    if constexpr (grid_bytes(Type)) {
        const auto* p = static_cast<const uint32_t*>(grid_src<Type>());
        for (int i = tid; i < grid_bytes(Type) / 4; i += 256) reinterpret_cast<uint32_t*>(lut)[i] = p[i];
    }
    uint32_t kv[4] = {};
    if constexpr (Type == T_IQ4_XS || Type == T_IQ4_NL) {
#pragma unroll
        for (int j = 0; j < 16; ++j) kv[j >> 2] |= uint32_t(uint8_t(kvalues_iq4nl[j])) << (8 * (j & 3));
    }
    const int first = tb.ts[b.e0], end = tb.ts[b.e1];
    for (int job = blockIdx.x; job < (end - first) * bands; job += gridDim.x) {
        const int2 tile = tb.tiles[first + job / bands];
        const int live = min(64, tb.off[tile.x + 1] - tile.y);
        const int band = job % bands;
        const auto* base = b.blob[tile.x - b.e0];
        const auto* w = Gate ? base + ((row & 8) ? geo.up_off : 0) +
                               (band * 64 + (row >> 4) * 8 + (row & 7)) * geo.gu_row
                             : base + geo.down_off + (band * 128 + row) * geo.d_row;
        // Four contiguous code packets and a scale packet per 64 inputs.
        // Fetch row indices once per job, not once per reduction step.
        const int r = tid >> 2, item = tile.y + min(r, live - 1);
        const auto* px = x + size_t(Gate ? src[item] : item) * steps * 80;
        auto stage = [&](int s) {
            if (s < steps && r < live) {
                const int offset = r * 80 + (tid & 3) * 16;
                cp16(xs[s & 3] + offset, px + s * 80 + (tid & 3) * 16);
                if (!(tid & 3)) cp16(xs[s & 3] + offset + 64, px + s * 80 + 64);
            }
            cp_commit();
        };
        uint32_t raw[raw_words(Type)] = {};
        auto read = [&](int s) {
            const int group = s * 2 + half;
            load_unit<Type>(w + (small ? group : group >> 3) * block_bytes(Type), small ? 0 : (group & 7), raw);
        };
        auto decode = [&](int s) {
            uint32_t codes[8];
            float d, m;
            convert<Type>(raw, lut, kv, codes, d, m);
            auto* p = reinterpret_cast<uint4*>(ws[s & 1] + row * 80 + half * 32);
            p[0] = make_uint4(codes[0], codes[1], codes[2], codes[3]);
            p[1] = make_uint4(codes[4], codes[5], codes[6], codes[7]);
            reinterpret_cast<float2*>(scales[s & 1])[tid] = make_float2(d, m);
        };
        float acc[4][2][4] = {};
        __syncthreads();
        stage(0); stage(1); stage(2);
        read(0); decode(0); read(1);
#pragma unroll 1
        for (int s = 0; s < steps; ++s) {
            cp_wait<2>();
            __syncthreads();
            stage(s + 3);
            if (s + 1 < steps) decode(s + 1);
            if (s + 2 < steps) read(s + 2);
            if (t0 < live) {
                if (t0 + 8 < live) tundra::w4a8::step<2, has_min(Type)>(acc, ws[s & 1], scales[s & 1], xs[s & 3], wf * 64, t0);
                else tundra::w4a8::step<1, has_min(Type)>(acc, ws[s & 1], scales[s & 1], xs[s & 3], wf * 64, t0);
            }
        }
        const int g = lane >> 2;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int t = t0 + n * 8 + 2 * (lane & 3) + c;
                if (t >= live) continue;
                if constexpr (Gate) {
                    float values[4], peak = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float a = acc[i][n][c];
                        const float v = a / (1.f + __expf(-a)) * acc[i][n][2 + c];
                        values[i] = isfinite(v) ? v : 0.f;
                        peak = fmaxf(peak, fabsf(values[i]));
                    }
                    const unsigned mask = 0x11111111u << (lane & 3);
#pragma unroll
                    for (int j = 4; j < 32; j *= 2) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, j));
                    const float inv = peak ? 127.f / peak : 0.f;
                    auto* dst = h + (size_t(tile.y + t) * (kMoeFF / 64) + band) * 80;
                    int sum = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int q = __float2int_rn(values[i] * inv);
                        dst[32 * wf + 8 * i + g] = uint8_t(q);
                        sum += q;
                    }
#pragma unroll
                    for (int j = 4; j < 32; j *= 2) sum += __shfl_xor_sync(mask, sum, j);
                    if (!g) {
                        auto* meta = reinterpret_cast<float*>(dst + 64);
                        meta[wf] = peak / 127.f;
                        meta[2 + wf] = float(sum);
                    }
                } else {
                    float* dst = y + size_t(tile.y + t) * kMoeEmbd + band * 128 + wf * 64 + g;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dst[16 * i] = acc[i][n][c];
                        dst[16 * i + 8] = acc[i][n][2 + c];
                    }
                }
            }
        }
    }
#endif
}

template<bool Gate> auto select_stage(int t) {
    using Kernel = decltype(&w4a8_experts<T_IQ3_XXS, true>);
    if constexpr (Gate || kMoeFF % 256 == 0) {
        if (t == T_IQ3_XXS) return &w4a8_experts<T_IQ3_XXS, Gate>;
        if (t == T_IQ3_S) return &w4a8_experts<T_IQ3_S, Gate>;
        if (t == T_IQ4_XS) return &w4a8_experts<T_IQ4_XS, Gate>;
        if (t == T_Q4_K) return &w4a8_experts<T_Q4_K, Gate>;
        if (!Gate && t == T_Q5_K) return &w4a8_experts<T_Q5_K, Gate>;
    }
    if constexpr (!Gate) {
        if (t == T_IQ4_NL) return &w4a8_experts<T_IQ4_NL, false>;
        if (t == T_Q5_0) return &w4a8_experts<T_Q5_0, false>;
        if (t == T_Q5_1) return &w4a8_experts<T_Q5_1, false>;
    }
    return Kernel{};
}
} // namespace

void quantize_w4a8(const float* x, int64_t rows, void* dst, void* stream) {
    if (rows <= 0) return;
    const int64_t count = rows * (kMoeEmbd / 64);
    tundra::w4a8::quant64<<<unsigned((count + 15) / 16), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, count, static_cast<uint8_t*>(dst));
    ck(cudaGetLastError(), "quant64");
}

bool experts_w4a8(const Batch& b, const NativeGeom& geo, int experts, const void* groups, const void* x,
                  const int32_t* src, void* h, float* y, void* stream) {
    auto gu = select_stage<true>(geo.gu_type);
    auto down = select_stage<false>(geo.d_type);
    if (!gu || !down || b.e0 >= b.e1) return false;
    const auto tb = tables(const_cast<void*>(groups), experts);
    auto s = static_cast<cudaStream_t>(stream);
    auto* hidden = static_cast<uint8_t*>(h);
    gu<<<164, 256, 0, s>>>(b, geo, tb, static_cast<const uint8_t*>(x), src, hidden, nullptr);
    ck(cudaGetLastError(), "integer gate/up");
    down<<<164, 256, 0, s>>>(b, geo, tb, hidden, src, nullptr, y);
    ck(cudaGetLastError(), "integer down");
    return true;
}
} // namespace strata::prefill::fused
