// SPDX-License-Identifier: MIT
// Cleanroom GPU-native exact filtered Philox Gumbel-max sampler (top_k, min_p, top_p)
// for single-GPU CUDA-Graph-captured speculative tree/chain verification (sm_86+).
#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace glimmer::sampling {

inline constexpr int kMaxRows = 16;
inline constexpr int kParts = 16;
inline constexpr int kRadixBins11 = 2048;
inline constexpr int kRadixBins10 = 1024;
inline constexpr uint64_t kProbScale = 1ULL << 44;  // 2^44; up to < 2^20 tokens sum < 2^64
inline constexpr float kLogitScale = 0.19611613513818404f;
inline constexpr float kSoftcap = 20.0f;

struct FilteredParams {
    uint64_t seed = 0;
    double temp = 1.0;
    double top_p = 1.0;
    double min_p = 0.0;
    int top_k = 0;
    int pad = 0;
};

struct alignas(16) GumbelHit {
    double score;
    int id;
    int pad;
};

struct FilteredRowState {
    float peak;
    int k_active;
    int p_active;
    int pad0;
    uint32_t k_prefix;
    uint32_t k_rem;
    uint32_t k_key;
    int32_t k_tie_max_id;
    double minp_cut;
    uint64_t total_q;
    uint64_t p_rem_q;
    uint32_t p_prefix;
    uint32_t p_key;
    uint32_t p_tie_need;
    int32_t p_tie_max_id;
    float part_max[kParts];
    uint32_t part_tie_cnt[kParts];
};

// Monotonic bijection from finite FP32 (with -0.0f canonicalized to +0.0f) to uint32_t.
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
uint32_t f32_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t u = 0;
#ifdef __CUDA_ARCH__
    u = __float_as_uint(f);
#else
    std::memcpy(&u, &f, sizeof(u));
#endif
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
float ordered_u32_to_f32(uint32_t u) {
    const uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

// Bit-exact Philox4x32-10 Gumbel(0, 1) draw matching glimmer_runner.cu::philox_gumbel_f64.
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
double philox_gumbel_f64(uint64_t seed, uint64_t abs_pos, uint32_t vocab_id) {
    uint32_t c0 = vocab_id;
    uint32_t c1 = static_cast<uint32_t>(abs_pos);
    uint32_t c2 = static_cast<uint32_t>(abs_pos >> 32);
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = uint64_t(0xD2511F53u) * uint64_t(c0);
        const uint64_t p1 = uint64_t(0xCD9E8D57u) * uint64_t(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint64_t bits53 = (uint64_t(c0) << 21) | (uint64_t(c1) >> 11);
    double u = (double(bits53) + 0.5) * 0x1.0p-53;
    if (u >= 1.0) u = 0x1.fffffffffffffp-1;
    return -std::log(-std::log(u));
}

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
bool gumbel_better(GumbelHit a, GumbelHit b) {
    return (a.score > b.score) || (a.score == b.score && a.id < b.id);
}

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
uint64_t prob_to_fixed_q(double z, double peak, double temp) {
    const double w = std::exp((z - peak) / temp);
    if (!(w > 0.0) || !std::isfinite(w)) return 0ULL;
    if (w >= 1.0) return kProbScale;
    const double scaled = w * double(kProbScale);
    const uint64_t q = static_cast<uint64_t>(scaled + 0.5);
    return (q > kProbScale) ? kProbScale : q;
}

inline float round_f32_to_bf16_host(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if (u & 0x007FFFFFu) u |= 0x00400000u;
    } else {
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
    }
    u &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline float softcap_raw_host(float raw) {
    const float v = round_f32_to_bf16_host(raw) * kLogitScale;
    float z = kSoftcap * std::tanh(v / kSoftcap);
    if (!std::isfinite(z)) return -std::numeric_limits<float>::infinity();
    if (z == 0.0f) z = 0.0f;
    return z;
}

// Direct sort-based exact CPU reference over already-softcapped logits `z[0..n-1]`.
// Matches runner/request.cpp::Options::sample filter order (top_k -> min_p -> top_p)
// and samples from the exact surviving support via Philox Gumbel-max.
inline int filtered_gumbel_cpu_ref_softcapped(const float* z, int n, uint64_t abs_pos,
                                              const FilteredParams& params,
                                              std::vector<int>* out_support = nullptr) {
    if (n <= 0) return 0;
    std::vector<int> ids;
    ids.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(z[i])) ids.push_back(i);
    }
    if (ids.empty()) {
        if (out_support) out_support->assign(1, 0);
        return 0;
    }
    auto better = [&](int a, int b) {
        const float za = (z[a] == 0.0f) ? 0.0f : z[a];
        const float zb = (z[b] == 0.0f) ? 0.0f : z[b];
        return (za == zb) ? (a < b) : (za > zb);
    };
    if (params.top_k > 0 && static_cast<size_t>(params.top_k) < ids.size()) {
        std::nth_element(ids.begin(), ids.begin() + params.top_k, ids.end(), better);
        ids.resize(static_cast<size_t>(params.top_k));
    }
    const int best_id = *std::min_element(ids.begin(), ids.end(), better);
    const double peak = double((z[best_id] == 0.0f) ? 0.0f : z[best_id]);
    if (params.min_p > 0.0) {
        const double cutoff = peak + params.temp * std::log(params.min_p);
        ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int i) {
            const float zi = (z[i] == 0.0f) ? 0.0f : z[i];
            return double(zi) < cutoff;
        }), ids.end());
        if (ids.empty()) ids.push_back(best_id);
    }
    if (params.top_p < 1.0 && ids.size() > 1) {
        std::sort(ids.begin(), ids.end(), better);
        uint64_t total_q = 0;
        std::vector<uint64_t> qv(ids.size(), 0);
        for (size_t k = 0; k < ids.size(); ++k) {
            const float zi = (z[ids[k]] == 0.0f) ? 0.0f : z[ids[k]];
            qv[k] = prob_to_fixed_q(double(zi), peak, params.temp);
            total_q += qv[k];
        }
        if (total_q > 0) {
            uint64_t target_q = static_cast<uint64_t>(std::ceil(params.top_p * double(total_q)));
            if (target_q < 1ULL) target_q = 1ULL;
            if (target_q > total_q) target_q = total_q;
            uint64_t cum = 0;
            size_t keep = ids.size();
            for (size_t k = 0; k < ids.size(); ++k) {
                cum += qv[k];
                if (cum >= target_q) {
                    keep = k + 1;
                    break;
                }
            }
            ids.resize(keep);
        } else {
            ids.resize(1);
        }
    }
    if (out_support) *out_support = ids;
    GumbelHit best{-std::numeric_limits<double>::infinity(), INT_MAX, 0};
    for (int id : ids) {
        const double zi = double((z[id] == 0.0f) ? 0.0f : z[id]);
        const double g = philox_gumbel_f64(params.seed, abs_pos, static_cast<uint32_t>(id));
        const double sc = zi + params.temp * g;
        const GumbelHit cand{sc, id, 0};
        if (gumbel_better(cand, best)) best = cand;
    }
    return best.id;
}

// Host mirror of the exact 3-pass 11+11+10-bit radix filter for CPU unit testing.
inline int filtered_gumbel_radix_cpu_ref_softcapped(const float* z, int n, uint64_t abs_pos,
                                                    const FilteredParams& params,
                                                    std::vector<int>* out_support = nullptr) {
    if (n <= 0) return 0;
    float peak = -std::numeric_limits<float>::infinity();
    int finite_count = 0;
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(z[i])) {
            const float zi = (z[i] == 0.0f) ? 0.0f : z[i];
            if (zi > peak) peak = zi;
            ++finite_count;
        }
    }
    if (finite_count == 0) {
        if (out_support) out_support->assign(1, 0);
        return 0;
    }

    const bool k_active = (params.top_k > 0 && params.top_k < finite_count);
    uint32_t k_key = 0u;
    int32_t k_tie_max_id = INT_MAX;
    if (k_active) {
        uint32_t prefix = 0u;
        uint32_t rem = static_cast<uint32_t>(params.top_k);
        // Pass 1: top 11 bits
        std::vector<uint32_t> h1(kRadixBins11, 0u);
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(z[i])) continue;
            const uint32_t key = f32_to_ordered_u32(z[i]);
            ++h1[key >> 21];
        }
        uint32_t cum = 0u;
        for (int b = kRadixBins11 - 1; b >= 0; --b) {
            if (cum + h1[b] >= rem) {
                prefix = static_cast<uint32_t>(b) << 21;
                rem -= cum;
                break;
            }
            cum += h1[b];
        }
        // Pass 2: middle 11 bits
        std::vector<uint32_t> h2(kRadixBins11, 0u);
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(z[i])) continue;
            const uint32_t key = f32_to_ordered_u32(z[i]);
            if ((key >> 21) == (prefix >> 21)) ++h2[(key >> 10) & 0x7FFu];
        }
        cum = 0u;
        for (int b = kRadixBins11 - 1; b >= 0; --b) {
            if (cum + h2[b] >= rem) {
                prefix |= static_cast<uint32_t>(b) << 10;
                rem -= cum;
                break;
            }
            cum += h2[b];
        }
        // Pass 3: low 10 bits
        std::vector<uint32_t> h3(kRadixBins10, 0u);
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(z[i])) continue;
            const uint32_t key = f32_to_ordered_u32(z[i]);
            if ((key >> 10) == (prefix >> 10)) ++h3[key & 0x3FFu];
        }
        cum = 0u;
        for (int b = kRadixBins10 - 1; b >= 0; --b) {
            if (cum + h3[b] >= rem) {
                k_key = prefix | static_cast<uint32_t>(b);
                rem -= cum;
                break;
            }
            cum += h3[b];
        }
        uint32_t seen = 0u;
        k_tie_max_id = -1;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(z[i])) continue;
            if (f32_to_ordered_u32(z[i]) == k_key) {
                ++seen;
                if (seen == rem) {
                    k_tie_max_id = i;
                    break;
                }
            }
        }
    }

    const double minp_cut = (params.min_p > 0.0)
        ? (double(peak) + params.temp * std::log(params.min_p))
        : -std::numeric_limits<double>::infinity();

    auto passes_km = [&](int i, float& zi_out, uint32_t& key_out) -> bool {
        if (!std::isfinite(z[i])) return false;
        zi_out = (z[i] == 0.0f) ? 0.0f : z[i];
        key_out = f32_to_ordered_u32(zi_out);
        if (k_active && !(key_out > k_key || (key_out == k_key && i <= k_tie_max_id))) return false;
        return double(zi_out) >= minp_cut;
    };

    const bool p_active = (params.top_p < 1.0);
    uint32_t p_key = 0u;
    int32_t p_tie_max_id = INT_MAX;
    if (p_active) {
        std::vector<uint64_t> m1(kRadixBins11, 0ULL);
        uint64_t total_q = 0ULL;
        for (int i = 0; i < n; ++i) {
            float zi = 0.0f;
            uint32_t key = 0u;
            if (!passes_km(i, zi, key)) continue;
            const uint64_t q = prob_to_fixed_q(double(zi), double(peak), params.temp);
            m1[key >> 21] += q;
            total_q += q;
        }
        if (total_q > 0ULL) {
            uint64_t rem_q = static_cast<uint64_t>(std::ceil(params.top_p * double(total_q)));
            if (rem_q < 1ULL) rem_q = 1ULL;
            if (rem_q > total_q) rem_q = total_q;
            uint32_t prefix = 0u;
            uint64_t cum = 0ULL;
            for (int b = kRadixBins11 - 1; b >= 0; --b) {
                if (cum + m1[b] >= rem_q) {
                    prefix = static_cast<uint32_t>(b) << 21;
                    rem_q -= cum;
                    break;
                }
                cum += m1[b];
            }
            std::vector<uint64_t> m2(kRadixBins11, 0ULL);
            for (int i = 0; i < n; ++i) {
                float zi = 0.0f;
                uint32_t key = 0u;
                if (!passes_km(i, zi, key)) continue;
                if ((key >> 21) == (prefix >> 21)) {
                    m2[(key >> 10) & 0x7FFu] += prob_to_fixed_q(double(zi), double(peak), params.temp);
                }
            }
            cum = 0ULL;
            for (int b = kRadixBins11 - 1; b >= 0; --b) {
                if (cum + m2[b] >= rem_q) {
                    prefix |= static_cast<uint32_t>(b) << 10;
                    rem_q -= cum;
                    break;
                }
                cum += m2[b];
            }
            std::vector<uint64_t> m3(kRadixBins10, 0ULL);
            for (int i = 0; i < n; ++i) {
                float zi = 0.0f;
                uint32_t key = 0u;
                if (!passes_km(i, zi, key)) continue;
                if ((key >> 10) == (prefix >> 10)) {
                    m3[key & 0x3FFu] += prob_to_fixed_q(double(zi), double(peak), params.temp);
                }
            }
            cum = 0ULL;
            for (int b = kRadixBins10 - 1; b >= 0; --b) {
                if (cum + m3[b] >= rem_q) {
                    p_key = prefix | static_cast<uint32_t>(b);
                    rem_q -= cum;
                    break;
                }
                cum += m3[b];
            }
            const float zp = ordered_u32_to_f32(p_key);
            const uint64_t q_tie = prob_to_fixed_q(double(zp), double(peak), params.temp);
            const uint32_t need_ties = (q_tie == 0ULL)
                ? 1u
                : std::max(1u, static_cast<uint32_t>((rem_q + q_tie - 1ULL) / q_tie));
            uint32_t seen = 0u;
            p_tie_max_id = INT_MAX;
            for (int i = 0; i < n; ++i) {
                float zi = 0.0f;
                uint32_t key = 0u;
                if (!passes_km(i, zi, key)) continue;
                if (key == p_key) {
                    ++seen;
                    if (seen == need_ties) {
                        p_tie_max_id = i;
                        break;
                    }
                }
            }
        } else {
            p_key = f32_to_ordered_u32(peak);
            p_tie_max_id = INT_MAX;
        }
    }

    if (out_support) out_support->clear();
    GumbelHit best{-std::numeric_limits<double>::infinity(), INT_MAX, 0};
    for (int i = 0; i < n; ++i) {
        float zi = 0.0f;
        uint32_t key = 0u;
        if (!passes_km(i, zi, key)) continue;
        if (p_active && !(key > p_key || (key == p_key && i <= p_tie_max_id))) continue;
        if (out_support) out_support->push_back(i);
        const double g = philox_gumbel_f64(params.seed, abs_pos, static_cast<uint32_t>(i));
        const double sc = double(zi) + params.temp * g;
        const GumbelHit cand{sc, i, 0};
        if (gumbel_better(cand, best)) best = cand;
    }
    return best.id;
}

#ifdef __CUDACC__

struct FilteredWorkspace {
    FilteredRowState* states = nullptr;       // [kMaxRows]
    uint32_t* cnt_hist = nullptr;             // [kMaxRows * kRadixBins11] (128 KiB)
    unsigned long long* mass_hist = nullptr;  // [kMaxRows * kRadixBins11] (256 KiB)
};

__device__ __forceinline__ float load_softcap_f32(const float* x, size_t idx) {
    const float v = __bfloat162float(__float2bfloat16(x[idx])) * kLogitScale;
    float z = kSoftcap * tanhf(v / kSoftcap);
    if (z == 0.0f) z = 0.0f;
    return z;
}

__device__ __forceinline__ bool row_passes_k(const FilteredRowState& st, uint32_t key, int id) {
    return (!st.k_active) || (key > st.k_key) || (key == st.k_key && id <= st.k_tie_max_id);
}

__device__ __forceinline__ bool row_passes_km(const FilteredRowState& st, float z, uint32_t key, int id) {
    return isfinite(z) && row_passes_k(st, key, id) && (double(z) >= st.minp_cut);
}

__device__ __forceinline__ bool row_passes_all(const FilteredRowState& st, float z, uint32_t key, int id) {
    if (!row_passes_km(st, z, key, id)) return false;
    return (st.p_active == 0) || (key > st.p_key) || (key == st.p_key && id <= st.p_tie_max_id);
}

__device__ __forceinline__ double shfl_xor_f64_fg(double x, int lane_delta, uint32_t mask = 0xffffffffu) {
    int lo = __double2loint(x);
    int hi = __double2hiint(x);
    lo = __shfl_xor_sync(mask, lo, lane_delta);
    hi = __shfl_xor_sync(mask, hi, lane_delta);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ GumbelHit gumbel_win_fg(GumbelHit a, GumbelHit b) {
    return (a.score > b.score || (a.score == b.score && a.id < b.id)) ? a : b;
}

// Stage 1: Compute per-partition max logit AND 11-bit top_k histogram (if top_k active).
__global__ __launch_bounds__(256) void fg_peak_and_k1(
    const float* __restrict__ x, int n, const FilteredParams* __restrict__ params,
    FilteredRowState* __restrict__ states, uint32_t* __restrict__ cnt_hist) {
    const int row = blockIdx.x;
    const int part = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int top_k = params->top_k;
    const bool do_k = (top_k > 0 && top_k < n);

    __shared__ uint32_t sh_cnt[kRadixBins11];
    __shared__ float sh_max[8];
    if (do_k) {
        for (int b = tid; b < kRadixBins11; b += 256) sh_cnt[b] = 0u;
    }
    __syncthreads();

    const int begin = static_cast<int>((int64_t(n) * part) / kParts);
    const int end = static_cast<int>((int64_t(n) * (part + 1)) / kParts);
    const size_t row_off = size_t(row) * size_t(n);

    float local_max = -INFINITY;
    for (int i = begin + tid; i < end; i += 256) {
        const float z = load_softcap_f32(x, row_off + size_t(i));
        if (isfinite(z)) {
            if (z > local_max) local_max = z;
            if (do_k) {
                const uint32_t key = f32_to_ordered_u32(z);
                atomicAdd(&sh_cnt[key >> 21], 1u);
            }
        }
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
    }
    if (lane == 0) sh_max[warp] = local_max;
    __syncthreads();
    if (tid < 8) {
        float v = sh_max[tid];
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0x000000ffu, v, d));
        if (tid == 0) states[row].part_max[part] = v;
    }
    if (do_k) {
        uint32_t* dst = cnt_hist + size_t(row) * kRadixBins11;
        for (int b = tid; b < kRadixBins11; b += 256) {
            const uint32_t c = sh_cnt[b];
            if (c) atomicAdd(&dst[b], c);
        }
    }
}

// Resolve peak, min_p cutoff, top_k Pass 1 bin, and clear cnt_hist[row].
__global__ __launch_bounds__(256) void fg_resolve_k1(
    int n, const FilteredParams* __restrict__ params,
    FilteredRowState* __restrict__ states, uint32_t* __restrict__ cnt_hist) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    FilteredRowState& st = states[row];
    uint32_t* h = cnt_hist + size_t(row) * kRadixBins11;

    if (tid == 0) {
        float peak = -INFINITY;
        for (int p = 0; p < kParts; ++p) {
            if (st.part_max[p] > peak) peak = st.part_max[p];
        }
        st.peak = peak;
        st.minp_cut = (params->min_p > 0.0 && isfinite(peak))
            ? (double(peak) + params->temp * log(params->min_p))
            : -INFINITY;
        st.p_active = (params->top_p < 1.0 && isfinite(peak)) ? 1 : 0;
        st.p_key = 0u;
        st.p_tie_max_id = INT_MAX;

        const int top_k = params->top_k;
        if (top_k > 0 && top_k < n && isfinite(peak)) {
            uint32_t total = 0u;
            for (int b = 0; b < kRadixBins11; ++b) total += h[b];
            if (uint32_t(top_k) < total) {
                st.k_active = 1;
                uint32_t cum = 0u;
                uint32_t rem = uint32_t(top_k);
                uint32_t chosen = 0u;
                for (int b = kRadixBins11 - 1; b >= 0; --b) {
                    const uint32_t c = h[b];
                    if (cum + c >= rem) {
                        chosen = uint32_t(b);
                        rem -= cum;
                        break;
                    }
                    cum += c;
                }
                st.k_prefix = chosen << 21;
                st.k_rem = rem;
                st.k_key = 0u;
                st.k_tie_max_id = INT_MAX;
            } else {
                st.k_active = 0;
                st.k_rem = 0u;
                st.k_key = 0u;
                st.k_tie_max_id = INT_MAX;
            }
        } else {
            st.k_active = 0;
            st.k_rem = 0u;
            st.k_key = 0u;
            st.k_tie_max_id = INT_MAX;
        }
    }
    __syncthreads();
    if (params->top_k > 0 && params->top_k < n) {
        for (int b = tid; b < kRadixBins11; b += 256) h[b] = 0u;
    }
}

// Generic top_k radix histogram pass (pass_idx == 2 -> 11 bits, pass_idx == 3 -> 10 bits).
template <int PASS_IDX>
__global__ __launch_bounds__(256) void fg_k_pass(
    const float* __restrict__ x, int n,
    const FilteredRowState* __restrict__ states, uint32_t* __restrict__ cnt_hist) {
    const int row = blockIdx.x;
    const FilteredRowState& st = states[row];
    if (!st.k_active) return;

    const int part = blockIdx.y;
    const int tid = threadIdx.x;
    constexpr int kBins = (PASS_IDX == 2) ? kRadixBins11 : kRadixBins10;
    __shared__ uint32_t sh_cnt[kBins];
    for (int b = tid; b < kBins; b += 256) sh_cnt[b] = 0u;
    __syncthreads();

    const int begin = static_cast<int>((int64_t(n) * part) / kParts);
    const int end = static_cast<int>((int64_t(n) * (part + 1)) / kParts);
    const size_t row_off = size_t(row) * size_t(n);
    const uint32_t want = (PASS_IDX == 2) ? (st.k_prefix >> 21) : (st.k_prefix >> 10);

    for (int i = begin + tid; i < end; i += 256) {
        const float z = load_softcap_f32(x, row_off + size_t(i));
        if (!isfinite(z)) continue;
        const uint32_t key = f32_to_ordered_u32(z);
        if (PASS_IDX == 2) {
            if ((key >> 21) == want) atomicAdd(&sh_cnt[(key >> 10) & 0x7FFu], 1u);
        } else {
            if ((key >> 10) == want) atomicAdd(&sh_cnt[key & 0x3FFu], 1u);
        }
    }
    __syncthreads();
    uint32_t* dst = cnt_hist + size_t(row) * kRadixBins11;
    for (int b = tid; b < kBins; b += 256) {
        const uint32_t c = sh_cnt[b];
        if (c) atomicAdd(&dst[b], c);
    }
}

template <int PASS_IDX>
__global__ __launch_bounds__(256) void fg_resolve_k(
    FilteredRowState* __restrict__ states, uint32_t* __restrict__ cnt_hist) {
    const int row = blockIdx.x;
    FilteredRowState& st = states[row];
    if (!st.k_active) return;

    const int tid = threadIdx.x;
    constexpr int kBins = (PASS_IDX == 2) ? kRadixBins11 : kRadixBins10;
    uint32_t* h = cnt_hist + size_t(row) * kRadixBins11;
    if (tid == 0) {
        uint32_t cum = 0u;
        uint32_t rem = st.k_rem;
        uint32_t chosen = 0u;
        for (int b = kBins - 1; b >= 0; --b) {
            const uint32_t c = h[b];
            if (cum + c >= rem) {
                chosen = uint32_t(b);
                rem -= cum;
                break;
            }
            cum += c;
        }
        if (PASS_IDX == 2) {
            st.k_prefix |= (chosen << 10);
            st.k_rem = rem;
        } else {
            st.k_key = st.k_prefix | chosen;
            st.k_rem = rem;
        }
    }
    __syncthreads();
    for (int b = tid; b < kBins; b += 256) h[b] = 0u;
}

// Count exact ties at target key per partition (FOR_TOP_P == 0 -> top_k ties; FOR_TOP_P == 1 -> top_p ties).
template <int FOR_TOP_P>
__global__ __launch_bounds__(256) void fg_tie_part_count(
    const float* __restrict__ x, int n, FilteredRowState* __restrict__ states) {
    const int row = blockIdx.x;
    const FilteredRowState& st = states[row];
    if (FOR_TOP_P == 0 ? !st.k_active : !st.p_active) return;

    const int part = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int begin = static_cast<int>((int64_t(n) * part) / kParts);
    const int end = static_cast<int>((int64_t(n) * (part + 1)) / kParts);
    const size_t row_off = size_t(row) * size_t(n);
    const uint32_t target_key = (FOR_TOP_P == 0) ? st.k_key : st.p_key;

    uint32_t cnt = 0u;
    for (int i = begin + tid; i < end; i += 256) {
        const float z = load_softcap_f32(x, row_off + size_t(i));
        if (!isfinite(z)) continue;
        const uint32_t key = f32_to_ordered_u32(z);
        if (key != target_key) continue;
        if (FOR_TOP_P == 1 && !row_passes_km(st, z, key, i)) continue;
        ++cnt;
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, d);
    __shared__ uint32_t sh_sum[8];
    if (lane == 0) sh_sum[warp] = cnt;
    __syncthreads();
    if (tid < 8) {
        uint32_t s = sh_sum[tid];
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) s += __shfl_xor_sync(0x000000ffu, s, d);
        if (tid == 0) states[row].part_tie_cnt[part] = s;
    }
}

// Locate the exact `need`-th smallest vocab_id among ties at target_key in ascending ID order.
template <int FOR_TOP_P>
__global__ __launch_bounds__(256) void fg_tie_find_id(
    const float* __restrict__ x, int n, FilteredRowState* __restrict__ states) {
    const int row = blockIdx.x;
    FilteredRowState& st = states[row];
    if (FOR_TOP_P == 0 ? !st.k_active : !st.p_active) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int sh_part;
    __shared__ uint32_t sh_need;
    __shared__ uint32_t sh_warp_cnt[8];
    __shared__ int sh_found;

    if (tid == 0) {
        const uint32_t want = (FOR_TOP_P == 0) ? st.k_rem : st.p_tie_need;
        uint32_t cum = 0u;
        int chosen_p = -1;
        uint32_t rem = want;
        for (int p = 0; p < kParts; ++p) {
            const uint32_t c = st.part_tie_cnt[p];
            if (cum + c >= want) {
                chosen_p = p;
                rem = want - cum;
                break;
            }
            cum += c;
        }
        sh_part = chosen_p;
        sh_need = rem;
        sh_found = -1;
        if (chosen_p < 0) {
            if (FOR_TOP_P == 0) st.k_tie_max_id = INT_MAX;
            else st.p_tie_max_id = INT_MAX;
        }
    }
    __syncthreads();
    if (sh_part < 0) return;

    const int begin = static_cast<int>((int64_t(n) * sh_part) / kParts);
    const int end = static_cast<int>((int64_t(n) * (sh_part + 1)) / kParts);
    const size_t row_off = size_t(row) * size_t(n);
    const uint32_t target_key = (FOR_TOP_P == 0) ? st.k_key : st.p_key;
    uint32_t seen = 0u;
    const uint32_t need = sh_need;

    for (int base = begin; base < end; base += 256) {
        const int i = base + tid;
        bool match = false;
        if (i < end) {
            const float z = load_softcap_f32(x, row_off + size_t(i));
            if (isfinite(z)) {
                const uint32_t key = f32_to_ordered_u32(z);
                if (key == target_key) {
                    match = (FOR_TOP_P == 0) ? true : row_passes_km(st, z, key, i);
                }
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, match);
        const uint32_t w_cnt = __popc(mask);
        if (lane == 0) sh_warp_cnt[warp] = w_cnt;
        __syncthreads();

        uint32_t warp_off = 0u;
        for (int w = 0; w < warp; ++w) warp_off += sh_warp_cnt[w];
        uint32_t chunk_total = 0u;
        for (int w = 0; w < 8; ++w) chunk_total += sh_warp_cnt[w];

        if (match) {
            const uint32_t lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
            const uint32_t rank_in_chunk = warp_off + __popc(mask & lower_mask) + 1u;
            if (seen + rank_in_chunk == need) sh_found = i;
        }
        __syncthreads();
        seen += chunk_total;
        if (sh_found >= 0) break;
    }

    if (tid == 0) {
        const int res = (sh_found >= 0) ? sh_found : INT_MAX;
        if (FOR_TOP_P == 0) st.k_tie_max_id = res;
        else st.p_tie_max_id = res;
    }
}

// Generic top_p fixed-point probability mass histogram pass (PASS_IDX 1/2 -> 11 bits, 3 -> 10 bits).
template <int PASS_IDX>
__global__ __launch_bounds__(256) void fg_p_pass(
    const float* __restrict__ x, int n, const FilteredParams* __restrict__ params,
    const FilteredRowState* __restrict__ states, unsigned long long* __restrict__ mass_hist) {
    const int row = blockIdx.x;
    const FilteredRowState& st = states[row];
    if (st.p_active != 1) return;

    const int part = blockIdx.y;
    const int tid = threadIdx.x;
    constexpr int kBins = (PASS_IDX == 3) ? kRadixBins10 : kRadixBins11;
    __shared__ unsigned long long sh_mass[kBins];
    for (int b = tid; b < kBins; b += 256) sh_mass[b] = 0ULL;
    __syncthreads();

    const int begin = static_cast<int>((int64_t(n) * part) / kParts);
    const int end = static_cast<int>((int64_t(n) * (part + 1)) / kParts);
    const size_t row_off = size_t(row) * size_t(n);
    const double peak = double(st.peak);
    const double temp = params->temp;
    const uint32_t want = (PASS_IDX == 2) ? (st.p_prefix >> 21) : (st.p_prefix >> 10);

    for (int i = begin + tid; i < end; i += 256) {
        const float z = load_softcap_f32(x, row_off + size_t(i));
        if (!isfinite(z)) continue;
        const uint32_t key = f32_to_ordered_u32(z);
        if (!row_passes_km(st, z, key, i)) continue;
        if (PASS_IDX == 2 && (key >> 21) != want) continue;
        if (PASS_IDX == 3 && (key >> 10) != want) continue;
        const uint64_t q = prob_to_fixed_q(double(z), peak, temp);
        if (q == 0ULL) continue;
        const uint32_t bin = (PASS_IDX == 1) ? (key >> 21)
                           : (PASS_IDX == 2) ? ((key >> 10) & 0x7FFu)
                                             : (key & 0x3FFu);
        atomicAdd(&sh_mass[bin], static_cast<unsigned long long>(q));
    }
    __syncthreads();
    unsigned long long* dst = mass_hist + size_t(row) * kRadixBins11;
    for (int b = tid; b < kBins; b += 256) {
        const unsigned long long q = sh_mass[b];
        if (q) atomicAdd(&dst[b], q);
    }
}

template <int PASS_IDX>
__global__ __launch_bounds__(256) void fg_resolve_p(
    const FilteredParams* __restrict__ params,
    FilteredRowState* __restrict__ states, unsigned long long* __restrict__ mass_hist) {
    const int row = blockIdx.x;
    FilteredRowState& st = states[row];
    const bool run_pass = (st.p_active == 1);
    if (!run_pass) return;
    __syncthreads();  // Ensure all warps observed st.p_active == 1 before tid 0 may update it.

    const int tid = threadIdx.x;
    constexpr int kBins = (PASS_IDX == 3) ? kRadixBins10 : kRadixBins11;
    unsigned long long* h = mass_hist + size_t(row) * kRadixBins11;

    if (tid == 0) {
        uint64_t rem_q = st.p_rem_q;
        bool resolved_early = false;
        if (PASS_IDX == 1) {
            uint64_t total_q = 0ULL;
            for (int b = 0; b < kBins; ++b) total_q += static_cast<uint64_t>(h[b]);
            st.total_q = total_q;
            if (total_q == 0ULL) {
                // Underflow fallback: keep single highest-logit token (matches CPU ref ids.resize(1)).
                st.p_active = 2;
                st.p_key = f32_to_ordered_u32(st.peak);
                st.p_tie_need = 1u;
                st.p_tie_max_id = INT_MAX;
                resolved_early = true;
            } else {
                rem_q = static_cast<uint64_t>(ceil(params->top_p * double(total_q)));
                if (rem_q < 1ULL) rem_q = 1ULL;
                if (rem_q > total_q) rem_q = total_q;
            }
        }
        if (!resolved_early) {
            uint64_t cum = 0ULL;
            uint32_t chosen = 0u;
            uint32_t last_nz = 0u;
            bool found = false;
            for (int b = kBins - 1; b >= 0; --b) {
                const uint64_t q = static_cast<uint64_t>(h[b]);
                if (q > 0ULL) last_nz = uint32_t(b);
                if (cum + q >= rem_q) {
                    chosen = uint32_t(b);
                    rem_q -= cum;
                    found = true;
                    break;
                }
                cum += q;
            }
            if (!found) {
                chosen = last_nz;
                rem_q = 1ULL;
            }
            if (PASS_IDX == 1) {
                st.p_prefix = chosen << 21;
                st.p_rem_q = rem_q;
            } else if (PASS_IDX == 2) {
                st.p_prefix |= (chosen << 10);
                st.p_rem_q = rem_q;
            } else {
                st.p_key = st.p_prefix | chosen;
                const float zp = ordered_u32_to_f32(st.p_key);
                const uint64_t q_tie = prob_to_fixed_q(double(zp), double(st.peak), params->temp);
                uint32_t need = 1u;
                if (q_tie > 0ULL) {
                    const uint64_t n64 = (rem_q + q_tie - 1ULL) / q_tie;
                    need = (n64 < 1ULL) ? 1u : (n64 > 0xFFFFFFFFULL ? 0xFFFFFFFFu : uint32_t(n64));
                }
                st.p_tie_need = need;
            }
        }
    }
    __syncthreads();
    for (int b = tid; b < kBins; b += 256) h[b] = 0ULL;
}

// Final Stage: Exact Philox Gumbel-Max over the surviving filtered support S.
template <typename TargetStateT, typename TreePlanT>
__global__ __launch_bounds__(256) void fg_gumbel_stage1(
    const float* __restrict__ x, GumbelHit* __restrict__ partials, int n, int offset,
    const TargetStateT* __restrict__ target_state, int head_base_offset,
    const TreePlanT* __restrict__ tree, const FilteredParams* __restrict__ params,
    const FilteredRowState* __restrict__ states) {
    const int row = blockIdx.x;
    const int part = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const FilteredRowState& st = states[row];
    const uint64_t abs_pos = static_cast<uint64_t>(
        target_state->pos + (tree ? int(tree->depth[row]) : (head_base_offset + row)));
    const uint64_t seed = params->seed;
    const double temp = params->temp;
    const int begin = static_cast<int>((int64_t(n) * part) / kParts);
    const int end = static_cast<int>((int64_t(n) * (part + 1)) / kParts);
    const size_t row_off = size_t(row) * size_t(n);

    GumbelHit best{-INFINITY, INT_MAX, 0};
    for (int i = begin + tid; i < end; i += 256) {
        const float z = load_softcap_f32(x, row_off + size_t(i));
        if (!isfinite(z)) continue;
        const uint32_t key = f32_to_ordered_u32(z);
        if (!row_passes_all(st, z, key, i)) continue;
        const double g = philox_gumbel_f64(seed, abs_pos, static_cast<uint32_t>(offset + i));
        const double sc = __dadd_rn(double(z), __dmul_rn(temp, g));
        best = gumbel_win_fg(best, {sc, offset + i, 0});
    }

    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const GumbelHit other{shfl_xor_f64_fg(best.score, j),
                              __shfl_xor_sync(0xffffffffu, best.id, j), 0};
        best = gumbel_win_fg(best, other);
    }
    __shared__ GumbelHit smem[8];
    if (lane == 0) smem[warp] = best;
    __syncthreads();
    if (tid < 8) {
        best = smem[tid];
        #pragma unroll
        for (int j = 4; j > 0; j >>= 1) {
            const GumbelHit other{shfl_xor_f64_fg(best.score, j, 0x000000ffu),
                                  __shfl_xor_sync(0x000000ffu, best.id, j), 0};
            best = gumbel_win_fg(best, other);
        }
        if (tid == 0) partials[row * kParts + part] = best;
    }
}

template <typename CandidateT>
__global__ __launch_bounds__(32) void fg_gumbel_merge(
    const GumbelHit* __restrict__ partials, CandidateT* __restrict__ hits) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    GumbelHit best = (lane < kParts) ? partials[row * kParts + lane]
                                     : GumbelHit{-INFINITY, INT_MAX, 0};
    #pragma unroll
    for (int j = 8; j > 0; j >>= 1) {
        const GumbelHit other{shfl_xor_f64_fg(best.score, j),
                              __shfl_xor_sync(0xffffffffu, best.id, j), 0};
        best = gumbel_win_fg(best, other);
    }
    if (lane == 0) {
        hits[row] = {static_cast<float>(best.score), best.id == INT_MAX ? 0 : best.id};
    }
}

// Launch the complete CUDA-Graph-safe exact filtered Gumbel-max sampler for m <= 16 rows (TP=1).
template <typename TargetStateT, typename TreePlanT, typename CandidateT>
inline void launch_filtered_gumbel_sample(
    const float* logits, int m, int n, int offset,
    const TargetStateT* target_state, int head_base_offset, const TreePlanT* tree,
    const FilteredParams* d_params, FilteredWorkspace ws,
    GumbelHit* partials, CandidateT* hits, cudaStream_t stream) {
    const dim3 grid(m, kParts);
    fg_peak_and_k1<<<grid, 256, 0, stream>>>(logits, n, d_params, ws.states, ws.cnt_hist);
    fg_resolve_k1<<<m, 256, 0, stream>>>(n, d_params, ws.states, ws.cnt_hist);
    fg_k_pass<2><<<grid, 256, 0, stream>>>(logits, n, ws.states, ws.cnt_hist);
    fg_resolve_k<2><<<m, 256, 0, stream>>>(ws.states, ws.cnt_hist);
    fg_k_pass<3><<<grid, 256, 0, stream>>>(logits, n, ws.states, ws.cnt_hist);
    fg_resolve_k<3><<<m, 256, 0, stream>>>(ws.states, ws.cnt_hist);
    fg_tie_part_count<0><<<grid, 256, 0, stream>>>(logits, n, ws.states);
    fg_tie_find_id<0><<<m, 256, 0, stream>>>(logits, n, ws.states);

    fg_p_pass<1><<<grid, 256, 0, stream>>>(logits, n, d_params, ws.states, ws.mass_hist);
    fg_resolve_p<1><<<m, 256, 0, stream>>>(d_params, ws.states, ws.mass_hist);
    fg_p_pass<2><<<grid, 256, 0, stream>>>(logits, n, d_params, ws.states, ws.mass_hist);
    fg_resolve_p<2><<<m, 256, 0, stream>>>(d_params, ws.states, ws.mass_hist);
    fg_p_pass<3><<<grid, 256, 0, stream>>>(logits, n, d_params, ws.states, ws.mass_hist);
    fg_resolve_p<3><<<m, 256, 0, stream>>>(d_params, ws.states, ws.mass_hist);
    fg_tie_part_count<1><<<grid, 256, 0, stream>>>(logits, n, ws.states);
    fg_tie_find_id<1><<<m, 256, 0, stream>>>(logits, n, ws.states);

    fg_gumbel_stage1<<<grid, 256, 0, stream>>>(
        logits, partials, n, offset, target_state, head_base_offset, tree, d_params, ws.states);
    fg_gumbel_merge<<<m, 32, 0, stream>>>(partials, hits);
}

#endif  // __CUDACC__

}  // namespace glimmer::sampling
