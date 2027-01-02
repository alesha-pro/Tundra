// SPDX-License-Identifier: MIT
#pragma once
// Production CUDA kernels for unfiltered Gumbel-Max sampling (stage 1, shard merge,
// pair merge, gathered merge) and wide-prefill position initialization.
// Shared directly between runner/glimmer_runner.cu and CUDA unit tests so all
// regression tests hit the exact production kernels.

#include "glimmer/draft/dflash_engine.hpp"
#include "glimmer/target/target_engine.hpp"
#include "glimmer/tp/tp_gathered.hpp"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>

namespace glimmer::runner_kernels {

struct GumbelParams {
    uint64_t seed;
    double temp;
};

struct alignas(16) GumbelHit {
    double score;
    int id;
    int pad;
};

// Canonicalize raw FP32 logit through BF16 + logit_scale + softcap(20), excluding NaN
// and normalizing -0.0f -> +0.0f identically to filtered_gumbel.cuh.
__device__ __forceinline__ bool canonical_softcap_logit(float raw, float& z_out) {
    if (isnan(raw)) return false;
    const float v = __bfloat162float(__float2bfloat16_rn(raw)) * 0.19611613513818404f;
    if (isnan(v)) return false;
    float z = 20.0f * tanhf(v / 20.0f);
    if (isnan(z)) return false;
    if (z == 0.0f) z = 0.0f;
    z_out = z;
    return true;
}

// Strict total order on GumbelHit: excludes sentinel (id == INT_MAX) and NaN scores
// deterministically regardless of operand order; higher FP64 score wins, ties broken by lower ID.
__device__ __forceinline__ GumbelHit gumbel_win(GumbelHit a, GumbelHit b) {
    const bool a_ok = (a.id != INT_MAX) && !isnan(a.score);
    const bool b_ok = (b.id != INT_MAX) && !isnan(b.score);
    if (!a_ok) return b_ok ? b : GumbelHit{-INFINITY, INT_MAX, 0};
    if (!b_ok) return a;
    return (a.score > b.score || (a.score == b.score && a.id < b.id)) ? a : b;
}

__device__ __forceinline__ double shfl_xor_f64(double x, int delta, unsigned mask = 0xffffffffu) {
    int lo = __double2loint(x);
    int hi = __double2hiint(x);
    lo = __shfl_xor_sync(mask, lo, delta);
    hi = __shfl_xor_sync(mask, hi, delta);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ double philox_gumbel_f64(uint64_t seed, uint64_t abs_pos, uint32_t vocab_id) {
    uint32_t c0 = vocab_id;
    uint32_t c1 = static_cast<uint32_t>(abs_pos);
    uint32_t c2 = static_cast<uint32_t>(abs_pos >> 32);
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        uint64_t p0 = uint64_t(0xD2511F53u) * uint64_t(c0);
        uint64_t p1 = uint64_t(0xCD9E8D57u) * uint64_t(c2);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    uint64_t bits53 = (uint64_t(c0) << 21) | (uint64_t(c1) >> 11);
    double u = (double(bits53) + 0.5) * 0x1.0p-53;
    if (u >= 1.0) u = 0x1.fffffffffffffp-1;
    return -log(-log(u));
}

// Finalize sentinel (all-NaN / empty row) to deterministic ID 0 (matching filtered_gumbel.cuh).
__device__ __forceinline__ glimmer::draft::Candidate finalize_gumbel_candidate(GumbelHit best) {
    if (best.id == INT_MAX || isnan(best.score)) {
        return {-INFINITY, 0};
    }
    return {static_cast<float>(best.score), best.id};
}

__global__ void gumbel_sample_stage1(const float* x, GumbelHit* partials, int n, int offset,
                                     const glimmer::target::State* target_state, int head_base_offset,
                                     const glimmer::draft::TreePlan* tree, const GumbelParams* params) {
    const int row = blockIdx.x;
    const int part = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t abs_pos = static_cast<uint64_t>(
        target_state->pos + (tree ? int(tree->depth[row]) : (head_base_offset + row)));
    const uint64_t seed = params->seed;
    const double temp = params->temp;
    const int begin = static_cast<int>((int64_t(n) * part) / 16);
    const int end = static_cast<int>((int64_t(n) * (part + 1)) / 16);
    GumbelHit best{-INFINITY, INT_MAX, 0};
    for (int i = begin + tid; i < end; i += 256) {
        float zf = 0.0f;
        if (!canonical_softcap_logit(x[size_t(row) * size_t(n) + size_t(i)], zf)) continue;
        const double z = static_cast<double>(zf);
        const double g = philox_gumbel_f64(seed, abs_pos, static_cast<uint32_t>(offset + i));
        const double sc = __dadd_rn(z, __dmul_rn(temp, g));
        best = gumbel_win(best, {sc, offset + i, 0});
    }
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        GumbelHit other{shfl_xor_f64(best.score, j, 0xffffffffu),
                        __shfl_xor_sync(0xffffffffu, best.id, j), 0};
        best = gumbel_win(best, other);
    }
    __shared__ GumbelHit smem[8];
    if (lane == 0) smem[warp] = best;
    __syncthreads();
    if (tid < 8) {
        best = smem[tid];
        #pragma unroll
        for (int j = 4; j > 0; j >>= 1) {
            GumbelHit other{shfl_xor_f64(best.score, j, 0xffu),
                            __shfl_xor_sync(0xffu, best.id, j), 0};
            best = gumbel_win(best, other);
        }
        if (tid == 0) partials[row * 16 + part] = best;
    }
}

__global__ void gumbel_sample_merge(const GumbelHit* partials, glimmer::draft::Candidate* hits,
                                    glimmer::tp_gathered::GumbelItem* best_out = nullptr) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    GumbelHit best = (lane < 16) ? partials[row * 16 + lane] : GumbelHit{-INFINITY, INT_MAX, 0};
    #pragma unroll
    for (int j = 8; j > 0; j >>= 1) {
        GumbelHit other{shfl_xor_f64(best.score, j, 0xffffffffu),
                        __shfl_xor_sync(0xffffffffu, best.id, j), 0};
        best = gumbel_win(best, other);
    }
    if (lane == 0) {
        if (best_out) {
            // Preserve raw sentinel (id == INT_MAX) until final cross-rank merge.
            best_out[row] = {best.score, best.id, 0};
            hits[row] = {static_cast<float>(best.score), best.id};
        } else {
            hits[row] = finalize_gumbel_candidate(best);
        }
    }
}

__global__ void merge_gumbel_pair(const glimmer::tp_gathered::GumbelItem* local,
                                  const glimmer::tp_gathered::GumbelItem* peer,
                                  glimmer::draft::Candidate* hits, int rows) {
    const int r = int(threadIdx.x);
    if (r >= rows) return;
    const auto a = local[r], b = peer[r];
    const GumbelHit best = gumbel_win({a.score, a.id, 0}, {b.score, b.id, 0});
    hits[r] = finalize_gumbel_candidate(best);
}

__global__ void merge_gumbel_gathered(const glimmer::tp_gathered::GumbelItem* all, int ranks,
                                      glimmer::draft::Candidate* hits, int rows) {
    const int r = int(threadIdx.x);
    if (r >= rows) return;
    GumbelHit best{-INFINITY, INT_MAX, 0};
    for (int p = 0; p < ranks; ++p) {
        const auto a = all[size_t(p) * size_t(rows) + size_t(r)];
        best = gumbel_win(best, {a.score, a.id, 0});
    }
    hits[r] = finalize_gumbel_candidate(best);
}

// P1-5: Wide-prefill position initialization without inter-warp race on s->pos.
// Thread 0 snapshots s->pos into shared memory, synchronizes all warps before computing
// d_sub_pos[0..num_sub-1], and synchronizes before updating s->pos.
constexpr int kMaxWideSubs = glimmer::draft::W / 16;
__global__ void init_wide_prefill_pos(glimmer::target::State* s, int rows, int sub_step,
                                      int num_sub, int allocation, int* d_sub_pos) {
    __shared__ int base_pos;
    const int tid = int(threadIdx.x);
    if (tid == 0) base_pos = s->pos;
    __syncthreads();
    const int base = base_pos;
    if (tid < num_sub) d_sub_pos[tid] = base + tid * sub_step;
    __syncthreads();
    if (tid == 0) {
        if (base + rows > allocation) s->error = 1;
        else s->pos = base + rows;
        s->pending = 0;
    }
}

} // namespace glimmer::runner_kernels
