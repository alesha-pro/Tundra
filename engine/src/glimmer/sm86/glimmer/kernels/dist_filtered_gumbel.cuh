// SPDX-License-Identifier: MIT
// Distributed GPU-native exact filtered Philox Gumbel-max sampler (0 < top_k <= 64,
// min_p, 44-bit fixed-point top_p) for multi-GPU CUDA-Graph speculative verification.
//
// Each rank extracts its exact local top-64 (by softcapped FP32 logit descending,
// then global token ID ascending), exchanges those 64 candidates per row strictly
// within the unique vocab-sharded ranks of one stage (never across pipeline stages),
// and runs an identical deterministic global reduction (top_k -> peak -> min_p ->
// 44-bit fixed-point top_p -> Philox4x32-10 FP64 Gumbel-Max).
//
// Bit-exact with 1x filtered_gumbel.cuh for all 0 < top_k <= 64 across arbitrary
// disjoint vocab shard layouts.
#pragma once

#include "filtered_gumbel.cuh"

namespace glimmer::sampling {

inline constexpr int kDistTopKMax = 64;
inline constexpr int kDistParts = 16;

struct alignas(8) TopKCand {
    float z;
    int id;
};

static_assert(sizeof(TopKCand) == 8, "TopKCand must be 8 bytes");
static_assert((kMaxRows * kDistTopKMax * sizeof(TopKCand)) == 8192,
              "M=16, K=64 TopKCand payload must be 8192 bytes");

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
bool topk_cand_better(TopKCand a, TopKCand b) {
    return (a.z > b.z) || (a.z == b.z && a.id < b.id);
}

#ifdef __CUDACC__

template <int N>
__device__ __forceinline__ void bitonic_sort_desc(TopKCand* sh, int tid) {
    // Requires blockDim.x == N / 2 and N a power of two.
    // Sorts sh[0..N-1] descending by topk_cand_better (best at sh[0]).
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ix = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            const int iy = ix | j;
            const bool desc = ((ix & k) == 0);
            const TopKCand va = sh[ix];
            const TopKCand vb = sh[iy];
            const bool a_better = topk_cand_better(va, vb);
            if (desc ? !a_better : a_better) {
                sh[ix] = vb;
                sh[iy] = va;
            }
            __syncthreads();
        }
    }
}

// Stage 1: Partitioned local top-64 extraction per (row, partition).
// Grid: (m, kDistParts), Block: 256 threads.
__global__ __launch_bounds__(256) void dist_fg_local_topk_stage1(
    const float* __restrict__ x, int n, int offset,
    TopKCand* __restrict__ partials) {
    const int row = int(blockIdx.x);
    const int part = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ TopKCand sh_buf[512];
    __shared__ uint32_t sh_warp_cnt[8];
    __shared__ uint32_t sh_warp_off[8];
    __shared__ uint32_t sh_cnt;
    __shared__ uint32_t sh_chunk_base;
    __shared__ TopKCand sh_thresh;

    const TopKCand kSentinel{-INFINITY, INT_MAX};
    sh_buf[tid] = kSentinel;
    sh_buf[tid + 256] = kSentinel;
    if (tid == 0) {
        sh_cnt = 0u;
        sh_thresh = kSentinel;
    }
    __syncthreads();

    const int begin = static_cast<int>((int64_t(n) * part) / kDistParts);
    const int end = static_cast<int>((int64_t(n) * (part + 1)) / kDistParts);
    const size_t row_off = size_t(row) * size_t(n);

    for (int base = begin; base < end; base += 256) {
        const int i = base + tid;
        TopKCand cand = kSentinel;
        bool pass = false;
        if (i < end) {
            const float z = load_softcap_f32(x, row_off + size_t(i));
            if (isfinite(z)) {
                cand = TopKCand{z, offset + i};
                pass = topk_cand_better(cand, sh_thresh);
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, pass);
        if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
        __syncthreads();

        if (tid == 0) {
            uint32_t sum = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t c = sh_warp_cnt[w];
                sh_warp_off[w] = sum;
                sum += c;
            }
            sh_chunk_base = sh_cnt;
            sh_cnt += sum;
        }
        __syncthreads();

        if (pass) {
            const uint32_t lower = (lane == 0) ? 0u : ((1u << lane) - 1u);
            const uint32_t pos = sh_chunk_base + sh_warp_off[warp] + __popc(mask & lower);
            sh_buf[pos] = cand;
        }
        __syncthreads();

        if (sh_cnt > 256u) {
            bitonic_sort_desc<512>(sh_buf, tid);
            if (tid >= kDistTopKMax) sh_buf[tid] = kSentinel;
            sh_buf[tid + 256] = kSentinel;
            if (tid == 0) {
                sh_cnt = kDistTopKMax;
                sh_thresh = sh_buf[kDistTopKMax - 1];
            }
            __syncthreads();
        }
    }

    if (sh_cnt > 0u) {
        bitonic_sort_desc<512>(sh_buf, tid);
    }
    if (tid < kDistTopKMax) {
        partials[(size_t(row) * kDistParts + size_t(part)) * kDistTopKMax + size_t(tid)] = sh_buf[tid];
    }
}

// Stage 2: Merge 16 partition top-64 lists (1024 elements) into one exact local top-64 per row.
// Grid: m, Block: 512 threads.
__global__ __launch_bounds__(512) void dist_fg_local_topk_stage2(
    const TopKCand* __restrict__ partials, TopKCand* __restrict__ local_topk) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ TopKCand sh[kDistParts * kDistTopKMax];

    const size_t base = size_t(row) * (kDistParts * kDistTopKMax);
    sh[tid] = partials[base + size_t(tid)];
    sh[tid + 512] = partials[base + size_t(tid + 512)];
    __syncthreads();

    bitonic_sort_desc<1024>(sh, tid);
    if (tid < kDistTopKMax) {
        local_topk[size_t(row) * kDistTopKMax + size_t(tid)] = sh[tid];
    }
}

// Shared device helper: sort 256 candidates (<= 4 ranks x 64) -> apply top_k -> peak ->
// min_p -> 44-bit fixed-point top_p -> Philox4x32-10 FP64 Gumbel-Max -> hits[row].
template <typename TargetStateT, typename TreePlanT, typename CandidateT>
__device__ __forceinline__ void dist_fg_reduce_and_sample(
    TopKCand* sh, int tid, int row,
    const TargetStateT* __restrict__ target_state, int head_base_offset,
    const TreePlanT* __restrict__ tree, const FilteredParams* __restrict__ params,
    CandidateT* __restrict__ hits) {
    __shared__ uint64_t sh_qv[kDistTopKMax];
    __shared__ int sh_keep;
    __shared__ GumbelHit sh_win[2];

    bitonic_sort_desc<256>(sh, tid);

    if (tid == 0) {
        const int req_k = params->top_k;
        const int k_cap = (req_k > 0 && req_k < kDistTopKMax) ? req_k : kDistTopKMax;
        int count = 0;
        for (int i = 0; i < k_cap; ++i) {
            if (isfinite(sh[i].z) && sh[i].id != INT_MAX) ++count;
            else break;
        }
        if (count == 0) {
            sh_keep = 0;
        } else {
            const double peak = double(sh[0].z);
            if (params->min_p > 0.0) {
                const double cutoff = peak + params->temp * log(params->min_p);
                int m_keep = 0;
                for (int i = 0; i < count; ++i) {
                    if (double(sh[i].z) >= cutoff) ++m_keep;
                    else break;
                }
                count = (m_keep > 0) ? m_keep : 1;
            }
            if (params->top_p < 1.0 && count > 1) {
                uint64_t total_q = 0ULL;
                for (int i = 0; i < count; ++i) {
                    const uint64_t q = prob_to_fixed_q(double(sh[i].z), peak, params->temp);
                    sh_qv[i] = q;
                    total_q += q;
                }
                if (total_q > 0ULL) {
                    uint64_t target_q = static_cast<uint64_t>(ceil(params->top_p * double(total_q)));
                    if (target_q < 1ULL) target_q = 1ULL;
                    if (target_q > total_q) target_q = total_q;
                    uint64_t cum = 0ULL;
                    int p_keep = count;
                    for (int i = 0; i < count; ++i) {
                        cum += sh_qv[i];
                        if (cum >= target_q) {
                            p_keep = i + 1;
                            break;
                        }
                    }
                    count = p_keep;
                } else {
                    count = 1;
                }
            }
            sh_keep = count;
        }
    }
    __syncthreads();

    if (tid < kDistTopKMax) {
        GumbelHit best{-INFINITY, INT_MAX, 0};
        if (tid < sh_keep) {
            const uint64_t abs_pos = static_cast<uint64_t>(
                target_state->pos + (tree ? int(tree->depth[row]) : (head_base_offset + row)));
            const TopKCand c = sh[tid];
            const double g = philox_gumbel_f64(params->seed, abs_pos, static_cast<uint32_t>(c.id));
            const double sc = __dadd_rn(double(c.z), __dmul_rn(params->temp, g));
            best = {sc, c.id, 0};
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const GumbelHit other{shfl_xor_f64_fg(best.score, d),
                                  __shfl_xor_sync(0xffffffffu, best.id, d), 0};
            best = gumbel_win_fg(best, other);
        }
        if ((tid & 31) == 0) sh_win[tid >> 5] = best;
    }
    __syncthreads();

    if (tid == 0) {
        const GumbelHit win = gumbel_win_fg(sh_win[0], sh_win[1]);
        hits[row] = {static_cast<float>(win.score), win.id == INT_MAX ? 0 : win.id};
    }
}

// Stage 3A: Pair reduction for 2-rank native SPMD exchange (local[m, 64] + peer[m, 64]).
// Grid: m, Block: 128 threads.
template <typename TargetStateT, typename TreePlanT, typename CandidateT>
__global__ __launch_bounds__(128) void dist_fg_global_sample_pair_kernel(
    const TopKCand* __restrict__ local_topk, const TopKCand* __restrict__ peer_topk,
    const TargetStateT* __restrict__ target_state, int head_base_offset,
    const TreePlanT* __restrict__ tree, const FilteredParams* __restrict__ params,
    CandidateT* __restrict__ hits) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ TopKCand sh[256];

    const size_t off = size_t(row) * kDistTopKMax;
    if (tid < kDistTopKMax) {
        sh[tid] = local_topk[off + size_t(tid)];
    } else {
        sh[tid] = peer_topk[off + size_t(tid - kDistTopKMax)];
    }
    sh[tid + 128] = TopKCand{-INFINITY, INT_MAX};
    __syncthreads();

    dist_fg_reduce_and_sample(sh, tid, row, target_state, head_base_offset, tree, params, hits);
}

// Stage 3B: General gathered reduction for R in {1, 2, 3, 4} ranks.
// all_topk layout: rank-major [R][m][64].
// Grid: m, Block: 128 threads.
template <typename TargetStateT, typename TreePlanT, typename CandidateT>
__global__ __launch_bounds__(128) void dist_fg_global_sample_gathered_kernel(
    const TopKCand* __restrict__ all_topk, int num_ranks, int m,
    const TargetStateT* __restrict__ target_state, int head_base_offset,
    const TreePlanT* __restrict__ tree, const FilteredParams* __restrict__ params,
    CandidateT* __restrict__ hits) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ TopKCand sh[256];

    const TopKCand kSentinel{-INFINITY, INT_MAX};
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int idx = tid + step * 128;
        const int r = idx >> 6;
        const int c = idx & 63;
        sh[idx] = (r < num_ranks)
            ? all_topk[(size_t(r) * size_t(m) + size_t(row)) * kDistTopKMax + size_t(c)]
            : kSentinel;
    }
    __syncthreads();

    dist_fg_reduce_and_sample(sh, tid, row, target_state, head_base_offset, tree, params, hits);
}

inline void launch_dist_filtered_local_topk(
    const float* logits, int m, int n, int offset,
    TopKCand* partials, TopKCand* local_topk, cudaStream_t stream) {
    const dim3 grid1(m, kDistParts);
    dist_fg_local_topk_stage1<<<grid1, 256, 0, stream>>>(logits, n, offset, partials);
    dist_fg_local_topk_stage2<<<m, 512, 0, stream>>>(partials, local_topk);
}

template <typename TargetStateT, typename TreePlanT, typename CandidateT>
inline void launch_dist_filtered_global_pair(
    const TopKCand* local_topk, const TopKCand* peer_topk, int m,
    const TargetStateT* target_state, int head_base_offset, const TreePlanT* tree,
    const FilteredParams* d_params, CandidateT* hits, cudaStream_t stream) {
    dist_fg_global_sample_pair_kernel<<<m, 128, 0, stream>>>(
        local_topk, peer_topk, target_state, head_base_offset, tree, d_params, hits);
}

template <typename TargetStateT, typename TreePlanT, typename CandidateT>
inline void launch_dist_filtered_global_gathered(
    const TopKCand* all_topk, int num_ranks, int m,
    const TargetStateT* target_state, int head_base_offset, const TreePlanT* tree,
    const FilteredParams* d_params, CandidateT* hits, cudaStream_t stream) {
    dist_fg_global_sample_gathered_kernel<<<m, 128, 0, stream>>>(
        all_topk, num_ranks, m, target_state, head_base_offset, tree, d_params, hits);
}

#endif  // __CUDACC__

}  // namespace glimmer::sampling
