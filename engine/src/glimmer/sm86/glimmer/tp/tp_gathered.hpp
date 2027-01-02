// SPDX-License-Identifier: MIT
// Adapted in part from bpx03/QEngine (MIT); see notices/QENGINE-BPX03-MIT.txt.
#pragma once

#include "glimmer/draft/dflash_engine.hpp"
#include "glimmer/kernels/attn_int8.cuh"
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>

namespace glimmer::tp_gathered {

struct Shard1D {
    int offset;
    int count;
};

struct AttnShard {
    bool has_qkv;
    bool has_gate;
    int q_offset;
    int q_rows;
    int kv_offset;
    int kv_rows;
    int gate_offset;
    int gate_rows;
    int heads; // local query heads: 32 (TP1), 16 (TP2, TP3 ranks 0/2), or 0 (TP3 rank 1)
};

// Output-sharded full-K partition helpers for 1, 2, and 3 GPUs.
// Every linear projection retains full K on every card and shards only output
// rows (multiples of 128 for O/FFN, multiples of 64 for lm_head), eliminating
// cross-card reduction order drift so TP1, TP2, and TP3 produce identical bits.
inline Shard1D o_down_shard(int rank, int ng) {
    if (ng == 1) return {0, 6656};
    if (ng == 2) return {rank * 3328, 3328};
    // ng == 3: 2304 + 2176 + 2176 = 6656 (18*128 + 17*128 + 17*128)
    if (rank == 0) return {0, 2304};
    if (rank == 1) return {2304, 2176};
    return {4480, 2176};
}

inline Shard1D ffn_shard(int rank, int ng) {
    if (ng == 1) return {0, 19968};
    if (ng == 2) return {rank * 9984, 9984};
    // ng == 3: 6656 * 3 = 19968 (52*128 each)
    return {rank * 6656, 6656};
}

inline Shard1D head_shard(int rank, int ng) {
    if (ng == 1) return {0, 202048};
    if (ng == 2) {
        // 101056 + 100992 = 202048 (both multiples of 64)
        return rank == 0 ? Shard1D{0, 101056} : Shard1D{101056, 100992};
    }
    // ng == 3: 67392 + 67328 + 67328 = 202048 (all multiples of 64)
    if (rank == 0) return {0, 67392};
    if (rank == 1) return {67392, 67328};
    return {134720, 67328};
}

inline AttnShard attn_shard(int rank, int ng) {
    if (ng == 1) {
        return {true, true, 0, 4096, 0, 256, 0, 4096, 32};
    }
    if (ng == 2) {
        return {true, true, rank * 2048, 2048, rank * 128, 128, rank * 2048, 2048, 16};
    }
    // ng == 3: rank 0 owns KV head 0 (Q0, K0, V0), rank 2 owns KV head 1 (Q1, K1, V1),
    // rank 1 owns all 4096 attention gate rows and 0 KV cache bytes.
    if (rank == 0) return {true, false, 0, 2048, 0, 128, 0, 0, 16};
    if (rank == 1) return {false, true, 0, 0, 0, 0, 0, 4096, 0};
    return {true, false, 2048, 2048, 128, 128, 0, 0, 16};
}

struct GatheredBells;
struct GatheredCounters;

struct RankLink {
    int id = 0;
    int size = 1;
    bool peer = false;
    uint64_t timeout_cycles = 60000000000ULL;
    GatheredBells* bell[4]{};
    uint4* data[4]{};
    GatheredCounters* counter = nullptr;
};

class Group {
    RankLink ranks_[4]{};
    void* host_bell_[4]{};
    void* host_data_[4]{};
    int dev_[4]{};
    int count_ = 0;
    bool peer_ = false;

public:
    Group() = default;
    Group(const Group&) = delete;
    Group& operator=(const Group&) = delete;
    ~Group();

    bool init(const std::vector<int>& devices, bool allow_p2p);
    RankLink operator[](int i) const { return ranks_[i]; }
    bool direct() const noexcept { return peer_; }
    bool healthy() const;
    int size() const noexcept { return count_; }
};

struct alignas(16) GumbelItem {
    double score;
    int id;
    int pad;
};

// CUDA-Graph-safe BF16 row-wise all-gather across 2 or 3 ranks (P2P or mapped pinned host).
// local_src [rows, width_r] and full_dst [rows, sum(widths)] must be disjoint.
cudaError_t all_gather_bf16(RankLink link, const __nv_bfloat16* local_src,
                            __nv_bfloat16* full_dst, int rows,
                            int w0, int w1, int w2, cudaStream_t st);

// TP3 attention helpers:
// Ranks 0 and 2 compute ungated BF16 attention mean u_h = BF16(y / mass) [rows, 2048];
// Rank 1 computes BF16 gate sigmoid s = BF16(1 / (1 + exp(-g))) [rows, 4096];
// exchange_attn_tp3 joins them in a single 3-way exchange forming BF16(float(u) * float(s)).
cudaError_t compute_ungated_mean(const target::Means& means, __nv_bfloat16* out,
                                 int rows, cudaStream_t st);
cudaError_t compute_gate_sigmoid(const __nv_bfloat16* gate, __nv_bfloat16* out,
                                 int count, cudaStream_t st);
cudaError_t exchange_attn_tp3(RankLink link, const __nv_bfloat16* local_part,
                              __nv_bfloat16* full_out, int rows, cudaStream_t st);

// Exact candidate, FP64 Gumbel, and small-buffer (<= 8 KiB/rank) exchanges across 2 or 3 ranks.
cudaError_t merge_candidates(RankLink link, const draft::Candidate* local_in,
                             draft::Candidate* out, int rows, bool draft16, cudaStream_t st);
cudaError_t merge_gumbel(RankLink link, const GumbelItem* local_in,
                         draft::Candidate* out, int rows, cudaStream_t st);
cudaError_t all_gather_small(RankLink link, const void* local_src,
                             void* all_dst, size_t bytes, cudaStream_t st);

} // namespace glimmer::tp_gathered
