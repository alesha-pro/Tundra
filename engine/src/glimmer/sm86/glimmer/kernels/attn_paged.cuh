// SPDX-License-Identifier: MIT
// Adapted in part from bpx03/QEngine (MIT); see notices/QENGINE-BPX03-MIT.txt.
#pragma once

#include "glimmer/kernels/attn_int8.cuh"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace glimmer::target {

constexpr int kPageTokens = 512;
constexpr int kBlocksPerPage = kPageTokens / 32; // 16 KVBlocks per 512-token page
constexpr int kGlobalLayers = 13;
constexpr int kLocalLayers = 39;
constexpr int kPagedMaxSegs = 24;

// Position-anchored segment tile count (in 64-token key tiles).
// Depends solely on (global, pos) so a row produces identical bits whether
// evaluated alone (M=1), in a multi-slot batch (M=2..16), or in prefill.
__host__ __device__ inline int seg_tiles(bool global, int pos) {
    if (!global) return 4;
    const int t = (pos / 64 + 20) / 20;
    return t > 4 ? t : 4;
}

__host__ __device__ inline int seg_num_splits(bool global, int pos) {
    const int seg_len = seg_tiles(global, pos) * 64;
    const int low = global ? 0 : (pos - (window - 1) > 0 ? pos - (window - 1) : 0);
    const int base = (low / seg_len) * seg_len;
    const int end = pos + 1;
    return (end - base + seg_len - 1) / seg_len;
}

struct PagedKvView {
    void* global_pool = nullptr;         // [total_pages, kGlobalLayers, kBlocksPerPage * groups]
    void* local_pool = nullptr;          // [max_slots, kLocalLayers, (ring8 / 32) * groups]
    const int32_t* page_tables = nullptr; // [max_slots, max_pages_per_slot]
    int total_pages = 0;
    int max_slots = 0;
    int max_pages_per_slot = 0;
    int groups = 2;                      // local KV heads on this rank (2 on TP1, 1 on TP2/TP3)
    bool packed_global = false;          // true -> KVPacked on global layers, false -> KVBlock
};

struct PagedSubRun {
    int row_begin;
    int row_count;
    int max_segs;
};

// Partition a batch of (slot, pos) pairs into sub-runs that share the same
// slot, seg_tiles(global, pos), and local-window segment origin so multi-row
// CTAs can share staged 64-key tiles while preserving exact per-row rounding.
std::vector<PagedSubRun> build_paged_subruns(bool global, int rows,
                                             const int* h_row_slot,
                                             const int* h_row_pos);

// Paged 8-bit Tensor Core attention with per-row seg_tiles(global, pos).
// Supports heads == 32 (2 KV groups) and heads == 16 (1 KV group).
// When gate == nullptr and gather_all != nullptr (TP3 attention ranks 0 & 2),
// gather_all consumes the final Means records directly without applying a gate.
void paged_attention8(const PagedKvView& kv, int layer, int heads, int rows,
                      const int* d_row_slot, const int* d_row_pos,
                      const std::vector<PagedSubRun>& subruns,
                      B* q, const B* k, const B* v, const B* gate, B* out,
                      Mean* scratch_means, size_t max_means,
                      cudaStream_t st, const Gather& gather_all = nullptr);

// Save or restore the local 39-layer SWA ring blocks covering [pos_begin, pos_end)
// for prefix-cache snapshots on 512-token page boundaries.
size_t paged_local_page_snapshot_bytes(int groups);
void copy_paged_local_page_snapshot(const PagedKvView& kv, int slot, int page_start_pos,
                                    void* host_buf, bool to_device, cudaStream_t st);

} // namespace glimmer::target
