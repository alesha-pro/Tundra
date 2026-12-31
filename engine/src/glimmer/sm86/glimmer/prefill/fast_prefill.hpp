// SPDX-License-Identifier: MIT
// Adapted in part from bpx03/QEngine (MIT); see notices/QENGINE-BPX03-MIT.txt.
#pragma once

#include "glimmer/kernels/attn_int8.cuh"
#include "glimmer/kernels/linear.cuh"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <vector>

namespace glimmer::prefill {

// Opt-in INT8 / W4A8 Tensor Core wide prefill executor for tiled GGUF weights on SM86.
// Combines warp-specialized fused GGUF-to-IMMA kernels for medium widths (17..256 rows)
// with persistent mbarrier W4A8 and W8A8 M128xN128 Tensor Core kernels for wide prefill
// windows (257..2048 rows), leaving M <= 16 decode untouched.
struct FastPrefill {
    static constexpr int kMaxRows = 2048;

    explicit FastPrefill(cudaStream_t st = nullptr);
    ~FastPrefill();

    FastPrefill(const FastPrefill&) = delete;
    FastPrefill& operator=(const FastPrefill&) = delete;

    bool can_run(const linear::Job& j) const noexcept;

    void run(const linear::Job& j, void* scratch, size_t bytes, cudaStream_t st);

    void run_multi(const linear::bf* x, int m, const linear::Weight* w,
                   linear::bf* const* out, int count,
                   void* scratch, size_t bytes, cudaStream_t st);

    void norm(int m, linear::bf* res, const linear::bf* branch,
              const linear::bf* post, const linear::bf* pre,
              linear::bf* x, bool last,
              void* scratch, size_t bytes, cudaStream_t st,
              bool write_out = true);

    void gather(int m, const target::Means& a, const linear::bf* gate,
                linear::bf* x, void* scratch, size_t bytes, cudaStream_t st,
                bool write_out = true);

    void gather_slice(int total_m, int row_offset, int sub_m,
                      const target::Means& a, const linear::bf* gate,
                      linear::bf* x_sub, bool write_out,
                      void* scratch, size_t bytes, cudaStream_t st);

    void forget() noexcept {
        ready_ = nullptr;
        rows_ = 0;
        ready_blocks_ = 0;
        ready_offset_ = 0;
        ready_per_row_ = false;
    }

    void set_w4_cache_budget(size_t max_bytes) noexcept;

    size_t fixed_vram_bytes() const noexcept {
        return slab_bytes_ + meta_bytes_ + (part_ws_ ? (8ULL << 20) : 0) +
               (ctr_ ? (2560 * sizeof(unsigned)) : 0) + panel_bytes_;
    }

    size_t w4_cache_used_bytes() const noexcept {
        return w4_cache_used_;
    }

private:
    struct W4CacheEntry {
        const uint8_t* codes[4]{};
        int types[4]{};
        int rows[4]{};
        int count = 0;
        int pairs = 0;
        int blocks = 0;
        bool swiglu = false;
        size_t bytes = 0;
        uint4* slab = nullptr;
        float2* meta = nullptr;
    };

    void* ensure_panel_workspace(void* scratch, size_t scratch_bytes, size_t needed);
    void ensure_mbar_workspace(cudaStream_t st);
    const W4CacheEntry* lookup_or_cache_w4(const void* parts_ptr, int count,
                                           int pairs, int blocks,
                                           const void* spec_ptr, int total_vtiles,
                                           bool swiglu, cudaStream_t st);
    void run_w4_linear(const void* panel_ptr, int m, int blocks,
                       const void* parts_ptr, int count, cudaStream_t st);

    int device_ = 0;
    const linear::bf* ready_ = nullptr;
    int rows_ = 0;
    int ready_blocks_ = 0;
    size_t ready_offset_ = 0;
    bool ready_per_row_ = false;

    void* panel_buf_ = nullptr;
    size_t panel_bytes_ = 0;

    uint4* w_slab_ = nullptr;
    float2* w_meta_ = nullptr;
    size_t slab_bytes_ = 0;
    size_t meta_bytes_ = 0;
    float4* part_ws_ = nullptr;
    unsigned* ctr_ = nullptr;

    size_t w4_cache_budget_ = 0;
    size_t w4_cache_limit_ = 0;
    size_t w4_cache_used_ = 0;
    bool w4_cache_probed_ = false;
    bool has_w4_cache_limit_ = false;
    std::vector<W4CacheEntry> w4_cache_;
};

} // namespace glimmer::prefill
