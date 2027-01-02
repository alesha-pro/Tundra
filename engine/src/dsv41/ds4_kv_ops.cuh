// SPDX-License-Identifier: MIT
// Keep the native entry points (including Metal, HIP and SYCL) independent
// of the optional CUDA codecs. The layout is fixed for a model's lifetime.
#pragma once
#include "ds4_kernels.cuh"
#include "ds4_kv.hpp"

namespace strata::ds4::cache {
static_assert(kKvFp8 == ds4::kKvFp8 && kKvFp4 == ds4::kKvFp4 &&
              kKvFp4p == ds4::kKvFp4p && kKvBf16 == ds4::kKvBf16);
static_assert(kv_row_bytes(kKvFp8, 512) == ds4::kv_row_bytes(kKvFp8, 512) &&
              kv_row_bytes(kKvFp4, 512) == ds4::kv_row_bytes(kKvFp4, 512) &&
              kv_row_bytes(kKvFp4p, 128) == ds4::kv_row_bytes(kKvFp4p, 128));

#ifdef STRATA_DS4_KV_CUDA
constexpr bool selectable = true;
#else
constexpr bool selectable = false;
#endif

void pack(const float*, int, int, long long, const Finish&, cudaStream_t);
void score(const float*, const float*, const void*, int, int, int, const int*, int, int,
           const Rows&, float*, long long, cudaStream_t, int);
void attend(const float*, const uint16_t*, const void*, const int*, int, const AttnRows&, const float*,
            int, int, float, float*, cudaStream_t, int);
void read_ring(const uint8_t*, uint16_t*, int64_t, int, int, cudaStream_t, int);
void write_ring(uint8_t*, int64_t, int, int, int, cudaStream_t, uint8_t*, const Finish&);
void restore(const RingBatch&, int64_t, int, int, int, size_t, cudaStream_t);

inline void finish(float* x, int n, int d, long long stride, const Finish& f, cudaStream_t s) {
    if constexpr (selectable) {
        if (f.pdst && (f.quant == kKvBf16 || f.quant >= kKvQ8))
            return pack(x, n, d, stride, f, s);
    }
    ds4::finish(x, n, d, stride, f, s);
}

inline void index_score(const float* q, const float* w, const void* k, int h, int d, int t, int n,
                        const int* cand, int cs, int blk, const Rows& r, float* out, long long os,
                        cudaStream_t s, int fmt) {
    if constexpr (selectable) {
        if (fmt != kKvFp4p && fmt != kKvBf16)
            return score(q, w, k, h, t, n, cand, cs, blk, r, out, os, s, fmt);
    }
    ds4::index_score(q, w, k, h, d, t, n, cand, cs, blk, r, out, os, s, fmt);
}

inline void sparse_attn(const float* q, const uint16_t* win, const void* ckv, const int* sel, int ss,
                        const AttnRows& a, const float* sink, int h, int d, int t, float scale, float* out,
                        cudaStream_t s, int fmt, int group = 0, const AttnScratch* scr = nullptr,
                        const Finish* fin = nullptr, bool* fin_done = nullptr) {
    if (fin_done != nullptr) *fin_done = false;
    if constexpr (selectable) {
        if (fmt != kKvFp4 && fmt != kKvBf16)
            return attend(q, win, ckv, sel, ss, a, sink, h, t, scale, out, s, fmt);
    }
    ds4::sparse_attn(q, win, ckv, sel, ss, a, sink, h, d, t, scale, out, s, fmt, group, scr, fin, fin_done);
}

inline void ring_to_ext(const uint8_t* ring, uint16_t* ext, int64_t p, int n, int d, cudaStream_t s, int fmt) {
    if constexpr (selectable) {
        if (fmt != kKvFp8) return read_ring(ring, ext, p, n, d, s, fmt);
    }
    ds4::ring_to_ext(ring, ext, p, n, d, s);
}

inline void ext_to_ring(const uint16_t* ext, uint8_t* ring, int64_t p, int n, int t, int d, cudaStream_t s,
                        uint8_t* backup, const Finish* f) {
    if constexpr (selectable) {
        if (f->pdst) return write_ring(ring, p, n, t, d, s, backup, *f);
    }
    ds4::ext_to_ring(ext, ring, p, n, t, d, s, backup);
}

inline void ring_restore_batch(const RingBatch& b, int64_t p, int n, int keep, int t, int d, cudaStream_t s, int fmt) {
    if constexpr (selectable) {
        if (fmt != kKvFp8) return restore(b, p, n, keep, t, kv_row_bytes(fmt, d), s);
    }
    ds4::ring_restore_batch(b, p, n, keep, t, d, s);
}

inline void ring_restore(uint8_t* ring, const uint8_t* bak, int64_t p, int n, int keep, int t, int d,
                         cudaStream_t s, int fmt) {
    if constexpr (selectable) {
        if (fmt != kKvFp8) {
            RingBatch b;
            b.n = 1;
            b.ring[0] = ring;
            b.bak[0] = bak;
            return restore(b, p, n, keep, t, kv_row_bytes(fmt, d), s);
        }
    }
    ds4::ring_restore(ring, bak, p, n, keep, t, d, s);
}
} // namespace strata::ds4::cache
