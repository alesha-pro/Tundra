// SPDX-License-Identifier: MIT
// Wide 256x8 router + flat FrostTileDesc worklist builder (T = 1..512 rows).
// Single-CTA CUDA-Graph-safe kernel with atomic error publication and
// cardinality-binned tile emission (S1 / J1 / J2 / J4) for SM86 FROST MoE.
#include "strata/kernels/route_plan_wide.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int kWideNE    = kRoutePlanWideExperts;
constexpr int kWideK     = kRoutePlanWideTopK;
constexpr int kWideV     = kWideNE / 32;
constexpr int kWideMaxN  = kRoutePlanWideMaxEntries;
constexpr int kWideWarps = 16;
constexpr int kWideThr   = kWideWarps * 32;

std::atomic<int> g_wide_policy{-1};

FrostWidePolicy resolve_policy_host(FrostWidePolicy requested) noexcept {
    FrostWidePolicy p =
        (requested == FrostWidePolicy::kAuto) ? frost_wide_policy() : requested;
    if (p == FrostWidePolicy::kAuto) {
        return FrostWidePolicy::kUnifiedJ124;
    }
    return p;
}

uint32_t resolve_plan_flags_host(uint32_t flags, bool& valid) noexcept {
    const uint32_t allowed = kWorklistPolicyMask | kWorklistActFormatMask | kWorklistAuto;
    if ((flags & ~allowed) != 0u) {
        valid = false;
        return 0u;
    }
    const uint32_t fmt_bits = flags & kWorklistActFormatMask;
    if (fmt_bits == kWorklistActFormatMask) {
        valid = false;
        return 0u;
    }
    uint32_t pol_bits = flags & kWorklistPolicyMask;
    if ((flags & kWorklistAuto) != 0u) {
        if (pol_bits != 0u) {
            valid = false;
            return 0u;
        }
        pol_bits = frost_worklist_flags_for_policy(FrostWidePolicy::kAuto);
    } else if (pol_bits == kWorklistPolicyMask) {
        valid = false;
        return 0u;
    }
    valid = true;
    return pol_bits | fmt_bits;
}

__device__ __forceinline__ float rpw_fast_ftz(float v) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(v), "f"(0.0f));
    return r;
#else
    return (fabsf(v) < 1.175494351e-38f) ? 0.0f : v;
#endif
}

__device__ __forceinline__ float rpw_fast_sub_ftz(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return rpw_fast_ftz(a - b);
#endif
}

__device__ __forceinline__ float rpw_fast_div_ftz(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("div.full.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

template <bool FAST_MATH>
__device__ __forceinline__ int32_t rpw_topk_256x8_warp(const float* __restrict__ logits,
                                                       int32_t* __restrict__ ids,
                                                       float* __restrict__ weights) {
    const int lane = static_cast<int>(threadIdx.x);
    float values[kWideV];
#pragma unroll
    for (int i = 0; i < kWideV; ++i) {
        const float v = logits[lane + i * 32];
        values[i] = !isfinite(v) ? -FLT_MAX : (FAST_MATH ? rpw_fast_ftz(v) : v);
    }
    float sel_logit = -FLT_MAX;
    float top0_logit = -FLT_MAX;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < kWideK; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < kWideV; ++i) {
            if (values[i] > best) {
                best = values[i];
                expert = lane + i * 32;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) {
                best = other;
                expert = other_id;
            }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < kWideV; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) {
            sel_logit = best;
            sel_eid = expert;
        }
    }
    const float w_raw =
        (lane < kWideK)
            ? (FAST_MATH ? __expf(rpw_fast_sub_ftz(sel_logit, top0_logit)) : expf(sel_logit - top0_logit))
            : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    }
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < kWideK) {
        ids[lane] = sel_eid;
        weights[lane] = FAST_MATH ? rpw_fast_div_ftz(w_raw, selected_sum) : (w_raw / selected_sum);
    }
    return sel_eid;
}

__device__ __forceinline__ void rpw_publish_error(void* worklist_buf,
                                                  int cap_entries,
                                                  uint32_t flags,
                                                  uint32_t* dev_err,
                                                  volatile uint32_t* host_plan_err,
                                                  uint32_t code,
                                                  bool already_sticky) {
    if (worklist_buf != nullptr && cap_entries > 0 &&
        (reinterpret_cast<uintptr_t>(worklist_buf) & 15u) == 0u) {
        const FrostWorklistCaps caps = frost_worklist_caps_from_entries(cap_entries);
        auto* hdr = static_cast<FrostWorklistHeader*>(worklist_buf);
        hdr->ng          = 0;
        hdr->nr          = 0;
        hdr->n_tok       = 0;
        hdr->err         = code;
        hdr->n_tiles_s1  = 0;
        hdr->n_tiles_j1  = 0;
        hdr->n_tiles_j2  = 0;
        hdr->n_tiles_j4  = 0;
        hdr->cap_tok     = caps.cap_tok;
        hdr->cap_entries = caps.cap_entries;
        hdr->cap_s1      = caps.cap_s1;
        hdr->cap_j1      = caps.cap_j1;
        hdr->cap_j2      = caps.cap_j2;
        hdr->cap_j4      = caps.cap_j4;
        hdr->flags       = flags;
        hdr->ent_base    = 0;
        hdr->blob_bytes  = 0ull;
        hdr->reserved    = 0ull;
    }
    if (already_sticky) return;
    if (dev_err != nullptr) {
        if (atomicCAS(dev_err, 0u, code) == 0u && host_plan_err != nullptr) {
            *host_plan_err = code;
            __threadfence_system();
        }
    } else if (host_plan_err != nullptr) {
        *host_plan_err = code;
        __threadfence_system();
    }
}

__device__ __forceinline__ void rpw_publish_empty_ok(void* worklist_buf,
                                                     int cap_entries,
                                                     uint32_t flags) {
    const FrostWorklistCaps caps = frost_worklist_caps_from_entries(cap_entries);
    auto* hdr = static_cast<FrostWorklistHeader*>(worklist_buf);
    hdr->ng          = 0;
    hdr->nr          = 0;
    hdr->n_tok       = 0;
    hdr->err         = kRouteErrOk;
    hdr->n_tiles_s1  = 0;
    hdr->n_tiles_j1  = 0;
    hdr->n_tiles_j2  = 0;
    hdr->n_tiles_j4  = 0;
    hdr->cap_tok     = caps.cap_tok;
    hdr->cap_entries = caps.cap_entries;
    hdr->cap_s1      = caps.cap_s1;
    hdr->cap_j1      = caps.cap_j1;
    hdr->cap_j2      = caps.cap_j2;
    hdr->cap_j4      = caps.cap_j4;
    hdr->flags       = flags;
    hdr->ent_base    = 0;
    hdr->blob_bytes  = 0ull;
    hdr->reserved    = 0ull;
}

__device__ __forceinline__ void rpw_classify_tiles(int32_t cnt, uint32_t flags,
                                                   int32_t& my_s1, int32_t& my_j1,
                                                   int32_t& my_j2, int32_t& my_j4) {
    my_s1 = 0;
    my_j1 = 0;
    my_j2 = 0;
    my_j4 = 0;
    if (cnt <= 0) return;
    if ((flags & kWorklistFlatJ1Only) != 0u) {
        my_j1 = (cnt + 7) >> 3;
        return;
    }
    const bool split_s1 = (flags & kWorklistSplitSingletons) != 0u;
    const int32_t full_j4 = cnt >> 5;
    const int32_t rem = cnt & 31;
    my_j4 = full_j4 + (rem >= 17 ? 1 : 0);
    if (rem >= 9 && rem <= 16) {
        my_j2 = 1;
    } else if (rem == 1 && split_s1) {
        my_s1 = 1;
    } else if (rem >= 1 && rem <= 8) {
        my_j1 = 1;
    }
}

__device__ __forceinline__ void rpw_emit_tiles(int32_t cnt, int32_t ent_start, uint64_t wptr,
                                               uint32_t flags,
                                               int32_t s1_off, int32_t j1_off,
                                               int32_t j2_off, int32_t j4_off,
                                               FrostTileDesc* tiles_s1, FrostTileDesc* tiles_j1,
                                               FrostTileDesc* tiles_j2, FrostTileDesc* tiles_j4) {
    if (cnt <= 0) return;
    const int32_t ent_end = ent_start + cnt;
    if ((flags & kWorklistFlatJ1Only) != 0u) {
        int32_t k = 0;
        for (int32_t lo = ent_start; lo < ent_end; lo += 8, ++k) {
            const int32_t hi = (lo + 8 < ent_end) ? (lo + 8) : ent_end;
            tiles_j1[j1_off + k] = FrostTileDesc{wptr, lo, hi};
        }
        return;
    }
    const bool split_s1 = (flags & kWorklistSplitSingletons) != 0u;
    const int32_t full_j4 = cnt >> 5;
    const int32_t rem = cnt & 31;
    int32_t lo = ent_start;
    for (int32_t k = 0; k < full_j4; ++k) {
        tiles_j4[j4_off + k] = FrostTileDesc{wptr, lo, lo + 32};
        lo += 32;
    }
    if (rem >= 17) {
        tiles_j4[j4_off + full_j4] = FrostTileDesc{wptr, lo, ent_end};
    } else if (rem >= 9) {
        tiles_j2[j2_off] = FrostTileDesc{wptr, lo, ent_end};
    } else if (rem == 1 && split_s1) {
        tiles_s1[s1_off] = FrostTileDesc{wptr, lo, ent_end};
    } else if (rem >= 1) {
        tiles_j1[j1_off] = FrostTileDesc{wptr, lo, ent_end};
    }
}

__device__ __forceinline__ int32_t rpw_warp_scan_inc(int32_t val, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, val, d);
        if (lane >= d) val += up;
    }
    return val;
}

template <bool FROM_LOGITS, bool FAST_MATH>
__global__ void __launch_bounds__(512, 2)
route_plan_wide_kernel(const float* __restrict__ logits,
                       const int32_t* __restrict__ in_ids,
                       int32_t* __restrict__ out_ids,
                       float* __restrict__ out_weights,
                       int n_tok,
                       const int32_t* __restrict__ res_layer,
                       FrostCacheView cache,
                       void* worklist_buf,
                       int cap_tok,
                       uint32_t flags,
                       bool flags_valid,
                       uint32_t* dev_err,
                       volatile uint32_t* host_plan_err,
                       const uint32_t* __restrict__ cur_epoch_dev,
                       uint32_t expected_epoch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __trap();
#else
    __shared__ uint8_t s_eid[kWideMaxN];
    __shared__ uint16_t s_rank[kWideMaxN];
    __shared__ int32_t s_cnt[kWideNE];
    __shared__ int32_t s_ent_off[kWideNE];
    __shared__ int32_t s_wsum0[8];
    __shared__ int32_t s_wsum1[8];
    __shared__ int32_t s_wsum2[8];
    // Separate phase error words guarantee zero WAR race between a phase's
    // read-and-branch check and the following phase's atomicCAS writers.
    __shared__ uint32_t s_err0;
    __shared__ uint32_t s_err1;
    __shared__ uint32_t s_err2;
    __shared__ uint32_t s_err3;
    __shared__ uint32_t s_sticky;

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int tid  = warp * 32 + lane;

    // Phase 0: prologue validation (single writer tid == 0; never reads host_plan_err).
    if (tid == 0) {
        uint32_t e = kRouteErrOk;
        uint32_t sticky = 0u;
        if (dev_err != nullptr && *dev_err != 0u) {
            e = *dev_err;
            sticky = 1u;
        } else if (cur_epoch_dev != nullptr && *cur_epoch_dev != expected_epoch) {
            e = kRouteErrEpoch;
        } else if (!flags_valid) {
            e = kRouteErrBounds;
        } else if (worklist_buf == nullptr) {
            e = kRouteErrNullPtr;
        } else if ((reinterpret_cast<uintptr_t>(worklist_buf) & 15u) != 0u ||
                   cap_tok <= 0 || cap_tok > kRoutePlanWideMaxTok ||
                   n_tok < 0 || n_tok > cap_tok) {
            e = kRouteErrBounds;
        } else if (n_tok > 0) {
            if (res_layer == nullptr || cache.base == nullptr) {
                e = kRouteErrNullPtr;
            } else if constexpr (FROM_LOGITS) {
                if (logits == nullptr || out_ids == nullptr || out_weights == nullptr) {
                    e = kRouteErrNullPtr;
                }
            } else {
                if (in_ids == nullptr) {
                    e = kRouteErrNullPtr;
                }
            }
            if (e == kRouteErrOk) {
                const uint64_t base_addr = reinterpret_cast<uint64_t>(cache.base);
                if (cache.num_slots <= 0 || cache.blob_bytes == 0ull ||
                    (cache.blob_bytes & 15ull) != 0ull ||
                    cache.cache_bytes < cache.blob_bytes ||
                    (base_addr & 15ull) != 0ull ||
                    (cache.slot_off != nullptr &&
                     (reinterpret_cast<uintptr_t>(cache.slot_off) & 7u) != 0u) ||
                    base_addr > (UINT64_MAX - cache.cache_bytes)) {
                    e = kRouteErrBounds;
                }
            }
        }
        s_err0 = e;
        s_err1 = kRouteErrOk;
        s_err2 = kRouteErrOk;
        s_err3 = kRouteErrOk;
        s_sticky = sticky;
    }
    if (tid < kWideNE) s_cnt[tid] = 0;
    __syncthreads();

    const int cap_entries = (cap_tok > 0 && cap_tok <= kRoutePlanWideMaxTok)
                                ? (cap_tok * kWideK)
                                : 0;
    if (s_err0 != kRouteErrOk) {
        if (tid == 0) {
            rpw_publish_error(worklist_buf, cap_entries, flags, dev_err, host_plan_err,
                              s_err0, s_sticky != 0u);
        }
        return;
    }
    if (n_tok == 0) {
        if (tid == 0) {
            rpw_publish_empty_ok(worklist_buf, cap_entries, flags);
        }
        return;
    }

    const int n = n_tok * kWideK;

    // Phase 1: route top-8 from logits or load pre-routed expert IDs.
    // Invalid expert IDs (< 0 or >= 256) report kRouteErrBounds.
    if constexpr (FROM_LOGITS) {
        for (int tk = warp; tk < n_tok; tk += kWideWarps) {
            const int32_t sel_eid = rpw_topk_256x8_warp<FAST_MATH>(
                logits + static_cast<size_t>(tk) * kWideNE,
                out_ids + static_cast<size_t>(tk) * kWideK,
                out_weights + static_cast<size_t>(tk) * kWideK);
            if (lane < kWideK) {
                if (sel_eid < 0 || sel_eid >= kWideNE) {
                    atomicCAS(&s_err1, 0u, kRouteErrBounds);
                    s_eid[tk * kWideK + lane] = 0u;
                } else {
                    s_eid[tk * kWideK + lane] = static_cast<uint8_t>(sel_eid);
                }
            }
        }
    } else {
        for (int i = tid; i < n; i += kWideThr) {
            const int32_t eid = in_ids[i];
            if (eid < 0 || eid >= kWideNE) {
                atomicCAS(&s_err1, 0u, kRouteErrBounds);
                s_eid[i] = 0u;
            } else {
                s_eid[i] = static_cast<uint8_t>(eid);
            }
        }
    }
    __syncthreads();

    if (s_err1 != kRouteErrOk) {
        if (tid == 0) {
            rpw_publish_error(worklist_buf, cap_entries, flags, dev_err, host_plan_err,
                              s_err1, false);
        }
        return;
    }

    // Phase 2: residency check & per-expert histogram.
    // slot < 0 -> kRouteErrNotResident; slot >= num_slots -> kRouteErrBounds.
    for (int i = tid; i < n; i += kWideThr) {
        const int32_t eid = static_cast<int32_t>(s_eid[i]);
        const int32_t slot = res_layer[eid];
        if (slot < 0) {
            atomicCAS(&s_err2, 0u, kRouteErrNotResident);
        } else if (slot >= cache.num_slots) {
            atomicCAS(&s_err2, 0u, kRouteErrBounds);
        } else {
            s_rank[i] = static_cast<uint16_t>(atomicAdd(&s_cnt[eid], 1));
        }
    }
    __syncthreads();

    if (s_err2 != kRouteErrOk) {
        if (tid == 0) {
            rpw_publish_error(worklist_buf, cap_entries, flags, dev_err, host_plan_err,
                              s_err2, false);
        }
        return;
    }

    // Phase 3: cache offset bounds check, pointer formation, and exclusive tile scan.
    int32_t my_cnt = 0;
    int32_t my_s1 = 0, my_j1 = 0, my_j2 = 0, my_j4 = 0;
    int32_t p0 = 0, p1 = 0, p2 = 0;
    int32_t inc0 = 0, inc1 = 0, inc2 = 0;
    uint64_t my_wptr = 0ull;

    if (tid < kWideNE) {
        my_cnt = s_cnt[tid];
        const int32_t my_ng = my_cnt > 0 ? 1 : 0;
        rpw_classify_tiles(my_cnt, flags, my_s1, my_j1, my_j2, my_j4);
        if (my_cnt > 0) {
            const int32_t slot = res_layer[tid];
            if (slot < 0) {
                atomicCAS(&s_err3, 0u, kRouteErrNotResident);
            } else if (slot >= cache.num_slots) {
                atomicCAS(&s_err3, 0u, kRouteErrBounds);
            } else {
                uint64_t off = 0ull;
                uint64_t ovf = 0ull;
                if (cache.slot_off != nullptr) {
                    off = static_cast<uint64_t>(cache.slot_off[slot]);
                } else {
                    const uint64_t u_slot = static_cast<uint64_t>(slot);
                    ovf = __umul64hi(u_slot, cache.blob_bytes);
                    off = u_slot * cache.blob_bytes;
                }
                if (ovf != 0ull || (off & 15ull) != 0ull ||
                    off > (cache.cache_bytes - cache.blob_bytes)) {
                    atomicCAS(&s_err3, 0u, kRouteErrBounds);
                } else {
                    my_wptr = reinterpret_cast<uint64_t>(cache.base) + off;
                    if (my_wptr == 0ull) {
                        atomicCAS(&s_err3, 0u, kRouteErrNullPtr);
                    }
                }
            }
        }
        p0 = (my_cnt << 16) | my_ng;
        p1 = (my_s1 << 16) | my_j1;
        p2 = (my_j2 << 16) | my_j4;
        inc0 = rpw_warp_scan_inc(p0, lane);
        inc1 = rpw_warp_scan_inc(p1, lane);
        inc2 = rpw_warp_scan_inc(p2, lane);
        if (lane == 31) {
            s_wsum0[warp] = inc0;
            s_wsum1[warp] = inc1;
            s_wsum2[warp] = inc2;
        }
    }
    __syncthreads();

    int32_t carry0 = 0, carry1 = 0, carry2 = 0;
    if (tid < kWideNE) {
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                carry0 += s_wsum0[w];
                carry1 += s_wsum1[w];
                carry2 += s_wsum2[w];
            }
        }
        inc0 += carry0;
        inc1 += carry1;
        inc2 += carry2;
        if (tid == kWideNE - 1) {
            const FrostWorklistCaps caps = frost_worklist_caps(cap_tok);
            const int32_t tot_nr = inc0 >> 16;
            const int32_t tot_s1 = inc1 >> 16;
            const int32_t tot_j1 = inc1 & 0xffff;
            const int32_t tot_j2 = inc2 >> 16;
            const int32_t tot_j4 = inc2 & 0xffff;
            if (tot_nr > caps.cap_entries || tot_s1 > caps.cap_s1 ||
                tot_j1 > caps.cap_j1 || tot_j2 > caps.cap_j2 || tot_j4 > caps.cap_j4) {
                atomicCAS(&s_err3, 0u, kRouteErrBounds);
            }
        }
    }
    __syncthreads();

    if (s_err3 != kRouteErrOk) {
        if (tid == 0) {
            rpw_publish_error(worklist_buf, cap_entries, flags, dev_err, host_plan_err,
                              s_err3, false);
        }
        return;
    }

    // Phase 4: materialize flat tile descriptors, header, and grouped dst/tok maps.
    const FrostWorklistView wl = frost_worklist_view(worklist_buf, cap_tok);
    if (tid < kWideNE) {
        const int32_t excl0 = inc0 - p0;
        const int32_t excl1 = inc1 - p1;
        const int32_t excl2 = inc2 - p2;
        const int32_t ent_off = excl0 >> 16;
        s_ent_off[tid] = ent_off;
        if (my_cnt > 0) {
            rpw_emit_tiles(my_cnt, ent_off, my_wptr, flags,
                           excl1 >> 16, excl1 & 0xffff,
                           excl2 >> 16, excl2 & 0xffff,
                           wl.tiles_s1, wl.tiles_j1, wl.tiles_j2, wl.tiles_j4);
        }
        if (tid == kWideNE - 1) {
            wl.hdr->ng          = inc0 & 0xffff;
            wl.hdr->nr          = inc0 >> 16;
            wl.hdr->n_tok       = n_tok;
            wl.hdr->err         = kRouteErrOk;
            wl.hdr->n_tiles_s1  = inc1 >> 16;
            wl.hdr->n_tiles_j1  = inc1 & 0xffff;
            wl.hdr->n_tiles_j2  = inc2 >> 16;
            wl.hdr->n_tiles_j4  = inc2 & 0xffff;
            wl.hdr->cap_tok     = wl.caps.cap_tok;
            wl.hdr->cap_entries = wl.caps.cap_entries;
            wl.hdr->cap_s1      = wl.caps.cap_s1;
            wl.hdr->cap_j1      = wl.caps.cap_j1;
            wl.hdr->cap_j2      = wl.caps.cap_j2;
            wl.hdr->cap_j4      = wl.caps.cap_j4;
            wl.hdr->flags       = flags;
            wl.hdr->ent_base    = 0;
            wl.hdr->blob_bytes  = cache.blob_bytes;
            wl.hdr->reserved    = 0ull;
        }
    }
    __syncthreads();

    for (int i = tid; i < n; i += kWideThr) {
        const int32_t eid = static_cast<int32_t>(s_eid[i]);
        const int32_t out_idx = s_ent_off[eid] + static_cast<int32_t>(s_rank[i]);
        wl.dst[out_idx] = i;
        wl.tok[out_idx] = i >> 3;
    }
#endif
}

__global__ void __launch_bounds__(256, 4)
build_worklist_from_groups_kernel(const unsigned long long* __restrict__ grp_ptr,
                                  const int32_t* __restrict__ grp_start,
                                  const int32_t* __restrict__ n_groups,
                                  int cap_groups,
                                  int cap_entries,
                                  void* worklist_buf,
                                  uint32_t flags,
                                  bool flags_valid,
                                  uint32_t* dev_err,
                                  volatile uint32_t* host_plan_err,
                                  const int32_t* __restrict__ dst_map,
                                  const int32_t* __restrict__ tok_map,
                                  int64_t act_rows) {
    __shared__ int32_t s_wsum1[8];
    __shared__ int32_t s_wsum2[8];
    __shared__ uint32_t s_err0;
    __shared__ uint32_t s_err1;
    __shared__ uint32_t s_err2;
    __shared__ uint32_t s_sticky;
    __shared__ int32_t s_ng;
    __shared__ int32_t s_ent0;
    __shared__ int32_t s_ent1;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Phase 0: prologue checks (single writer tid == 0; validates ng <= min(cap_groups, 256)
    // and [ent0, ent1] in [0, cap_entries] before any group table indexing).
    if (tid == 0) {
        uint32_t e = kRouteErrOk;
        uint32_t sticky = 0u;
        int32_t ng = 0;
        int32_t ent0 = 0;
        int32_t ent1 = 0;
        if (dev_err != nullptr && *dev_err != 0u) {
            e = *dev_err;
            sticky = 1u;
        } else if (!flags_valid) {
            e = kRouteErrBounds;
        } else if (worklist_buf == nullptr || grp_ptr == nullptr ||
                   grp_start == nullptr || n_groups == nullptr) {
            e = kRouteErrNullPtr;
        } else if ((reinterpret_cast<uintptr_t>(worklist_buf) & 15u) != 0u ||
                   cap_groups < 0 || cap_entries <= 0 || cap_entries > kWideMaxN) {
            e = kRouteErrBounds;
        } else {
            ng = *n_groups;
            if (ng < 0 || ng > cap_groups || ng > kWideNE) {
                e = kRouteErrBounds;
            } else if (ng > 0) {
                ent0 = grp_start[0];
                ent1 = grp_start[ng];
                if (ent0 < 0 || ent0 > cap_entries || ent1 < ent0 || ent1 > cap_entries) {
                    e = kRouteErrBounds;
                }
            }
        }
        s_err0 = e;
        s_err1 = kRouteErrOk;
        s_err2 = kRouteErrOk;
        s_sticky = sticky;
        s_ng = ng;
        s_ent0 = ent0;
        s_ent1 = ent1;
    }
    __syncthreads();

    if (s_err0 != kRouteErrOk) {
        if (tid == 0) {
            rpw_publish_error(worklist_buf, cap_entries, flags, dev_err, host_plan_err,
                              s_err0, s_sticky != 0u);
        }
        return;
    }
    const int32_t ng = s_ng;
    if (ng == 0) {
        if (tid == 0) {
            rpw_publish_empty_ok(worklist_buf, cap_entries, flags);
        }
        return;
    }

    // Phase 1: per-group endpoint/pointer validation, optional dst/tok map bounds
    // validation across [ent0, ent1), tile classification, and warp scan.
    const int32_t ent0 = s_ent0;
    const int32_t ent1 = s_ent1;

    if (dst_map != nullptr || tok_map != nullptr) {
        for (int32_t e_idx = ent0 + tid; e_idx < ent1; e_idx += 256) {
            if (dst_map != nullptr) {
                const int32_t d = dst_map[e_idx];
                if (d < 0 || d >= cap_entries) {
                    atomicCAS(&s_err1, 0u, kRouteErrBounds);
                }
            }
            if (tok_map != nullptr) {
                const int32_t t = tok_map[e_idx];
                if (t < 0 || (act_rows >= 0 && static_cast<int64_t>(t) >= act_rows)) {
                    atomicCAS(&s_err1, 0u, kRouteErrBounds);
                }
            }
        }
    }

    int32_t lo = 0, cnt = 0;
    uint64_t wptr = 0ull;
    int32_t my_s1 = 0, my_j1 = 0, my_j2 = 0, my_j4 = 0;
    if (tid < ng) {
        lo = grp_start[tid];
        const int32_t hi = grp_start[tid + 1];
        if (lo < 0 || lo > cap_entries || hi < lo || hi > cap_entries) {
            atomicCAS(&s_err1, 0u, kRouteErrBounds);
        } else {
            cnt = hi - lo;
            if (cnt > 0) {
                wptr = static_cast<uint64_t>(grp_ptr[tid]);
                if (wptr == 0ull) {
                    atomicCAS(&s_err1, 0u, kRouteErrNullPtr);
                } else if ((wptr & 15ull) != 0ull) {
                    atomicCAS(&s_err1, 0u, kRouteErrBounds);
                } else {
                    rpw_classify_tiles(cnt, flags, my_s1, my_j1, my_j2, my_j4);
                }
            }
        }
    }
    const int32_t p1 = (my_s1 << 16) | my_j1;
    const int32_t p2 = (my_j2 << 16) | my_j4;
    int32_t inc1 = rpw_warp_scan_inc(p1, lane);
    int32_t inc2 = rpw_warp_scan_inc(p2, lane);
    if (lane == 31) {
        s_wsum1[warp] = inc1;
        s_wsum2[warp] = inc2;
    }
    __syncthreads();

    // Phase 2: carry accumulation and tile capacity validation (writes s_err2 only).
    int32_t carry1 = 0, carry2 = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) {
            carry1 += s_wsum1[w];
            carry2 += s_wsum2[w];
        }
    }
    inc1 += carry1;
    inc2 += carry2;

    if (tid == 255) {
        const FrostWorklistCaps caps = frost_worklist_caps_from_entries(cap_entries);
        const int32_t tot_s1 = inc1 >> 16;
        const int32_t tot_j1 = inc1 & 0xffff;
        const int32_t tot_j2 = inc2 >> 16;
        const int32_t tot_j4 = inc2 & 0xffff;
        if (tot_s1 > caps.cap_s1 || tot_j1 > caps.cap_j1 ||
            tot_j2 > caps.cap_j2 || tot_j4 > caps.cap_j4) {
            atomicCAS(&s_err2, 0u, kRouteErrBounds);
        }
    }
    __syncthreads();

    const uint32_t phase_err = (s_err1 != kRouteErrOk) ? s_err1 : s_err2;
    if (phase_err != kRouteErrOk) {
        if (tid == 0) {
            rpw_publish_error(worklist_buf, cap_entries, flags, dev_err, host_plan_err,
                              phase_err, false);
        }
        return;
    }

    // Phase 3: materialize tiles and header.
    const FrostWorklistView wl = frost_worklist_view_for_entries(worklist_buf, cap_entries);
    if (tid < ng && cnt > 0) {
        const int32_t excl1 = inc1 - p1;
        const int32_t excl2 = inc2 - p2;
        rpw_emit_tiles(cnt, lo, wptr, flags,
                       excl1 >> 16, excl1 & 0xffff,
                       excl2 >> 16, excl2 & 0xffff,
                       wl.tiles_s1, wl.tiles_j1, wl.tiles_j2, wl.tiles_j4);
    }
    if (tid == 255) {
        const int32_t nr = ent1 - ent0;
        wl.hdr->ng          = ng;
        wl.hdr->nr          = nr;
        wl.hdr->n_tok       = (nr + kWideK - 1) / kWideK;
        wl.hdr->err         = kRouteErrOk;
        wl.hdr->n_tiles_s1  = inc1 >> 16;
        wl.hdr->n_tiles_j1  = inc1 & 0xffff;
        wl.hdr->n_tiles_j2  = inc2 >> 16;
        wl.hdr->n_tiles_j4  = inc2 & 0xffff;
        wl.hdr->cap_tok     = wl.caps.cap_tok;
        wl.hdr->cap_entries = wl.caps.cap_entries;
        wl.hdr->cap_s1      = wl.caps.cap_s1;
        wl.hdr->cap_j1      = wl.caps.cap_j1;
        wl.hdr->cap_j2      = wl.caps.cap_j2;
        wl.hdr->cap_j4      = wl.caps.cap_j4;
        wl.hdr->flags       = flags;
        wl.hdr->ent_base    = ent0;
        wl.hdr->blob_bytes  = 0ull;
        wl.hdr->reserved    = 0ull;
    }
}

inline void rpw_check(cudaError_t s) {
    if (s != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(s));
    }
}

}  // namespace

void frost_set_wide_policy(FrostWidePolicy policy) noexcept {
    g_wide_policy.store(static_cast<int>(policy), std::memory_order_release);
}

FrostWidePolicy frost_wide_policy() noexcept {
    int cur = g_wide_policy.load(std::memory_order_acquire);
    if (cur < 0) {
        int init = static_cast<int>(FrostWidePolicy::kAuto);
        const char* v = std::getenv("STRATA_FROST_WIDE_POLICY");
        if (v != nullptr && v[0] != '\0') {
            if (std::strcmp(v, "unified") == 0 || std::strcmp(v, "j124") == 0 ||
                std::strcmp(v, "1") == 0) {
                init = static_cast<int>(FrostWidePolicy::kUnifiedJ124);
            } else if (std::strcmp(v, "singleton") == 0 || std::strcmp(v, "s1") == 0 ||
                       std::strcmp(v, "2") == 0) {
                init = static_cast<int>(FrostWidePolicy::kSingletonS1J124);
            } else if (std::strcmp(v, "flat") == 0 || std::strcmp(v, "j1") == 0 ||
                       std::strcmp(v, "3") == 0) {
                init = static_cast<int>(FrostWidePolicy::kFlatJ1Only);
            }
        }
        if (g_wide_policy.compare_exchange_strong(
                cur, init, std::memory_order_acq_rel, std::memory_order_acquire)) {
            cur = init;
        }
    }
    return static_cast<FrostWidePolicy>(cur);
}

uint32_t frost_worklist_flags_for_policy(FrostWidePolicy policy) noexcept {
    const FrostWidePolicy resolved = resolve_policy_host(policy);
    if (resolved == FrostWidePolicy::kSingletonS1J124) {
        return kWorklistSplitSingletons;
    }
    if (resolved == FrostWidePolicy::kFlatJ1Only) {
        return kWorklistFlatJ1Only;
    }
    return kWorklistDefault;
}

void route_plan_wide_launch(const float* logits, int32_t* ids, float* weights, int n_tok,
                            const int32_t* res_layer, const FrostCacheView& cache,
                            void* worklist_buf, int cap_tok, void* stream,
                            const RoutePlanWideOpts& opts) {
    if (cap_tok <= 0 || cap_tok > kRoutePlanWideMaxTok) {
        throw std::invalid_argument("route_plan_wide_launch: cap_tok must be in [1, 512]");
    }
    bool flags_valid = false;
    const uint32_t resolved_flags = resolve_plan_flags_host(opts.flags, flags_valid);
    auto s = static_cast<cudaStream_t>(stream);
    if (opts.fast_math) {
        route_plan_wide_kernel<true, true><<<1, dim3(32, kWideWarps), 0, s>>>(
            logits, nullptr, ids, weights, n_tok, res_layer, cache,
            worklist_buf, cap_tok, resolved_flags, flags_valid, opts.dev_err,
            static_cast<volatile uint32_t*>(opts.host_plan_err),
            opts.cur_epoch_dev, opts.expected_epoch);
    } else {
        route_plan_wide_kernel<true, false><<<1, dim3(32, kWideWarps), 0, s>>>(
            logits, nullptr, ids, weights, n_tok, res_layer, cache,
            worklist_buf, cap_tok, resolved_flags, flags_valid, opts.dev_err,
            static_cast<volatile uint32_t*>(opts.host_plan_err),
            opts.cur_epoch_dev, opts.expected_epoch);
    }
    rpw_check(cudaGetLastError());
}

void plan_worklist_from_ids_launch(const int32_t* ids, int n_tok, const int32_t* res_layer,
                                   const FrostCacheView& cache,
                                   void* worklist_buf, int cap_tok, void* stream,
                                   const RoutePlanWideOpts& opts) {
    if (cap_tok <= 0 || cap_tok > kRoutePlanWideMaxTok) {
        throw std::invalid_argument("plan_worklist_from_ids_launch: cap_tok must be in [1, 512]");
    }
    bool flags_valid = false;
    const uint32_t resolved_flags = resolve_plan_flags_host(opts.flags, flags_valid);
    auto s = static_cast<cudaStream_t>(stream);
    route_plan_wide_kernel<false, false><<<1, dim3(32, kWideWarps), 0, s>>>(
        nullptr, ids, nullptr, nullptr, n_tok, res_layer, cache,
        worklist_buf, cap_tok, resolved_flags, flags_valid, opts.dev_err,
        static_cast<volatile uint32_t*>(opts.host_plan_err),
        opts.cur_epoch_dev, opts.expected_epoch);
    rpw_check(cudaGetLastError());
}

void build_worklist_from_groups_launch(const unsigned long long* grp_ptr, const int32_t* grp_start,
                                       const int32_t* n_groups, int cap_groups, int cap_entries,
                                       void* worklist_buf, void* stream,
                                       uint32_t flags, uint32_t* dev_err,
                                       uint32_t* host_plan_err,
                                       const int32_t* dst_map, const int32_t* tok_map,
                                       int64_t act_rows) {
    if (cap_groups < 0 || cap_entries <= 0 || cap_entries > kRoutePlanWideMaxEntries) {
        throw std::invalid_argument(
            "build_worklist_from_groups_launch: invalid cap_groups or cap_entries");
    }
    bool flags_valid = false;
    const uint32_t resolved_flags = resolve_plan_flags_host(flags, flags_valid);
    auto s = static_cast<cudaStream_t>(stream);
    build_worklist_from_groups_kernel<<<1, 256, 0, s>>>(
        grp_ptr, grp_start, n_groups, cap_groups, cap_entries, worklist_buf,
        resolved_flags, flags_valid, dev_err,
        static_cast<volatile uint32_t*>(host_plan_err),
        dst_map, tok_map, act_rows);
    rpw_check(cudaGetLastError());
}

}  // namespace strata::kernels
