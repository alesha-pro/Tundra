// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// Graph-safe error codes reported by route_plan_wide and checked by every
// downstream wide FROST MoE kernel before reading or writing any buffer.
enum RoutePlanErr : uint32_t {
    kRouteErrOk          = 0u,
    kRouteErrNotResident = 1u,
    kRouteErrNullPtr     = 2u,
    kRouteErrBounds      = 3u,
    kRouteErrEpoch       = 4u,
};

// Wide Split=1 dispatch policy (also supports A/B benchmarking on live hardware).
enum class FrostWidePolicy : int {
    kAuto            = 0,  // Production SM86 default (resolves to kUnifiedJ124)
    kUnifiedJ124     = 1,  // Binned Split=1: 1..8 -> J=1, 9..16 -> J=2, >16 -> J=4
    kSingletonS1J124 = 2,  // Same + dedicated M_e == 1 fast bin (Single=true, Split=1)
    kFlatJ1Only      = 3,  // Single Split=1 J=1 worklist (ablation control)
};

// Worklist planning flags stored in FrostWorklistHeader::flags.
// When kWorklistAuto is passed to a planner launch, policy bits are resolved
// once from the active FrostWidePolicy so planner and consumer defaults match.
enum FrostWorklistFlags : uint32_t {
    kWorklistDefault         = 0u,
    kWorklistSplitSingletons = 1u << 0,   // Route M_e == 1 tiles to tiles_s1
    kWorklistFlatJ1Only      = 1u << 1,   // Emit only 8-row J=1 tiles (ablation)
    kWorklistPolicyMask      = 0x3u,      // Concrete policy bits in FrostWorklistHeader::flags
    kWorklistActFormat72B    = 1u << 8,   // Optional: bind plan to 72 B Q8_1 activations
    kWorklistActFormat80B    = 1u << 9,   // Optional: bind plan to 80 B PromptNat activations
    kWorklistActFormatMask   = 0x300u,    // Bound activation format bits
    kWorklistAuto            = 1u << 31,  // Resolve policy bits from active FrostWidePolicy
};

// Select wide Split=1 worklist policy (default: kAuto; also reads STRATA_FROST_WIDE_POLICY).
void frost_set_wide_policy(FrostWidePolicy policy) noexcept;
FrostWidePolicy frost_wide_policy() noexcept;

// Returns the concrete policy FrostWorklistFlags bits for the given policy.
uint32_t frost_worklist_flags_for_policy(FrostWidePolicy policy = FrostWidePolicy::kAuto) noexcept;

// Fixed maximum batch rows supported by route_plan_wide (T = 1..512).
inline constexpr int kRoutePlanWideMaxTok     = 512;
inline constexpr int kRoutePlanWideExperts    = 256;
inline constexpr int kRoutePlanWideTopK       = 8;
inline constexpr int kRoutePlanWideMaxEntries = kRoutePlanWideMaxTok * kRoutePlanWideTopK;

// Validated expert cache extent passed to route_plan_wide_launch and
// plan_worklist_from_ids_launch. Every selected slot is bounds-checked against
// [0, num_slots) and [offset, offset + blob_bytes) <= cache_bytes with 16-byte
// alignment and overflow protection before any expert weight pointer is formed.
struct FrostCacheView {
    const uint8_t* base                = nullptr;
    const unsigned long long* slot_off = nullptr;  // Optional per-slot byte offsets [num_slots]
    int32_t num_slots                  = 0;        // Valid cache slot count (> 0)
    uint64_t blob_bytes                = 0;        // Bytes per expert blob (> 0, 16-byte aligned)
    uint64_t cache_bytes               = 0;        // Total allocated bytes at base
};

// Single flat tile descriptor consumed by wide Split=1 FROST kernels.
// 16-byte aligned so each CTA loads the entire descriptor in one 128-bit load.
struct alignas(16) FrostTileDesc {
    uint64_t weight_ptr;  // Base VRAM pointer of the expert blob
    int32_t ent_lo;       // Inclusive starting entry index in [ent_base, ent_base + nr)
    int32_t ent_hi;       // Exclusive ending entry index
};
static_assert(sizeof(FrostTileDesc) == 16);

// Device-resident header at offset 0 of a fixed-upper-bound CUDA-Graph-safe
// FrostWorklist workspace. All downstream kernels read dev_err / hdr->err
// from VRAM (L2-cached) before touching any input, scratch, or output buffer.
struct alignas(16) FrostWorklistHeader {
    int32_t ng;           // Active distinct expert groups (0 on fault)
    int32_t nr;           // Active routed entries (0 on fault)
    int32_t n_tok;        // Active token rows (0 on fault)
    uint32_t err;         // RoutePlanErr code (0 = OK)
    int32_t n_tiles_s1;   // Active M_e == 1 tiles in tiles_s1
    int32_t n_tiles_j1;   // Active 1..8 (or 2..8) row tiles in tiles_j1
    int32_t n_tiles_j2;   // Active 9..16 row tiles in tiles_j2
    int32_t n_tiles_j4;   // Active 17..32 row tiles in tiles_j4
    int32_t cap_tok;      // Workspace token capacity
    int32_t cap_entries;  // Workspace entry capacity (cap_tok * 8)
    int32_t cap_s1;       // Capacity of tiles_s1
    int32_t cap_j1;       // Capacity of tiles_j1
    int32_t cap_j2;       // Capacity of tiles_j2
    int32_t cap_j4;       // Capacity of tiles_j4
    uint32_t flags;       // Resolved FrostWorklistFlags bitmask (policy + optional act format)
    int32_t ent_base;     // Starting entry index for SwiGLU (0 for route_plan_wide)
    uint64_t blob_bytes;  // Validated expert blob size from FrostCacheView (0 if unvalidated/empty)
    uint64_t reserved;    // Zero-initialized padding keeping 16-byte header alignment
};
static_assert(sizeof(FrostWorklistHeader) == 80);

struct FrostWorklistCaps {
    int32_t cap_tok;
    int32_t cap_entries;
    int32_t cap_s1;
    int32_t cap_j1;
    int32_t cap_j2;
    int32_t cap_j4;
};

#ifdef __CUDACC__
#define STRATA_RPW_HD __host__ __device__
#else
#define STRATA_RPW_HD
#endif

STRATA_RPW_HD inline constexpr FrostWorklistCaps frost_worklist_caps_from_entries(int32_t cap_entries) noexcept {
    const int32_t e = cap_entries > 0 ? cap_entries : 0;
    const int32_t tok = e == 0 ? 0 : ((e - 1) / kRoutePlanWideTopK + 1);
    const int32_t s1 = e < kRoutePlanWideExperts ? e : kRoutePlanWideExperts;
    // Allow both cardinality-binned (<= 256 J1 tiles) and FlatJ1Only ablation
    // (<= e/8 + min(256, e) tiles) inside the exact same upper-bound layout.
    const int32_t j1_raw = (e / 8) + (e < kRoutePlanWideExperts ? e : kRoutePlanWideExperts);
    const int32_t j1 = j1_raw < e ? j1_raw : e;
    const int32_t j2_raw = e / 9;
    const int32_t j2 = j2_raw < kRoutePlanWideExperts ? j2_raw : kRoutePlanWideExperts;
    const int32_t j4 = e / 17;
    return FrostWorklistCaps{tok, e, s1, j1, j2, j4};
}

STRATA_RPW_HD inline constexpr FrostWorklistCaps frost_worklist_caps(int32_t cap_tok) noexcept {
    if (cap_tok <= 0) return FrostWorklistCaps{0, 0, 0, 0, 0, 0};
    const int64_t entries = static_cast<int64_t>(cap_tok) * static_cast<int64_t>(kRoutePlanWideTopK);
    if (entries > static_cast<int64_t>(INT32_MAX)) return FrostWorklistCaps{0, 0, 0, 0, 0, 0};
    return frost_worklist_caps_from_entries(static_cast<int32_t>(entries));
}

STRATA_RPW_HD inline constexpr size_t frost_align16(size_t n) noexcept {
    return (n + 15u) & ~size_t(15u);
}

struct FrostWorklistView {
    FrostWorklistHeader* hdr;
    int32_t* dst;
    int32_t* tok;
    FrostTileDesc* tiles_s1;
    FrostTileDesc* tiles_j1;
    FrostTileDesc* tiles_j2;
    FrostTileDesc* tiles_j4;
    FrostWorklistCaps caps;
};

STRATA_RPW_HD inline constexpr size_t frost_worklist_bytes_for_entries(int32_t cap_entries) noexcept {
    if (cap_entries <= 0) return 0u;
    const FrostWorklistCaps c = frost_worklist_caps_from_entries(cap_entries);
    size_t off = sizeof(FrostWorklistHeader);
    off = frost_align16(off + size_t(c.cap_entries) * sizeof(int32_t));  // dst
    off = frost_align16(off + size_t(c.cap_entries) * sizeof(int32_t));  // tok
    off += size_t(c.cap_s1) * sizeof(FrostTileDesc);
    off += size_t(c.cap_j1) * sizeof(FrostTileDesc);
    off += size_t(c.cap_j2) * sizeof(FrostTileDesc);
    off += size_t(c.cap_j4) * sizeof(FrostTileDesc);
    return frost_align16(off);
}

STRATA_RPW_HD inline constexpr size_t frost_worklist_bytes(int32_t cap_tok) noexcept {
    if (cap_tok <= 0) return 0u;
    const int64_t entries = static_cast<int64_t>(cap_tok) * static_cast<int64_t>(kRoutePlanWideTopK);
    if (entries > static_cast<int64_t>(INT32_MAX)) return 0u;
    return frost_worklist_bytes_for_entries(static_cast<int32_t>(entries));
}

STRATA_RPW_HD inline FrostWorklistView frost_worklist_view_for_entries(void* base, int32_t cap_entries) noexcept {
    if (base == nullptr || cap_entries <= 0) {
        return FrostWorklistView{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 FrostWorklistCaps{0, 0, 0, 0, 0, 0}};
    }
    const FrostWorklistCaps c = frost_worklist_caps_from_entries(cap_entries);
    auto* p = static_cast<uint8_t*>(base);
    size_t off = 0;
    auto* hdr = reinterpret_cast<FrostWorklistHeader*>(p + off);
    off += sizeof(FrostWorklistHeader);
    auto* dst = reinterpret_cast<int32_t*>(p + off);
    off = frost_align16(off + size_t(c.cap_entries) * sizeof(int32_t));
    auto* tok = reinterpret_cast<int32_t*>(p + off);
    off = frost_align16(off + size_t(c.cap_entries) * sizeof(int32_t));
    auto* tiles_s1 = reinterpret_cast<FrostTileDesc*>(p + off);
    off += size_t(c.cap_s1) * sizeof(FrostTileDesc);
    auto* tiles_j1 = reinterpret_cast<FrostTileDesc*>(p + off);
    off += size_t(c.cap_j1) * sizeof(FrostTileDesc);
    auto* tiles_j2 = reinterpret_cast<FrostTileDesc*>(p + off);
    off += size_t(c.cap_j2) * sizeof(FrostTileDesc);
    auto* tiles_j4 = reinterpret_cast<FrostTileDesc*>(p + off);
    return FrostWorklistView{hdr, dst, tok, tiles_s1, tiles_j1, tiles_j2, tiles_j4, c};
}

STRATA_RPW_HD inline FrostWorklistView frost_worklist_view(void* base, int32_t cap_tok) noexcept {
    if (base == nullptr || cap_tok <= 0) {
        return frost_worklist_view_for_entries(nullptr, 0);
    }
    const int64_t entries = static_cast<int64_t>(cap_tok) * static_cast<int64_t>(kRoutePlanWideTopK);
    if (entries > static_cast<int64_t>(INT32_MAX)) {
        return frost_worklist_view_for_entries(nullptr, 0);
    }
    return frost_worklist_view_for_entries(base, static_cast<int32_t>(entries));
}

#undef STRATA_RPW_HD

// Optional arguments for route_plan_wide_launch (epoch guard, flags, error pointers).
// Step-scoped error contract:
//   - Pass one VRAM uint32_t* dev_err per step/graph, zeroed once at step start.
//   - host_plan_err is a write-only host-mapped mirror: written once by the first
//     failing layer (atomicCAS(dev_err, 0, code) == 0) with __threadfence_system().
//     The GPU never reads host_plan_err; host callers reset *host_plan_err = 0 before
//     launching a step and read it only after stream completion.
//   - Multi-layer graphs must supply dev_err so a failure in layer L stays sticky
//     across layers L+1..end until the caller resets dev_err for the next step.
struct RoutePlanWideOpts {
    uint32_t* dev_err             = nullptr;       // Step-scoped sticky VRAM error word
    uint32_t* host_plan_err       = nullptr;       // Write-only host-mapped first-fault mirror
    const uint32_t* cur_epoch_dev = nullptr;       // Device epoch word (optional)
    uint32_t expected_epoch       = 0u;            // Expected epoch when cur_epoch_dev != nullptr
    uint32_t flags                = kWorklistAuto; // Policy + optional act-format binding
    bool fast_math                = false;         // false: IEEE expf/div; true: fast-math
};

// Wide 256x8 router + flat FrostTileDesc worklist builder for T = 1..512 rows.
// Single CUDA-Graph-safe device launch with zero CPU round-trips.
// Throws std::invalid_argument if cap_tok is outside [1, kRoutePlanWideMaxTok].
void route_plan_wide_launch(const float* logits, int32_t* ids, float* weights, int n_tok,
                            const int32_t* res_layer, const FrostCacheView& cache,
                            void* worklist_buf, int cap_tok, void* stream,
                            const RoutePlanWideOpts& opts = {});

// Build a flat FrostTileDesc worklist directly from pre-computed top-8 ids[n_tok * 8].
// Useful for separated routers and trace replay without re-running router softmax.
// Throws std::invalid_argument if cap_tok is outside [1, kRoutePlanWideMaxTok].
void plan_worklist_from_ids_launch(const int32_t* ids, int n_tok, const int32_t* res_layer,
                                   const FrostCacheView& cache,
                                   void* worklist_buf, int cap_tok, void* stream,
                                   const RoutePlanWideOpts& opts = {});

// Build a flat FrostTileDesc worklist from an existing resident_plan (grp_ptr, grp_start, n_groups).
// Enforces 0 <= ng <= min(cap_groups, 256), validates every [start, end] against [0, cap_entries]
// before subtraction, checks 16-byte aligned non-null grp_ptr, and (when provided) bounds-checks
// dst_map[ent] in [0, cap_entries) and tok_map[ent] in [0, act_rows) over [grp_start[0], grp_start[ng]).
// Preserves valid nonzero ent_base = grp_start[0].
void build_worklist_from_groups_launch(const unsigned long long* grp_ptr, const int32_t* grp_start,
                                       const int32_t* n_groups, int cap_groups, int cap_entries,
                                       void* worklist_buf, void* stream,
                                       uint32_t flags = kWorklistAuto,
                                       uint32_t* dev_err = nullptr,
                                       uint32_t* host_plan_err = nullptr,
                                       const int32_t* dst_map = nullptr,
                                       const int32_t* tok_map = nullptr,
                                       int64_t act_rows = -1);

}  // namespace strata::kernels
