// SPDX-License-Identifier: MIT
// Adapted in part from bpx03/QEngine (MIT); see notices/QENGINE-BPX03-MIT.txt.
#include "glimmer/tp/tp_gathered.hpp"
#include "glimmer/kernels/attn_mean.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cuda_fp16.h>
#include <mutex>

namespace glimmer::tp_gathered {
namespace {

constexpr int kGatherCtas = 16;
// Max shard per rank in one gather: 512 rows x 9984 BF16 = 10,223,616 bytes = 638,976 uint4s.
constexpr size_t kMaxShardVecs = 655360; // 10 MiB in uint4s
constexpr size_t kCtaSlotVecs = kMaxShardVecs / kGatherCtas; // 40,960 uint4s per CTA
constexpr size_t kSmallSlotVecs = 512; // 8 KiB per rank for candidate / Gumbel / top-64 fanout
// Bank layout for peer push: [ng=4][kGatherCtas][kCtaSlotVecs] + [4][kSmallSlotVecs]
// Bank layout for host slot: [kGatherCtas][kCtaSlotVecs] + [kSmallSlotVecs]
constexpr size_t kPeerBankVecs = 4 * kMaxShardVecs + 4 * kSmallSlotVecs;
constexpr size_t kHostBankVecs = kMaxShardVecs + kSmallSlotVecs;

struct alignas(128) CacheLineBell {
    unsigned ready;
};

} // namespace

struct GatheredBells {
    CacheLineBell stage[kGatherCtas][4];
    CacheLineBell fan[4];
};

struct GatheredCounters {
    unsigned seq[kGatherCtas];
    unsigned fan;
    unsigned fault;
};

namespace {

__device__ __forceinline__ GatheredBells* rank_bell(const RankLink& l, int idx) {
    return idx == 0 ? l.bell[0] : (idx == 1 ? l.bell[1] : (idx == 2 ? l.bell[2] : l.bell[3]));
}

__device__ __forceinline__ uint4* rank_data(const RankLink& l, int idx) {
    return idx == 0 ? l.data[0] : (idx == 1 ? l.data[1] : (idx == 2 ? l.data[2] : l.data[3]));
}

__device__ __forceinline__ void sys_signal(unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0],%1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ bool sys_await(unsigned* p, unsigned v, GatheredCounters* c, uint64_t timeout_cycles) {
    const auto start = clock64();
    while (true) {
        unsigned x;
        asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(x) : "l"(p) : "memory");
        if (int(x - v) >= 0) return true;
        if (static_cast<uint64_t>(clock64() - start) > timeout_cycles) {
            atomicExch(&c->fault, 1u);
            return false;
        }
    }
}

__global__ void all_gather_bf16_kernel(RankLink l, const uint4* local_src, uint4* full_dst,
                                       int rows, int v0, int v1, int v2) {
    const int r = l.id;
    const int ng = l.size;
    const int b = int(blockIdx.x);
    const int t = int(threadIdx.x);
    auto rank_vw = [&](int idx) -> int { return idx == 0 ? v0 : (idx == 1 ? v1 : v2); };
    auto rank_voff = [&](int idx) -> int { return idx == 0 ? 0 : (idx == 1 ? v0 : v0 + v1); };
    const int total_vw = v0 + v1 + (ng == 3 ? v2 : 0);

    __shared__ unsigned epoch;
    __shared__ unsigned bad;
    if (t == 0) {
        epoch = ++l.counter->seq[b];
        bad = atomicAdd(&l.counter->fault, 0u);
    }
    __syncthreads();
    if (bad) return;

    const int my_total = rows * rank_vw(r);
    const int my_begin = int((int64_t(my_total) * b) / kGatherCtas);
    const int my_count = int((int64_t(my_total) * (b + 1)) / kGatherCtas) - my_begin;

    if (l.peer && ng == 3) {
        // Two-hop unidirectional P2P ring (r -> next): each GPU targets only one peer PCIe
        // root complex at a time, avoiding multi-root-complex write-combining thrashing on EPYC/HEDT.
        const int next = (r + 1) % 3;
        const int prev = (r + 2) % 3;
        uint4* next_data = rank_data(l, next);
        uint4* my_data = rank_data(l, r);
        GatheredBells* next_bell = rank_bell(l, next);
        GatheredBells* my_bell = rank_bell(l, r);
        const size_t bank = size_t(epoch & 1u) * kPeerBankVecs;
        const size_t my_slot = bank + (size_t(r) * kGatherCtas + size_t(b)) * kCtaSlotVecs;
        for (int i = t; i < my_count; i += int(blockDim.x)) {
            next_data[my_slot + i] = local_src[my_begin + i];
        }
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            sys_signal(&next_bell->stage[b][r].ready, epoch);
            if (!sys_await(&my_bell->stage[b][prev].ready, epoch, l.counter, l.timeout_cycles)) {
                atomicExch(&bad, 1u);
            }
        }
        __syncthreads();
        if (bad) return;

        const int prev_total = rows * rank_vw(prev);
        const int prev_begin = int((int64_t(prev_total) * b) / kGatherCtas);
        const int prev_count = int((int64_t(prev_total) * (b + 1)) / kGatherCtas) - prev_begin;
        const size_t prev_slot = bank + (size_t(prev) * kGatherCtas + size_t(b)) * kCtaSlotVecs;
        for (int i = t; i < prev_count; i += int(blockDim.x)) {
            next_data[prev_slot + i] = my_data[prev_slot + i];
        }
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            sys_signal(&next_bell->stage[b][prev].ready, epoch);
            if (!sys_await(&my_bell->stage[b][next].ready, epoch, l.counter, l.timeout_cycles)) {
                atomicExch(&bad, 1u);
            }
        }
        __syncthreads();
        if (bad) return;
    } else if (l.peer) {
        const size_t bank_base = size_t(epoch & 1u) * kPeerBankVecs +
                                 (size_t(r) * kGatherCtas + size_t(b)) * kCtaSlotVecs;
        for (int i = t; i < my_count; i += int(blockDim.x)) {
            const uint4 val = local_src[my_begin + i];
            for (int p = 0; p < ng; ++p) {
                if (p != r) rank_data(l, p)[bank_base + i] = val;
            }
        }
        __threadfence_system();
        __syncthreads();
        if (t < ng && t != r) {
            sys_signal(&rank_bell(l, t)->stage[b][r].ready, epoch);
            if (!sys_await(&rank_bell(l, r)->stage[b][t].ready, epoch, l.counter, l.timeout_cycles)) {
                atomicExch(&bad, 1u);
            }
        }
        __syncthreads();
        if (bad) return;
    } else {
        uint4* my_data = rank_data(l, r);
        const size_t bank_base = size_t(epoch & 1u) * kHostBankVecs + size_t(b) * kCtaSlotVecs;
        for (int i = t; i < my_count; i += int(blockDim.x)) {
            my_data[bank_base + i] = local_src[my_begin + i];
        }
        __threadfence_system();
        __syncthreads();
        if (t < ng && t != r) {
            sys_signal(&rank_bell(l, t)->stage[b][r].ready, epoch);
            if (!sys_await(&rank_bell(l, r)->stage[b][t].ready, epoch, l.counter, l.timeout_cycles)) {
                atomicExch(&bad, 1u);
            }
        }
        __syncthreads();
        if (bad) return;
    }

    for (int p = 0; p < ng; ++p) {
        const int p_vw = rank_vw(p);
        const int p_off = rank_voff(p);
        const int p_total = rows * p_vw;
        const int p_begin = int((int64_t(p_total) * b) / kGatherCtas);
        const int p_count = int((int64_t(p_total) * (b + 1)) / kGatherCtas) - p_begin;
        const uint4* src_ptr = nullptr;
        if (p == r) {
            src_ptr = local_src + p_begin;
        } else if (l.peer) {
            src_ptr = rank_data(l, r) + size_t(epoch & 1u) * kPeerBankVecs +
                      (size_t(p) * kGatherCtas + size_t(b)) * kCtaSlotVecs;
        } else {
            src_ptr = rank_data(l, p) + size_t(epoch & 1u) * kHostBankVecs + size_t(b) * kCtaSlotVecs;
        }
        for (int i = t; i < p_count; i += int(blockDim.x)) {
            const int v_idx = p_begin + i;
            const int row = v_idx / p_vw;
            const int col = v_idx - row * p_vw;
            full_dst[size_t(row) * size_t(total_vw) + size_t(p_off + col)] = src_ptr[i];
        }
    }
}

__global__ void ungated_mean_kernel(target::Means a, __nv_bfloat16* out) {
    const int d = int(threadIdx.x & 15) * 8;
    const size_t h = size_t(blockIdx.x) * size_t(blockDim.x / 16) + size_t(threadIdx.x / 16);
    const auto* p = a.p + h * size_t(a.stride);
    float y[8] = {};
    float mass = 0.f;
    if (!a.first) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) y[j] = target::total(const_cast<target::Mean*>(p))->y[d + j];
        mass = target::total(const_cast<target::Mean*>(p))->mass;
        p += target::head;
    }
    const int at = target::mean_index(d) / 8;
    #pragma unroll 4
    for (int i = 0; i < a.n; ++i) {
        const float m = p[i].mass;
        if (!m) continue;
        const uint4 v = reinterpret_cast<const uint4*>(p[i].y)[at];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            y[j] = fmaf(__half2float(reinterpret_cast<const half*>(&v)[j]), m, y[j]);
        }
        mass += m;
    }
    uint4 z;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        reinterpret_cast<__nv_bfloat16*>(&z)[j] = __nv_bfloat16(y[j] / mass);
    }
    *reinterpret_cast<uint4*>(out + h * 128 + d) = z;
}

__global__ void gate_sigmoid_kernel(const uint4* gate, uint4* out, int vecs) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= vecs) return;
    const uint4 g = gate[idx];
    uint4 s;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float gv = float(reinterpret_cast<const __nv_bfloat16*>(&g)[j]);
        reinterpret_cast<__nv_bfloat16*>(&s)[j] = __nv_bfloat16(1.f / (1.f + expf(-gv)));
    }
    out[idx] = s;
}

// Single 3-way exchange for TP3 attention:
// Rank 0 posts u_0 [rows, 2048] (256 uint4/row), Rank 2 posts u_1 [rows, 2048] (256 uint4/row),
// Rank 1 posts gate sigmoid s [rows, 4096] (512 uint4/row).
// Every rank forms out[row, 0..4095] = BF16(float(u) * float(s)), bit-identical to gated_mean.
__global__ void exchange_attn_tp3_kernel(RankLink l, const uint4* local_part,
                                         uint4* full_out, int rows) {
    const int r = l.id;
    const int b = int(blockIdx.x);
    const int t = int(threadIdx.x);
    constexpr int kHalfVecs = 2048 / 8; // 256 uint4s per row
    constexpr int kFullVecs = 4096 / 8; // 512 uint4s per row

    __shared__ unsigned epoch;
    __shared__ unsigned bad;
    if (t == 0) {
        epoch = ++l.counter->seq[b];
        bad = atomicAdd(&l.counter->fault, 0u);
    }
    __syncthreads();
    if (bad) return;

    // Partition by half-row units (rows * 256 uint4s): rank 0 & 2 have 1x, rank 1 has 2x.
    const int half_total = rows * kHalfVecs;
    const int half_begin = int((int64_t(half_total) * b) / kGatherCtas);
    const int half_count = int((int64_t(half_total) * (b + 1)) / kGatherCtas) - half_begin;

    if (l.peer) {
        // Two-hop unidirectional P2P ring (r -> next) across the 3 ranks.
        const int next = (r + 1) % 3;
        const int prev = (r + 2) % 3;
        uint4* next_data = rank_data(l, next);
        uint4* my_data = rank_data(l, r);
        GatheredBells* next_bell = rank_bell(l, next);
        GatheredBells* my_bell = rank_bell(l, r);
        const size_t bank = size_t(epoch & 1u) * kPeerBankVecs;
        const size_t my_slot = bank + (size_t(r) * kGatherCtas + size_t(b)) * kCtaSlotVecs;
        if (r == 1) {
            for (int i = t; i < half_count; i += int(blockDim.x)) {
                const int v_idx = half_begin + i;
                const int row = v_idx / kHalfVecs;
                const int col = v_idx - row * kHalfVecs;
                next_data[my_slot + i] = local_part[size_t(row) * kFullVecs + size_t(col)];
                next_data[my_slot + half_count + i] = local_part[size_t(row) * kFullVecs + size_t(kHalfVecs + col)];
            }
        } else {
            for (int i = t; i < half_count; i += int(blockDim.x)) {
                next_data[my_slot + i] = local_part[half_begin + i];
            }
        }
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            sys_signal(&next_bell->stage[b][r].ready, epoch);
            if (!sys_await(&my_bell->stage[b][prev].ready, epoch, l.counter, l.timeout_cycles)) {
                atomicExch(&bad, 1u);
            }
        }
        __syncthreads();
        if (bad) return;

        const int prev_vecs = (prev == 1) ? (2 * half_count) : half_count;
        const size_t prev_slot = bank + (size_t(prev) * kGatherCtas + size_t(b)) * kCtaSlotVecs;
        for (int i = t; i < prev_vecs; i += int(blockDim.x)) {
            next_data[prev_slot + i] = my_data[prev_slot + i];
        }
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            sys_signal(&next_bell->stage[b][prev].ready, epoch);
            if (!sys_await(&my_bell->stage[b][next].ready, epoch, l.counter, l.timeout_cycles)) {
                atomicExch(&bad, 1u);
            }
        }
        __syncthreads();
        if (bad) return;
    } else {
        uint4* my_data = rank_data(l, r);
        const size_t base = size_t(epoch & 1u) * kHostBankVecs + size_t(b) * kCtaSlotVecs;
        if (r == 1) {
            for (int i = t; i < half_count; i += int(blockDim.x)) {
                const int v_idx = half_begin + i;
                const int row = v_idx / kHalfVecs;
                const int col = v_idx - row * kHalfVecs;
                l.data[1][base + i] = local_part[size_t(row) * kFullVecs + size_t(col)];
                l.data[1][base + half_count + i] = local_part[size_t(row) * kFullVecs + size_t(kHalfVecs + col)];
            }
        } else {
            for (int i = t; i < half_count; i += int(blockDim.x)) {
                my_data[base + i] = local_part[half_begin + i];
            }
        }
        __threadfence_system();
        __syncthreads();
        if (t < 3 && t != r) {
            sys_signal(&rank_bell(l, t)->stage[b][r].ready, epoch);
            if (!sys_await(&rank_bell(l, r)->stage[b][t].ready, epoch, l.counter, l.timeout_cycles)) {
                atomicExch(&bad, 1u);
            }
        }
        __syncthreads();
        if (bad) return;
    }

    const uint4* u0_ptr = nullptr;
    const uint4* u1_ptr = nullptr;
    const uint4* s0_ptr = nullptr;
    const uint4* s1_ptr = nullptr;
    if (l.peer) {
        uint4* my_data = rank_data(l, r);
        const size_t bank = size_t(epoch & 1u) * kPeerBankVecs;
        u0_ptr = (r == 0) ? (local_part + half_begin)
                          : (my_data + bank + (size_t(0) * kGatherCtas + size_t(b)) * kCtaSlotVecs);
        u1_ptr = (r == 2) ? (local_part + half_begin)
                          : (my_data + bank + (size_t(2) * kGatherCtas + size_t(b)) * kCtaSlotVecs);
        if (r != 1) {
            const uint4* sb = my_data + bank + (size_t(1) * kGatherCtas + size_t(b)) * kCtaSlotVecs;
            s0_ptr = sb;
            s1_ptr = sb + half_count;
        }
    } else {
        const size_t bank = size_t(epoch & 1u) * kHostBankVecs + size_t(b) * kCtaSlotVecs;
        u0_ptr = (r == 0) ? (local_part + half_begin) : (l.data[0] + bank);
        u1_ptr = (r == 2) ? (local_part + half_begin) : (l.data[2] + bank);
        if (r != 1) {
            s0_ptr = l.data[1] + bank;
            s1_ptr = l.data[1] + bank + half_count;
        }
    }

    auto mul_bf16_8 = [](const uint4& u, const uint4& s) -> uint4 {
        uint4 z;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float uv = float(reinterpret_cast<const __nv_bfloat16*>(&u)[j]);
            const float sv = float(reinterpret_cast<const __nv_bfloat16*>(&s)[j]);
            reinterpret_cast<__nv_bfloat16*>(&z)[j] = __nv_bfloat16(uv * sv);
        }
        return z;
    };

    for (int i = t; i < half_count; i += int(blockDim.x)) {
        const int v_idx = half_begin + i;
        const int row = v_idx / kHalfVecs;
        const int col = v_idx - row * kHalfVecs;
        const uint4 u0 = u0_ptr[i];
        const uint4 u1 = u1_ptr[i];
        uint4 s0, s1;
        if (r == 1) {
            s0 = local_part[size_t(row) * kFullVecs + size_t(col)];
            s1 = local_part[size_t(row) * kFullVecs + size_t(kHalfVecs + col)];
        } else {
            s0 = s0_ptr[i];
            s1 = s1_ptr[i];
        }
        full_out[size_t(row) * kFullVecs + size_t(col)] = mul_bf16_8(u0, s0);
        full_out[size_t(row) * kFullVecs + size_t(kHalfVecs + col)] = mul_bf16_8(u1, s1);
    }
}

template <int MaxRows, int Top>
__global__ void merge_candidates_kernel(RankLink l, const draft::Candidate* src,
                                        draft::Candidate* dst, int rows) {
    constexpr int kMaxWords = (MaxRows * Top * sizeof(draft::Candidate) + 15) / 16;
    __shared__ uint4 lists[4][kMaxWords];
    __shared__ unsigned epoch;
    __shared__ unsigned bad;

    const int r = l.id;
    const int ng = l.size;
    const int t = int(threadIdx.x);
    const int words = (rows * Top * int(sizeof(draft::Candidate)) + 15) / 16;

    if (t == 0) {
        epoch = ++l.counter->fan;
        bad = atomicAdd(&l.counter->fault, 0u);
    }
    __syncthreads();
    if (bad) return;

    if (t < words) {
        uint4 v = {0u, 0u, 0u, 0u};
        const int elem0 = t * 2;
        const auto* c_src = reinterpret_cast<const uint2*>(src);
        if (elem0 < rows * Top) {
            const uint2 a = c_src[elem0];
            v.x = a.x;
            v.y = a.y;
        }
        if (elem0 + 1 < rows * Top) {
            const uint2 b = c_src[elem0 + 1];
            v.z = b.x;
            v.w = b.y;
        }
        lists[r][t] = v;
        if (l.peer) {
            const size_t base = size_t(epoch & 1u) * kPeerBankVecs + 4 * kMaxShardVecs + size_t(r) * kSmallSlotVecs;
            for (int p = 0; p < ng; ++p) {
                if (p != r) rank_data(l, p)[base + t] = v;
            }
        } else {
            const size_t base = size_t(epoch & 1u) * kHostBankVecs + kMaxShardVecs;
            rank_data(l, r)[base + t] = v;
        }
    }
    __threadfence_system();
    __syncthreads();

    if (t < ng && t != r) {
        sys_signal(&rank_bell(l, t)->fan[r].ready, epoch);
        if (!sys_await(&rank_bell(l, r)->fan[t].ready, epoch, l.counter, l.timeout_cycles)) {
            atomicExch(&bad, 1u);
        }
    }
    __syncthreads();
    if (bad) return;

    if (t < words) {
        uint4* my_data = rank_data(l, r);
        for (int p = 0; p < ng; ++p) {
            if (p != r) {
                if (l.peer) {
                    const size_t base = size_t(epoch & 1u) * kPeerBankVecs + 4 * kMaxShardVecs + size_t(p) * kSmallSlotVecs;
                    lists[p][t] = my_data[base + t];
                } else {
                    const size_t base = size_t(epoch & 1u) * kHostBankVecs + kMaxShardVecs;
                    lists[p][t] = rank_data(l, p)[base + t];
                }
            }
        }
    }
    __syncthreads();

    if (t < rows) {
        unsigned cursors = 0u;
        for (int j = 0; j < Top; ++j) {
            draft::Candidate best{-INFINITY, INT_MAX};
            int winner = 0;
            for (int p = 0; p < ng; ++p) {
                const int idx = int((cursors >> (p * 8)) & 255u);
                const auto a = reinterpret_cast<const draft::Candidate*>(lists[p])[t * Top + idx];
                if (a.score > best.score || (a.score == best.score && a.id < best.id)) {
                    best = a;
                    winner = p;
                }
            }
            cursors += 1u << (winner * 8);
            dst[t * Top + j] = best;
        }
    }
}

__global__ void merge_gumbel_kernel(RankLink l, const GumbelItem* src,
                                    draft::Candidate* dst, int rows) {
    __shared__ uint4 lists[4][16];
    __shared__ unsigned epoch;
    __shared__ unsigned bad;

    const int r = l.id;
    const int ng = l.size;
    const int t = int(threadIdx.x);

    if (t == 0) {
        epoch = ++l.counter->fan;
        bad = atomicAdd(&l.counter->fault, 0u);
    }
    __syncthreads();
    if (bad) return;

    if (t < rows) {
        const uint4 v = reinterpret_cast<const uint4*>(src)[t];
        lists[r][t] = v;
        if (l.peer) {
            const size_t base = size_t(epoch & 1u) * kPeerBankVecs + 4 * kMaxShardVecs + size_t(r) * kSmallSlotVecs;
            for (int p = 0; p < ng; ++p) {
                if (p != r) rank_data(l, p)[base + t] = v;
            }
        } else {
            const size_t base = size_t(epoch & 1u) * kHostBankVecs + kMaxShardVecs;
            rank_data(l, r)[base + t] = v;
        }
    }
    __threadfence_system();
    __syncthreads();

    if (t < ng && t != r) {
        sys_signal(&rank_bell(l, t)->fan[r].ready, epoch);
        if (!sys_await(&rank_bell(l, r)->fan[t].ready, epoch, l.counter, l.timeout_cycles)) {
            atomicExch(&bad, 1u);
        }
    }
    __syncthreads();
    if (bad) return;

    if (t < rows) {
        uint4* my_data = rank_data(l, r);
        for (int p = 0; p < ng; ++p) {
            if (p != r) {
                if (l.peer) {
                    const size_t base = size_t(epoch & 1u) * kPeerBankVecs + 4 * kMaxShardVecs + size_t(p) * kSmallSlotVecs;
                    lists[p][t] = my_data[base + t];
                } else {
                    const size_t base = size_t(epoch & 1u) * kHostBankVecs + kMaxShardVecs;
                    lists[p][t] = rank_data(l, p)[base + t];
                }
            }
        }
    }
    __syncthreads();

    if (t < rows) {
        GumbelItem best{-INFINITY, INT_MAX, 0};
        for (int p = 0; p < ng; ++p) {
            const auto a = reinterpret_cast<const GumbelItem*>(lists[p])[t];
            const bool a_ok = (a.id != INT_MAX) && !isnan(a.score);
            const bool b_ok = (best.id != INT_MAX) && !isnan(best.score);
            if (a_ok && (!b_ok || a.score > best.score || (a.score == best.score && a.id < best.id))) {
                best = a;
            }
        }
        if (best.id == INT_MAX || isnan(best.score)) {
            dst[t] = {-INFINITY, 0};
        } else {
            dst[t] = {static_cast<float>(best.score), best.id};
        }
    }
}

__global__ void all_gather_small_kernel(RankLink l, const uint4* src,
                                        uint4* dst, int words) {
    __shared__ unsigned epoch;
    __shared__ unsigned bad;

    const int r = l.id;
    const int ng = l.size;
    const int t = int(threadIdx.x);

    if (t == 0) {
        epoch = ++l.counter->fan;
        bad = atomicAdd(&l.counter->fault, 0u);
    }
    __syncthreads();
    if (bad) return;

    const size_t peer_base = size_t(epoch & 1u) * kPeerBankVecs + 4 * kMaxShardVecs + size_t(r) * kSmallSlotVecs;
    const size_t host_base = size_t(epoch & 1u) * kHostBankVecs + kMaxShardVecs;
    for (int i = t; i < words; i += int(blockDim.x)) {
        const uint4 v = src[i];
        dst[size_t(r) * size_t(words) + size_t(i)] = v;
        if (l.peer) {
            for (int p = 0; p < ng; ++p) {
                if (p != r) rank_data(l, p)[peer_base + size_t(i)] = v;
            }
        } else {
            rank_data(l, r)[host_base + size_t(i)] = v;
        }
    }
    __threadfence_system();
    __syncthreads();

    if (t < ng && t != r) {
        sys_signal(&rank_bell(l, t)->fan[r].ready, epoch);
        if (!sys_await(&rank_bell(l, r)->fan[t].ready, epoch, l.counter, l.timeout_cycles)) {
            atomicExch(&bad, 1u);
        }
    }
    __syncthreads();
    if (bad) return;

    uint4* my_data = rank_data(l, r);
    for (int p = 0; p < ng; ++p) {
        if (p == r) continue;
        const uint4* peer_src = l.peer
            ? (my_data + size_t(epoch & 1u) * kPeerBankVecs + 4 * kMaxShardVecs + size_t(p) * kSmallSlotVecs)
            : (rank_data(l, p) + host_base);
        for (int i = t; i < words; i += int(blockDim.x)) {
            dst[size_t(p) * size_t(words) + size_t(i)] = peer_src[i];
        }
    }
}

} // namespace

bool Group::init(const std::vector<int>& devices, bool allow_p2p) {
    if (count_ != 0 || (devices.size() != 2 && devices.size() != 3)) {
        return false;
    }
    for (int d : devices) {
        if (d < 0 || std::count(devices.begin(), devices.end(), d) != 1) return false;
    }
    count_ = int(devices.size());
    peer_ = allow_p2p;
    uint64_t timeout_cycles = 60000000000ULL;
    if (const char* env_ms = std::getenv("GLIMMER_TP_TIMEOUT_MS"); env_ms && *env_ms) {
        char* endp = nullptr;
        const unsigned long long ms = std::strtoull(env_ms, &endp, 10);
        if (endp != env_ms && *endp == '\0' && ms >= 100ULL && ms <= 600000ULL) {
            timeout_cycles = uint64_t(ms) * 2000000ULL;
        }
    }
    static std::mutex s_peer_mu;
    static bool s_peer_enabled[32][32]{};
    for (int i = 0; i < count_; ++i) {
        dev_[i] = devices[size_t(i)];
        if (cudaSetDevice(dev_[i]) != cudaSuccess) return false;
        if (peer_) {
            for (int j : devices) {
                if (j == dev_[i]) continue;
                int can = 0;
                if (cudaDeviceCanAccessPeer(&can, dev_[i], j) != cudaSuccess || !can) {
                    cudaGetLastError();
                    peer_ = false;
                    break;
                }
                std::lock_guard<std::mutex> lk(s_peer_mu);
                if (dev_[i] < 32 && j < 32 && s_peer_enabled[dev_[i]][j]) {
                    continue;
                }
                const auto e = cudaDeviceEnablePeerAccess(j, 0);
                if (e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled) {
                    if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                    if (dev_[i] < 32 && j < 32) s_peer_enabled[dev_[i]][j] = true;
                } else {
                    cudaGetLastError();
                    peer_ = false;
                    break;
                }
            }
        }
    }

    const size_t data_bytes = 2 * (peer_ ? kPeerBankVecs : kHostBankVecs) * sizeof(uint4);
    const unsigned host_flags = cudaHostAllocPortable | cudaHostAllocMapped;

    for (int i = 0; i < count_; ++i) {
        auto& r = ranks_[i];
        r.id = i;
        r.size = count_;
        r.peer = peer_;
        r.timeout_cycles = timeout_cycles;
        if (cudaSetDevice(dev_[i]) != cudaSuccess) return false;
        if (cudaMalloc(&r.counter, sizeof(GatheredCounters)) != cudaSuccess ||
            cudaMemset(r.counter, 0, sizeof(GatheredCounters)) != cudaSuccess) {
            return false;
        }
        if (peer_) {
            if (cudaMalloc(&r.bell[i], sizeof(GatheredBells)) != cudaSuccess ||
                cudaMemset(r.bell[i], 0, sizeof(GatheredBells)) != cudaSuccess ||
                cudaMalloc(&r.data[i], data_bytes) != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess) {
                return false;
            }
        } else {
            if (cudaHostAlloc(&host_bell_[i], sizeof(GatheredBells), host_flags) != cudaSuccess ||
                cudaHostAlloc(&host_data_[i], data_bytes, host_flags) != cudaSuccess) {
                return false;
            }
            *static_cast<GatheredBells*>(host_bell_[i]) = GatheredBells{};
            if (cudaDeviceSynchronize() != cudaSuccess) return false;
        }
    }

    for (int j = 0; j < count_; ++j) {
        if (cudaSetDevice(dev_[j]) != cudaSuccess) return false;
        ranks_[j].peer = peer_;
        for (int i = 0; i < count_; ++i) {
            if (peer_) {
                ranks_[j].bell[i] = ranks_[i].bell[i];
                ranks_[j].data[i] = ranks_[i].data[i];
            } else {
                if (cudaHostGetDevicePointer(&ranks_[j].bell[i], host_bell_[i], 0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&ranks_[j].data[i], host_data_[i], 0) != cudaSuccess) {
                    return false;
                }
            }
        }
    }
    return true;
}

Group::~Group() {
    for (int i = 0; i < count_; ++i) {
        cudaSetDevice(dev_[i]);
        if (ranks_[i].counter) cudaFree(ranks_[i].counter);
        if (peer_) {
            if (ranks_[i].bell[i]) cudaFree(ranks_[i].bell[i]);
            if (ranks_[i].data[i]) cudaFree(ranks_[i].data[i]);
        } else {
            if (host_bell_[i]) cudaFreeHost(host_bell_[i]);
            if (host_data_[i]) cudaFreeHost(host_data_[i]);
        }
    }
}

bool Group::healthy() const {
    if (count_ <= 0) return false;
    for (int i = 0; i < count_; ++i) {
        unsigned f = 1u;
        if (cudaSetDevice(dev_[i]) != cudaSuccess ||
            cudaMemcpy(&f, &ranks_[i].counter->fault, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess ||
            f != 0u) {
            return false;
        }
    }
    return true;
}

cudaError_t all_gather_bf16(RankLink link, const __nv_bfloat16* local_src,
                            __nv_bfloat16* full_dst, int rows,
                            int w0, int w1, int w2, cudaStream_t st) {
    if (rows <= 0 || (link.size != 2 && link.size != 3) ||
        (w0 % 8) != 0 || (w1 % 8) != 0 || (link.size == 3 && (w2 % 8) != 0) ||
        ((uintptr_t(local_src) | uintptr_t(full_dst)) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }
    const int max_w = std::max({w0, w1, link.size == 3 ? w2 : 0});
    if (max_w <= 0) {
        return cudaErrorInvalidValue;
    }
    const int max_step = std::min(512, int(kMaxShardVecs / size_t(max_w / 8)));
    if (max_step <= 0) {
        return cudaErrorInvalidValue;
    }
    const int my_w = (link.id == 0) ? w0 : (link.id == 1 ? w1 : w2);
    const int total_w = w0 + w1 + (link.size == 3 ? w2 : 0);
    for (int r0 = 0; r0 < rows; r0 += max_step) {
        const int sub = std::min(max_step, rows - r0);
        all_gather_bf16_kernel<<<kGatherCtas, 256, 0, st>>>(
            link,
            reinterpret_cast<const uint4*>(local_src + size_t(r0) * size_t(my_w)),
            reinterpret_cast<uint4*>(full_dst + size_t(r0) * size_t(total_w)),
            sub, w0 / 8, w1 / 8, w2 / 8);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

cudaError_t compute_ungated_mean(const target::Means& means, __nv_bfloat16* out,
                                 int rows, cudaStream_t st) {
    const int vectors = rows * means.heads;
    if (vectors <= 0 || (vectors % 8) != 0) return cudaErrorInvalidValue;
    ungated_mean_kernel<<<vectors / 8, 128, 0, st>>>(means, out);
    return cudaGetLastError();
}

cudaError_t compute_gate_sigmoid(const __nv_bfloat16* gate, __nv_bfloat16* out,
                                 int count, cudaStream_t st) {
    if (count <= 0 || (count % 8) != 0) return cudaErrorInvalidValue;
    const int vecs = count / 8;
    gate_sigmoid_kernel<<<(vecs + 255) / 256, 256, 0, st>>>(
        reinterpret_cast<const uint4*>(gate), reinterpret_cast<uint4*>(out), vecs);
    return cudaGetLastError();
}

cudaError_t exchange_attn_tp3(RankLink link, const __nv_bfloat16* local_part,
                              __nv_bfloat16* full_out, int rows, cudaStream_t st) {
    if (link.size != 3 || rows <= 0 ||
        ((uintptr_t(local_part) | uintptr_t(full_out)) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }
    const size_t local_stride = (link.id == 1) ? 4096 : 2048;
    for (int r0 = 0; r0 < rows; r0 += 512) {
        const int sub = std::min(512, rows - r0);
        exchange_attn_tp3_kernel<<<kGatherCtas, 256, 0, st>>>(
            link,
            reinterpret_cast<const uint4*>(local_part + size_t(r0) * local_stride),
            reinterpret_cast<uint4*>(full_out + size_t(r0) * 4096),
            sub);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

cudaError_t merge_candidates(RankLink link, const draft::Candidate* local_in,
                             draft::Candidate* out, int rows, bool draft16, cudaStream_t st) {
    if ((link.size != 2 && link.size != 3) || rows <= 0 || rows > 16) {
        return cudaErrorInvalidValue;
    }
    if (draft16) {
        merge_candidates_kernel<16, 16><<<1, 128, 0, st>>>(link, local_in, out, rows);
    } else {
        merge_candidates_kernel<16, 1><<<1, 32, 0, st>>>(link, local_in, out, rows);
    }
    return cudaGetLastError();
}

cudaError_t merge_gumbel(RankLink link, const GumbelItem* local_in,
                         draft::Candidate* out, int rows, cudaStream_t st) {
    if ((link.size != 2 && link.size != 3) || rows <= 0 || rows > 16) {
        return cudaErrorInvalidValue;
    }
    merge_gumbel_kernel<<<1, 32, 0, st>>>(link, local_in, out, rows);
    return cudaGetLastError();
}

cudaError_t all_gather_small(RankLink link, const void* local_src,
                             void* all_dst, size_t bytes, cudaStream_t st) {
    if ((link.size != 2 && link.size != 3) || bytes == 0 || (bytes & 15u) != 0u ||
        bytes > kSmallSlotVecs * sizeof(uint4) || !local_src || !all_dst || local_src == all_dst ||
        ((uintptr_t(local_src) | uintptr_t(all_dst)) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }
    const int words = int(bytes / sizeof(uint4));
    all_gather_small_kernel<<<1, 256, 0, st>>>(
        link, reinterpret_cast<const uint4*>(local_src), reinterpret_cast<uint4*>(all_dst), words);
    return cudaGetLastError();
}

} // namespace glimmer::tp_gathered
