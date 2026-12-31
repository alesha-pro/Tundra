// SPDX-License-Identifier: MIT
// Adapted in part from bpx03/QEngine (MIT); see notices/QENGINE-BPX03-MIT.txt.
#include "glimmer/kernels/attn_paged.cuh"
#include "glimmer/kernels/attn_mean.cuh"
#include <algorithm>
#include <cuda_fp16.h>
#include <stdexcept>
#include <type_traits>

namespace glimmer::target {
namespace {

using U = unsigned;
#define PG_D __device__ __forceinline__

PG_D void imma_s8(int (&d)[4], const uint4& a, U x, U y, bool first) {
    if (first) {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x), "r"(y), "r"(0));
    } else {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x), "r"(y));
    }
}

constexpr float kProbOffset = 12582912.f;

PG_D void imma_u8(int (&d)[4], const uint4& a, U x, U y, bool first) {
    if (first) {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x), "r"(y), "r"(__float_as_int(kProbOffset)));
    } else {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x), "r"(y));
    }
}

PG_D float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}

PG_D float fast_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}

PG_D U prmt32(U a, U b, U s) {
    U y;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(y) : "r"(a), "r"(b), "r"(s));
    return y;
}

PG_D void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                 :
                 : "r"(U(__cvta_generic_to_shared(dst))), "l"(src)
                 : "memory");
}

__host__ __device__ inline int paged_key_index(int s, int d) {
    return d ^ ((s & 1) * 16);
}

__host__ __device__ inline int paged_value_index(int s, int d) {
    const int r = d / 16, j = d % 16, t = (s % 8) / 2;
    return (j / 2) * 512 + (r * 4 + t) * 16 + (j % 2) * 8 + (s / 8) * 2 + (s % 2);
}

__host__ __device__ inline int global_layer_ord(int layer) { return layer >> 2; }
__host__ __device__ inline int local_layer_ord(int layer) { return layer - (layer >> 2); }

struct PagedQuery {
    signed char code[128];
    float scale;
    int pad[31];
};
static_assert(sizeof(PagedQuery) == 128 * sizeof(B));

template <class F>
PG_D float warp_fold(float x, F f) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        x = f(x, __shfl_xor_sync(~0u, x, d));
    }
    return x;
}

PG_D float pack_v4(const float (&x)[4], unsigned char* codes, unsigned char* steps) {
    const int l = threadIdx.x & 31;
    const float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    const float scale = fmaxf(warp_fold(m, [](float a, float b) { return fmaxf(a, b); }), 1e-12f) * (1.f / 112.f);
    const float inv = 1.f / scale;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float y = x[j] * inv;
        float p = fabsf(y);
        #pragma unroll
        for (int i = 1; i < 8; i *= 2) {
            p = fmaxf(p, __shfl_xor_sync(~0u, p, i));
        }
        int step = min(max(int(ceilf(p * (1.f / 7.f) - 1e-4f)), 1), 16) - 1;
        const int at = l + 32 * j;
        int c = min(max(__float2int_rn(y / float(step + 1)), -7), 7) + 8;
        c |= __shfl_xor_sync(~0u, c, 4) << 4;
        if (!(l & 4)) codes[(at / 8) * 4 + (at % 4)] = static_cast<unsigned char>(c);
        step |= __shfl_xor_sync(~0u, step, 8) << 4;
        if (!(l % 16)) steps[at / 16] = static_cast<unsigned char>(step);
    }
    return scale;
}

template <bool Packed>
PG_D std::conditional_t<Packed, KVPacked, KVBlock>* locate_kv_block(
    const PagedKvView& kv, int layer, bool global, int slot, int t_pos, int g) {
    using Block = std::conditional_t<Packed, KVPacked, KVBlock>;
    if (global) {
        const int page_idx = t_pos / kPageTokens;
        const int32_t phys_page = kv.page_tables[size_t(slot) * size_t(kv.max_pages_per_slot) + size_t(page_idx)];
        const int blk_in_page = (t_pos % kPageTokens) / 32;
        const int gl = global_layer_ord(layer);
        const size_t offset = ((size_t(phys_page) * kGlobalLayers + size_t(gl)) * kBlocksPerPage + size_t(blk_in_page)) *
                                  size_t(kv.groups) +
                              size_t(g);
        return static_cast<Block*>(kv.global_pool) + offset;
    }
    const int ll = local_layer_ord(layer);
    const int ring_blocks = ring8 / 32;
    const int blk_in_ring = (t_pos % ring8) / 32;
    const size_t offset = ((size_t(slot) * kLocalLayers + size_t(ll)) * size_t(ring_blocks) + size_t(blk_in_ring)) *
                              size_t(kv.groups) +
                          size_t(g);
    return reinterpret_cast<Block*>(static_cast<KVBlock*>(kv.local_pool) + offset);
}

template <bool Packed>
__global__ void encode_paged(PagedKvView kv, int layer, bool global, int heads,
                             const int* row_slot, const int* row_pos,
                             B* q, const B* k, const B* v) {
    const int r = blockIdx.y;
    const int l = threadIdx.x & 31;
    const int h = 4 * int(blockIdx.x) + int(threadIdx.x >> 5);
    const int g = h - heads;
    if (g >= kv.groups) return;

    const int slot = row_slot[r];
    const int t = row_pos[r];
    const bool is_query = g < 0;
    const B* src = is_query ? (q + (size_t(r) * size_t(heads) + size_t(h)) * 128)
                            : (k + (size_t(r) * size_t(kv.groups) + size_t(g)) * 128);
    float x[4];
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = float(src[l + 32 * j]);
        sum = fmaf(x[j], x[j], sum);
    }
    float inv = 1.f / sqrtf(warp_fold(sum, [](float a, float b) { return a + b; }) * (1.f / 128.f) + 1e-5f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] *= is_query ? (inv * 3.87f) : inv;
    }
    if (!global) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float angle = float(t) * (1.f / powf(500000.f, float(l + j * 32) / 64.f));
            float sn, cs;
            sincosf(angle, &sn, &cs);
            const float u = x[j], w = x[j + 2];
            x[j] = u * cs - w * sn;
            x[j + 2] = w * cs + u * sn;
        }
    }
    auto peak = [&](const float (&vals)[4]) {
        const float m = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
        return fmaxf(warp_fold(m, [](float a, float b) { return fmaxf(a, b); }), 1e-12f) * (1.f / 127.f);
    };
    float scale = peak(x);
    inv = 1.f / scale;
    if (is_query) {
        auto& out = reinterpret_cast<PagedQuery*>(q)[size_t(r) * size_t(heads) + size_t(h)];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out.code[l + 32 * j] = static_cast<signed char>(__float2int_rn(x[j] * inv));
        }
        if (!l) out.scale = scale * 0.12751743f;
        return;
    }

    auto& out = *locate_kv_block<Packed>(kv, layer, global, slot, t, g);
    const int s = t & 31;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out.k[s][paged_key_index(s, l + 32 * j)] = static_cast<signed char>(__float2int_rn(x[j] * inv));
        x[j] = float(v[(size_t(r) * size_t(kv.groups) + size_t(g)) * 128 + l + 32 * j]);
    }
    if (!l) out.scale[s / 2][s % 2] = scale;
    if constexpr (Packed) {
        scale = pack_v4(x, out.v[s], out.steps[s]);
    } else {
        scale = peak(x);
        inv = 1.f / scale;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out.v[paged_value_index(s, l + 32 * j)] = static_cast<signed char>(__float2int_rn(x[j] * inv));
        }
    }
    if (!l) {
        out.scale[s / 2][2 + (s % 2)] = log2f(scale);
        out.inverse[s] = 1.f / scale;
    }
}

PG_D uint2 expand_v4(U x, U step) {
    constexpr U H = 0x80808080u;
    const U c = 8u * step * 0x01010101u;
    auto minus = [&](U y) { return ((y | H) - (c & ~H)) ^ ((y ^ ~c) & H); };
    return {minus((x & 0x0f0f0f0fu) * step), minus(((x >> 4) & 0x0f0f0f0fu) * step)};
}

PG_D void transpose4(U (&x)[4]) {
    const U a = prmt32(x[0], x[1], 0x5140), b = prmt32(x[2], x[3], 0x5140);
    const U c = prmt32(x[0], x[1], 0x7362), d = prmt32(x[2], x[3], 0x7362);
    x[0] = prmt32(a, b, 0x5410);
    x[1] = prmt32(a, b, 0x7632);
    x[2] = prmt32(c, d, 0x5410);
    x[3] = prmt32(c, d, 0x7632);
}

PG_D void unpack_pair(const KVPacked* in, KVBlock* out) {
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        reinterpret_cast<uint4*>(out[i / 256].k)[i % 256] =
            reinterpret_cast<const uint4*>(in[i / 256].k)[i % 256];
    }
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const int b = i / 64, t = i % 4, w = (i / 4) % 16;
        U x[2][2][4];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int s = 2 * t + (p % 2) + (p / 2) * 8;
            const U step = ((in[b].steps[s][w / 2] >> ((w % 2) * 4)) & 15u) + 1u;
            const uint2 y = expand_v4(reinterpret_cast<const U*>(in[b].v[s])[w], step);
            x[0][p / 4][p % 4] = y.x;
            x[1][p / 4][p % 4] = y.y;
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            transpose4(x[j][0]);
            transpose4(x[j][1]);
            #pragma unroll
            for (int e = 0; e < 4; e += 2) {
                *reinterpret_cast<uint4*>(out[b].v + ((w % 2) * 4 + 2 * j + e / 2) * 512 + ((w / 2) * 4 + t) * 16) =
                    {x[j][0][e], x[j][1][e], x[j][0][e + 1], x[j][1][e + 1]};
            }
        }
    }
    for (int i = threadIdx.x; i < 48; i += blockDim.x) {
        reinterpret_cast<uint4*>(out[i / 24].scale)[i % 24] =
            reinterpret_cast<const uint4*>(in[i / 24].scale)[i % 24];
    }
}

constexpr int kKeyTile = 64;
constexpr int kCrowd = 8;

// Up to 8 warps (8 rows of 16 query heads) belonging to the same slot and
// sharing identical seg_tiles(global, pos) and local-window segment origin.
// When row_count == 1 (e.g. multi-slot decode across distinct slots), only 1
// warp (or 4 warps when Packed) runs, giving exact per-slot isolation.
template <bool Packed>
__global__ __launch_bounds__(32 * kCrowd, 1) void attend_paged_subrun(
    PagedKvView kv, int layer, bool global, int heads,
    int row_begin, int row_count,
    const int* row_slot, const int* row_pos,
    const PagedQuery* q, Mean* out, int stride) {
    using Block = std::conditional_t<Packed, KVPacked, KVBlock>;
    __shared__ __align__(16) KVBlock stage[Packed ? 1 : 2][2];
    __shared__ __align__(16) KVPacked compact[Packed ? 2 : 1];
    __shared__ uint4 q_codes[kCrowd][3][32];
    __shared__ float2 q_masses[kCrowd][32];
    __shared__ int w_meta[kCrowd][4]; // [row, my_pos, my_tile_start, active]

    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int l = threadIdx.x & 31;
    const int r = l >> 2;
    const int t = l & 3;
    const int g = int(blockIdx.y);
    const int seg_idx = int(blockIdx.x);

    const int local_idx = int(blockIdx.z) * warps + warp;
    const bool active_row = local_idx < row_count;
    const int row = row_begin + (active_row ? local_idx : 0);

    const int team_first = row_begin + int(blockIdx.z) * warps;
    const int team_last = row_begin + min(row_count, int(blockIdx.z + 1) * warps) - 1;
    const int slot = row_slot[team_first];
    const int pos_first = row_pos[team_first];
    const int pos_last = row_pos[team_last];
    const int my_pos = row_pos[row];

    const int seg_len = seg_tiles(global, pos_first) * kKeyTile;
    const int low_first = global ? 0 : max(0, pos_first - (window - 1));
    const int low_my = global ? 0 : max(0, my_pos - (window - 1));
    const int seg_origin = (low_first / seg_len) * seg_len + seg_idx * seg_len;
    const int start = max(seg_origin, (low_first / kKeyTile) * kKeyTile);
    const int end = min(seg_origin + seg_len, pos_last + 1);

    if (l == 0) {
        w_meta[warp][0] = row;
        w_meta[warp][1] = my_pos;
        w_meta[warp][2] = max(seg_origin, (low_my / kKeyTile) * kKeyTile);
        w_meta[warp][3] = active_row ? 1 : 0;
    }

    auto record_mean = [&](int head_in_group) -> Mean& {
        return out[size_t(row * heads + g * 16 + head_in_group) * size_t(stride) + size_t(seg_idx)];
    };

    if (start >= end) {
        if (active_row && !t) {
            record_mean(r).mass = 0.f;
            record_mean(r + 8).mass = 0.f;
        }
        return;
    }

    auto fetch = [&](int at, int buf) {
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const auto* src = reinterpret_cast<const uint4*>(
                locate_kv_block<Packed>(kv, layer, global, slot, at + 32 * b, g));
            uint4* dst = nullptr;
            if constexpr (Packed) {
                dst = reinterpret_cast<uint4*>(compact + b);
            } else {
                dst = reinterpret_cast<uint4*>(&stage[buf][b]);
            }
            for (int i = threadIdx.x; i < int(sizeof(Block) / 16); i += blockDim.x) {
                cp16(dst + i, src + i);
            }
        }
    };

    fetch(start, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

    float scale[2] = {0.f, 0.f};
    uint4 query[4] = {};
    if (active_row) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto& z = q[size_t(row) * size_t(heads) + size_t(g * 16 + r + 8 * i)];
            const auto* w = reinterpret_cast<const U*>(z.code + 32 * t);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (i) {
                    query[j].y = w[2 * j];
                    query[j].w = w[2 * j + 1];
                } else {
                    query[j].x = w[2 * j];
                    query[j].z = w[2 * j + 1];
                }
            }
            scale[i] = z.scale;
        }
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            q_codes[warp][j][l] = query[1 + j];
        }
    }
    float acc[16][4] = {};
    float total[2] = {0.f, 0.f};
    q_masses[warp][l] = {0.f, 0.f};
    const int even = r * 128 + t * 32 + (r & 1) * 16;
    const int odd = even ^ 16;

    #pragma unroll 1
    for (int at = start, buf = 0; at < end; at += kKeyTile, buf ^= !Packed) {
        if constexpr (Packed) {
            asm volatile("cp.async.wait_all;" ::: "memory");
            __syncthreads();
            unpack_pair(compact, stage[0]);
            __syncthreads();
            if (at + kKeyTile < end) fetch(at + kKeyTile, 0);
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else {
            if (at + kKeyTile < end) fetch(at + kKeyTile, buf ^ 1);
            asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
        }

        // Skip tiles completely outside this row's own [low_my, my_pos] window
        // so batched rows execute the exact same sequence of tiles as M=1.
        const int cur_pos = w_meta[warp][1];
        const int my_tile_start = w_meta[warp][2];
        if (w_meta[warp][3] && at >= my_tile_start && at <= cur_pos) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                query[1 + j] = q_codes[warp][j][l];
            }
            float u[8][4];
            float peak[2] = {0.f, 0.f};
            #pragma unroll
            for (int o = 0; o < 8; ++o) {
                const auto& b = stage[buf][o >> 2];
                const int key = (o & 3) * 8;
                const uint4 x = *reinterpret_cast<const uint4*>(b.k[key] + even);
                const uint4 y = *reinterpret_cast<const uint4*>(b.k[key] + odd);
                int d[4];
                imma_s8(d, query[0], x.x, x.y, true);
                imma_s8(d, query[1], x.z, x.w, false);
                imma_s8(d, query[2], y.x, y.y, false);
                imma_s8(d, query[3], y.z, y.w, false);
                const float4 s = *reinterpret_cast<const float4*>(b.scale[key / 2 + t]);
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    u[o][z] = fmaf(float(d[z]) * ((z & 1) ? s.y : s.x), scale[z >> 1], (z & 1) ? s.w : s.z);
                }
            }
            if (at + kKeyTile > cur_pos + 1 || (!global && at <= cur_pos - window)) {
                const U past = U(cur_pos - at - 2 * t);
                const U reach = global ? (1u << 31) : U(window);
                #pragma unroll
                for (int o = 0; o < 8; ++o) {
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        if (past - U(o * 8 + (z & 1)) >= reach) {
                            u[o][z] = -1e30f;
                        }
                    }
                }
            }
            const float2 prev_m = q_masses[warp][l];
            float mass[2] = {prev_m.x, prev_m.y};
            #pragma unroll
            for (int o = 0; o < 8; ++o) {
                const float2 v_inv = *reinterpret_cast<const float2*>(stage[buf][o >> 2].inverse + (o & 3) * 8 + 2 * t);
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const float w = u[o][z] = fast_exp2(u[o][z]);
                    mass[z >> 1] = fmaf(w, (z & 1) ? v_inv.y : v_inv.x, mass[z >> 1]);
                    peak[z >> 1] = fmaxf(peak[z >> 1], w);
                }
            }
            q_masses[warp][l] = {mass[0], mass[1]};

            float factor[2];
            uint4 p_prob[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                peak[i] = fmaxf(peak[i], __shfl_xor_sync(~0u, peak[i], 1));
                peak[i] = fmaxf(peak[i], __shfl_xor_sync(~0u, peak[i], 2));
                factor[i] = peak[i] * (1.f / 255.f);
                total[i] += factor[i];
                const float inv = (factor[i] > 0.f) ? fast_rcp(factor[i]) : 0.f;
                #pragma unroll
                for (int o = 0; o < 16; ++o) {
                    u[o >> 1][2 * i + (o & 1)] = fmaf(u[o >> 1][2 * i + (o & 1)], inv, kProbOffset);
                }
            }
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    U w[2];
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto byte_at = [&](int o, int z) {
                            return __float_as_uint(u[4 * b + 2 * j + o][2 * i + z]);
                        };
                        w[j] = prmt32(prmt32(byte_at(0, 0), byte_at(0, 1), 0x0040),
                                      prmt32(byte_at(1, 0), byte_at(1, 1), 0x0040), 0x5410);
                    }
                    if (i) {
                        p_prob[b].y = w[0];
                        p_prob[b].w = w[1];
                    } else {
                        p_prob[b].x = w[0];
                        p_prob[b].z = w[1];
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 16; j += 2) {
                const auto x = *reinterpret_cast<const uint4*>(stage[buf][0].v + l * 16 + 256 * j);
                const auto y = *reinterpret_cast<const uint4*>(stage[buf][1].v + l * 16 + 256 * j);
                int d[2][4];
                imma_u8(d[0], p_prob[0], x.x, x.y, true);
                imma_u8(d[1], p_prob[0], x.z, x.w, true);
                imma_u8(d[0], p_prob[1], y.x, y.y, false);
                imma_u8(d[1], p_prob[1], y.z, y.w, false);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        acc[j + i][z] = fmaf(__int_as_float(d[i][z]), factor[z >> 1], acc[j + i][z]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active_row) return;

    float mass[2] = {q_masses[warp][l].x, q_masses[warp][l].y};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        auto& z = record_mean(r + 8 * i);
        mass[i] += __shfl_xor_sync(~0u, mass[i], 1);
        mass[i] += __shfl_xor_sync(~0u, mass[i], 2);
        if (!t) z.mass = mass[i];
        const float inv = (mass[i] > 0.f) ? fast_rcp(mass[i]) : 0.f;
        const float shift = total[i] * -kProbOffset * inv;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            half2 y[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                auto mean_val = [&](int j) {
                    return fmaf(acc[(c & 1) * 8 + 2 * e + j][2 * i + (c >> 1)], inv, shift);
                };
                y[e] = __floats2half2_rn(mean_val(0), mean_val(1));
            }
            reinterpret_cast<uint4*>(z.y)[c * 4 + t] = *reinterpret_cast<const uint4*>(y);
        }
    }
}

__global__ void clear_unused_means(Mean* p, int total_vectors, int stride,
                                   int heads, bool global, const int* row_pos) {
    const int vec = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (vec >= total_vectors) return;
    const int row = vec / heads;
    const int used = seg_num_splits(global, row_pos[row]);
    for (int s = used; s < stride; ++s) {
        p[size_t(vec) * size_t(stride) + size_t(s)].mass = 0.f;
    }
}

__global__ void finish_paged(Means a, const B* gate, B* out) {
    const int d = (threadIdx.x & 15) * 8;
    const size_t h = size_t(blockIdx.x) * size_t(blockDim.x / 16) + size_t(threadIdx.x / 16);
    *reinterpret_cast<uint4*>(out + h * 128 + d) = gated_mean(a, h, d, gate);
}

void check_paged_cuda(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(e));
    }
}

#undef PG_D

} // namespace

std::vector<PagedSubRun> build_paged_subruns(bool global, int rows,
                                             const int* h_row_slot,
                                             const int* h_row_pos) {
    std::vector<PagedSubRun> out;
    if (rows <= 0) return out;
    int i = 0;
    while (i < rows) {
        const int slot0 = h_row_slot[i];
        const int pos0 = h_row_pos[i];
        const int st0 = seg_tiles(global, pos0);
        const int seg_len0 = st0 * kKeyTile;
        const int low0 = global ? 0 : std::max(0, pos0 - (window - 1));
        const int origin0 = low0 / seg_len0;
        int max_segs = seg_num_splits(global, pos0);
        int j = i + 1;
        while (j < rows &&
               h_row_slot[j] == slot0 &&
               h_row_pos[j] >= h_row_pos[j - 1] &&
               seg_tiles(global, h_row_pos[j]) == st0) {
            const int low_j = global ? 0 : std::max(0, h_row_pos[j] - (window - 1));
            if ((low_j / seg_len0) != origin0) break;
            max_segs = std::max(max_segs, seg_num_splits(global, h_row_pos[j]));
            ++j;
        }
        out.push_back({i, j - i, max_segs});
        i = j;
    }
    return out;
}

void paged_attention8(const PagedKvView& kv, int layer, int heads, int rows,
                      const int* d_row_slot, const int* d_row_pos,
                      const std::vector<PagedSubRun>& subruns,
                      B* q, const B* k, const B* v, const B* gate, B* out,
                      Mean* scratch_means, size_t max_means,
                      cudaStream_t st, const Gather& gather_all) {
    if (rows <= 0) return;
    if ((heads != 16 && heads != 32) || kv.groups != (heads / 16)) {
        throw std::invalid_argument("paged_attention8 invalid head geometry");
    }
    const bool global = (layer % 4 == 3);
    const bool packed = global && kv.packed_global;

    const dim3 enc_grid((heads + kv.groups + 3) / 4, rows);
    if (packed) {
        encode_paged<true><<<enc_grid, 128, 0, st>>>(kv, layer, global, heads, d_row_slot, d_row_pos, q, k, v);
    } else {
        encode_paged<false><<<enc_grid, 128, 0, st>>>(kv, layer, global, heads, d_row_slot, d_row_pos, q, k, v);
    }
    if (!out) {
        check_paged_cuda(cudaGetLastError());
        return;
    }

    int stride = 1;
    for (const auto& sr : subruns) {
        stride = std::max(stride, sr.max_segs);
    }
    if (stride > kPagedMaxSegs) {
        throw std::runtime_error("paged_attention8 segment count exceeded");
    }
    const int total_vectors = rows * heads;
    if (size_t(total_vectors) * size_t(stride) > max_means) {
        throw std::runtime_error("paged_attention8 Mean workspace too small");
    }

    // Zero any trailing segment slots [row_segs .. stride) when subruns have differing max_segs.
    clear_unused_means<<<(total_vectors + 127) / 128, 128, 0, st>>>(
        scratch_means, total_vectors, stride, heads, global, d_row_pos);

    const auto* q_ptr = reinterpret_cast<const PagedQuery*>(q);
    for (const auto& sr : subruns) {
        int warps = std::min(sr.row_count, kCrowd);
        if (packed) warps = std::max(warps, 4);
        const int teams = (sr.row_count + warps - 1) / warps;
        const dim3 grid(sr.max_segs, kv.groups, teams);
        if (packed) {
            attend_paged_subrun<true><<<grid, 32 * warps, 0, st>>>(
                kv, layer, global, heads, sr.row_begin, sr.row_count,
                d_row_slot, d_row_pos, q_ptr, scratch_means, stride);
        } else {
            attend_paged_subrun<false><<<grid, 32 * warps, 0, st>>>(
                kv, layer, global, heads, sr.row_begin, sr.row_count,
                d_row_slot, d_row_pos, q_ptr, scratch_means, stride);
        }
    }

    const Means means{scratch_means, heads, stride, stride, true};
    if (!gather_all || !gather_all(means)) {
        finish_paged<<<total_vectors / 8, 128, 0, st>>>(means, gate, out);
    }
    check_paged_cuda(cudaGetLastError());
}

size_t paged_local_page_snapshot_bytes(int groups) {
    return size_t(kLocalLayers) * size_t(kBlocksPerPage) * size_t(groups) * sizeof(KVBlock);
}

void copy_paged_local_page_snapshot(const PagedKvView& kv, int slot, int page_start_pos,
                                    void* host_buf, bool to_device, cudaStream_t st) {
    if (kv.groups <= 0 || !kv.local_pool || !host_buf) return;
    const int ring_blocks = ring8 / 32;
    const int blk0 = (page_start_pos % ring8) / 32;
    const size_t chunk_bytes = size_t(kBlocksPerPage) * size_t(kv.groups) * sizeof(KVBlock);
    auto* host_bytes = static_cast<char*>(host_buf);
    auto* dev_pool = static_cast<KVBlock*>(kv.local_pool);
    const auto kind = to_device ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    for (int ll = 0; ll < kLocalLayers; ++ll) {
        KVBlock* layer_base = dev_pool + (size_t(slot) * kLocalLayers + size_t(ll)) *
                                             size_t(ring_blocks) * size_t(kv.groups);
        if (blk0 + kBlocksPerPage <= ring_blocks) {
            check_paged_cuda(cudaMemcpyAsync(
                to_device ? static_cast<void*>(layer_base + size_t(blk0) * size_t(kv.groups))
                          : static_cast<void*>(host_bytes),
                to_device ? static_cast<const void*>(host_bytes)
                          : static_cast<const void*>(layer_base + size_t(blk0) * size_t(kv.groups)),
                chunk_bytes, kind, st));
        } else {
            const int first_blks = ring_blocks - blk0;
            const size_t first_b = size_t(first_blks) * size_t(kv.groups) * sizeof(KVBlock);
            const size_t second_b = chunk_bytes - first_b;
            check_paged_cuda(cudaMemcpyAsync(
                to_device ? static_cast<void*>(layer_base + size_t(blk0) * size_t(kv.groups))
                          : static_cast<void*>(host_bytes),
                to_device ? static_cast<const void*>(host_bytes)
                          : static_cast<const void*>(layer_base + size_t(blk0) * size_t(kv.groups)),
                first_b, kind, st));
            check_paged_cuda(cudaMemcpyAsync(
                to_device ? static_cast<void*>(layer_base)
                          : static_cast<void*>(host_bytes + first_b),
                to_device ? static_cast<const void*>(host_bytes + first_b)
                          : static_cast<const void*>(layer_base),
                second_b, kind, st));
        }
        host_bytes += chunk_bytes;
    }
}

} // namespace glimmer::target
