// SPDX-License-Identifier: MIT
// Adapted in part from bpx03/QEngine (MIT); see notices/QENGINE-BPX03-MIT.txt.
#include "multi_slot.hpp"
#include "glimmer/kernels/attn_paged.cuh"
#include "glimmer/kernels/embed_q4k.cuh"
#include "glimmer/kernels/float_norm.cuh"
#include "glimmer/kernels/frost_dense.cuh"
#include "glimmer/kernels/gguf.cuh"
#include "glimmer/kernels/norm_internal.cuh"
#include "glimmer/prefill/fast_prefill.hpp"
#include "glimmer/tp/tp.hpp"
#include "glimmer/tp/tp_gathered.hpp"
#include "glimmer/weights/gguf_tile.hpp"
#include "request.hpp"
#ifdef TUNDRA_WITH_LORA
#include "tundra/gpu_plugins/lora_gpu.hpp"
#endif
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <iostream>
#include <list>
#include <memory>
#include <mutex>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace glimmer {
namespace {

namespace t = glimmer::target;
namespace l = glimmer::linear;
namespace d = glimmer::draft;
namespace c = glimmer::comm;
namespace tg = glimmer::tp_gathered;

using B = __nv_bfloat16;
constexpr int H = 6656;
constexpr int I = 19968;
constexpr int V = 202048;
constexpr int kMaxActiveSlots = 16;

void ms_ck(cudaError_t rc, int line) {
    if (rc != cudaSuccess) {
        throw std::runtime_error("CUDA line " + std::to_string(line) + " " + cudaGetErrorString(rc));
    }
}
#define MS_CU(x) ms_ck((x), __LINE__)

void ms_require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

double ms_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int ms_env(const char* key, int fallback) {
    return std::getenv(key) ? std::stoi(std::getenv(key)) : fallback;
}

__global__ void ms_lookup(l::Weight w, const int* ids, B* out) {
    const int r = blockIdx.x;
    const int token = ids[r];
    if (unsigned(token) >= unsigned(V)) return;
    float sum = 0.f;
    B v[13];
    #pragma unroll
    for (int j = 0; j < 13; ++j) {
        const int col = j * 512 + threadIdx.x;
        if (w.l.ggml == 30) {
            v[j] = reinterpret_cast<const B*>(w.codes)[size_t(token) * H + col];
        } else {
            const auto h = w.meta[w.l.param(token, col)];
            const int q = (w.codes[w.l.code(token, col)] >> ((col & 1) * 4)) & 15;
            v[j] = B((q + __half2float(__ushort_as_half(h.offset))) *
                     __half2float(__ushort_as_half(h.scale)));
        }
        sum += float(v[j]) * float(v[j]);
    }
    __shared__ float tmp[16];
    for (int k = 16; k > 0; k >>= 1) sum += __shfl_xor_sync(~0u, sum, k);
    if ((threadIdx.x & 31) == 0) tmp[threadIdx.x >> 5] = sum;
    __syncthreads();
    sum = tmp[threadIdx.x & 15];
    for (int k = 8; k > 0; k >>= 1) sum += __shfl_xor_sync(~0u, sum, k);
    const float inv = 1.f / sqrtf(sum / H + 1e-5f);
    #pragma unroll
    for (int j = 0; j < 13; ++j) {
        out[size_t(r) * H + 512 * j + threadIdx.x] = B(float(v[j]) * inv);
    }
}

void ms_embed_lookup(const l::Weight& w, const std::vector<uint8_t>& host_embed,
                     const int* d_ids, const int* h_ids, B* out, int rows, cudaStream_t st) {
    if (w.l.ggml == 12) {
        if (w.codes) {
            embed_lookup_q4k<<<rows, 512, 0, st>>>(w.codes, d_ids, out, nullptr, w.l.n, false);
            return;
        }
        std::vector<uint16_t> h_out(size_t(rows) * H, 0);
        ms_require(embed_lookup_q4k_host_bf16(host_embed.data(), h_ids, rows, w.l.n, H, h_out.data(), false),
                   "CPU Q4_K embedding lookup failed");
        MS_CU(cudaMemcpyAsync(out, h_out.data(), h_out.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
        return;
    }
    if (w.l.ggml == 30 && !w.codes) {
        std::vector<uint16_t> h_out(size_t(rows) * H, 0);
        const auto* tbl = reinterpret_cast<const uint16_t*>(host_embed.data());
        for (int r = 0; r < rows; ++r) {
            const int tok = h_ids[r];
            if (unsigned(tok) >= unsigned(w.l.n)) continue;
            const uint16_t* src = tbl + size_t(tok) * H;
            uint16_t* dst = h_out.data() + size_t(r) * H;
            double sum = 0.0;
            for (int i = 0; i < H; ++i) {
                const float x = bf16_bits_to_f32_host(src[i]);
                sum += double(x) * double(x);
            }
            const float inv = 1.f / std::sqrt(float(sum / double(H)) + 1e-5f);
            for (int i = 0; i < H; ++i) {
                dst[i] = f32_to_bf16_rn_host(bf16_bits_to_f32_host(src[i]) * inv);
            }
        }
        MS_CU(cudaMemcpyAsync(out, h_out.data(), h_out.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
        return;
    }
    ms_lookup<<<rows, 512, 0, st>>>(w, d_ids, out);
}

__global__ void ms_scatter_image(const int* ids, const B* image, B* out) {
    const int row = blockIdx.x;
    const int token = ids[row];
    if (token >= 0) return;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        out[size_t(row) * H + i] = image[size_t(-1 - token) * H + i];
    }
}

__global__ void ms_project_row(B* res, const float* direction, float scale,
                               const B* gain, B* out, bool final_norm) {
    constexpr int n = H / 512;
    B x[n];
    float v[n], dot = 0.f;
    const int t_idx = threadIdx.x;
    B* row = res + size_t(blockIdx.x) * H;
    #pragma unroll
    for (int j = 0; j < n; ++j) {
        const int k = t_idx + j * 512;
        x[j] = row[k];
        v[j] = direction[k];
        dot = fmaf(float(x[j]), v[j], dot);
    }
    const float factor = scale * t::reduce<false>(dot);
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < n; ++j) {
        x[j] = B(fmaf(-factor, v[j], float(x[j])));
        row[t_idx + j * 512] = x[j];
        sum += float(x[j]) * float(x[j]);
    }
    const float inv = 1.f / sqrtf(t::reduce<false>(sum) / H + 1e-5f);
    #pragma unroll
    for (int j = 0; j < n; ++j) {
        const float g = float(B(float(gain[t_idx + j * 512]) + (final_norm ? 0.f : 1.f)));
        out[size_t(blockIdx.x) * H + t_idx + j * 512] = B(float(x[j]) * inv * g);
    }
}

__global__ void ms_add_row(B* res, const float* direction, const float* scales,
                           const B* gain, B* out, bool final_norm) {
    const float alpha = scales[blockIdx.x];
    if (alpha == 0.f) return;
    constexpr int n = H / 512;
    B x[n];
    float sum = 0.f;
    const int t_idx = threadIdx.x;
    B* row = res + size_t(blockIdx.x) * H;
    #pragma unroll
    for (int j = 0; j < n; ++j) {
        const int k = t_idx + j * 512;
        const B delta = B(alpha * direction[k]);
        x[j] = B(float(row[k]) + float(delta));
        row[k] = x[j];
        sum += float(x[j]) * float(x[j]);
    }
    const float inv = 1.f / sqrtf(t::reduce<false>(sum) / H + 1e-5f);
    #pragma unroll
    for (int j = 0; j < n; ++j) {
        const float g = float(B(float(gain[t_idx + j * 512]) + (final_norm ? 0.f : 1.f)));
        out[size_t(blockIdx.x) * H + t_idx + j * 512] = B(float(x[j]) * inv * g);
    }
}

struct RowSampleParam {
    uint64_t seed;
    double temp;
    uint64_t abs_pos;
    int use_gumbel;
    int pad;
};

__device__ __forceinline__ tg::GumbelItem ms_gumbel_win(tg::GumbelItem a, tg::GumbelItem b) {
    return (a.score > b.score || (a.score == b.score && a.id < b.id)) ? a : b;
}

__device__ __forceinline__ double ms_shfl_xor_f64(double x, int mask) {
    int lo = __double2loint(x);
    int hi = __double2hiint(x);
    lo = __shfl_xor_sync(0xffffffffu, lo, mask);
    hi = __shfl_xor_sync(0xffffffffu, hi, mask);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ double ms_philox_gumbel_f64(uint64_t seed, uint64_t abs_pos, uint32_t vocab_id) {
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
    const uint64_t bits53 = (uint64_t(c0) << 21) | (uint64_t(c1) >> 11);
    double u = (double(bits53) + 0.5) * 0x1.0p-53;
    if (u >= 1.0) u = 0x1.fffffffffffffp-1;
    return -log(-log(u));
}

__global__ void ms_sample_stage1(const float* x, tg::GumbelItem* partials,
                                 int n, int offset, const RowSampleParam* params) {
    const int row = blockIdx.x;
    const int part = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const RowSampleParam prm = params[row];
    const int begin = int((int64_t(n) * part) / 16);
    const int end = int((int64_t(n) * (part + 1)) / 16);

    tg::GumbelItem best{-INFINITY, INT_MAX, 0};
    for (int i = begin + tid; i < end; i += 256) {
        const float v = float(B(x[size_t(row) * size_t(n) + i])) * 0.19611613513818404f;
        const float capped = 20.f * tanhf(v / 20.f);
        double sc = double(capped);
        if (prm.use_gumbel) {
            const double g = ms_philox_gumbel_f64(prm.seed, prm.abs_pos, uint32_t(offset + i));
            sc = __dadd_rn(sc, __dmul_rn(prm.temp, g));
        }
        best = ms_gumbel_win(best, {sc, offset + i, 0});
    }
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        tg::GumbelItem other{ms_shfl_xor_f64(best.score, j), __shfl_xor_sync(0xffffffffu, best.id, j), 0};
        best = ms_gumbel_win(best, other);
    }
    __shared__ tg::GumbelItem smem[8];
    if (lane == 0) smem[warp] = best;
    __syncthreads();
    if (tid < 8) {
        best = smem[tid];
        #pragma unroll
        for (int j = 4; j > 0; j >>= 1) {
            tg::GumbelItem other{ms_shfl_xor_f64(best.score, j), __shfl_xor_sync(0xffffffffu, best.id, j), 0};
            best = ms_gumbel_win(best, other);
        }
        if (tid == 0) partials[row * 16 + part] = best;
    }
}

__global__ void ms_sample_merge(const tg::GumbelItem* partials, tg::GumbelItem* row_best,
                                d::Candidate* hits) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    tg::GumbelItem best = (lane < 16) ? partials[row * 16 + lane] : tg::GumbelItem{-INFINITY, INT_MAX, 0};
    #pragma unroll
    for (int j = 8; j > 0; j >>= 1) {
        tg::GumbelItem other{ms_shfl_xor_f64(best.score, j), __shfl_xor_sync(0xffffffffu, best.id, j), 0};
        best = ms_gumbel_win(best, other);
    }
    if (lane == 0) {
        row_best[row] = best;
        hits[row] = {static_cast<float>(best.score), best.id};
    }
}

__global__ void ms_softcap(float* x, int n) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n) {
        x[i] = 20.f * tanhf((float(B(x[i])) * 0.19611613513818404f) / 20.f);
    }
}

size_t ms_slice_bytes(const Matrix& w, Slice slice) {
    const auto [row, n, col, k] = slice;
    (void)row;
    const int tb = w.ggml ? gguf::tile_bytes(w.ggml) : 0;
    return size_t(weight_slice_bytes(n, col, k, w.ggml, tb));
}

size_t ms_weight_gpu_bytes(const Matrix& w, Slice slice) {
    const auto [row, n, col, k] = slice;
    (void)row;
    (void)col;
    (void)k;
    const size_t sz = std::max<size_t>(1, ms_slice_bytes(w, slice));
    if (w.ggml == 30 || tundra::frost::known(w.ggml)) return sz;
    return sz + std::max<size_t>(1, size_t(n)) * sizeof(float);
}

size_t ms_tensor_gpu_bytes(const Weights& w, const std::string& key) {
    return std::max<size_t>(1, w.at(key).bytes / 2) * sizeof(B);
}

size_t estimate_ms_lora_device_bytes(const std::vector<tundra::core::LoraAdapter>& loaded_loras) {
#ifdef TUNDRA_WITH_LORA
    const auto align16 = [](size_t n) noexcept { return (n + 15ULL) & ~size_t(15ULL); };
    size_t slab_bytes = 0;
    int32_t max_rank = 0;
    for (const auto& ad : loaded_loras) {
        if (ad.zero_impact()) continue;
        for (const auto& p : ad.pairs) {
            const float base_sc = ad.pair_base_scale(p);
            const float eff_sc = base_sc * ad.user_scale;
            if (base_sc == 0.0f || eff_sc == 0.0f) continue;
            const auto slices = tundra::core::lora_active_slices(p);
            if (slices.empty()) continue;
            const size_t count = size_t(std::max(1, p.n_experts));
            const size_t sa = p.a_bytes.size() / count;
            const size_t sb = p.b_bytes.size() / count;
            slab_bytes += align16(sa * slices.size()) + align16(sb * slices.size());
            if (slices.size() < count) slab_bytes += align16(count * sizeof(int32_t));
            if (p.rank > max_rank) max_rank = p.rank;
        }
    }
    if (max_rank <= 0 || slab_bytes == 0) return 0;
    return slab_bytes + 2ULL * size_t(tundra::gpu_plugins::kLoraChunkTok) * size_t(max_rank) * sizeof(float);
#else
    (void)loaded_loras;
    return 0;
#endif
}

size_t estimate_ms_arena_fixed_bytes(int rank_id, int devices, int active_slots,
                                     int capacity, int ubatch, bool fast_prefill,
                                     bool gpu_embed, const Weights& wt, const Control& control) {
    const auto ashard = tg::attn_shard(rank_id, devices);
    const auto o_shard = tg::o_down_shard(rank_id, devices);
    const auto ffn_shard = tg::ffn_shard(rank_id, devices);
    const auto head_shard = tg::head_shard(rank_id, devices);
    const int max_pages_per_slot = (capacity + t::kPageTokens - 1) / t::kPageTokens;
    const size_t scratch_bytes = (fast_prefill ? 56ULL : 24ULL) << 20;

    size_t est_mem = 0;
    const auto& emb = wt.matrices().at("model.language_model.embed_tokens");
    if (emb.ggml != 30 && emb.ggml != 12) {
        est_mem += ms_weight_gpu_bytes(emb, {0, emb.n, 0, emb.k});
    } else if (gpu_embed) {
        const size_t emb_sz = size_t(embed_table_bytes(emb.n, emb.k, emb.ggml));
        est_mem += std::max<size_t>(1, emb_sz);
    }
    est_mem += ms_weight_gpu_bytes(wt.matrices().at("lm_head"), {head_shard.offset, head_shard.count, 0, H});
    est_mem += ms_tensor_gpu_bytes(wt, "model.language_model.norm.weight");

    for (int j = 0; j < 52; ++j) {
        const std::string root = "model.language_model.layers." + std::to_string(j) + ".";
        auto add_proj = [&](const std::string& p, int r, int rows, int col, int k_dim) {
            est_mem += ms_weight_gpu_bytes(wt.matrices().at(root + p + "_proj"), {r, rows, col, k_dim});
        };
        if (ashard.has_qkv) {
            add_proj("self_attn.q", ashard.q_offset, ashard.q_rows, 0, H);
            add_proj("self_attn.k", ashard.kv_offset, ashard.kv_rows, 0, H);
            add_proj("self_attn.v", ashard.kv_offset, ashard.kv_rows, 0, H);
        }
        if (ashard.has_gate) {
            add_proj("self_attn.gate", ashard.gate_offset, ashard.gate_rows, 0, H);
        }
        add_proj("self_attn.o", o_shard.offset, o_shard.count, 0, 4096);
        add_proj("mlp.gate", ffn_shard.offset, ffn_shard.count, 0, H);
        add_proj("mlp.up", ffn_shard.offset, ffn_shard.count, 0, H);
        add_proj("mlp.down", o_shard.offset, o_shard.count, 0, I);

        est_mem += ms_tensor_gpu_bytes(wt, root + "input_layernorm.weight");
        est_mem += ms_tensor_gpu_bytes(wt, root + "post_attention_layernorm.weight");
        est_mem += ms_tensor_gpu_bytes(wt, root + "pre_feedforward_layernorm.weight");
        est_mem += ms_tensor_gpu_bytes(wt, root + "post_feedforward_layernorm.weight");
    }

    if (control.additive && !control.directions.empty()) {
        est_mem += std::max<size_t>(1, control.directions.size()) * sizeof(float);
        est_mem += std::max<size_t>(1, size_t(ubatch)) * sizeof(float);
    } else if (!control.directions.empty()) {
        est_mem += std::max<size_t>(1, control.directions.size()) * sizeof(float);
    }

    est_mem += size_t(ubatch) * H * sizeof(B);
    est_mem += size_t(ubatch) * H * sizeof(B);
    est_mem += size_t(ubatch) * size_t(std::max({ffn_shard.count, o_shard.count, 4096})) * sizeof(B);
    est_mem += size_t(ubatch) * I * sizeof(B);
    est_mem += size_t(ubatch) * size_t(std::max(128, ashard.q_rows)) * sizeof(B);
    est_mem += size_t(ubatch) * size_t(std::max(128, ashard.kv_rows)) * sizeof(B);
    est_mem += size_t(ubatch) * size_t(std::max(128, ashard.kv_rows)) * sizeof(B);
    est_mem += size_t(ubatch) * size_t(std::max(128, ashard.gate_rows)) * sizeof(B);
    est_mem += size_t(ubatch) * size_t(ffn_shard.count) * sizeof(B);
    est_mem += size_t(ubatch) * size_t(ffn_shard.count) * sizeof(B);

    est_mem += size_t(kMaxActiveSlots) * size_t(head_shard.count) * sizeof(float);
    est_mem += size_t(kMaxActiveSlots) * 16 * sizeof(tg::GumbelItem);
    est_mem += size_t(kMaxActiveSlots) * sizeof(tg::GumbelItem);
    est_mem += size_t(kMaxActiveSlots) * sizeof(d::Candidate);
    est_mem += size_t(ubatch) * sizeof(int);
    est_mem += size_t(ubatch) * sizeof(int);
    est_mem += size_t(ubatch) * sizeof(int);
    est_mem += size_t(kMaxActiveSlots) * sizeof(RowSampleParam);
    est_mem += std::max<size_t>(1, size_t(active_slots) * size_t(max_pages_per_slot)) * sizeof(int32_t);
    est_mem += scratch_bytes;

    const int local_heads = std::max(16, ashard.heads);
    est_mem += size_t(ubatch) * size_t(local_heads) * size_t(t::kPagedMaxSegs) * sizeof(t::Mean);

    const int groups = ashard.heads / 16;
    if (groups > 0) {
        const size_t local_blks = size_t(active_slots) * t::kLocalLayers * (t::ring8 / 32) * size_t(groups);
        est_mem += local_blks * sizeof(t::KVBlock);
    }
    return est_mem;
}

struct MsArena {
    std::vector<void*> ptrs;
    std::unique_ptr<gguf::Compute> native;
    std::unique_ptr<prefill::FastPrefill> fast;
    std::unique_ptr<frost::DenseCompute> frost;
    void* pinned = nullptr;
    std::vector<uint8_t> host_embed;
    size_t embed_vram_bytes = 0;
    int embed_qtype = 0;
    size_t bytes = 0;

    template <class T>
    T* alloc(size_t n, const T* src = nullptr) {
        T* q = nullptr;
        MS_CU(cudaMalloc(&q, std::max<size_t>(1, n) * sizeof(T)));
        ptrs.push_back(q);
        if (src && n > 0) {
            MS_CU(cudaMemcpy(q, src, n * sizeof(T), cudaMemcpyHostToDevice));
        }
        bytes += std::max<size_t>(1, n) * sizeof(T);
        return q;
    }

    B* tensor(const Weights& w, const std::string& key) {
        const auto& h = w.at(key);
        return alloc<B>(h.bytes / 2, reinterpret_cast<const B*>(h.data));
    }

    l::Weight weight(Matrix w, Slice slice) {
        const auto [row, n, col, k] = slice;
        ms_require(w.ggml != 0 && row >= 0 && n > 0 && row + n <= w.n &&
                       col >= 0 && k > 0 && col + k <= w.k && !(col % 128) && !(k % 128),
                   "MultiSlotEngine requires tiled GGUF weights");
        Layout layout{n, k, col % 256, w.ggml};
        if (w.ggml == 30) {
            auto* dst = alloc<uint8_t>(ms_slice_bytes(w, slice));
            MS_CU(cudaMemcpy2D(dst, size_t(k) * 2, w.codes + (size_t(row) * w.k + col) * 2,
                               size_t(w.k) * 2, size_t(k) * 2, n, cudaMemcpyHostToDevice));
            return {layout, dst, nullptr};
        }
        if (tundra::frost::known(w.ggml)) {
            ms_require(!(row % 16) && !(n % 16) && !(col % 128) && !(k % 128) && !w.interleaved,
                       "invalid FROST dense slice");
            Layout fl{n, k, 0, w.ggml};
            const size_t tb = size_t(tundra::frost::tile_bytes(w.ggml));
            const size_t src_pitch = size_t(w.k / 128) * tb;
            const size_t dst_pitch = size_t(k / 128) * tb;
            const size_t row_groups = size_t(n / 16);
            auto* dst = alloc<uint8_t>(row_groups * dst_pitch);
            const uint8_t* src = w.codes + size_t(row / 16) * src_pitch + size_t(col / 128) * tb;
            if (k == w.k) {
                MS_CU(cudaMemcpy(dst, src, row_groups * dst_pitch, cudaMemcpyHostToDevice));
            } else {
                MS_CU(cudaMemcpy2D(dst, dst_pitch, src, src_pitch, dst_pitch, row_groups, cudaMemcpyHostToDevice));
            }
            return {fl, dst, nullptr, nullptr};
        }
        const size_t pitch = size_t(w.k / 256) * w.bytes256;
        const size_t sz = ms_slice_bytes(w, slice);
        std::vector<int> order;
        if (w.interleaved) {
            ms_require(!(row % 128) && !(n % 128), "partial RoPE head");
            order.reserve(size_t(n));
            for (int i = 0; i < n; ++i) {
                order.push_back((i / 128) * 128 + (i % 64) * 2 + (i % 128) / 64);
            }
        }
        std::unique_ptr<uint8_t[]> tiles(new uint8_t[sz]);
        gguf::pack_tiles(w.ggml, w.codes + size_t(row) * pitch + size_t(col / 256) * w.bytes256,
                         pitch, n, layout.groups(), order.empty() ? nullptr : order.data(), tiles.get());
        l::Weight packed{layout, alloc<uint8_t>(sz, tiles.get()), nullptr};
        auto* norm = alloc<float>(size_t(n));
        native->measure(packed, norm, nullptr);
        packed.norm = norm;
        return packed;
    }

    l::Weight embed(Matrix a) {
        embed_qtype = a.ggml;
        if (a.ggml != 30 && a.ggml != 12) {
            const size_t before = bytes;
            auto w = weight(a, {0, a.n, 0, a.k});
            embed_vram_bytes = bytes - before;
            return w;
        }
        const size_t sz = size_t(embed_table_bytes(a.n, a.k, a.ggml));
        ms_require(sz > 0 && (a.ggml != 12 || a.bytes256 == 144), "invalid GGUF embedding layout");
        if (ms_env("GLIMMER_GPU_EMBED", 0)) {
            embed_vram_bytes = sz;
            return {{a.n, a.k, 0, a.ggml}, alloc<uint8_t>(sz, a.codes), nullptr};
        }
        int dev = 0, can_map = 0;
        if (!ms_env("GLIMMER_CPU_EMBED", 0) &&
            cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev) == cudaSuccess && can_map) {
            MS_CU(cudaHostAlloc(&pinned, sz, cudaHostAllocMapped | cudaHostAllocPortable));
            std::memcpy(pinned, a.codes, sz);
            uint8_t* device_ptr = nullptr;
            MS_CU(cudaHostGetDevicePointer(&device_ptr, pinned, 0));
            return {{a.n, a.k, 0, a.ggml}, device_ptr, nullptr};
        }
        host_embed.assign(a.codes, a.codes + sz);
        return {{a.n, a.k, 0, a.ggml}, nullptr, nullptr};
    }

    ~MsArena() {
        for (void* p : ptrs) cudaFree(p);
        if (pinned) cudaFreeHost(pinned);
    }
};

struct MsLayer {
    l::Weight q, k, v, gate, o, g, u, down;
    const B *in_norm, *post_attn, *pre_ffn, *post_ffn;
};

struct MsRank {
    int device = 0;
    int id = 0;
    int ng = 1;
    int batch = 512;
    int pf_batch = 512;
    int max_slots = 1;
    int max_pages_per_slot = 1;
    int total_pages = 0;
    int wide_pf_min = 64;
    bool fast_prefill_enabled = false;
    bool has_frost_ffn = false;
    KvChoice kv_choice = KvChoice::Q8;
    size_t kv_bytes = 0;
    size_t compute_scratch_bytes = 0;

    cudaStream_t stream{};
    tg::RankLink tp_link{};
    tg::AttnShard ashard{};
    tg::Shard1D o_shard{};
    tg::Shard1D ffn_shard{};
    tg::Shard1D head_shard{};

    MsArena mem;
    l::Weight embedding{};
    l::Weight head{};
    const B* final_norm = nullptr;
    MsLayer layers[52]{};

    const float* d_sub_directions = nullptr;
    int sub_first = 1, sub_last = 51;
    float sub_scale = 1.f;
    const float* d_add_directions = nullptr;
    uint64_t add_layer_mask = 0;
    float* d_row_add_scales = nullptr;

    t::PagedKvView kv_view{};
    int32_t* d_page_tables = nullptr;
    int* d_ids = nullptr;
    int* d_row_slot = nullptr;
    int* d_row_pos = nullptr;
    RowSampleParam* d_sample_params = nullptr;

    B* res = nullptr;
    B* branch = nullptr;
    B* shard_buf = nullptr;
    B* x = nullptr;
    B *q = nullptr, *k = nullptr, *v = nullptr, *gate = nullptr;
    B *g_buf = nullptr, *up_buf = nullptr;
    float* logits = nullptr;
    tg::GumbelItem* gumbel_partials = nullptr;
    tg::GumbelItem* gumbel_best = nullptr;
    d::Candidate* hits = nullptr;

    void* scratch = nullptr;
    size_t scratch_bytes = 24ULL << 20;
    t::Mean* means = nullptr;
    size_t max_means = 0;

#ifdef TUNDRA_WITH_LORA
    const tundra::gpu_plugins::LoraBankGPU* lora_bank = nullptr;
#endif
    bool has_active_lora() const noexcept {
#ifdef TUNDRA_WITH_LORA
        return lora_bank != nullptr && lora_bank->active();
#else
        return false;
#endif
    }

    size_t lora_device_bytes() const noexcept {
#ifdef TUNDRA_WITH_LORA
        return (lora_bank != nullptr && lora_bank->active()) ? lora_bank->device_bytes() : 0;
#else
        return 0;
#endif
    }

    MultiSlotRankVramLedger vram_ledger() const noexcept {
        MultiSlotRankVramLedger l{};
        l.arena_bytes = mem.bytes;
        l.fast_fixed_bytes = mem.fast ? mem.fast->fixed_vram_bytes() : 0;
        l.lora_bytes = lora_device_bytes();
        l.tp_peer_bytes = (ng > 1 && tp_link.peer) ? kMultiSlotTpPeerBytes : 0;
        l.cuda_overhead_bytes = kMultiSlotCudaOverheadBytes;
        return l;
    }

    std::unique_ptr<MsArena> image_mem;
    B* d_image = nullptr;

    void use() { MS_CU(cudaSetDevice(device)); }

    ~MsRank() {
        cudaSetDevice(device);
        if (stream) cudaStreamDestroy(stream);
    }

    MsRank(int dev, int rank_id, int num_gpus, tg::RankLink link,
           int slots, int cap, int ubatch, bool fast_pf, KvChoice kv,
           const Weights& wt, const Control& control)
        : device(dev), id(rank_id), ng(num_gpus), batch(ubatch),
          pf_batch(ubatch),
          max_slots(slots), max_pages_per_slot((cap + t::kPageTokens - 1) / t::kPageTokens),
          wide_pf_min(std::max(17, ms_env("GLIMMER_WIDE_PREFILL_MIN", 64))),
          fast_prefill_enabled(fast_pf), kv_choice(kv), tp_link(link),
          scratch_bytes((fast_pf ? 56ULL : 24ULL) << 20) {
        use();
        MS_CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        ashard = tg::attn_shard(id, ng);
        o_shard = tg::o_down_shard(id, ng);
        ffn_shard = tg::ffn_shard(id, ng);
        head_shard = tg::head_shard(id, ng);

        mem.native = std::make_unique<gguf::Compute>(stream);
        if (fast_prefill_enabled) {
            mem.fast = std::make_unique<prefill::FastPrefill>(stream);
        }
        has_frost_ffn = wt.has_frost();
        if (has_frost_ffn) {
            ms_require(wt.frost_books() != nullptr, "FROST FFN weights missing tundra.frost metadata books");
            mem.frost = std::make_unique<frost::DenseCompute>(*wt.frost_books());
            mem.frost->prepare();
        }

        embedding = mem.embed(wt.matrices().at("model.language_model.embed_tokens"));
        head = mem.weight(wt.matrices().at("lm_head"), {head_shard.offset, head_shard.count, 0, H});
        final_norm = mem.tensor(wt, "model.language_model.norm.weight");

        for (int j = 0; j < 52; ++j) {
            const std::string root = "model.language_model.layers." + std::to_string(j) + ".";
            auto proj = [&](const std::string& p, int r, int rows, int col, int k_dim) {
                return mem.weight(wt.matrices().at(root + p + "_proj"), {r, rows, col, k_dim});
            };
            auto& L = layers[j];
            if (ashard.has_qkv) {
                L.q = proj("self_attn.q", ashard.q_offset, ashard.q_rows, 0, H);
                L.k = proj("self_attn.k", ashard.kv_offset, ashard.kv_rows, 0, H);
                L.v = proj("self_attn.v", ashard.kv_offset, ashard.kv_rows, 0, H);
            }
            if (ashard.has_gate) {
                L.gate = proj("self_attn.gate", ashard.gate_offset, ashard.gate_rows, 0, H);
            }
            L.o = proj("self_attn.o", o_shard.offset, o_shard.count, 0, 4096);
            L.g = proj("mlp.gate", ffn_shard.offset, ffn_shard.count, 0, H);
            L.u = proj("mlp.up", ffn_shard.offset, ffn_shard.count, 0, H);
            L.down = proj("mlp.down", o_shard.offset, o_shard.count, 0, I);

            L.in_norm = mem.tensor(wt, root + "input_layernorm.weight");
            L.post_attn = mem.tensor(wt, root + "post_attention_layernorm.weight");
            L.pre_ffn = mem.tensor(wt, root + "pre_feedforward_layernorm.weight");
            L.post_ffn = mem.tensor(wt, root + "post_feedforward_layernorm.weight");
        }

        if (control.additive && !control.directions.empty()) {
            d_add_directions = mem.alloc<float>(control.directions.size(), control.directions.data());
            add_layer_mask = control.layer_mask;
            d_row_add_scales = mem.alloc<float>(size_t(pf_batch));
            MS_CU(cudaMemsetAsync(d_row_add_scales, 0, size_t(pf_batch) * sizeof(float), stream));
        } else if (!control.directions.empty()) {
            d_sub_directions = mem.alloc<float>(control.directions.size(), control.directions.data());
            sub_first = control.first;
            sub_last = control.last;
            sub_scale = control.scale;
        }

        const size_t scratch_start = mem.bytes;
        res = mem.alloc<B>(size_t(pf_batch) * H);
        branch = mem.alloc<B>(size_t(pf_batch) * H);
        shard_buf = mem.alloc<B>(size_t(pf_batch) * size_t(std::max({ffn_shard.count, o_shard.count, 4096})));
        x = mem.alloc<B>(size_t(pf_batch) * I);
        q = mem.alloc<B>(size_t(pf_batch) * size_t(std::max(128, ashard.q_rows)));
        k = mem.alloc<B>(size_t(pf_batch) * size_t(std::max(128, ashard.kv_rows)));
        v = mem.alloc<B>(size_t(pf_batch) * size_t(std::max(128, ashard.kv_rows)));
        gate = mem.alloc<B>(size_t(pf_batch) * size_t(std::max(128, ashard.gate_rows)));
        g_buf = mem.alloc<B>(size_t(pf_batch) * size_t(ffn_shard.count));
        up_buf = mem.alloc<B>(size_t(pf_batch) * size_t(ffn_shard.count));

        logits = mem.alloc<float>(size_t(kMaxActiveSlots) * size_t(head_shard.count));
        gumbel_partials = mem.alloc<tg::GumbelItem>(size_t(kMaxActiveSlots) * 16);
        gumbel_best = mem.alloc<tg::GumbelItem>(size_t(kMaxActiveSlots));
        hits = mem.alloc<d::Candidate>(size_t(kMaxActiveSlots));
        d_ids = mem.alloc<int>(size_t(pf_batch));
        d_row_slot = mem.alloc<int>(size_t(pf_batch));
        d_row_pos = mem.alloc<int>(size_t(pf_batch));
        d_sample_params = mem.alloc<RowSampleParam>(size_t(kMaxActiveSlots));
        d_page_tables = mem.alloc<int32_t>(size_t(max_slots) * size_t(max_pages_per_slot));
        scratch = mem.alloc<char>(scratch_bytes);

        const int local_heads = std::max(16, ashard.heads);
        max_means = size_t(batch) * size_t(local_heads) * size_t(t::kPagedMaxSegs);
        means = mem.alloc<t::Mean>(max_means);
        compute_scratch_bytes = mem.bytes - scratch_start;

        // Allocate local SWA rings on ranks that hold KV heads (ashard.heads > 0).
        const int groups = owned_kv_groups(ashard.heads);
        kv_view.groups = groups;
        kv_view.max_slots = max_slots;
        kv_view.max_pages_per_slot = max_pages_per_slot;
        kv_view.packed_global = (kv_choice == KvChoice::Q4);
        kv_view.page_tables = d_page_tables;

        if (groups > 0) {
            const size_t local_blks = size_t(max_slots) * t::kLocalLayers * (t::ring8 / 32) * size_t(groups);
            kv_view.local_pool = mem.alloc<t::KVBlock>(local_blks);
            kv_bytes += local_blks * sizeof(t::KVBlock);
        }
        MS_CU(cudaStreamSynchronize(stream));
    }

    size_t free_vram_for_pages(size_t vram_budget_bytes = 0) {
        use();
        size_t avail = 0, total = 0;
        MS_CU(cudaMemGetInfo(&avail, &total));
        return vram_ledger().effective_headroom(avail, vram_budget_bytes);
    }

    void alloc_global_pages(int pages) {
        use();
        total_pages = pages;
        kv_view.total_pages = pages;
        const int groups = owned_kv_groups(ashard.heads);
        if (groups <= 0) return;
        const size_t blks = size_t(pages) * t::kGlobalLayers * t::kBlocksPerPage * size_t(groups);
        if (kv_view.packed_global) {
            kv_view.global_pool = mem.alloc<t::KVPacked>(blks);
            kv_bytes += blks * sizeof(t::KVPacked);
        } else {
            kv_view.global_pool = mem.alloc<t::KVBlock>(blks);
            kv_bytes += blks * sizeof(t::KVBlock);
        }
    }

    void run_job(l::Job& j, bool allow_fast) {
        bool any_frost = false;
        bool all_frost = (j.count > 0);
        for (int wi = 0; wi < j.count; ++wi) {
            const bool is_f = tundra::frost::known(j.w[wi].l.ggml);
            any_frost = any_frost || is_f;
            all_frost = all_frost && is_f;
        }
        ms_require(!any_frost || all_frost, "mixed FROST and non-FROST weights in one linear::Job");
        if (all_frost) {
            if (mem.native) mem.native->forget();
            if (mem.fast) mem.fast->forget();
            ms_require(mem.frost != nullptr, "FROST dense executor not initialized");
            mem.frost->run(j, scratch, scratch_bytes, stream);
            return;
        }
        if (allow_fast && fast_prefill_enabled && mem.fast && j.m >= wide_pf_min && mem.fast->can_run(j)) {
            mem.fast->run(j, scratch, scratch_bytes, stream);
            return;
        }
        if (mem.fast) mem.fast->forget();
        mem.native->run(j, scratch, scratch_bytes, logits, stream);
    }

    void forward_step(int m, const int* h_ids, const int* h_slots, const int* h_pos,
                      const float* h_add_scales,
                      const std::vector<t::PagedSubRun>& subruns_global,
                      const std::vector<t::PagedSubRun>& subruns_local,
                      bool need_head, int head_row_offset, int head_row_count,
                      const RowSampleParam* h_sample) {
        use();
        MS_CU(cudaMemcpyAsync(d_ids, h_ids, size_t(m) * sizeof(int), cudaMemcpyHostToDevice, stream));
        MS_CU(cudaMemcpyAsync(d_row_slot, h_slots, size_t(m) * sizeof(int), cudaMemcpyHostToDevice, stream));
        MS_CU(cudaMemcpyAsync(d_row_pos, h_pos, size_t(m) * sizeof(int), cudaMemcpyHostToDevice, stream));
        if (d_row_add_scales && h_add_scales) {
            MS_CU(cudaMemcpyAsync(d_row_add_scales, h_add_scales, size_t(m) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
        }
        if (need_head && h_sample && head_row_count > 0) {
            MS_CU(cudaMemcpyAsync(d_sample_params, h_sample,
                                  size_t(head_row_count) * sizeof(RowSampleParam),
                                  cudaMemcpyHostToDevice, stream));
        }

        ms_embed_lookup(embedding, mem.host_embed, d_ids, h_ids, res, m, stream);
        if (d_image) {
            ms_scatter_image<<<m, 512, 0, stream>>>(d_ids, d_image, res);
        }

        const bool has_lora = has_active_lora();
        const bool use_fast = fast_prefill_enabled && mem.fast && m >= wide_pf_min;
        const bool fuse_1_16 = (ng == 1) && (m == 1 || m == 16) && !d_sub_directions && !d_add_directions && !has_lora;
        const bool fuse_fast = use_fast && !d_sub_directions && !d_add_directions;

        auto do_norm = [&](const B* br, const B* post, const B* pre, bool last_norm, bool next_is_frost = false) {
            if (next_is_frost) {
                if (mem.native) mem.native->forget();
                if (mem.fast) mem.fast->forget();
                t::norm(m, res, br, post, pre, x, t::Quant{}, last_norm, stream);
            } else if (fuse_fast && !last_norm) {
                if (mem.native) mem.native->forget();
                mem.fast->norm(m, res, br, post, pre, x, false, scratch, scratch_bytes, stream, has_lora);
            } else if (fuse_1_16) {
                mem.native->norm(m, res, br, post, pre, x, last_norm, scratch, stream);
            } else {
                t::norm(m, res, br, post, pre, x, t::Quant{}, last_norm, stream);
            }
        };

        do_norm(nullptr, nullptr, layers[0].in_norm, false);

        for (int i = 0; i < 52; ++i) {
            const auto& L = layers[i];
            const bool is_global = (i % 4 == 3);

            // 1. QKVG projection.
            if (ng == 1 || ng == 2) {
                l::Job j;
                j.m = m;
                j.x = x;
                j.count = 4;
                j.w[0] = L.q;
                j.w[1] = L.k;
                j.w[2] = L.v;
                j.w[3] = L.gate;
                j.direct[0] = q;
                j.direct[1] = k;
                j.direct[2] = v;
                j.direct[3] = gate;
                run_job(j, true);
#ifdef TUNDRA_WITH_LORA
                if (has_lora) {
                    const auto* x_bf16 = reinterpret_cast<const uint16_t*>(x);
                    if (lora_bank->has(i, tundra::core::LoraTarget::AttnQ))
                        MS_CU(lora_bank->apply_bf16_to_bf16(i, tundra::core::LoraTarget::AttnQ, x_bf16, H,
                                                            reinterpret_cast<uint16_t*>(q), L.q.l.n, m, stream));
                    if (lora_bank->has(i, tundra::core::LoraTarget::AttnK))
                        MS_CU(lora_bank->apply_bf16_to_bf16(i, tundra::core::LoraTarget::AttnK, x_bf16, H,
                                                            reinterpret_cast<uint16_t*>(k), L.k.l.n, m, stream));
                    if (lora_bank->has(i, tundra::core::LoraTarget::AttnV))
                        MS_CU(lora_bank->apply_bf16_to_bf16(i, tundra::core::LoraTarget::AttnV, x_bf16, H,
                                                            reinterpret_cast<uint16_t*>(v), L.v.l.n, m, stream));
                    if (lora_bank->has(i, tundra::core::LoraTarget::AttnGate))
                        MS_CU(lora_bank->apply_bf16_to_bf16(i, tundra::core::LoraTarget::AttnGate, x_bf16, H,
                                                            reinterpret_cast<uint16_t*>(gate), L.gate.l.n, m, stream));
                }
#endif
            } else {
                // TP3: ranks 0 & 2 project Q, K, V; rank 1 projects Gate.
                l::Job j;
                j.m = m;
                j.x = x;
                if (ashard.has_qkv) {
                    j.count = 3;
                    j.w[0] = L.q;
                    j.w[1] = L.k;
                    j.w[2] = L.v;
                    j.direct[0] = q;
                    j.direct[1] = k;
                    j.direct[2] = v;
                } else {
                    j.count = 1;
                    j.w[0] = L.gate;
                    j.direct[0] = gate;
                }
                run_job(j, true);
            }

            // 2. Paged 8-bit Tensor Core attention + multi-GPU exchange.
            const bool stop_early = !need_head && i == 51;
            const int sub_step = std::min(batch, 512);
            if (m <= sub_step) {
                if (ng == 1) {
                    t::paged_attention8(
                        kv_view, i, 32, m, d_row_slot, d_row_pos,
                        is_global ? subruns_global : subruns_local,
                        q, k, v, gate, stop_early ? nullptr : x,
                        means, max_means, stream,
                        [&](const t::Means& pm) {
                            if (stop_early) return false;
                            if (fuse_fast && ng == 1) {
                                mem.fast->gather(m, pm, gate, x, scratch, scratch_bytes, stream, has_lora);
                                return true;
                            }
                            if (fuse_1_16) {
                                mem.native->gather(m, pm, gate, x, scratch, stream);
                                return true;
                            }
                            return false;
                        });
                } else if (ng == 2) {
                    t::paged_attention8(
                        kv_view, i, 16, m, d_row_slot, d_row_pos,
                        is_global ? subruns_global : subruns_local,
                        q, k, v, gate, stop_early ? nullptr : shard_buf,
                        means, max_means, stream);
                    if (!stop_early) {
                        MS_CU(tg::all_gather_bf16(tp_link, shard_buf, x, m, 2048, 2048, 0, stream));
                    }
                } else {
                    // TP3: ranks 0 & 2 run paged KV + ungated mean; rank 1 computes gate sigmoid.
                    if (ashard.has_qkv) {
                        t::paged_attention8(
                            kv_view, i, 16, m, d_row_slot, d_row_pos,
                            is_global ? subruns_global : subruns_local,
                            q, k, v, nullptr, stop_early ? nullptr : shard_buf,
                            means, max_means, stream,
                            [&](const t::Means& pm) {
                                if (stop_early) return true;
                                MS_CU(tg::compute_ungated_mean(pm, shard_buf, m, stream));
                                return true;
                            });
                    } else if (!stop_early) {
                        MS_CU(tg::compute_gate_sigmoid(gate, shard_buf, m * 4096, stream));
                    }
                    if (!stop_early) {
                        MS_CU(tg::exchange_attn_tp3(tp_link, shard_buf, x, m, stream));
                    }
                }
            } else {
                if (mem.fast) mem.fast->forget();
                if (ashard.has_qkv) {
                    for (int s0 = 0; s0 < m; s0 += sub_step) {
                        const int sub = std::min(sub_step, m - s0);
                        const auto sub_sr = t::build_paged_subruns(is_global, sub, h_slots + s0, h_pos + s0);
                        B* sq = q + size_t(s0) * size_t(ashard.q_rows);
                        const B* sk = k + size_t(s0) * size_t(ashard.kv_rows);
                        const B* sv = v + size_t(s0) * size_t(ashard.kv_rows);
                        if (ng == 1) {
                            B* sx = stop_early ? nullptr : (x + size_t(s0) * 4096);
                            if (!stop_early && fuse_fast && (sub_step % 16) == 0) {
                                if (mem.native) mem.native->forget();
                                t::paged_attention8(
                                    kv_view, i, 32, sub, d_row_slot + s0, d_row_pos + s0, sub_sr,
                                    sq, sk, sv, gate + size_t(s0) * 4096, sx,
                                    means, max_means, stream,
                                    [&](const t::Means& pm) {
                                        mem.fast->gather_slice(
                                            m, s0, sub, pm, gate + size_t(s0) * 4096, sx, has_lora,
                                            scratch, scratch_bytes, stream);
                                        return true;
                                    });
                            } else {
                                if (mem.fast) mem.fast->forget();
                                t::paged_attention8(
                                    kv_view, i, 32, sub, d_row_slot + s0, d_row_pos + s0, sub_sr,
                                    sq, sk, sv, gate + size_t(s0) * 4096, sx,
                                    means, max_means, stream);
                            }
                        } else if (ng == 2) {
                            t::paged_attention8(
                                kv_view, i, 16, sub, d_row_slot + s0, d_row_pos + s0, sub_sr,
                                sq, sk, sv, gate + size_t(s0) * 2048,
                                stop_early ? nullptr : (shard_buf + size_t(s0) * 2048),
                                means, max_means, stream);
                        } else {
                            B* sd = stop_early ? nullptr : (shard_buf + size_t(s0) * 2048);
                            t::paged_attention8(
                                kv_view, i, 16, sub, d_row_slot + s0, d_row_pos + s0, sub_sr,
                                sq, sk, sv, nullptr, sd, means, max_means, stream,
                                [&](const t::Means& pm) {
                                    if (stop_early) return true;
                                    MS_CU(tg::compute_ungated_mean(pm, sd, sub, stream));
                                    return true;
                                });
                        }
                    }
                } else if (!stop_early) {
                    MS_CU(tg::compute_gate_sigmoid(gate, shard_buf, m * 4096, stream));
                }
                if (!stop_early && ng > 1) {
                    if (ng == 2) {
                        MS_CU(tg::all_gather_bf16(tp_link, shard_buf, x, m, 2048, 2048, 0, stream));
                    } else {
                        MS_CU(tg::exchange_attn_tp3(tp_link, shard_buf, x, m, stream));
                    }
                }
            }
            if (stop_early) return;

            // 3. Output projection O + gather + residual norm.
            {
                l::Job j;
                j.m = m;
                j.x = x;
                j.count = 1;
                j.w[0] = L.o;
                j.rounded = (ng == 1) ? branch : shard_buf;
                run_job(j, true);
#ifdef TUNDRA_WITH_LORA
                if (has_lora && lora_bank->has(i, tundra::core::LoraTarget::AttnOutput)) {
                    MS_CU(lora_bank->apply_bf16_to_bf16(
                        i, tundra::core::LoraTarget::AttnOutput,
                        reinterpret_cast<const uint16_t*>(x), 4096,
                        reinterpret_cast<uint16_t*>(branch), H, m, stream));
                }
#endif
                if (ng > 1) {
                    MS_CU(tg::all_gather_bf16(
                        tp_link, shard_buf, branch, m,
                        tg::o_down_shard(0, ng).count,
                        tg::o_down_shard(1, ng).count,
                        ng == 3 ? tg::o_down_shard(2, ng).count : 0,
                        stream));
                }
            }
            do_norm(branch, L.post_attn, L.pre_ffn, false, tundra::frost::known(L.g.l.ggml));

            // 4. Gate + Up + SwiGLU (+ gather on TP2/TP3).
            {
                B* glu_dst = (ng == 1) ? x : shard_buf;
                l::Job j;
                j.m = m;
                j.x = x;
                j.count = 2;
                j.w[0] = L.g;
                j.w[1] = L.u;
                if (use_fast && mem.fast && !has_lora) {
                    j.swiglu = true;
                    j.single_silu = ms_env("GLIMMER_SINGLE_SILU", 1) != 0;
                    j.rounded = glu_dst;
                    if (mem.fast->can_run(j)) {
                        mem.fast->run(j, scratch, scratch_bytes, stream);
                    } else {
                        j.swiglu = false;
                        j.rounded = nullptr;
                        j.direct[0] = g_buf;
                        j.direct[1] = up_buf;
                        run_job(j, false);
                        t::swiglu(m, ffn_shard.count, g_buf, up_buf, glu_dst, t::Quant{}, stream);
                    }
                } else {
                    j.direct[0] = g_buf;
                    j.direct[1] = up_buf;
                    run_job(j, true);
#ifdef TUNDRA_WITH_LORA
                    if (has_lora) {
                        const auto* x_bf16 = reinterpret_cast<const uint16_t*>(x);
                        if (lora_bank->has(i, tundra::core::LoraTarget::FfnGate))
                            MS_CU(lora_bank->apply_bf16_to_bf16(
                                i, tundra::core::LoraTarget::FfnGate, x_bf16, H,
                                reinterpret_cast<uint16_t*>(g_buf), ffn_shard.count, m, stream));
                        if (lora_bank->has(i, tundra::core::LoraTarget::FfnUp))
                            MS_CU(lora_bank->apply_bf16_to_bf16(
                                i, tundra::core::LoraTarget::FfnUp, x_bf16, H,
                                reinterpret_cast<uint16_t*>(up_buf), ffn_shard.count, m, stream));
                    }
#endif
                    if (mem.fast) mem.fast->forget();
                    t::swiglu(m, ffn_shard.count, g_buf, up_buf, glu_dst, t::Quant{}, stream);
                }
                if (ng > 1) {
                    MS_CU(tg::all_gather_bf16(
                        tp_link, shard_buf, x, m,
                        tg::ffn_shard(0, ng).count,
                        tg::ffn_shard(1, ng).count,
                        ng == 3 ? tg::ffn_shard(2, ng).count : 0,
                        stream));
                }
            }

            // 5. Down projection (+ gather on TP2/TP3) + residual norm + optional steering.
            {
                l::Job j;
                j.m = m;
                j.x = x;
                j.count = 1;
                j.w[0] = L.down;
                j.frost_a64 = true;
                j.rounded = (ng == 1) ? branch : shard_buf;
                run_job(j, true);
#ifdef TUNDRA_WITH_LORA
                if (has_lora && lora_bank->has(i, tundra::core::LoraTarget::FfnDown)) {
                    MS_CU(lora_bank->apply_bf16_to_bf16(
                        i, tundra::core::LoraTarget::FfnDown,
                        reinterpret_cast<const uint16_t*>(x), ffn_shard.count,
                        reinterpret_cast<uint16_t*>(branch), H, m, stream));
                }
#endif
                if (ng > 1) {
                    MS_CU(tg::all_gather_bf16(
                        tp_link, shard_buf, branch, m,
                        tg::o_down_shard(0, ng).count,
                        tg::o_down_shard(1, ng).count,
                        ng == 3 ? tg::o_down_shard(2, ng).count : 0,
                        stream));
                }
            }
            const bool last_layer = (i == 51);
            const B* next_gain = last_layer ? final_norm : layers[i + 1].in_norm;
            do_norm(branch, L.post_ffn, next_gain, last_layer);

            if (d_sub_directions && i >= sub_first && i <= sub_last) {
                if (mem.native) mem.native->forget();
                if (mem.fast) mem.fast->forget();
                ms_project_row<<<m, 512, 0, stream>>>(
                    res, d_sub_directions + size_t(i - 1) * H, sub_scale, next_gain, x, last_layer);
            }
            if (d_add_directions && ((add_layer_mask >> i) & 1ULL) && d_row_add_scales) {
                if (mem.native) mem.native->forget();
                if (mem.fast) mem.fast->forget();
                ms_add_row<<<m, 512, 0, stream>>>(
                    res, d_add_directions + size_t(i) * H, d_row_add_scales, next_gain, x, last_layer);
            }
        }

        if (!need_head || head_row_count <= 0) {
            if (mem.native) mem.native->forget();
            if (mem.fast) mem.fast->forget();
            return;
        }
        if (mem.fast) mem.fast->forget();
        if (head_row_offset > 0 && mem.native) {
            mem.native->forget();
        }
        l::Job hj;
        hj.m = head_row_count;
        hj.x = x + size_t(head_row_offset) * H;
        hj.count = 1;
        hj.w[0] = head;
        hj.out = logits;
        hj.head = l::Head::none;
        mem.native->run(hj, scratch, scratch_bytes, logits, stream);
#ifdef TUNDRA_WITH_LORA
        if (has_lora && lora_bank->has_head()) {
            MS_CU(lora_bank->apply_bf16(
                -1, tundra::core::LoraTarget::LmHead,
                reinterpret_cast<const uint16_t*>(hj.x), H,
                logits, head_shard.count, head_row_count, stream));
        }
#endif

        ms_sample_stage1<<<dim3(head_row_count, 16), 256, 0, stream>>>(
            logits, gumbel_partials, head_shard.count, head_shard.offset, d_sample_params);
        ms_sample_merge<<<head_row_count, 32, 0, stream>>>(
            gumbel_partials, gumbel_best, hits);
        if (ng > 1) {
            MS_CU(tg::merge_gumbel(tp_link, gumbel_best, hits, head_row_count, stream));
        }
    }
};

uint64_t hash_page_tokens(uint64_t prev_hash, const int* tokens_512, uint64_t cvec_key) {
    uint64_t h = prev_hash ^ (cvec_key + 0x9E3779B97F4A7C15ULL);
    for (int i = 0; i < t::kPageTokens; ++i) {
        if (tokens_512[i] < 0) return 0ULL; // never share vision-bearing pages
        uint64_t x = uint64_t(uint32_t(tokens_512[i])) + 0x517CC1B727220A95ULL;
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        h ^= x + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    }
    return h == 0ULL ? 1ULL : h;
}

struct CachedPageEntry {
    int32_t page_id = -1;
    uint64_t key = 0;
    std::list<uint64_t>::iterator lru_it;
    std::vector<std::vector<char>> local_snapshots; // per-rank local SWA 512-token snapshot
};

class HostPageAllocator {
    int total_pages_ = 0;
    std::vector<int> refcount_;
    std::vector<uint64_t> page_key_;
    std::deque<int32_t> uncached_free_;
    std::list<uint64_t> lru_; // front = oldest evictable (refcount == 0) cached page
    std::unordered_map<uint64_t, CachedPageEntry> cache_;
    static constexpr size_t kMaxLocalSnapshots = 128;
    size_t live_snapshots_ = 0;

public:
    explicit HostPageAllocator(int total_pages)
        : total_pages_(total_pages),
          refcount_(size_t(total_pages), 0),
          page_key_(size_t(total_pages), 0ULL) {
        for (int i = 0; i < total_pages; ++i) {
            uncached_free_.push_back(i);
        }
    }

    int available_pages() const {
        return int(uncached_free_.size() + lru_.size());
    }

    bool probe_cached(uint64_t key, bool& has_local_snap) const {
        has_local_snap = false;
        if (key == 0ULL) return false;
        auto it = cache_.find(key);
        if (it == cache_.end()) return false;
        has_local_snap = !it->second.local_snapshots.empty();
        return true;
    }

    int32_t lookup_and_retain(uint64_t key, bool need_local_snap,
                              const std::vector<std::vector<char>>** snap_out) {
        if (key == 0ULL) return -1;
        auto it = cache_.find(key);
        if (it == cache_.end()) return -1;
        if (need_local_snap && it->second.local_snapshots.empty()) return -1;
        const int32_t pid = it->second.page_id;
        if (refcount_[size_t(pid)] == 0) {
            lru_.erase(it->second.lru_it);
        }
        ++refcount_[size_t(pid)];
        if (snap_out) *snap_out = &it->second.local_snapshots;
        return pid;
    }

    int32_t allocate() {
        if (!uncached_free_.empty()) {
            const int32_t pid = uncached_free_.front();
            uncached_free_.pop_front();
            refcount_[size_t(pid)] = 1;
            page_key_[size_t(pid)] = 0ULL;
            return pid;
        }
        if (!lru_.empty()) {
            const uint64_t victim_key = lru_.front();
            lru_.pop_front();
            auto it = cache_.find(victim_key);
            const int32_t pid = it->second.page_id;
            if (!it->second.local_snapshots.empty()) --live_snapshots_;
            cache_.erase(it);
            refcount_[size_t(pid)] = 1;
            page_key_[size_t(pid)] = 0ULL;
            return pid;
        }
        return -1;
    }

    void publish_cached(int32_t pid, uint64_t key, std::vector<std::vector<char>>&& snaps) {
        if (key == 0ULL || pid < 0 || page_key_[size_t(pid)] != 0ULL) return;
        if (cache_.count(key)) return;
        if (!snaps.empty()) {
            if (live_snapshots_ >= kMaxLocalSnapshots) {
                for (uint64_t lru_key : lru_) {
                    auto lit = cache_.find(lru_key);
                    if (lit != cache_.end() && !lit->second.local_snapshots.empty()) {
                        lit->second.local_snapshots.clear();
                        --live_snapshots_;
                        break;
                    }
                }
            }
            if (live_snapshots_ >= kMaxLocalSnapshots) {
                snaps.clear();
            } else {
                ++live_snapshots_;
            }
        }
        page_key_[size_t(pid)] = key;
        CachedPageEntry entry;
        entry.page_id = pid;
        entry.key = key;
        entry.local_snapshots = std::move(snaps);
        cache_.emplace(key, std::move(entry));
    }

    void release(int32_t pid) {
        if (pid < 0 || pid >= total_pages_) return;
        const int rc = --refcount_[size_t(pid)];
        ms_require(rc >= 0, "PagedKvPool negative page refcount");
        if (rc == 0) {
            const uint64_t key = page_key_[size_t(pid)];
            if (key != 0ULL) {
                auto it = cache_.find(key);
                if (it != cache_.end()) {
                    lru_.push_back(key);
                    it->second.lru_it = std::prev(lru_.end());
                    return;
                }
            }
            uncached_free_.push_back(pid);
        }
    }
};

struct IncomingRequest {
    std::vector<int> ids;
    int max_tokens = 0;
    Options options;
    double arrival_time = 0.0;
    std::string inline_error;
};

struct ActiveSlot {
    bool active = false;
    bool in_prefill = false;
    bool waiting_feedback = false;
    std::string req_id;
    bool has_req_id = false;
    std::vector<int> prompt_ids;
    std::vector<int> generated_ids;
    int max_tokens = 0;
    Options options;
    int pos = 0;
    int cached_tokens = 0;
    int anchor = 0;
    uint64_t cvec_key = 0;
    tundra::core::ReasoningGate gate;
    std::vector<int32_t> pages;
    std::vector<uint64_t> page_hashes;
    double arrival_s = 0.0;
    double prefill_start_s = 0.0;
    double decode_start_s = 0.0;
    double pp_elapsed_s = 0.0;
    int decode_steps = 0;
};

} // namespace

int run_multi_slot_stdio(int devices, const std::vector<int>& explicit_gpu_ids,
                         int parallel_slots, int capacity,
                         bool reuse_default, bool vision_enabled,
                         bool fast_prefill, KvChoice active_kv,
                         const Weights& wt, const Control& control,
                         const std::vector<tundra::core::LoraAdapter>& loaded_loras,
                         size_t vram_budget_bytes) {
    if (devices < 1 || devices > 3) {
        throw std::invalid_argument("Muse-Glimmer --parallel > 1 / paged KV supports 1, 2, or 3 GPUs");
    }
    if (parallel_slots < 1) {
        throw std::invalid_argument("invalid --parallel count");
    }
    const KvChoice conc_kv = (active_kv == KvChoice::Auto) ? KvChoice::Q8 : active_kv;
    if (conc_kv != KvChoice::Q8 && conc_kv != KvChoice::Q4) {
        throw std::invalid_argument(
            "Muse-Glimmer --parallel > 1 / TP3 paged KV supports only --kv-type q8 or q4 (got " +
            std::string(kv_choice_name(conc_kv)) + ")");
    }
    bool active_lora = false;
    for (const auto& ad : loaded_loras) {
        if (!ad.zero_impact()) {
            active_lora = true;
            break;
        }
    }
    if (active_lora && devices > 1) {
        throw std::invalid_argument(
            "Muse-Glimmer --lora is not supported with multi-GPU tensor parallelism (TP > 1) in Phase 2A");
    }
    if (active_lora && wt.has_frost()) {
        throw std::invalid_argument(
            "Muse-Glimmer --lora is not supported with FROST FFN weights yet");
    }
    const int active_slots = std::min(parallel_slots, kMaxActiveSlots);

    int ubatch = ms_env("GLIMMER_PREFILL", 512);
    ms_require(is_valid_prefill_batch(ubatch), "invalid prefill width");
    ubatch = clamp_prefill_batch_to_capacity(ubatch, capacity);

    std::vector<int> dev_ids;
    if (!explicit_gpu_ids.empty()) {
        if (int(explicit_gpu_ids.size()) != devices) {
            throw std::invalid_argument("--gpu-ids count disagrees with device count");
        }
        dev_ids = explicit_gpu_ids;
    } else {
        dev_ids.resize(static_cast<size_t>(devices));
        for (int i = 0; i < devices; ++i) dev_ids[size_t(i)] = i;
    }

    const bool p2p_ok = (devices > 1) && !ms_env("GLIMMER_TP_HOST", 0) && c::probe(dev_ids);
    const int min_pages = std::max(active_slots, 2);
    const size_t blk_bytes = (conc_kv == KvChoice::Q4) ? sizeof(t::KVPacked) : sizeof(t::KVBlock);

    // Unified pre-flight VRAM budget and physical free-memory check before uploading GPU weights.
    {
        const size_t lora_gpu_bytes = active_lora ? estimate_ms_lora_device_bytes(loaded_loras) : 0;
        const bool gpu_embed = ms_env("GLIMMER_GPU_EMBED", 0) != 0;
        size_t est_required[4]{};
        int worst_rank = 0;
        for (int i = 0; i < devices; ++i) {
            const auto ashard = tg::attn_shard(i, devices);
            const int groups = owned_kv_groups(ashard.heads);
            const size_t page_bytes = (groups > 0)
                ? (size_t(t::kGlobalLayers) * t::kBlocksPerPage * size_t(groups) * blk_bytes)
                : 0;
            MultiSlotRankVramLedger pre{};
            pre.arena_bytes = estimate_ms_arena_fixed_bytes(
                i, devices, active_slots, capacity, ubatch, fast_prefill, gpu_embed, wt, control);
            pre.fast_fixed_bytes = fast_prefill ? kMultiSlotFastPrefillFixedBytes : 0;
            pre.lora_bytes = (i == 0) ? lora_gpu_bytes : 0;
            pre.tp_peer_bytes = (devices > 1 && p2p_ok) ? kMultiSlotTpPeerBytes : 0;
            pre.cuda_overhead_bytes = kMultiSlotCudaOverheadBytes;
            est_required[i] = pre.min_required_bytes((groups > 0) ? min_pages : 0, page_bytes);
            if (est_required[i] > est_required[worst_rank]) worst_rank = i;
        }

        if (vram_budget_bytes > 0 && est_required[worst_rank] > vram_budget_bytes) {
            const int need_mib = int((est_required[worst_rank] + 1048575ULL) >> 20);
            const int bud_mib = int(vram_budget_bytes >> 20);
            throw std::runtime_error(
                "insufficient VRAM budget for multi-slot paged KV pool (rank " + std::to_string(worst_rank) +
                " needs at least " + std::to_string(need_mib) + " MiB, budget is " +
                std::to_string(bud_mib) + " MiB); lower --parallel or raise --vram-budget");
        }

        int orig_dev = 0;
        cudaGetDevice(&orig_dev);
        for (int i = 0; i < devices; ++i) {
            MS_CU(cudaSetDevice(dev_ids[size_t(i)]));
            size_t avail = 0, total = 0;
            MS_CU(cudaMemGetInfo(&avail, &total));
            if (est_required[i] > avail) {
                cudaSetDevice(orig_dev);
                const int need_mib = int((est_required[i] + 1048575ULL) >> 20);
                const int avail_mib = int(avail >> 20);
                throw std::runtime_error(
                    "insufficient free VRAM for multi-slot paged KV pool on GPU " +
                    std::to_string(dev_ids[size_t(i)]) + " (needs at least " + std::to_string(need_mib) +
                    " MiB, available " + std::to_string(avail_mib) + " MiB); lower --capacity or --parallel");
            }
        }
        cudaSetDevice(orig_dev);
    }

    tg::Group tp_group;
    if (devices > 1) {
        ms_require(tp_group.init(dev_ids, p2p_ok), "TP gathered group initialization failed");
        std::cerr << "multi-slot tp=" << devices << " slots=" << active_slots
                  << " peer=" << tp_group.direct() << "\n";
    }

    std::vector<std::unique_ptr<MsRank>> ranks(static_cast<size_t>(devices));
    auto each_rank = [&](const std::function<void(MsRank&)>& fn) {
        if (devices == 1) {
            ranks[0]->use();
            fn(*ranks[0]);
            return;
        }
        std::exception_ptr errs[4]{};
        #pragma omp parallel for num_threads(devices) schedule(static, 1)
        for (int i = 0; i < devices; ++i) {
            try {
                ranks[size_t(i)]->use();
                fn(*ranks[size_t(i)]);
            } catch (...) {
                errs[i] = std::current_exception();
            }
        }
        for (int i = 0; i < devices; ++i) {
            if (errs[i]) std::rethrow_exception(errs[i]);
        }
    };

    for (int i = 0; i < devices; ++i) {
        ranks[size_t(i)] = std::make_unique<MsRank>(
            dev_ids[size_t(i)], i, devices, devices > 1 ? tp_group[i] : tg::RankLink{},
            active_slots, capacity, ubatch, fast_prefill, conc_kv, wt, control);
    }

#ifdef TUNDRA_WITH_LORA
    tundra::gpu_plugins::LoraBankGPU lora_bank;
    if (active_lora) {
        ranks[0]->use();
        std::string lerr;
        if (!lora_bank.init(loaded_loras, 52, lerr)) {
            throw std::invalid_argument("LoRA GPU init failed: " + lerr);
        }
        ranks[0]->lora_bank = &lora_bank;
    }
#endif

    // Determine shared global page pool capacity across KV-owning ranks.
    const int pages_per_cap = (capacity + t::kPageTokens - 1) / t::kPageTokens;
    int target_pages = std::max(pages_per_cap * active_slots, active_slots * 4);
    if (target_pages > 128) {
        target_pages = std::max(128, pages_per_cap * std::min(active_slots, 4));
    }
    int max_affordable_pages = INT_MAX;
    for (int i = 0; i < devices; ++i) {
        const auto& r = *ranks[size_t(i)];
        const int groups = r.ashard.heads / 16;
        const size_t page_bytes = (groups > 0)
            ? (size_t(t::kGlobalLayers) * t::kBlocksPerPage * size_t(groups) * blk_bytes)
            : 0;
        if (vram_budget_bytes > 0) {
            const size_t req_post = r.vram_ledger().min_required_bytes((groups > 0) ? min_pages : 0, page_bytes);
            if (req_post > vram_budget_bytes) {
                const int need_mib = int((req_post + 1048575ULL) >> 20);
                const int bud_mib = int(vram_budget_bytes >> 20);
                throw std::runtime_error(
                    "insufficient VRAM budget for multi-slot paged KV pool (rank " + std::to_string(i) +
                    " needs at least " + std::to_string(need_mib) + " MiB, budget is " +
                    std::to_string(bud_mib) + " MiB); lower --parallel or raise --vram-budget");
            }
        }
        if (groups <= 0) continue;
        const size_t free_b = ranks[size_t(i)]->free_vram_for_pages(vram_budget_bytes);
        max_affordable_pages = std::min(max_affordable_pages, int(free_b / page_bytes));
    }
    const int pool_pages = std::min(target_pages, max_affordable_pages);
    ms_require(pool_pages >= min_pages,
               vram_budget_bytes > 0
                   ? "insufficient VRAM budget for multi-slot paged KV pool; lower --parallel or raise --vram-budget"
                   : "insufficient free VRAM for multi-slot paged KV pool; lower --capacity or --parallel");
    each_rank([&](MsRank& r) {
        r.alloc_global_pages(pool_pages);
        if (vram_budget_bytes > 0) {
            ms_require(r.vram_ledger().total_used() <= vram_budget_bytes,
                       "insufficient VRAM budget after paged KV allocation");
        }
        if (r.mem.fast) {
            size_t avail = 0, total = 0;
            MS_CU(cudaMemGetInfo(&avail, &total));
            r.mem.fast->set_w4_cache_budget(
                r.vram_ledger().effective_headroom(avail, vram_budget_bytes));
        }
    });

    HostPageAllocator page_alloc(pool_pages);
    std::vector<int32_t> host_page_tables(size_t(active_slots) * size_t(pages_per_cap), 0);

    auto sync_slot_pt = [&](int s, const std::vector<int32_t>& pages) {
        if (pages.empty()) return;
        int32_t* row = host_page_tables.data() + size_t(s) * size_t(pages_per_cap);
        for (size_t i = 0; i < pages.size(); ++i) row[i] = pages[i];
        each_rank([&](MsRank& r) {
            MS_CU(cudaMemcpyAsync(
                r.d_page_tables + size_t(s) * size_t(pages_per_cap),
                row, pages.size() * sizeof(int32_t),
                cudaMemcpyHostToDevice, r.stream));
        });
    };

    std::mutex out_mu;
    auto write_json_line = [&](const std::string& line) {
        std::lock_guard<std::mutex> lk(out_mu);
        std::cout << line << std::endl;
    };

    {
        const auto& r0 = *ranks[0];
        const int kv_mib = int(double(r0.kv_bytes) / 1048576.0 + 0.5);
        const int scratch_mib = int(double(r0.compute_scratch_bytes) / 1048576.0 + 0.5);
        const int emb_vram_mib = int(double(r0.mem.embed_vram_bytes) / 1048576.0 + 0.5);
        nlohmann::json ready = {
            {"ready", true},
            {"capacity", capacity},
            {"parallel", active_slots},
            {"paged_tokens", pool_pages * t::kPageTokens},
            {"fast_prefill", fast_prefill},
            {"kv_type", kv_choice_name(r0.kv_choice)},
            {"kv_vram_mib", kv_mib},
            {"ubatch", r0.batch},
            {"compute_scratch_mib", scratch_mib},
            {"embed_type", embed_qtype_name(r0.mem.embed_qtype)},
            {"embed_vram_mib", emb_vram_mib}
        };
        write_json_line(ready.dump());
    }

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<IncomingRequest> pending_reqs;
    std::unordered_map<std::string, std::deque<std::string>> feedback_cmds;
    std::deque<std::string> anon_feedback_cmds;
    bool stdin_closed = false;
    bool quit_requested = false;

    std::thread reader([&] {
        std::string line;
        while (std::getline(std::cin, line)) {
            try {
                if (line == "QUIT") {
                    std::lock_guard<std::mutex> lk(q_mu);
                    quit_requested = true;
                    stdin_closed = true;
                    q_cv.notify_all();
                    return;
                }
                if (line == "next" || line == "stop") {
                    std::lock_guard<std::mutex> lk(q_mu);
                    anon_feedback_cmds.push_back(line);
                    q_cv.notify_all();
                    continue;
                }
                // Check for multiplexed feedback command {"req_id": "...", "cmd": "next"|"stop"}.
                if (line.size() < 256 && line.find("\"cmd\"") != std::string::npos) {
                    auto cj = nlohmann::json::parse(line, nullptr, false);
                    if (cj.is_object() && cj.contains("cmd") && cj["cmd"].is_string() && !cj.contains("ids")) {
                        const std::string cmd = cj["cmd"].get<std::string>();
                        std::string rid;
                        if (cj.contains("req_id") && !extract_req_id_json(line, rid)) {
                            write_json_line("{\"error\":\"invalid req_id in feedback command\"}");
                            continue;
                        }
                        std::lock_guard<std::mutex> lk(q_mu);
                        if (!rid.empty()) feedback_cmds[rid].push_back(cmd);
                        else anon_feedback_cmds.push_back(cmd);
                        q_cv.notify_all();
                        continue;
                    }
                }

                IncomingRequest req;
                req.arrival_time = ms_now();
                if (!parse_request(line, capacity, V, req.ids, req.max_tokens, &req.options)) {
                    nlohmann::json err = {{"error", "invalid ids, output budget, capacity or sampling options"}};
                    std::string rid;
                    if (extract_req_id_json(line, rid)) {
                        err["req_id"] = rid;
                    }
                    write_json_line(err.dump());
                    continue;
                }
                if (!reuse_default) req.options.reuse = false;
                if (req.options.image_rows && !vision_enabled) {
                    nlohmann::json err = {{"error", "vision is disabled"}};
                    if (req.options.has_req_id) err["req_id"] = req.options.req_id;
                    write_json_line(err.dump());
                    continue;
                }
                if (req.options.image_rows > 0) {
                    req.options.image.resize(size_t(req.options.image_rows) * H);
                    const size_t img_bytes = req.options.image.size() * sizeof(uint16_t);
                    nlohmann::json ack = {{"image_bytes", img_bytes}};
                    if (req.options.has_req_id) ack["req_id"] = req.options.req_id;
                    write_json_line(ack.dump());
                    if (!std::cin.read(reinterpret_cast<char*>(req.options.image.data()), std::streamsize(img_bytes))) {
                        break;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    pending_reqs.push_back(std::move(req));
                }
                q_cv.notify_all();
            } catch (const std::exception&) {
                nlohmann::json err = {{"error", "malformed request"}};
                std::string rid;
                if (extract_req_id_json(line, rid)) err["req_id"] = rid;
                write_json_line(err.dump());
            }
        }
        std::lock_guard<std::mutex> lk(q_mu);
        stdin_closed = true;
        q_cv.notify_all();
    });

    struct ReaderGuard {
        std::thread& t;
        ~ReaderGuard() {
            if (!t.joinable()) return;
            if (std::uncaught_exceptions() > 0) {
                t.detach();
            } else {
                t.join();
            }
        }
    } reader_guard{reader};

    std::vector<ActiveSlot> slots(static_cast<size_t>(active_slots));

    auto configure_slot_gate = [&](ActiveSlot& sl) {
        sl.cvec_key = control.directions.empty() ? 0ULL : 1ULL;
        if (control.additive) {
            bool on = true;
            float t_scale = control.target_scale;
            int t_start = control.t_start;
            tundra::core::CvecGateMode gmode = control.gate;
            int dline = control.deadline;
            const auto& opt = sl.options;
            if (opt.has_cvec_enabled) on = opt.cvec_enabled;
            if (opt.has_cvec_scale) t_scale = opt.cvec_scale;
            if (opt.has_cvec_start) t_start = opt.cvec_start;
            if (opt.has_cvec_gate) tundra::core::parse_cvec_gate(opt.cvec_gate, gmode);
            if (opt.has_cvec_deadline) dline = opt.cvec_deadline;
            const bool sc_explicit = opt.has_cvec_scale || control.scale_explicit;
            float alpha = 0.f;
            if (on) {
                std::string aerr;
                if (!control.additive_data.compute_effective_alpha(t_scale, sc_explicit, alpha, aerr)) {
                    throw std::runtime_error(aerr);
                }
            }
            sl.gate.configure(tundra::core::ReasoningDialect::MuseAtem, gmode, t_scale, alpha,
                              t_start, dline, on, control.t_ramp);
            sl.gate.apply_metadata_delimiters(control.additive_data);
            sl.gate.reset(sl.max_tokens);
            sl.gate.ingest_prompt(sl.prompt_ids.data(), sl.prompt_ids.size());
            sl.cvec_key = sl.gate.cache_key(control.digest);
        }
#ifdef TUNDRA_WITH_LORA
        if (lora_bank.active()) {
            const uint64_t ld = lora_bank.digest();
            sl.cvec_key ^= ld + 0x9e3779b97f4a7c15ULL + (sl.cvec_key << 6) + (sl.cvec_key >> 2);
            if (sl.cvec_key == 0ULL) sl.cvec_key = ld | 1ULL;
        }
#endif
    };

    auto release_slot = [&](ActiveSlot& sl) {
        for (int32_t pid : sl.pages) {
            page_alloc.release(pid);
        }
        sl.pages.clear();
        sl.page_hashes.clear();
        sl.prompt_ids.clear();
        sl.generated_ids.clear();
        sl.options = Options{};
        sl.active = false;
        sl.in_prefill = false;
        sl.waiting_feedback = false;
    };

    auto finish_slot = [&](ActiveSlot& sl) {
        const double end_s = ms_now();
        const double dec_s = sl.decode_start_s > 0.0 ? std::max(0.0, end_s - sl.decode_start_s) : 0.0;
        const size_t gen_n = sl.generated_ids.size();
        const double tok_s = (dec_s > 0.0 && gen_n > 1) ? (double(gen_n - 1) / dec_s) : 0.0;
        nlohmann::json res = {
            {"tp", std::to_string(devices)},
            {"mode", "paged"},
            {"precision", "a16"},
            {"wire", "bf16"},
            {"prompt", "stdio"},
            {"n", int(sl.prompt_ids.size())},
            {"cached_tokens", sl.cached_tokens},
            {"draft_tp", 1},
            {"prefill", ubatch},
            {"pp_s", sl.pp_elapsed_s},
            {"setup_s", std::max(0.0, sl.prefill_start_s - sl.arrival_s)},
            {"wall_s", std::max(0.0, end_s - sl.arrival_s)},
            {"seconds", dec_s},
            {"tok_s", tok_s},
            {"rounds", std::max(1, sl.decode_steps)},
            {"tau", 1.0},
            {"ms", (sl.decode_steps > 0) ? (dec_s * 1000.0 / sl.decode_steps) : 0.0},
            {"ids", sl.generated_ids}
        };
        if (sl.has_req_id) res["req_id"] = sl.req_id;
        write_json_line(res.dump());
        release_slot(sl);
    };

    auto emit_token = [&](ActiveSlot& sl, int tok) -> bool {
        if (control.additive) {
            if (!sl.generated_ids.empty()) sl.gate.note_decode_step(false);
            int forced = -1;
            bool trig = false;
            if (sl.gate.poll_deadline_token(forced, trig)) {
                tok = forced;
            }
            sl.gate.on_generated_token(tok);
        }
        sl.generated_ids.push_back(tok);
        sl.anchor = tok;
        if (sl.options.stream) {
            nlohmann::json delta = {{"delta", nlohmann::json::array({tok})}};
            if (sl.has_req_id) delta["req_id"] = sl.req_id;
            write_json_line(delta.dump());
            if (sl.options.feedback) {
                sl.waiting_feedback = true;
            }
        }
        const bool done = int(sl.generated_ids.size()) >= sl.max_tokens || tok == 200001 || tok == 200008;
        if (done && !sl.waiting_feedback) {
            finish_slot(sl);
            return false;
        }
        return true;
    };

    auto ensure_slot_pages = [&](int slot_idx, ActiveSlot& sl, int target_len) -> bool {
        const int needed = (target_len + t::kPageTokens - 1) / t::kPageTokens;
        if (int(sl.pages.size()) >= needed) return true;
        const int add = needed - int(sl.pages.size());
        if (page_alloc.available_pages() < add) return false;
        for (int i = 0; i < add; ++i) {
            const int32_t pid = page_alloc.allocate();
            ms_require(pid >= 0, "PagedKvPool unexpected page exhaustion");
            sl.pages.push_back(pid);
        }
        sync_slot_pt(slot_idx, sl.pages);
        return true;
    };

    auto select_token_for_row = [&](ActiveSlot& sl, int head_row, int gpu_tok) -> int {
        const bool filtered = sl.options.temperature > 0.0 &&
                              (sl.options.top_k > 0 || sl.options.top_p < 1.0 || sl.options.min_p > 0.0);
        if (!filtered) return gpu_tok;
        std::vector<float> scores(V);
        each_rank([&](MsRank& r) {
            const int w = r.head_shard.count;
            ms_softcap<<<(w + 255) / 256, 256, 0, r.stream>>>(r.logits + size_t(head_row) * size_t(w), w);
            MS_CU(cudaMemcpyAsync(scores.data() + r.head_shard.offset,
                                  r.logits + size_t(head_row) * size_t(w),
                                  size_t(w) * sizeof(float),
                                  cudaMemcpyDeviceToHost, r.stream));
            MS_CU(cudaStreamSynchronize(r.stream));
        });
        return sl.options.sample(scores);
    };

    auto slot_target_pages = [&](int prompt_len, int max_tok) -> int {
        return paged_kv_required_pages(prompt_len, max_tok, t::kPageTokens);
    };

    while (true) {
        bool quit_now = false;
        bool stdin_closed_snap = false;
        {
            std::lock_guard<std::mutex> lk(q_mu);
            quit_now = quit_requested;
            stdin_closed_snap = stdin_closed;
        }
        if (quit_now) {
            for (auto& sl : slots) {
                if (sl.active) release_slot(sl);
            }
            break;
        }

        bool any_active = false;
        bool any_runnable = false;
        for (auto& sl : slots) {
            if (!sl.active) continue;
            any_active = true;
            std::string cmd;
            bool pop_cmd = false;
            {
                std::lock_guard<std::mutex> lk(q_mu);
                if (sl.has_req_id) {
                    auto it = feedback_cmds.find(sl.req_id);
                    if (it != feedback_cmds.end() && !it->second.empty()) {
                        if (sl.waiting_feedback || it->second.front() != "next") {
                            cmd = it->second.front();
                            it->second.pop_front();
                            if (it->second.empty()) feedback_cmds.erase(it);
                            pop_cmd = true;
                        }
                    }
                } else if (!anon_feedback_cmds.empty()) {
                    if (sl.waiting_feedback || anon_feedback_cmds.front() != "next") {
                        cmd = anon_feedback_cmds.front();
                        anon_feedback_cmds.pop_front();
                        pop_cmd = true;
                    }
                }
            }
            if (pop_cmd) {
                const bool was_waiting = sl.waiting_feedback;
                sl.waiting_feedback = false;
                if (cmd != "next") {
                    finish_slot(sl);
                    continue;
                }
                if (was_waiting && !sl.generated_ids.empty()) {
                    const int last_tok = sl.generated_ids.back();
                    if (int(sl.generated_ids.size()) >= sl.max_tokens ||
                        last_tok == 200001 || last_tok == 200008) {
                        finish_slot(sl);
                        continue;
                    }
                }
            } else if (sl.waiting_feedback && stdin_closed_snap) {
                sl.waiting_feedback = false;
                finish_slot(sl);
                continue;
            }
            if (sl.active && !sl.waiting_feedback) any_runnable = true;
        }

        // Recompute any_active after handling stop/EOF completions.
        any_active = false;
        for (const auto& sl : slots) {
            if (sl.active) {
                any_active = true;
                break;
            }
        }

        // Admit new requests into idle slots when reserved + new pages fit in the pool.
        {
            std::unique_lock<std::mutex> lk(q_mu);
            if (!any_runnable && pending_reqs.empty()) {
                if (quit_requested || (stdin_closed && !any_active)) break;
                q_cv.wait_for(lk, std::chrono::milliseconds(5));
                continue;
            }
            for (int s = 0; s < active_slots && !pending_reqs.empty(); ++s) {
                if (slots[size_t(s)].active) continue;
                auto& next_req = pending_reqs.front();
                if (next_req.options.has_req_id) {
                    auto fit = feedback_cmds.find(next_req.options.req_id);
                    if (fit != feedback_cmds.end() && !fit->second.empty() && fit->second.front() != "next") {
                        fit->second.pop_front();
                        if (fit->second.empty()) feedback_cmds.erase(fit);
                        nlohmann::json res = {
                            {"tp", std::to_string(devices)},
                            {"mode", "paged"},
                            {"precision", "a16"},
                            {"wire", "bf16"},
                            {"prompt", "stdio"},
                            {"n", int(next_req.ids.size())},
                            {"cached_tokens", 0},
                            {"draft_tp", 1},
                            {"prefill", ubatch},
                            {"pp_s", 0.0},
                            {"setup_s", 0.0},
                            {"wall_s", std::max(0.0, ms_now() - next_req.arrival_time)},
                            {"seconds", 0.0},
                            {"tok_s", 0.0},
                            {"rounds", 0},
                            {"tau", 1.0},
                            {"ms", 0.0},
                            {"ids", nlohmann::json::array()},
                            {"req_id", next_req.options.req_id}
                        };
                        write_json_line(res.dump());
                        pending_reqs.pop_front();
                        --s;
                        continue;
                    }
                }
                const int prompt_len = int(next_req.ids.size());
                const int req_need_pages = slot_target_pages(prompt_len, next_req.max_tokens);
                int reserved_unallocated = 0;
                for (const auto& active_sl : slots) {
                    if (!active_sl.active) continue;
                    const int need = slot_target_pages(int(active_sl.prompt_ids.size()), active_sl.max_tokens);
                    reserved_unallocated += std::max(0, need - int(active_sl.pages.size()));
                }
                const auto adm = classify_paged_kv_admission(
                    pool_pages, page_alloc.available_pages(), reserved_unallocated,
                    any_active, req_need_pages);
                if (adm == PagedKvAdmission::Reject) {
                    nlohmann::json err = {{"error", "request exceeds paged KV pool capacity"}};
                    if (next_req.options.has_req_id) err["req_id"] = next_req.options.req_id;
                    write_json_line(err.dump());
                    pending_reqs.pop_front();
                    --s;
                    continue;
                }
                if (adm == PagedKvAdmission::Wait) {
                    break; // hold queued requests until active slots finish and release pages
                }

                ActiveSlot& sl = slots[size_t(s)];
                sl.active = true;
                sl.in_prefill = true;
                sl.waiting_feedback = false;
                sl.has_req_id = next_req.options.has_req_id;
                sl.req_id = next_req.options.req_id;
                sl.prompt_ids = std::move(next_req.ids);
                sl.generated_ids.clear();
                sl.max_tokens = next_req.max_tokens;
                sl.options = std::move(next_req.options);
                sl.arrival_s = next_req.arrival_time;
                sl.prefill_start_s = ms_now();
                sl.decode_start_s = 0.0;
                sl.pp_elapsed_s = 0.0;
                sl.decode_steps = 0;
                sl.pos = 0;
                sl.cached_tokens = 0;
                sl.pages.clear();
                sl.page_hashes.clear();
                pending_reqs.pop_front();
                lk.unlock();

                configure_slot_gate(sl);

                // Prefix-cache lookup across complete 512-token pages (always leaving >= 1 token to prefill).
                const int full_pages = (prompt_len - 1) / t::kPageTokens;
                uint64_t running_hash = 0xCBF29CE484222325ULL;
                for (int pg = 0; pg < full_pages; ++pg) {
                    const uint64_t h = hash_page_tokens(
                        running_hash, sl.prompt_ids.data() + pg * t::kPageTokens, sl.cvec_key);
                    sl.page_hashes.push_back(h);
                    running_hash = h;
                }
                if (sl.options.reuse && sl.options.image_rows == 0 && full_pages > 0) {
                    std::vector<uint8_t> snap_avail(static_cast<size_t>(full_pages), 0);
                    int raw_hits = 0;
                    for (int pg = 0; pg < full_pages; ++pg) {
                        bool has_snap = false;
                        if (!page_alloc.probe_cached(sl.page_hashes[size_t(pg)], has_snap)) break;
                        snap_avail[size_t(pg)] = has_snap ? 1 : 0;
                        raw_hits = pg + 1;
                    }
                    // Every retained prefix page within the 2048-token SWA lookback from
                    // the start of the uncached suffix MUST have a local SWA snapshot!
                    int hit_pages = raw_hits;
                    while (hit_pages > 0) {
                        const int hit_tokens = hit_pages * t::kPageTokens;
                        const int swa_floor = std::max(0, hit_tokens - t::window);
                        int missing_pg = -1;
                        for (int pg = 0; pg < hit_pages; ++pg) {
                            if ((pg + 1) * t::kPageTokens > swa_floor && !snap_avail[size_t(pg)]) {
                                missing_pg = pg;
                                break;
                            }
                        }
                        if (missing_pg < 0) break;
                        hit_pages = missing_pg;
                    }
                    const int swa_floor = std::max(0, hit_pages * t::kPageTokens - t::window);
                    for (int pg = 0; pg < hit_pages; ++pg) {
                        const int page_end = (pg + 1) * t::kPageTokens;
                        const bool touches_swa = (page_end > swa_floor);
                        const std::vector<std::vector<char>>* snaps = nullptr;
                        const int32_t cached_pid = page_alloc.lookup_and_retain(
                            sl.page_hashes[size_t(pg)], touches_swa, &snaps);
                        if (cached_pid < 0) break;
                        sl.pages.push_back(cached_pid);
                        if (touches_swa && snaps && snaps->size() == size_t(devices)) {
                            const int page_start = pg * t::kPageTokens;
                            each_rank([&](MsRank& r) {
                                if (r.kv_view.groups > 0) {
                                    t::copy_paged_local_page_snapshot(
                                        r.kv_view, s, page_start,
                                        const_cast<char*>((*snaps)[size_t(r.id)].data()),
                                        true, r.stream);
                                }
                                MS_CU(cudaStreamSynchronize(r.stream));
                            });
                        }
                        sl.pos = page_end;
                        sl.cached_tokens = page_end;
                    }
                }
                if (!ensure_slot_pages(s, sl, prompt_len)) {
                    // Re-queue cleanly if another slot consumed pages concurrently.
                    IncomingRequest retry;
                    retry.ids = std::move(sl.prompt_ids);
                    retry.max_tokens = sl.max_tokens;
                    retry.options = std::move(sl.options);
                    retry.arrival_time = sl.arrival_s;
                    release_slot(sl);
                    lk.lock();
                    pending_reqs.push_front(std::move(retry));
                    break;
                }
                any_active = true;
                any_runnable = true;
                lk.lock();
            }
        }

        // 1. Run one prefill chunk for the earliest slot in PREFILL phase.
        int pf_slot = -1;
        for (int s = 0; s < active_slots; ++s) {
            if (slots[size_t(s)].active && slots[size_t(s)].in_prefill && !slots[size_t(s)].waiting_feedback) {
                pf_slot = s;
                break;
            }
        }
        if (pf_slot >= 0) {
            ActiveSlot& sl = slots[size_t(pf_slot)];
            const int prompt_len = int(sl.prompt_ids.size());
            const int rem = prompt_len - sl.pos;
            const int page_rem = t::kPageTokens - (sl.pos % t::kPageTokens);
            const int max_pf_chunk = std::min(ranks[0]->pf_batch, page_rem);
            int chunk = std::min(max_pf_chunk, rem);
            const bool chunk_uses_fast = fast_prefill && chunk >= ranks[0]->wide_pf_min;
            if (!chunk_uses_fast && chunk > 16 && (chunk % 64) != 0) {
                chunk = (chunk >= 64) ? ((chunk / 64) * 64) : 16;
            }
            const bool is_last_chunk = (sl.pos + chunk == prompt_len);

            std::vector<int> h_slots(static_cast<size_t>(chunk), pf_slot);
            std::vector<int> h_pos(static_cast<size_t>(chunk));
            for (int i = 0; i < chunk; ++i) h_pos[size_t(i)] = sl.pos + i;
            const auto sr_global = (chunk <= ubatch)
                ? t::build_paged_subruns(true, chunk, h_slots.data(), h_pos.data())
                : std::vector<t::PagedSubRun>{};
            const auto sr_local = (chunk <= ubatch)
                ? t::build_paged_subruns(false, chunk, h_slots.data(), h_pos.data())
                : std::vector<t::PagedSubRun>{};

            std::vector<float> h_scales;
            if (control.additive) {
                h_scales.assign(size_t(chunk), sl.gate.current_scale(true));
            }

            if (sl.options.image_rows > 0 && sl.pos == 0) {
                each_rank([&](MsRank& r) {
                    r.image_mem = std::make_unique<MsArena>();
                    r.d_image = r.image_mem->alloc<B>(sl.options.image.size(),
                                                      reinterpret_cast<const B*>(sl.options.image.data()));
                });
            }

            RowSampleParam sp{};
            sp.seed = sl.options.seed;
            sp.temp = sl.options.temperature;
            sp.abs_pos = uint64_t(prompt_len - 1);
            sp.use_gumbel = (sl.options.temperature > 0.0 &&
                             sl.options.top_k == 0 && sl.options.top_p >= 1.0 && sl.options.min_p <= 0.0)
                                ? 1
                                : 0;

            const double t0 = ms_now();
            d::Candidate cand{};
            each_rank([&](MsRank& r) {
                r.forward_step(chunk, sl.prompt_ids.data() + sl.pos, h_slots.data(), h_pos.data(),
                               h_scales.empty() ? nullptr : h_scales.data(),
                               sr_global, sr_local,
                               is_last_chunk, is_last_chunk ? (chunk - 1) : 0, is_last_chunk ? 1 : 0,
                               is_last_chunk ? &sp : nullptr);
                if (is_last_chunk && r.id == 0) {
                    MS_CU(cudaMemcpyAsync(&cand, r.hits, sizeof(cand), cudaMemcpyDeviceToHost, r.stream));
                }
                MS_CU(cudaStreamSynchronize(r.stream));
            });
            sl.pp_elapsed_s += (ms_now() - t0);
            if (devices > 1) ms_require(tp_group.healthy(), "TP gathered fault during prefill");

            // Publish newly completed 512-token prefix pages into the page cache.
            if (sl.options.reuse && sl.options.image_rows == 0) {
                const int prev_full = sl.pos / t::kPageTokens;
                const int new_full = std::min((sl.pos + chunk) / t::kPageTokens, int(sl.page_hashes.size()));
                for (int pg = prev_full; pg < new_full; ++pg) {
                    std::vector<std::vector<char>> snaps(static_cast<size_t>(devices));
                    each_rank([&](MsRank& r) {
                        if (r.kv_view.groups > 0) {
                            snaps[size_t(r.id)].resize(t::paged_local_page_snapshot_bytes(r.kv_view.groups));
                            t::copy_paged_local_page_snapshot(
                                r.kv_view, pf_slot, pg * t::kPageTokens,
                                snaps[size_t(r.id)].data(), false, r.stream);
                            MS_CU(cudaStreamSynchronize(r.stream));
                        }
                    });
                    page_alloc.publish_cached(sl.pages[size_t(pg)], sl.page_hashes[size_t(pg)], std::move(snaps));
                }
            }

            sl.pos += chunk;
            if (is_last_chunk) {
                if (sl.options.image_rows > 0) {
                    each_rank([&](MsRank& r) {
                        r.d_image = nullptr;
                        r.image_mem.reset();
                    });
                }
                sl.in_prefill = false;
                sl.decode_start_s = ms_now();
                const int first_tok = select_token_for_row(sl, 0, cand.id);
                emit_token(sl, first_tok);
            }
        }

        // 2. Run one batched decode step across ALL active DECODE slots (M = 1..16)!
        int dec_slots[kMaxActiveSlots];
        int dec_ids[kMaxActiveSlots];
        int dec_pos[kMaxActiveSlots];
        float dec_scales[kMaxActiveSlots];
        RowSampleParam dec_sample[kMaxActiveSlots];
        int m_dec = 0;

        for (int s = 0; s < active_slots && m_dec < kMaxActiveSlots; ++s) {
            ActiveSlot& sl = slots[size_t(s)];
            if (!sl.active || sl.in_prefill || sl.waiting_feedback) continue;
            if (!ensure_slot_pages(s, sl, sl.pos + 1)) {
                // Temporarily pause this slot until another slot finishes and releases a page.
                continue;
            }
            dec_slots[m_dec] = s;
            dec_ids[m_dec] = sl.anchor;
            dec_pos[m_dec] = sl.pos;
            dec_scales[m_dec] = control.additive ? sl.gate.current_scale(false) : 0.f;
            dec_sample[m_dec] = {
                sl.options.seed,
                sl.options.temperature,
                uint64_t(sl.pos),
                (sl.options.temperature > 0.0 &&
                 sl.options.top_k == 0 && sl.options.top_p >= 1.0 && sl.options.min_p <= 0.0)
                    ? 1
                    : 0,
                0
            };
            ++m_dec;
        }

        if (m_dec > 0) {
            const auto sr_global = t::build_paged_subruns(true, m_dec, dec_slots, dec_pos);
            const auto sr_local = t::build_paged_subruns(false, m_dec, dec_slots, dec_pos);
            d::Candidate cands[kMaxActiveSlots]{};
            each_rank([&](MsRank& r) {
                r.forward_step(m_dec, dec_ids, dec_slots, dec_pos,
                               control.additive ? dec_scales : nullptr,
                               sr_global, sr_local,
                               true, 0, m_dec, dec_sample);
                if (r.id == 0) {
                    MS_CU(cudaMemcpyAsync(cands, r.hits, size_t(m_dec) * sizeof(d::Candidate),
                                          cudaMemcpyDeviceToHost, r.stream));
                }
                MS_CU(cudaStreamSynchronize(r.stream));
            });
            if (devices > 1) ms_require(tp_group.healthy(), "TP gathered fault during decode");

            for (int r_idx = 0; r_idx < m_dec; ++r_idx) {
                ActiveSlot& sl = slots[size_t(dec_slots[r_idx])];
                ++sl.pos;
                ++sl.decode_steps;
                const int tok = select_token_for_row(sl, r_idx, cands[r_idx].id);
                emit_token(sl, tok);
            }
        } else if (pf_slot < 0) {
            // Safety net: if all runnable decode slots were unable to allocate a new KV page,
            // never spin forever: preempt an un-emitted slot or finish the highest-index stalled slot.
            int active_count = 0;
            int victim = -1;
            int requeue_victim = -1;
            for (int s = 0; s < active_slots; ++s) {
                const auto& sl = slots[size_t(s)];
                if (!sl.active) continue;
                ++active_count;
                if (!sl.in_prefill && !sl.waiting_feedback) {
                    victim = s;
                    if (sl.generated_ids.empty()) requeue_victim = s;
                }
            }
            if (active_count > 1 && requeue_victim >= 0) {
                ActiveSlot& sl = slots[size_t(requeue_victim)];
                IncomingRequest retry;
                retry.ids = std::move(sl.prompt_ids);
                retry.max_tokens = sl.max_tokens;
                retry.options = std::move(sl.options);
                retry.arrival_time = sl.arrival_s;
                release_slot(sl);
                std::lock_guard<std::mutex> lk(q_mu);
                pending_reqs.push_front(std::move(retry));
            } else if (victim >= 0) {
                ActiveSlot& sl = slots[size_t(victim)];
                nlohmann::json err = {{"error", "paged KV pool exhausted during decode"}};
                if (sl.has_req_id) err["req_id"] = sl.req_id;
                write_json_line(err.dump());
                release_slot(sl);
            } else {
                std::unique_lock<std::mutex> lk(q_mu);
                if (!quit_requested) {
                    q_cv.wait_for(lk, std::chrono::milliseconds(5));
                }
            }
        }
    }

    if (reader.joinable()) reader.join();
    return 0;
}

} // namespace glimmer
