// SPDX-License-Identifier: MIT
#include "tundra/gpu_plugins/lora_expert.hpp"
#include "tundra/gpu_plugins/routed_activation.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "strata/kernels/q8_1_finite.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace tundra::gpu_plugins {

namespace {

__device__ __forceinline__ float to_f32(float v) noexcept { return v; }
__device__ __forceinline__ float to_f32(__half v) noexcept { return __half2float(v); }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) noexcept { return __bfloat162float(v); }

__device__ __forceinline__ void store_from_f32(float* dst, float v) noexcept { *dst = v; }
__device__ __forceinline__ void store_from_f32(__half* dst, float v) noexcept { *dst = __float2half_rn(v); }
__device__ __forceinline__ void store_from_f32(__nv_bfloat16* dst, float v) noexcept {
    *dst = __float2bfloat16_rn(v);
}

// Entries are in group order until the down kernel scatters into slot order.
// All bounds and expert IDs remain on the GPU throughout graph replay.
__device__ __forceinline__ int moe_slice(RoutedRows p, int i, int count, const int32_t* map) {
    const int dst = p.dst ? p.dst[i] : i;
    if (static_cast<unsigned>(dst) >= static_cast<unsigned>(p.rows)) return -1;
    const int e = p.ids[dst];
    return static_cast<unsigned>(e) < static_cast<unsigned>(count) ? (map ? map[e] : e) : -1;
}

template<class W>
struct alignas(2 * sizeof(W)) WeightPair { W x, y; };

template<class W, class ActT>
__global__ void moe_a(RoutedRows p, const int32_t* map, int count, const W* a, const ActT* x,
                      int width, int rank, bool down, float* tmp) {
    __shared__ float sums[4];
    const int tid = threadIdx.x;
    const int begin = p.start ? p.start[0] : 0;
    const int end = p.start ? p.start[*p.groups] : p.rows;
    for (int i = begin + blockIdx.y; i < end; i += gridDim.y) {
        const int e = moe_slice(p, i, count, map);
        if (e < 0) continue;
        const int t = down ? i : (p.tok ? p.tok[i] : i / p.top_k);
        const ActT* v = x + static_cast<std::size_t>(t) * width;
        const W* w = a + (static_cast<std::size_t>(e) * rank + blockIdx.x) * width;
        float sum = 0;
        if ((width & 1) == 0 &&
            !(reinterpret_cast<uintptr_t>(v) & (2 * sizeof(ActT) - 1)) &&
            !(reinterpret_cast<uintptr_t>(w) & (2 * sizeof(W) - 1))) {
            for (int j = tid; j < width / 2; j += 128) {
                const auto vx = reinterpret_cast<const WeightPair<ActT>*>(v)[j];
                const auto aw = reinterpret_cast<const WeightPair<W>*>(w)[j];
                sum = fmaf(to_f32(vx.x), to_f32(aw.x), sum);
                sum = fmaf(to_f32(vx.y), to_f32(aw.y), sum);
            }
        } else {
            for (int j = tid; j < width; j += 128) sum = fmaf(to_f32(v[j]), to_f32(w[j]), sum);
        }
        for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (!(tid & 31)) sums[tid >> 5] = sum;
        __syncthreads();
        if (!tid) tmp[static_cast<std::size_t>(i) * rank + blockIdx.x] = (sums[0] + sums[1]) + (sums[2] + sums[3]);
        __syncthreads();
    }
}

template<class W, class OutT>
__global__ void moe_b(RoutedRows p, const int32_t* map, int count, const W* b, OutT* y,
                      int width, int rank, bool down, const float* tmp, float scale) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= width) return;
    const int begin = p.start ? p.start[0] : 0;
    const int end = p.start ? p.start[*p.groups] : p.rows;
    for (int i = begin + blockIdx.y; i < end; i += gridDim.y) {
        const int e = moe_slice(p, i, count, map);
        if (e < 0) continue;
        const W* w = b + static_cast<std::size_t>(e) * rank * width + o;
        float sum = 0;
        for (int k = 0; k < rank; ++k) {
            sum = fmaf(to_f32(w[static_cast<std::size_t>(k) * width]),
                       tmp[static_cast<std::size_t>(i) * rank + k], sum);
        }
        const int dst = down && p.dst ? p.dst[i] : i;
        OutT* out = y + static_cast<std::size_t>(dst) * width + o;
        store_from_f32(out, fmaf(scale, sum, to_f32(*out)));
    }
}

struct ActivationBlock {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(ActivationBlock) == 36);

__global__ void routed_swiglu(const float* gate, const float* up, float* act, ActivationBlock* hq,
                              const int32_t* start, const int32_t* groups, int ff) {
    using namespace strata::kernels;
    const int64_t end = routed_offset(start[*groups], ff);
    for (int64_t i = routed_offset(start[0], ff) + int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < end; i += int64_t(blockDim.x) * gridDim.x) {
        const float g = gate[i];
        const float h = __fmul_rn(g / (1.0f + __expf(-g)), up[i]);
        act[i] = h;
        float amax = fabsf(h), sum = h;
        for (int d = 16; d; d >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
            sum += __shfl_xor_sync(0xffffffffu, sum, d);
        }
        const float scale = q8_1_finite(amax / 127.0f);
        hq[i / 32].qs[i % 32] = q8_1_quant(h, scale, amax);
        if (!(i & 31)) hq[i / 32].ds = q8_1_ds(scale, sum);
    }
}

__global__ void sort_ids(const int32_t* ids, const int32_t* slot, int rows, int32_t* sorted, int32_t* identity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) {
        sorted[slot[i]] = ids[i];
        identity[i] = i;
    }
}

__global__ void set_batch(PromptExpertBatch* dst, PromptExpertBatch src) {
    const int i = threadIdx.x;
    if (i < src.count) dst->ptr[i] = src.ptr[i];
    if (i <= src.count) dst->bounds[i] = src.bounds[i];
    if (!i) dst->count = src.count;
}

// Step 1: tmp[t * rank + k] = sum_{i = 0}^{n_in - 1} float(x[t * x_ld + i]) * float(a[k * n_in + i])
// Grid: (rank, chunk_tok), Block: 128 (4 warps). Zero local arrays, zero stack frame.
template <typename ActT, typename WeightT>
__global__ void lora_project_a_kernel(const ActT* __restrict__ x,
                                      int64_t x_ld,
                                      const WeightT* __restrict__ a,
                                      float* __restrict__ tmp,
                                      int n_in,
                                      int rank) {
    __shared__ float warp_sums[4];
    const int k = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const ActT* x_row = x + static_cast<std::size_t>(t) * static_cast<std::size_t>(x_ld);
    const WeightT* a_row = a + static_cast<std::size_t>(k) * static_cast<std::size_t>(n_in);

    float sum = 0.0f;
    for (int i = tid; i < n_in; i += 128) {
        sum = fmaf(to_f32(x_row[i]), to_f32(a_row[i]), sum);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if ((tid & 31) == 0) {
        warp_sums[tid >> 5] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        tmp[static_cast<std::size_t>(t) * static_cast<std::size_t>(rank) + static_cast<std::size_t>(k)] =
            (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
    }
}

// Step 2: y[t * y_ld + o] += scale * sum_{k = 0}^{rank - 1} float(b[o * rank + k]) * tmp[t * rank + k]
// Grid: ((n_out + 127) / 128, chunk_tok), Block: 128. Stages token t's rank vector in 1 KiB shared memory.
template <typename WeightT, typename OutT>
__global__ void lora_project_b_add_kernel(const float* __restrict__ tmp,
                                          const WeightT* __restrict__ b,
                                          OutT* __restrict__ y,
                                          int64_t y_ld,
                                          int n_out,
                                          int rank,
                                          float scale) {
    __shared__ float s_tmp[core::kMaxLoraRank];
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const float* tmp_row = tmp + static_cast<std::size_t>(t) * static_cast<std::size_t>(rank);
    for (int k = tid; k < rank; k += 128) {
        s_tmp[k] = tmp_row[k];
    }
    __syncthreads();

    const int o = static_cast<int>(blockIdx.x) * 128 + tid;
    if (o < n_out) {
        const WeightT* b_row = b + static_cast<std::size_t>(o) * static_cast<std::size_t>(rank);
        float sum = 0.0f;
        for (int k = 0; k < rank; ++k) {
            sum = fmaf(to_f32(b_row[k]), s_tmp[k], sum);
        }
        OutT* dst = y + static_cast<std::size_t>(t) * static_cast<std::size_t>(y_ld) + static_cast<std::size_t>(o);
        store_from_f32(dst, fmaf(scale, sum, to_f32(*dst)));
    }
}

__global__ void lora_gdn_ab_epilogue_kernel(const float* __restrict__ alpha,
                                            const float* __restrict__ beta,
                                            const float* __restrict__ dt,
                                            const float* __restrict__ ssm_a,
                                            float* __restrict__ gate_out,
                                            float* __restrict__ beta_out,
                                            int hv,
                                            int64_t total) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                        static_cast<int64_t>(threadIdx.x);
    if (idx >= total) return;
    const int h = static_cast<int>(idx % static_cast<int64_t>(hv));
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + __expf(-b));
}

template <typename ActT>
void launch_project_a(const ActT* x,
                      int64_t x_ld,
                      const void* a_ptr,
                      core::LoraDType a_type,
                      float* tmp,
                      int n_in,
                      int rank,
                      int nt,
                      cudaStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned>(rank), static_cast<unsigned>(nt));
    switch (a_type) {
        case core::LoraDType::F32:
            lora_project_a_kernel<<<grid, 128, 0, stream>>>(
                x, x_ld, static_cast<const float*>(a_ptr), tmp, n_in, rank);
            break;
        case core::LoraDType::F16:
            lora_project_a_kernel<<<grid, 128, 0, stream>>>(
                x, x_ld, static_cast<const __half*>(a_ptr), tmp, n_in, rank);
            break;
        case core::LoraDType::BF16:
            lora_project_a_kernel<<<grid, 128, 0, stream>>>(
                x, x_ld, static_cast<const __nv_bfloat16*>(a_ptr), tmp, n_in, rank);
            break;
    }
}

template <typename OutT>
void launch_project_b_add(const float* tmp,
                          const void* b_ptr,
                          core::LoraDType b_type,
                          OutT* y,
                          int64_t y_ld,
                          int n_out,
                          int rank,
                          float scale,
                          int nt,
                          cudaStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned>((static_cast<uint64_t>(n_out) + 127ULL) / 128ULL),
                    static_cast<unsigned>(nt));
    switch (b_type) {
        case core::LoraDType::F32:
            lora_project_b_add_kernel<<<grid, 128, 0, stream>>>(
                tmp, static_cast<const float*>(b_ptr), y, y_ld, n_out, rank, scale);
            break;
        case core::LoraDType::F16:
            lora_project_b_add_kernel<<<grid, 128, 0, stream>>>(
                tmp, static_cast<const __half*>(b_ptr), y, y_ld, n_out, rank, scale);
            break;
        case core::LoraDType::BF16:
            lora_project_b_add_kernel<<<grid, 128, 0, stream>>>(
                tmp, static_cast<const __nv_bfloat16*>(b_ptr), y, y_ld, n_out, rank, scale);
            break;
    }
}

std::size_t align16(std::size_t n) noexcept {
    return (n + 15u) & ~std::size_t{15u};
}

} // namespace

LoraBankGPU::~LoraBankGPU() {
    clear();
}

void LoraBankGPU::clear() noexcept {
    if (num_devices_ > 0) {
        int prev_dev = -1;
        const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        for (int dev = 0; dev < kLoraMaxDevices; ++dev) {
            DeviceImage& img = devices_[static_cast<std::size_t>(dev)];
            if (!img.ready && img.slab == nullptr && img.tmp[0] == nullptr && img.tmp[1] == nullptr) {
                continue;
            }
            (void)cudaSetDevice(dev);
            if (img.slab != nullptr) (void)cudaFree(img.slab);
            if (img.tmp[0] != nullptr) (void)cudaFree(img.tmp[0]);
            if (img.tmp[1] != nullptr) (void)cudaFree(img.tmp[1]);
            if (img.moe != nullptr) (void)cudaFree(img.moe);
            img = DeviceImage{};
        }
        if (had_prev && prev_dev >= 0) {
            (void)cudaSetDevice(prev_dev);
        }
    }

    moe_rows_ = moe_width_ = moe_ff_ = 0;
    moe_bytes_ = prompt_offset_ = 0;
    active_ = false;
    any_gdn_ab_ = false;
    any_moe_exps_ = false;
    model_layers_ = 0;
    max_rank_ = 0;
    active_adapters_ = 0;
    active_pairs_ = 0;
    digest_ = 0;
    head_mask_ = 0;
    adapter_names_.clear();
    default_scales_.clear();
    active_scales_.clear();
    adapter_digests_.clear();
    adapter_staged_.clear();
    layer_masks_.clear();
    slot_ranges_.clear();
    entries_.clear();
    std::vector<uint8_t>().swap(host_slab_);
    primary_device_ = -1;
    num_devices_ = 0;
}

std::string LoraBankGPU::info_lora_adapters() const {
    std::string out;
    for (std::size_t i = 0; i < adapter_names_.size(); ++i) {
        if (i > 0u) out.push_back(',');
        out += core::lora_url_encode_token(adapter_names_[i]);
        out.push_back(':');
        char buf[64];
        const float sc = (i < default_scales_.size()) ? default_scales_[i] : 1.0f;
        std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(sc));
        out += buf;
    }
    return out;
}

void LoraBankGPU::rebuild_active_state() noexcept {
    active_ = false;
    any_gdn_ab_ = false;
    any_moe_exps_ = false;
    active_adapters_ = 0;
    active_pairs_ = 0;
    digest_ = 0;
    head_mask_ = 0;
    std::fill(layer_masks_.begin(), layer_masks_.end(), 0ULL);

    std::vector<uint8_t> ad_has_active(adapter_names_.size(), 0u);
    for (PairEntry& entry : entries_) {
        const std::size_t ai = static_cast<std::size_t>(entry.adapter_index);
        const float user_scale = (ai < active_scales_.size()) ? active_scales_[ai] : 0.0f;
        entry.scale = entry.base_scale * user_scale;
        if (entry.scale == 0.0f) continue;

        ++active_pairs_;
        if (ai < ad_has_active.size()) ad_has_active[ai] = 1u;
        const uint64_t bit = uint64_t{1} << static_cast<uint32_t>(entry.target);
        if (entry.layer < 0) {
            head_mask_ |= bit;
        } else if (static_cast<std::size_t>(entry.layer) < layer_masks_.size()) {
            layer_masks_[static_cast<std::size_t>(entry.layer)] |= bit;
            if (entry.target == core::LoraTarget::GdnSsmAlpha ||
                entry.target == core::LoraTarget::GdnSsmBeta) {
                any_gdn_ab_ = true;
            }
            if (core::is_lora_expert(entry.target)) {
                any_moe_exps_ = true;
            }
        }
    }

    uint64_t combined_digest = 14695981039346656037ULL;
    for (std::size_t ai = 0; ai < adapter_names_.size(); ++ai) {
        if (!ad_has_active[ai]) continue;
        ++active_adapters_;
        uint32_t scale_bits = 0;
        const float sc = active_scales_[ai];
        std::memcpy(&scale_bits, &sc, sizeof(scale_bits));
        const uint64_t ad_mix = adapter_digests_[ai] ^ (static_cast<uint64_t>(scale_bits) * 0x9e3779b97f4a7c15ULL);
        combined_digest ^= ad_mix + 0x9e3779b97f4a7c15ULL + (combined_digest << 6) + (combined_digest >> 2);
    }

    if (active_pairs_ > 0u) {
        active_ = true;
        digest_ = combined_digest;
    }
}

bool LoraBankGPU::validate_adapter_scales(const std::vector<float>& scales, std::string& err) const {
    if (scales.size() != adapter_names_.size()) {
        err = "LoraBankGPU::set_adapter_scales: scale count mismatch";
        return false;
    }
    for (std::size_t i = 0; i < scales.size(); ++i) {
        if (!std::isfinite(scales[i])) {
            err = "LoraBankGPU::set_adapter_scales: non-finite scale";
            return false;
        }
    }
    for (const PairEntry& entry : entries_) {
        const std::size_t ai = static_cast<std::size_t>(entry.adapter_index);
        if (ai < scales.size() && !std::isfinite(entry.base_scale * scales[ai])) {
            err = "LoraBankGPU::set_adapter_scales: non-finite effective scale";
            return false;
        }
    }
    return true;
}

bool LoraBankGPU::set_adapter_scales(const std::vector<float>& scales, std::string& err) {
    if (!validate_adapter_scales(scales, err)) return false;
    active_scales_ = scales;
    rebuild_active_state();
    return true;
}

bool LoraBankGPU::init(const std::vector<core::LoraAdapterData>& adapters,
                       int32_t model_layers,
                       std::string& err,
                       int prompt_top_k,
                       bool keep_zero_scale_adapters) {
    clear();
    if (model_layers <= 0) {
        err = "LoraBankGPU::init: invalid model_layers";
        return false;
    }
    model_layers_ = model_layers;
    layer_masks_.assign(static_cast<std::size_t>(model_layers), 0ULL);
    const std::size_t total_slots = static_cast<std::size_t>(model_layers + 1) * core::kLoraTargetCount;
    slot_ranges_.assign(total_slots, SlotRange{0u, 0u});

    if (adapters.empty()) {
        return true;
    }

    adapter_names_.reserve(adapters.size());
    default_scales_.reserve(adapters.size());
    active_scales_.reserve(adapters.size());
    adapter_digests_.reserve(adapters.size());
    adapter_staged_.assign(adapters.size(), 0u);

    struct StagedPair {
        int32_t adapter_index = 0;
        const core::LoraPairData* pair = nullptr;
        float base_scale = 0.0f;
        float eff_scale = 0.0f;
        std::vector<int32_t> slices;
    };
    std::vector<std::vector<StagedPair>> per_slot(total_slots);
    std::size_t slab_bytes = 0;

    for (std::size_t ai = 0; ai < adapters.size(); ++ai) {
        const core::LoraAdapterData& adapter = adapters[ai];
        if (!std::isfinite(adapter.user_scale) || !std::isfinite(adapter.alpha)) {
            err = adapter.path + ": non-finite LoRA adapter scalar";
            clear();
            return false;
        }
        adapter_names_.push_back(core::lora_canonical_adapter_name(adapter.path));
        default_scales_.push_back(adapter.user_scale);
        active_scales_.push_back(adapter.user_scale);
        adapter_digests_.push_back(adapter.digest);

        if (!keep_zero_scale_adapters && adapter.user_scale == 0.0f) continue;
        for (const core::LoraPairData& pair : adapter.pairs) {
            const uint32_t target_u = static_cast<uint32_t>(pair.target);
            if (pair.layer < -1 || pair.layer >= model_layers || target_u >= core::kLoraTargetCount) {
                err = adapter.path + ": LoRA pair '" + pair.base_name + "' layer or target out of bounds";
                clear();
                return false;
            }
            if (pair.layer < 0 &&
                pair.target != core::LoraTarget::LmHead &&
                pair.target != core::LoraTarget::OutputHcFn) {
                err = adapter.path + ": non-head LoRA target on layer -1 ('" + pair.base_name + "')";
                clear();
                return false;
            }
            constexpr int32_t kMaxLoraDim = 1 << 24;
            if (pair.n_in <= 0 || pair.n_in > kMaxLoraDim ||
                pair.n_out <= 0 || pair.n_out > kMaxLoraDim ||
                pair.rank <= 0 || pair.rank > core::kMaxLoraRank) {
                err = adapter.path + ": invalid dimensions or rank on LoRA pair '" + pair.base_name + "'";
                clear();
                return false;
            }
            const std::size_t a_elem = core::lora_dtype_bytes(pair.a_type);
            const std::size_t b_elem = core::lora_dtype_bytes(pair.b_type);
            const uint64_t want_a_bytes =
                static_cast<uint64_t>(pair.n_in) * static_cast<uint64_t>(pair.rank) * static_cast<uint64_t>(a_elem);
            const uint64_t want_b_bytes =
                static_cast<uint64_t>(pair.n_out) * static_cast<uint64_t>(pair.rank) * static_cast<uint64_t>(b_elem);
            const auto count = static_cast<uint64_t>((std::max)(1, pair.n_experts));
            if (pair.n_experts < 0 || (pair.n_experts > 0) != core::is_lora_expert(pair.target) ||
                a_elem == 0u || b_elem == 0u ||
                want_a_bytes > pair.a_bytes.size() / count || want_b_bytes > pair.b_bytes.size() / count ||
                static_cast<uint64_t>(pair.a_bytes.size()) != count * want_a_bytes ||
                static_cast<uint64_t>(pair.b_bytes.size()) != count * want_b_bytes) {
                err = adapter.path + ": payload byte size mismatch on LoRA pair '" + pair.base_name + "'";
                clear();
                return false;
            }
            const float base_scale = adapter.pair_base_scale(pair);
            const float eff_scale = base_scale * adapter.user_scale;
            if (!std::isfinite(base_scale) || !std::isfinite(eff_scale)) {
                err = adapter.path + ": non-finite effective LoRA scale on '" + pair.base_name + "'";
                clear();
                return false;
            }
            if (base_scale == 0.0f) continue;
            if (!keep_zero_scale_adapters && eff_scale == 0.0f) continue;
            // Filter out pairs where A or B is identically zero before populating layer/head masks,
            // so a zero-delta adapter never alters fused kernel selection or floating-point reduction order.
            auto slices = core::lora_active_slices(pair);
            if (slices.empty()) continue;
            if (pair.n_experts) {
                const bool down = pair.target == core::LoraTarget::MoeDownExps;
                moe_width_ = (std::max)(moe_width_, down ? pair.n_out : pair.n_in);
                moe_ff_ = (std::max)(moe_ff_, down ? pair.n_in : pair.n_out);
                if (prompt_top_k < 0 || prompt_top_k > 64) {
                    err = "invalid LoRA prompt top-k";
                    clear();
                    return false;
                }
                moe_rows_ = (prompt_top_k > 0) ? (kMoePromptChunk * prompt_top_k) : 256;
            }
            slab_bytes += align16(want_a_bytes * slices.size()) + align16(want_b_bytes * slices.size());
            if (slices.size() < count) slab_bytes += align16(count * sizeof(int32_t));
            per_slot[slot_index(pair.layer, pair.target)].push_back(
                {static_cast<int32_t>(ai), &pair, base_scale, eff_scale, std::move(slices)});
            max_rank_ = (std::max)(max_rank_, pair.rank);
            adapter_staged_[ai] = 1u;
        }
    }

    if (max_rank_ <= 0 || slab_bytes == 0u) {
        // Every adapter had scale == 0 (or zero weights): pure no-op with zero VRAM overhead.
        return true;
    }

    host_slab_.assign(slab_bytes, 0u);
    std::size_t cursor = 0;
    for (std::size_t sidx = 0; sidx < total_slots; ++sidx) {
        const auto& bucket = per_slot[sidx];
        if (bucket.empty()) continue;
        slot_ranges_[sidx].begin = static_cast<uint32_t>(entries_.size());
        slot_ranges_[sidx].count = static_cast<uint32_t>(bucket.size());
        for (const StagedPair& sp : bucket) {
            const core::LoraPairData& p = *sp.pair;
            cursor = align16(cursor);
            const std::size_t a_off = cursor;
            const auto count = static_cast<std::size_t>((std::max)(1, p.n_experts));
            const auto sa = p.a_bytes.size() / count, sb = p.b_bytes.size() / count;
            const auto b_off = align16(a_off + sa * sp.slices.size());
            cursor = align16(b_off + sb * sp.slices.size());
            PairEntry entry;
            entry.layer = p.layer;
            entry.target = p.target;
            entry.adapter_index = sp.adapter_index;
            entry.n_experts = p.n_experts;
            if (sp.slices.size() < count) {
                entry.map_offset = cursor;
                std::vector<int32_t> index(count, -1);
                for (std::size_t j = 0; j < sp.slices.size(); ++j) index[sp.slices[j]] = static_cast<int32_t>(j);
                std::memcpy(host_slab_.data() + cursor, index.data(), count * sizeof(int32_t));
                cursor += align16(count * sizeof(int32_t));
            }
            for (std::size_t j = 0; j < sp.slices.size(); ++j) {
                const auto e = sp.slices[j];
                std::memcpy(host_slab_.data() + a_off + sa * j, p.a_bytes.data() + sa * e, sa);
                auto* b = host_slab_.data() + b_off + sb * j;
                const auto* src = p.b_bytes.data() + sb * e;
                if (!p.n_experts) {
                    std::memcpy(b, src, sb);
                } else {
                    // Transpose B once for coalesced reads across adjacent outputs.
                    const auto bytes = core::lora_dtype_bytes(p.b_type);
                    for (int o = 0; o < p.n_out; ++o)
                        for (int k = 0; k < p.rank; ++k) {
                            auto* dst = b + (static_cast<std::size_t>(k) * p.n_out + o) * bytes;
                            const auto* v = src + (static_cast<std::size_t>(o) * p.rank + k) * bytes;
                            if (bytes == 2) std::memcpy(dst, v, 2);
                            else std::memcpy(dst, v, 4);
                        }
                }
            }
            entry.n_in = p.n_in;
            entry.n_out = p.n_out;
            entry.rank = p.rank;
            entry.a_type = p.a_type;
            entry.b_type = p.b_type;
            entry.base_scale = sp.base_scale;
            entry.scale = sp.eff_scale;
            entry.a_offset = a_off;
            entry.b_offset = b_off;
            entries_.push_back(entry);
        }
    }

    if (moe_rows_) {
        moe_bytes_ = align16(static_cast<std::size_t>(moe_rows_) * max_rank_ * sizeof(float));
        if (prompt_top_k) {
            prompt_offset_ = moe_bytes_;
            // Group record, two row maps, Q8 input, three float projections and Q8 activation.
            moe_bytes_ += align16(sizeof(PromptExpertBatch)) + 2ull * moe_rows_ * sizeof(int32_t) +
                kMoePromptChunk * (moe_width_ / 32ull) * 36 +
                moe_rows_ * (3ull * moe_ff_ * sizeof(float) + (moe_ff_ / 32ull) * 36);
        }
    }
    rebuild_active_state();
    if (!replicate_to_current_device(err)) {
        clear();
        return false;
    }
    return true;
}

bool LoraBankGPU::replicate_to_current_device(std::string& err) {
    if (host_slab_.empty()) return true;
    int dev = -1;
    cudaError_t ce = cudaGetDevice(&dev);
    if (ce != cudaSuccess || dev < 0 || dev >= kLoraMaxDevices) {
        err = std::string("LoraBankGPU: invalid CUDA device: ") + cudaGetErrorString(ce);
        return false;
    }
    DeviceImage& img = devices_[static_cast<std::size_t>(dev)];
    if (img.ready) return true;

    const std::size_t tmp_bytes =
        static_cast<std::size_t>(kLoraChunkTok) * static_cast<std::size_t>(max_rank_) * sizeof(float);

    ce = cudaMalloc(reinterpret_cast<void**>(&img.slab), host_slab_.size());
    if (ce != cudaSuccess) {
        err = std::string("LoraBankGPU: cudaMalloc slab failed: ") + cudaGetErrorString(ce);
        img.slab = nullptr;
        return false;
    }
    ce = cudaMemcpy(img.slab, host_slab_.data(), host_slab_.size(), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        (void)cudaFree(img.slab);
        img.slab = nullptr;
        err = std::string("LoraBankGPU: cudaMemcpy slab failed: ") + cudaGetErrorString(ce);
        return false;
    }
    for (int lane = 0; lane < 2; ++lane) {
        ce = cudaMalloc(reinterpret_cast<void**>(&img.tmp[lane]), tmp_bytes);
        if (ce != cudaSuccess) {
            if (lane == 1 && img.tmp[0] != nullptr) (void)cudaFree(img.tmp[0]);
            (void)cudaFree(img.slab);
            img = DeviceImage{};
            err = std::string("LoraBankGPU: cudaMalloc scratch failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }

    if (moe_bytes_ && (ce = cudaMalloc(reinterpret_cast<void**>(&img.moe), moe_bytes_)) != cudaSuccess) {
        (void)cudaFree(img.tmp[0]);
        (void)cudaFree(img.tmp[1]);
        (void)cudaFree(img.slab);
        img = DeviceImage{};
        err = std::string("LoraBankGPU: cudaMalloc routed scratch failed: ") + cudaGetErrorString(ce);
        return false;
    }
    img.ready = true;
    if (num_devices_ == 0) primary_device_ = dev;
    ++num_devices_;
    return true;
}

cudaError_t routed_activation(const float* gate, const float* up, float* act, void* hq,
                              const int32_t* start, const int32_t* groups, int rows, int ff,
                              cudaStream_t stream) noexcept {
    const int blocks = routed_blocks(rows, ff);
    routed_swiglu<<<blocks, 256, 0, stream>>>(gate, up, act,
        static_cast<ActivationBlock*>(hq), start, groups, ff);
    return cudaGetLastError();
}

cudaError_t LoraBankGPU::apply_moe_typed(int layer,
                                         core::LoraTarget target,
                                         RoutedRows rows,
                                         const void* x,
                                         core::LoraDType x_type,
                                         int n_in,
                                         void* y,
                                         core::LoraDType y_type,
                                         int n_out,
                                         cudaStream_t stream) const noexcept {
    if (!core::is_lora_expert(target)) return cudaErrorInvalidValue;
    if (!has(layer, target) || !rows.rows) return cudaSuccess;
    if (!x || !y || !rows.ids || rows.rows < 0 || rows.rows > moe_rows_ || rows.top_k <= 0 ||
        (rows.start == nullptr) != (rows.groups == nullptr)) return cudaErrorInvalidValue;
    int dev = -1;
    if (const auto ce = cudaGetDevice(&dev); ce != cudaSuccess) return ce;
    if (dev < 0 || dev >= kLoraMaxDevices || !devices_[dev].ready) return cudaErrorInvalidDevice;
    const auto& img = devices_[dev];
    auto* tmp = reinterpret_cast<float*>(img.moe);
    const auto range = slot_ranges_[slot_index(layer, target)];
    const bool down = target == core::LoraTarget::MoeDownExps;
    for (uint32_t idx = 0; idx < range.count; ++idx) {
        const auto& pe = entries_[range.begin + idx];
        if (pe.scale == 0.0f) continue;
        if (pe.n_in != n_in || pe.n_out != n_out) return cudaErrorInvalidValue;
        const auto* map = pe.map_offset ? reinterpret_cast<const int32_t*>(img.slab + pe.map_offset) : nullptr;
        const unsigned ny = (std::min)(rows.rows, 256);
        const auto launch_a = [&](auto weight, auto act) {
            using W = decltype(weight);
            using A = decltype(act);
            moe_a<W, A><<<dim3(pe.rank, ny), 128, 0, stream>>>(rows, map, pe.n_experts,
                reinterpret_cast<const W*>(img.slab + pe.a_offset),
                reinterpret_cast<const A*>(x), n_in, pe.rank, down, tmp);
        };
        const auto launch_b = [&](auto weight, auto out) {
            using W = decltype(weight);
            using O = decltype(out);
            moe_b<W, O><<<dim3((n_out + 63) / 64, ny), 64, 0, stream>>>(rows, map, pe.n_experts,
                reinterpret_cast<const W*>(img.slab + pe.b_offset),
                reinterpret_cast<O*>(y), n_out, pe.rank, down, tmp, pe.scale);
        };
        if (x_type == core::LoraDType::F32) {
            switch (pe.a_type) {
                case core::LoraDType::F32: launch_a(float{}, float{}); break;
                case core::LoraDType::F16: launch_a(__half{}, float{}); break;
                case core::LoraDType::BF16: launch_a(__nv_bfloat16{}, float{}); break;
            }
        } else if (x_type == core::LoraDType::BF16) {
            switch (pe.a_type) {
                case core::LoraDType::F32: launch_a(float{}, __nv_bfloat16{}); break;
                case core::LoraDType::F16: launch_a(__half{}, __nv_bfloat16{}); break;
                case core::LoraDType::BF16: launch_a(__nv_bfloat16{}, __nv_bfloat16{}); break;
            }
        } else {
            return cudaErrorInvalidValue;
        }
        if (const auto ce = cudaGetLastError(); ce != cudaSuccess) return ce;
        if (y_type == core::LoraDType::F32) {
            switch (pe.b_type) {
                case core::LoraDType::F32: launch_b(float{}, float{}); break;
                case core::LoraDType::F16: launch_b(__half{}, float{}); break;
                case core::LoraDType::BF16: launch_b(__nv_bfloat16{}, float{}); break;
            }
        } else if (y_type == core::LoraDType::BF16) {
            switch (pe.b_type) {
                case core::LoraDType::F32: launch_b(float{}, __nv_bfloat16{}); break;
                case core::LoraDType::F16: launch_b(__half{}, __nv_bfloat16{}); break;
                case core::LoraDType::BF16: launch_b(__nv_bfloat16{}, __nv_bfloat16{}); break;
            }
        } else {
            return cudaErrorInvalidValue;
        }
        if (const auto ce = cudaGetLastError(); ce != cudaSuccess) return ce;
    }
    return cudaSuccess;
}

cudaError_t LoraBankGPU::apply_moe(int layer, core::LoraTarget target, RoutedRows rows,
                                   const float* x, int n_in, float* y, int n_out, cudaStream_t stream) const noexcept {
    return apply_moe_typed(layer, target, rows, x, core::LoraDType::F32, n_in, y, core::LoraDType::F32, n_out, stream);
}

cudaError_t LoraBankGPU::apply_moe_bf16_to_bf16(int layer, core::LoraTarget target, RoutedRows rows,
                                                const void* x_bf16, int n_in, void* y_bf16, int n_out,
                                                cudaStream_t stream) const noexcept {
    return apply_moe_typed(layer, target, rows, x_bf16, core::LoraDType::BF16, n_in,
                           y_bf16, core::LoraDType::BF16, n_out, stream);
}

cudaError_t LoraBankGPU::apply_moe_bf16_to_f32(int layer, core::LoraTarget target, RoutedRows rows,
                                               const void* x_bf16, int n_in, float* y_f32, int n_out,
                                               cudaStream_t stream) const noexcept {
    return apply_moe_typed(layer, target, rows, x_bf16, core::LoraDType::BF16, n_in,
                           y_f32, core::LoraDType::F32, n_out, stream);
}

cudaError_t LoraBankGPU::prepare_prompt(PromptExpertScratch& out, const int32_t* ids, const int32_t* slot,
                                        int rows, int width, int ff, cudaStream_t stream) const noexcept {
    if (!prompt_offset_ || rows <= 0 || rows > moe_rows_ || width != moe_width_ || ff != moe_ff_ ||
        width % 32 || ff % 32 || !ids || !slot) return cudaErrorInvalidValue;
    int dev = -1;
    if (const auto ce = cudaGetDevice(&dev); ce != cudaSuccess) return ce;
    if (dev < 0 || dev >= kLoraMaxDevices || !devices_[dev].ready) return cudaErrorInvalidDevice;
    auto* base = devices_[dev].moe + prompt_offset_;
    out.plan = reinterpret_cast<PromptExpertBatch*>(base);
    out.sorted_ids = reinterpret_cast<int32_t*>(base + align16(sizeof(PromptExpertBatch)));
    out.identity = out.sorted_ids + moe_rows_;
    out.xq = out.identity + moe_rows_;
    out.projections = static_cast<uint8_t*>(out.xq) + kMoePromptChunk * (width / 32ull) * 36;
    sort_ids<<<(rows + 255) / 256, 256, 0, stream>>>(ids, slot, rows, out.sorted_ids, out.identity);
    return cudaGetLastError();
}

cudaError_t LoraBankGPU::upload_batch(PromptExpertBatch* plan, const PromptExpertBatch& batch,
                                      cudaStream_t stream) noexcept {
    if (!plan || batch.count < 1 || batch.count > PromptExpertBatch::capacity) return cudaErrorInvalidValue;
    set_batch<<<1, 256, 0, stream>>>(plan, batch);
    return cudaGetLastError();
}

cudaError_t LoraBankGPU::apply_typed(int32_t layer,
                                     core::LoraTarget target,
                                     const void* x,
                                     core::LoraDType x_type,
                                     int64_t x_ld,
                                     void* y,
                                     core::LoraDType y_type,
                                     int64_t y_ld,
                                     int n_tok,
                                     cudaStream_t stream,
                                     LoraStreamLane lane) const noexcept {
    if (core::is_lora_expert(target)) return cudaErrorInvalidValue;
    if (!has(layer, target) || n_tok <= 0) return cudaSuccess;
    if (x == nullptr || y == nullptr || x_ld <= 0 || y_ld <= 0) return cudaErrorInvalidValue;
    if (const cudaError_t prior = cudaGetLastError(); prior != cudaSuccess) return prior;

    int dev = -1;
    if (const cudaError_t ce = cudaGetDevice(&dev); ce != cudaSuccess) return ce;
    if (dev < 0 || dev >= kLoraMaxDevices) return cudaErrorInvalidDevice;
    const DeviceImage& img = devices_[static_cast<std::size_t>(dev)];
    if (!img.ready) return cudaErrorInitializationError;

    const int lane_idx = (lane == LoraStreamLane::SharedAux) ? 1 : 0;
    float* tmp = img.tmp[lane_idx];
    const SlotRange range = slot_ranges_[slot_index(layer, target)];
    const std::size_t x_elem_bytes = core::lora_dtype_bytes(x_type);
    const std::size_t y_elem_bytes = core::lora_dtype_bytes(y_type);
    if (x_elem_bytes == 0u || y_elem_bytes == 0u) return cudaErrorInvalidValue;

    const uint64_t n_tok_u64 = static_cast<uint64_t>(n_tok);
    const uint64_t x_ld_u64 = static_cast<uint64_t>(x_ld);
    const uint64_t y_ld_u64 = static_cast<uint64_t>(y_ld);
    if (x_ld_u64 > (std::numeric_limits<std::size_t>::max)() / x_elem_bytes ||
        n_tok_u64 > (std::numeric_limits<std::size_t>::max)() / (x_ld_u64 * x_elem_bytes) ||
        y_ld_u64 > (std::numeric_limits<std::size_t>::max)() / y_elem_bytes ||
        n_tok_u64 > (std::numeric_limits<std::size_t>::max)() / (y_ld_u64 * y_elem_bytes)) {
        return cudaErrorInvalidValue;
    }

    for (uint32_t idx = 0; idx < range.count; ++idx) {
        const PairEntry& pe = entries_[range.begin + idx];
        if (pe.scale == 0.0f) continue;
        if (x_ld < pe.n_in || y_ld < pe.n_out) return cudaErrorInvalidValue;
        const void* a_ptr = img.slab + pe.a_offset;
        const void* b_ptr = img.slab + pe.b_offset;

        for (int64_t t0 = 0; t0 < static_cast<int64_t>(n_tok); t0 += static_cast<int64_t>(kLoraChunkTok)) {
            const int nt = static_cast<int>(
                (std::min)(static_cast<int64_t>(kLoraChunkTok), static_cast<int64_t>(n_tok) - t0));
            const auto* xp_bytes = static_cast<const uint8_t*>(x) +
                                   static_cast<std::size_t>(t0) * static_cast<std::size_t>(x_ld) * x_elem_bytes;
            auto* yp_bytes = static_cast<uint8_t*>(y) +
                             static_cast<std::size_t>(t0) * static_cast<std::size_t>(y_ld) * y_elem_bytes;

            switch (x_type) {
                case core::LoraDType::F32:
                    launch_project_a(reinterpret_cast<const float*>(xp_bytes),
                                     x_ld, a_ptr, pe.a_type, tmp, pe.n_in, pe.rank, nt, stream);
                    break;
                case core::LoraDType::F16:
                    launch_project_a(reinterpret_cast<const __half*>(xp_bytes),
                                     x_ld, a_ptr, pe.a_type, tmp, pe.n_in, pe.rank, nt, stream);
                    break;
                case core::LoraDType::BF16:
                    launch_project_a(reinterpret_cast<const __nv_bfloat16*>(xp_bytes),
                                     x_ld, a_ptr, pe.a_type, tmp, pe.n_in, pe.rank, nt, stream);
                    break;
            }
            if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) return ce;
            switch (y_type) {
                case core::LoraDType::F32:
                    launch_project_b_add(tmp, b_ptr, pe.b_type, reinterpret_cast<float*>(yp_bytes),
                                         y_ld, pe.n_out, pe.rank, pe.scale, nt, stream);
                    break;
                case core::LoraDType::F16:
                    launch_project_b_add(tmp, b_ptr, pe.b_type, reinterpret_cast<__half*>(yp_bytes),
                                         y_ld, pe.n_out, pe.rank, pe.scale, nt, stream);
                    break;
                case core::LoraDType::BF16:
                    launch_project_b_add(tmp, b_ptr, pe.b_type, reinterpret_cast<__nv_bfloat16*>(yp_bytes),
                                         y_ld, pe.n_out, pe.rank, pe.scale, nt, stream);
                    break;
            }
            if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) return ce;
        }
    }
    return cudaSuccess;
}

cudaError_t LoraBankGPU::apply_f32(int32_t layer,
                                   core::LoraTarget target,
                                   const float* x,
                                   int64_t x_ld,
                                   float* y,
                                   int64_t y_ld,
                                   int n_tok,
                                   cudaStream_t stream,
                                   LoraStreamLane lane) const noexcept {
    return apply_typed(layer, target, x, core::LoraDType::F32, x_ld, y, core::LoraDType::F32, y_ld, n_tok, stream, lane);
}

cudaError_t LoraBankGPU::apply_f16(int32_t layer,
                                   core::LoraTarget target,
                                   const void* x_f16,
                                   int64_t x_ld,
                                   float* y,
                                   int64_t y_ld,
                                   int n_tok,
                                   cudaStream_t stream,
                                   LoraStreamLane lane) const noexcept {
    return apply_typed(layer, target, x_f16, core::LoraDType::F16, x_ld, y, core::LoraDType::F32, y_ld, n_tok, stream, lane);
}

cudaError_t LoraBankGPU::apply_bf16(int32_t layer,
                                    core::LoraTarget target,
                                    const void* x_bf16,
                                    int64_t x_ld,
                                    float* y,
                                    int64_t y_ld,
                                    int n_tok,
                                    cudaStream_t stream,
                                    LoraStreamLane lane) const noexcept {
    return apply_typed(layer, target, x_bf16, core::LoraDType::BF16, x_ld, y, core::LoraDType::F32, y_ld, n_tok, stream, lane);
}

cudaError_t LoraBankGPU::apply_f16_to_f16(int32_t layer,
                                          core::LoraTarget target,
                                          const void* x_f16,
                                          int64_t x_ld,
                                          void* y_f16,
                                          int64_t y_ld,
                                          int n_tok,
                                          cudaStream_t stream,
                                          LoraStreamLane lane) const noexcept {
    return apply_typed(layer, target, x_f16, core::LoraDType::F16, x_ld, y_f16, core::LoraDType::F16, y_ld, n_tok, stream, lane);
}

cudaError_t LoraBankGPU::apply_bf16_to_bf16(int32_t layer,
                                            core::LoraTarget target,
                                            const void* x_bf16,
                                            int64_t x_ld,
                                            void* y_bf16,
                                            int64_t y_ld,
                                            int n_tok,
                                            cudaStream_t stream,
                                            LoraStreamLane lane) const noexcept {
    return apply_typed(layer, target, x_bf16, core::LoraDType::BF16, x_ld, y_bf16, core::LoraDType::BF16, y_ld, n_tok, stream, lane);
}

cudaError_t LoraBankGPU::gdn_ab_epilogue(const float* alpha,
                                         const float* beta,
                                         const float* dt,
                                         const float* ssm_a,
                                         float* gate_out,
                                         float* beta_out,
                                         int hv,
                                         int n_tok,
                                         cudaStream_t stream) noexcept {
    if (n_tok <= 0 || hv <= 0) return cudaSuccess;
    if (!alpha || !beta || !dt || !ssm_a || !gate_out || !beta_out) return cudaErrorInvalidValue;
    const int64_t total = static_cast<int64_t>(n_tok) * static_cast<int64_t>(hv);
    const uint64_t blocks = (static_cast<uint64_t>(total) + 127ULL) / 128ULL;
    if (blocks == 0ULL || blocks > 0x7fffffffULL) return cudaErrorInvalidConfiguration;
    lora_gdn_ab_epilogue_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, total);
    return cudaGetLastError();
}

LoraBankGPU& global_lora_bank() noexcept {
    static LoraBankGPU bank;
    return bank;
}

} // namespace tundra::gpu_plugins
