// src/kernels/cuda/kv_q8.cu - see include/strata/kernels/kv_q8.hpp.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_q8: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim % KV_Q8_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "kv_q8: %s: head_dim %lld must be a multiple of %d\n", what, (long long) s.head_dim,
                     KV_Q8_GROUP);
        std::exit(1);
    }
}

// One block = one 64-value group of one KV head of K (blockIdx.z = 0) or V (1); 64 threads, one value each.
// MULTI (S26 STRATA_LFUSE): blockIdx.z = 2 * token + (K / V); token j reads step + j * step_stride and its rows at
// kcur / vcur + j * cur_stride - every token's code is the single launch's
#if defined(__HIPCC__)
// Keep the existing HIP kernel unchanged (including STRATA_KV_FP8); grouped appends are CUDA-only.
template <bool MULTI = false>
__global__ void kv_append_q8_kernel(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                                    uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                    int head_dim, int page_size, KvHostPools host, int step_stride = 0,
                                    int cur_stride = 0 STRATA_KVF8_PARAM(fp8)) {
    if constexpr (MULTI) {
        const int j = blockIdx.z >> 1;
        step += (size_t) j * step_stride; kcur += (size_t) j * cur_stride; vcur += (size_t) j * cur_stride;
    }
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const bool is_v = MULTI ? (blockIdx.z & 1) == 1 : blockIdx.z == 1;
    const int groups = head_dim / KV_Q8_GROUP;
    const float x = (is_v ? vcur : kcur)[h * head_dim + g * KV_Q8_GROUP + t];
    // max |x| over the 64 values: two warps, then combine through shared memory in a fixed order
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / (STRATA_KVF8_IS(fp8) ? kKvFp8Max : 127.0f));
    const float sf = f32_from_f16(sbits);                          // quantize against the STORED scale
    int q = 0;
    if (STRATA_KVF8_IS(fp8)) {   // --kv fp8: E4M3 bytes in the int8 layout (kv_fp8.hpp)
        if (sf > 0.0f) q = (int) (int8_t) kv_fp8_from_f32(x / sf);
    } else if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    // KV streaming: the host copy (identity layout) always, the VRAM page only if the block is resident
    const long long page = (long long) table[pos / page_size];
    if (memory::device_page(page)) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? v_q : k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    if (host.k_q != nullptr && memory::has_backing(page, pos / page_size)) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? host.v_q : host.k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? host.v_scale : host.k_scale)[row * groups + g] = sbits;
    }
}

__global__ void kv_append_q8_group_kernel(KvAppendQ8Groups groups, const int32_t* step, int step_stride,
                                           const float* kcur, const float* vcur, int cur_stride,
                                           int kv_heads, int head_dim, int page_size STRATA_KVF8_PARAM(fp8)) {
    const int row = (int) blockIdx.z >> 1;
    int i = 0;
    while (i < groups.ng && row >= groups.group[i].first + groups.group[i].ntok) ++i;
    if (i == groups.ng || row < groups.group[i].first) return;
    const auto& grp = groups.group[i];
    const long long pos = (long long) __ldg(step + (size_t) row * step_stride + kStepPos);
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int ngroups = head_dim / KV_Q8_GROUP;
    const float x = (is_v ? (vcur + (size_t) row * cur_stride) : (kcur + (size_t) row * cur_stride))[h * head_dim + g * KV_Q8_GROUP + t];
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / (STRATA_KVF8_IS(fp8) ? kKvFp8Max : 127.0f));
    const float sf = f32_from_f16(sbits);
    int q = 0;
    if (STRATA_KVF8_IS(fp8)) {
        if (sf > 0.0f) q = (int) (int8_t) kv_fp8_from_f32(x / sf);
    } else if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const long long page = (long long) grp.page_table[pos / page_size];
    if (memory::device_page(page)) {
        const long long prow = (page * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? grp.v_q : grp.k_q)[prow * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? grp.v_scale : grp.k_scale)[prow * ngroups + g] = sbits;
    }
    if (grp.host.k_q != nullptr && memory::has_backing(page, pos / page_size)) {
        const long long hrow = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? grp.host.v_q : grp.host.k_q)[hrow * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? grp.host.v_scale : grp.host.k_scale)[hrow * ngroups + g] = sbits;
    }
}
#else
// CUDA: choose the codec at launch. In particular, an INT8 graph must not
// run a second scale selection or carry the E4M3 encoder in the inner loop.
template <bool FP8>
__device__ __forceinline__ void kv_append_q8_body(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                                    uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                    int head_dim, int page_size, KvHostPools host, bool is_v) {
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const int groups = head_dim / KV_Q8_GROUP;
    const float x = (is_v ? vcur : kcur)[h * head_dim + g * KV_Q8_GROUP + t];
    // max |x| over the 64 values: two warps, then combine through shared memory in a fixed order
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / (FP8 ? kKvFp8Max : 127.0f));
    const float sf = f32_from_f16(sbits);                          // quantize against the STORED scale
    int q = 0;
    if constexpr (FP8) {
        if (sf > 0.0f) q = (int) (int8_t) kv_fp8_from_f32(x / sf);
    } else if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    // KV streaming: the host copy (identity layout) always, the VRAM page only if the block is resident
    const long long page = (long long) table[pos / page_size];
    if (memory::device_page(page)) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? v_q : k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    if (host.k_q != nullptr && memory::has_backing(page, pos / page_size)) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? host.v_q : host.k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? host.v_scale : host.k_scale)[row * groups + g] = sbits;
    }
}

template <bool MULTI, bool FP8>
__global__ void kv_append_q8_kernel(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                    const int32_t* table, const int32_t* step, const float* kcur, const float* vcur,
                                    int kv_heads, int head_dim, int page_size, KvHostPools host,
                                    int step_stride, int cur_stride) {
    const int j = MULTI ? (int) blockIdx.z >> 1 : 0;
    kv_append_q8_body<FP8>(k_q, v_q, k_scale, v_scale, table, step + (size_t) j * step_stride,
                      kcur + (size_t) j * cur_stride, vcur + (size_t) j * cur_stride,
                      kv_heads, head_dim, page_size, host, (blockIdx.z & 1) != 0);
}

template <bool FP8>
__global__ void kv_append_q8_group_kernel(KvAppendQ8Groups groups, const int32_t* step, int step_stride,
                                           const float* kcur, const float* vcur, int cur_stride,
                                           int kv_heads, int head_dim, int page_size) {
    const int row = (int) blockIdx.z >> 1;
    int i = 0;
    while (i < groups.ng && row >= groups.group[i].first + groups.group[i].ntok) ++i;
    if (i == groups.ng || row < groups.group[i].first) return;
    const auto& g = groups.group[i];
    kv_append_q8_body<FP8>(g.k_q, g.v_q, g.k_scale, g.v_scale, g.page_table,
                      step + (size_t) row * step_stride, kcur + (size_t) row * cur_stride,
                      vcur + (size_t) row * cur_stride, kv_heads, head_dim, page_size, g.host, (blockIdx.z & 1) != 0);
}
#endif  // __HIPCC__

// One thread = 4 consecutive values of one cell and head (as the FP16 gather does with uint2).  This is the gather
// the ready-made engine runs; the experimental build's 8-wide kernel is below it.
template <bool FP8>
__global__ void kv_gather_q8_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                                    const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int per = head_dim / 4;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q4 = rem - h * per;
    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    if (!memory::device_page(page)) {
        reinterpret_cast<ushort4*>(k_scratch)[i] = {};
        reinterpret_cast<ushort4*>(v_scratch)[i] = {};
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
    const int d = q4 * 4;
    const int groups = head_dim / KV_Q8_GROUP;
    const float ks = f32_from_f16(k_scale[row * groups + d / KV_Q8_GROUP]);
    const float vs = f32_from_f16(v_scale[row * groups + d / KV_Q8_GROUP]);
    const char4 kc = reinterpret_cast<const char4*>(k_q + row * head_dim)[q4];
    const char4 vc = reinterpret_cast<const char4*>(v_q + row * head_dim)[q4];
    ushort4 ko, vo;
    if constexpr (FP8) {
        ko.x = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.x) * ks); ko.y = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.y) * ks);
        ko.z = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.z) * ks); ko.w = f16_from_f32(kv_fp8_to_f32((uint8_t) kc.w) * ks);
        vo.x = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.x) * vs); vo.y = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.y) * vs);
        vo.z = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.z) * vs); vo.w = f16_from_f32(kv_fp8_to_f32((uint8_t) vc.w) * vs);
    } else {
        ko.x = f16_from_f32((float) kc.x * ks); ko.y = f16_from_f32((float) kc.y * ks);
        ko.z = f16_from_f32((float) kc.z * ks); ko.w = f16_from_f32((float) kc.w * ks);
        vo.x = f16_from_f32((float) vc.x * vs); vo.y = f16_from_f32((float) vc.y * vs);
        vo.z = f16_from_f32((float) vc.z * vs); vo.w = f16_from_f32((float) vc.w * vs);
    }
    const long long dst = (id * kv_heads + h) * (long long) per + q4;
    reinterpret_cast<ushort4*>(k_scratch)[dst] = ko;
    reinterpret_cast<ushort4*>(v_scratch)[dst] = vo;
}

#if defined(STRATA_EXPERIMENTAL_SM60)
// One thread = 8 consecutive values of one cell and head: an 8-byte `uint2` load of codes and a 16-byte `uint4`
// store of the dequantized fp16.  The 8 values share one 64-value group, so one scale is loaded per thread and
// the arithmetic stays `(float) code * scale -> f16_from_f32`, i.e. bitwise the same as the previous 4-wide
// version (whose char4 loads became these uint2 loads).  `load8_q8` in qsa_decode_attn.cu reads 8 int8 the
// same way; this is the gather's other half.  Only in the experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON):
// the ready-made engine keeps exactly the 4-wide kernel above, so its gather is bit for bit the release engine's.
__device__ __forceinline__ uint32_t q8_pair_to_f16x2(const int8_t* c, float s) {
    return (uint32_t) f16_from_f32((float) c[0] * s) | ((uint32_t) f16_from_f32((float) c[1] * s) << 16);
}

__global__ void kv_gather_q8_wide_kernel(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                                         const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                                         const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                         const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                         uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int per = head_dim / 8;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q8 = rem - h * per;
    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    if (!memory::device_page(page)) {
        reinterpret_cast<uint4*>(k_scratch)[i] = {};
        reinterpret_cast<uint4*>(v_scratch)[i] = {};
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
    const int d = q8 * 8;                    // 8 divides KV_Q8_GROUP, so all 8 values share the group's scale
    const int groups = head_dim / KV_Q8_GROUP;
    const float ks = f32_from_f16(k_scale[row * groups + d / KV_Q8_GROUP]);
    const float vs = f32_from_f16(v_scale[row * groups + d / KV_Q8_GROUP]);
    const uint2 kraw = *reinterpret_cast<const uint2*>(k_q + row * head_dim + d);   // one 8-byte load
    const uint2 vraw = *reinterpret_cast<const uint2*>(v_q + row * head_dim + d);
    const int8_t* kc = reinterpret_cast<const int8_t*>(&kraw);
    const int8_t* vc = reinterpret_cast<const int8_t*>(&vraw);
    uint4 ko, vo;
    ko.x = q8_pair_to_f16x2(kc + 0, ks); ko.y = q8_pair_to_f16x2(kc + 2, ks);
    ko.z = q8_pair_to_f16x2(kc + 4, ks); ko.w = q8_pair_to_f16x2(kc + 6, ks);
    vo.x = q8_pair_to_f16x2(vc + 0, vs); vo.y = q8_pair_to_f16x2(vc + 2, vs);
    vo.z = q8_pair_to_f16x2(vc + 4, vs); vo.w = q8_pair_to_f16x2(vc + 6, vs);
    const long long dst = (id * kv_heads + h) * (long long) per + q8;
    reinterpret_cast<uint4*>(k_scratch)[dst] = ko;
    reinterpret_cast<uint4*>(v_scratch)[dst] = vo;
}

// The current device is below sm_75 (per device: a layer split can mix cards); STRATA_Q8_GATHER_WIDE=0 turns the
// 8-wide gather off (A/B).  The wide kernel is bitwise identical, so this only decides speed.  Mirrors
// qsa_decode_attn.cu's pre75_attn.
bool pre75_q8_gather() {
    static const bool off = [] {
        const char* e = std::getenv("STRATA_Q8_GATHER_WIDE");
        return e != nullptr && e[0] == '0';
    }();
    static int cc[64] = {};
    int dev = 0;
    if (off) return false;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
}
#endif  // STRATA_EXPERIMENTAL_SM60

}  // namespace

void kv_append_q8_step(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       const int32_t* step, const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    validate(s, "kv_append_q8");
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), 2);
#if defined(__HIPCC__)
    kv_append_q8_kernel<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{} STRATA_KVF8_ARG3);
#else
    const auto append = kv_fp8_enabled() ? kv_append_q8_kernel<false, true> : kv_append_q8_kernel<false, false>;
    append<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, 0, 0);
#endif
    check("kv_append_q8 launch");
}

void kv_append_q8_groups(const KvAppendQ8Groups& groups, const int32_t* step, int step_stride,
                         const float* kcur, const float* vcur, int cur_stride, int n_tok,
                         const QsaShapes& s, void* stream) {
    validate(s, "kv_append_q8 (groups)");
    if (n_tok < 1 || groups.ng < 1 || groups.ng > kKvAppendMaxGroups) return;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * n_tok));
#if defined(__HIPCC__)
    kv_append_q8_group_kernel<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        groups, step, step_stride, kcur, vcur, cur_stride, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size STRATA_KVF8_ARG);
#else
    const auto append = kv_fp8_enabled() ? kv_append_q8_group_kernel<true> : kv_append_q8_group_kernel<false>;
    append<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        groups, step, step_stride, kcur, vcur, cur_stride, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
#endif
    check("kv_append_q8 (groups) launch");
}

void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int cur_stride,
                        int n_tok, const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append_q8 (steps)");
    if (n_tok < 1) return;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * n_tok));
#if defined(__HIPCC__)
    kv_append_q8_kernel<true><<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, step_stride, cur_stride STRATA_KVF8_ARG);
#else
    const auto append = kv_fp8_enabled() ? kv_append_q8_kernel<true, true> : kv_append_q8_kernel<true, false>;
    append<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, step_stride, cur_stride);
#endif
    check("kv_append_q8 (steps) launch");
}

void kv_gather_q8_step(const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale, const uint16_t* v_scale,
                       const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                       const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_q8");
    if (max_ids <= 0) return;
#if defined(STRATA_EXPERIMENTAL_SM60)
    if (pre75_q8_gather() && !kv_fp8_enabled()) {
        const long long total = max_ids * s.n_head_kv * (s.head_dim / 8);
        const unsigned blocks = (unsigned) ((total + 255) / 256);
        kv_gather_q8_wide_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim,
            (int) s.page_size, k_scratch, v_scratch);
        check("kv_gather_q8 wide launch");
        return;
    }
#endif
    const long long total = max_ids * s.n_head_kv * (s.head_dim / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    // Select once at launch, not once per four values in the INT8 kernel.
    const auto gather = kv_fp8_enabled() ? kv_gather_q8_kernel<true> : kv_gather_q8_kernel<false>;
    gather<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch);
    check("kv_gather_q8 launch");
}

#if !defined(__HIPCC__)
template <bool FP8>
__global__ void kv_append_q8_indirect_kernel(const QsaAttnPools* __restrict__ pools_d,
                                             const int32_t* __restrict__ steps, int step_stride,
                                             const float* __restrict__ kcur, const float* __restrict__ vcur,
                                             int cur_stride, int kv_heads, int head_dim, int page_size) {
    const int j = (int) (blockIdx.z >> 1);
    const QsaAttnPools p = pools_d[j];
    kv_append_q8_body<FP8>(const_cast<int8_t*>(p.k_q), const_cast<int8_t*>(p.v_q),
                      const_cast<uint16_t*>(p.k_scale), const_cast<uint16_t*>(p.v_scale),
                      p.page_table, steps + (size_t) j * step_stride,
                      kcur + (size_t) j * cur_stride, vcur + (size_t) j * cur_stride,
                      kv_heads, head_dim, page_size, KvHostPools{}, (blockIdx.z & 1) != 0);
}
#endif

void kv_append_q8_indirect(const QsaAttnPools* pools_d, const int32_t* steps, int step_stride,
                           const float* kcur, const float* vcur, int cur_stride, int n_tokens,
                           const QsaShapes& s, void* stream) {
#if !defined(__HIPCC__)
    validate(s, "kv_append_q8_indirect");
    if (n_tokens <= 0 || pools_d == nullptr) return;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * n_tokens));
    const auto append = kv_fp8_enabled() ? kv_append_q8_indirect_kernel<true> : kv_append_q8_indirect_kernel<false>;
    append<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        pools_d, steps, step_stride, kcur, vcur, cur_stride, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size);
    check("kv_append_q8_indirect launch");
#else
    (void) pools_d; (void) steps; (void) step_stride; (void) kcur; (void) vcur;
    (void) cur_stride; (void) n_tokens; (void) s; (void) stream;
#endif
}

#if !defined(__HIPCC__)
namespace {

__global__ void kv_append_q8_publish_err_kernel(uint32_t* dev_err, uint32_t* host_err, uint32_t code) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        batch_publish_err(dev_err, host_err, code);
    }
}

__global__ void kv_append_q8_step_publish_err_kernel(const BatchStepDesc* d_step, uint32_t code) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && d_step != nullptr) {
        batch_publish_err(d_step->dev_err, d_step->host_err, code);
    }
}

// Finite representable FP16-scale contract: reject NaN, Inf, and finite magnitudes whose
// scale |x| / qmax rounds to FP16 infinity (0x7c00). Ordinary finite values stay bit-exact.
template <bool FP8>
__device__ __forceinline__ bool kv_q8_input_representable(float x) {
    if (!isfinite(x)) return false;
    const float qmax = FP8 ? kKvFp8Max : 127.0f;
    return (f16_from_f32(fabsf(x) / qmax) & 0x7c00u) != 0x7c00u;
}

__device__ __forceinline__ uint32_t kv_append_q8_validate_desc(
    const KvAppendDesc& d, int kv_heads, int head_dim, int page_size, int max_cur_rows,
    int32_t& out_pos, int32_t& out_page, bool& out_write_dev, bool& out_write_host) {
    out_pos = 0;
    out_page = memory::kUnmappedId;
    out_write_dev = false;
    out_write_host = false;

    constexpr uint32_t kKnownFlags = kKvAppendFlagValid | kKvAppendFlagUseStepPtr |
                                     kKvAppendFlagRequireDevice | kKvAppendFlagWriteHost |
                                     kKvAppendFlagAllowSkip;
    if ((d.flags & ~kKnownFlags) != 0u) return kBatchErrInvalidArg;
    if ((d.flags & kKvAppendFlagValid) == 0u) return kBatchErrOk;

    if (d.page_table == nullptr) return kBatchErrNullPtr;
    if (d.cur_row < 0 || d.cur_row >= max_cur_rows) return kBatchErrBounds;
    if (d.page_table_len <= 0 ||
        !batch_mul_add_le(static_cast<uint64_t>(d.page_table_len), sizeof(int32_t),
                          0ull, kBatchMaxByteExtent)) {
        return kBatchErrBounds;
    }

    int32_t pos = d.pos;
    if ((d.flags & kKvAppendFlagUseStepPtr) != 0u) {
        if (d.step_dev == nullptr) return kBatchErrNullPtr;
        pos = __ldg(d.step_dev + kStepPos);
    }
    if (pos < 0) return kBatchErrBounds;
    const int32_t lp = pos / page_size;
    if (lp >= d.page_table_len) return kBatchErrBounds;

    const int32_t raw_page = __ldg(d.page_table + lp);
    const bool req_dev = (d.flags & kKvAppendFlagRequireDevice) != 0u;
    const bool req_host = (d.flags & kKvAppendFlagWriteHost) != 0u;
    const bool allow_skip = (d.flags & kKvAppendFlagAllowSkip) != 0u;
    const bool is_unmapped = (static_cast<uint32_t>(raw_page) == memory::kPageUnmapped);
    const bool is_dev = memory::device_page(raw_page);
    const bool is_host = memory::host_page(raw_page);

    const auto check_host_pool = [&]() -> uint32_t {
        if (d.host_k_q == nullptr || d.host_v_q == nullptr ||
            d.host_k_scale == nullptr || d.host_v_scale == nullptr) {
            return kBatchErrNullPtr;
        }
        if (d.host_num_pages <= 0 || lp >= d.host_num_pages) return kBatchErrBounds;
        if (!batch_mul_add_le(static_cast<uint64_t>(d.host_num_pages),
                              static_cast<uint64_t>(kv_heads),
                              0ull, 0x7fffffffULL / static_cast<uint64_t>(page_size))) {
            return kBatchErrBounds;
        }
        const uint64_t h_rows = static_cast<uint64_t>(d.host_num_pages) *
                                static_cast<uint64_t>(kv_heads) *
                                static_cast<uint64_t>(page_size);
        if (!batch_mul_add_le(h_rows, static_cast<uint64_t>(head_dim), 0ull, kBatchMaxByteExtent) ||
            !batch_mul_add_le(h_rows, static_cast<uint64_t>(head_dim / KV_Q8_GROUP),
                              0ull, kBatchMaxByteExtent / sizeof(uint16_t))) {
            return kBatchErrBounds;
        }
        return kBatchErrOk;
    };

    if (is_unmapped) {
        if (req_dev || !allow_skip) return kBatchErrUnmapped;
    } else if (!is_dev && !is_host) {
        // Loading (-2) or other reserved non-resident control state.
        if (req_dev || !allow_skip) return kBatchErrNotResident;
    } else if (is_host) {
        if (req_dev) return kBatchErrNotResident;
        if (req_host) {
            const uint32_t herr = check_host_pool();
            if (herr != kBatchErrOk) return herr;
            if (memory::host_index(raw_page) != lp) return kBatchErrBounds;
            out_write_host = true;
        } else if (!allow_skip) {
            return kBatchErrNotResident;
        }
    } else {
        // Resident VRAM device page.
        if (d.k_q == nullptr || d.v_q == nullptr || d.k_scale == nullptr || d.v_scale == nullptr) {
            return kBatchErrNullPtr;
        }
        if (d.num_phys_pages <= 0 || raw_page >= d.num_phys_pages) return kBatchErrBounds;
        if (!batch_mul_add_le(static_cast<uint64_t>(d.num_phys_pages),
                              static_cast<uint64_t>(kv_heads),
                              0ull, 0x7fffffffULL / static_cast<uint64_t>(page_size))) {
            return kBatchErrBounds;
        }
        const uint64_t d_rows = static_cast<uint64_t>(d.num_phys_pages) *
                                static_cast<uint64_t>(kv_heads) *
                                static_cast<uint64_t>(page_size);
        if (!batch_mul_add_le(d_rows, static_cast<uint64_t>(head_dim), 0ull, kBatchMaxByteExtent) ||
            !batch_mul_add_le(d_rows, static_cast<uint64_t>(head_dim / KV_Q8_GROUP),
                              0ull, kBatchMaxByteExtent / sizeof(uint16_t))) {
            return kBatchErrBounds;
        }
        out_write_dev = true;
        if (req_host) {
            const uint32_t herr = check_host_pool();
            if (herr != kBatchErrOk) return herr;
            out_write_host = true;
        }
    }

    out_pos = pos;
    out_page = raw_page;
    return kBatchErrOk;
}

// Exact O(1) byte-range overlap check for two strided multi-head write sets of equal element width:
// [x0 + h * stride, x0 + h * stride + len) for h in [0, H), with span = (H - 1) * stride + len
// and stride = page_size * len >= 4 * len.
__device__ __forceinline__ bool kv_strided_same_overlap(
    uint64_t a0, uint64_t b0, uint64_t len, uint64_t stride, uint64_t span) {
    if (a0 + span <= b0 || b0 + span <= a0) return false;
    const uint64_t diff = (a0 >= b0) ? (a0 - b0) : (b0 - a0);
    const uint64_t r = diff % stride;
    return (r < len) || (stride - r < len);
}

// Exact cross-role byte-range overlap check between a quantized K/V write set (width lq, stride sq)
// and a scale write set (width ls, stride ss, where sq == 32 * ss for KV_Q8_GROUP == 64).
__device__ __forceinline__ bool kv_strided_q_s_overlap(
    uint64_t q0, uint64_t s0,
    uint64_t lq, uint64_t sq, uint64_t span_q,
    uint64_t ls, uint64_t ss, uint64_t span_s, uint64_t H) {
    if (q0 + span_q <= s0 || s0 + span_s <= q0) return false;
    const uint64_t q_end = q0 + span_q;
    const uint64_t hs_min = (q0 > s0 + ls) ? ((q0 - s0 - ls) / ss) : 0ull;
    const uint64_t hs_max_raw = (q_end - 1ull - s0) / ss;
    const uint64_t hs_max = (hs_max_raw < H - 1ull) ? hs_max_raw : (H - 1ull);
    const uint64_t hs_lim = (hs_max < hs_min + 32ull) ? hs_max : (hs_min + 32ull);
    for (uint64_t hs = hs_min; hs <= hs_lim; ++hs) {
        const uint64_t s_lo = s0 + hs * ss;
        const uint64_t s_hi = s_lo + ls;
        if (s_hi <= q0) continue;
        const uint64_t hq = (s_hi - 1ull - q0) / sq;
        if (hq < H) {
            const uint64_t q_lo = q0 + hq * sq;
            if (s_lo < q_lo + lq && q_lo < s_hi) return true;
        }
    }
    return false;
}

// Single-CTA stream-ordered preflight validator for kv_append_q8_wide (M <= 512).
// Always runs before the consumer grid so descriptor validation and physical destination
// exclusivity across all heads and roles (device + host mirrors) have a single CTA writer.
__global__ void __launch_bounds__(256) kv_append_q8_validate_kernel(
    const KvAppendDesc* __restrict__ d_descs, int num_descs,
    int max_cur_rows, int kv_heads, int head_dim, int page_size,
    uint32_t* dev_err, uint32_t* host_err) {
    if (batch_err_sticky(dev_err)) return;

    // Roles: 0 = dev K, 1 = dev V, 2 = host K, 3 = host V (for both Q codes and scales).
    __shared__ uint64_t s_q[4][kKvAppendWideMaxDescs];
    __shared__ uint64_t s_s[4][kKvAppendWideMaxDescs];
    __shared__ int32_t s_cur_row[kKvAppendWideMaxDescs];
    __shared__ uint32_t s_err[8];
    __shared__ uint32_t s_phase1_err;

    const int tid = (int) threadIdx.x;
    const uint64_t H = static_cast<uint64_t>(kv_heads);
    const uint64_t lq = static_cast<uint64_t>(head_dim);
    const uint64_t sq = static_cast<uint64_t>(page_size) * lq;
    const uint64_t span_q = (H - 1ull) * sq + lq;
    const uint64_t groups = static_cast<uint64_t>(head_dim / KV_Q8_GROUP);
    const uint64_t ls = groups * sizeof(uint16_t);
    const uint64_t ss = static_cast<uint64_t>(page_size) * ls;
    const uint64_t span_s = (H - 1ull) * ss + ls;
    uint32_t my_err = kBatchErrOk;

    // Phase 1: per-descriptor validation, physical byte-range calculation, and intra-descriptor checks.
    for (int i = tid; i < num_descs; i += 256) {
        s_q[0][i] = 0ull; s_q[1][i] = 0ull; s_q[2][i] = 0ull; s_q[3][i] = 0ull;
        s_s[0][i] = 0ull; s_s[1][i] = 0ull; s_s[2][i] = 0ull; s_s[3][i] = 0ull;
        s_cur_row[i] = -1;

        const KvAppendDesc d = d_descs[i];
        int32_t pos = 0;
        int32_t raw_page = memory::kUnmappedId;
        bool write_dev = false;
        bool write_host = false;
        const uint32_t err = kv_append_q8_validate_desc(
            d, kv_heads, head_dim, page_size, max_cur_rows, pos, raw_page, write_dev, write_host);
        if (err != kBatchErrOk) {
            if (my_err == kBatchErrOk) my_err = err;
            continue;
        }
        if (!(write_dev || write_host)) continue;

        const uint64_t lp = static_cast<uint64_t>(pos / page_size);
        const uint64_t cell_off = static_cast<uint64_t>(pos % page_size);
        uint64_t q_addrs[4] = {0ull, 0ull, 0ull, 0ull};
        uint64_t s_addrs[4] = {0ull, 0ull, 0ull, 0ull};
        bool span_ok = true;
        if (write_dev) {
            const uint64_t dev_row_h0 =
                static_cast<uint64_t>(raw_page) * H * static_cast<uint64_t>(page_size) + cell_off;
            const uint64_t q_off = dev_row_h0 * lq;
            const uint64_t s_off = dev_row_h0 * ls;
            const uint64_t bk = reinterpret_cast<uintptr_t>(d.k_q);
            const uint64_t bv = reinterpret_cast<uintptr_t>(d.v_q);
            const uint64_t bks = reinterpret_cast<uintptr_t>(d.k_scale);
            const uint64_t bvs = reinterpret_cast<uintptr_t>(d.v_scale);
            if (bk > UINT64_MAX - q_off || bv > UINT64_MAX - q_off ||
                bks > UINT64_MAX - s_off || bvs > UINT64_MAX - s_off) {
                span_ok = false;
            } else {
                q_addrs[0] = bk + q_off;
                q_addrs[1] = bv + q_off;
                s_addrs[0] = bks + s_off;
                s_addrs[1] = bvs + s_off;
                if (q_addrs[0] > UINT64_MAX - span_q || q_addrs[1] > UINT64_MAX - span_q ||
                    s_addrs[0] > UINT64_MAX - span_s || s_addrs[1] > UINT64_MAX - span_s) {
                    span_ok = false;
                }
            }
        }
        if (span_ok && write_host) {
            const uint64_t host_row_h0 =
                lp * H * static_cast<uint64_t>(page_size) + cell_off;
            const uint64_t q_off = host_row_h0 * lq;
            const uint64_t s_off = host_row_h0 * ls;
            const uint64_t hk = reinterpret_cast<uintptr_t>(d.host_k_q);
            const uint64_t hv = reinterpret_cast<uintptr_t>(d.host_v_q);
            const uint64_t hks = reinterpret_cast<uintptr_t>(d.host_k_scale);
            const uint64_t hvs = reinterpret_cast<uintptr_t>(d.host_v_scale);
            if (hk > UINT64_MAX - q_off || hv > UINT64_MAX - q_off ||
                hks > UINT64_MAX - s_off || hvs > UINT64_MAX - s_off) {
                span_ok = false;
            } else {
                q_addrs[2] = hk + q_off;
                q_addrs[3] = hv + q_off;
                s_addrs[2] = hks + s_off;
                s_addrs[3] = hvs + s_off;
                if (q_addrs[2] > UINT64_MAX - span_q || q_addrs[3] > UINT64_MAX - span_q ||
                    s_addrs[2] > UINT64_MAX - span_s || s_addrs[3] > UINT64_MAX - span_s) {
                    span_ok = false;
                }
            }
        }
        if (!span_ok) {
            if (my_err == kBatchErrOk) my_err = kBatchErrBounds;
            continue;
        }
        s_q[0][i] = q_addrs[0]; s_q[1][i] = q_addrs[1]; s_q[2][i] = q_addrs[2]; s_q[3][i] = q_addrs[3];
        s_s[0][i] = s_addrs[0]; s_s[1][i] = s_addrs[1]; s_s[2][i] = s_addrs[2]; s_s[3][i] = s_addrs[3];
        s_cur_row[i] = d.cur_row;
    }

    {
        const unsigned bad = __ballot_sync(0xffffffffu, my_err != kBatchErrOk);
        const uint32_t w_err = bad ? __shfl_sync(0xffffffffu, my_err, __ffs(bad) - 1) : kBatchErrOk;
        if ((tid & 31) == 0) s_err[tid >> 5] = w_err;
        __syncthreads();
        if (tid == 0) {
            uint32_t first_err = kBatchErrOk;
            for (int w = 0; w < 8; ++w) {
                if (s_err[w] != kBatchErrOk) {
                    first_err = s_err[w];
                    break;
                }
            }
            s_phase1_err = first_err;
            if (first_err != kBatchErrOk) batch_publish_err(dev_err, host_err, first_err);
        }
        __syncthreads();
        if (s_phase1_err != kBatchErrOk) return;
    }

    // A mixed device batch normally uses four disjoint planes from one arena.
    // Once the entire planes are proved disjoint, a physical cell is a unique
    // writer key for all heads and all planes. Keep the general range checks
    // for mirrors, skipped cells, heterogeneous bases and overlapping planes.
    if (num_descs > 0) {
        const auto& first = d_descs[0];
        bool uniform = true;
        for (int i = tid; i < num_descs; i += 256) {
            const auto& d = d_descs[i];
            uniform = uniform && s_q[0][i] && !s_q[2][i] && d.num_phys_pages == first.num_phys_pages &&
                      d.k_q == first.k_q && d.v_q == first.v_q &&
                      d.k_scale == first.k_scale && d.v_scale == first.v_scale;
        }
        if (__syncthreads_and(uniform)) {
            // Phase 1 bounded both products for every active device page.
            const uint64_t rows = uint64_t(first.num_phys_pages) * H * uint64_t(page_size);
            const uint64_t q_bytes = rows * lq, s_bytes = rows * ls;
            const uint64_t k = reinterpret_cast<uintptr_t>(first.k_q);
            const uint64_t v = reinterpret_cast<uintptr_t>(first.v_q);
            const uint64_t ks = reinterpret_cast<uintptr_t>(first.k_scale);
            const uint64_t vs = reinterpret_cast<uintptr_t>(first.v_scale);
            const auto separate = [](uint64_t a, uint64_t na, uint64_t b, uint64_t nb) {
                return a < b ? b - a >= na : a - b >= nb;
            };
            if (separate(k, q_bytes, v, q_bytes) && separate(ks, s_bytes, vs, s_bytes) &&
                separate(k, q_bytes, ks, s_bytes) && separate(k, q_bytes, vs, s_bytes) &&
                separate(v, q_bytes, ks, s_bytes) && separate(v, q_bytes, vs, s_bytes)) {
                bool duplicate = false;
                for (int i = tid; i < num_descs; i += 256) {
                    const uint64_t key = s_q[0][i];
                    for (int j = 0; j < i; ++j) duplicate |= key == s_q[0][j];
                }
                if (__syncthreads_or(duplicate) && tid == 0)
                    batch_publish_err(dev_err, host_err, kBatchErrInvalidArg);
                return;
            }
        }
    }

    // Phase 2a: intra-descriptor cross-role exclusivity across all heads.
    for (int i = tid; i < num_descs; i += 256) {
        if (s_cur_row[i] < 0) continue;
        for (int ra = 0; ra < 4; ++ra) {
            const uint64_t qa = s_q[ra][i];
            if (qa != 0ull) {
                for (int rb = ra + 1; rb < 4; ++rb) {
                    const uint64_t qb = s_q[rb][i];
                    if (qb != 0ull && kv_strided_same_overlap(qa, qb, lq, sq, span_q)) {
                        my_err = kBatchErrInvalidArg;
                    }
                }
                for (int sb = 0; sb < 4; ++sb) {
                    const uint64_t saddr = s_s[sb][i];
                    if (saddr != 0ull &&
                        kv_strided_q_s_overlap(qa, saddr, lq, sq, span_q, ls, ss, span_s, H)) {
                        my_err = kBatchErrInvalidArg;
                    }
                }
            }
            const uint64_t sa = s_s[ra][i];
            if (sa != 0ull) {
                for (int rb = ra + 1; rb < 4; ++rb) {
                    const uint64_t sb = s_s[rb][i];
                    if (sb != 0ull && kv_strided_same_overlap(sa, sb, ls, ss, span_s)) {
                        my_err = kBatchErrInvalidArg;
                    }
                }
            }
        }
    }

    // Phase 2b: inter-descriptor single-writer byte-range exclusivity across all heads and roles.
    for (int i = 0; i < num_descs; ++i) {
        if (s_cur_row[i] < 0) continue;
        for (int j = i + 1 + tid; j < num_descs; j += 256) {
            if (s_cur_row[j] < 0) continue;
            for (int ra = 0; ra < 4; ++ra) {
                const uint64_t qa = s_q[ra][i];
                if (qa != 0ull) {
                    for (int rb = 0; rb < 4; ++rb) {
                        const uint64_t qb = s_q[rb][j];
                        if (qb != 0ull && kv_strided_same_overlap(qa, qb, lq, sq, span_q)) {
                            my_err = kBatchErrInvalidArg;
                        }
                        const uint64_t sb = s_s[rb][j];
                        if (sb != 0ull &&
                            kv_strided_q_s_overlap(qa, sb, lq, sq, span_q, ls, ss, span_s, H)) {
                            my_err = kBatchErrInvalidArg;
                        }
                    }
                }
                const uint64_t sa = s_s[ra][i];
                if (sa != 0ull) {
                    for (int rb = 0; rb < 4; ++rb) {
                        const uint64_t qb = s_q[rb][j];
                        if (qb != 0ull &&
                            kv_strided_q_s_overlap(qb, sa, lq, sq, span_q, ls, ss, span_s, H)) {
                            my_err = kBatchErrInvalidArg;
                        }
                        const uint64_t sb = s_s[rb][j];
                        if (sb != 0ull && kv_strided_same_overlap(sa, sb, ls, ss, span_s)) {
                            my_err = kBatchErrInvalidArg;
                        }
                    }
                }
            }
        }
    }

    {
        const unsigned bad = __ballot_sync(0xffffffffu, my_err != kBatchErrOk);
        const uint32_t w_err = bad ? __shfl_sync(0xffffffffu, my_err, __ffs(bad) - 1) : kBatchErrOk;
        if ((tid & 31) == 0) s_err[tid >> 5] = w_err;
        __syncthreads();
        if (tid == 0) {
            uint32_t first_err = kBatchErrOk;
            for (int w = 0; w < 8; ++w) {
                if (s_err[w] != kBatchErrOk) {
                    first_err = s_err[w];
                    break;
                }
            }
            if (first_err != kBatchErrOk) batch_publish_err(dev_err, host_err, first_err);
        }
    }
}

// Parallel stream-ordered preflight pass checking finite FP16-representable K/V inputs across all
// active write descriptors before any kv_append_q8_wide_kernel CTA writes to destination buffers.
template <bool FP8>
__global__ void __launch_bounds__(256) kv_append_q8_check_inputs_kernel(
    const KvAppendDesc* __restrict__ d_descs, int num_descs,
    const float* __restrict__ kcur, const float* __restrict__ vcur,
    int cur_stride, int max_cur_rows, int kv_heads, int head_dim, int page_size,
    uint32_t* dev_err, uint32_t* host_err) {
    __shared__ uint32_t s_sticky;
    if (threadIdx.x == 0) s_sticky = batch_err_sticky_atomic(dev_err) ? 1u : 0u;
    __syncthreads();
    if (s_sticky != 0u) return;

    const int i = (int) blockIdx.x;
    if (i >= num_descs) return;
    const KvAppendDesc d = d_descs[i];
    int32_t pos = 0;
    int32_t raw_page = memory::kUnmappedId;
    bool write_dev = false;
    bool write_host = false;
    if (kv_append_q8_validate_desc(d, kv_heads, head_dim, page_size, max_cur_rows,
                                   pos, raw_page, write_dev, write_host) != kBatchErrOk) {
        return;
    }
    if (!(write_dev || write_host)) return;

    const int tid = (int) threadIdx.x;
    const int64_t row_elems = static_cast<int64_t>(kv_heads) * static_cast<int64_t>(head_dim);
    const float* const kr = kcur + static_cast<size_t>(d.cur_row) * static_cast<size_t>(cur_stride);
    const float* const vr = vcur + static_cast<size_t>(d.cur_row) * static_cast<size_t>(cur_stride);
    bool ok = true;
    for (int64_t e = static_cast<int64_t>(tid); e < row_elems; e += 256LL) {
        if (!kv_q8_input_representable<FP8>(__ldg(kr + e)) ||
            !kv_q8_input_representable<FP8>(__ldg(vr + e))) {
            ok = false;
        }
    }
    if (__ballot_sync(0xffffffffu, !ok) != 0u && (tid & 31) == 0) {
        batch_publish_err(dev_err, host_err, kBatchErrInvalidArg);
    }
}

template <bool FP8>
__global__ void __launch_bounds__(256) kv_append_q8_step_validate_kernel(
    PagedKvLayerDesc layer, const BatchStepDesc* __restrict__ d_step, int t_bucket,
    const float* __restrict__ kcur, const float* __restrict__ vcur,
    int cur_stride, int max_cur_rows) {
    if (d_step == nullptr) return;
    const int tid = (int) threadIdx.x;
    if (d_step->dev_err == nullptr) {
        if (tid == 0) batch_publish_err(nullptr, d_step->host_err, kBatchErrNullPtr);
        return;
    }
    if (batch_err_sticky(d_step->dev_err)) return;

    __shared__ uint32_t s_hdr_err;
    __shared__ uint32_t s_covered_mask;
    __shared__ uint32_t s_err[8];

    if (tid < 32) {
        const int lane = tid;
        uint32_t err = kBatchErrOk;
        const int32_t num_runs = d_step->num_runs;
        const int32_t num_rows = d_step->num_rows;
        if (lane == 0) {
            if (d_step->abi_version != kBatchStepDescAbiVersion ||
                (layer.kv_format != kBatchKvInt8 && layer.kv_format != kBatchKvFp8) ||
                !layer.valid() || (layer.head_dim / KV_Q8_GROUP) > 65535) {
                err = kBatchErrInvalidArg;
            } else {
                const uint64_t total_rows = static_cast<uint64_t>(layer.num_phys_pages) *
                                            static_cast<uint64_t>(layer.n_head_kv) *
                                            static_cast<uint64_t>(layer.page_size);
                const uint64_t q_bytes = total_rows * static_cast<uint64_t>(layer.head_dim);
                const uint64_t s_bytes = total_rows *
                                         static_cast<uint64_t>(layer.head_dim / KV_Q8_GROUP) *
                                         sizeof(uint16_t);
                const uint64_t kp = reinterpret_cast<uintptr_t>(layer.k_pool);
                const uint64_t vp = reinterpret_cast<uintptr_t>(layer.v_pool);
                const uint64_t ks = reinterpret_cast<uintptr_t>(layer.k_scale);
                const uint64_t vs = reinterpret_cast<uintptr_t>(layer.v_scale);
                auto spans_overlap = [](uint64_t a, uint64_t alen, uint64_t b, uint64_t blen) {
                    return (a < b + blen) && (b < a + alen);
                };
                if (kp > UINT64_MAX - q_bytes || vp > UINT64_MAX - q_bytes ||
                    ks > UINT64_MAX - s_bytes || vs > UINT64_MAX - s_bytes) {
                    err = kBatchErrBounds;
                } else if (spans_overlap(kp, q_bytes, vp, q_bytes) ||
                           spans_overlap(kp, q_bytes, ks, s_bytes) ||
                           spans_overlap(kp, q_bytes, vs, s_bytes) ||
                           spans_overlap(vp, q_bytes, ks, s_bytes) ||
                           spans_overlap(vp, q_bytes, vs, s_bytes) ||
                           spans_overlap(ks, s_bytes, vs, s_bytes)) {
                    err = kBatchErrInvalidArg;
                } else if (t_bucket < 1 || t_bucket > kBatchStepMaxRows || d_step->t_bucket != t_bucket ||
                           num_runs < 0 || num_runs > kBatchStepMaxRuns ||
                           num_rows < 0 || num_rows > t_bucket ||
                           max_cur_rows <= 0 || cur_stride < layer.n_head_kv * layer.head_dim) {
                    err = kBatchErrBounds;
                }
            }
        }
        uint32_t covered_mask = 0u;
        const bool hdr_ok = (__ballot_sync(0xffffffffu, err != kBatchErrOk) == 0u);
        if (hdr_ok) {
            int32_t run_slot = -1;
            uint32_t run_span = 0u;
            if (lane < num_runs) {
                const RunDesc& r = d_step->runs[lane];
                if ((r.self_commit_flag & kRunFlagValid) != 0u) {
                    if (r.slot_id < 0 || r.slot_id >= layer.max_slots ||
                        r.row_count < 1 || r.first_row < 0 || r.first_row > t_bucket - r.row_count) {
                        err = kBatchErrBounds;
                    } else if ((r.self_commit_flag & kRunFlagSelfCommit) != 0u && r.row_count != 1) {
                        err = kBatchErrInvalidArg;
                    } else if (d_step->slot_epochs_dev != nullptr &&
                               __ldg(d_step->slot_epochs_dev + r.slot_id) != r.epoch) {
                        err = kBatchErrEpoch;
                    } else {
                        run_slot = r.slot_id;
                        run_span = (r.row_count == kBatchStepMaxRows)
                            ? 0xffffffffu
                            : (((1u << static_cast<uint32_t>(r.row_count)) - 1u)
                               << static_cast<uint32_t>(r.first_row));
                    }
                }
            }
            for (int k = 0; k < num_runs; ++k) {
                const int32_t other_slot = __shfl_sync(0xffffffffu, run_slot, k);
                const uint32_t other_span = __shfl_sync(0xffffffffu, run_span, k);
                if (err == kBatchErrOk && lane < num_runs && k < lane && run_slot >= 0 && other_slot >= 0) {
                    if (run_slot == other_slot || (run_span & other_span) != 0u) {
                        err = kBatchErrInvalidArg;
                    }
                }
                covered_mask |= other_span;
            }

            if (__ballot_sync(0xffffffffu, err != kBatchErrOk) == 0u) {
                int32_t my_phys_row = -1;
                if (lane < t_bucket) {
                    const RowDesc& row = d_step->rows[lane];
                    const bool in_span = ((covered_mask >> static_cast<uint32_t>(lane)) & 1u) != 0u;
                    const bool row_active = (row.valid_mask != 0u);
                    if (in_span != row_active) {
                        err = kBatchErrBounds;
                    } else if (in_span) {
                        if (lane >= max_cur_rows || row.run_idx < 0 || row.run_idx >= num_runs ||
                            row.logical_pos < 0) {
                            err = kBatchErrBounds;
                        } else {
                            const RunDesc& owner = d_step->runs[row.run_idx];
                            if ((owner.self_commit_flag & kRunFlagValid) == 0u ||
                                lane < owner.first_row || lane >= owner.first_row + owner.row_count) {
                                err = kBatchErrBounds;
                            } else if (lane > owner.first_row &&
                                       row.logical_pos <= d_step->rows[lane - 1].logical_pos) {
                                err = kBatchErrInvalidArg;
                            } else {
                                uint32_t cell_err = kBatchErrOk;
                                if (!layer.resolve_write_row(owner.slot_id, 0, row.logical_pos,
                                                             my_phys_row, cell_err)) {
                                    err = cell_err;
                                }
                            }
                        }
                    }
                }
                for (int k = 0; k < t_bucket; ++k) {
                    const int32_t other_pr = __shfl_sync(0xffffffffu, my_phys_row, k);
                    if (err == kBatchErrOk && lane < t_bucket && k < lane &&
                        my_phys_row >= 0 && my_phys_row == other_pr) {
                        err = kBatchErrInvalidArg;
                    }
                }
                if (lane == 0 && err == kBatchErrOk && __popc(covered_mask) != num_rows) {
                    err = kBatchErrBounds;
                }
            }
        }
        const unsigned bad = __ballot_sync(0xffffffffu, err != kBatchErrOk);
        const uint32_t first_err = bad ? __shfl_sync(0xffffffffu, err, __ffs(bad) - 1) : kBatchErrOk;
        if (lane == 0) {
            s_hdr_err = first_err;
            s_covered_mask = covered_mask;
        }
    }
    __syncthreads();
    if (s_hdr_err != kBatchErrOk) {
        if (tid == 0) batch_publish_err(d_step->dev_err, d_step->host_err, s_hdr_err);
        return;
    }

    // Check finite FP16-representable K/V inputs across all active rows before any store.
    const uint32_t mask = s_covered_mask;
    const int64_t row_elems = static_cast<int64_t>(layer.n_head_kv) * static_cast<int64_t>(layer.head_dim);
    uint32_t my_err = kBatchErrOk;
    for (int m = 0; m < t_bucket; ++m) {
        if (((mask >> static_cast<uint32_t>(m)) & 1u) == 0u) continue;
        const float* const kr = kcur + static_cast<size_t>(m) * static_cast<size_t>(cur_stride);
        const float* const vr = vcur + static_cast<size_t>(m) * static_cast<size_t>(cur_stride);
        for (int64_t e = static_cast<int64_t>(tid); e < row_elems; e += 256LL) {
            if (!kv_q8_input_representable<FP8>(kr[e]) || !kv_q8_input_representable<FP8>(vr[e])) {
                my_err = kBatchErrInvalidArg;
            }
        }
    }
    const unsigned bad = __ballot_sync(0xffffffffu, my_err != kBatchErrOk);
    const uint32_t w_err = bad ? __shfl_sync(0xffffffffu, my_err, __ffs(bad) - 1) : kBatchErrOk;
    if ((tid & 31) == 0) s_err[tid >> 5] = w_err;
    __syncthreads();
    if (tid == 0) {
        uint32_t first_err = kBatchErrOk;
        for (int w = 0; w < 8; ++w) {
            if (s_err[w] != kBatchErrOk) {
                first_err = s_err[w];
                break;
            }
        }
        if (first_err != kBatchErrOk) batch_publish_err(d_step->dev_err, d_step->host_err, first_err);
    }
}

template <bool FP8>
__device__ __forceinline__ void kv_append_q8_quant_store(
    const float* __restrict__ src_row, int h, int g, int t, int head_dim, int groups,
    int8_t* __restrict__ dst_q, uint16_t* __restrict__ dst_scale, long long dst_row, bool write_dev,
    int8_t* __restrict__ host_q, uint16_t* __restrict__ host_scale, long long host_row, bool write_host) {
    const int64_t g_off = static_cast<int64_t>(g) * static_cast<int64_t>(KV_Q8_GROUP) + static_cast<int64_t>(t);
    const float x = src_row[static_cast<int64_t>(h) * static_cast<int64_t>(head_dim) + g_off];
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / (FP8 ? kKvFp8Max : 127.0f));
    const float sf = f32_from_f16(sbits);
    int q = 0;
    if constexpr (FP8) {
        if (sf > 0.0f) q = (int) (int8_t) kv_fp8_from_f32(x / sf);
    } else if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    if (write_dev) {
        dst_q[static_cast<int64_t>(dst_row) * static_cast<int64_t>(head_dim) + g_off] = (int8_t) q;
        if (t == 0) dst_scale[static_cast<int64_t>(dst_row) * static_cast<int64_t>(groups) + g] = sbits;
    }
    if (write_host) {
        host_q[static_cast<int64_t>(host_row) * static_cast<int64_t>(head_dim) + g_off] = (int8_t) q;
        if (t == 0) host_scale[static_cast<int64_t>(host_row) * static_cast<int64_t>(groups) + g] = sbits;
    }
}

template <bool FP8>
__global__ void __launch_bounds__(KV_Q8_GROUP) kv_append_q8_wide_kernel(
    const KvAppendDesc* __restrict__ d_descs, int num_descs,
    const float* __restrict__ kcur, const float* __restrict__ vcur,
    int cur_stride, int max_cur_rows, int kv_heads, int head_dim, int page_size,
    const uint32_t* dev_err) {
    if (batch_err_sticky(dev_err)) return;

    const int j = (int) (blockIdx.z >> 1);
    if (j >= num_descs) return;
    const KvAppendDesc d = d_descs[j];
    if ((d.flags & kKvAppendFlagValid) == 0u) return;

    int32_t pos = 0;
    int32_t raw_page = memory::kUnmappedId;
    bool write_dev = false;
    bool write_host = false;
    if (kv_append_q8_validate_desc(d, kv_heads, head_dim, page_size, max_cur_rows,
                                   pos, raw_page, write_dev, write_host) != kBatchErrOk) {
        return;
    }
    if (!(write_dev || write_host)) return;

    const int t = (int) threadIdx.x;
    const int h = (int) blockIdx.x;
    const int g = (int) blockIdx.y;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int groups = head_dim / KV_Q8_GROUP;
    const float* src = (is_v ? vcur : kcur) + static_cast<size_t>(d.cur_row) * cur_stride;
    const long long lp = static_cast<long long>(pos / page_size);
    const long long cell_off = static_cast<long long>(pos % page_size);
    const long long dev_row = write_dev
        ? (static_cast<long long>(raw_page) * kv_heads + h) * page_size + cell_off
        : 0ll;
    const long long host_row = write_host
        ? (lp * kv_heads + h) * page_size + cell_off
        : 0ll;

    kv_append_q8_quant_store<FP8>(
        src, h, g, t, head_dim, groups,
        is_v ? d.v_q : d.k_q, is_v ? d.v_scale : d.k_scale, dev_row, write_dev,
        is_v ? d.host_v_q : d.host_k_q, is_v ? d.host_v_scale : d.host_k_scale, host_row, write_host);
}

template <bool FP8>
__global__ void __launch_bounds__(KV_Q8_GROUP) kv_append_q8_step_desc_kernel(
    PagedKvLayerDesc layer, const BatchStepDesc* __restrict__ d_step, int t_bucket,
    const float* __restrict__ kcur, const float* __restrict__ vcur,
    int cur_stride, int max_cur_rows) {
    if (d_step == nullptr || batch_err_sticky(d_step->dev_err)) return;

    const int m = (int) (blockIdx.z >> 1);
    if (m >= t_bucket || m >= max_cur_rows) return;
    const RowDesc row = d_step->rows[m];
    if (row.valid_mask == 0u) return;
    if (row.run_idx < 0 || row.run_idx >= d_step->num_runs) return;
    const RunDesc owner = d_step->runs[row.run_idx];
    if ((owner.self_commit_flag & kRunFlagValid) == 0u) return;

    const int t = (int) threadIdx.x;
    const int h = (int) blockIdx.x;
    const int g = (int) blockIdx.y;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int head_dim = layer.head_dim;
    const int groups = head_dim / KV_Q8_GROUP;

    int32_t phys_row = -1;
    uint32_t cell_err = kBatchErrOk;
    if (!layer.resolve_write_row(owner.slot_id, h, row.logical_pos, phys_row, cell_err)) {
        return;
    }

    const float* src = (is_v ? vcur : kcur) + static_cast<size_t>(m) * cur_stride;
    int8_t* dst_q = reinterpret_cast<int8_t*>(is_v ? layer.v_pool : layer.k_pool);
    uint16_t* dst_scale = is_v ? layer.v_scale : layer.k_scale;
    kv_append_q8_quant_store<FP8>(
        src, h, g, t, head_dim, groups,
        dst_q, dst_scale, static_cast<long long>(phys_row), true,
        nullptr, nullptr, 0ll, false);
}

}  // namespace
#endif  // !__HIPCC__

bool kv_append_q8_wide(const KvAppendDesc* d_descs, int num_descs,
                       const float* kcur, const float* vcur, int cur_stride, int max_cur_rows,
                       const QsaShapes& s, void* stream,
                       uint32_t* dev_err, uint32_t* host_err) {
#if !defined(__HIPCC__)
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (dev_err == nullptr) {
        if (host_err != nullptr) {
            kv_append_q8_publish_err_kernel<<<1, 1, 0, st>>>(nullptr, host_err, kBatchErrNullPtr);
            (void) cudaGetLastError();
        }
        return false;
    }
    if (num_descs == 0) return true;
    uint32_t arg_err = kBatchErrOk;
    if (s.head_dim <= 0 || (s.head_dim % KV_Q8_GROUP) != 0 ||
        (s.head_dim / KV_Q8_GROUP) > 65535 || s.n_head_kv <= 0 ||
        (s.page_size != 4 && s.page_size != 16) ||
        !batch_mul_add_le(static_cast<uint64_t>(s.n_head_kv), static_cast<uint64_t>(s.head_dim),
                          0ull, 0x7fffffffULL)) {
        arg_err = kBatchErrInvalidArg;
    } else if (d_descs == nullptr || kcur == nullptr || vcur == nullptr) {
        arg_err = kBatchErrNullPtr;
    } else if (num_descs < 0 || num_descs > kKvAppendWideMaxDescs || max_cur_rows <= 0 ||
               cur_stride < static_cast<int>(s.n_head_kv * s.head_dim) ||
               !batch_mul_add_le(static_cast<uint64_t>(max_cur_rows), static_cast<uint64_t>(cur_stride),
                                 0ull, kBatchMaxByteExtent / sizeof(float))) {
        arg_err = kBatchErrBounds;
    }
    if (arg_err != kBatchErrOk) {
        kv_append_q8_publish_err_kernel<<<1, 1, 0, st>>>(dev_err, host_err, arg_err);
        (void) cudaGetLastError();
        return false;
    }
    const bool fp8 = kv_fp8_enabled();
    kv_append_q8_validate_kernel<<<1, 256, 0, st>>>(
        d_descs, num_descs, max_cur_rows,
        static_cast<int>(s.n_head_kv), static_cast<int>(s.head_dim), static_cast<int>(s.page_size),
        dev_err, host_err);
    if (cudaGetLastError() != cudaSuccess) return false;
    const auto check_inputs = fp8 ? kv_append_q8_check_inputs_kernel<true>
                                  : kv_append_q8_check_inputs_kernel<false>;
    check_inputs<<<static_cast<unsigned>(num_descs), 256, 0, st>>>(
        d_descs, num_descs, kcur, vcur, cur_stride, max_cur_rows,
        static_cast<int>(s.n_head_kv), static_cast<int>(s.head_dim), static_cast<int>(s.page_size),
        dev_err, host_err);
    if (cudaGetLastError() != cudaSuccess) return false;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * num_descs));
    const auto append = fp8 ? kv_append_q8_wide_kernel<true> : kv_append_q8_wide_kernel<false>;
    append<<<grid, KV_Q8_GROUP, 0, st>>>(
        d_descs, num_descs, kcur, vcur, cur_stride, max_cur_rows,
        static_cast<int>(s.n_head_kv), static_cast<int>(s.head_dim), static_cast<int>(s.page_size),
        dev_err);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) d_descs; (void) num_descs; (void) kcur; (void) vcur; (void) cur_stride;
    (void) max_cur_rows; (void) s; (void) stream; (void) dev_err; (void) host_err;
    return false;
#endif
}

bool kv_append_q8_step_desc(const PagedKvLayerDesc& layer, const BatchStepDesc* d_step, int t_bucket,
                            const float* kcur, const float* vcur, int cur_stride, int max_cur_rows,
                            void* stream) {
#if !defined(__HIPCC__)
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (d_step == nullptr) return false;
    uint32_t arg_err = kBatchErrOk;
    if (kcur == nullptr || vcur == nullptr) {
        arg_err = kBatchErrNullPtr;
    } else if (!layer.valid() || (layer.kv_format != kBatchKvInt8 && layer.kv_format != kBatchKvFp8) ||
               (layer.head_dim / KV_Q8_GROUP) > 65535) {
        arg_err = kBatchErrInvalidArg;
    } else if (t_bucket < 1 || t_bucket > kBatchStepMaxRows || max_cur_rows <= 0 ||
               cur_stride < layer.n_head_kv * layer.head_dim ||
               !batch_mul_add_le(static_cast<uint64_t>(max_cur_rows), static_cast<uint64_t>(cur_stride),
                                 0ull, kBatchMaxByteExtent / sizeof(float))) {
        arg_err = kBatchErrBounds;
    }
    if (arg_err != kBatchErrOk) {
        kv_append_q8_step_publish_err_kernel<<<1, 1, 0, st>>>(d_step, arg_err);
        (void) cudaGetLastError();
        return false;
    }
    const bool fp8 = (layer.kv_format == kBatchKvFp8);
    const auto preflight = fp8 ? kv_append_q8_step_validate_kernel<true> : kv_append_q8_step_validate_kernel<false>;
    preflight<<<1, 256, 0, st>>>(layer, d_step, t_bucket, kcur, vcur, cur_stride, max_cur_rows);
    if (cudaGetLastError() != cudaSuccess) return false;
    const dim3 grid((unsigned) layer.n_head_kv, (unsigned) (layer.head_dim / KV_Q8_GROUP),
                    (unsigned) (2 * t_bucket));
    const auto append = fp8 ? kv_append_q8_step_desc_kernel<true> : kv_append_q8_step_desc_kernel<false>;
    append<<<grid, KV_Q8_GROUP, 0, st>>>(
        layer, d_step, t_bucket, kcur, vcur, cur_stride, max_cur_rows);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) layer; (void) d_step; (void) t_bucket; (void) kcur; (void) vcur;
    (void) cur_stride; (void) max_cur_rows; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
