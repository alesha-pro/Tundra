#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include "kv_fp8_codec.cuh"
#include "glimmer/draft/tree_plan.hpp"

namespace glimmer::target {
using B = __nv_bfloat16;
enum class KvFormat : int {
    Q4   = 0,
    Int8 = 1,
    Fp8  = 2,
    Bf16 = 3,
    Fp16 = 4,
};
struct alignas(4) KV32 {
    unsigned char bits[16];
    half scale, offset;
    __device__ B get(int i) const {
        return __float2bfloat16(((int(bits[i/2]) >> (4*(i%2)) & 15)
                                + __half2float(offset)) * __half2float(scale));
    }
};
static_assert(sizeof(KV32)==20);
// The same affine code with 255 steps, for --kv-type q8/int8.
struct alignas(4) KV32x8 {
    unsigned char bits[32];
    half scale, offset;
    __device__ B get(int i) const {
        return __float2bfloat16((int(bits[i]) + __half2float(offset)) * __half2float(scale));
    }
};
static_assert(sizeof(KV32x8)==36);
// Per-head OCP FP8 E4M3FN with FP32 scale, for --kv-type fp8.
struct alignas(4) KV128Fp8 {
    unsigned char bits[128];
    float scale;
    __device__ B get(int i) const {
        return __float2bfloat16(glimmer::fp8_e4m3_to_f32(bits[i]) * scale);
    }
};
static_assert(sizeof(KV128Fp8)==132);
__host__ __device__ inline size_t kv_global_head_bytes(KvFormat fmt) noexcept {
    switch (fmt) {
        case KvFormat::Q4:   return 80;
        case KvFormat::Int8: return 144;
        case KvFormat::Fp8:  return sizeof(KV128Fp8);
        case KvFormat::Bf16: return 128 * sizeof(B);
        case KvFormat::Fp16: return 128 * sizeof(half);
    }
    return 80;
}
// Retain the preceding window while preparing up to 128 causal rows.
// Callers must size the local cache using this constant, including decode.
constexpr int ring=2048+128;
// K and V each [slots, kvheads, 128] BF16/FP16, [slots, kvheads] KV128Fp8, or [slots, kvheads, 4] KV32/KV32x8.
// pos is the committed count. bucket is an upper bound on pos + rows.
struct Cache {
    void *k,*v;
    int *pos;
    int bucket, heads; // local Q count 32,16,8
    bool global;
    const int *error=nullptr; // poisoned graph state: suppress cache access
    bool wide=false; // global K and V hold KV32x8 instead of KV32 (legacy alias for fmt=Int8)
    int cells=0;  // Partial records in the workspace, 0 when it holds all splits
    int first=0;  // split index of the first CTA in this wave
    int stride=0; // records per row and head, 0 for the split count
    bool fine=false; // M=1 may use shorter splits, which round differently
    KvFormat fmt=KvFormat::Q4; // global KV storage format
    void *shadow_k=nullptr,*shadow_v=nullptr; // staged tree KV [M, kv_heads]
    const draft::TreePlan *tree=nullptr; // non-null during tree verification
    __host__ __device__ KvFormat resolved_fmt() const {
        return fmt != KvFormat::Q4 ? fmt : (wide ? KvFormat::Int8 : KvFormat::Q4);
    }
    __host__ __device__ int kv() const { return heads==32 ? 2 : 1; }
    __host__ __device__ int index(int t,int h) const {
        return (global?t:t%ring)*kv()+h;
    }
};
// Gate logits remain BF16 until merge. q is normalized/rotated in place.
void prepare(Cache,int rows,B *q,const B *k,const B *v,cudaStream_t);
// Copy accepted non-contiguous tree KV entries from shadow buffers into the committed cache.
void commit_tree_kv_regular(void *const *dst_k,void *const *dst_v,
                            void *const *src_k,void *const *src_v,
                            const int *target_pos,const int *target_error,
                            const int *committed_count,const int8_t *path_indices,
                            int kv_heads,KvFormat global_fmt,cudaStream_t);
struct Quant {
    signed char *a;
    half *scale;
    int *sum;
    float *amax;
    int phase=0; // first global column mod 256 for TP4 down
};
struct Partial { float y[128],peak,mass; };
inline int splits(Cache c,int chunk) {
    // For a known short prompt the ring never wraps. Avoid empty CTAs.
    int limit=c.global?c.bucket:ring-1+chunk-1;
    if(!c.global&&c.bucket>0&&c.bucket<=2048)limit=c.bucket;
    return (limit+chunk-1)/chunk;
}
inline constexpr int kMaxAttentionChunk=4096;
// Keep split width strictly invariant across M=1 decode, M=16 DFlash2 verify,
// wide prefill, and every bucket/capacity transition. Larger contexts exceeding
// workspace room or combine()'s 1024-split table fold in ordered waves with the
// exact same FP32 recurrence as combine(), preserving bit-exact parity without
// degrading short- or medium-context SM occupancy.
inline int unified_chunk(Cache,int chunk) {
    return chunk;
}
// rows=1..128. Workspace [rows,heads,splits(c,chunk)]. Passing amax alone defers quant to quantize().
void init_attention(); // once per device before graph capture
void attention(Cache,int rows,int chunk,const B *q,const B *gate,
               B *out,Partial*,Quant,cudaStream_t);
void quantize_local(int,int,const B*,Quant,cudaStream_t);
void quantize(int rows,int width,const B*,Quant,cudaStream_t);
void swiglu(int rows,int width,const B *gate,const B *up,B *out,Quant,cudaStream_t,bool legacy=false);
// Optional branch. Null post means branch is already normalized (embedding stage).
// Raw BF16 HF weights. final=true for unshifted final RMS gain.
void norm(int rows,B *residual,const B *branch,const B *post,const B *pre,
          B *out,Quant,bool final,cudaStream_t);
}
