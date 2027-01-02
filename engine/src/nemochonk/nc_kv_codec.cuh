// SPDX-License-Identifier: MIT
// One warp per group. Keep the portable Q8_0 and Q4_0 layout: FP16
// scale first, then 32 signed bytes or 16 (low i, high i+16) byte pairs.
#pragma once
#include "nc_kv.hpp"
#include <cfloat>
#include <algorithm>
#include <vector>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::nemochonk::nc_kv {
using B = __nv_bfloat16;

inline constexpr int split_rows=8, split_count=32;

// Preview tiles serve queries later in the same chunk. Only retain() writes
// the persistent pool, and only up to the accepted end position.
struct State {
    NcKvExtConfig cfg;
    int ring = 0, committed_tokens = 0, committed_groups = 0;
    B *ek = nullptr, *ev = nullptr;
    uint8_t *pk = nullptr, *pv = nullptr;
    int device = -1;
    cudaStream_t stream = nullptr;

    void rewind(int end) {
        committed_tokens = end;
        committed_groups = cfg.groups(end);
    }
};

#ifndef STRATA_USE_HIP
__device__ inline void transform(float* x) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int d=1;d<32;d*=2) {
            const float peer = __shfl_xor_sync(~0u,x[i],d);
            x[i] = lane&d ? peer-x[i] : x[i]+peer;
        }
    }
    const float a=x[0]+x[1], b=x[0]-x[1], c=x[2]+x[3], d=x[2]-x[3];
    constexpr float norm = 0.08838834764831844f;
    x[0]=(a+c)*norm; x[1]=(b+d)*norm;
    x[2]=(a-c)*norm; x[3]=(b-d)*norm;
}

#endif

#ifndef NC_KV_ENCODER_ONLY
// E4M3FN, round-to-nearest-even and saturate to finite. No FP8 ISA required.
__device__ __forceinline__ uint8_t encode_fp8(float x) {
    const unsigned bits = __float_as_uint(x), a = bits & 0x7fffffffu;
    const unsigned sign = (bits >> 24) & 128;
    if (a >= 0x43e00000u) return uint8_t(sign | 126u);
    const unsigned q = a < (121u << 23) ? unsigned(__float2int_rn(fabsf(x) * 512.f))
        : ((a + 0x7ffffu + ((a >> 20) & 1u)) >> 20) - (120u << 3);
    return uint8_t(sign | q);
}

__device__ __forceinline__ float decode_fp8(uint8_t b) {
    // Same significand as a half with its exponent bias adjusted by 8.
    return __half2float(__ushort_as_half(uint16_t(((b & 128u) << 8) | ((b & 127u) << 7)))) * 256.f;
}

template<NcKvType F>
__device__ __forceinline__ void pack(uint8_t* dst, size_t group, int lane, float x) {
    if constexpr (F == NcKvType::FP8) {
        dst[32 * group + lane] = encode_fp8(x);
    } else {
        constexpr bool q8 = F == NcKvType::Q8_0;
        dst += group * (q8 ? 34 : 18);
        // Sanitize before the warp reduction: a bad lane must not poison
        // the other 31 values. Clip before inversion as well as FP16 storage.
        constexpr float limit = 65504.f * (q8 ? 127.f : 8.f);
        x = (__float_as_uint(x) & 0x7fffffffu) < 0x7f800000u ? fminf(limit, fmaxf(-limit, x)) : 0.f;
        float peak = q8 ? fabsf(x) : x;
        #pragma unroll
        for (int i = 16; i; i >>= 1) {
            const float peer = __shfl_xor_sync(0xffffffffu, peak, i);
            if constexpr (q8) peak = fmaxf(peak, peer);
            else if (fabsf(peer) > fabsf(peak) || (fabsf(peer) == fabsf(peak) && peer > peak)) peak = peer;
        }
        const float d = peak * (q8 ? (1.f / 127.f) : -0.125f);
        if (!lane) *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        if constexpr (q8) {
            const int q = __float2int_rn(x * (peak > 0 ? 127.f / peak : 0.f));
            dst[2 + lane] = uint8_t(max(-127, min(127, q)));
        } else {
            const int q = max(0, min(15, __float2int_rn(x * (d != 0 ? 1.f / d : 0.f) + 8.f)));
            const int hi = __shfl_down_sync(0xffffffffu, q, 16);
            if (lane < 16) dst[2 + lane] = uint8_t(q | (hi << 4));
        }
    }
}

template<NcKvType F>
static __global__ void append_kernel(const B* k, const B* v, uint8_t* kc, uint8_t* vc,
                                     int pos, int T, int dim, const int* live) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    const size_t group = (size_t(live ? *live : pos) * dim + i) / 32;
    const int lane = threadIdx.x & 31;
    pack<F>(kc, group, lane, __bfloat162float(k[i]));
    if (v) pack<F>(vc, group, lane, __bfloat162float(v[i]));
}

inline void append(NcKvType fmt, const B* k, const B* v, void* kc, void* vc, int pos, int T,
                   int dim, cudaStream_t stream, const int* live = nullptr) {
    const unsigned grid = unsigned((size_t(T) * dim + 255) / 256);
    auto* x = static_cast<uint8_t*>(kc);
    auto* y = static_cast<uint8_t*>(vc);
    if (fmt == NcKvType::FP8)
        append_kernel<NcKvType::FP8><<<grid, 256, 0, stream>>>(k, v, x, y, pos, T, dim, live);
    else if (fmt == NcKvType::Q8_0)
        append_kernel<NcKvType::Q8_0><<<grid, 256, 0, stream>>>(k, v, x, y, pos, T, dim, live);
    else if (fmt == NcKvType::Q4_0)
        append_kernel<NcKvType::Q4_0><<<grid, 256, 0, stream>>>(k, v, x, y, pos, T, dim, live);
    else std::abort();
}

template<NcKvType F>
__device__ __forceinline__ float load(const void* buf, size_t i) {
    const auto* bytes = static_cast<const uint8_t*>(buf);
    if constexpr (F == NcKvType::FP8) return decode_fp8(bytes[i]);
    constexpr bool q8 = F == NcKvType::Q8_0;
    const auto* p = bytes + (i >> 5) * (q8 ? 34 : 18);
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
    if constexpr (q8) return d * reinterpret_cast<const int8_t*>(p + 2)[i & 31];
    const int nibble = (p[2 + (i & 15)] >> ((i & 16) ? 4 : 0)) & 15;
    return d * (nibble - 8);
}

// Blocks for the index scores of T rows, a warp for each key. A graph replays the grid it was
// captured with, so a recorded step would launch a block for every four keys of --ctx, not of the
// conversation. It takes 2048 blocks a row at most, as many as 8192 keys need, and each one walks
// its share of the live keys.
inline dim3 score_grid(int keys, int T, bool recorded) {
    const int blocks = (keys + 3) / 4;
    return dim3(recorded && blocks > 2048 ? 2048 : blocks, T);
}

// Keep the original BF16 scorers (including portable WMMA) unchanged.
// For packed rows a warp reads a key once and reuses it across index heads.
template<NcKvType F>
static __global__ void score_kernel(const B* q, const B* w, const void* keys, float* scores,
                                    int pos, int stride, int heads, float scale, const int* live) {
    const int t = blockIdx.y, lane = threadIdx.x & 31, last = (live ? *live : pos) + t;
    for (int j = blockIdx.x * 4 + threadIdx.x / 32; j <= last; j += gridDim.x * 4) {
        const size_t base = size_t(j) * 128 + lane;
        const float k0 = load<F>(keys, base), k1 = load<F>(keys, base + 32);
        const float k2 = load<F>(keys, base + 64), k3 = load<F>(keys, base + 96);
        float total = 0;
        for (int h = 0; h < heads; ++h) {
            const B* a = q + (t * heads + h) * 128 + lane;
            float dot = __bfloat162float(a[0]) * k0 + __bfloat162float(a[32]) * k1
                      + __bfloat162float(a[64]) * k2 + __bfloat162float(a[96]) * k3;
            #pragma unroll
            for (int i = 16; i; i >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, i);
            if (!lane) total = fmaf(__bfloat162float(w[t * heads + h]) * scale, fmaxf(dot, 0.f), total);
        }
        if (!lane) scores[size_t(t) * stride + j] = total;
    }
}

inline void score(NcKvType fmt, const B* q, const B* w, const void* keys, float* scores, int pos,
                  int T, int stride, int heads, float scale, cudaStream_t stream, const int* live = nullptr) {
    const dim3 grid = score_grid(stride, T, live);
    if (fmt == NcKvType::FP8)
        score_kernel<NcKvType::FP8><<<grid,128,0,stream>>>(q,w,keys,scores,pos,stride,heads,scale,live);
    else if (fmt == NcKvType::Q8_0)
        score_kernel<NcKvType::Q8_0><<<grid,128,0,stream>>>(q,w,keys,scores,pos,stride,heads,scale,live);
    else if (fmt == NcKvType::Q4_0)
        score_kernel<NcKvType::Q4_0><<<grid,128,0,stream>>>(q,w,keys,scores,pos,stride,heads,scale,live);
    else std::abort();
}

#ifndef STRATA_USE_HIP
cudaError_t init_encoder();
void encode(State a, int count, cudaStream_t stream);
#endif

template<class Gpu>
bool allocate(State& a, Gpu& g, NcKvExtConfig cfg, int ctx, int chunk, std::string& err) {
    a.cfg = cfg;
    a.ring = cfg.ring_rows(ctx,chunk);
    if (!a.ring) return true;
    a.device = g.dev_id;
    a.stream = g.stream;
    a.ek = g.template dev_alloc<B>(size_t(a.ring)*512,err);
    if (!a.ek) return false;
    a.ev = a.ek + size_t(a.ring)*256;
    const int count = cfg.preview_groups(ctx,chunk);
    if (!count) return true;
#ifndef STRATA_USE_HIP
    auto rc = init_encoder();
    if (rc != cudaSuccess) { err = cudaGetErrorString(rc); return false; }
#endif
    a.pk = g.template dev_alloc<uint8_t>(count*(cfg.tile(cfg.k)+cfg.tile(cfg.v)),err);
    if (!a.pk) return false;
    a.pv = a.pk + count*cfg.tile(cfg.k);
    return true;
}

static __global__ void append_exact(State a, const B* k, const B* v, int pos) {
    const size_t dst = size_t((pos+blockIdx.x)%a.ring)*256+threadIdx.x;
    const size_t src = size_t(blockIdx.x)*256+threadIdx.x;
    a.ek[dst] = k[src];
    a.ev[dst] = v[src];
}

inline void prepare(State a, const B* k, const B* v, int pos, int rows) {
    append_exact<<<rows,256,0,a.stream>>>(a,k,v,pos);
#ifndef STRATA_USE_HIP
    const int count = a.cfg.groups(pos+rows)-a.committed_groups;
    if (count > 0) encode(a,count,a.stream);
#endif
}

inline cudaError_t retain(State& a, void* k, void* v, int end) {
    const int count = a.cfg.groups(end)-a.committed_groups;
    if (count > 0) {
        auto copy = [&](void* dst, uint8_t* src, int bits) {
            const size_t bytes = a.cfg.tile(bits);
            return cudaMemcpyAsync(static_cast<uint8_t*>(dst)+a.committed_groups*bytes,
                                   src,count*bytes,cudaMemcpyDeviceToDevice,a.stream);
        };
        auto rc = copy(k,a.pk,a.cfg.k);
        if (rc != cudaSuccess) return rc;
        rc = copy(v,a.pv,a.cfg.v);
        if (rc != cudaSuccess) return rc;
    }
    a.rewind(end);
    return cudaSuccess;
}

// The existing prefix tracker protects the immutable prefix. Only the
// suffix still needed in the original basis can be lost on ring wrap.
struct Snapshot {
    std::vector<uint16_t> data;
    cudaError_t transfer(State& a, int end, bool save) {
        const int start = a.cfg.k ? a.cfg.groups(end)*128 : std::max(0,end-a.cfg.tail);
        const int n = end-start;
        if (save) data.resize(size_t(n)*512);
        if (data.size()!=size_t(n)*512) return cudaErrorInvalidValue;
        for (int off=0;off<n;) {
            const int slot=(start+off)%a.ring, len=std::min(n-off,a.ring-slot);
            for (int side=0;side<2;++side) {
                auto* host=data.data()+(size_t(side)*n+off)*256;
                auto* dev=(side ? a.ev : a.ek)+size_t(slot)*256;
                const size_t bytes=size_t(len)*512;
                auto rc=save ? cudaMemcpyAsync(host,dev,bytes,cudaMemcpyDeviceToHost,a.stream)
                             : cudaMemcpyAsync(dev,host,bytes,cudaMemcpyHostToDevice,a.stream);
                if (rc!=cudaSuccess) return rc;
            }
            off+=len;
        }
        if (!save) a.rewind(end);
        return cudaStreamSynchronize(a.stream);
    }
};

template<class Caches>
cudaError_t commit(Caches& caches,int end) {
    int previous=-1;
    for (auto& dc:caches) {
        auto& a=dc.ext;
        if (a.cfg.groups(end)>a.committed_groups) {
            if (previous<0) {
                auto rc=cudaGetDevice(&previous);
                if (rc!=cudaSuccess) return rc;
            }
            auto rc=cudaSetDevice(a.device);
            if (rc!=cudaSuccess) return rc;
            rc=retain(a,dc.k_cache,dc.v_cache,end);
            if (rc!=cudaSuccess) return rc;
        } else a.rewind(end);
    }
    return previous<0 ? cudaSuccess : cudaSetDevice(previous);
}

#ifndef STRATA_USE_HIP
// The 32 lanes hold one 128-channel slice in at most 32 aligned words.
// Route adjacent words to each consumer, including codes spanning a word.
__device__ inline void unpack(const uint8_t* tile, int row, int bits, float* dst) {
    const int lane = threadIdx.x & 31;
    const auto* h = reinterpret_cast<const half*>(tile);
    const auto* words = reinterpret_cast<const unsigned*>(tile+768)+row*4*bits;
    if (bits==4) {
        const auto* codes=tile+768+row*64;
        const float lo=float(h[128+row]), step=float(h[256+row]);
        #pragma unroll
        for (int j=0;j<4;++j) {
            const int i=lane+32*j;
            const int code=(codes[i/2]>>(4*(lane&1)))&15;
            dst[j]=float(h[i])*(lo+step*code);
        }
        return;
    }
    const unsigned word = lane < 4*bits ? words[lane] : 0;
    const float lo = float(h[128+row]), step = float(h[256+row]);
    #pragma unroll
    for (int j=0;j<4;++j) {
        const int i = lane+32*j, bit = i*bits;
        const unsigned x = __shfl_sync(~0u,word,bit/32);
        const unsigned y = bits==8 ? 0 : __shfl_sync(~0u,word,(bit/32+1)&31);
        const unsigned code = bits==6 ? __funnelshift_r(x,y,(6*lane)&31)&63u :
                              bits==8 ? (x >> (8*(lane&3))) & 255u :
                              __funnelshift_r(x,y,bit&31)&((1u<<bits)-1);
        dst[j] = float(h[i])*(lo+step*code);
    }
}

template<NcKvType F>
static __global__ __launch_bounds__(512,2) void dual(State a, const B* q, const void* k, const void* v, const int* idx,
                            int top, int pos, B* out, float* partial, float2* ml) {
    constexpr bool rotated = F == NcKvType::KVarN;
    const int warp=threadIdx.x/32, lane=threadIdx.x%32, t=blockIdx.x, query=pos+t;
    const int cut=rotated ? max(0,query-a.cfg.tail)/128*128 : max(0,query+1-a.cfg.tail);
    const int n=idx ? top : query+1, head=t*16+warp;
    const int splits=gridDim.y, split=blockIdx.y, chunk=(n+splits-1)/splits;
    const int start=split*chunk, end=min(n,start+chunk);
    // Store each lane's four strided dimensions together for vector loads.
    __shared__ float4 keys[4][2][32], values[4][2][32];
    __shared__ int ids[256], count;
    float acc[8]={}, peak=-FLT_MAX, mass=0;
    #pragma unroll 1
    for (int pass=0;pass<(rotated ? 2 : 1);++pass) {
        const bool mixed=rotated && pass==0;
        if (mixed && !cut) continue;
        const int begin=rotated && !idx && !mixed ? max(start,cut) : start;
        const int limit=mixed && !idx ? min(end,cut) : end;
        if (begin>=limit) continue;
        float x[8];
        #pragma unroll
        for (int j=0;j<8;++j) x[j]=float(q[head*256+32*j+lane]);
        if (mixed) { transform(x); transform(x+4); }
        // Sparse top-k can interleave both bases, padding and duplicates.
        // Compact in input order so every warp processes the same keys.
        for (int first=begin;first<limit;first+=256) {
            if (idx && !warp) {
                int size=0;
                for (int i=first;i<min(first+256,end);i+=32) {
                    const int p=i+lane<end ? idx[t*top+i+lane] : -1;
                    const bool take=p>=0 && p<=query && (!rotated || (p<cut)==mixed);
                    const unsigned mask=__ballot_sync(~0u,take);
                    if (take) ids[size+__popc(mask&((1u<<lane)-1))]=p;
                    size+=__popc(mask);
                }
                if (!lane) count=size;
            }
            if (idx) __syncthreads();
            const int len=idx ? count : min(256,limit-first);
            // Empty batches lack the row barrier protecting count from reuse.
            if (!len) __syncthreads();
            for (int base=0;base<len;base+=4) {
                const int row=(warp/2)&3, offset=(warp&1)*128;
                float dst[4];
                const void* src=warp<8 ? k : v;
                if (base+row<len) {
                    const int p=idx ? ids[base+row] : first+base+row;
                    if (rotated ? !mixed : p>=cut) {
                        const B* ring=warp<8 ? a.ek : a.ev;
                        #pragma unroll
                        for (int j=0;j<4;++j) dst[j]=float(ring[size_t(p%a.ring)*256+offset+lane+32*j]);
                    } else if constexpr (rotated) {
                        const int bits=warp<8 ? a.cfg.k : a.cfg.v;
                        const int group=p/128;
                        const bool old=group<a.committed_groups;
                        const uint8_t* pool=old ? static_cast<const uint8_t*>(src) : (warp<8 ? a.pk : a.pv);
                        const int bytes=768+2048*bits;
                        const auto tile=pool+size_t(old ? group : group-a.committed_groups)*2*bytes;
                        unpack(tile+(warp&1)*bytes,p%128,bits,dst);
                    } else {
                        #pragma unroll
                        for (int j=0;j<4;++j) dst[j]=load<F>(src,size_t(p)*256+offset+lane+32*j);
                    }
                    (warp<8 ? keys : values)[row][warp&1][lane]=make_float4(dst[0],dst[1],dst[2],dst[3]);
                }
                __syncthreads();
                #pragma unroll 1
                for (int b=0;b<min(4,len-base);++b) {
                    float dot=0;
                    #pragma unroll
                    for (int j=0;j<8;j+=4) {
                        const float4 key=keys[b][j/4][lane];
                        dot+=x[j]*key.x;
                        dot+=x[j+1]*key.y;
                        dot+=x[j+2]*key.z;
                        dot+=x[j+3]*key.w;
                    }
                    #pragma unroll
                    for (int d=16;d;d/=2) dot+=__shfl_xor_sync(~0u,dot,d);
                    dot*=0.0625f;
                    const float next=fmaxf(peak,dot), keep=expf(peak-next), w=expf(dot-next);
                    mass=mass*keep+w;
                    peak=next;
                    #pragma unroll
                    for (int j=0;j<8;j+=4) {
                        const float4 val=values[b][j/4][lane];
                        acc[j]=acc[j]*keep+w*val.x;
                        acc[j+1]=acc[j+1]*keep+w*val.y;
                        acc[j+2]=acc[j+2]*keep+w*val.z;
                        acc[j+3]=acc[j+3]*keep+w*val.w;
                    }
                }
                __syncthreads();
            }
        }
        // Invert the unnormalized numerator once, then continue the same
        // online softmax in the original basis for the exact tail.
        if (mixed) { transform(acc); transform(acc+4); }
    }
    const int slot=head*splits+split;
    if (splits>1 && !lane) ml[slot]=make_float2(peak,mass);
    #pragma unroll
    for (int j=0;j<8;++j) {
        const float sum=acc[j];
        if (splits>1) partial[slot*256+32*j+lane]=sum;
        else out[head*256+32*j+lane]=B(mass ? sum/mass : 0.f);
    }
}

static __global__ void merge_dual(B* out, const float* partial, const float2* ml) {
    // Match the reduction order of the portable fused Q8 merge.
    const int start=blockIdx.x*split_count;
    float peak=-FLT_MAX, mass=0, sum=0;
    for (int i=start;i<start+split_count;++i) peak=fmaxf(peak,ml[i].x);
    // Each warp reads adjacent dimensions. Issue several splits together.
    #pragma unroll 8
    for (int i=start;i<start+split_count;++i) {
        const float value=partial[i*256+threadIdx.x];
        const float2 s=ml[i];
        if (!s.y) continue;
        const float w=expf(s.x-peak);
        sum=fmaf(value,w,sum);
        mass=fmaf(s.y,w,mass);
    }
    out[blockIdx.x*256+threadIdx.x]=B(mass ? sum/mass : 0.f);
}
#endif

inline void attention(NcKvType fmt, State a, const B* q, const void* k, const void* v,
                      const int* idx, int top, int pos, int rows, B* out, float* partial, float* stats,
                      bool external_merge=false) {
#ifndef STRATA_USE_HIP
    const int splits=rows<=split_rows ? split_count : 1;
    auto* ml=reinterpret_cast<float2*>(stats);
    auto launch=[&](auto f) {
        dual<decltype(f)::value><<<dim3(rows,splits),512,0,a.stream>>>(a,q,k,v,idx,top,pos,out,partial,ml);
    };
    switch (fmt) {
        case NcKvType::KVarN: launch(std::integral_constant<NcKvType,NcKvType::KVarN>{}); break;
        case NcKvType::FP8: launch(std::integral_constant<NcKvType,NcKvType::FP8>{}); break;
        case NcKvType::Q8_0: launch(std::integral_constant<NcKvType,NcKvType::Q8_0>{}); break;
        case NcKvType::Q4_0: launch(std::integral_constant<NcKvType,NcKvType::Q4_0>{}); break;
        default: std::abort();
    }
    if (splits>1 && !external_merge) merge_dual<<<rows*16,256,0,a.stream>>>(out,partial,ml);
#else
    std::abort();
#endif
}
#endif
} // namespace strata::nemochonk::nc_kv
