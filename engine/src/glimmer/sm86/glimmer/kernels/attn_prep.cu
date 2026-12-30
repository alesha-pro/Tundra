#include "attn_prep.cuh"
#include "strata/kernels/rope_q64.hpp"

namespace glimmer::target {
// One group per warp invocation. No reciprocal approximation or FMA
// across the two rounding boundaries of the fractional offset.
__device__ void pack(KV32 &dst,float x) {
    float lo=x,hi=x;
    for(int d=16;d;d>>=1) {
        lo=fminf(lo,__shfl_xor_sync(~0u,lo,d));
        hi=fmaxf(hi,__shfl_xor_sync(~0u,hi,d));
    }
    half s=__float2half_rn(fmaxf((hi>lo?hi-lo:fabsf(hi))*(1.f/15),0x1p-24f));
    half o=__float2half_rn(__fdiv_rn(lo,float(s)));
    int a=min(15,max(0,__float2int_rn(__fdiv_rn(x,float(s))-float(o))));
    int b=__shfl_xor_sync(~0u,a,1);
    int l=threadIdx.x%32;
    if(!(l&1)) dst.bits[l/2]=a|(b<<4);
    if(!l) {dst.scale=s; dst.offset=o;}
}
__device__ void pack(KV32x8 &dst,float x) {
    float lo=x,hi=x;
    for(int d=16;d;d>>=1) {
        lo=fminf(lo,__shfl_xor_sync(~0u,lo,d));
        hi=fmaxf(hi,__shfl_xor_sync(~0u,hi,d));
    }
    half s=__float2half_rn(fmaxf((hi>lo?hi-lo:fabsf(hi))*(1.f/255),0x1p-24f));
    half o=__float2half_rn(__fdiv_rn(lo,float(s)));
    int l=threadIdx.x%32;
    dst.bits[l]=min(255,max(0,__float2int_rn(__fdiv_rn(x,float(s))-float(o))));
    if(!l) {dst.scale=s; dst.offset=o;}
}
// Four independent heads per CTA. Fold D=128 in the original 64,32,...,1 order
// and rotate paired halves from registers without a CTA barrier.
template<bool Global,bool Q64=false>
__global__ void prep(Cache c,B *q,const B *k,const B *v){
    int r=blockIdx.y,l=threadIdx.x%32,warp=threadIdx.x/32;
    int h=4*blockIdx.x+warp;
    if(c.error&&*c.error)return;
    const bool is_tree=c.tree!=nullptr;
    int t=*c.pos+(is_tree?int(c.tree->depth[r]):r);
    // Each global KV warp packs exactly one group. Share the four
    // squares per lane, preserving the 64,32,... reduction order.
    if constexpr(Global){
        if(blockIdx.x>=c.heads/4){
            int i=blockIdx.x-c.heads/4;
            int src=(r*c.kv()+i)*128+threadIdx.x;
            __shared__ float squares[128];
            float x=float(k[src]);
            squares[threadIdx.x]=x*x;
            __syncthreads();
            float z=(squares[l]+squares[l+64])+(squares[l+32]+squares[l+96]);
            #pragma unroll
            for(int d=16;d;d>>=1)z+=__shfl_xor_sync(~0u,z,d);
            void* dk_base=is_tree?c.shadow_k:c.k;
            void* dv_base=is_tree?c.shadow_v:c.v;
            int head_idx=is_tree?(r*c.kv()+i):c.index(t,i);
            int dst=head_idx*4+warp;
            float key=float(B(x*(1.f/sqrtf(z*(1.f/128)+1e-5f)))),value=float(v[src]);
            const KvFormat fmt=c.resolved_fmt();
            if(fmt==KvFormat::Bf16){
                static_cast<B*>(dk_base)[head_idx*128+threadIdx.x]=B(key);
                static_cast<B*>(dv_base)[head_idx*128+threadIdx.x]=v[src];
            }else if(fmt==KvFormat::Fp16){
                auto sat_f16=[](float v)->half{
                    if(!(v==v))return __float2half_rn(v);
                    return __float2half_rn(fmaxf(-65504.f,fminf(65504.f,v)));
                };
                static_cast<half*>(dk_base)[head_idx*128+threadIdx.x]=sat_f16(key);
                static_cast<half*>(dv_base)[head_idx*128+threadIdx.x]=sat_f16(value);
            }else if(fmt==KvFormat::Fp8){
                __syncthreads();
                constexpr float kBf16Max=3.38953139e38f;
                auto clean_fp8=[](float v)->float{
                    if(isfinite(v))return v;
                    if(isnan(v))return 0.f;
                    return v<0.f?-kBf16Max:kBf16Max;
                };
                const float k_clean=clean_fp8(key),v_clean=clean_fp8(value);
                float km=fabsf(k_clean),vm=fabsf(v_clean);
                #pragma unroll
                for(int d=16;d;d>>=1){
                    km=fmaxf(km,__shfl_xor_sync(~0u,km,d));
                    vm=fmaxf(vm,__shfl_xor_sync(~0u,vm,d));
                }
                if(!l){squares[warp]=km;squares[4+warp]=vm;}
                __syncthreads();
                km=fmaxf(fmaxf(squares[0],squares[1]),fmaxf(squares[2],squares[3]));
                vm=fmaxf(fmaxf(squares[4],squares[5]),fmaxf(squares[6],squares[7]));
                float ks=fmaxf(km*(1.f/glimmer::kFp8E4M3Max),1e-30f);
                float vs=fmaxf(vm*(1.f/glimmer::kFp8E4M3Max),1e-30f);
                if(!isfinite(ks))ks=kBf16Max*(1.f/glimmer::kFp8E4M3Max);
                if(!isfinite(vs))vs=kBf16Max*(1.f/glimmer::kFp8E4M3Max);
                auto& dk=static_cast<KV128Fp8*>(dk_base)[head_idx];
                auto& dv=static_cast<KV128Fp8*>(dv_base)[head_idx];
                dk.bits[threadIdx.x]=glimmer::fp8_e4m3_from_f32(__fdiv_rn(k_clean,ks));
                dv.bits[threadIdx.x]=glimmer::fp8_e4m3_from_f32(__fdiv_rn(v_clean,vs));
                if(!threadIdx.x){dk.scale=ks;dv.scale=vs;}
            }else if(fmt==KvFormat::Int8){
                pack(((KV32x8*)dk_base)[dst],key);
                pack(((KV32x8*)dv_base)[dst],value);
            }else{
                pack(((KV32*)dk_base)[dst],key);
                pack(((KV32*)dv_base)[dst],value);
            }
            return;
        }
    }
    if(h>=c.heads+c.kv())return;
    bool query=Global||h<c.heads;
    int idx=(r*c.kv()+h-c.heads)*128+l;
    int qi=(r*c.heads+h)*128+l;
    float a[4],sq[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        a[j]=float(query?q[qi+32*j]:k[idx+32*j]);
        sq[j]=__fmul_rn(a[j],a[j]);
    }
    float z=(sq[0]+sq[2])+(sq[1]+sq[3]);
    #pragma unroll
    for(int d=16;d;d>>=1)z+=__shfl_xor_sync(~0u,z,d);
    float inv=1.f/sqrtf(z*(1.f/128)+1e-5f);
    #pragma unroll
    for(int j=0;j<4;j++){
        a[j]=float(B(a[j]*inv));
        if(query)a[j]=float(B(a[j]*3.87f));
    }
    if constexpr(!Global){
        #pragma unroll
        for(int j=0;j<2;j++){
            float sn,cs;
            if constexpr(Q64){
                namespace q64 = strata::kernels::rope_q64;
                q64::rotate(q64::glimmer[l+j*32],t,cs,sn);
            }else{
                float angle=t*(1.f/powf(500000.f,(l+j*32)/64.f));
                sincosf(angle,&sn,&cs);
            }
            float x=a[j],y=a[j+2];
            a[j]=__fmul_rn(x,cs)-__fmul_rn(y,sn);
            a[j+2]=__fmul_rn(y,cs)+__fmul_rn(x,sn);
        }
    }
    if(query){
        #pragma unroll
        for(int j=0;j<4;j++)q[qi+32*j]=B(a[j]);
    }else{
        B* dk_base=static_cast<B*>(is_tree?c.shadow_k:c.k);
        B* dv_base=static_cast<B*>(is_tree?c.shadow_v:c.v);
        int dst=is_tree?(r*c.kv()+h-c.heads):c.index(t,h-c.heads);
        #pragma unroll
        for(int j=0;j<4;j++){
            dk_base[dst*128+l+32*j]=B(a[j]);
            dv_base[dst*128+l+32*j]=v[idx+32*j];
        }
    }
}
__global__ void commit_tree_kv_regular_kernel(
    void *const *dst_k,void *const *dst_v,
    void *const *src_k,void *const *src_v,
    const int *target_pos,const int *target_error,
    const int *committed_count,const int8_t *path_indices,
    int kv_heads,KvFormat global_fmt){
    if((target_error&&*target_error)||!committed_count)return;
    const int count=*committed_count;
    if(count<=0)return;
    const int layer=blockIdx.x;
    const bool is_global=(layer%4==3);
    const size_t head_bytes=is_global?kv_global_head_bytes(global_fmt):size_t(256);
    const size_t row_words=(size_t(kv_heads)*head_bytes)>>2;
    const int p0=*target_pos;
    const int tid=threadIdx.x;
    const bool is_v=tid>=128;
    const int w=is_v?(tid-128):tid;
    if(size_t(w)>=row_words)return;
    auto* dst=static_cast<uint32_t*>(is_v?dst_v[layer]:dst_k[layer]);
    const auto* src=static_cast<const uint32_t*>(is_v?src_v[layer]:src_k[layer]);
    for(int k=0;k<count;++k){
        const int src_r=int(path_indices[k]);
        const int dst_slot=is_global?(p0+k):((p0+k)%ring);
        dst[size_t(dst_slot)*row_words+w]=src[size_t(src_r)*row_words+w];
    }
}
void prepare(Cache c,int rows,B *q,const B *k,const B *v,cudaStream_t stream){
    dim3 grid(c.heads/4+(c.global?c.kv():1),rows);
    if(c.global)prep<true><<<grid,128,0,stream>>>(c,q,k,v);
    else if(strata::kernels::rope_q64::enabled())prep<false,true><<<grid,128,0,stream>>>(c,q,k,v);
    else prep<false><<<grid,128,0,stream>>>(c,q,k,v);
}
void commit_tree_kv_regular(void *const *dst_k,void *const *dst_v,
                            void *const *src_k,void *const *src_v,
                            const int *target_pos,const int *target_error,
                            const int *committed_count,const int8_t *path_indices,
                            int kv_heads,KvFormat global_fmt,cudaStream_t stream){
    commit_tree_kv_regular_kernel<<<52,256,0,stream>>>(
        dst_k,dst_v,src_k,src_v,target_pos,target_error,
        committed_count,path_indices,kv_heads,global_fmt);
}
}
