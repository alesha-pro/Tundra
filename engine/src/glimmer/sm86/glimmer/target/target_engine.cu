#include "target_engine.hpp"
#include <stdexcept>
#include "glimmer/kernels/attn_int8.cuh"
#include "glimmer/kernels/norm_internal.cuh"
namespace glimmer::target {
void prefill_attention(Cache,int,int,Workspace&,Quant,cudaStream_t);
__global__ void start(State *s,int m,int cap) {
    if(s->error || s->pending || s->pos<0 || s->pos>cap-m) {
        s->error=1;
        return;
    }
    s->pending=m;
    s->accepted=0;
}
__global__ void advance(State *s,int k,const int *ptr,bool discard) {
    if(ptr) k=*ptr;
    if(s->error || !s->pending || (!discard && (k<0 || k>=s->pending))) {
        s->error=2;
        return;
    }
    s->accepted=discard?0:k+1;
    s->pos+=s->accepted;
    s->pending=0;
}
void begin(State *s,int m,int cap,cudaStream_t stream) {
    if(m<1 || (m>16&&m!=64&&m!=128&&m!=256&&m!=512) || cap<m || cap>1048576) throw std::invalid_argument("shadow geometry");
    start<<<1,1,0,stream>>>(s,m,cap);
}
void finish(State *s,int k,const int *ptr,bool discard,cudaStream_t stream) {
    advance<<<1,1,0,stream>>>(s,k,ptr,discard);
}
Engine::Engine(Config cfg,Workspace buffers,Linear &l):c(cfg),w(buffers),linear(l) {
    if((!(c.gathered_tp&&c.heads==0) && c.heads!=8 && c.heads!=16 && c.heads!=32) ||
       (c.phase!=0 && c.phase!=128) || c.ffn<256 || c.ffn>19968 || c.ffn%128 ||
       (c.chunk!=256 && c.chunk!=512 && c.chunk!=1024) ||
       !w.z.amax || !w.z.sum || !w.z.a || !w.z.scale)
        throw std::invalid_argument("target configuration");
    init_attention();
}
// SUM and the residual update are complete on every rank. Replace the
// following RMSNorm and its quantized input locally, before copying taps.
__global__ void project_row(B* res,const float* direction,float scale,
                            const B* gain,B* out,Quant z,bool final) {
    constexpr int n=hidden/512;
    B x[n];
    float v[n],dot=0;
    int t=threadIdx.x;
    B* row=res+blockIdx.x*hidden;
    #pragma unroll
    for(int j=0;j<n;j++){
        int k=t+j*512;
        x[j]=row[k];
        v[j]=direction[k];
        dot=fmaf(float(x[j]),v[j],dot);
    }
    float factor=scale*reduce<false>(dot);
    float sum=0;
    #pragma unroll
    for(int j=0;j<n;j++){
        x[j]=B(fmaf(-factor,v[j],float(x[j])));
        row[t+j*512]=x[j];
        sum+=float(x[j])*float(x[j]);
    }
    float inv=1.f/sqrtf(reduce<false>(sum)/hidden+1e-5f);
    #pragma unroll
    for(int j=0;j<n;j++){
        float g=float(B(float(gain[t+j*512])+(final?0.f:1.f)));
        x[j]=B(float(x[j])*inv*g);
    }
    emit(x,hidden,out,z);
}
// Strictly-additive post-FFN residual step (`r_l <- BF16(r_l + BF16(alpha * v_l))`)
// with CUDA-graph-safe runtime device scale. Zero writes when alpha == 0.0f.
__global__ void add_row(B* res,const float* direction,const float* scales,bool broadcast,
                        const B* gain,B* out,Quant z,bool final) {
    const float alpha=broadcast?scales[0]:scales[blockIdx.x];
    if(alpha==0.f) return;
    constexpr int n=hidden/512;
    B x[n];
    float sum=0.f;
    const int t=threadIdx.x;
    B* row=res+size_t(blockIdx.x)*hidden;
    #pragma unroll
    for(int j=0;j<n;j++){
        const int k=t+j*512;
        const B delta=B(alpha*direction[k]);
        x[j]=B(float(row[k])+float(delta));
        row[k]=x[j];
        sum+=float(x[j])*float(x[j]);
    }
    const float inv=1.f/sqrtf(reduce<false>(sum)/hidden+1e-5f);
    #pragma unroll
    for(int j=0;j<n;j++){
        const float g=float(B(float(gain[t+j*512])+(final?0.f:1.f)));
        x[j]=B(float(x[j])*inv*g);
    }
    emit(x,hidden,out,z);
}
void steer_prefill_residual(int m,int layer,const Config& c,B* res,const B* gain,
                            B* out,Quant z,bool final_layer,cudaStream_t s) {
    if(c.directions && layer>=c.first && layer<=c.last)
        project_row<<<m,512,0,s>>>(res,c.directions+size_t(layer-1)*hidden,c.scale,
                                   gain,out,z,final_layer);
    if(c.add_directions && ((c.add_layer_mask >> layer) & 1ULL) && c.add_prefill_scale)
        add_row<<<m,512,0,s>>>(res,c.add_directions+size_t(layer)*hidden,c.add_prefill_scale,
                               true,gain,out,z,final_layer);
}
void Engine::shadow(int m,cudaStream_t s,bool output,bool is_prefill,const draft::TreePlan *tree) {
    begin(w.state,m,c.bucket,s);
    w.z.phase=0;
    Quant none{};
    const bool no_row=c.no_row_quant&&!(c.wide_a8&&m>128);
    auto normalize=[&](Op op,const B* post,const B* pre,bool last){
        auto q=c.no_quant?none:w.z;
        if(!linear.sum_norm(op,m,w,post,pre,q,last,s))
            norm(m,w.res,w.branch,post,pre,w.x,q,last,s);
    };
    if(c.first_layer)linear.boundary(m,w,output,false);
    norm(m,w.res,nullptr,nullptr,c.layers[c.first_layer].input,w.x,c.no_quant?none:w.z,false,s);
    for(int i=c.first_layer;i<c.end_layer;i++) {
        auto a=c.layers[i];
        Cache kv{w.keys[i],w.values[i],&w.state->pos,c.bucket,c.heads,i%4==3,&w.state->error,w.wide_kv,w.cells};
        kv.fine=w.fine;
        kv.fmt=w.kv_fmt;
        kv.shadow_k=tree?w.shadow_keys[i]:nullptr;
        kv.shadow_v=tree?w.shadow_values[i]:nullptr;
        kv.tree=tree;
        linear.project(Op::qkvg,i,m,hidden,w,s);
        linear.mark("attn");
        bool tp=(!c.gathered_tp)&&(c.heads<32);
        Quant local{};
        local.amax=w.z.amax;
        Quant z=no_row?none:(tp?local:w.z);
        bool stop=w.split8&&!output&&i==51;
        if(c.gathered_tp&&c.heads==0){
            if(stop)return;
            linear.gather(m,w,Means{nullptr,0,0,0,true},s);
        }else if(w.split8)
            attention8({w.keys[i],kv.pos,kv.error,c.heads,c.bucket,kv.global?w.split8:256,kv.global,w.packed&&kv.global,0,tree?w.shadow_keys[i]:nullptr,tree},
                       m,w.q,w.k,w.v,w.gate,stop?nullptr:w.x,reinterpret_cast<Mean*>(w.partial),w.cells,s,
                       [&](const Means& p){return linear.gather(m,w,p,s);});
        else if(m>128)prefill_attention(kv,m,c.chunk,w,z,s);
        else{
            prepare(kv,m,w.q,w.k,w.v,s);
            attention(kv,m,c.chunk,w.q,w.gate,w.x,w.partial,z,s);
        }
        linear.mark("verify");
        if(stop)break;
        if(tp&&!no_row) {
            linear.maximum(Op::o,m,w.z.amax,s);
            quantize(m,c.heads*128,w.x,w.z,s);
        }
        linear.project(Op::o,i,m,c.gathered_tp?4096:c.heads*128,w,s);
        normalize(Op::o,a.post_attn,a.pre_ffn,false);
        linear.project(Op::gate_up,i,m,hidden,w,s);
        w.z.phase=c.phase;
        tp=(!c.gathered_tp)&&(c.ffn<19968);
        bool fused=(!c.gathered_tp)&&((c.fused&&m>=3)||(c.fast_swiglu&&m>16));
        if(!c.gathered_tp){
            if(fused){
                std::swap(w.x,w.g);
                if(!no_row)quantize_local(m,c.ffn,w.x,tp?local:w.z,s);
            }else swiglu(m,c.ffn,w.g,w.up,w.x,no_row?none:(tp?local:w.z),s);
            if(tp&&!no_row) {
                linear.maximum(Op::down,m,w.z.amax,s);
                quantize(m,c.ffn,w.x,w.z,s);
            }
        }
        linear.project(Op::down,i,m,c.gathered_tp?19968:c.ffn,w,s);
        if(fused)std::swap(w.x,w.g);
        w.z.phase=0;
        bool last=i==51;
        const B* gain=last?c.final:c.layers[i+1].input;
        normalize(Op::down,a.post_ffn,gain,last);
        // Layer zero has no vector. direction.1 follows block index 1.
        if(c.directions && i>=c.first && i<=c.last)
            project_row<<<m,512,0,s>>>(w.res,c.directions+(i-1)*hidden,c.scale,
                                       gain,w.x,c.no_quant?none:w.z,last);
        if(c.add_directions && ((c.add_layer_mask >> i) & 1ULL)) {
            const float* scales = is_prefill ? c.add_prefill_scale : c.add_decode_scales;
            if(scales)
                add_row<<<m,512,0,s>>>(w.res,c.add_directions+size_t(i)*hidden,
                                       scales,is_prefill,gain,w.x,c.no_quant?none:w.z,last);
        }
        // The next reader and DFlash taps must see the same steered row.
        if(c.residual && c.residual(c.user,i,w.res,m,s))
            norm(m,w.res,nullptr,nullptr,gain,w.x,c.no_quant?none:w.z,last,s);
        if(i%12==1) {
            auto e=cudaMemcpyAsync(w.taps+(i/12)*(m>16?m:16)*hidden,w.res,m*hidden*sizeof(B),
                                   cudaMemcpyDeviceToDevice,s);
            if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        }
    }
    if(c.end_layer<52)linear.boundary(m,w,output,false);
    if(c.first_layer||c.end_layer<52)linear.boundary(m,w,output,true);
    if(!w.split8||output)linear.project(Op::head,52,m,hidden,w,s);
}
void Engine::commit_tree(const int *committed_count,const int8_t *path_indices,
                         const int *commit_k,cudaStream_t s) {
    if(c.heads>0) {
        const int groups=c.heads==32?2:1;
        if(w.split8) {
            commit_tree_kv_split8(w.d_keys,w.d_shadow_keys,&w.state->pos,&w.state->error,
                                  committed_count,path_indices,groups,w.packed,s);
        } else {
            const KvFormat fmt=w.kv_fmt!=KvFormat::Q4?w.kv_fmt:(w.wide_kv?KvFormat::Int8:KvFormat::Q4);
            commit_tree_kv_regular(w.d_keys,w.d_values,w.d_shadow_keys,w.d_shadow_values,
                                   &w.state->pos,&w.state->error,committed_count,path_indices,
                                   groups,fmt,s);
        }
    }
    finish(w.state,0,commit_k,false,s);
}
void Engine::commit(const int *k,cudaStream_t s) {finish(w.state,0,k,false,s);}
void Engine::commit(int k,cudaStream_t s) {finish(w.state,k,nullptr,false,s);}
void Engine::rollback(cudaStream_t s) {finish(w.state,0,nullptr,true,s);}
}
