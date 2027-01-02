// SPDX-License-Identifier: MIT
#include "frost_parallel.hpp"
#define STRATA_Q81_FASTMATH_DIV
#include "strata/kernels/q8_1_finite.hpp"
#undef STRATA_Q81_FASTMATH_DIV
#include "strata/kernels/vhead_bitplane.hpp"
#include "frost_candidates.cuh"
#include "frost_recurrent.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/dflash2.hpp"

#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/prefill/kernels.hpp"
#include "../../../downstream/pr_harvest/hc_q8_bigblk.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/tp/comm.hpp"
#include "tundra/parallel/shard_plan.hpp"
#include "tundra/parallel/transport.hpp"
#include <cuda_bf16.h>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::prefill {
void gdn_local_prompt(float*,const float*,const float*,const float*,const float*,const float*,const float*,
                      const float*,float*,float*,float*,float*,uint16_t*,int,int,void*,size_t,void*);
}
namespace tundra::frost {
const void* decode_codebook();
const void* prompt_codebook();
namespace {
using namespace strata::kernels;
using strata::tp::Restore;
using strata::tp::check;
using strata::core::ExpertCache;
using parallel::Axis;
namespace pf = strata::prefill::fused;
constexpr int H=2048, F=256, E=256, K=8, Layers=40, Chunk=256;

template<class T> struct Buffer {
    T* ptr{};
    Buffer() = default;
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void reset() noexcept { if(ptr) { cudaFree(ptr); ptr=nullptr; } }
    ~Buffer() { reset(); }
    void alloc(size_t count) {
        if(ptr) throw std::runtime_error("TP buffer already allocated");
        check(cudaMalloc(&ptr,count*sizeof(T)),"allocate TP buffer");
    }
    void load(const void* data,size_t count) {
        alloc(count);
        check(cudaMemcpy(ptr,data,count*sizeof(T),cudaMemcpyHostToDevice),"load TP tensor");
    }
};
void local(const void* ptr,int device) {
    cudaPointerAttributes attr{};
    check(cudaPointerGetAttributes(&attr,ptr),"TP ownership");
    if (attr.type!=cudaMemoryTypeDevice || attr.device!=device || attr.devicePointer!=ptr)
        throw std::runtime_error("FROST weight is not local to its rank");
}

struct Layer {
    pf::Batch batch{};
    NativeExpertLayout geom{};
    Buffer<unsigned long long> ptr;
    Buffer<uint8_t> gate,up,down;
    Buffer<uint8_t> mixer,projection;
    Buffer<float> norm,conv;
};
struct Routes {
    unsigned long long ptr[64];
    int count,start[65],dst[64],tok[64];
};
// Windows up to eight tokens. Compact identical experts in first-use order.
__global__ void route(const int* ids,const unsigned long long* weights,Routes* p,int n) {
    int i=threadIdx.x;
    if(i>=n) return;
    __shared__ int keys[64];
    keys[i]=ids[i];
    __syncthreads();
    int dst=0;
    for(int j=0;j<n;++j) dst+=keys[j]<keys[i] || (keys[j]==keys[i] && j<i);
    p->dst[dst]=i;
    p->tok[dst]=i/K;
    __syncthreads();
    const int id=keys[p->dst[i]];
    int group=0;
    for(int j=1;j<=i;++j) group+=keys[p->dst[j-1]]!=keys[p->dst[j]];
    if(i==0 || keys[p->dst[i-1]]!=id) {
        p->ptr[group]=weights[id];
        p->start[group]=i;
    }
    if(i==n-1) {
        p->count=group+1;
        p->start[group+1]=n;
    }
}

__global__ void shared_gate(float* g,const float* x,const __nv_bfloat16* gate) {
    int t=blockIdx.x,i=threadIdx.x;
    float sum=0;
    for(int j=i;j<H;j+=256) {
        float v=x[t*H+j];
        sum=fmaf(float(gate[j]),v,sum);
    }
    for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
    __shared__ float part[8];
    if(i%32==0) part[i/32]=sum;
    __syncthreads();
    if(!i) {
        sum=part[0];
        for(int j=1;j<8;++j) sum+=part[j];
        g[t]=sum;
    }
}

// GDN orders V as two tiles of 16 heads (head % 16 selects Q/K).
// QSA keeps each set of eight query heads with its KV head.
__host__ __device__ int source_col(int l,int r,int j) {
#ifdef STRATA_GDN_PAIR_GROUPED
    return r*H+j;
#else
    return l%4==3 ? r*H+j : (j/1024)*2048+r*1024+j%1024;
#endif
}
__global__ void reference_sum(const float* a,const float* b,float* dst,bool fp32) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    auto round=[&](float x) { return fp32?x:float(__float2bfloat16_rn(x)); };
    dst[j]=round(__fadd_rn(round(a[j]),round(b[j])));
}

constexpr int kvdim=256;
constexpr int state_size=128*16*128;
// Peer convolutions consume the local QKV projection. Their history is
// reconstructed from the canonical checkpoint only on prefix discontinuity.
__host__ __device__ int conv_channel(int j,bool split,int rank=1) {
    if (!split) return j;
    return j<2048?(j/1024)*2048+rank*1024+j%1024:4096+source_col(0,rank,j-2048);
}
__global__ void unpack_gdn(const float* data,float* qkv,float* z,int width,int rows) {
    int i=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
    qkv[t*width+i]=t<rows?data[t*(width*3/2)+i]:0;
    if (i<width/2) z[t*(width/2)+i]=t<rows?data[t*(width*3/2)+width+i]:0;
}

// Both replicas use identical head order and the same selected indices.
// The root maintains the checkpoint and router. Only a divergence is
// reported to the host, after synchronization outside the graph.
__global__ void validate_replica(const float* a,const float* b,float* out,int* fault,int layer) {
    int j=blockIdx.x*256+threadIdx.x;
    if (__float_as_uint(a[j])!=__float_as_uint(b[j]) && atomicCAS(fault,0,layer+1)==0) {
        fault[1]=j;
        fault[2]=__float_as_int(a[j]);
        fault[3]=__float_as_int(b[j]);
    }
    out[j]=a[j];
}
// Preserve the exact local argmax, including its non-finite flag. A
// negative ID marks a failed score so the root guard can reject the row.
__global__ void top_one(const unsigned long long* winners,const int* ids,const unsigned* bad,
                        Candidate* out,int offset,int n) {
    int t=threadIdx.x;
    if(t>=n) return;
    int v=int(unsigned(winners[t]>>32)^0x80000000u);
    out[t]={__int_as_float(v<0?v^0x7fffffff:v),bad[t]?-1:ids[t]+offset};
}
__global__ void emit_one(const Candidate* root,const Candidate* peer,float* y,int n,int vocab) {
    int t=threadIdx.x;
    if(t>=n) return;
    auto a=root[t],b=peer[t];
    y+=t*vocab;
    if(a.id<0 || b.id<0) y[0]=CUDART_NAN_F;
    else {
        auto winner=a.score>=b.score?a:b;
        y[winner.id]=winner.score;
    }
}
// Each local head is exactly one CTA. Match the native fast-math
// gate and Q8_1 warp reduction, including finite scale/sum handling.
struct GateBlock {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(GateBlock)==36);
__global__ void qsa_gate_quant(const float* a,const float* q,GateBlock* dst) {
    const int i=blockIdx.x*256+threadIdx.x;
    const float gate=q[blockIdx.x*512+256+threadIdx.x];
    const float value=a[i]*__fdividef(1.f,1.f+__expf(-gate));
    float peak=fabsf(value),sum=value;
#pragma unroll
    for(int j=16;j;j>>=1) {
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,j));
        sum+=__shfl_xor_sync(0xffffffffu,sum,j);
    }
    const float d=q8_1_finite(q81_div(peak,127.f));
    dst[i/32].qs[i%32]=q8_1_quant(value,d,peak);
    if(i%32==0) dst[i/32].ds=q8_1_ds(d,sum);
}
struct Rank {
    int id{};
    Layer layer[Layers];
    Buffer<float> inbox,result,parts,shared,gu;
    Buffer<int> slot,src;
    Buffer<uint8_t> group,xa,ha,xq,hq;
    Buffer<Routes> routes;
    Buffer<int> resident;
    const uint8_t* cache_base{};
    strata::tp::Worker aux;
    void prepare(int device,int rows) {
        id=device;
        aux.open(device);
        inbox.alloc(8*limit*2);
        result.alloc(Chunk*H);
        parts.alloc(Chunk*K*H);
        shared.alloc(Chunk*H);
        gu.alloc(Chunk*2*F);
        slot.alloc(rows*K);
        src.alloc(rows*K);
        group.alloc(pf::group_bytes(rows*K,E));
        xa.alloc(pf::act_bytes(rows,H));
        ha.alloc(pf::act_bytes(rows*K,F));
        xq.alloc(Chunk*H/32*36);
        hq.alloc(Chunk*F/32*36);
        routes.alloc(1);
    }
    cudaStream_t branch(cudaStream_t main) {
        check(cudaEventRecord(aux.ready,main),"local input");
        check(cudaStreamWaitEvent(aux.stream,aux.ready,0),"local start");
        return aux.stream;
    }
    void finish() { check(cudaEventRecord(aux.done,aux.stream),"local finish"); }
    void join(cudaStream_t main) { check(cudaStreamWaitEvent(main,aux.done,0),"local join"); }
    void start_shared(int l,int n,cudaStream_t main) {
        // This branch only reads xq. Its activations occupy the start of gu,
        // disjoint from the concurrent routed experts' scratch.
        auto s=branch(main);
        const auto& w=layer[l];
        if(!native_mmvq_pair(8,w.gate.ptr,w.up.ptr,xq.ptr,gu.ptr,gu.ptr+n*F,H,F,n,s)) {
            native_mmvq(8,w.gate.ptr,xq.ptr,gu.ptr,H,F,n,s);
            native_mmvq(8,w.up.ptr,xq.ptr,gu.ptr+n*F,H,F,n,s);
        }
        native_swiglu_quantize_q8_1(gu.ptr,gu.ptr+n*F,hq.ptr,F*n,1,s);
        native_mmvq(8,w.down.ptr,hq.ptr,shared.ptr,F,H,n,s);

        finish();
    }
    void routed(int l,int n,const float* logits,int* ids,float* prob,const float* scalar,cudaStream_t s) {
        const auto& w=layer[l];
        const auto& a=w.geom;
#ifdef STRATA_Q4_OPT
        if(resident.ptr) {
            // This scratch is shared with prefill and head selection, neither
            // of which is active during a routed decode. Match resident_plan's
            // counts[4], starts[cap+1], dst[cap], tok[cap], aligned pointers.
            constexpr int cap=8*K,ptr_offset=(4+cap+1+2*cap+1)&~1;
            static_assert(ptr_offset+4*cap+cap+1<=2048*K);
            int* plan=slot.ptr;
            route_and_plan_256x8(logits,ids,prob,n,resident.ptr,cache_base,w.ptr.ptr,0,plan,cap,s);
            const auto* ptr=reinterpret_cast<const unsigned long long*>(plan+ptr_offset);
            int* start=plan+4;
            int* dst=start+cap+1;
            native_expert_grouped(a,ptr,start,plan,dst,dst+cap,n*K,n*K,
                                  xq.ptr,gu.ptr+2*n*F,parts.ptr,s);
        } else
#endif
        {
            if(!router_top10_variant(logits,n,E,K,ids,prob,s,1))
                throw std::runtime_error("TP top-8 routing failed");
            if(n<1 || n*K>64)
                throw std::invalid_argument("TP routed batch exceeds 64 entries");
            Routes* m=routes.ptr;
            route<<<1,n*K,0,s>>>(ids,w.ptr.ptr,m,n*K);
            check(cudaGetLastError(),"TP route");
            native_expert_grouped(a,m->ptr,m->start,&m->count,m->dst,m->tok,n*K,n*K,
                                  xq.ptr,gu.ptr+2*n*F,parts.ptr,s);
        }
        join(s);
        native_moe_combine_multi_hits_gated(parts.ptr,prob,shared.ptr,scalar,result.ptr,H,K,n,s);
    }
};

void load_rank(int id,int device,const strata::GgufModel& model,Rank& rank,ExpertCache& cache,bool mixer,int capacity,int begin,int end) {
    check(cudaSetDevice(device),"select FROST rank");
    local(decode_codebook(),device);
    local(prompt_codebook(),device);
    rank.prepare(device,capacity);
#ifdef STRATA_Q4_OPT
    if(!option("TUNDRA_TP_SPLIT_ROUTE") && route_and_plan_256x8_supported()) {
        // The per-layer offset table maps expert ordinal to its verified
        // local slot. The cache may use nonuniform offsets.
        int ids[E];
        for(int e=0;e<E;++e) ids[e]=e;
        rank.resident.load(ids,E);
        rank.cache_base=cache.device_slot(0);
        local(rank.cache_base,device);
        local(rank.resident.ptr,device);
    }
#endif
    std::string error;
    for(int l=begin;l<end;++l) {
        auto& w=rank.layer[l];
        auto tensor=[&](const char* key,int rows,int cols,bool experts) {
            size_t index=0;
            const auto name="blk."+std::to_string(l)+"."+key+".weight";
            auto* t=model.find(name,&index);
            std::vector<uint64_t> shape{uint64_t(cols),uint64_t(rows)};
            if(experts) shape.push_back(E);
            if(!t || !model.in_bounds(*t,index) || t->shape!=shape ||
               !(experts?known(t->type):t->type==8))
                throw std::runtime_error("invalid FROST TP tensor "+name);
            return std::pair{int(t->type),model.shard(index).tensor_data(*t)};
        };
        auto gate=tensor("ffn_gate_exps",512,H,true);
        auto up=tensor("ffn_up_exps",512,H,true);
        auto down=tensor("ffn_down_exps",H,512,true);
        if(gate.first!=up.first) throw std::runtime_error("asymmetric TP gate");
        auto& a=w.geom;
        a=native_expert_layout(gate.first,down.first,H,F);
        auto slice=[&](auto t,int e,bool output,uint8_t* dest,size_t size) {
            int rows=output?512:H,cols=output?H:512;
            const auto axis=output?Axis::ColumnParallel:Axis::RowParallel;
            const auto part=parallel::ShardPlan::make(t.first,rows,cols,axis,id,2);
            if(part.bytes!=size) throw std::runtime_error("invalid local expert size");
            parallel::copy_shard(dest,size,t.second+2*size*e,t.first,rows,cols,axis,part.slice);
        };
        w.batch.e1=E;
        std::vector<uint8_t> blob(a.bytes);
        std::vector<unsigned long long> pointers;
        for(int e=0;e<E;++e) {
            slice(gate,e,true,blob.data(),a.up_off);
            slice(up,e,true,blob.data()+a.up_off,a.up_off);
            slice(down,e,false,blob.data()+a.down_off,a.bytes-a.down_off);
            int slot=cache.admit(l,e);
            if(slot<0 || cache.slot_capacity(slot)<a.bytes ||
               !cache.fill_slot_blocking(slot,blob.data(),error,a.bytes) ||
               (e==0 && !cache.verify_slot(slot,blob.data(),error,a.bytes)))
                throw std::runtime_error("FROST cache fill "+error);
            auto* ptr=cache.device_slot(slot);
            local(ptr,device);
            local(ptr+a.up_off,device);
            local(ptr+a.down_off,device);
            w.batch.blob[e]=ptr;
            pointers.push_back(rank.resident.ptr ? static_cast<unsigned long long>(ptr-rank.cache_base)
                                                 : reinterpret_cast<unsigned long long>(ptr));
        }
        w.ptr.load(pointers.data(),E);
        local(w.ptr.ptr,device);
        auto shared=[&](Buffer<uint8_t>& buf,const char* name,bool output) {
            auto t=tensor(name,output?512:H,output?H:512,false);
            blob.resize(F*H/32*34);
            slice(t,0,output,blob.data(),blob.size());
            buf.load(blob.data(),blob.size());
            local(buf.ptr,device);
        };
        shared(w.gate,"ffn_gate_shexp",true);
        shared(w.up,"ffn_up_shexp",true);
        shared(w.down,"ffn_down_shexp",false);
        {
            if (l%4!=3) {
                size_t idx=0;
                auto* norm=model.find("blk."+std::to_string(l)+".ssm_norm.weight",&idx);
                if (!norm || !model.in_bounds(*norm,idx) || norm->type!=0 ||
                    norm->shape!=std::vector<uint64_t>{128})
                    throw std::runtime_error("TP GDN norm");
                w.norm.load(model.shard(idx).tensor_data(*norm),128);
                local(w.norm.ptr,device);
                {
                    const auto* c=model.find("blk."+std::to_string(l)+".ssm_conv1d.weight",&idx);
                    if (!c || !model.in_bounds(*c,idx) || c->type!=0 ||
                        c->shape!=std::vector<uint64_t>{4,8192})
                        throw std::runtime_error("TP GDN convolution");
                    const auto* src=reinterpret_cast<const float*>(model.shard(idx).tensor_data(*c));
                    const int width=mixer?4096:8192;
                    std::vector<float> data(width*4);
                    for (int j=0;j<width;++j)
                        std::memcpy(data.data()+4*j,src+4*conv_channel(j,mixer,id),4*sizeof(float));
                    w.conv.load(data.data(),data.size());
                    local(w.conv.ptr,device);
                }
            }
            // Pack whole Q8_0 rows in the exact order consumed by
            // gather_inputs. Q and K are always contiguous groups, even
            // with a tiled V layout.
            constexpr size_t pitch=H/32*34;
            blob.clear();
            auto rows=[&](const uint8_t* src,int start,int n) {
                blob.insert(blob.end(),src+start*pitch,src+(start+n)*pitch);
            };
            if (!mixer && l%4==3) {
                rows(tensor("attn_q",8192,H,false).second,0,8192);
                rows(tensor("attn_k",512,H,false).second,0,512);
                rows(tensor("attn_v",512,H,false).second,0,512);
            } else if (!mixer) {
                rows(tensor("attn_qkv",8192,H,false).second,0,8192);
                rows(tensor("attn_gate",4096,H,false).second,0,4096);
            } else if (l%4==3) {
                rows(tensor("attn_q",8192,H,false).second,id*4096,4096);
                rows(tensor("attn_k",512,H,false).second,id*256,256);
                rows(tensor("attn_v",512,H,false).second,id*256,256);
            } else {
                const auto qkv=tensor("attn_qkv",8192,H,false).second;
                const auto z=tensor("attn_gate",4096,H,false).second;
                rows(qkv,id*1024,1024);
                rows(qkv,2048+id*1024,1024);
                for (int j=0;j<H;j+=1024) rows(qkv,4096+source_col(l,id,j),1024);
                for (int j=0;j<H;j+=1024) rows(z,source_col(l,id,j),1024);
            }
            w.projection.load(blob.data(),blob.size());
            local(w.projection.ptr,device);
            auto o=tensor(l%4==3?"attn_output":"ssm_out",H,2*H,false);
            const size_t bytes=H/32*34;
            if (!mixer) {
                w.mixer.load(o.second,H*2*bytes);
                local(w.mixer.ptr,device);
                continue;
            }
            blob.resize(H*bytes);
            for (int i=0;i<H;++i) for (int j=0;j<H;j+=1024)
                std::memcpy(blob.data()+i*bytes+j/32*34,
                    o.second+i*2*bytes+source_col(l,id,j)/32*34,bytes/2);
            w.mixer.load(blob.data(),blob.size());
            local(w.mixer.ptr,device);
        }
    }
    std::fprintf(stderr,"FROST TP rank=%d slots=%lld cache_mib=%.2f local_expert_ptrs=%d remote=0\n",
                 id,(long long)cache.resident(),cache.gib()*1024,(end-begin)*E*3);
}

#include "frost_spmd.cuh"
#include "frost_prompt_tp.cuh"

struct Native final : Parallel, Recurrent {
    // Declared first so its destructor runs AFTER all device-owning members
    // (ctx[0..1], prompt_peer, kv, scale, pages, ranks, second) unwind.
    struct TeardownRestore {
        int prev=-1;
        void save() noexcept { (void)cudaGetDevice(&prev); }
        ~TeardownRestore() { if(prev>=0) (void)cudaSetDevice(prev); }
    } teardown_restore;
    const int begin,end;
    int devices[2];
    const int capacity;
#include "frost_windows.cuh"
    bool oracle=option("TUNDRA_TP_VIRTUAL");
    std::unique_ptr<mgpu::Transport> bus;
    strata::tp::Worker peer;
    std::unique_ptr<ExpertCache> second;
    std::unique_ptr<Rank> ranks[2];
    Buffer<int> diverged;
    Buffer<int8_t> kv;
    Buffer<uint16_t> scale;
    Buffer<int> pages;
    size_t cells=0;
    QsaShapes shape{};
    Native(const std::string& path,ExpertCache& first,int64_t context,int rows,int lb,int le,int root)
        : begin(lb),end(le),devices{root,root+1},capacity(std::max(2048,rows)) {
        if(capacity>8192) throw std::invalid_argument("TP prompt tile exceeds 8192");
        if(context<=0 || lb<0 || lb>=le || le>Layers || ((le-lb)%4)!=0)
            throw std::invalid_argument("invalid TP context or layer range");
        Restore restore;
        auto model=strata::GgufModel::open(path);
        if(first.slots()!=(end-begin)*E) throw std::runtime_error("TP2 requires all experts resident");
        if (oracle) devices[1]=devices[0];
        else bus=std::make_unique<mgpu::Transport>(2,devices,capacity*H);
        peer.open(devices[1]);
        second=std::make_unique<ExpertCache>();
        std::vector<int64_t> sizes;
        for(int i=0;i<first.slots();++i) sizes.push_back(first.slot_capacity(i));
        std::string err;
        if(!second->open_sized(sizes,Layers,E,err)) throw std::runtime_error(err);
        for(int i=0;i<2;++i) {
            ranks[i]=std::make_unique<Rank>();
            load_rank(i,devices[i],model,*ranks[i],i?*second:first,mixer,capacity,begin,end);
        }
        {
            const int copies=mixer?1:2;
            if (!mixer && replicas) {
                check(cudaSetDevice(devices[0]),"replica guard");
                const int zero[4]{};
                diverged.load(zero,4);
            }
            shape=qsa_real_shapes();
            shape.n_head=8*copies;
            shape.n_head_kv=copies;
            shape.page_size=4;
            cells=(size_t(context)+3)/4*4;
            check(cudaSetDevice(devices[1]),"KV rank");
            ctx[1].device=devices[1];
            if(!begin) {
                size_t idx=0;
                auto* table=model.find("token_embd.weight",&idx);
                if(!table || !model.in_bounds(*table,idx) || !embed_type_supported(table->type) ||
                   table->shape!=std::vector<uint64_t>{H,248320}) throw std::runtime_error("TP embedding layout");
                ctx[1].embed_type=table->type;
                ctx[1].embed_row=iq_row_bytes(table->type,H);
                if (strata::tensor_payload_bytes(*table)!=size_t(248320)*ctx[1].embed_row)
                    throw std::runtime_error("TP embedding size");
                ctx[1].embed.load(model.shard(idx).tensor_data(*table),size_t(248320)*ctx[1].embed_row);
                local(ctx[1].embed.ptr,devices[1]);
            }
            const size_t kv_bytes=size_t((end-begin)/2)*copies*cells*kvdim;
            kv.alloc(kv_bytes);
            scale.alloc(kv_bytes/64);
            std::vector<int> identity(cells/4);
            for (size_t i=0;i<identity.size();++i) identity[i]=int(i);
            pages.load(identity.data(),identity.size());
            check(cudaMemset(kv.ptr,0,kv_bytes),"init KV");
            check(cudaMemset(scale.ptr,0,kv_bytes/64*sizeof(uint16_t)),"init scales");
            if(end==Layers) {
                recurrent=this;
                active=this;
            } else {
                first_recurrent=this;
                first_stage=this;
            }
            std::fprintf(stderr,"FROST ranks %d,%d layers [%d,%d) KV=%zu MiB per rank\n",
                         devices[0],devices[1],begin,end,kv_bytes>>20);
        }
        auto x=bus?bus->links():mgpu::Probe{};
        std::fprintf(stderr,"FROST TP virtual=%d mixer_output_sharded=%d reductions_per_layer=%d fp32=%d\n",
                     oracle,mixer,1+int(mixer),option("TUNDRA_MGPU_FP32"));
        std::fprintf(stderr,"FROST TP peer=%d verified=%d peer_calls=%d spin=%d\n",x.peer,x.verified,x.peer_calls,x.spin);
    }
    bool peer_enabled() const override { return bus && bus->links().peer; }
    void check_faults() override {
        if (bus) bus->check_faults();
        report_time();
        if (diverged.ptr) {
            int fault[4]{};
            check(cudaMemcpy(fault,diverged.ptr,sizeof(fault),cudaMemcpyDeviceToHost),"replica guard");
            if (fault[0]) {
                std::fprintf(stderr,"FROST mixer mismatch layer=%d index=%d root=%08x peer=%08x\n",
                             fault[0]-1,fault[1],unsigned(fault[2]),unsigned(fault[3]));
                throw std::runtime_error("FROST mixer replicas diverged");
            }
        }
    }
    ~Native() {
        teardown_restore.save();
        cudaSetDevice(devices[1]);
        if(peer.stream) cudaStreamSynchronize(peer.stream);
        for(auto& row:exec) for(auto g:row) if(g) cudaGraphExecDestroy(g);
        if(pending) cudaGraphDestroy(pending);
        if(peer_window_done) cudaEventDestroy(peer_window_done);
        kv.reset();
        scale.reset();
        pages.reset();
        ranks[1].reset();
        second.reset();
        cudaSetDevice(devices[0]);
        if(ready) cudaEventDestroy(ready);
        diverged.reset();
        times.reset();
        ranks[0].reset();
        if(first_recurrent==this) { first_recurrent=nullptr; first_stage=nullptr; }
        if(recurrent==this) { recurrent=nullptr; active=nullptr; }
        // Leave devices[1] active so prompt_peer (including pp::Gemm) and
        // ctx[1] destruct on devices[1]; ~Local() switches ctx[0] to
        // devices[0], and teardown_restore restores the caller's device last.
        cudaSetDevice(devices[1]);
    }
    void stage(const void* src,void* dest,size_t bytes,cudaStream_t* s) {
        if (bus) bus->transfer(0,src,1,dest,bytes,s);
        else check(cudaMemcpyAsync(dest,src,bytes,cudaMemcpyDeviceToDevice,s[0]),"virtual input");
    }
    void compare_mixer(int l,float* y,int n,cudaStream_t* s) {
        // Both ranks generate a complete block output. Check their bits at
        // the shared hyper-connection boundary without reducing or rounding.
        auto* copy=ranks[0]->parts.ptr;
        if (bus) bus->transfer(1,ranks[1]->result.ptr,0,copy,n*H*sizeof(float),s);
        else check(cudaMemcpyAsync(copy,ranks[1]->result.ptr,n*H*sizeof(float),
                                   cudaMemcpyDeviceToDevice,s[0]),"virtual replica");
        validate_replica<<<n*H/256,256,0,s[0]>>>(ranks[0]->result.ptr,copy,y,diverged.ptr,l);
        check(cudaGetLastError(),"replica check");
    }
    void restore(const float* checkpoint,int stride,void* stream) override {
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        if (oracle) s[1]=s[0];
        auto& x=ctx[1];
        int c=x.channels;
        int words=x.stride();
        restore_local<<<dim3((words+255)/256,x.gdns),256,0,s[0]>>>(checkpoint,stride,ctx[0].memory.ptr,c,0);
        check(cudaGetLastError(),"TP restore local 0");
        auto* tmp=ranks[0]->parts.ptr;
        for(int i=0;i<x.gdns;++i) {
            restore_local<<<(words+255)/256,256,0,s[0]>>>(checkpoint+i*stride,stride,tmp,c,1);
            check(cudaGetLastError(),"TP restore local 1");
            stage(tmp,x.memory.ptr+i*words,words*4,s);
        }
        if(!begin) stage(session->ple.hist,x.hist.ptr,HS*4,s);
        for(int i=0;i<x.qsas;++i) {
            auto& st=session->qsa_states[begin/4+i];
            stage(st.idx_tail,x.tail.ptr+i*Tail,Tail*4,s);
            stage(st.idx_dead,x.dead.ptr+i*128,128*4,s);
            stage(st.idx_block_pos,x.block_pos.ptr+i,4,s);
            int size=x.blocks*128;
            for(int off=0;off<size;off+=Chunk*H)
                stage(st.idx_pooled+off,x.pool.ptr+i*size+off,std::min(size-off,Chunk*H)*4,s);
        }
    }
    QsaAttnPools pools(int l,int r,const strata::core::QsaState& st) {
        if (!r) return strata::core::qsa_attn_pools(st);
        QsaAttnPools p{};
        p.storage=strata::memory::KvFormat::Int8;
        p.page_table=pages.ptr;
        const size_t span=cells*kvdim*shape.n_head_kv;
        const size_t start=((l-begin)/4)*2*span;
        p.k_q=kv.ptr+start;
        p.v_q=p.k_q+span;
        p.k_scale=scale.ptr+start/64;
        p.v_scale=p.k_scale+span/64;
        return p;
    }
    bool full_head(const void* a,const void* b,int type,int vocab,
                   const void* input,float* y,int n,void* stream) override {
        // Outside capture the caller may be requesting logits for a prefix
        // without a verifier window. There is no replica input in that case.
        if(!peer_head) return false;
        if(n<1 || n>8 || vocab!=248320)
            throw std::invalid_argument("unsupported TP full_head geometry");
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        fork(s[0]);
        int width=vocab/2;
        float *root=ranks[0]->parts.ptr,*inbox=root+n*width;
        check(cudaSetDevice(devices[1]),"full logits rank 1");
        native_mmvq(type,b,ranks[1]->xq.ptr,ranks[1]->parts.ptr,H,width,n,s[1]);
        check(cudaSetDevice(devices[0]),"full logits rank 0");
        native_mmvq(type,a,input,root,H,width,n,s[0]);
        bus->transfer(1,ranks[1]->parts.ptr,0,inbox,n*width*sizeof(float),s);
        join(s[0]);
        for(int i=0;i<2;++i) {
            check(cudaMemcpy2DAsync(y+i*width,vocab*sizeof(float),i?inbox:root,width*sizeof(float),
                                    width*sizeof(float),n,cudaMemcpyDeviceToDevice,s[0]),"gather logits");
        }
        gathered=true;
        return true;
    }
    void candidates(const void* a,const void* b,int type,int vocab,
                    const void* input,float* y,int n,void* stream,BitplaneHeadHandle* const* greedy) override {
        if (oracle || n<1 || n>8 || vocab!=248320)
            throw std::invalid_argument("unsupported TP shortlist geometry");
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        if(peer_head) fork(s[0]);
        else stage(input,ranks[1]->xq.ptr,n*H/32*36,s);
        // FFN scratch is dead until the next window. Each rank needs
        // 8*124160 scores, at most 8*122*64 candidates and a merge buffer.
        Candidate* best[2];
        for (int i=1;i>=0;--i) {
            check(cudaSetDevice(devices[i]),"head rank");
            auto& r=*ranks[i];
            if(greedy) {
                auto* bad=reinterpret_cast<unsigned*>(r.src.ptr);
                if(!vhead_bitplane_argmax(greedy[i],i?r.xq.ptr:input,n,r.slot.ptr,s[i],bad,1))
                    throw std::runtime_error("TP greedy projection failed");
                best[i]=reinterpret_cast<Candidate*>(r.shared.ptr);
                top_one<<<1,32,0,s[i]>>>(vhead_bitplane_winners(greedy[i]),r.slot.ptr,bad,best[i],i*vocab/2,n);
                check(cudaGetLastError(),"TP greedy packet");
                continue;
            }
            native_mmvq(type,i?b:a,i?r.xq.ptr:input,r.parts.ptr,H,vocab/2,n,s[i]);
            best[i]=select64(r.parts.ptr,reinterpret_cast<Candidate*>(r.gu.ptr),
                             reinterpret_cast<Candidate*>(r.shared.ptr),vocab/2,i*vocab/2,n,s[i]);
        }
        fill_logits<<<(n*vocab+255)/256,256,0,s[0]>>>(y,n*vocab);
        check(cudaGetLastError(),"TP candidate fill");
        auto* inbox=reinterpret_cast<Candidate*>(ranks[0]->inbox.ptr);
        bus->transfer(1,best[1],0,inbox,n*(greedy?1:limit)*sizeof(Candidate),s);
        if(greedy) emit_one<<<1,32,0,s[0]>>>(best[0],inbox,y,n,vocab);
        else merge_logits<<<n,2*limit,0,s[0]>>>(best[0],inbox,y,vocab);
        check(cudaGetLastError(),"TP vocab merge");
        check(cudaSetDevice(devices[1]),"vocab join");
        check(cudaEventRecord(peer.done,s[1]),"vocab event");
        check(cudaSetDevice(devices[0]),"vocab root");
        check(cudaStreamWaitEvent(s[0],peer.done,0),"vocab complete");
    }

};
} // namespace

std::unique_ptr<Parallel> load_parallel(const std::string& gguf,ExpertCache& cache,int64_t context,int rows,
                                        int begin,int end,int device) {
    return std::make_unique<Native>(gguf,cache,context,rows,begin,end,device);
}
} // namespace tundra::frost
