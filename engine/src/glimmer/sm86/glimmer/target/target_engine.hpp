#pragma once
#include <stdexcept>
#include "glimmer/kernels/attn_int8.cuh"

namespace glimmer::target {
constexpr int hidden=6656;
struct Gains { const B *input,*post_attn,*pre_ffn,*post_ffn; };
struct Config {
    int heads,ffn,phase,bucket,chunk; // local heads, local I, K0%256, capacity, split
    Gains layers[52];
    const B *final;
    const float* directions=nullptr;
    float scale=1;
    int first=1,last=51;
    const float* add_directions=nullptr;
    const float* add_prefill_scale=nullptr;
    const float* add_decode_scales=nullptr;
    uint64_t add_layer_mask=0;
    bool no_row_quant=false,no_quant=false,fused=false,wide_a8=false,gathered_tp=false,fast_swiglu=false;
    int first_layer=0, end_layer=52;
    void* user=nullptr;
    bool (*residual)(void*,int,void*,int,void*)=nullptr;
};
// State starts zeroed, or pos set to valid committed prefix length. Sticky
// error invalidates outputs until reset. Never interleave streams per state.
struct State {
    int pos, pending, accepted, error;
};
// Allocate max(16, prefill width) rows for all arrays, including each tap.
struct Workspace {
    State *state;
    B *decoded_k=nullptr,*decoded_v=nullptr; // one-layer global KV staging
    int *cursor=nullptr; // committed position + local 128-row slice in wide prefill
    void *keys[52],*values[52]; // per-layer Cache storage, or that of Attention in keys
    B *res,*branch; // [16,H]
    B *x; // [16,max(H,ffn)]
    B *q,*gate,*k,*v; // q,gate [16,heads*128], k,v [16,kv()*128]
    B *g,*up; // [16,ffn]
    B *taps; // [5,16,H], committed prefix of accepted rows valid until next shadow
    Quant z; // max width as for x, 16 FP32 maxima and FP16 scales
    Partial *partial; // 16*heads*max(splits(local),splits(global))
    bool wide_kv=false; // global keys and values use KV32x8 (legacy alias for kv_fmt=Int8)
    bool fine=false; // faster M=1 attention whose sums differ from wider batches
    int cells=0; // records in partial if smaller than that, see attn_waves.cuh
    int split8=0; // positions per split of global 8-bit attention, 0 for the BF16 kernels
    bool packed=false; // with split8, 4-bit global keys and values
    KvFormat kv_fmt=KvFormat::Q4; // global KV storage format when split8 == 0
    void *shadow_keys[52]{},*shadow_values[52]{}; // staged tree KV per layer
    void **d_keys=nullptr,**d_values=nullptr;     // device pointer tables [52]
    void **d_shadow_keys=nullptr,**d_shadow_values=nullptr; // device pointer tables [52]
};
enum class Op { qkvg,o,gate_up,down,head };
// Adapter enqueues only. Input x,z are compact [rows,width]. Write BF16 Q,K,V,
// gate or g,up; O/down must finish TP SUM before writing BF16 branch.
// head consumes final x,z and owns its local logits and softcap.
// MAX must update all row maxima in-place (attention or FFN communicator).
struct Linear {
    virtual void mark(const char*) {}
    virtual ~Linear()=default;
    virtual void project(Op,int layer,int rows,int width,Workspace&,cudaStream_t)=0;
    // True when the adapter consumed the partial FP32 row and performed
    // both the TP sum and the normalization directly into res and x.
    virtual bool sum_norm(Op,int,Workspace&,const B*,const B*,Quant,bool,cudaStream_t){return false;}
    // The same for the last step of attention8, which writes x.
    virtual bool gather(int,Workspace&,const Means&,cudaStream_t){return false;}
    virtual void boundary(int,Workspace&,bool,bool) {}
    virtual void maximum(Op,int rows,float*,cudaStream_t)=0;
};
class Engine {
    Config c;
    Workspace w;
    Linear &linear;
public:
    Engine(Config,Workspace,Linear&); // initialize outside capture
    void set_bucket(int b) noexcept { if(b>=1&&b<=1048576) c.bucket=b; }
    // Caller supplies normalized embeddings in res. One shadow at a time.
    // Without output, 8-bit attention stops at the last keys and values:
    // taps are complete, but res and x are not, and there is no head.
    void shadow(int rows,cudaStream_t,bool output=true,bool is_prefill=false,
                const draft::TreePlan *tree=nullptr);
    // Commit accepted non-contiguous tree KV entries from shadow buffers and advance pos.
    void commit_tree(const int *committed_count,const int8_t *path_indices,
                     const int *commit_k,cudaStream_t);
    // k = accepted guesses, plus one implicit anchor. Device k for graph replay.
    void commit(const int *k,cudaStream_t);
    void commit(int k,cudaStream_t);
    void rollback(cudaStream_t);
    // Fully accept successive chunks of normalized embeddings. consume runs
    // after commit on the same stream and must consume taps before reuse.
    template<class Consumer>
    void prefill(const B *emb,int count,Consumer consume,cudaStream_t stream) {
        for(int r=0;r<count;r+=16) {
            int n=count-r<16?count-r:16;
            auto e=cudaMemcpyAsync(w.res,emb+size_t(r)*hidden,n*hidden*sizeof(B),
                                   cudaMemcpyDeviceToDevice,stream);
            if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
            shadow(n,stream);
            commit(n-1,stream);
            consume(r,n,w.taps,stream);
        }
    }
};
// Also exposed for callers driving individual layers. bucket >= rows.
// A failed begin poisons the state. Cache writes must not use invalid positions.
void begin(State*,int rows,int bucket,cudaStream_t);
void finish(State*,int k,const int *device_k,bool rollback,cudaStream_t);
void steer_prefill_residual(int m,int layer,const Config&,B* res,const B* gain,
                            B* out,Quant z,bool final_layer,cudaStream_t);
}
