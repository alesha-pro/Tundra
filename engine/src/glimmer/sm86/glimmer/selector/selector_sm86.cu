#include "glimmer/draft/dflash_engine.hpp"
namespace glimmer::draft {
__device__ float warp_sum(float x){
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
    return x;
}
// One warp per scalar. BF16 operands, fixed FP32 tree then one BF16 rounding.
__global__ void projection(const B* x,const B* w,B* y,int n){
    int lane=threadIdx.x%32,j=blockIdx.x*8+threadIdx.x/32;
    float v=0;
    for(int k=lane;k<H;k+=32)v+=float(x[blockIdx.y*H+k])*float(w[j*H+k]);
    v=warp_sum(v);
    if(!lane)y[blockIdx.y*n+j]=B(v);
}
void project(const B* x,const B* w,B* y,int rows,int n,cudaStream_t stream){
    projection<<<dim3(n/8,rows),256,0,stream>>>(x,w,y,n);
}
__global__ void pairs(Selector w,const State* s,const Candidate* c,const B* gate,float* scores){
    int row=blockIdx.y,j=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    int pred=row?c[(row-1)*16+j/16].id:s->anchor;
    Candidate succ=c[row*16+j%16];
    float v=0;
    for(int k=lane;k<256;k+=32){
        B a=B(float(w.predecessor[pred*256+k])*float(gate[row*256+k]));
        v+=float(a)*float(w.successor[succ.id*256+k]);
    }
    v=warp_sum(v);
    if(!lane)scores[row*256+j]=succ.score+float(B(v));
}
__global__ void choose(const State* s,const Candidate* c,const float* scores,int* ids){
    int last=0;
    ids[0]=s->anchor;
    for(int r=0;r<15;r++){
        int best=0;
        auto a=scores+256*r+16*last;
        for(int i=1;i<16;i++)if(a[i]>a[best]||(a[i]==a[best]&&c[i].id<c[best].id))best=i;
        ids[r+1]=c[best].id;
        last=best;
        c+=16;
    }
}
__global__ void log_softmax_lattice(const float* scores,float* logp){
    int r=blockIdx.x;
    int p=threadIdx.x>>4;
    int j=threadIdx.x&15;
    int off=r*256+p*16+j;
    float raw=scores[off];
    bool is_pos_inf=(isinf(raw)&&raw>0.f);
    bool is_fin=isfinite(raw);
    int pos_inf_cnt=is_pos_inf?1:0;
    int fin_cnt=is_fin?1:0;
    #pragma unroll
    for(int d=8;d>0;d>>=1){
        pos_inf_cnt+=__shfl_xor_sync(0xffffffffu,pos_inf_cnt,d);
        fin_cnt+=__shfl_xor_sync(0xffffffffu,fin_cnt,d);
    }
    if(pos_inf_cnt>0){
        logp[off]=is_pos_inf?-logf(float(pos_inf_cnt)):-1e30f;
        return;
    }
    if(fin_cnt==0){
        logp[off]=-logf(16.f);
        return;
    }
    float x=is_fin?raw:-INFINITY;
    float mx=x;
    #pragma unroll
    for(int d=8;d>0;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
    float ex=is_fin?expf(x-mx):0.f;
    float sum=ex;
    #pragma unroll
    for(int d=8;d>0;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
    logp[off]=is_fin?((x-mx)-logf(sum)):-1e30f;
}
__global__ void choose_pastree(const State* s,const Candidate* c,const float* logp,int tree_n,TreePlan* plan){
    if(tree_n<1)tree_n=1;
    if(tree_n>MAX_TREE_N)tree_n=MAX_TREE_N;

    __shared__ int8_t sorted_slot[MAX_TREE_N][16];
    __shared__ float sorted_lp[MAX_TREE_N][16];
    __shared__ double node_score[MAX_TREE_N];
    __shared__ int raw_id[MAX_TREE_N];
    __shared__ int8_t raw_parent[MAX_TREE_N];
    __shared__ int8_t raw_depth[MAX_TREE_N];
    __shared__ int8_t node_slot[MAX_TREE_N];
    __shared__ int8_t next_rank[MAX_TREE_N];
    __shared__ int8_t old_to_new[MAX_TREE_N];

    raw_id[0]=s->anchor;
    raw_parent[0]=-1;
    raw_depth[0]=0;
    node_score[0]=0.0;
    node_slot[0]=0;

    auto init_children=[&](int u){
        int d=int(raw_depth[u]);
        if(d>=15){next_rank[u]=16;return;}
        const float* row=logp+d*256+(d==0?0:int(node_slot[u])*16);
        int8_t* idx=sorted_slot[u];
        float* val=sorted_lp[u];
        for(int j=0;j<16;++j){
            idx[j]=static_cast<int8_t>(j);
            float v=row[j];
            val[j]=isfinite(v)?v:-1e30f;
        }
        for(int i=1;i<16;++i){
            float kv=val[i];
            int8_t ki=idx[i];
            int j=i-1;
            while(j>=0&&(val[j]<kv||(val[j]==kv&&idx[j]>ki))){
                val[j+1]=val[j];
                idx[j+1]=idx[j];
                --j;
            }
            val[j+1]=kv;
            idx[j+1]=ki;
        }
        next_rank[u]=0;
    };

    init_children(0);

    int actual_n=1;
    for(int cur_n=1;cur_n<tree_n;++cur_n){
        int best_p=-1;
        double best_sc=-1e300;
        int best_d=99;
        int best_slot=99;
        for(int p=0;p<cur_n;++p){
            int rk=int(next_rank[p]);
            if(rk>=16)continue;
            double sc=node_score[p]+double(sorted_lp[p][rk]);
            int nd=int(raw_depth[p])+1;
            int ns=int(sorted_slot[p][rk]);
            bool better=(best_p<0)||(sc>best_sc)||
                        (sc==best_sc&&(nd<best_d||
                                       (nd==best_d&&(p<best_p||
                                                     (p==best_p&&ns<best_slot)))));
            if(better){
                best_p=p;
                best_sc=sc;
                best_d=nd;
                best_slot=ns;
            }
        }
        if(best_p<0)break;
        next_rank[best_p]++;
        raw_id[cur_n]=c[(best_d-1)*16+best_slot].id;
        raw_parent[cur_n]=static_cast<int8_t>(best_p);
        raw_depth[cur_n]=static_cast<int8_t>(best_d);
        node_score[cur_n]=best_sc;
        node_slot[cur_n]=static_cast<int8_t>(best_slot);
        init_children(cur_n);
        actual_n=cur_n+1;
    }

    int out_idx=0;
    for(int d=0;d<=15;++d){
        for(int u=0;u<actual_n;++u){
            if(int(raw_depth[u])==d){
                old_to_new[u]=static_cast<int8_t>(out_idx);
                plan->ids[out_idx]=raw_id[u];
                plan->depth[out_idx]=static_cast<int8_t>(d);
                int8_t op=raw_parent[u];
                int8_t np=(op<0)?int8_t(-1):old_to_new[op];
                plan->parent[out_idx]=np;
                plan->anc_mask[out_idx]=(np<0)?1u:(plan->anc_mask[np]|(1u<<out_idx));
                ++out_idx;
            }
        }
    }
    plan->count=actual_n;
    for(int u=actual_n;u<MAX_TREE_N;++u){
        plan->ids[u]=0;
        plan->parent[u]=-1;
        plan->depth[u]=0;
        plan->anc_mask[u]=0u;
    }
}
void select(const Selector& w,const State* s,const Candidate* c,const B* h,B* gate,float* scores,int* ids,cudaStream_t stream){
    project(h,w.projection,gate,15,256,stream);
    pairs<<<dim3(32,15),256,0,stream>>>(w,s,c,gate,scores);
    choose<<<1,1,0,stream>>>(s,c,scores,ids);
}
void build_pastree(const State* s,const Candidate* c,const float* lattice,float* logp,TreePlan* plan,int tree_n,cudaStream_t stream){
    log_softmax_lattice<<<15,256,0,stream>>>(lattice,logp);
    choose_pastree<<<1,1,0,stream>>>(s,c,logp,tree_n,plan);
}
void select_pastree(const Selector& w,const State* s,const Candidate* c,const B* h,B* gate,float* lattice,float* logp,TreePlan* plan,int tree_n,cudaStream_t stream){
    project(h,w.projection,gate,15,256,stream);
    pairs<<<dim3(32,15),256,0,stream>>>(w,s,c,gate,lattice);
    build_pastree(s,c,lattice,logp,plan,tree_n,stream);
}
}
