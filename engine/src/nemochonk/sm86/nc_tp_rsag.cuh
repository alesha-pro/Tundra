#pragma once
#include "nc_tp_transport.cuh"

namespace strata::nemochonk::tp {
// Recursive halving, then reverse the two links for all-gather.
// The first hop partitions by rank bit 0, the second by bit 1.
// Each phase has a private slot and a single writer per stripe.
// A notice from the same peer at its next phase acknowledges that
// the previous slot is safe to overwrite, including across launches.
struct alignas(128) Notice { unsigned epoch; };
struct alignas(128) Mail {
    Notice from[4][stripes];
    unsigned seq[stripes];
};
struct Scatter {
    Mail* box[4]{};
    unsigned* fault=nullptr;
    int rank=0;
    int stride=0; // uint4 per quarter at maximum length
    static size_t size(int count){return sizeof(Mail)+6*size_t(count/16)*sizeof(uint4);}
    static size_t size_tp3(int count){return sizeof(Mail)+4*size_t(count/12)*sizeof(uint4);}
    __device__ uint4* data(int r,int slot)const{
        return reinterpret_cast<uint4*>(box[r]+1)+slot*stride;
    }
};

__device__ __forceinline__ void rendezvous(const Scatter& l,int phase,int peer,
                                            unsigned epoch,unsigned* failed){
    __threadfence_system();
    __syncthreads();
    if(!threadIdx.x){
        release(&l.box[peer]->from[phase][blockIdx.x].epoch,epoch);
        if(!wait(&l.box[l.rank]->from[phase][blockIdx.x].epoch,epoch)){
            *failed=1;
            atomicExch(l.fault,1u);
        }
    }
    __syncthreads();
}
template<class Wire>
__device__ __forceinline__ uint4 payload(const float* p) {
    if constexpr(sizeof(Wire)==4)return *reinterpret_cast<const uint4*>(p);
    else {
        uint4 q;
        #pragma unroll
        for(int i=0;i<8;i++)reinterpret_cast<Wire*>(&q)[i]=Wire(p[i]);
        return q;
    }
}
template<class Wire>
__device__ __forceinline__ void consume(uint4 pack,float* dst,int base,Epilogue ep){
    #pragma unroll
    for(int j=0;j<16/sizeof(Wire);j++){
        float v=float(reinterpret_cast<Wire*>(&pack)[j]);
        if(base+j>=ep.size)dst[base+j]=v;
        else apply(ep,base+j,v);
    }
}
template<class Wire>
__device__ __forceinline__ uint4 sum_pair(uint4 a,uint4 b,bool reverse){
    uint4 q;
    #pragma unroll
    for(int j=0;j<16/sizeof(Wire);j++){
        float u=float(reinterpret_cast<Wire*>(&a)[j]);
        float v=float(reinterpret_cast<Wire*>(&b)[j]);
        reinterpret_cast<Wire*>(&q)[j]=Wire(reverse?__fadd_rn(v,u):__fadd_rn(u,v));
    }
    return q;
}
template<class Wire>
__global__ void reduce_scatter_gather(const __grid_constant__ Scatter l,const float* __restrict__ x,
                                      float* __restrict__ dst,int count,Epilogue ep){
    constexpr int width=16/sizeof(Wire);
    __shared__ unsigned epoch,failed;
    int r=l.rank, t=threadIdx.x, b=blockIdx.x;
    if(!t){epoch=++l.box[r]->seq[b];failed=*l.fault;}
    __syncthreads();
    if(failed)return;
    int first=b*blockDim.x+t,step=gridDim.x*blockDim.x;
    int packets=count/(4*width);
    int half=(r&1)*2*packets,remote=2*packets-half;
    int own=(r>>1)*packets,other=packets-own;
    for(int i=first;i<packets;i+=step){
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=i+j*packets;
            l.data(r^1,0)[k]=payload<Wire>(x+(remote+k)*width);
        }
    }
    rendezvous(l,0,r^1,epoch,&failed);
    if(failed)return;
    for(int i=first;i<packets;i+=step){
        int k=i+other;
        l.data(r^2,2)[i]=sum_pair<Wire>(payload<Wire>(x+(half+k)*width),l.data(r,0)[k],r&1);
    }
    rendezvous(l,1,r^2,epoch,&failed);
    if(failed)return;
    for(int i=first;i<packets;i+=step){
        int k=i+own;
        auto pair=sum_pair<Wire>(payload<Wire>(x+(half+k)*width),l.data(r,0)[k],r&1);
        // The gather rounds the final sum on the selected wire, also
        // for the latent channels, so all four copies stay identical.
        auto sum=sum_pair<Wire>(pair,l.data(r,2)[i],r&2);
        l.data(r,0)[k]=sum;
        l.data(r^2,3)[i]=sum;
        consume<Wire>(sum,dst,(half+k)*width,ep);
    }
    rendezvous(l,2,r^2,epoch,&failed);
    if(failed)return;
    for(int i=first;i<packets;i+=step){
        auto q=l.data(r,3)[i];
        l.data(r^1,4)[i+own]=l.data(r,0)[i+own];
        l.data(r^1,4)[i+other]=q;
        consume<Wire>(q,dst,(half+i+other)*width,ep);
    }
    rendezvous(l,3,r^1,epoch,&failed);
    if(failed)return;
    for(int i=first;i<packets;i+=step){
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=i+j*packets;
            consume<Wire>(l.data(r,4)[k],dst,(remote+k)*width,ep);
        }
    }
}

// 2-phase Reduce-Scatter + All-Gather for TP3 (0, 1, 2):
// Sends 2/3 per phase (1.33x total vs 2.0x in allreduce_tp3) with deterministic
// ((r0 + r1) + r2) order and zero cross-epoch slot overwrite races.
template<class Wire>
__global__ void reduce_scatter_gather_tp3(const __grid_constant__ Scatter l,const float* __restrict__ x,
                                          float* __restrict__ dst,int count,Epilogue ep){
    constexpr int width=16/sizeof(Wire);
    __shared__ unsigned epoch,failed;
    const int r=l.rank, t=threadIdx.x, b=blockIdx.x;
    if(!t){epoch=++l.box[r]->seq[b];failed=*l.fault;}
    __syncthreads();
    if(failed)return;
    const int p0=(r+1)%3, p1=(r+2)%3;
    const int first=b*blockDim.x+t, step=gridDim.x*blockDim.x;
    const int third=count/(3*width);

    // Phase 0 (Scatter): ring-ordered contiguous bursts (0->1,1->2,2->0 then 0->2,1->0,2->1)
    // to preserve GA102 PCIe write-combining and avoid 2-to-1 host-bridge incast.
    for(int i=first;i<third;i+=step){
        l.data(p0,1)[i]=payload<Wire>(x+(p0*third+i)*width);
    }
    for(int i=first;i<third;i+=step){
        l.data(p1,0)[i]=payload<Wire>(x+(p1*third+i)*width);
    }
    __threadfence_system();
    __syncthreads();
    if(!t){
        release(&l.box[p0]->from[1][b].epoch,epoch);
        release(&l.box[p1]->from[0][b].epoch,epoch);
        if(!wait(&l.box[r]->from[0][b].epoch,epoch) || !wait(&l.box[r]->from[1][b].epoch,epoch)){
            failed=1;
            atomicExch(l.fault,1u);
        }
    }
    __syncthreads();
    if(failed)return;

    // Phase 1 (Reduce own third in strict ((r0 + r1) + r2) order + ring-ordered Gather write):
    // r.slot[0] came from p0=(r+1)%3, r.slot[1] came from p1=(r+2)%3.
    // Loop 1a bursts reduced sum to p0.slot[3] (0->1,1->2,2->0) and stashes sum in own local
    // slot[0] (exclusive to rank r during Phase 1); Loop 1b bursts sum to p1.slot[2] (0->2,1->0,2->1).
    for(int i=first;i<third;i+=step){
        const uint4 self_p=payload<Wire>(x+(r*third+i)*width);
        const uint4 recv_p0=l.data(r,0)[i];
        const uint4 recv_p1=l.data(r,1)[i];
        const uint4 v0=(r==0)?self_p:((r==1)?recv_p1:recv_p0);
        const uint4 v1=(r==0)?recv_p0:((r==1)?self_p:recv_p1);
        const uint4 v2=(r==0)?recv_p1:((r==1)?recv_p0:self_p);
        uint4 sum;
        #pragma unroll
        for(int j=0;j<width;j++){
            float a=float(reinterpret_cast<const Wire*>(&v0)[j]);
            float c=float(reinterpret_cast<const Wire*>(&v1)[j]);
            float d=float(reinterpret_cast<const Wire*>(&v2)[j]);
            reinterpret_cast<Wire*>(&sum)[j]=Wire(__fadd_rn(__fadd_rn(a,c),d));
        }
        l.data(p0,3)[i]=sum;
        l.data(r,0)[i]=sum;
        consume<Wire>(sum,dst,(r*third+i)*width,ep);
    }
    for(int i=first;i<third;i+=step){
        l.data(p1,2)[i]=l.data(r,0)[i];
    }
    __threadfence_system();
    __syncthreads();
    if(!t){
        release(&l.box[p0]->from[3][b].epoch,epoch);
        release(&l.box[p1]->from[2][b].epoch,epoch);
        if(!wait(&l.box[r]->from[2][b].epoch,epoch) || !wait(&l.box[r]->from[3][b].epoch,epoch)){
            failed=1;
            atomicExch(l.fault,1u);
        }
    }
    __syncthreads();
    if(failed)return;

    // Phase 2 (Consume Gather): r.slot[2] is p0's third, r.slot[3] is p1's third.
    for(int i=first;i<third;i+=step){
        consume<Wire>(l.data(r,2)[i],dst,(p0*third+i)*width,ep);
        consume<Wire>(l.data(r,3)[i],dst,(p1*third+i)*width,ep);
    }
}
} // namespace strata::nemochonk::tp
