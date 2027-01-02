#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <chrono>
#include <cstring>
#include <thread>
#include <filesystem>
#include <vector>
#include <string>
#include "nc_host_near.hpp"
#ifdef __linux__
#include <spawn.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace strata::nemochonk::tp {
inline bool probe(const std::vector<int>& ids,int deadline_ms=15000){
#ifdef __linux__
    const char* fh = std::getenv("NC_TP_FORCE_HOST");
    if(ids.size()<2 || ids.size()>4 || (fh && *fh && std::strcmp(fh, "0") != 0))return false;
    std::error_code ec;
    auto exe=std::filesystem::read_symlink("/proc/self/exe",ec);
    if(ec)return false;
    auto helper = exe.parent_path() / "tundra-nano-tp-probe";
    if (!std::filesystem::exists(helper, ec)) helper = exe.parent_path() / "nc_tp_probe";
    std::string args[5]={helper.string()};
    char* argv[6]={args[0].data(), nullptr, nullptr, nullptr, nullptr, nullptr};
    for(size_t r=0;r<ids.size();r++){
        args[r+1]=std::to_string(ids[r]);argv[r+1]=args[r+1].data();
    }
    pid_t child;
    if(posix_spawn(&child,argv[0],nullptr,nullptr,argv,environ))return false;
    auto until=std::chrono::steady_clock::now()+std::chrono::milliseconds(deadline_ms);
    while(std::chrono::steady_clock::now()<until){
        int status=0;
        auto p=waitpid(child,&status,WNOHANG);
        if(p==child)return WIFEXITED(status)&&WEXITSTATUS(status)==0;
        if(p<0&&errno!=EINTR)return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    kill(child,SIGKILL);
    // Do not block the caller indefinitely on a driver stuck in kernel IO.
    for(int i=0;i<50;i++){
        if(waitpid(child,nullptr,WNOHANG)!=0)break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
#endif
    return false;
}

// Different, disjoint stripes also have independent epochs. The grid stays
// well below the number of SMs on one 3090, even for the large prefill case.
constexpr int stripes=64;
struct alignas(128) Flag { unsigned ready,ack; };
struct Box { Flag flags[2][stripes]; };
struct Local { unsigned seq[stripes],fault; };
struct Link {
    Local* state;
    Box *in,*peer[2];
    uint4 *recv[2],*send[2];
    int rank;
    int tp_size = 4;
    // For TP3 direct 1-round all-to-all: remote_slot[p] is which flag/payload slot in peer[p]'s inbox belongs to this rank.
    int remote_slot[2] = {0, 1};
};
struct Epilogue {
    __nv_bfloat16* cast=nullptr;
    int size=0;
    float* streams=nullptr;
    const float *write=nullptr,*ret=nullptr;
    const __nv_bfloat16* extra=nullptr;
    float forget=0.1f;
};
__device__ inline void release(unsigned* addr,unsigned v){
    asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(addr),"r"(v):"memory");
}
__device__ inline bool wait(unsigned* addr,unsigned v){
    unsigned now;
    auto start=clock64();
    for(;;){
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];":"=r"(now):"l"(addr):"memory");
        if(now==v)return true;
        if(clock64()-start>20000000000ULL)return false;
    }
}
__device__ inline float sigmoid(float x){return 1.f/(1.f+expf(-x));}
__device__ inline void apply(Epilogue ep,int i,float v){
    if(i>=ep.size)return;
    __nv_bfloat16 h=__float2bfloat16(v);
    if(ep.cast)ep.cast[i]=h;
    if(ep.streams){
        float x=__bfloat162float(h)+(ep.extra?__bfloat162float(ep.extra[i]):0.f);
        #pragma unroll
        for(int r=0;r<3;r++){
            float& dst=ep.streams[i+6144*(i/3072)+3072*r];
            float ret=1.f-ep.forget+ep.forget*sigmoid(ep.ret[r]);
            dst=fmaf(dst,ret,2.f*sigmoid(ep.write[r])*x);
        }
    }
}

// All message sizes are multiples of 16 bytes. First hop joins ranks 0/1
// and 2/3, second joins the lower pair with the upper pair in that order.
// Max mode exchanges (score, global ID) pairs represented as floats.
template<class Wire,bool Max=false>
__global__ void butterfly(Link l,const float* src,float* dst,int n,Epilogue ep){
    int b=blockIdx.x,t=threadIdx.x;
    constexpr int width=16/sizeof(Wire);
    int start=b*blockDim.x+t,step=gridDim.x*blockDim.x;
    __shared__ unsigned epoch,bad;
    if(!t){epoch=++l.state->seq[b];bad=l.state->fault;}
    __syncthreads();
    if(bad)return;
    #pragma unroll
    for(int h=0;h<2;h++){
        auto& self=l.in->flags[h][b];
        auto& remote=l.peer[h]->flags[h][b];
        if(!t && !wait(&self.ack,epoch-1)){bad=1;atomicExch(&l.state->fault,1u);}
        __syncthreads();
        if(bad)return;
        auto x=h?dst:src;
        for(int i=start;i<n/width;i+=step){
            uint4 pack;
            auto w=reinterpret_cast<Wire*>(&pack);
            #pragma unroll
            for(int j=0;j<width;j++)w[j]=Wire(x[i*width+j]);
            l.send[h][i]=pack;
        }
        __threadfence_system();
        __syncthreads();
        if(!t){
            release(&remote.ready,epoch);
            if(!wait(&self.ready,epoch)){bad=1;atomicExch(&l.state->fault,1u);}
        }
        __syncthreads();
        if(bad)return;
        for(int i=start;i<n/width;i+=step){
            uint4 pack=l.recv[h][i];
            auto w=reinterpret_cast<Wire*>(&pack);
            if constexpr(Max){
                #pragma unroll
                for(int j=0;j<width;j+=2){
                    int k=i*width+j;
                    float a=x[k],id=x[k+1],v=w[j],other=w[j+1];
                    bool better=(v>a || (v==a && other<id));
                    dst[k]=better?v:a;dst[k+1]=better?other:id;
                }
            }else{
                #pragma unroll
                for(int j=0;j<width;j++){
                    int k=i*width+j;
                    float a=float(Wire(x[k])),v=float(w[j]);
                    float sum=(l.rank&(1<<h))?v+a:a+v;
                    dst[k]=sum;
                    if(h==1)apply(ep,k,sum);
                }
            }
        }
        __syncthreads();
        if(!t)release(&remote.ack,epoch);
    }
}

// 1-hop exchange for TP2 (0 <-> 1) with deterministic (r0 + r1) order.
template<class Wire,bool Max=false>
__global__ void allreduce_tp2(Link l,const float* src,float* dst,int n,Epilogue ep){
    int b=blockIdx.x,t=threadIdx.x;
    constexpr int width=16/sizeof(Wire);
    int start=b*blockDim.x+t,step=gridDim.x*blockDim.x;
    __shared__ unsigned epoch,bad;
    if(!t){epoch=++l.state->seq[b];bad=l.state->fault;}
    __syncthreads();
    if(bad)return;
    auto& self=l.in->flags[0][b];
    auto& remote=l.peer[0]->flags[0][b];
    if(!t && !wait(&self.ack,epoch-1)){bad=1;atomicExch(&l.state->fault,1u);}
    __syncthreads();
    if(bad)return;
    for(int i=start;i<n/width;i+=step){
        uint4 pack;
        auto w=reinterpret_cast<Wire*>(&pack);
        #pragma unroll
        for(int j=0;j<width;j++)w[j]=Wire(src[i*width+j]);
        l.send[0][i]=pack;
    }
    __threadfence_system();
    __syncthreads();
    if(!t){
        release(&remote.ready,epoch);
        if(!wait(&self.ready,epoch)){bad=1;atomicExch(&l.state->fault,1u);}
    }
    __syncthreads();
    if(bad)return;
    for(int i=start;i<n/width;i+=step){
        uint4 pack=l.recv[0][i];
        auto w=reinterpret_cast<Wire*>(&pack);
        if constexpr(Max){
            #pragma unroll
            for(int j=0;j<width;j+=2){
                int k=i*width+j;
                float a=src[k],id=src[k+1],v=w[j],other=w[j+1];
                bool better=(v>a || (v==a && other<id));
                dst[k]=better?v:a;dst[k+1]=better?other:id;
            }
        }else{
            #pragma unroll
            for(int j=0;j<width;j++){
                int k=i*width+j;
                float a=float(Wire(src[k])),v=float(w[j]);
                float sum=l.rank ? (v+a) : (a+v);
                dst[k]=sum;
                apply(ep,k,sum);
            }
        }
    }
    __syncthreads();
    if(!t)release(&remote.ack,epoch);
}

// 1-round all-to-all exchange for TP3 (0, 1, 2) with deterministic ((r0 + r1) + r2) order.
template<class Wire,bool Max=false>
__global__ void allreduce_tp3(Link l,const float* src,float* dst,int n,Epilogue ep){
    int b=blockIdx.x,t=threadIdx.x;
    constexpr int width=16/sizeof(Wire);
    int start=b*blockDim.x+t,step=gridDim.x*blockDim.x;
    __shared__ unsigned epoch,bad;
    if(!t){epoch=++l.state->seq[b];bad=l.state->fault;}
    __syncthreads();
    if(bad)return;
    auto& self0=l.in->flags[0][b];
    auto& self1=l.in->flags[1][b];
    auto& rem0=l.peer[0]->flags[l.remote_slot[0]][b];
    auto& rem1=l.peer[1]->flags[l.remote_slot[1]][b];
    if(!t){
        if(!wait(&self0.ack,epoch-1) || !wait(&self1.ack,epoch-1)){
            bad=1;atomicExch(&l.state->fault,1u);
        }
    }
    __syncthreads();
    if(bad)return;
    for(int i=start;i<n/width;i+=step){
        uint4 pack;
        auto w=reinterpret_cast<Wire*>(&pack);
        #pragma unroll
        for(int j=0;j<width;j++)w[j]=Wire(src[i*width+j]);
        l.send[0][i]=pack;
        l.send[1][i]=pack;
    }
    __threadfence_system();
    __syncthreads();
    if(!t){
        release(&rem0.ready,epoch);
        release(&rem1.ready,epoch);
        if(!wait(&self0.ready,epoch) || !wait(&self1.ready,epoch)){
            bad=1;atomicExch(&l.state->fault,1u);
        }
    }
    __syncthreads();
    if(bad)return;
    for(int i=start;i<n/width;i+=step){
        uint4 p0=l.recv[0][i];
        uint4 p1=l.recv[1][i];
        auto w0=reinterpret_cast<Wire*>(&p0);
        auto w1=reinterpret_cast<Wire*>(&p1);
        if constexpr(Max){
            #pragma unroll
            for(int j=0;j<width;j+=2){
                int k=i*width+j;
                float bv=src[k],bid=src[k+1];
                float v0=w0[j],id0=w0[j+1];
                if(v0>bv || (v0==bv && id0<bid)){bv=v0;bid=id0;}
                float v1=w1[j],id1=w1[j+1];
                if(v1>bv || (v1==bv && id1<bid)){bv=v1;bid=id1;}
                dst[k]=bv;dst[k+1]=bid;
            }
        }else{
            #pragma unroll
            for(int j=0;j<width;j++){
                int k=i*width+j;
                float self_v=float(Wire(src[k]));
                float pv0=float(w0[j]);
                float pv1=float(w1[j]);
                // peer[0] = (rank+1)%3, peer[1] = (rank+2)%3.
                // Map to strict (r0, r1, r2) so every rank computes (r0 + r1) + r2 identically!
                float r0 = (l.rank == 0) ? self_v : ((l.rank == 1) ? pv1 : pv0);
                float r1 = (l.rank == 0) ? pv0    : ((l.rank == 1) ? self_v : pv1);
                float r2 = (l.rank == 0) ? pv1    : ((l.rank == 1) ? pv0 : self_v);
                float sum = (r0 + r1) + r2;
                dst[k]=sum;
                apply(ep,k,sum);
            }
        }
    }
    __syncthreads();
    if(!t){
        release(&rem0.ack,epoch);
        release(&rem1.ack,epoch);
    }
}

template<class Wire,bool Max=false>
inline void launch_allreduce(int blocks,int threads,cudaStream_t s,
                             Link l,const float* src,float* dst,int n,Epilogue ep){
    if(l.tp_size==2) allreduce_tp2<Wire,Max><<<blocks,threads,0,s>>>(l,src,dst,n,ep);
    else if(l.tp_size==3) allreduce_tp3<Wire,Max><<<blocks,threads,0,s>>>(l,src,dst,n,ep);
    else butterfly<Wire,Max><<<blocks,threads,0,s>>>(l,src,dst,n,ep);
}

struct Fabric {
    Box* inbox[4]={};
    Local* state[4]={};
    Link link[4]={};
    int dev[4]={};
    int tp_size=0;
    bool direct=false;
    bool init(const std::vector<int>& ids,int max_count,bool use_peer){
        tp_size=static_cast<int>(ids.size());
        if(tp_size<2 || tp_size>4)return false;
        direct=use_peer;
        for(int r=0;r<tp_size;r++){
            dev[r]=ids[r];
            if(cudaSetDevice(dev[r]))return false;
            if(direct)for(int j=0;j<tp_size;j++)if(r!=j){
                auto e=cudaDeviceEnablePeerAccess(ids[j],0);
                if(e==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();
                else if(e!=cudaSuccess)return false;
            }
            size_t bytes=sizeof(Box)+2*static_cast<size_t>(max_count)*sizeof(float);
            if(direct){
                if(cudaMalloc(inbox+r,bytes)||cudaMemset(inbox[r],0,sizeof(Box)))return false;
            }else{
                // The cards exchange through these pages, so they come from the socket most of them hang from.
                if(host_alloc_near(reinterpret_cast<void**>(inbox+r),bytes,cudaHostAllocMapped|cudaHostAllocPortable,ids))return false;
                *inbox[r]=Box{};
            }
            if(cudaMalloc(state+r,sizeof(Local))||cudaMemset(state[r],0,sizeof(Local))||
                cudaDeviceSynchronize())return false;
        }
        for(int r=0;r<tp_size;r++){
            auto& l=link[r];
            l.rank=r;l.tp_size=tp_size;l.in=inbox[r];l.state=state[r];
            if(tp_size==2){
                int p=r^1;
                l.peer[0]=inbox[p];
                l.peer[1]=nullptr;
                l.recv[0]=reinterpret_cast<uint4*>(l.in+1);
                l.send[0]=reinterpret_cast<uint4*>(l.peer[0]+1);
                l.recv[1]=l.send[1]=nullptr;
                l.remote_slot[0]=0;l.remote_slot[1]=0;
            }else if(tp_size==3){
                // On rank r:
                //   slot 0 receives from peer (r+1)%3, slot 1 receives from peer (r+2)%3.
                // Therefore when rank r sends to p0 = (r+1)%3, r == (p0+2)%3 -> p0's slot 1!
                // And when rank r sends to p1 = (r+2)%3, r == (p1+1)%3 -> p1's slot 0!
                int p0=(r+1)%3, p1=(r+2)%3;
                l.peer[0]=inbox[p0]; l.remote_slot[0]=1;
                l.peer[1]=inbox[p1]; l.remote_slot[1]=0;
                l.recv[0]=reinterpret_cast<uint4*>(l.in+1)+0*(max_count/4);
                l.recv[1]=reinterpret_cast<uint4*>(l.in+1)+1*(max_count/4);
                l.send[0]=reinterpret_cast<uint4*>(l.peer[0]+1)+1*(max_count/4);
                l.send[1]=reinterpret_cast<uint4*>(l.peer[1]+1)+0*(max_count/4);
            }else{
                for(int h=0;h<2;h++){
                    l.peer[h]=inbox[r^(1<<h)];
                    l.recv[h]=reinterpret_cast<uint4*>(l.in+1)+h*(max_count/4);
                    l.send[h]=reinterpret_cast<uint4*>(l.peer[h]+1)+h*(max_count/4);
                    l.remote_slot[h]=h;
                }
            }
        }
        return true;
    }
    ~Fabric(){
        for(int r=0;r<tp_size;r++)if(inbox[r]){
            cudaSetDevice(dev[r]);
            if(state[r])cudaFree(state[r]);
            if(direct)cudaFree(inbox[r]);else cudaFreeHost(inbox[r]);
        }
    }
};
}
