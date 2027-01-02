// SPDX-License-Identifier: MIT
#include "glimmer/tp/spmd.hpp"
#include "glimmer/runtime/graph.cuh"
#include "strata/tp/comm.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

using glimmer::spmd::Group;
using glimmer::spmd::Partition;
using strata::tp::check;
namespace {
constexpr int H = Group::hidden, Max = 64;
static_assert(Partition::for_rank(2,1).end == 52);
static_assert(Partition::for_rank(4,0).end == 26);
static_assert(Partition::for_rank(4,2).begin == 26);
static_assert(Partition::for_rank(4,3).lane == 1);
struct Rank {
    cudaStream_t stream{};
    int dev{};
    float* partial{};
    unsigned short* taps{};
    unsigned short* x{};
    unsigned short* res{};
    float* remote{};
    void init(int id) {
        check(cudaSetDevice(dev=id),"device");
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
        check(cudaMalloc(&partial,H*Max*4),"partial");
        check(cudaMalloc(&taps,H*Max*5*2),"taps");
        check(cudaMalloc(&x,H*Max*2),"norm");
        check(cudaMalloc(&res,H*Max*2),"residual");
        check(cudaMalloc(&remote,4),"remote");
    }
    ~Rank() {
        cudaSetDevice(dev);
        cudaStreamDestroy(stream);
        cudaFree(partial);
        cudaFree(taps);
        cudaFree(x);
        cudaFree(res);
        cudaFree(remote);
    }
};

void test(bool host,bool eager) {
    // Two logical pipeline stages on the same two GPUs, with reversed
    // ordinals for the second pair. Every pair and vertical link is real.
    const std::vector<int> ids{0,1,1,0};
    Rank ranks[4];
    tundra::mgpu::TransportConfig cfg;
    cfg.force_p2p_off=host;
    cfg.wire=tundra::mgpu::WireFormat::FP32_Strict;
    Group group(ids,Max,cfg);
    for(int i=0;i<4;++i){
        ranks[i].init(ids[i]);
        group.bind(i,ranks[i].stream,ranks[i].partial);
    }
    for(int m:{1,2,3,4,5,6,7,8,16,64}){
        std::thread workers[4];
        std::exception_ptr errors[4]{};
        glimmer::Graph graph;
        for(int i=0;i<4;++i)workers[i]=std::thread([&,i] {
            try {
                auto& r=ranks[i];
                auto p=Partition::for_rank(4,i);
                check(cudaSetDevice(r.dev),"device");
                auto enqueue=[&]{
                    check(cudaMemsetAsync(r.partial,i+1,m*H*4,r.stream),"partial seed");
                    check(cudaMemsetAsync(r.taps,i+1,5*std::max(16,m)*H*2,r.stream),"taps seed");
                    check(cudaMemsetAsync(r.res,i+1,m*H*2,r.stream),"res seed");
                    check(cudaMemsetAsync(r.x,i+1,m*H*2,r.stream),"norm seed");
                    if(!p.stage)group.reduce(i,m,m>16);
                    group.boundary(i,m,r.res,r.x,r.taps,true,false);
                    if(p.stage)group.reduce(i,m,m>16);
                    group.boundary(i,m,r.res,r.x,r.taps,true,true);
                    group.exchange(i,r.partial,r.remote,4);
                };
                if(eager)enqueue();
                else check(group.capture(i,graph,enqueue),"capture");
            }catch(...){errors[i]=std::current_exception();group.cancel(errors[i]);}
        });
        for(auto& t:workers)t.join();
        for(auto& e:errors)if(e)std::rethrow_exception(e);
        check(cudaSetDevice(0),"launch device");
        if(!eager)for(int k=0;k<3;++k)check(graph.replay(ranks[0].stream),"replay");
        for(auto& r:ranks){
            check(cudaSetDevice(r.dev),"sync device");
            check(cudaStreamSynchronize(r.stream),"sync");
        }
        group.verify();
        for(int i=0;i<4;++i){
            auto& r=ranks[i];
            check(cudaSetDevice(r.dev),"read device");
            auto value=[](int v){float f;std::memset(&f,v,sizeof(f));return f;};
            float expected=value((i&2)+1)+value((i&2)+2);
            std::vector<float> x(m*H+1);
            check(cudaMemcpy(x.data(),r.partial,m*H*4,cudaMemcpyDeviceToHost),"read sum");
            check(cudaMemcpy(x.data()+m*H,r.remote,4,cudaMemcpyDeviceToHost),"read exchange");
            if(!std::all_of(x.begin(),x.end(),[&](float f){return f==expected;}))
                throw std::runtime_error("bad sum");
            auto check_bytes=[&](void* ptr,int v){
                std::vector<unsigned char> bytes(m*H*2);
                check(cudaMemcpy(bytes.data(),ptr,bytes.size(),cudaMemcpyDeviceToHost),"read boundary");
                if(!std::all_of(bytes.begin(),bytes.end(),[&](int n){return n==v;}))
                    throw std::runtime_error("bad boundary");
            };
            check_bytes(r.res,1+i%2);
            check_bytes(r.x,3+i%2);
            for(int j=0;j<5;++j)check_bytes(r.taps+j*std::max(m,16)*H,(j<3?1:3)+i%2);
        }
    }
    std::printf("PASS mapped_requested=%d eager=%d widths=10\n",host,eager);
}
}

int main(int argc,char** argv) {
    int n=0;
    if(cudaGetDeviceCount(&n)!=cudaSuccess||n<2)return 77;
    try {
        for(bool host:{false,true})if(argc==1||std::atoi(argv[1])==int(host))
            test(host,std::getenv("TUNDRA_TEST_EAGER")!=nullptr);
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
