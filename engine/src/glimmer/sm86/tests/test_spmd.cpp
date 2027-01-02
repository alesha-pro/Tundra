// SPDX-License-Identifier: MIT
#include "glimmer/tp/spmd.hpp"
#include "glimmer/runtime/graph.cuh"
#include "strata/tp/comm.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
static_assert(Partition::for_rank(4,0,24).end == 24);
static_assert(Partition::for_rank(4,2,24).begin == 24);
static_assert(Partition::for_rank(4,0,28).end == 28);
static_assert(Partition::for_rank(4,2,28).begin == 28);
static_assert(Partition::forward_taps(24) == 2);
static_assert(Partition::forward_taps(26) == 3);
static_assert(Partition::forward_taps(28) == 3);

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

void test(bool host,bool eager,int cut=glimmer::spmd::kDefaultStageCut) {
    // Two logical pipeline stages on the same two GPUs, with reversed
    // ordinals for the second pair. Every pair and vertical link is real.
    const std::vector<int> ids{0,1,1,0};
    Rank ranks[4];
    tundra::mgpu::TransportConfig cfg;
    cfg.force_p2p_off=host;
    cfg.wire=tundra::mgpu::WireFormat::FP32_Strict;
    Group group(ids,Max,cfg,cut);
    const int fwd_taps=Partition::forward_taps(cut);
    for(int i=0;i<4;++i){
        ranks[i].init(ids[i]);
        group.bind(i,ranks[i].stream,ranks[i].partial);
    }
    const std::vector<int> widths=(cut==glimmer::spmd::kDefaultStageCut)
        ? std::vector<int>{1,2,3,4,5,6,7,8,16,64}
        : std::vector<int>{1,16};
    for(int m:widths){
        std::thread workers[4];
        std::exception_ptr errors[4]{};
        glimmer::Graph graph;
        for(int i=0;i<4;++i)workers[i]=std::thread([&,i] {
            try {
                auto& r=ranks[i];
                auto p=Partition::for_rank(4,i,cut);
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
            for(int j=0;j<5;++j)check_bytes(r.taps+j*std::max(m,16)*H,(j<fwd_taps?1:3)+i%2);
        }
    }
    std::printf("PASS mapped_requested=%d eager=%d cut=%d widths=%zu\n",host,eager,cut,widths.size());
}

// Surgical CUDA Graph racecheck localization ladder:
//   1gpu      -> single-device CUDA Graph (memset only)
//   fork_join -> 2-device CUDA Graph fork/join with zero peer exchange
//   transfer  -> 2-device CUDA Graph fork/join + transfer only
//   sum       -> 2-device CUDA Graph fork/join + SUM (all_reduce) only
//   boundary  -> 4-rank (2-GPU) CUDA Graph fork/join + boundary only
//   full      -> 4-rank (2-GPU) CUDA Graph full (reduce + boundary + exchange)
//   per_device -> 2 independent per-device CUDA Graphs (no cross-device edges) + Posted/Mapped SUM
void localize(const std::string& step,bool host) {
    constexpr int m = 16;
    if(step=="1gpu"){
        Rank r;
        r.init(0);
        glimmer::Graph g;
        check(g.capture(r.stream,[&](cudaStream_t st){
            return cudaMemsetAsync(r.partial,1,m*H*4,st);
        }),"1gpu capture");
        for(int k=0;k<2;++k)check(g.replay(r.stream),"1gpu replay");
        check(cudaStreamSynchronize(r.stream),"1gpu sync");
        std::printf("LOCALIZE PASS step=%s host=%d\n",step.c_str(),int(host));
        return;
    }
    if(step=="per_device"){
        const std::vector<int> ids{0,1};
        Rank ranks[2];
        tundra::mgpu::TransportConfig cfg;
        cfg.force_p2p_off=host;
        cfg.wire=tundra::mgpu::WireFormat::FP32_Strict;
        Group group(ids,Max,cfg);
        for(int i=0;i<2;++i){
            ranks[i].init(ids[i]);
            group.bind(i,ranks[i].stream,ranks[i].partial);
        }
        glimmer::Graph graphs[2];
        std::thread cap[2];
        std::exception_ptr errs[2]{};
        for(int i=0;i<2;++i)cap[i]=std::thread([&,i]{
            try{
                check(cudaSetDevice(ranks[i].dev),"dev");
                check(graphs[i].capture(ranks[i].stream,[&](cudaStream_t st){
                    check(cudaMemsetAsync(ranks[i].partial,i+1,m*H*4,st),"seed");
                    group.reduce(i,m,false);
                    return cudaGetLastError();
                }),"per_device capture");
            }catch(...){errs[i]=std::current_exception();group.cancel(errs[i]);}
        });
        for(auto& t:cap)t.join();
        for(auto& e:errs)if(e)std::rethrow_exception(e);
        // Launch two independent per-device graphs concurrently (no cross-device event edge).
        for(int rep=0;rep<2;++rep){
            std::thread run[2];
            for(int i=0;i<2;++i)run[i]=std::thread([&,i]{
                try{
                    check(cudaSetDevice(ranks[i].dev),"dev");
                    check(graphs[i].replay(ranks[i].stream),"per_device replay");
                    check(cudaStreamSynchronize(ranks[i].stream),"per_device sync");
                }catch(...){errs[i]=std::current_exception();}
            });
            for(auto& t:run)t.join();
            for(auto& e:errs)if(e)std::rethrow_exception(e);
        }
        group.verify();
        std::printf("LOCALIZE PASS step=%s host=%d\n",step.c_str(),int(host));
        return;
    }
    const bool four=(step=="boundary"||step=="full");
    const std::vector<int> ids=four?std::vector<int>{0,1,1,0}:std::vector<int>{0,1};
    const int nr=int(ids.size());
    Rank ranks[4];
    tundra::mgpu::TransportConfig cfg;
    cfg.force_p2p_off=host;
    cfg.wire=tundra::mgpu::WireFormat::FP32_Strict;
    Group group(ids,Max,cfg);
    for(int i=0;i<nr;++i){
        ranks[i].init(ids[i]);
        group.bind(i,ranks[i].stream,ranks[i].partial);
    }
    std::thread workers[4];
    std::exception_ptr errors[4]{};
    glimmer::Graph graph;
    for(int i=0;i<nr;++i)workers[i]=std::thread([&,i]{
        try{
            auto& r=ranks[i];
            auto p=Partition::for_rank(nr,i);
            check(cudaSetDevice(r.dev),"dev");
            auto enqueue=[&]{
                check(cudaMemsetAsync(r.partial,i+1,m*H*4,r.stream),"partial");
                if(step=="fork_join"){
                    // No transport exchange: only cross-device fork/join edges.
                }else if(step=="transfer"){
                    group.exchange(i,r.partial,r.remote,4);
                }else if(step=="sum"){
                    group.reduce(i,m,false);
                }else if(step=="boundary"){
                    check(cudaMemsetAsync(r.taps,i+1,5*m*H*2,r.stream),"taps");
                    check(cudaMemsetAsync(r.res,i+1,m*H*2,r.stream),"res");
                    check(cudaMemsetAsync(r.x,i+1,m*H*2,r.stream),"x");
                    group.boundary(i,m,r.res,r.x,r.taps,true,false);
                    group.boundary(i,m,r.res,r.x,r.taps,true,true);
                }else if(step=="full"){
                    check(cudaMemsetAsync(r.taps,i+1,5*m*H*2,r.stream),"taps");
                    check(cudaMemsetAsync(r.res,i+1,m*H*2,r.stream),"res");
                    check(cudaMemsetAsync(r.x,i+1,m*H*2,r.stream),"x");
                    if(!p.stage)group.reduce(i,m,false);
                    group.boundary(i,m,r.res,r.x,r.taps,true,false);
                    if(p.stage)group.reduce(i,m,false);
                    group.boundary(i,m,r.res,r.x,r.taps,true,true);
                    group.exchange(i,r.partial,r.remote,4);
                }else{
                    throw std::invalid_argument("unknown localize step: "+step);
                }
            };
            check(group.capture(i,graph,enqueue),"capture");
        }catch(...){errors[i]=std::current_exception();group.cancel(errors[i]);}
    });
    for(int i=0;i<nr;++i)workers[i].join();
    for(int i=0;i<nr;++i)if(errors[i])std::rethrow_exception(errors[i]);
    check(cudaSetDevice(0),"launch dev");
    for(int k=0;k<2;++k)check(graph.replay(ranks[0].stream),"replay");
    for(int i=0;i<nr;++i){
        check(cudaSetDevice(ranks[i].dev),"sync dev");
        check(cudaStreamSynchronize(ranks[i].stream),"sync");
    }
    group.verify();
    std::printf("LOCALIZE PASS step=%s host=%d\n",step.c_str(),int(host));
}
}

int main(int argc,char** argv) {
    int n=0;
    const bool is_1gpu=(argc>=3 && std::string(argv[1])=="--localize" && std::string(argv[2])=="1gpu");
    if(cudaGetDeviceCount(&n)!=cudaSuccess||n<(is_1gpu?1:2))return 77;
    try {
        if(argc>=3 && std::string(argv[1])=="--localize"){
            const bool host=(argc>=4 && std::atoi(argv[3])!=0);
            localize(argv[2],host);
            return 0;
        }
        const bool eager=std::getenv("TUNDRA_TEST_EAGER")!=nullptr;
        for(bool host:{false,true})if(argc==1||std::atoi(argv[1])==int(host)){
            test(host,eager,26);
            if(argc==1){
                test(host,eager,24);
                test(host,eager,28);
            }
        }
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
