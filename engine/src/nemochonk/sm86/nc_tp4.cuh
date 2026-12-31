// SPDX-License-Identifier: MIT
// Included after NcEngine::Impl. Each rank owns one ordinary single-device
// loader with a rank-local checkpoint view and a stream-private workspace.
// Supports generalized TP2, TP3, and TP4 with P2P or mapped-host collectives,
// optional certified 4-bit LM head, sparse-column W2, W4A8 prefill, TP2 mapped-host
// cold experts with lockstep live promotion, and lossless sampled MTP.
namespace tp {
struct Result {int count,ids[6];unsigned fault;float probability;};
__global__ void confidence(const float* sums,Result* result,const Local* state){
    float total=sums[threadIdx.x];
    for(int d=16;d;d>>=1)total+=__shfl_down_sync(0xffffffff,total,d);
    if(!threadIdx.x){
        result->probability=1.f/total;
        result->fault=state->fault;
    }
}
struct Input {int pos,token,teacher;};
__global__ void stage(const Input* pinned,Input* in,int* ids){
    *in=*pinned;
    ids[0]=in->token;
}
__global__ void begin(const Input* in,int* live,int delta){
    *live=in->pos+delta;
}
__global__ void candidate(float* pairs,const int* id,const float* score,int v_off,int n,int stride){
    int i=threadIdx.x;
    if(i<n){
        pairs[2*i]=score[stride*i];
        pairs[2*i+1]=float(id[stride*i]+v_off);
    }else if(i<6){
        pairs[2*i]=-FLT_MAX;pairs[2*i+1]=0;
    }
}
__global__ void pack_top_exact(float* pairs,const uint32_t* top_u32,int n){
    int i=threadIdx.x;
    if(i<n){
        pairs[2*i]=sm86::head_cert::ordered_u32_to_f32(top_u32[i]);
        pairs[2*i+1]=0.0f;
    }else if(i<6){
        pairs[2*i]=-FLT_MAX;pairs[2*i+1]=0.0f;
    }
}
__global__ void unpack_top_exact(const float* pairs,uint32_t* top_u32,int n){
    int i=threadIdx.x;
    if(i<n){
        top_u32[i]=sm86::head_cert::f32_to_ordered_u32(pairs[2*i]);
    }
}
__global__ void decision(const float* pairs,int* ids,int depth,Result* result,
                         const Local* state,const Input* in){
    if(!result){*ids=int(pairs[1]);return;}
    result->fault=state->fault;
    int emitted=0;
    do{
        int t=int(pairs[2*emitted+1]);
        result->ids[emitted++]=t;
        if(emitted>depth || in->teacher || t==2 || ids[emitted]!=t)break;
    }while(true);
    result->count=emitted;
}
__global__ void commit(const Result* result,const GdpState* all,
                       const __nv_bfloat16* hs,__nv_bfloat16* saved,int rows,int nh){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int row=result?result->count-1:rows-1;
    if(blockIdx.y==0 && i<3072)saved[i]=hs[row*3072+i];
    if(row==rows-1)return;
    const auto& a=all[blockIdx.y];
    const int q=nh*128*3, k=nh*384*3, v=nh*192*3, s=nh*64*128;
    if(i<q)a.q_conv[i]=a.q_conv_hist[q*row+i];
    if(i<k)a.k_conv[i]=a.k_conv_hist[k*row+i];
    if(i<v)a.v_conv[i]=a.v_conv_hist[v*row+i];
    if(i<s)a.ssm[i]=a.ssm_hist[s*row+i];
}
__global__ void commit_row(int row,const GdpState* all,
                           const __nv_bfloat16* hs,__nv_bfloat16* saved,int rows,int nh){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(blockIdx.y==0 && i<3072)saved[i]=hs[row*3072+i];
    if(row==rows-1)return;
    const auto& a=all[blockIdx.y];
    const int q=nh*128*3, k=nh*384*3, v=nh*192*3, s=nh*64*128;
    if(i<q)a.q_conv[i]=a.q_conv_hist[q*row+i];
    if(i<k)a.k_conv[i]=a.k_conv_hist[k*row+i];
    if(i<v)a.v_conv[i]=a.v_conv_hist[v*row+i];
    if(i<s)a.ssm[i]=a.ssm_hist[s*row+i];
}
struct Workspace {
    Link l{};
    Scatter scatter{};
    sm86::butterfly::Exchange<float> wide{};
    float* sum=nullptr;
    int* inverse=nullptr;
    GdpState* gdp=nullptr;
    Input *input=nullptr,*device_input=nullptr;
    Result *result=nullptr;
    cudaGraphExec_t exec[45]={}; // 6 widths x 5 regimes, then 5 draft offsets x 3 regimes
    int dev=-1;
    ~Workspace(){
        if(dev<0)return;
        cudaSetDevice(dev);
        for(auto x:exec)if(x)cudaGraphExecDestroy(x);
        if(input)cudaFreeHost(input);
    }
};
} // namespace tp

struct NcEngine::Tp {
    using B=__nv_bfloat16;
    static constexpr int H=3072,L=768;
    int tp_size=4;
    int total_vocab=262144;
    int V_rank[4]={65536,65536,65536,65536};
    int V_off[4]={0,65536,131072,196608};
    bool has_partial_moe=false;
    bool promote_live=false;
    bool corrupted=false;
    uint64_t tp_decode_steps=0;
    tp::Fabric fabric;
    NcEngine ranks[4];
    tp::Workspace work[4];
    tp::Result* host=nullptr;
    bool wire16=false;
    // The graph threads park outside generation. An acquire/release rendezvous
    // immediately before graph launch avoids waking one device ahead of its peers.
    struct alignas(64) Worker {
        std::thread thread;
        std::atomic<unsigned> ready{0},done{0};
        cudaError_t status=cudaSuccess;
        int core=-1;
        std::chrono::steady_clock::time_point time;
    };
    Worker lanes[4];
    std::atomic<unsigned> ticket{0},go{0};
    std::mutex lock;
    std::condition_variable wake;
    int command=-1;
    bool measure=false;
    double skew=0;
    unsigned launches=0;
    sm86::butterfly::Bells* bells=nullptr;
    static void pause(){
#ifdef __x86_64__
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
    static void wait(std::atomic<unsigned>& flag,unsigned target){
        while(flag.load(std::memory_order_acquire)!=target)pause();
    }
    void serve(int r){
        auto& lane=lanes[r];
        auto& w=work[r];
#ifdef __linux__
        if(lane.core>=0){
            cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(lane.core,&mask);
            if(pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask))lane.core=-1;
        }
#endif
        auto stream=ranks[r].impl_->gpus[0].stream;
        auto init=cudaSetDevice(w.dev);
        unsigned last=0;
        for(;;){
            if(ticket.load(std::memory_order_acquire)==last){
                std::unique_lock<std::mutex> guard(lock);
                wake.wait(guard,[&]{return ticket.load(std::memory_order_acquire)!=last;});
            }
            last=ticket.load(std::memory_order_acquire);
            int slot=command;
            if(slot<0)break;
            lane.ready.store(last,std::memory_order_release);
            wait(go,last);
            if(measure)lane.time=std::chrono::steady_clock::now();
            auto status=init?init:cudaGraphLaunch(w.exec[slot],stream);
            if(!status && r==0)status=cudaMemcpyAsync(host,w.result,sizeof(*host),cudaMemcpyDeviceToHost,stream);
            if(!status)status=cudaStreamSynchronize(stream);
            lane.status=status;
            lane.done.store(last,std::memory_order_release);
            for(int i=0;i<8192 && ticket.load(std::memory_order_acquire)==last;i++)pause();
        }
    }
    unsigned submit(int slot){
        unsigned next;
        {
            std::lock_guard<std::mutex> guard(lock);
            command=slot;
            next=ticket.load(std::memory_order_relaxed)+1;
            ticket.store(next,std::memory_order_release);
        }
        wake.notify_all();
        return next;
    }
    bool start(std::string& err){
#ifdef __linux__
        cpu_set_t mask;
        if(!sched_getaffinity(0,sizeof(mask),&mask)){
            int n=0;
            for(int c=0;c<CPU_SETSIZE&&n<tp_size;c++)
                if(CPU_ISSET(c,&mask)&&c!=sched_getcpu())lanes[n++].core=c;
        }
#endif
        try{
            for(int r=0;r<tp_size;r++)lanes[r].thread=std::thread([this,r]{serve(r);});
        }catch(const std::exception& ex){err=ex.what();return false;}
        return true;
    }
    bool run(int slot,std::string& err){
        unsigned next=submit(slot);
        for(int r=0;r<tp_size;r++)wait(lanes[r].ready,next);
        go.store(next,std::memory_order_release);
        for(int r=0;r<tp_size;r++)wait(lanes[r].done,next);
        for(int r=0;r<tp_size;r++)if(lanes[r].status!=cudaSuccess){err=cudaGetErrorString(lanes[r].status);return false;}
        return true;
    }
    void record(){
        auto lo=lanes[0].time,hi=lo;
        for(int r=0;r<tp_size;r++){lo=std::min(lo,lanes[r].time);hi=std::max(hi,lanes[r].time);}
        skew+=std::chrono::duration<double,std::micro>(hi-lo).count();launches++;
    }
    ~Tp(){
        submit(-1);
        for(int r=0;r<tp_size;r++)if(lanes[r].thread.joinable())lanes[r].thread.join();
        if(measure&&launches)std::fprintf(stderr,"[launch] count=%u mean_us=%.4f\n",
            launches,skew/launches);
        for(int r=0;r<tp_size;r++)if(work[r].dev>=0){
            cudaSetDevice(work[r].dev);
            cudaStreamSynchronize(ranks[r].impl_->gpus[0].stream);
        }
        if(host)cudaFreeHost(host);
        if(bells)cudaFreeHost(bells);
    }
    struct RankBarrier {
        int total = 1;
        std::mutex mu;
        std::condition_variable cv;
        int arrived = 0;
        int gen = 0;
        bool aborted = false;
        explicit RankBarrier(int n) : total(n) {}
        void sync() {
            if (total <= 1) return;
            std::unique_lock<std::mutex> lk(mu);
            if (aborted) throw std::runtime_error("TP peer rank aborted");
            const int g = gen;
            if (++arrived == total) {
                arrived = 0;
                ++gen;
                cv.notify_all();
            } else {
                cv.wait(lk, [&] { return aborted || gen != g; });
                if (aborted) throw std::runtime_error("TP peer rank aborted");
            }
        }
        void abort() {
            std::lock_guard<std::mutex> lk(mu);
            aborted = true;
            cv.notify_all();
        }
    };
    template<class F> bool parallel(F fn,std::string& err,RankBarrier* bar=nullptr){
        std::thread threads[4];
        std::string errors[4];
        for(int r=0;r<tp_size;r++)threads[r]=std::thread([&,r]{
            try{
                if(!fn(r,errors[r])){
                    if(errors[r].empty())errors[r]="unknown rank failure";
                    if(bar)bar->abort();
                }
            }
            catch(const std::exception& e){
                errors[r]=e.what();
                if(bar)bar->abort();
            }
        });
        for(int r=0;r<tp_size;r++)threads[r].join();
        for(int r=0;r<tp_size;r++)if(!errors[r].empty()){
            err="rank "+std::to_string(r)+": "+errors[r];return false;
        }
        return true;
    }

    bool init(NcEngine& root,std::string& err){
        auto& o=root.opts_;
        Cvec cvec;
        if(!cvec.read(o,root.cfg_,err))return false;
        LoraData lora_data;
        if(!lora_data.read(o,root.cfg_,err))return false;
        root.impl_->additive_cvec = cvec.additive;
        auto& ids=o.gpu_ids;
        tp_size=int(ids.size());
        if(tp_size<2 || tp_size>4){err="TP supports 2, 3, or 4 GPUs";return false;}
        total_vocab=root.cfg_.vocab_size;
        for(int r=0;r<tp_size;r++){
            auto vr=SafetensorsDir::tp_slice_range(total_vocab,tp_size,r,64);
            V_off[r]=vr.first;
            V_rank[r]=vr.second;
        }
        bool peer=tp::probe(ids);
        for(int id:ids)if(nc_device_sm_version(id)<80){
            err="TP requires sm_80 or newer";return false;
        }
        wire16=o.tp_wire=="bf16";
        if(!fabric.init(ids,o.max_chunk*(H+L),peer)){
            err="cannot initialize TP transport";return false;
        }
        NC_CUDA_CHECK(cudaMallocHost(&host,sizeof(tp::Result)));
        promote_live=o.eff_promote_live();
        bool ok=parallel([&](int r,std::string& err){
            auto opts=o;
            // The root alone gates drafts, after all shards reduce mass.
            opts.mtp_floor=0;
            opts.placement="split";opts.gpu_ids={ids[r]};
            opts.stable=opts.graphs=true;opts.cpu_threads=1;
            opts.promote_thresh=0;opts.quiet=true;
            opts.fixed_slots=(tp_size==4)?512:-1;
            if(tp_size==2 && opts.vram_reserve_gib<0) opts.vram_reserve_gib=0.75;
            if(tp_size==2 && !opts.eff_sparse_w2()){
                opts.stage_min=7;
                opts.stage_batch=32;
            }
            auto& e=ranks[r];
            if(!e.load_local(opts,r,err,&cvec,tp_size,&lora_data))return false;
            auto& a=*e.impl_;
            auto& g=a.gpus[0];
            auto& w=work[r];w.l=fabric.link[r];w.dev=g.dev_id;
            NC_CUDA_CHECK(cudaSetDevice(w.dev));
            NC_CUDA_CHECK(cudaMallocHost(&w.input,sizeof(tp::Input)));
            if(!(w.device_input=g.dev_alloc<tp::Input>(1,err)))return false;
            a.gate_counts=g.dev_alloc<unsigned>(6*6,err);
            if(!a.gate_counts)return false;
            NC_CUDA_CHECK(cudaMemset(a.gate_counts,0,36*sizeof(unsigned)));
            a.partial=g.dev_alloc<float>(o.max_chunk*(H+L),err);
            w.sum=g.dev_alloc<float>(o.max_chunk*(H+L),err);
            w.result=g.dev_alloc<tp::Result>(1,err);
            w.gdp=g.dev_alloc<GdpState>(32,err);
            if(!w.gdp||!w.result||!w.sum||!a.partial)return false;
            NC_CUDA_CHECK(cudaMemcpy(w.gdp,a.gdp_states.data(),32*sizeof(GdpState),cudaMemcpyHostToDevice));
            if(e.placement_.total_vram_experts < e.placement_.total_moe_experts){
                NC_CUDA_CHECK(cudaMallocHost(&g.h_tp_swap,a.eb.total()));
                if(r==0 && promote_live){
                    g.d_tp_hits=g.dev_alloc<uint32_t>(29*512,err);
                    if(!g.d_tp_hits)return false;
                    NC_CUDA_CHECK(cudaMemset(g.d_tp_hits,0,29*512*sizeof(uint32_t)));
                }
            }
            if(!g.h_head_counts){
                constexpr int MMAX=sm86::head_cert::kHeadMaxRows;
                constexpr int CMAX=sm86::head_cert::kHeadMaxCands;
                g.head_scratch.cand_count  = g.dev_alloc<int32_t>(MMAX,err);
                g.head_scratch.cand_ids    = g.dev_alloc<int32_t>(size_t(MMAX)*CMAX,err);
                g.head_scratch.cand_logits = g.dev_alloc<float>(size_t(MMAX)*CMAX,err);
                g.head_scratch.out_maxval  = g.dev_alloc<float>(MMAX,err);
                if(!g.head_scratch.cand_count||!g.head_scratch.cand_ids||
                   !g.head_scratch.cand_logits||!g.head_scratch.out_maxval)return false;
                NC_CUDA_CHECK(cudaMallocHost(&g.h_head_counts,MMAX*sizeof(int32_t)));
                NC_CUDA_CHECK(cudaMallocHost(&g.h_head_ids,size_t(MMAX)*CMAX*sizeof(int32_t)));
                NC_CUDA_CHECK(cudaMallocHost(&g.h_head_logits,size_t(MMAX)*CMAX*sizeof(float)));
                NC_CUDA_CHECK(cudaMallocHost(&g.h_head_max_lb,MMAX*sizeof(uint32_t)));
            }
            NC_CUDA_CHECK(cudaDeviceSynchronize());
            a.tok_embeddings.reset();
            return true;
        },err);
        if(!ok)return false;

        // Fail-closed validation of all partial-VRAM / sparse-W2 rank scratch capacities BEFORE starting workers.
        has_partial_moe = false;
        for(int r=0;r<tp_size;r++){
            auto& e=ranks[r];
            auto& a=*e.impl_;
            auto& g=a.gpus[0];
            if(e.placement_.total_vram_experts < e.placement_.total_moe_experts)
                has_partial_moe = true;
            const int k = e.cfg_.num_experts_per_tok;
            const int I_r = e.cfg_.expert_hidden_dim;
            const size_t q8_per_tok = static_cast<size_t>(L / 32) + static_cast<size_t>(k) * static_cast<size_t>(I_r / 32);
            const size_t min_dec_blocks = static_cast<size_t>(6) * q8_per_tok;
            const int step_bf16 = g.max_inter_pairs / k;
            const int step_q8 = (g.mx_work.q && g.mx_work.scales && q8_per_tok > 0)
                ? static_cast<int>(g.mx_q_blocks / q8_per_tok) : 0;
            const int step_tiles = (g.mx_max_tiles > 511)
                ? std::max(0, (g.mx_max_tiles - 511) * 16 / k) : 0;
            auto check_moe = [&](const MoeLayerWeights& m) -> bool {
                if (!m.d_expert_ptrs && !m.w2_col_blocked) return true;
                if (!g.mx_work.q || !g.mx_work.scales || !g.mx_work.tiles || !g.d_compact_counts) {
                    err = "rank " + std::to_string(r) + ": missing Q8/tile scratch for partial or sparse-W2 TP layout";
                    return false;
                }
                if (g.mx_q_blocks < min_dec_blocks) {
                    err = "rank " + std::to_string(r) + ": Q8 decode scratch too small for TP layout";
                    return false;
                }
                const bool staged_tp2 = m.d_expert_ptrs && !m.w2_col_blocked && g.slab[0] && g.slab_size > 0 && m.h_cold_mapped;
                if (staged_tp2) {
                    if (!g.h_topk_ids || !g.copy_stream) {
                        err = "rank " + std::to_string(r) + ": missing host staging resources for partial TP prefill";
                        return false;
                    }
                } else if (std::min({step_bf16, step_q8, step_tiles}) < 1) {
                    err = "rank " + std::to_string(r) + ": prefill scratch too small for partial or sparse-W2 TP layout";
                    return false;
                }
                return true;
            };
            for (const auto& blk : a.blocks) {
                if (blk.spec.ffn == FfnKind::MOE && !check_moe(blk.moe)) return false;
            }
            if (a.mtp.loaded && !check_moe(a.mtp.moe)) return false;
        }
        measure=o.tp_measure_launch;
        if((tp_size==4 || tp_size==3) && peer && o.tp_rsag && o.max_chunk>=256){
            int elems=o.max_chunk*(H+L);
            size_t sz=(tp_size==4)?tp::Scatter::size(elems):tp::Scatter::size_tp3(elems);
            int stride=(tp_size==4)?(elems/16):(elems/12);
            for(int r=0;r<tp_size;r++){
                auto& w=work[r];
                auto& g=ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(w.dev));
                auto* ptr=g.dev_alloc<uint8_t>(sz,err);
                if(!ptr)return false;
                NC_CUDA_CHECK(cudaMemsetAsync(ptr,0,sizeof(tp::Mail),g.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                for(int j=0;j<tp_size;j++)work[j].scatter.box[r]=reinterpret_cast<tp::Mail*>(ptr);
                w.scatter.rank=r;
                w.scatter.stride=stride;
                w.scatter.fault=&w.l.state->fault;
            }
        }
        if(tp_size==4 && peer && o.tp_wide && !wire16){
            // GA102 over PCIe has no native peer atomics. Only the naturally
            // aligned flags are mapped. Payloads stay in probed peer memory.
            NC_CUDA_CHECK(cudaHostAlloc(&bells,4*sizeof(*bells),cudaHostAllocPortable|cudaHostAllocMapped));
            for(int r=0;r<4;r++){
                auto& w=work[r];auto& x=w.wide;
                auto& g=ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(w.dev));
                x.stride=(o.tp_wide_verify?4:1)*(H+L);x.rank=r;x.T=1;x.x=ranks[r].impl_->partial;
                x.sum=w.sum+H;x.fault=&w.l.state->fault;
                bells[r]={};
                x.counter=g.dev_alloc<sm86::butterfly::Epoch>(1,err);
                float* payload=g.dev_alloc<float>(4*x.stride,err);
                if(!x.counter||!payload)return false;
                NC_CUDA_CHECK(cudaMemsetAsync(x.counter,0,sizeof(*x.counter),g.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                for(int j=0;j<4;j++){work[j].wide.box[r]=payload;work[j].wide.bells[r]=bells+r;}
            }
        }
        if(o.tp_parallel && o.graphs && !start(err))return false;
        auto& pl=root.placement_=ranks[0].placement_;
        root.impl_->active_lora_key = group_lora_digest();
        pl.num_gpus=tp_size;pl.gpu_ids=ids;
        pl.block_start.assign(tp_size,0);pl.block_end.assign(tp_size,40);
        pl.vram_slots_per_moe.clear();
        pl.dense_gib.clear();pl.kv_state_gib.clear();pl.expert_vram_gib.clear();
        double ram_sum=0.0;
        for(int r=0;r<tp_size;r++){
            auto& p=ranks[r].placement_;
            pl.vram_slots_per_moe.push_back(p.vram_slots_per_moe[0]);
            pl.dense_gib.push_back(p.dense_gib[0]);
            pl.kv_state_gib.push_back(p.kv_state_gib[0]);
            pl.expert_vram_gib.push_back(p.expert_vram_gib[0]);
            ram_sum+=p.expert_ram_gib;
        }
        pl.expert_ram_gib=ram_sum;
        if(!o.quiet){
            auto& a0=*ranks[0].impl_;
            std::fprintf(stderr,"[tp%d] %s weights=%s fast_gdp=%d sparse_w2=%d fast_head=%d kv=%s(%s) wire=%s shared=%s graphs=%d\n",
                tp_size,peer?"direct":"mapped-host",o.weights_mode.c_str(),
                int(a0.fast_gdp),int(a0.sparse_w2),int(a0.fast_head),
                nc_kv_type_name(o.kv_type),o.kv_place==NcKvPlace::RAM?"ram":"vram",
                o.tp_wire.c_str(),o.tp_replicate_shared?"replicated":"sharded",int(o.graphs));
            std::fprintf(stderr,"[tp%d] slots/MoE=",tp_size);
            for(int r=0;r<tp_size;r++)std::fprintf(stderr,"%s%d",r?",":"",pl.vram_slots_per_moe[r]);
            std::fprintf(stderr,"/512 cold_mapped_ram=%.2f GiB promote_live=%d\n",
                pl.expert_ram_gib,int(has_partial_moe && promote_live));
        }
        return true;
    }

    bool check_rank_faults(std::string& err){
        for(int r=0;r<tp_size;++r){
            auto& w=work[r];
            if(!w.l.state) continue;
            unsigned f=0;
            cudaError_t rc=cudaSetDevice(w.dev);
            if(rc==cudaSuccess) rc=cudaMemcpy(&f,&w.l.state->fault,sizeof(unsigned),cudaMemcpyDeviceToHost);
            if(rc!=cudaSuccess){
                corrupted=true;
                err="rank "+std::to_string(r)+": "+cudaGetErrorString(rc);
                return false;
            }
            if(f!=0u){
                corrupted=true;
                err="TP failed to exchange data, reload required";
                return false;
            }
        }
        return true;
    }

    // Lockstep live expert promotion for partial-VRAM TP (e.g. TP2/partial TP3):
    // Runs on host every 32 decode steps between CUDA graph launches (zero graph recapture, zero races).
    // Fails closed with reload required if any CUDA copy or sync fails.
    bool maybe_promote_tp_live(NcEngine& root,std::string& err){
        if(!has_partial_moe || !promote_live) return true;
        auto& g0=ranks[0].impl_->gpus[0];
        if(!g0.d_tp_hits) return true;
        if(++tp_decode_steps % 32 != 0) return true;

        auto fail_sync=[&](int r,const char* what,cudaError_t rc)->bool{
            corrupted=true;
            for(int j=0;j<tp_size;++j){
                if(cudaSetDevice(work[j].dev)==cudaSuccess)
                    cudaStreamSynchronize(ranks[j].impl_->gpus[0].stream);
            }
            err="TP live promotion failed on rank "+std::to_string(r)+" ("+what+"): "+
                cudaGetErrorString(rc)+", reload required";
            return false;
        };

        // Ensure all ranks have finished their previous step before touching d_expert_ptrs.
        for(int r=0;r<tp_size;r++){
            cudaError_t rc=cudaSetDevice(work[r].dev);
            if(rc!=cudaSuccess) return fail_sync(r,"cudaSetDevice",rc);
            rc=cudaStreamSynchronize(ranks[r].impl_->gpus[0].stream);
            if(rc!=cudaSuccess) return fail_sync(r,"pre-swap sync",rc);
        }
        uint32_t hits[29*512];
        cudaError_t rc=cudaSetDevice(work[0].dev);
        if(rc!=cudaSuccess) return fail_sync(0,"cudaSetDevice",rc);
        rc=cudaMemcpy(hits,g0.d_tp_hits,sizeof(hits),cudaMemcpyDeviceToHost);
        if(rc!=cudaSuccess) return fail_sync(0,"read hits",rc);
        rc=cudaMemset(g0.d_tp_hits,0,sizeof(hits));
        if(rc!=cudaSuccess) return fail_sync(0,"clear hits",rc);

        // Gather matching MoE layer pointers across ranks
        auto get_moe=[&](int r,int idx)->MoeLayerWeights*{
            auto& a=*ranks[r].impl_;
            if(idx==28) return a.mtp.loaded ? &a.mtp.moe : nullptr;
            for(auto& b:a.blocks){
                if(b.spec.ffn==FfnKind::MOE && b.spec.moe_idx==idx) return &b.moe;
            }
            return nullptr;
        };

        for(int idx=0;idx<29;++idx){
            auto* m0=get_moe(0,idx);
            if(!m0 || !m0->d_expert_ptrs || m0->cold_slots<=0) continue;
            const uint32_t* lh=hits+idx*512;

            // Find cold candidates with >= 3 hits and VRAM victims with lowest hits
            std::vector<int> cold_cands, vram_victims;
            for(int e=0;e<512;++e){
                if(m0->expert_to_slot[e]<0 && lh[e]>=3) cold_cands.push_back(e);
                else if(m0->expert_to_slot[e]>=0) vram_victims.push_back(e);
            }
            if(cold_cands.empty() || vram_victims.empty()) continue;
            std::sort(cold_cands.begin(),cold_cands.end(),[&](int a,int b){
                return lh[a]!=lh[b] ? lh[a]>lh[b] : a<b;
            });
            std::sort(vram_victims.begin(),vram_victims.end(),[&](int a,int b){
                return lh[a]!=lh[b] ? lh[a]<lh[b] : a<b;
            });

            const int max_swaps=std::min<int>({4,(int)cold_cands.size(),(int)vram_victims.size()});
            std::vector<std::pair<int,int>> swaps; // (hot_cold_e, victim_vram_e)
            for(int k=0;k<max_swaps;++k){
                int he=cold_cands[k], ve=vram_victims[k];
                if(lh[he] <= lh[ve] + 1) break;
                // Only swap if every rank agrees on residency status (lockstep safety)
                bool all_agree=true;
                for(int r=1;r<tp_size;++r){
                    auto* mr=get_moe(r,idx);
                    if(!mr || !mr->d_expert_ptrs || mr->expert_to_slot[he]>=0 || mr->expert_to_slot[ve]<0){
                        all_agree=false; break;
                    }
                }
                if(all_agree) swaps.push_back({he,ve});
            }
            if(swaps.empty()) continue;

            for(int r=0;r<tp_size;++r){
                auto& a=*ranks[r].impl_;
                auto& g=a.gpus[0];
                auto* mr=get_moe(r,idx);
                rc=cudaSetDevice(g.dev_id);
                if(rc!=cudaSuccess) return fail_sync(r,"cudaSetDevice",rc);
                const size_t stride=a.eb.total();
                for(const auto& sw:swaps){
                    const int he=sw.first, ve=sw.second;
                    const int vslot=mr->expert_to_slot[ve];
                    const int cslot=mr->cold_slot_of_expert[he];
                    uint8_t* vptr=mr->gpu_slot_base(vslot,a.eb);
                    uint8_t* h_cptr=mr->h_cold_mapped + static_cast<size_t>(cslot)*stride;
                    uint8_t* d_cptr=mr->d_cold_mapped + static_cast<size_t>(cslot)*stride;

                    rc=cudaMemcpyAsync(g.h_tp_swap,vptr,stride,cudaMemcpyDeviceToHost,g.stream);
                    if(rc!=cudaSuccess) return fail_sync(r,"swap D2H",rc);
                    rc=cudaStreamSynchronize(g.stream);
                    if(rc!=cudaSuccess) return fail_sync(r,"swap D2H sync",rc);
                    rc=cudaMemcpyAsync(vptr,h_cptr,stride,cudaMemcpyHostToDevice,g.stream);
                    if(rc!=cudaSuccess) return fail_sync(r,"swap H2D",rc);
                    rc=cudaStreamSynchronize(g.stream);
                    if(rc!=cudaSuccess) return fail_sync(r,"swap H2D sync",rc);
                    std::memcpy(h_cptr,g.h_tp_swap,stride);

                    mr->expert_to_slot[ve]=-1;
                    mr->expert_to_slot[he]=vslot;
                    mr->slot_to_expert[vslot]=he;
                    mr->cold_slot_of_expert[he]=-1;
                    mr->cold_slot_of_expert[ve]=cslot;
                    mr->cold_slot_to_expert[cslot]=ve;
                    mr->h_expert_ptrs[he]=vptr;
                    mr->h_expert_ptrs[ve]=d_cptr;
                }
                rc=cudaMemcpyAsync(mr->d_expert_ptrs,mr->h_expert_ptrs.data(),
                                   512*sizeof(const uint8_t*),cudaMemcpyHostToDevice,g.stream);
                if(rc!=cudaSuccess) return fail_sync(r,"publish ptrs",rc);
            }
            root.stats_.lru_promotions += swaps.size();
        }
        for(int r=0;r<tp_size;r++){
            rc=cudaSetDevice(work[r].dev);
            if(rc!=cudaSuccess) return fail_sync(r,"post-swap setDevice",rc);
            rc=cudaStreamSynchronize(ranks[r].impl_->gpus[0].stream);
            if(rc!=cudaSuccess) return fail_sync(r,"post-swap sync",rc);
        }
        return true;
    }

    bool any_head_lora() const noexcept {
        for(int r=0;r<tp_size;++r){
            if(ranks[r].impl_ && ranks[r].impl_->has_head_lora()) return true;
        }
        return false;
    }

    uint64_t group_lora_digest() const noexcept {
        uint64_t combined = 0xcbf29ce484222325ULL;
        bool any = false;
        for(int r=0;r<tp_size;++r){
            const uint64_t rk = ranks[r].impl_ ? ranks[r].impl_->active_lora_key : 0ULL;
            if(rk == 0ULL) continue;
            any = true;
            const uint64_t mix = rk ^ (static_cast<uint64_t>(r + 1) * 0x9e3779b97f4a7c15ULL);
            combined ^= mix + 0x9e3779b97f4a7c15ULL + (combined << 6) + (combined >> 2);
        }
        return any ? combined : 0ULL;
    }

    struct Pass {
        Impl& a;
        GpuCtx& g;
        NcConfig& c;
        tp::Workspace& w;
        bool wire16;
        cudaStream_t s;
        int tp_size=4;
        int v_rank=65536;
        int v_off=0;
        bool full_logits_mode=false;
        RankBarrier* barrier=nullptr;
        bool group_head_lora=false;
        // Keep the same stripe owners across a multi-chunk prefill. A local
        // stream sync does not mean that every peer has consumed its inbox.
        int prefill_rows=0;
        bool image=false;
        using Slot=GpuCtx::Slot;
        void sync_collective(){
            if(barrier && !a.capturing_step) barrier->sync();
        }
        void linear(const B* x,const NcLinearWeight& weight,B* y,int n){
            nc_linear(g.cublas,x,weight,y,n,g.d_fp8_deq,s);
        }
        void activated(const B* x,NcLinearWeight weight,B* y,int n,
                       int block_idx=-1,tundra::core::LoraTarget up_target=tundra::core::LoraTarget::Count){
            const bool has_up = (block_idx >= 0) && a.has_lora(block_idx, up_target);
            if(!has_up && n<=6 && (weight.bf16 || weight.act))weight.relu_scale=c.clamp_scale;
            weight.pack_relu=has_up ? nullptr : g.slot(Slot::Relu,n);
            linear(x,g.prepared(weight,Slot::Ffn,n),y,n);
            if(has_up)a.apply_lora_bf16_to_bf16(block_idx,up_target,x,c.dim,y,weight.N,n,s);
            if(!weight.relu_scale)nc_clamped_relu2_inplace(y,n*weight.N,c.clamp_scale,s);
        }
        void project(const B* x,const NcLinearWeight& weight,float* y,int n){
            nc_linear_f32(g.cublas,x,weight,y,n,g.d_fp8_deq,s);
        }
        void reduce(int n,bool shortcut,const WideConnWeights* wc,B* out=nullptr,B* extra=nullptr){
            tp::Epilogue ep{out,H*n};
            if(wc){
                ep.streams=g.d_streams;ep.write=wc->d_write_logit;ep.ret=wc->d_ret_logit;
                ep.extra=extra;ep.forget=c.wide_max_forget;
            }
            int count=n*(H+(shortcut?L:0));
            int rows=std::max(n,prefill_rows);
            int blocks=rows>6?a.stripes:(rows>1?4:1);
            if(tp_size==4 && n>=256 && w.scatter.stride){
                if(wire16||a.pp_bf16)
                    tp::reduce_scatter_gather<__nv_bfloat16><<<blocks,256,0,s>>>(w.scatter,a.partial,w.sum,count,ep);
                else tp::reduce_scatter_gather<float><<<blocks,256,0,s>>>(w.scatter,a.partial,w.sum,count,ep);
            } else if(tp_size==3 && n>=256 && w.scatter.stride){
                if(wire16||a.pp_bf16)
                    tp::reduce_scatter_gather_tp3<__nv_bfloat16><<<blocks,256,0,s>>>(w.scatter,a.partial,w.sum,count,ep);
                else tp::reduce_scatter_gather_tp3<float><<<blocks,256,0,s>>>(w.scatter,a.partial,w.sum,count,ep);
            } else if(wire16 || (a.pp_bf16 && n>6)){
                tp::launch_allreduce<__nv_bfloat16,false>(blocks,256,s,w.l,a.partial,w.sum,count,ep);
            } else {
                tp::launch_allreduce<float,false>(blocks,256,s,w.l,a.partial,w.sum,count,ep);
            }
            sync_collective();
        }
        void route(MoeLayerWeights& m,const B* x,int n,int block_idx=-1){
            auto& eb=a.eb;
            int k=c.num_experts_per_tok;
            project(x,m.gate,g.d_router_logits,n);
            if(block_idx>=0)a.apply_lora_bf16(block_idx,tundra::core::LoraTarget::MoeRouter,x,c.dim,g.d_router_logits,512,n,s);
            nc_moe_router_topk(g.d_router_logits,m.router_biases,g.d_topk_ids,g.d_topk_wts,
                n,512,k,c.routed_scale,c.router_bias_in_score_space,s);
            if(g.d_tp_hits && m.moe_idx>=0 && m.moe_idx<29 && n<=6){
                k_count_expert_hits<<<1,64,0,s>>>(g.d_topk_ids,n*k,g.d_tp_hits+m.moe_idx*512);
            }
            linear(x,g.prepared(m.down_proj,Slot::Shortcut,n),g.d_latent_in,n);
            if(block_idx>=0)a.apply_lora_bf16_to_bf16(block_idx,tundra::core::LoraTarget::FfnRoutedDown,x,c.dim,g.d_latent_in,L,n,s);
            sm86::mx::Pool pool{m.d_expert_pool,eb.total(),eb.w1_packed,eb.w1_packed+eb.w1_scale,
                                eb.w1_packed+eb.w1_scale+eb.w2_packed};
            if(a.has_moe_lora(block_idx)){
                a.run_moe_lora_gpu_rows(g,m,pool,c,block_idx,g.d_latent_in,g.d_topk_ids,g.d_topk_wts,
                                        nullptr,a.partial+n*H,n);
                return;
            }
            if(m.d_expert_ptrs){
                // TP2/partial-TP path: unified VRAM + mapped-host cold experts via d_expert_ptrs.
                if(n<=6){
                    if(m.w2_col_blocked){
                        sm86::sparse_w2::routed_decode_sparse_w2_sm86<true>(
                            g.d_latent_in,pool,m.d_expert_ptrs,nullptr,g.d_topk_ids,g.d_topk_wts,
                            g.mx_work,a.partial+n*H,n,c.expert_hidden_dim,c.clamp_scale,s,false);
                    } else {
                        sm86::sparse_w2::routed_decode_dp4a_ptr_sm86<true>(
                            g.d_latent_in,pool,m.d_expert_ptrs,nullptr,g.d_topk_ids,g.d_topk_wts,
                            g.mx_work,a.partial+n*H,n,c.expert_hidden_dim,c.clamp_scale,s,false);
                    }
                } else if(!m.w2_col_blocked && g.slab[0] && g.slab_size>0 && m.h_cold_mapped){
                    // Double-buffered async DMA staging for TP2 partial-VRAM prefill:
                    // runs all resident experts on Tensor Cores overlapped with 11.5 GB/s/GPU
                    // pinned H2D DMA of cold experts, then runs cold batches on Tensor Cores.
                    auto chk=[](cudaError_t rc,const char* what){
                        if(rc!=cudaSuccess)
                            throw std::runtime_error(std::string("TP staged prefill ")+what+": "+cudaGetErrorString(rc));
                    };
                    chk(cudaMemcpyAsync(g.h_topk_ids,g.d_topk_ids,static_cast<size_t>(n)*k*sizeof(int32_t),
                                        cudaMemcpyDeviceToHost,s),"topk D2H");
                    chk(cudaStreamSynchronize(s),"topk sync");
                    int counts[512]={};
                    for(int i=0;i<n*k;++i){
                        int e=g.h_topk_ids[i];
                        if(e>=0 && e<512) ++counts[e];
                    }
                    int cold[512];
                    int n_cold=0;
                    for(int e=0;e<512;++e){
                        if(counts[e]>0 && m.expert_to_slot[e]<0) cold[n_cold++]=e;
                    }
                    const int batch=g.slab_size;
                    const int n_batches=(n_cold+batch-1)/batch;
                    auto start_dma=[&](int bi){
                        const int b=bi&1;
                        const int i0=bi*batch;
                        const int cnt=std::min(batch,n_cold-i0);
                        chk(cudaStreamWaitEvent(g.copy_stream,g.used[b],0),"wait used");
                        for(int j=0;j<cnt;++j){
                            const int e=cold[i0+j];
                            const int cslot=m.cold_slot_of_expert[e];
                            chk(cudaMemcpyAsync(g.slab[b]+static_cast<size_t>(j)*eb.total(),
                                                m.h_cold_mapped+static_cast<size_t>(cslot)*eb.total(),
                                                eb.total(),cudaMemcpyHostToDevice,g.copy_stream),"cold H2D");
                        }
                        chk(cudaEventRecord(g.ready[b],g.copy_stream),"record ready");
                    };
                    if(n_batches>0) start_dma(0);
                    if(m.vram_slots>0){
                        sm86::mx::SlabMap res_map;
                        for(int e=0;e<512;++e) res_map.slot[e]=static_cast<short>(m.expert_to_slot[e]);
                        sm86::mx::slab(g.d_latent_in,pool,g.d_topk_ids,g.d_topk_wts,g.mx_work,
                                       n,c.expert_hidden_dim,s,res_map,c.clamp_scale);
                        chk(cudaGetLastError(),"resident slab");
                    }
                    for(int bi=0;bi<n_batches;++bi){
                        const int b=bi&1;
                        const int i0=bi*batch;
                        const int cnt=std::min(batch,n_cold-i0);
                        if(bi+1<n_batches) start_dma(bi+1);
                        chk(cudaStreamWaitEvent(s,g.ready[b],0),"wait ready");
                        sm86::mx::SlabMap cmap;
                        std::fill_n(cmap.slot,512,short(-1));
                        for(int j=0;j<cnt;++j) cmap.slot[cold[i0+j]]=static_cast<short>(j);
                        sm86::mx::Pool spool=pool;
                        spool.data=g.slab[b];
                        sm86::mx::slab(g.d_latent_in,spool,g.d_topk_ids,g.d_topk_wts,g.mx_work,
                                       n,c.expert_hidden_dim,s,cmap,c.clamp_scale);
                        chk(cudaGetLastError(),"cold slab");
                        chk(cudaEventRecord(g.used[b],s),"record used");
                    }
                    sm86::sparse_w2::k_reduce_partial_768<<<dim3(6,n),128,0,s>>>(
                        g.mx_work.partial,a.partial+n*H,n);
                    chk(cudaGetLastError(),"reduce partial");
                } else {
                    const size_t q8_per_tok=static_cast<size_t>(L/32)+
                                            static_cast<size_t>(k)*static_cast<size_t>(c.expert_hidden_dim/32);
                    const int step_bf16=g.max_inter_pairs/k;
                    const int step_q8=(g.mx_work.q && g.mx_work.scales && q8_per_tok>0)
                        ? static_cast<int>(g.mx_q_blocks/q8_per_tok) : 0;
                    const int step_tiles=(g.mx_max_tiles>511)
                        ? std::max(0,(g.mx_max_tiles-511)*16/k) : 0;
                    const int step=std::min({step_bf16,step_q8,step_tiles});
                    if(step<1) throw std::runtime_error("TP routed prefill scratch too small");
                    for(int t0=0;t0<n;t0+=step){
                        const int tn=std::min(step,n-t0);
                        const int max_t=(tn*k+15)/16+511;
                        if(m.w2_col_blocked){
                            sm86::sparse_w2::routed_prefill_w4a8_sm86<true,true>(
                                g.d_latent_in+static_cast<size_t>(t0)*L,pool,m.d_expert_ptrs,nullptr,
                                g.d_topk_ids+static_cast<size_t>(t0)*k,g.d_topk_wts+static_cast<size_t>(t0)*k,
                                g.mx_work,g.d_compact_counts,tn,c.expert_hidden_dim,
                                max_t,tn*k,c.clamp_scale,s,nullptr);
                        } else {
                            sm86::sparse_w2::routed_prefill_w4a8_sm86<true,false>(
                                g.d_latent_in+static_cast<size_t>(t0)*L,pool,m.d_expert_ptrs,nullptr,
                                g.d_topk_ids+static_cast<size_t>(t0)*k,g.d_topk_wts+static_cast<size_t>(t0)*k,
                                g.mx_work,g.d_compact_counts,tn,c.expert_hidden_dim,
                                max_t,tn*k,c.clamp_scale,s,nullptr);
                        }
                        sm86::sparse_w2::k_reduce_partial_768<<<dim3(6,tn),128,0,s>>>(
                            g.mx_work.partial,a.partial+n*H+static_cast<size_t>(t0)*L,tn);
                    }
                }
                return;
            }
            if(m.w2_col_blocked){
                if(n<=6){
                    sm86::sparse_w2::routed_decode_sparse_w2_sm86<false>(
                        g.d_latent_in,pool,nullptr,nullptr,g.d_topk_ids,g.d_topk_wts,
                        g.mx_work,a.partial+n*H,n,c.expert_hidden_dim,c.clamp_scale,s,false);
                } else {
                    const size_t q8_per_tok=static_cast<size_t>(L/32)+
                                            static_cast<size_t>(k)*static_cast<size_t>(c.expert_hidden_dim/32);
                    const int step_bf16=g.max_inter_pairs/k;
                    const int step_q8=(g.mx_work.q && g.mx_work.scales && q8_per_tok>0)
                        ? static_cast<int>(g.mx_q_blocks/q8_per_tok) : 0;
                    const int step_tiles=(g.mx_max_tiles>511)
                        ? std::max(0,(g.mx_max_tiles-511)*16/k) : 0;
                    const int step=std::min({step_bf16,step_q8,step_tiles});
                    if(step<1) throw std::runtime_error("TP sparse-W2 prefill scratch too small");
                    for(int t0=0;t0<n;t0+=step){
                        const int tn=std::min(step,n-t0);
                        const int max_t=(tn*k+15)/16+511;
                        sm86::sparse_w2::routed_prefill_w4a8_sm86<false,true>(
                            g.d_latent_in+static_cast<size_t>(t0)*L,pool,nullptr,nullptr,
                            g.d_topk_ids+static_cast<size_t>(t0)*k,g.d_topk_wts+static_cast<size_t>(t0)*k,
                            g.mx_work,g.d_compact_counts,tn,c.expert_hidden_dim,
                            max_t,tn*k,c.clamp_scale,s,nullptr);
                        sm86::sparse_w2::k_reduce_partial_768<<<dim3(6,tn),128,0,s>>>(
                            g.mx_work.partial,a.partial+n*H+static_cast<size_t>(t0)*L,tn);
                    }
                }
                return;
            }
            auto path=a.mx_q8&&n<=6?sm86::mx::Path::Q8:sm86::mx::Path::Fast;
            // Six-row verification uses exactly the same arithmetic as one-row decode.
            int tile=n<=6?4:std::min(n,std::max(1,g.max_inter_pairs/k));
            for(int i=0;i<n;i+=tile)
                sm86::nc_mxfp4_decode_sm86(g.d_latent_in+i*L,pool,g.d_topk_ids+i*k,
                    g.d_topk_wts+i*k,g.mx_work,a.partial+n*H+i*L,std::min(tile,n-i),
                    c.expert_hidden_dim,s,path,c.clamp_scale);
        }
        bool shared(MoeLayerWeights& m,const WideConnWeights* wc,int n,size_t next=0,bool fuse_read=true,int block_idx=-1){
            nc_rmsnorm_f32_to_bf16(w.sum+n*H,m.latent_norm,g.d_latent_normed,n,L,c.norm_eps,s,g.slot(Slot::Latent,n));
            linear(g.d_latent_normed,g.prepared(m.up_proj,Slot::Latent,n),g.d_routed_out,n);
            if(block_idx>=0)a.apply_lora_bf16_to_bf16(block_idx,tundra::core::LoraTarget::FfnRoutedUp,g.d_latent_normed,L,g.d_routed_out,H,n,s);
            const bool has_sh_up = (block_idx>=0) && a.has_lora(block_idx,tundra::core::LoraTarget::SharedUp);
            activated(g.d_ffn_in,m.shared_w1,g.d_shared_inter,n,block_idx,tundra::core::LoraTarget::SharedUp);
            const auto sh_w2 = has_sh_up ? m.shared_w2 : g.prepared(m.shared_w2,Slot::Relu,n);
            if(a.replicated){
                linear(g.d_shared_inter,sh_w2,g.d_shared_out,n);
                if(block_idx>=0)a.apply_lora_bf16_to_bf16(block_idx,tundra::core::LoraTarget::SharedDown,g.d_shared_inter,m.shared_w2.K,g.d_shared_out,H,n,s);
                if(wc && a.local_wide && n<=4 && fuse_read){
                    auto wide=readers(n,*wc,next,false);
                    wide.extra=g.d_shared_out;
                    sm86::butterfly::local_wide<<<n,256,0,s>>>(wide,g.d_routed_out);
                    return true;
                }
                if(wc)nc_wide_write(g.d_streams,g.d_routed_out,g.d_shared_out,
                    wc->d_write_logit,wc->d_ret_logit,c.wide_max_forget,n,H,3,s);
            }else{
                project(g.d_shared_inter,sh_w2,a.partial,n);
                if(block_idx>=0)a.apply_lora_bf16(block_idx,tundra::core::LoraTarget::SharedDown,g.d_shared_inter,m.shared_w2.K,a.partial,H,n,s);
                reduce(n,false,wc,wc?nullptr:g.d_shared_out,g.d_routed_out);
            }
            return false;
        }
        sm86::butterfly::Wide readers(int n,const WideConnWeights& wc,size_t next,bool ffn){
            sm86::butterfly::Wide wide{};
            wide.streams=g.d_streams;wide.write=wc.d_write_logit;wide.retention=wc.d_ret_logit;
            wide.max_forget=c.wide_max_forget;
            if(ffn){
                auto& b=a.blocks[next-1];
                wide.main={b.ffn_conn.d_read_logit,b.ffn_norm,g.d_ffn_in,c.norm_eps,g.slot(Slot::Ffn,n)};
            }else if(next<a.blocks.size()){
                auto& b=a.blocks[next];
                wide.main={b.attn_conn.d_read_logit,b.attn_norm,g.d_normed,c.norm_eps,g.slot(Slot::Attn,n)};
                if(b.spec.ffn==FfnKind::MOE)
                    wide.shortcut={b.moe.d_shortcut_read_logit,b.moe.shortcut_pre_norm,g.d_shortcut,c.norm_eps,g.slot(Slot::Shortcut,n)};
            }else wide.main={g.d_readout_logit,g.d_final_norm_w,g.d_final_h,c.norm_eps,g.slot(Slot::Head,n)};
            return wide;
        }
        // Graphs and eager tail chunks use the same arithmetic on every rank.
        bool mixer_read(int n,bool shortcut,const WideConnWeights& wc,size_t next,bool ffn,bool fuse_read){
            if(tp_size!=4||!fuse_read||!w.wide.counter||n>w.wide.stride/(H+L)){
                reduce(n,shortcut,&wc);
                return false;
            }
            auto x=w.wide;
            x.D=shortcut?H+L:H;
            x.T=n;x.sum=w.sum+n*H;
            x.w=readers(n,wc,next,ffn);
            sm86::nc_butterfly_wide_sm86<float,false>(x,s);
            sync_collective();
            return true;
        }
        void trunk(int pos,int n,const std::string& taps){
            if(!image)gather_emb<<<dim3(H/256,n),256,0,s>>>(g.table,g.token_ids,g.d_emb_in,H);
            nc_embed_to_wide_streams(g.d_emb_in,g.d_streams,n,H,3,s);
            bool ready=false;
            size_t next=0;
            for(auto& b:a.blocks){
                ++next;
                bool moe=b.spec.ffn==FfnKind::MOE;
                if(moe){
                    if(!ready)nc_wide_read_rmsnorm(g.d_streams,b.moe.d_shortcut_read_logit,b.moe.shortcut_pre_norm,
                        g.d_shortcut,n,H,3,c.norm_eps,s,g.slot(Slot::Shortcut,n));
                    route(b.moe,g.d_shortcut,n,b.spec.block_idx);
                }
                if(!ready)nc_wide_read_rmsnorm(g.d_streams,b.attn_conn.d_read_logit,b.attn_norm,g.d_normed,n,H,3,c.norm_eps,s,g.slot(Slot::Attn,n));
                if(b.spec.mixer==MixerKind::GDP)
                    a.run_gdp_mixer(g,b.gdp,a.gdp_states[b.spec.gdp_idx],c,g.d_normed,nullptr,n,b.spec.block_idx);
                else a.run_dsa_mixer(g,b.dsa,a.dsa_caches[b.spec.dsa_idx],c,g.d_normed,nullptr,pos,n,false,b.spec.block_idx);
                const bool fuse_read = !b.cvec_rank && !b.hooks.residual && (b.spec.ffn != FfnKind::NONE || !b.d_cvec_add);
                const bool fuse_read_ffn = !b.cvec_rank && !b.hooks.residual && !b.d_cvec_add;
                ready=mixer_read(n,moe,b.attn_conn,next,b.spec.ffn!=FfnKind::NONE,fuse_read);
                b.project_streams(g.d_streams,n,H,3,s);
                if(b.spec.ffn!=FfnKind::NONE){
                    if(!ready)nc_wide_read_rmsnorm(g.d_streams,b.ffn_conn.d_read_logit,b.ffn_norm,g.d_ffn_in,n,H,3,c.norm_eps,s,g.slot(Slot::Ffn,n));
                    if(moe)ready=shared(b.moe,&b.ffn_conn,n,next,fuse_read_ffn,b.spec.block_idx);
                    else{
                        const bool has_ffn_up = a.has_lora(b.spec.block_idx,tundra::core::LoraTarget::FfnUp);
                        activated(g.d_ffn_in,b.dense.w1,g.d_dense_inter,n,b.spec.block_idx,tundra::core::LoraTarget::FfnUp);
                        project(g.d_dense_inter,has_ffn_up ? b.dense.w2 : g.prepared(b.dense.w2,Slot::Relu,n),a.partial,n);
                        a.apply_lora_bf16(b.spec.block_idx,tundra::core::LoraTarget::FfnDown,g.d_dense_inter,b.dense.w2.K,a.partial,H,n,s);
                        ready=mixer_read(n,false,b.ffn_conn,next,false,fuse_read_ffn);
                    }
                    b.project_streams(g.d_streams,n,H,3,s);
                }
                b.add_streams(g.d_streams,n,H,3,s);
                if(!taps.empty()){
                    char fn[64];std::snprintf(fn,sizeof(fn),"/rank%d_block_%02d_streams.bin",a.rank,b.spec.block_idx);
                    a.dump_f32_device(0,g.d_streams,n*3*H,taps+fn);
                }
            }
            if(!ready)nc_wide_read_rmsnorm(g.d_streams,g.d_readout_logit,g.d_final_norm_w,g.d_final_h,n,H,3,c.norm_eps,s,g.slot(Slot::Head,n));
        }
        void head(B* x,int n,int draft){
            if(g.head_cert.q4 && !full_logits_mode && !group_head_lora && n<=sm86::head_cert::kHeadMaxRows){
                if(draft && n==1 && g.head_cert.bf16_in_host){
                    sm86::head_cert::draft_head_argmax_q4(x,g.head_cert,g.head_scratch,s);
                } else {
                    sm86::head_cert::screen_head_q4(x,g.head_cert,g.head_scratch,n,s);
                    // Sync global exact BF16 lower bound across ranks so non-winning ranks
                    // do not stream tens of thousands of sub-threshold rows over PCIe!
                    tp::pack_top_exact<<<1,32,0,s>>>(a.partial,g.head_scratch.top_exact_u32,n);
                    tp::launch_allreduce<float,true>(1,32,s,w.l,a.partial,w.sum,12,{});
                    sync_collective();
                    tp::unpack_top_exact<<<1,32,0,s>>>(w.sum,g.head_scratch.top_exact_u32,n);
                    sm86::head_cert::verify_head_argmax(x,g.head_cert,g.head_scratch,n,s);
                }
                // out_argmax already includes V_offset!
                tp::candidate<<<1,32,0,s>>>(a.partial,g.head_scratch.out_argmax,g.head_scratch.out_maxval,0,n,1);
                tp::launch_allreduce<float,true>(1,32,s,w.l,a.partial,w.sum,12,{});
                sync_collective();
                tp::decision<<<1,1,0,s>>>(w.sum,g.token_ids+(draft?draft:0),n-1,draft?nullptr:w.result,
                                          w.l.state,a.capturing_step?w.device_input:w.input);
                return;
            }
            auto head=x==g.d_final_h?g.prepared(g.output_w,Slot::Head,n):g.output_w;
            project(x,head,g.d_logits,n);
            a.apply_lora_bf16(-1,tundra::core::LoraTarget::LmHead,x,H,g.d_logits,v_rank,n,s);
            for(int i=0;i<n;i++)nc_argmax_f32(g.d_logits+size_t(i)*v_rank,v_rank,
                g.d_argmax_id+i*33,g.d_argmax_val+i*33,s);
            tp::candidate<<<1,32,0,s>>>(a.partial,g.d_argmax_id,g.d_argmax_val,v_off,n,33);
            tp::launch_allreduce<float,true>(1,32,s,w.l,a.partial,w.sum,12,{});
            sync_collective();
            tp::decision<<<1,1,0,s>>>(w.sum,g.token_ids+(draft?draft:0),n-1,draft?nullptr:w.result,
                                      w.l.state,a.capturing_step?w.device_input:w.input);
        }
        void draft(int pos,int d,int n,B* prev,bool predict){
            auto& m=a.mtp;
            if(a.capturing_step)tp::begin<<<1,1,0,s>>>(w.device_input,g.live_pos,d-1);
            if(!image)gather_emb<<<dim3(H/256,n),256,0,s>>>(g.table,g.token_ids+d,g.d_emb_in,H);
            nc_rmsnorm_bf16(g.d_emb_in+(image?d*H:0),m.norm_e,g.d_normed,n,H,c.norm_eps,s);
            nc_rmsnorm_bf16(prev,m.norm_h,g.d_ffn_in,n,H,c.norm_eps,s);
            nc_concat_bf16(g.d_normed,g.d_ffn_in,g.d_mtp_concat,n,H,s);
            linear(g.d_mtp_concat,m.linear,g.d_mtp_x,n);
            nc_rmsnorm_bf16(g.d_mtp_x,m.attn_norm,g.d_normed,n,H,c.norm_eps,s,g.slot(Slot::Attn,n));
            if(predict){
                nc_rmsnorm_bf16(g.d_mtp_x,m.moe.shortcut_pre_norm,g.d_shortcut,n,H,c.norm_eps,s,g.slot(Slot::Shortcut,n));
                route(m.moe,g.d_shortcut,n);
            }
            a.run_dsa_mixer(g,m.dsa,m.cache,c,g.d_normed,nullptr,pos+d-1,n,!predict);
            if(!predict)return;
            reduce(n,true,nullptr,g.d_mixer_out);
            nc_add_bf16(g.d_mtp_x,g.d_mixer_out,g.d_mtp_res,n*H,s);
            nc_rmsnorm_bf16(g.d_mtp_res,m.ffn_norm,g.d_ffn_in,n,H,c.norm_eps,s,g.slot(Slot::Ffn,n));
            shared(m.moe,nullptr,n);
            nc_add_bf16(g.d_routed_out,g.d_shared_out,g.d_ffn_out,n*H,s);
            nc_add_bf16(g.d_mtp_res,g.d_ffn_out,g.d_mtp_res,n*H,s);
            nc_rmsnorm_bf16(g.d_mtp_res,m.final_norm,g.d_final_h,n,H,c.norm_eps,s,g.slot(Slot::Head,n));
            head(g.d_final_h,1,d+1);
        }
        void enqueue(int pos,int n,int depth,bool last,const std::string& taps,bool proposed=false){
            if(a.mtp.loaded && pos>0 && !depth)draft(pos,0,1,g.d_saved_last_h,false);
            if(!proposed)for(int i=0;i<depth;i++)draft(pos,i,1,i?g.d_final_h:g.d_saved_last_h,true);
            if(a.capturing_step)tp::begin<<<1,1,0,s>>>(w.device_input,g.live_pos,0);
            a.record_gdp_hist=depth>0;
            trunk(pos,n,taps);
            a.record_gdp_hist=false;
            if(a.mtp.loaded && n>1){
                if(depth)draft(pos,depth,1,g.d_final_h+(depth-1)*H,false);
                else draft(pos,1,n-1,g.d_final_h,false);
            }
            if(last)head(g.d_final_h+(depth?0:(n-1)*H),depth?n:1,0);
            const int commit_blocks = depth ? (c.gdp_n_v_heads * 64 * 128 + 255) / 256 : 12;
            tp::commit<<<dim3(commit_blocks,depth?32:1),256,0,s>>>(depth?w.result:nullptr,w.gdp,
                g.d_final_h,g.d_saved_last_h,n,c.gdp_n_v_heads);
        }
    };

    bool slot_cached(int slot) const noexcept {
        if (tp_size <= 0) return false;
        for (int r = 0; r < tp_size; ++r) {
            if (!work[r].exec[slot]) return false;
        }
        return true;
    }

    bool propose(int pos,int& depth,float floor,std::string& err){
        const bool group_head_lora = any_head_lora();
        for(int d=0;d<depth;++d){
            int at=pos+d-1;
            int slot=30+3*d+(at>=2048?2:at>=127?1:0);
            if(!slot_cached(slot) && !parallel([&](int r,std::string& err){
                auto& w=work[r];auto& e=ranks[r];auto& a=*e.impl_;
                auto& g=a.gpus[0];auto s=g.stream;
                NC_CUDA_CHECK(cudaSetDevice(w.dev));
                if(w.exec[slot]){
                    NC_CUDA_CHECK(cudaGraphExecDestroy(w.exec[slot]));
                    w.exec[slot]=nullptr;
                }
                Pass pass{a,g,e.cfg_,w,wire16,s,tp_size,V_rank[r],V_off[r],true,nullptr,group_head_lora};
                NC_CUDA_CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
                a.capturing_step=true;
                if(!d)tp::stage<<<1,1,0,s>>>(w.input,w.device_input,g.token_ids);
                pass.draft(pos,d,1,d?g.d_final_h:g.d_saved_last_h,true);
                a.capturing_step=false;
                draft_sum<<<32,256,0,s>>>(g.d_logits,V_rank[r],w.sum);
                tp::launch_allreduce<float,false>(1,32,s,w.l,w.sum+1,a.partial,32,{});
                tp::confidence<<<1,32,0,s>>>(a.partial,w.result,w.l.state);
                cudaGraph_t cg=nullptr;
                NC_CUDA_CHECK(cudaStreamEndCapture(s,&cg));
                auto status=cudaGraphInstantiate(&w.exec[slot],cg,nullptr,nullptr,0);
                cudaGraphDestroy(cg);
                NC_CUDA_CHECK(status);
                return true;
            },err))return false;
            if(!run(slot,err))return false;
            if(host->fault || !(host->probability>=0 && host->probability<=1)){
                err="TP draft probability exchange failed";return false;
            }
            if(!draft_allowed(host->probability,floor)){depth=d;break;}
        }
        return true;
    }

    bool forward(NcEngine& root,const int* tokens,int count,int depth,std::vector<int>* output,
                 std::vector<float>* logits,int* greedy,std::string& err){
        if(corrupted){err="TP rank state corrupted after failed transfer, reload required";return false;}
        auto& o=root.opts_;
        if(!tokens || count<=0){err="Empty token batch";return false;}
        int pos=root.cur_pos_;
        if(pos<0 || pos+count>o.max_ctx){
            err="Context overflow: pos="+std::to_string(pos)+" + T="+std::to_string(count)+
                " > max_ctx="+std::to_string(o.max_ctx);
            return false;
        }
        if(depth && !pos){err="MTP needs a prefilled context";return false;}
        if(depth>0){
            depth=std::min({depth,5,o.max_chunk-1,o.max_ctx-pos-1});
            if(depth<0) depth=0;
        }
        for(int cut:{127,2048})if(pos<cut)depth=std::min(depth,cut-pos-1);
        bool dump=!o.dump_taps_dir.empty()&&!root.impl_->taps_dumped;
        if(dump)std::filesystem::create_directories(o.dump_taps_dir);
        bool graph=o.graphs&&count==1&&pos>0&&!dump&&!root.impl_->image_rows&&!logits;
        bool gated=depth && o.mtp_floor>0;
        for(int r=0;r<tp_size;r++)*work[r].input={pos,tokens[0]>=0&&tokens[0]<total_vocab?tokens[0]:0,int(depth&&logits)};
        if(gated && !propose(pos,depth,o.mtp_floor,err))return false;
        int regime=pos>=2048?2:pos>=127?1:0;
        if(depth && (pos==127 || pos==2048))regime=pos==127?3:4;
        int slot=depth*5+regime;
        bool cached=graph&&slot_cached(slot);
        if(logits)logits->resize(total_vocab);
        const bool group_head_lora = any_head_lora();
        RankBarrier eager_bar(tp_size);
        auto schedule=[&](int r,std::string& err){
            auto& w=work[r];auto& e=ranks[r];auto& a=*e.impl_;
            auto& g=a.gpus[0];auto s=g.stream;
            NC_CUDA_CHECK(cudaSetDevice(w.dev));
            Pass pass{a,g,e.cfg_,w,wire16,s,tp_size,V_rank[r],V_off[r],logits!=nullptr,graph?nullptr:&eager_bar,group_head_lora};
            if(graph){
                if(w.exec[slot]){
                    NC_CUDA_CHECK(cudaGraphExecDestroy(w.exec[slot]));
                    w.exec[slot]=nullptr;
                }
                NC_CUDA_CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
                a.capturing_step=true;
                tp::stage<<<1,1,0,s>>>(w.input,w.device_input,g.token_ids);
                pass.enqueue(pos,depth+1,depth,true,{},gated);
                a.capturing_step=false;
                cudaGraph_t cg=nullptr;
                NC_CUDA_CHECK(cudaStreamEndCapture(s,&cg));
                auto status=cudaGraphInstantiate(&w.exec[slot],cg,nullptr,nullptr,0);
                cudaGraphDestroy(cg);
                NC_CUDA_CHECK(status);
            }else{
                pass.prefill_rows=std::min(count,o.max_chunk);
                pass.image=root.impl_->image_rows!=nullptr;
                for(int done=0;done<count;){
                    int n=std::min(count-done,o.max_chunk);
                    auto* staging=reinterpret_cast<int*>(a.h_emb_stage);
                    for(int i=0;i<n;i++){
                        int x=tokens[done+i];staging[i]=x>=0&&x<total_vocab?x:0;
                    }
                    if(pass.image){
                        NC_CUDA_CHECK(cudaMemcpyAsync(g.d_emb_in,root.impl_->image_rows+size_t(done)*H,
                                                      size_t(n)*H*2,cudaMemcpyHostToDevice,s));
                    }else{
                        NC_CUDA_CHECK(cudaMemcpyAsync(g.token_ids,staging,n*sizeof(int),cudaMemcpyHostToDevice,s));
                    }
                    pass.enqueue(pos+done,n+depth,depth,n+done==count,dump&&!done?o.dump_taps_dir:"");
                    NC_CUDA_CHECK(cudaGetLastError());
                    done+=n;
                    if(done<count)NC_CUDA_CHECK(cudaStreamSynchronize(s));
                }
            }
            return true;
        };
        if(!cached&&!parallel(schedule,err,graph?nullptr:&eager_bar)){corrupted=true;return false;}
        if(dump)root.impl_->taps_dumped=true;
        bool dispatched=graph&&lanes[0].thread.joinable();
        if(dispatched){
            if(!run(slot,err)){corrupted=true;return false;}
        }else{
            if(graph)for(int r=0;r<tp_size;r++){
                auto& w=work[r];auto& g=ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(w.dev));
                if(measure)lanes[r].time=std::chrono::steady_clock::now();
                NC_CUDA_CHECK(cudaGraphLaunch(w.exec[slot],g.stream));
            }
            auto& g=ranks[0].impl_->gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(host,work[0].result,sizeof(*host),cudaMemcpyDeviceToHost,g.stream));
        }
        if(measure&&graph)record();
        if(!dispatched||logits)for(int r=0;r<tp_size;r++){
            auto& g=ranks[r].impl_->gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if(!dispatched)NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            if(logits)NC_CUDA_CHECK(cudaMemcpy(logits->data()+V_off[r],g.d_logits,
                                               size_t(V_rank[r])*sizeof(float),cudaMemcpyDeviceToHost));
        }
        if(host->fault || host->count<1 || host->count>depth+1){
            corrupted=true;
            err="TP failed to exchange data, reload required";return false;
        }
        if(greedy)*greedy=host->ids[0];
        if(output)output->assign(host->ids,host->ids+host->count);
        root.cur_pos_+=depth?host->count:count;
        auto& st=root.stats_;
        const uint64_t lookups=((count+depth)*28+depth)*10;
        st.total_expert_lookups+=lookups;
        if(!has_partial_moe){
            st.vram_expert_hits+=lookups;
        } else {
            double frac = double(root.placement_.total_vram_experts) /
                          std::max<double>(1.0, double(root.placement_.total_moe_experts));
            st.vram_expert_hits += static_cast<uint64_t>(std::llround(lookups * frac));
        }
        if(depth || gated){st.mtp_drafted+=depth;st.mtp_accepted+=host->count-1;st.mtp_steps++;}
        if(count==1 && !maybe_promote_tp_live(root,err))return false;
        return true;
    }

    // Real-sampling (T > 0) single-token or exact speculative MTP step across TP2/TP3/TP4.
    // Uses certified 4-bit head with exact BF16 min_p candidate verification when enabled.
    bool forward_sample(NcEngine& root,int last_token,int depth,const NcSamplingParams& sp,
                        std::mt19937_64& rng,std::vector<int>& out_tokens,std::string& err){
        out_tokens.clear();
        if(corrupted){err="TP rank state corrupted after failed transfer, reload required";return false;}
        const int pos=root.cur_pos_;
        if(pos<0 || pos>=root.opts_.max_ctx){
            err="Context overflow: pos="+std::to_string(pos)+" >= max_ctx="+std::to_string(root.opts_.max_ctx);
            return false;
        }
        if(depth>0 && !pos){err="MTP needs a prefilled context";return false;}
        if(depth>0){
            depth=std::min({depth,5,root.opts_.max_chunk-1,root.opts_.max_ctx-pos-1});
            if(depth<0) depth=0;
            for(int cut:{127,2048})if(pos<cut)depth=std::min(depth,cut-pos-1);
        }
        const int Vlen=depth+1;
        const int clamped_tok=(last_token>=0 && last_token<total_vocab)?last_token:0;
        for(int r=0;r<tp_size;r++)*work[r].input={pos,clamped_tok,0};

        // 1. Draft `depth` tokens greedily + run trunk verify on Vlen rows on all ranks in parallel!
        const bool group_head_lora = any_head_lora();
        int draft_ids[6]={};
        RankBarrier sample_bar(tp_size);
        bool ok=parallel([&](int r,std::string& err){
            auto& w=work[r];auto& e=ranks[r];auto& a=*e.impl_;
            auto& g=a.gpus[0];auto s=g.stream;
            NC_CUDA_CHECK(cudaSetDevice(w.dev));
            Pass pass{a,g,e.cfg_,w,wire16,s,tp_size,V_rank[r],V_off[r],false,&sample_bar,group_head_lora};
            NC_CUDA_CHECK(cudaMemcpyAsync(g.token_ids,&clamped_tok,sizeof(int),cudaMemcpyHostToDevice,s));
            if(a.mtp.loaded && pos>0 && depth==0){
                pass.draft(pos,0,1,g.d_saved_last_h,false);
            }
            for(int d=0;d<depth;++d){
                pass.draft(pos,d,1,d?g.d_final_h:g.d_saved_last_h,true);
            }
            a.record_gdp_hist=(depth>0);
            pass.trunk(pos,Vlen,{});
            a.record_gdp_hist=false;
            if(r==0 && depth>0){
                NC_CUDA_CHECK(cudaMemcpyAsync(draft_ids,g.token_ids+1,size_t(depth)*sizeof(int),cudaMemcpyDeviceToHost,s));
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(s));
            return true;
        },err,&sample_bar);
        if(!ok){corrupted=true;return false;}
        if(!check_rank_faults(err))return false;

        // 2. Compute exact NcSamplingDist for each verify row m = 0..Vlen-1 across all TP ranks!
        std::vector<NcSamplingDist> dists(static_cast<size_t>(Vlen));
        const bool can_cert = ranks[0].impl_->gpus[0].head_cert.q4 &&
                              !group_head_lora &&
                              Vlen<=sm86::head_cert::kHeadMaxRows &&
                              sp.min_p>0.0f && sp.min_p<1.0f;
        if(can_cert){
            // Stage A: Screen + top-32 exact rescore on all ranks, fetch tiny local top_exact_u32[0..Vlen-1]
            ok=parallel([&](int r,std::string& err){
                auto& g=ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                sm86::head_cert::screen_head_q4(g.d_final_h,g.head_cert,g.head_scratch,Vlen,g.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(g.h_head_max_lb,g.head_scratch.top_exact_u32,
                                              size_t(Vlen)*sizeof(uint32_t),cudaMemcpyDeviceToHost,g.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                return true;
            },err);
            if(!ok){corrupted=true;return false;}

            uint32_t global_top_exact[6]={};
            for(int m=0;m<Vlen;++m){
                uint32_t best=ranks[0].impl_->gpus[0].h_head_max_lb[m];
                for(int r=1;r<tp_size;++r){
                    uint32_t v=ranks[r].impl_->gpus[0].h_head_max_lb[m];
                    if(v>best)best=v;
                }
                global_top_exact[m]=best;
            }

            // Stage B: Filter & verify exact BF16 candidates against global_top_exact on all ranks
            const float margin = sp.temp * std::log(sp.min_p) - 1e-3f;
            constexpr int CMAX = sm86::head_cert::kHeadMaxCands;
            ok=parallel([&](int r,std::string& err){
                auto& g=ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                NC_CUDA_CHECK(cudaMemcpyAsync(g.head_scratch.top_exact_u32,global_top_exact,
                                              size_t(Vlen)*sizeof(uint32_t),cudaMemcpyHostToDevice,g.stream));
                sm86::head_cert::verify_head_cands(g.d_final_h,g.head_cert,g.head_scratch,Vlen,margin,g.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(g.h_head_counts,g.head_scratch.cand_count,
                                              size_t(Vlen)*sizeof(int32_t),cudaMemcpyDeviceToHost,g.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                for(int m=0;m<Vlen;++m){
                    int cnt=g.h_head_counts[m];
                    if(cnt>0 && cnt<=CMAX){
                        NC_CUDA_CHECK(cudaMemcpyAsync(g.h_head_ids+size_t(m)*CMAX,
                                                      g.head_scratch.cand_ids+size_t(m)*CMAX,
                                                      size_t(cnt)*sizeof(int32_t),cudaMemcpyDeviceToHost,g.stream));
                        NC_CUDA_CHECK(cudaMemcpyAsync(g.h_head_logits+size_t(m)*CMAX,
                                                      g.head_scratch.cand_logits+size_t(m)*CMAX,
                                                      size_t(cnt)*sizeof(float),cudaMemcpyDeviceToHost,g.stream));
                    }
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                return true;
            },err);
            if(!ok){corrupted=true;return false;}

            std::vector<int> merged_ids;
            std::vector<float> merged_logits;
            std::vector<int> overflow_rows;
            for(int m=0;m<Vlen;++m){
                bool ovf=false;
                int tot=0;
                for(int r=0;r<tp_size;++r){
                    int c=ranks[r].impl_->gpus[0].h_head_counts[m];
                    if(c>CMAX){ovf=true;break;}
                    tot+=std::max(0,c);
                }
                if(ovf || tot<=0){overflow_rows.push_back(m);continue;}
                merged_ids.clear(); merged_logits.clear();
                merged_ids.reserve(size_t(tot)); merged_logits.reserve(size_t(tot));
                for(int r=0;r<tp_size;++r){
                    auto& g=ranks[r].impl_->gpus[0];
                    int c=g.h_head_counts[m];
                    const int* ids_p=g.h_head_ids+size_t(m)*CMAX;
                    const float* log_p=g.h_head_logits+size_t(m)*CMAX;
                    for(int i=0;i<c;++i){
                        merged_ids.push_back(ids_p[i]+V_off[r]);
                        merged_logits.push_back(log_p[i]);
                    }
                }
                sm86::head_cert::nc_sampling_dist_from_cands(merged_logits.data(),merged_ids.data(),
                                                             int(merged_ids.size()),sp,dists[size_t(m)]);
            }
            if(!overflow_rows.empty()){
                std::vector<float> full_row(static_cast<size_t>(total_vocab));
                for(int m:overflow_rows){
                    ok=parallel([&](int r,std::string& err){
                        auto& g=ranks[r].impl_->gpus[0];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        nc_linear_f32(g.cublas,g.d_final_h+size_t(m)*H,g.output_w,g.d_logits,1,g.d_fp8_deq,g.stream);
                        NC_CUDA_CHECK(cudaMemcpyAsync(full_row.data()+V_off[r],g.d_logits,
                                                      size_t(V_rank[r])*sizeof(float),cudaMemcpyDeviceToHost,g.stream));
                        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                        return true;
                    },err);
                    if(!ok){corrupted=true;return false;}
                    nc_sampling_dist(full_row.data(),total_vocab,sp,dists[size_t(m)]);
                }
            }
        } else if(Vlen<=sm86::head_cert::kHeadMaxRows && sp.min_p>0.0f && sp.min_p<1.0f &&
                  ranks[0].impl_->gpus[0].h_head_counts!=nullptr){
            // Fast GPU min_p filter on dense VRAM logits: avoids 4.2 MB/step PCIe D2H + 1M-float CPU softmax.
            float rank_max[4][6]={};
            ok=parallel([&](int r,std::string& err){
                auto& a=*ranks[r].impl_;
                auto& g=a.gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                nc_linear_f32(g.cublas,g.d_final_h,g.output_w,g.d_logits,Vlen,g.d_fp8_deq,g.stream);
                a.apply_lora_bf16(-1,tundra::core::LoraTarget::LmHead,g.d_final_h,H,g.d_logits,V_rank[r],Vlen,g.stream);
                for(int m=0;m<Vlen;++m){
                    nc_argmax_f32(g.d_logits+size_t(m)*V_rank[r],V_rank[r],
                                  g.d_argmax_id+m*33,g.d_argmax_val+m*33,g.stream);
                    NC_CUDA_CHECK(cudaMemcpyAsync(&rank_max[r][m],g.d_argmax_val+m*33,
                                                  sizeof(float),cudaMemcpyDeviceToHost,g.stream));
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                return true;
            },err);
            if(!ok){corrupted=true;return false;}

            float global_max[6]={};
            for(int m=0;m<Vlen;++m){
                float best=rank_max[0][m];
                for(int r=1;r<tp_size;++r) if(rank_max[r][m]>best) best=rank_max[r][m];
                global_max[m]=best;
            }
            const float margin = sp.temp * std::log(sp.min_p) - 1e-4f;
            constexpr int CMAX = sm86::head_cert::kHeadMaxCands;
            ok=parallel([&](int r,std::string& err){
                auto& g=ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                NC_CUDA_CHECK(cudaMemcpyAsync(g.head_scratch.out_maxval,global_max,
                                              size_t(Vlen)*sizeof(float),cudaMemcpyHostToDevice,g.stream));
                sm86::head_cert::filter_logits_minp(g.d_logits,g.head_scratch.out_maxval,margin,
                                                    g.head_scratch,Vlen,V_rank[r],g.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(g.h_head_counts,g.head_scratch.cand_count,
                                              size_t(Vlen)*sizeof(int32_t),cudaMemcpyDeviceToHost,g.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                for(int m=0;m<Vlen;++m){
                    int cnt=g.h_head_counts[m];
                    if(cnt>0 && cnt<=CMAX){
                        NC_CUDA_CHECK(cudaMemcpyAsync(g.h_head_ids+size_t(m)*CMAX,
                                                      g.head_scratch.cand_ids+size_t(m)*CMAX,
                                                      size_t(cnt)*sizeof(int32_t),cudaMemcpyDeviceToHost,g.stream));
                        NC_CUDA_CHECK(cudaMemcpyAsync(g.h_head_logits+size_t(m)*CMAX,
                                                      g.head_scratch.cand_logits+size_t(m)*CMAX,
                                                      size_t(cnt)*sizeof(float),cudaMemcpyDeviceToHost,g.stream));
                    }
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                return true;
            },err);
            if(!ok){corrupted=true;return false;}

            std::vector<int> merged_ids;
            std::vector<float> merged_logits;
            std::vector<int> overflow_rows;
            for(int m=0;m<Vlen;++m){
                bool ovf=false;
                int tot=0;
                for(int r=0;r<tp_size;++r){
                    int c=ranks[r].impl_->gpus[0].h_head_counts[m];
                    if(c>CMAX){ovf=true;break;}
                    tot+=std::max(0,c);
                }
                if(ovf || tot<=0){overflow_rows.push_back(m);continue;}
                merged_ids.clear(); merged_logits.clear();
                merged_ids.reserve(size_t(tot)); merged_logits.reserve(size_t(tot));
                for(int r=0;r<tp_size;++r){
                    auto& g=ranks[r].impl_->gpus[0];
                    int c=g.h_head_counts[m];
                    const int* ids_p=g.h_head_ids+size_t(m)*CMAX;
                    const float* log_p=g.h_head_logits+size_t(m)*CMAX;
                    for(int i=0;i<c;++i){
                        merged_ids.push_back(ids_p[i]+V_off[r]);
                        merged_logits.push_back(log_p[i]);
                    }
                }
                sm86::head_cert::nc_sampling_dist_from_cands(merged_logits.data(),merged_ids.data(),
                                                             int(merged_ids.size()),sp,dists[size_t(m)]);
            }
            if(!overflow_rows.empty()){
                std::vector<float> full_row(static_cast<size_t>(total_vocab));
                for(int m:overflow_rows){
                    ok=parallel([&](int r,std::string& err){
                        auto& g=ranks[r].impl_->gpus[0];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        NC_CUDA_CHECK(cudaMemcpyAsync(full_row.data()+V_off[r],g.d_logits+size_t(m)*V_rank[r],
                                                      size_t(V_rank[r])*sizeof(float),cudaMemcpyDeviceToHost,g.stream));
                        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                        return true;
                    },err);
                    if(!ok){corrupted=true;return false;}
                    nc_sampling_dist(full_row.data(),total_vocab,sp,dists[size_t(m)]);
                }
            }
        } else {
            std::vector<float> all_logits(size_t(Vlen)*size_t(total_vocab));
            ok=parallel([&](int r,std::string& err){
                auto& a=*ranks[r].impl_;
                auto& g=a.gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                nc_linear_f32(g.cublas,g.d_final_h,g.output_w,g.d_logits,Vlen,g.d_fp8_deq,g.stream);
                a.apply_lora_bf16(-1,tundra::core::LoraTarget::LmHead,g.d_final_h,H,g.d_logits,V_rank[r],Vlen,g.stream);
                for(int m=0;m<Vlen;++m){
                    NC_CUDA_CHECK(cudaMemcpyAsync(all_logits.data()+size_t(m)*total_vocab+V_off[r],
                                                  g.d_logits+size_t(m)*V_rank[r],
                                                  size_t(V_rank[r])*sizeof(float),cudaMemcpyDeviceToHost,g.stream));
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                return true;
            },err);
            if(!ok){corrupted=true;return false;}
            for(int m=0;m<Vlen;++m){
                nc_sampling_dist(all_logits.data()+size_t(m)*total_vocab,total_vocab,sp,dists[size_t(m)]);
            }
        }

        // 3. Exact lossless speculative acceptance!
        int accepted=0;
        for(int d=0;d<depth;++d){
            bool acc=false;
            int tok=nc_spec_accept_or_resample(dists[size_t(d)],draft_ids[d],rng,acc);
            out_tokens.push_back(tok);
            if(tok==2) break;
            if(acc) accepted++;
            else break;
        }
        if(accepted==depth && (out_tokens.empty() || out_tokens.back()!=2)){
            out_tokens.push_back(nc_sample_dist(dists[size_t(depth)],rng));
        }

        // 4. Roll back GDP state + save d_saved_last_h + fill 1 missing MTP KV slot if all accepted!
        ok=parallel([&](int r,std::string& err){
            auto& w=work[r];auto& e=ranks[r];auto& a=*e.impl_;
            auto& g=a.gpus[0];auto s=g.stream;
            NC_CUDA_CHECK(cudaSetDevice(w.dev));
            if(depth>0 && accepted==depth && a.mtp.loaded){
                Pass pass{a,g,e.cfg_,w,wire16,s,tp_size,V_rank[r],V_off[r],false,nullptr,group_head_lora};
                pass.draft(pos,depth,1,g.d_final_h+size_t(depth-1)*H,false);
            }
            const int commit_blocks = depth ? (e.cfg_.gdp_n_v_heads * 64 * 128 + 255) / 256 : 12;
            tp::commit_row<<<dim3(commit_blocks,depth?32:1),256,0,s>>>(
                accepted,w.gdp,g.d_final_h,g.d_saved_last_h,Vlen,e.cfg_.gdp_n_v_heads);
            NC_CUDA_CHECK(cudaStreamSynchronize(s));
            return true;
        },err);
        if(!ok){corrupted=true;return false;}
        if(!check_rank_faults(err))return false;

        root.cur_pos_ += accepted + 1;
        auto& st=root.stats_;
        const uint64_t lookups=((1+depth)*28+depth)*10;
        st.total_expert_lookups+=lookups;
        if(!has_partial_moe){
            st.vram_expert_hits+=lookups;
        } else {
            double frac = double(root.placement_.total_vram_experts) /
                          std::max<double>(1.0, double(root.placement_.total_moe_experts));
            st.vram_expert_hits += static_cast<uint64_t>(std::llround(lookups * frac));
        }
        if(depth>0){st.mtp_drafted+=depth;st.mtp_accepted+=accepted;st.mtp_steps++;}
        if(!maybe_promote_tp_live(root,err))return false;
        return true;
    }
};

bool NcEngine::score_mtp(int token,int depth,std::vector<float>& logits,int& best,std::string& err){
    if(!tp_ && opts_.split_fast && placement_.mtp_loaded && depth>=1 && depth<=3 &&
       cur_pos_>0 && cur_pos_+depth<opts_.max_ctx){
        std::vector<int> result;
        if(!step_split(token,depth,result,err,&logits))return false;
        best=result.front();
        return true;
    }
    if(!tp_ || !placement_.mtp_loaded || depth<1 || depth>5 || !cur_pos_ || cur_pos_>=opts_.max_ctx){
        err="score_mtp requires TP (1..5) or split-fast (1..3) with MTP and a prefilled prompt";
        return false;
    }
    depth=std::min({depth,opts_.max_chunk-1,opts_.max_ctx-cur_pos_-1});
    return tp_->forward(*this,&token,1,depth,nullptr,&logits,&best,err);
}

bool NcEngine::load(const NcEngineOpts& opts_in,std::string& err){
    unload();
    NcEngineOpts opts = opts_in;
    if(opts.weights_mode!="original" && opts.weights_mode!="fast"){
        err="--weights must be original or fast";return false;
    }
    if(opts.tp_size<0 || opts.tp_size>4){
        err="--tp must be 1, 2, 3, or 4";return false;
    }
    if(opts.vision_mode!="auto" && opts.vision_mode!="cpu" && opts.vision_mode!="gpu"){
        err="--vision-mode must be auto, cpu or gpu";return false;
    }
    if(opts.load_mtp && (opts.mtp_depth<1||opts.mtp_depth>5)){err="MTP depth must be 1..5";return false;}
    const bool explicit_tp_place = (opts.placement=="tp" || opts.placement=="tp2" ||
                                    opts.placement=="tp3" || opts.placement=="tp4");
    if(opts.placement!="auto" && opts.placement!="split" && !explicit_tp_place){
        err="unknown placement";return false;
    }
    int place_tp = 0;
    if(opts.placement=="tp2") place_tp=2;
    else if(opts.placement=="tp3") place_tp=3;
    else if(opts.placement=="tp4") place_tp=4;
    if(opts.tp_size>=2 && place_tp>=2 && opts.tp_size!=place_tp){
        err="--tp conflicts with --placement";return false;
    }
    if(opts.tp_size==1 && explicit_tp_place){
        err="--tp 1 conflicts with TP --placement";return false;
    }
    if(opts.tp_size>=2 && opts.placement=="split"){
        err="--tp conflicts with --placement split";return false;
    }
    if(opts.tp_size==0 && place_tp>=2) opts.tp_size=place_tp;

    if(opts.tp_size>=2 && int(opts.gpu_ids.size())==1){
        opts.gpu_ids.clear();
        for(int g=0;g<opts.tp_size;++g) opts.gpu_ids.push_back(g);
    }
    if(opts.tp_size>=2 && int(opts.gpu_ids.size())!=opts.tp_size){
        err="--tp count does not match --gpu-ids / --gpus count";return false;
    }
    if(!opts.mmproj_path.empty() && (explicit_tp_place || opts.tp_size>=2)){
        err="TP uses the embedded Nano Pixtral encoder";return false;
    }
    if(opts.tp_wire!="bf16"&&opts.tp_wire!="fp32"){err="unknown TP wire type";return false;}
    if(opts.tp_mx_q8 < -1 || opts.tp_mx_q8 > 1){
        err="invalid TP routed activation mode";return false;
    }
    if(opts.tp_stripes!=16&&opts.tp_stripes!=32&&opts.tp_stripes!=64){
        err="TP prefill needs 16, 32 or 64 stripes";return false;
    }
    if((opts.stage_min && opts.stage_min<5) || opts.stage_warm<0 ||
       (opts.stage_warm && !opts.stage_min)){
        err="--stage-min needs at least 5 rows for warmup";return false;
    }

    const int ng = int(opts.gpu_ids.size());
    const bool want_tp = (opts.tp_size >= 2) || explicit_tp_place ||
        (opts.placement=="auto" && opts.tp_size!=1 &&
         (ng==4 || (opts.weights_mode=="fast" && (ng==2 || ng==3))));

    // Apply clean --weights fast defaults without breaking --weights original baseline.
    if(opts.weights_mode=="fast"){
        if(!opts.mtp_sample_explicit) opts.mtp_sample=true;
        if(!opts.kv_place_explicit && ng<=2) opts.kv_place=NcKvPlace::RAM;
        if(!opts.chunk_explicit) opts.max_chunk = want_tp ? 2048 : 1024;
        if(!opts.dense_quant_explicit) opts.dense_quant="q8all";
        if(!want_tp){
            opts.placement="split";
            opts.split_fast=true;
            opts.stable=true;
            opts.cpu_q8=true;
            if(!opts.graphs) opts.split_segments=true;
            if(opts.stage_min==0 && !opts.hooks.map_plane) opts.stage_min=32;
            if(opts.shortcut_overlap && opts.route_packet) opts.split_early_cpu=true;
            if(opts.eff_promote_live() && opts.stage_min>0 && !opts.reclaim_prefill &&
               opts.peer_device<0 && opts.stage_warm==0){
                if(opts.cache_warm==0) opts.cache_warm=64;
                if(opts.cache_budget==0) opts.cache_budget=14;
            }
        } else {
            opts.graphs=true;
            opts.stable=true;
            if(opts.fast_head < 0) opts.fast_head=0;
            if(opts.sparse_w2 < 0) opts.sparse_w2=0;
            if(!opts.tp_wire_explicit) opts.tp_wire="bf16";
            if(!opts.tp_pp_bf16_explicit) opts.tp_pp_bf16=true;
            if(!opts.tp_rsag_explicit) opts.tp_rsag=true;
            if(opts.tp_mx_q8 < 0) opts.tp_mx_q8=1;
        }
    } else if(!want_tp && opts.eff_sparse_w2() && opts.peer_device<0){
        opts.placement="split";
        opts.split_fast=true;
        opts.stable=true;
    }

    if ((opts.stage_min || opts.split_fast || opts.split_pipe || opts.cpu_q8 || !opts.expert_profile.empty() ||
         !opts.route_trace.empty()) && (opts.placement!="split" || !opts.split_fast)) {
        err="split options require --placement split --split-fast";return false;
    }
    bool possible=opts.mmproj_path.empty()&&(ng>=2 && ng<=4)&&opts.peer_device<0&&opts.split_block<0&&
        opts.fixed_slots<0&&opts.vram_experts_cap_gib<0&&opts.max_chunk>=4&&opts.max_chunk<=4096&&
        !GgufDir::is_gguf_path(opts.model_dir);
    if(possible && want_tp){
        auto ids=opts.gpu_ids;
        std::sort(ids.begin(),ids.end());
        if(ids[0]<0||std::adjacent_find(ids.begin(),ids.end())!=ids.end()){
            err="need distinct GPU ids for TP";return false;
        }
        if(!parse_nc_config(opts.model_dir+"/params.json",cfg_,err))return false;
        const auto& c=cfg_;
        possible=c.dim==3072&&c.num_blocks()==40&&c.vocab_size==262144&&c.num_experts==512&&
            c.n_heads==16&&c.head_dim==256&&c.n_kv_heads==1&&c.gdp_n_qk_heads==24&&c.gdp_n_v_heads==24&&
            c.gdp_qk_head_dim==128&&c.gdp_v_head_dim==64&&c.gdp_num_householder==3&&c.num_gdp_layers==32&&
            c.expert_hidden_dim==4096&&c.expert_latent_dim==768&&c.dsa_topk==2048&&
            c.hidden_dim==12288&&c.num_experts_per_tok==10&&(!opts.load_mtp||c.mtp_shortcut_moe);
        if(possible){
            if(!(opts.mtp_floor>=0 && opts.mtp_floor<=1) ||
               (opts.mtp_floor>0 && (!opts.load_mtp || !opts.graphs || !opts.tp_parallel ||
                                     !opts.dump_taps_dir.empty()))){
                err="TP probability gating needs MTP, graphs, parallel launch and no taps";return false;
            }
            impl_->taps_dumped=false;opts_=opts;
            auto tp=std::make_unique<Tp>();
            if(tp->init(*this,err)){tp_=std::move(tp);return true;}
            if(explicit_tp_place || opts.tp_size>=2 ||
               (err.find("insufficient free memory")==std::string::npos &&
                err!="TP requires sm_80 or newer"))return false;
            std::fprintf(stderr,"[tp%d] %s, using split\n",ng,err.c_str());err.clear();
        }
    }
    if(explicit_tp_place || opts.tp_size>=2){err="TP requires official Nano and 2..4 GPUs";return false;}
    if(opts.load_mtp && opts.mtp_depth>3){err="MTP depths 4 and 5 need TP";return false;}
    return load_local(opts,-1,err,nullptr,1);
}
