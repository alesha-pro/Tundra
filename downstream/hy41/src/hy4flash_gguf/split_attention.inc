// SPDX-License-Identifier: MIT
// Included inside Group. Each rank owns a stride-R subset of the linear
// prefix. Replicating only QB and KB permits a broadcast of the small Q8
// residual instead of all absorbed queries. VB runs after the LSE merge.
static constexpr int split_count = 16;
int* split_cursors = nullptr;
int split_base = -1;
size_t prefix_used[R]{};
struct PositionLayer {
    int capacity{}, owner{-1};
    unsigned* present[R]{};
    char *cache[R]{}, *weights[R]{};
};
std::map<int,PositionLayer> split_layers;

void split_prefix(bool active, int base, cudaStream_t main) {
    if (!(attention_mode() & 64)) return;
    const size_t n = R*mirror_layers*strata::tp::kv_stripes;
    if (!active) {
        split_base = -1;
        return;
    }
    if (!split_cursors) split_cursors = a[0].template alloc<int>(n);
    if (split_base<0 || base<split_base || !base)
        check(cudaMemsetAsync(split_cursors,0,n*sizeof(int),main),"TP reset position shards");
    split_base = base;
}

bool split_attention(const AttentionTile& x, cudaStream_t main) {
    namespace tp = strata::tp;
    namespace sk = strata::hy41_mla;
    const int m=x.rows, h=x.heads, q=m*h;
    if (!(attention_mode() & 64) || !tensor || !split_cursors || split_base<0 ||
        x.ring || x.window || !x.linear || x.slots || !x.qb || !x.latent || !x.pos ||
        m<1 || m>kGemmT || m>window || h!=32 || x.block<0 || x.block>=mirror_layers ||
        (x.sel && x.n_sel<=0) ||
        !(own::mmvq_grouped_supported(x.kt,1) || x.kt==30) ||
        !(own::mmvq_grouped_supported(x.vt,1) || x.vt==30))
        return false;
    const bool tree=x.pq && x.pq->tree_mask;
    const int cap=(x.stride+R-1)/R;
    const size_t allocated=size_t(cap)+8;
    const size_t qb=own::mmvq_weight_bytes(x.qt,1024,h*256);
    const size_t kb=(x.kt==30 ? size_t(192)*512*2 : own::mmvq_weight_bytes(x.kt,192,512))*h;
    const size_t latent=own::act_size(1024,m);
    const size_t packet=q*514;
    const size_t absorb=(mla_absorb_scratch_bytes(192,m,h)+15)/16*4;
    const size_t required=R*packet+q*(256+64+512+514*split_count)+
                          (latent+15)/16*4+2*m+q+size_t(m)*std::max(0,x.n_sel)+absorb+(tree ? (x.sel ? 0 : size_t(cap)*m)+2 : 0);
    if (!qb || !kb || required>size_t(tile)*dim*picks) return false;
    auto [it,first]=split_layers.emplace(x.block,PositionLayer{});
    auto& layer=it->second;
    if (first) {
        // If this rank owns the original cache, access its stripe in place.
        cudaPointerAttributes la{},pa{};
        check(cudaPointerGetAttributes(&la,x.lat),"TP latent owner");
        check(cudaPointerGetAttributes(&pa,x.pe),"TP rotary owner");
        if (la.type == cudaMemoryTypeDevice && la.device == pa.device) layer.owner=la.device;
        // A peer uses its layer-major receive buffer only during a prompt.
        // Reserve the first 4 MiB for the sliding ring even if a mirror is
        // declined. A new prompt or a fallback invalidates the cursors.
        constexpr size_t ring_space=4ull<<20;
        bool reuse[R]{};
        for (int g=0; g<R; ++g) {
            select(g);
            size_t free,total;
            check(cudaMemGetInfo(&free,&total),"TP position memory");
            reuse[g]=g && g!=layer.owner && a[g].head_kv.second>=ring_space+prefix_used[g]+allocated*672;
            const bool loaded=a[g].split_weights.count(x.block);
            const size_t needed=(layer.owner==g || reuse[g] ? 0 : allocated*672)+(g && !loaded ? qb+kb : 0);
            if (free<needed+((loaded ? 64ull : 80ull)<<20)) {
                std::fprintf(stderr,"HY41_TP_POSITION_SKIP block=%d rank=%d free=%zu bytes=%zu\n",
                             x.block,g,free,needed);
                select(0);
                return false;
            }
        }
        for (int g=R-1; g>=0; --g) {
            select(g);
            auto& r=a[g];
            if (reuse[g]) {
                layer.cache[g]=r.head_kv.first+ring_space+prefix_used[g];
                prefix_used[g]+=allocated*672;
            } else if (layer.owner!=g) layer.cache[g]=r.template alloc<char>(allocated*672);
            if (layer.owner!=g && (attention_mode() & 67108864))
                layer.present[g]=r.template alloc<unsigned>((cap+31)/32);
            if (!g) continue;
            if (auto w=r.split_weights.find(x.block); w!=r.split_weights.end()) {
                layer.weights[g]=w->second;
                continue;
            }
            layer.weights[g]=r.template alloc<char>(qb+kb);
            check(cudaMemcpyPeerAsync(layer.weights[g],g,x.qb,0,qb,r.stream),"TP position QB");
            check(cudaMemcpyPeerAsync(layer.weights[g]+qb,g,x.kb,0,kb,r.stream),"TP position KB");
        }
        layer.capacity=cap;
        std::fprintf(stderr,"HY41_TP_POSITION block=%d ranks=%d local=%d bytes=%zu\n",
                     x.block,R,cap,allocated*672);
    }
    if (layer.capacity!=cap) return false;
    // Deliver each group of position partials to its VB owner. This
    // preserves FP32 rank order and reduces the primary PCIe receive load.
    float* inbox[R];
    bool owners=(attention_mode() & 4194304)!=0;
    for (int g=0;g<R;++g) {
        // The first packet is the sender's own scratch. All receives
        // occupy the second packet below the query and KV workspace.
        inbox[g]=a[g].parts+packet;
        if (g && !a[g].split_vb.count(x.block)) owners=false;
    }
    fork(main);
    for (int g=R-1; g>=0; --g) {
        select(g);
        auto& r=a[g];
        auto s=r.stream;
        auto* local=r.parts;
        float* query=local+R*packet;
        float* rope=query+q*256;
        float* qa=rope+q*64;
        float* parts=qa+q*512;
        float* stats=parts+q*512*split_count;
        float* residual=stats+q*2*split_count;
        float* scratch=residual+(latent+15)/16*4;
        auto* pos=reinterpret_cast<int*>(scratch+absorb);
        int* lengths=pos+m, *heads=lengths+m, *slots=heads+q;
        const bool in_place=layer.owner==g;
        tp::PositionShard shard{g,R,cap,544,128,layer.cache[g],in_place ? nullptr : layer.cache[g]+allocated*544,
            split_cursors+(x.block*R+g)*tp::kv_stripes,in_place};
        shard.present=layer.present[g];
        // The compaction loop consults the list one warp at a time.
        // A remote load per iteration serializes as many as 65 PCIe
        // round trips. Stage the list in the idle routed input instead.
        const auto* selected=x.sel;
        if (g && selected && size_t(m)*x.n_sel<=size_t(tile)*dim) {
            check(cudaMemcpyAsync(r.input,selected,size_t(m)*x.n_sel*sizeof(int),
                                  cudaMemcpyDefault,s),"TP position selections");
            selected=reinterpret_cast<const int*>(r.input);
        }
        auto* pages=slots+size_t(m)*std::max(0,x.n_sel);
        auto* mask=tree ? reinterpret_cast<uint8_t*>(pages+(x.sel ? 0 : size_t(cap)*m)) : nullptr;
        split_metadata<<<(q+255)/256,256,0,s>>>(pos,x.pos,heads,m,q,
                                                tree ? x.pq->tree_mask : nullptr,mask);
        check(tp::update_position_shard(shard,x.lat,x.pe,pos,m,selected,x.n_sel,lengths,slots,s),
              "TP append position shard");
        if (g) check(cudaMemcpyAsync(residual,x.latent,latent,cudaMemcpyDefault,s),"TP Q8 residual");
        own::mmvq(x.qt,g ? layer.weights[g] : x.qb,g ? residual : x.latent,query,1024,h*256,m,s);
        rope_norm(query,rope,64,64,h,m,pos,x.rope_base,s,256,192);
        MlaPerQuery pq{lengths,heads,nullptr};
        mla_absorb(query,g ? layer.weights[g]+qb : x.kb,x.kt,256,192,512,h,m,qa,scratch,s,&pq);
        sk::MlaLatentArgs v;
        v.n_head=h; v.n_tok=m; v.scale=1.f/16;
        v.q_abs=qa; v.qa_tok=512; v.qa_head=m*512;
        v.q_rope=rope; v.qr_tok=h*64; v.qr_head=64;
        v.type=sk::MlaCacheType::kQ8_0;
        if (tree) {
            const int width=x.sel ? x.n_sel : std::min(cap,2048);
            tree_position_pages<<<dim3((width+255)/256,m),256,0,s>>>(pages,cap,g,R,pos,mask,
                static_cast<const uint4*>(x.lat),static_cast<const uint4*>(x.pe),
                static_cast<uint4*>(shard.latent),static_cast<uint4*>(shard.rotary),
                lengths,x.sel ? slots : nullptr,x.n_sel);
            if (!x.sel) {
                v.page_table=pages; v.page_size=1; v.pt_tok=cap;
            }
        }
        const int stride=in_place && !tree ? R : 1;
        const int offset=tree ? 0 : g;
        v.lat=in_place ? static_cast<const char*>(x.lat)+offset*544 : shard.latent;
        v.lat_stride=stride*544;
        v.lat_scales=static_cast<const char*>(v.lat)+512; v.scale_stride=stride*272;
        v.pe=in_place ? static_cast<const char*>(x.pe)+offset*128 : shard.rotary;
        v.pe_stride=stride*64;
        if (tree && x.sel) {
            // The selection now addresses physical rows, including the
            // peer's eight-row scratch suffix past the committed stripe.
            v.max_kv=v.n_kv=in_place ? x.stride : int(allocated);
        } else {
            v.max_kv=cap; v.n_kv_dev=lengths; v.n_kv_dev_stride=1;
        }
        // The MLA planner uses the reserved width to choose 16/32/64-key
        // units. Keep the original width and its -1 tail so that a stripe
        // uses the same reduction order across verify and greedy graphs.
        if (x.sel) { v.sel=slots; v.n_sel=x.n_sel; v.sel_tok=x.n_sel; }
        v.precision=sk::MlaPrecision::kTcFast;
        v.bit_exact_per_query=true; v.n_split=split_count;
        v.part=parts; v.pmd=stats;
        check(sk::mla_latent_attn_partials(v,s),"TP position attention");
        check(tp::pack_softmax(parts,stats,split_count,512,q,local,s),"TP pack position sums");
        if (owners) {
            // Use the copy engines in XOR order. Stores to several BARs
            // from one reduction grid serialize on PCIe Ampere cards.
            check(tp::exchange_softmax(local,local+q*512,g,R,512,q,inbox,s),"TP position exchange");
        } else if (g) {
            check(cudaMemcpyAsync(a[0].parts+g*packet,local,packet*sizeof(float),cudaMemcpyDefault,s),
                  "TP return position sums");
        }
    }
    join(main);
    if (owners) {
        const int n=q/R;
        fork(main);
        for (int g=R-1;g>=0;--g) {
            select(g);
            auto s=a[g].stream;
            auto* rows=inbox[g]+packet;
            auto* workspace=rows+n*512;
            auto* scratch=workspace+n*512;
            auto* values=scratch+n*512;
            auto* ids=reinterpret_cast<int*>(values+n*256);
            const auto* sinks=x.sinks ? x.sinks+g*(h/R) : nullptr;
            const void* vb=g ? a[g].split_vb.at(x.block) : x.vb;
            split_metadata<<<(n+255)/256,256,0,s>>>(nullptr,nullptr,ids,m,n);
            check(tp::merge_softmax(inbox[g],R,512,h/R,m,sinks,rows,s),"TP merge position heads");
            mla_project_values(rows,workspace,vb,x.vt,512,256,h/R,m,ids,values,scratch,s);
            gather_heads<<<(n*64+255)/256,256,0,s>>>(reinterpret_cast<float4*>(x.result),
                reinterpret_cast<const float4*>(values),g,R,(h/R)*64,n*64);
            check(cudaPeekAtLastError(),"TP position values");
        }
        join(main);
        return true;
    }
    auto* sums=a[0].parts;
    auto* rows=sums+R*packet;
    auto* workspace=rows+q*512;
    auto* scratch=workspace+q*512;
    auto* head_ids=reinterpret_cast<int*>(scratch+q*512);
    split_metadata<<<(q+255)/256,256,0,main>>>(nullptr,nullptr,head_ids,m,q);
    check(tp::merge_softmax(sums,R,512,h,m,x.sinks,rows,main),"TP merge position sums");
    mla_project_values(rows,workspace,x.vb,x.vt,512,256,h,m,head_ids,x.result,scratch,main);
    return true;
}

// The prompt owns the same receive arena until the next layer. Use it
// for compact stripes, with no additional persistent KV allocation.
// A rank computes all queries on its stripe. Only the partial results for
// the destination's heads cross that link, and each VB stays on its owner.
bool previous_prompt_split=false;
bool reported_prompt_split=false;
bool split_prompt(const AttentionTile& x, cudaStream_t main) {
    namespace tp = strata::tp;
    namespace sk = strata::hy41_mla;
    constexpr int h=32, local_h=h/R;
    if (!(attention_mode() & 256) || !tensor || x.heads!=h || x.rows<=window || x.rows>tile ||
        x.ring || x.window || !x.linear || x.slots || x.pq || !x.qb || !x.latent || !x.pos ||
        x.prompt_base<0 || x.n_kv!=x.prompt_base+x.rows || x.n_kv>x.stride ||
        (x.sel && (x.n_sel<1 || x.n_sel>x.max_sel)) || !pgemm::dequant_supported(x.qt))
        return false;
    const size_t qb=own::mmvq_weight_bytes(x.qt,1024,h*256);
    if (!qb) return false;
    for (int g=1;g<R;++g)
        if (!a[g].split_weights.count(x.block) || !a[g].split_vb.count(x.block)) return false;
    const int cap=(x.stride+R-1)/R;
    const int batch=std::min({x.rows,256,tile/4});
    const size_t room=size_t(tile)*dim*picks;
    const size_t qmax=size_t(h)*batch;
    // Keep the mailbox and QB output below the dequantization slab. This
    // also allows one rank to send while another is still projecting.
    if (batch<=window || size_t(batch)*(514+std::max(0,x.n_sel))>size_t(tile)*dim ||
        qmax*(514+256)>room/2 ||
        qmax*(514+832)+std::max(qmax*514,mla_absorb_scratch_bytes(192,batch,h)/4+4)>room ||
        qmax*514+(qmax/R)*1024+mla_absorb_scratch_bytes(512,batch,local_h)/4+4>room)
        return false;
    float* inbox[R];
    int resident=previous_prompt_split ? x.resident_rows : 0;
    for (int g=R-1;g>=0;--g) {
        select(g);
        auto& r=a[g];
        prepare_gemm(r);
        auto& buffer=r.head_kv;
        // Peers also loan this arena to graph decode between prompts.
        const size_t bytes=g ? size_t(x.stride)*676 : size_t(cap)*672;
        if (buffer.second<bytes) {
            buffer={r.template alloc<char>(bytes),bytes};
            resident=0;
        }
        inbox[g]=r.parts;
    }
    for (int off=0;off<x.rows;off+=batch) {
        const int m=std::min(x.rows-off,batch), q=h*m;
        fork(main);
        for (int g=R-1;g>=0;--g) {
            select(g);
            auto& r=a[g];
            auto s=r.stream;
            auto* query=r.parts+q*514;
            auto* rope=query+q*256;
            auto* qa=rope+q*64;
            auto* part=qa+q*512;
            auto* stats=part+q*512;
            const auto* residual=static_cast<const uint16_t*>(x.latent)+size_t(off)*1024;
            auto* pos=reinterpret_cast<int*>(r.input+m*512);
            int* lengths=pos+m;
            int* slots=lengths+m;
            auto* cache=r.head_kv.first;
            tp::PositionShard shard{g,R,cap,544,128,cache,cache+size_t(cap)*544,nullptr,false,
                                    off ? x.prompt_base+off : resident};
            if (g) check(cudaMemcpyAsync(r.input,residual,size_t(m)*2048,cudaMemcpyDefault,s),
                         "TP split prompt residual");
            check(cudaMemcpyAsync(pos,x.pos+off,m*sizeof(int),cudaMemcpyDefault,s),"TP split positions");
            const int* sel=x.sel ? x.sel+size_t(off)*x.n_sel : nullptr;
            check(tp::update_position_shard(shard,x.lat,x.pe,pos,m,sel,x.n_sel,lengths,slots,s),
                  "TP prompt append");
            const auto* w=g ? r.split_weights.at(x.block) : nullptr;
            if (!r.wo->native(g ? reinterpret_cast<uint16_t*>(r.input) : residual,
                              x.qt,g ? w : x.qb,query,m,h*256,1024))
                throw std::runtime_error("TP split prompt QB");
            rope_norm(query,rope,64,64,h,m,pos,x.rope_base,s,256,192);
            mla_absorb(query,g ? w+qb : x.kb,x.kt,256,192,512,h,m,qa,part,s,nullptr);
            sk::MlaLatentArgs v;
            v.n_head=h; v.n_tok=m; v.scale=1.f/16;
            v.q_abs=qa; v.qa_tok=512; v.qa_head=m*512;
            v.q_rope=rope; v.qr_tok=h*64; v.qr_head=64;
            v.type=sk::MlaCacheType::kQ8_0;
            v.lat=cache; v.lat_stride=544; v.lat_scales=cache+512; v.scale_stride=272;
            v.pe=shard.rotary; v.pe_stride=64;
            v.max_kv=cap; v.n_kv_dev=lengths; v.n_kv_dev_stride=1;
            if (sel) { v.sel=slots; v.n_sel=x.n_sel; v.sel_tok=x.n_sel; }
            v.precision=sk::MlaPrecision::kTcFast;
            v.n_split=1; v.part=part; v.pmd=stats;
            check(sk::mla_latent_attn_partials(v,s),"TP prompt partial attention");
            check(tp::exchange_softmax(part,stats,g,R,512,q,inbox,s),"TP prompt head exchange");
        }
        join(main);
        fork(main);
        for (int g=R-1;g>=0;--g) {
            select(g);
            auto& r=a[g];
            auto s=r.stream;
            auto* rows=r.parts+q*514;
            auto* product=rows+q/R*512;
            auto* values=product+q/R*256;
            auto* scratch=values+q/R*256;
            const auto* sinks=x.sinks ? x.sinks+g*local_h : nullptr;
            check(tp::merge_softmax(r.parts,R,512,local_h,m,sinks,rows,s),"TP prompt LSE");
            // The grouped product reorders [token,head] to [head,token].
            mla_absorb(rows,g ? r.split_vb.at(x.block) : x.vb,x.vt,512,512,256,local_h,m,
                       product,scratch,s,nullptr);
            mla_unpack_queries(product,values,256,local_h,m,s);
            gather_heads<<<(q/R*64+255)/256,256,0,s>>>(
                reinterpret_cast<float4*>(x.result+size_t(off)*h*256),
                reinterpret_cast<const float4*>(values),g,R,local_h*64,q/R*64);
            check(cudaPeekAtLastError(),"TP prompt return");
        }
        join(main);
    }
    if (!reported_prompt_split) {
        std::fprintf(stderr,"HY41_TP_POSITION_PROMPT ranks=%d rows=%d tile=%d local=%d\n",R,x.rows,batch,cap);
        reported_prompt_split=true;
    }
    return true;
}
