// SPDX-License-Identifier: MIT
// Included in frost_tp.cu after Rank. Each rank owns its control weights,
// recurrent state and speculative journal. Only the final residual and the
// draft taps belong to the caller.
constexpr int D=4*H, HS=9*D, Tail=3*128, MaxT=8;
constexpr float epsilon=1.e-6f;
using strata::core::SessionState;
using strata::core::WeightTable;

struct Control {
    FusedGrArgs hc[2]{};
    const uint16_t *router{}, *scalar{}, *alpha{}, *beta{}, *iq{}, *ik{};
    const float *dt{}, *a{}, *qn{}, *kn{}, *iqn{}, *ikn{};
};


__global__ void qsa_positions(const int* steps,int* out,int heads,int rows) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<rows*heads) out[i]=steps[(i/heads)*kStepCount+kStepPos];
    if (i<rows*heads/8) out[rows*heads+i]=steps[(i/(heads/8))*kStepCount+kStepPos];
    if (i<rows*4) out[rows*(heads+heads/8)+i]=steps[(i/4)*kStepCount+kStepPos];
}
__global__ void qsa_unpack(const float* data,float* qg,float* q,float* k,float* v,int width) {
    int j=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
    int kv=width/8;
    const float* row=data+t*(2*width+2*kv);
    qg[t*2*width+j]=row[j];
    qg[t*2*width+width+j]=row[width+j];
    q[t*width+j]=row[2*(j/256)*256+j%256];
    if(j<kv) {
        k[t*kv+j]=row[2*width+j];
        v[t*kv+j]=row[2*width+kv+j];
    }
}
template<bool Save=false>
__global__ void restore_local(const float* src,int stride,float* target,int c,int rank) {
    int j=blockIdx.x*256+threadIdx.x;
    int state=c*64;
    if(j>=state+3*c) return;
    int index=j;
    if(c==4096) {
        if(j<state) index=j/H*2*H+source_col(0,rank,j%H);
        else {
            int col=(j-state)/3;
            int channel=col<H ? col/1024*H+rank*1024+col%1024 : 4096+source_col(0,rank,col-H);
            index=2*state_size+channel*3+(j-state)%3;
        }
    }
    if constexpr (Save) target[blockIdx.y*stride+index]=src[blockIdx.y*(state+3*c)+j];
    else target[blockIdx.y*(state+3*c)+j]=src[blockIdx.y*stride+index];
}
__global__ void timestamp(unsigned long long* ticks,int i) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    ticks[i]=now;
}

struct Local {
    Control weights[Layers]{};
    FusedGrArgs output{};
    Buffer<unsigned> counters;
    std::vector<std::unique_ptr<Buffer<uint8_t>>> copies;
    int device=-1,root_device{},rank{},channels{},blocks{},cap{};
    ~Local() { if(device>=0) (void)cudaSetDevice(device); }
    int begin{},end{},gdns{},qsas{};
    Buffer<uint8_t> embed;
    Buffer<uint16_t> hc_matrix,compact;
    int embed_type{};
    size_t embed_row{};
    Buffer<float> R,lo,rs,inj,mix,scratch,ple,hist,snap;
    Buffer<float> memory,raw,h,ab,keys,tails,pool,tail,dead,score,attn;
    Buffer<int> step,pos,token,block_pos,selected,verdict,one;
    PleWeights pw{};
    QsaIndexerBuffers index[10]{};
    QsaIndexerLayers journal{};
    int stride() const { return channels*67; }

    template<class T> const T* clone(const T* root,size_t count,int heads=0) {
        if(!root) return nullptr;
        local(root,root_device);
        if(!rank && !heads) return root;
        std::vector<T> host(count);
        check(cudaMemcpy(host.data(),root,count*sizeof(T),cudaMemcpyDeviceToHost),"read control");
        if(heads) {
            size_t width=count/32;
            for(int i=0;i<16;++i) {
                int src=source_col(0,rank,128*i)/128;
                std::memmove(host.data()+i*width,host.data()+src*width,width*sizeof(T));
            }
            count/=2;
        }
        Restore restore;
        check(cudaSetDevice(device),"replica device");
        auto& b=copies.emplace_back(std::make_unique<Buffer<uint8_t>>());
        b->load(host.data(),count*sizeof(T));
        local(b->ptr,device);
        return reinterpret_cast<const T*>(b->ptr);
    }
    void prepare(int id,int dev,int leader,int lb,int le,int c,int max_rows,SessionState& ss,const WeightTable& wt,const QsaShapes& shape) {
        rank=id; device=dev; root_device=leader; channels=c;
        begin=lb; end=le;
        gdns=(end-begin)/4*3;
        qsas=(end-begin)/4;
        if(ss.gdn_ord0!=begin/4*3 || ss.qsa_ord0!=begin/4 || ss.gdn_alloc!=gdns || ss.qsa_alloc!=qsas)
            throw std::runtime_error("TP session range does not match its layer split");
        blocks=int(ss.qsa_states[ss.qsa_primary()].max_cells/4)+2;
        cap=int(qsa_selection_width(kTopkMaxCells,shape));
        for(int l=begin;l<end;++l) {
            auto& w=weights[l];
            auto ref=[&](std::string key) -> const strata::core::WeightRef& {
                auto* p=wt.find("blk."+std::to_string(l)+"."+key);
                if(!p || (!p->data && !p->hc_q8)) throw std::runtime_error("TP missing control: "+key);
                return *p;
            };
            auto bf=[&](const std::string& key,int heads=0) {
                const auto& t=ref(key+".weight");
                return clone(static_cast<const uint16_t*>(t.data),t.elements,heads);
            };
            auto fp=[&](const std::string& key,int heads=0) {
                const auto& t=ref(key);
                return clone(static_cast<const float*>(t.data),t.elements,heads);
            };
            for(int j=0;j<2;++j) {
                const std::string p=j?"hc_ffn_":"hc_attn_";
                auto& a=w.hc[j];
                a.w_norm=fp(p+"norm.weight");
                a.w_inject=bf(p+"inject");
                auto proj=[&](std::string name,const uint16_t*& data,const uint8_t*& quant,const float*& scale) {
                    const auto& t=ref(name+".weight");
                    if(t.hc_q8) quant=clone(static_cast<const uint8_t*>(t.hc_q8),t.elements/32*34);
                    else if(t.q8_scale) {
                        data=reinterpret_cast<const uint16_t*>(clone(static_cast<const uint8_t*>(t.data),t.elements));
                        scale=clone(t.q8_scale,t.elements/32);
                    } else data=bf(name);
                };
                proj(p+"down",a.w_down,a.q8_down,a.s_down);
                proj(p+"up",a.w_up,a.q8_up,a.s_up);
            }
            w.router=bf("ffn_gate_inp");
            w.scalar=bf("ffn_gate_inp_shexp");
            if(l%4==3) {
                w.iq=bf("indexer.q_proj"); w.ik=bf("indexer.k_proj");
                w.iqn=fp("indexer.q_norm.weight"); w.ikn=fp("indexer.k_norm.weight");
                w.qn=fp("attn_q_norm.weight"); w.kn=fp("attn_k_norm.weight");
            } else {
                w.alpha=bf("ssm_alpha",c==4096); w.beta=bf("ssm_beta",c==4096);
                w.dt=fp("ssm_dt.bias",c==4096); w.a=fp("ssm_a",c==4096);
            }
        }
        if(rank && end==Layers) {
            const auto *norm=wt.find("output_hc_norm.weight"),*down=wt.find("output_hc_down.weight"),
                       *up=wt.find("output_hc_up.weight");
            if(norm && down && up && down->hc_q8 && up->hc_q8) {
                output.w_norm=clone(static_cast<const float*>(norm->data),D);
                output.q8_down=clone(static_cast<const uint8_t*>(down->hc_q8),down->elements/32*34);
                output.q8_up=clone(static_cast<const uint8_t*>(up->hc_q8),up->elements/32*34);
            }
        }
        if(!begin) {
            auto& p=ss.ple.w;
            pw.key_bf16=clone(p.key_bf16,H*D);
            pw.value_bf16=clone(p.value_bf16,H*H);
            pw.norm_key=clone(p.norm_key,D); pw.norm_query=clone(p.norm_query,D);
            pw.norm_conv=clone(p.norm_conv,D); pw.conv1d_f16=clone(p.conv1d_f16,4*D);
            if(!pw.key_bf16 || !pw.value_bf16) throw std::runtime_error("TP requires BF16 PLE projections");
        }
        Restore restore;
        check(cudaSetDevice(dev),"local workspaces");
        int rows=std::max(max_rows,32);
        const int keep=1;
        one.load(&keep,1);
        counters.alloc(H/32);
        check(cudaMemset(counters.ptr,0,H/32*sizeof(unsigned)),"HC counters");
        hc_matrix.alloc(256*D);
        R.alloc(MaxT*D); lo.alloc(MaxT*256); rs.alloc(MaxT*4); inj.alloc(MaxT*8);
        mix.alloc(MaxT*H); scratch.alloc(MaxT*4*D); ple.alloc(MaxT*H);
        memory.alloc(gdns*stride()); raw.alloc(gdns*MaxT*c); h.alloc(gdns*MaxT*c);
        ab.alloc(2*gdns*MaxT*(c/256));
        step.alloc(MaxT*kStepCount); pos.alloc(MaxT*22); token.alloc(MaxT);
        selected.alloc(MaxT*cap); score.alloc(size_t(64)*blocks);
        attn.alloc(MaxT*qsa_decode_attn_scratch_floats(cap,shape));
        if(rank) {
            hist.alloc(HS); snap.alloc((MaxT+1)*HS);
            keys.alloc(qsas*rows*128); tails.alloc(qsas*Tail);
            pool.alloc(size_t(qsas)*blocks*128); tail.alloc(qsas*Tail); dead.alloc(qsas*128);
            block_pos.alloc(qsas); verdict.alloc(rows+2);
        }
        for(int i=0;i<qsas;++i) {
            auto& st=ss.qsa_states[begin/4+i];
            if(st.kv_rot || !st.kv_int8 || st.idx_pooled_shared || st.max_cells/4+2!=blocks)
                throw std::runtime_error("TP requires linear INT8 KV and an unpaged index");
            auto& b=index[i];
            if(rank) b={tail.ptr+i*Tail,dead.ptr+i*128,pool.ptr+size_t(i)*blocks*128,block_pos.ptr+i,nullptr,0};
            else b={st.idx_tail,st.idx_dead,st.idx_pooled,st.idx_block_pos,nullptr,0};
            if(rank) {
                journal.gamma[i]=weights[begin+4*i+3].ikn;
                journal.tail_src[i]=tails.ptr+i*Tail;
                journal.tail[i]=tail.ptr+i*Tail; journal.dead[i]=dead.ptr+i*128;
                journal.pooled[i]=pool.ptr+size_t(i)*blocks*128;
                journal.block_pos[i]=block_pos.ptr+i;
            }
        }
    }
    void hc(int l,int half,int n,float* residual,Rank& r,cudaStream_t s,bool apply_output=true) {
        FusedGrArgs args[MaxT];
        for(int t=0;t<n;++t) {
            auto& a=args[t];
            a=l==Layers?output:weights[l].hc[half];
            a.q8_cnt=counters.ptr;
            a.q8_mixed=r.xq.ptr+t*(H/32)*36;
            a.R=a.R_out=residual+t*D;
            a.apply=l==Layers ? apply_output : (half || l>1);
            a.bo_prev=r.result.ptr+t*H;
            a.inj_prev=inj.ptr+((1-half)*MaxT+t)*4;
            a.inject_out=inj.ptr+(half*MaxT+t)*4;
            a.lo=lo.ptr+t*256; a.rs=rs.ptr+t*4; a.mixed=mix.ptr+t*H;
        }
        // Match the verifier's Q8 hyper-connection sum of squares across
        // all window widths, including the peer's final head input.
        if(!bigblk::read(args,n,scratch.ptr,s))
            native_quantize_q8_1(mix.ptr,r.xq.ptr,n*H,1,s);
    }
    void apply_ple(int n,float* residual,const float* result,float* hist0,float* snap0,cudaStream_t s) {
        gr_write_multi(residual,result,inj.ptr+MaxT*4,{H,4,256},residual,n,s);
        auto* key=scratch.ptr;
        auto* value=key+n*D;
        bf16_gemv_fp32_mmvf_multi(ple.ptr,H,pw.key_bf16,key,D,H,D,n,s);
        bf16_gemv_fp32_mmvf_multi(ple.ptr,H,pw.value_bf16,value,H,H,H,n,s);
        native_ple_postops_batch_snap(key,residual,value,hist0,pw,key+2*n*D,key+3*n*D,lo.ptr,n,snap0,s);
    }
    void gdn(int l,int n,Rank& r,cudaStream_t s,bool commit) {
        int c=channels,hv=c/256,gi=l-l/4-3*(begin/4);
        float* state=memory.ptr+gi*stride();
        float* input=raw.ptr+gi*MaxT*c;
        float* activated=h.ptr+gi*MaxT*c;
        float* gate=ab.ptr+gi*MaxT*hv;
        float* beta=gate+gdns*MaxT*hv;
        const auto& w=weights[l];
        // The two scalar gates read the HC result independently of QKV/Z.
        gdn_ab_multi(mix.ptr,w.alpha,w.beta,w.dt,w.a,gate,beta,H,hv,n,r.branch(s));
        r.finish();
        native_mmvq(8,r.layer[l].projection.ptr,r.xq.ptr,r.parts.ptr,H,3*c/2,n,s);
        unpack_gdn<<<dim3(c/256,n),256,0,s>>>(r.parts.ptr,input,scratch.ptr,c,n);
        gdn_conv_l2_multi(state+c*64,input,r.layer[l].conv.ptr,activated,c,hv,epsilon,n,s,0,commit);
        r.join(s);
        gdn_step_norm_multi(state,activated,c,gate,beta,scratch.ptr,r.layer[l].norm.ptr,
                            epsilon,r.shared.ptr,hv/2,hv,n,commit?one.ptr:nullptr,s,0,r.xq.ptr);
    }
    void commit(const int* keep,cudaStream_t s) {
        int c=channels,hv=c/256;
        if(!gdn_commit_layers(memory.ptr,stride(),c*64,raw.ptr,MaxT*c,h.ptr,MaxT*c,
                              ab.ptr,ab.ptr+gdns*MaxT*hv,MaxT*hv,c,hv/2,hv,MaxT,gdns,keep,s))
            throw std::runtime_error("TP requires a batched GDN commit");
    }
    void attention(int l,const Window& win,Rank& r,const QsaAttnPools& pools,
                   const QsaShapes& shape,int cells,cudaStream_t s) {
        const int n=win.rows,nh=int(shape.n_head),width=nh*256,kv=width/8,qi=(l-begin)/4;
        const auto& w=weights[l];
        float* qg=scratch.ptr;
        float* q=qg+n*2*width;
        float* k=q+n*width;
        float* v=k+n*kv;
        float* iq=v+n*kv;
        float* ik=rank?keys.ptr+qi*win.max_rows*128:win.keys+(l/4)*win.max_rows*128;
        float* saved=rank?tails.ptr+qi*Tail:win.tails+(l/4)*Tail;
        const auto* steps=rank?step.ptr:win.steps;
        // The replicated indexer needs only the HC output and step metadata.
        auto ix=r.branch(s);
        native_mmvq(8,r.layer[l].projection.ptr,r.xq.ptr,r.parts.ptr,H,width*9/4,n,s);
        qsa_unpack<<<dim3(nh,n),256,0,s>>>(r.parts.ptr,qg,q,k,v,width);
        auto norm=[&](float* x,const float* gamma,int heads,int dim,int offset,cudaStream_t st) {
            native_qsa_rms_norm_rope(x,dim,gamma,x,n*heads,dim,shape.n_rot,epsilon,rope_scaling(),pos.ptr+offset,st);
        };
        norm(k,w.kn,nh/8,256,n*nh,s);
        kv_append_q8_steps(const_cast<int8_t*>(pools.k_q),const_cast<int8_t*>(pools.v_q),
            const_cast<uint16_t*>(pools.k_scale),const_cast<uint16_t*>(pools.v_scale),pools.page_table,
            steps,kStepCount,k,v,kv,n,shape,s,nullptr);
        norm(q,w.qn,nh,256,0,s);
        bf16_gemv_fp32_mmvf_multi(mix.ptr,H,w.ik,ik,128,H,128,n,ix);
        if(!win.self_commit) copy_from_mapped(saved,rank?tail.ptr+qi*Tail:index[qi].tail,Tail,ix);
        native_qsa_indexer_append_steps(ik,steps+kStepPos,kStepCount,n,0,w.ikn,epsilon,
                                        index[qi],shape,cells,rope_scaling(),ix);
        bf16_gemv_fp32_mmvf_multi(mix.ptr,H,w.iq,iq,512,H,512,n,ix);
        norm(iq,w.iqn,4,128,n*(nh+nh/8),ix);
        qsa_block_scores(index[qi].pooled,index[qi].dead,iq,steps,n,blocks,shape,score.ptr,ix);
        qsa_block_topk(score.ptr,steps,n,blocks,cap,shape,selected.ptr,ix);
        r.finish();
        r.join(s);
        qsa_decode_attn_batch(q,pools,selected.ptr,steps,cap,shape,attn.ptr,r.shared.ptr,n,s);
        qsa_gate_quant<<<n*nh,256,0,s>>>(r.shared.ptr,qg,reinterpret_cast<GateBlock*>(r.xq.ptr));
        check(cudaGetLastError(),"TP QSA gate quantization");
    }
    void ffn(int l,int n,Rank& r,cudaStream_t s) {
        const auto& w=weights[l];
        auto* ids=selected.ptr;
        auto* scores=scratch.ptr;
        auto* prob=scores+n*E;
        r.start_shared(l,n,s);
        auto* scalar=prob+n*K;
        if(!bf16_gemv_fp32_mmvf_multi_aux(mix.ptr,H,w.router,scores,E,H,E,n,w.scalar,scalar,1,s)) {
            bf16_gemv_fp32_mmvf_multi(mix.ptr,H,w.router,scores,E,H,E,n,s);
            shared_gate<<<n,256,0,s>>>(scalar,mix.ptr,reinterpret_cast<const __nv_bfloat16*>(w.scalar));
        }
        r.routed(l,n,scores,ids,prob,scalar,s);
    }
};
