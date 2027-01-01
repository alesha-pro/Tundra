#pragma once
#include "kv_quant.cuh"
#include <math_constants.h>
namespace glimmer::target {
// M16 flash attention. G heads share a dequantized K/V slab. A warp
// keeps all 16 query rows and their 128 outputs in registers. Split each
// probability into a rounded BF16 high part and the BF16 residual.
using Word=unsigned;
__device__ __forceinline__ Word pair(float a,float b){
    Word q;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(q):"f"(b),"f"(a));return q;
}
__device__ __forceinline__ void mm(float* o,Word a,Word b,Word c,Word d,Word x,Word y){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3])
        :"r"(a),"r"(b),"r"(c),"r"(d),"r"(x),"r"(y));
}
// Stage the next local tile while consuming the previous one. Even
// the tail uses full 16-byte shared writes, with invalid records zeroed.
template<int G>
__device__ __forceinline__ void stage_local(Cache c,int h,int token,int end,B (*k)[136],B (*v)[136]){
    #pragma unroll
    for(int i=threadIdx.x;i<256;i+=G*32){
        int t=token+i/16,d=(i%16)*8;
        int offset=c.index(t,h/16)*128+d;
        int bytes=t<end?16:0;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
            ::"r"(unsigned(__cvta_generic_to_shared(&k[i/16][d]))),"l"((B*)c.k+offset),"r"(bytes):"memory");
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
            ::"r"(unsigned(__cvta_generic_to_shared(&v[i/16][d]))),"l"((B*)c.v+offset),"r"(bytes):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
template<bool Global,int G,bool Serial,bool Draft=false,KvFormat Fmt=KvFormat::Q4>
__global__ __launch_bounds__(Serial?32:G*32) void flash(Cache c,int rows,int chunk,const B* q,Partial* p,
        const B* nk=nullptr,const B* nv=nullptr){
    constexpr bool pipe=!Global&&!Serial&&!Draft&&G<16;
    constexpr int stages=pipe?2:1;
    __shared__ __align__(16) B keys[stages][16][136],vals[stages][16][136];
    int lane=threadIdx.x%32,rr=lane/4,t=lane%4;
    int h=blockIdx.y*G+threadIdx.x/32,pos=*c.pos+blockIdx.z*16;
    rows=min(rows-int(blockIdx.z)*16,16);
    q+=blockIdx.z*16*c.heads*128;
    int records=c.stride?c.stride:gridDim.x;
    p+=size_t(blockIdx.z)*16*c.heads*records;
    int start=(Global?0:(max(0,pos-2047)/chunk)*chunk)+(c.first+int(blockIdx.x))*chunk;
    int end=min(pos+rows,start+chunk);
    if(end<=start||(c.error&&*c.error)){
        if(lane<(Serial?G:rows)){
            auto& dst=p[(Serial?h+lane:lane*c.heads+h)*records+blockIdx.x];
            dst.mass=0;
        }
        return;
    }
    if constexpr(pipe)stage_local<G>(c,h,start,end,keys[0],vals[0]);
    float acc[16][4]={};
    float peak[2]={-CUDART_INF_F,-CUDART_INF_F},mass[2]={};
    int ar=Serial?rr%G:(rr<rows?rr*c.heads:0);
    int br=Serial?((rr+8)%G):(rr+8<rows?(rr+8)*c.heads:0);
    Word qa[8][4];
    #pragma unroll
    for(int i=0;i<8;i++){
        if constexpr(G==16&&!Serial)continue;
        auto a=(const Word*)(q+(ar+h)*128+16*i+2*t);
        auto b=(const Word*)(q+(br+h)*128+16*i+2*t);
        qa[i][0]=a[0];qa[i][1]=b[0];qa[i][2]=a[4];qa[i][3]=b[4];
    }
    #pragma unroll 1
    for(int base=start;base<end;base+=16){
        int bank=((base-start)/16)%stages;
        auto K=keys[bank],V=vals[bank];
        if constexpr(pipe){
            asm volatile("cp.async.wait_group 0;":::"memory");
            __syncthreads();
            if(base+16<end)stage_local<G>(c,h,base+16,end,keys[1-bank],vals[1-bank]);
        }else{
            __syncthreads();
            if constexpr(Global&&Fmt==KvFormat::Fp8){
                #pragma unroll 1
                for(int l=0;l<256;l+=(Serial?32:32*G)){
                    int u=l+threadIdx.x;
                    if(u<256){
                        int i=u/16,col=(u%16)*8;
                        int off=c.index(base+i,h/16)*128+col;
                        uint4 k={},v={};
                        if(base+i<end){
                            k=dequant<Fmt>(c.k,off/32,(col%32)/8);
                            v=dequant<Fmt>(c.v,off/32,(col%32)/8);
                        }
                        *(uint4*)&K[i][col]=k;*(uint4*)&V[i][col]=v;
                    }
                }
            }else{
                #pragma unroll
                for(int l=0;l<256;l+=(Serial?32:32*G)){
                    int u=l+threadIdx.x;
                    if(u<256){
                        int i=u/16,col=(u%16)*8;
                        int off=c.index(base+i,h/16)*128+col;
                        uint4 k={},v={};
                        if(base+i<end){
                            if constexpr(Draft){
                                int at=base+i;
                                int d=((at<pos?(at%2048)*8:(at-pos)*(c.heads/4))+h/4)*128+col;
                                k=((const uint4*)(at<pos?c.k:nk))[d/8];
                                v=((const uint4*)(at<pos?c.v:nv))[d/8];
                            }else if constexpr(Global){
                                k=dequant<Fmt>(c.k,off/32,(col%32)/8);
                                v=dequant<Fmt>(c.v,off/32,(col%32)/8);
                            }else{
                                k=((uint4*)c.k)[off/8];v=((uint4*)c.v)[off/8];
                            }
                        }
                        *(uint4*)&K[i][col]=k;*(uint4*)&V[i][col]=v;
                    }
                }
            }
            __syncthreads();
        }
        float z[2][4]={};
        #pragma unroll
        for(int i=0;i<8;++i){
            int col=16*i+2*t;
            if constexpr(G==16&&!Serial){
                // Bound register usage to 128/thread at 512 threads/CTA.
                auto a=(const volatile Word*)(q+(ar+h)*128+col);
                auto b=(const volatile Word*)(q+(br+h)*128+col);
                qa[i][0]=a[0];qa[i][1]=b[0];qa[i][2]=a[4];qa[i][3]=b[4];
            }
            #pragma unroll
            for(int j=0;j<2;++j){
                auto w=(const Word*)&K[rr+j*8][col];
                mm(z[j],qa[i][0],qa[i][1],qa[i][2],qa[i][3],w[0],w[4]);
            }
        }
        float old[2];
        #pragma unroll
        for(int m=0;m<2;++m){
            int row=Serial?0:rr+8*m;float mx=peak[m];
            #pragma unroll
            for(int j=0;j<4;++j){
                int at=base+(j/2)*8+2*t+j%2;
                auto& u=z[j/2][2*m+j%2];
                u=at<end&&(Draft||at<=pos+row)&&(Global||pos+row-at<2048)?u*0.08838834764831845f:-CUDART_INF_F;
                mx=fmaxf(mx,u);
            }
            mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,1));
            mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,2));
            bool active=mx!=-CUDART_INF_F;
            old[m]=active?expf(peak[m]-mx):0.f;
            float den=0;
            #pragma unroll
            for(int j=0;j<4;++j){
                auto& u=z[j/2][2*m+j%2];
                u=active?expf(u-mx):0.f;den+=u;
            }
            den+=__shfl_xor_sync(~0u,den,1);
            den+=__shfl_xor_sync(~0u,den,2);
            mass[m]=mass[m]*old[m]+den;peak[m]=mx;
        }
        Word hi[4],lo[4];
        #pragma unroll
        for(int j=0;j<4;++j){
            float a=z[j/2][j%2*2],b=z[j/2][j%2*2+1];
            hi[j]=pair(a,b);lo[j]=pair(a-float(B(a)),b-float(B(b)));
        }
        #pragma unroll
        for(int j=0;j<16;++j){
            Word x,y,addr=__cvta_generic_to_shared(&V[lane%16][8*j]);
            asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                :"=r"(x),"=r"(y):"r"(addr));
            #pragma unroll
            for(int i=0;i<4;++i)acc[j][i]*=old[i/2];
            mm(acc[j],hi[0],hi[1],hi[2],hi[3],x,y);
            mm(acc[j],lo[0],lo[1],lo[2],lo[3],x,y);
        }
    }
    #pragma unroll
    for(int m=0;m<2;++m){
        int row=rr+8*m;
        if(row>=(Serial?G:rows))continue;
        auto& dst=p[(Serial?h+row:row*c.heads+h)*records+blockIdx.x];
        if(!t){dst.peak=peak[m];dst.mass=mass[m];}
        #pragma unroll
        for(int j=0;j<16;++j){
            dst.y[j*8+2*t]=acc[j][m*2];dst.y[j*8+2*t+1]=acc[j][m*2+1];
        }
    }
}

// Tree-masked M<=16 flash attention. Committed prefix tiles [base, base+15]
// (base+16 <= pos) run identically to linear flash; the <=2 tail tiles
// overlapping [pos, pos+max_depth] overlay each tile-leaf's unique ancestor
// path onto keys[0]/vals[0] from shared memory so every query row runs the
// exact same single-tile m16n8k16 MMA and softmax reduction as linear flash.
template<bool Global,int G,KvFormat Fmt=KvFormat::Q4>
__global__ __launch_bounds__(G*32,1) void flash_tree(Cache c,int rows,int chunk,const B* q,Partial* p){
    __shared__ __align__(16) B keys[2][16][136],vals[2][16][136];
    __shared__ int8_t tile_leaves[16],row_owner[16],slot_src[16];
    __shared__ int num_leaves;
    int lane=threadIdx.x%32,warp=threadIdx.x/32,rr=lane/4,t=lane%4;
    int h=blockIdx.y*G+warp,pos=*c.pos;
    int records=c.stride?c.stride:gridDim.x;
    const auto* tree=c.tree;
    const int n_nodes=min(rows,tree->count);
    int max_depth=0;
    for(int u=0;u<n_nodes;++u)max_depth=max(max_depth,int(tree->depth[u]));
    int start=(Global?0:(max(0,pos-2047)/chunk)*chunk)+(c.first+int(blockIdx.x))*chunk;
    int end=min(pos+max_depth+1,start+chunk);
    if(end<=start||(c.error&&*c.error)){
        if(lane<rows){
            auto& dst=p[(lane*c.heads+h)*records+blockIdx.x];
            dst.mass=0;
        }
        return;
    }
    float acc[16][4]={};
    float peak[2]={-CUDART_INF_F,-CUDART_INF_F},mass[2]={};
    int ar=rr<rows?rr*c.heads:0;
    int br=rr+8<rows?(rr+8)*c.heads:0;
    int d_row[2]={rr<n_nodes?int(tree->depth[rr]):0,rr+8<n_nodes?int(tree->depth[rr+8]):0};
    Word qa[8][4];
    #pragma unroll
    for(int i=0;i<8;i++){
        auto a=(const Word*)(q+(ar+h)*128+16*i+2*t);
        auto b=(const Word*)(q+(br+h)*128+16*i+2*t);
        qa[i][0]=a[0];qa[i][1]=b[0];qa[i][2]=a[4];qa[i][3]=b[4];
    }
    bool shadow_loaded=false;
    #pragma unroll 1
    for(int base=start;base<end;base+=16){
        const bool has_comm=(base<pos);
        const bool has_shad=(base+16>pos);
        const bool load_shad=has_shad&&!shadow_loaded;
        __syncthreads();
        #pragma unroll 1
        for(int pass=0;pass<2;++pass){
            if(pass==0&&!has_comm)continue;
            if(pass==1&&!load_shad)continue;
            const bool from_shadow=(pass==1);
            const void* src_k=from_shadow?c.shadow_k:c.k;
            const void* src_v=from_shadow?c.shadow_v:c.v;
            const int base_idx=from_shadow?0:base;
            const int limit=from_shadow?n_nodes:pos;
            auto K=keys[pass],V=vals[pass];
            if constexpr(Global&&Fmt==KvFormat::Fp8){
                #pragma unroll 1
                for(int l=0;l<256;l+=32*G){
                    int u=l+threadIdx.x;
                    if(u<256){
                        int i=u/16,col=(u%16)*8;
                        int idx=base_idx+i;
                        uint4 k={},v={};
                        if(idx<limit){
                            int slot=from_shadow?(idx*c.kv()+h/16):c.index(idx,h/16);
                            int off=slot*128+col;
                            k=dequant<Fmt>(src_k,off/32,(col%32)/8);
                            v=dequant<Fmt>(src_v,off/32,(col%32)/8);
                        }
                        *(uint4*)&K[i][col]=k;*(uint4*)&V[i][col]=v;
                    }
                }
            }else{
                #pragma unroll
                for(int l=0;l<256;l+=32*G){
                    int u=l+threadIdx.x;
                    if(u<256){
                        int i=u/16,col=(u%16)*8;
                        int idx=base_idx+i;
                        uint4 k={},v={};
                        if(idx<limit){
                            int slot=from_shadow?(idx*c.kv()+h/16):c.index(idx,h/16);
                            int off=slot*128+col;
                            if constexpr(Global){
                                k=dequant<Fmt>(src_k,off/32,(col%32)/8);
                                v=dequant<Fmt>(src_v,off/32,(col%32)/8);
                            }else{
                                k=((const uint4*)src_k)[off/8];
                                v=((const uint4*)src_v)[off/8];
                            }
                        }
                        *(uint4*)&K[i][col]=k;*(uint4*)&V[i][col]=v;
                    }
                }
            }
        }
        if(load_shad)shadow_loaded=true;
        if(has_shad){
            if(threadIdx.x==0){
                uint32_t in_tile=0u,has_child=0u;
                for(int v=0;v<n_nodes;++v){
                    int vp=pos+int(tree->depth[v]);
                    if(vp>=base&&vp<base+16){
                        in_tile|=(1u<<v);
                        int pv=int(tree->parent[v]);
                        if(pv>=0&&((in_tile>>pv)&1u))has_child|=(1u<<pv);
                    }
                }
                int nl=0;
                uint32_t leaf_mask=in_tile&~has_child;
                for(int v=0;v<n_nodes;++v)
                    if((leaf_mask>>v)&1u)tile_leaves[nl++]=int8_t(v);
                if(nl==0)tile_leaves[nl++]=-1;
                num_leaves=nl;
                for(int r=0;r<16;++r){
                    int owner=0;
                    if(r<n_nodes){
                        uint32_t ta=tree->anc_mask[r]&in_tile;
                        if(ta){
                            int rep=31-__clz(ta);
                            for(int k=0;k<nl;++k){
                                int lv=int(tile_leaves[k]);
                                if(lv>=0&&((tree->anc_mask[lv]>>rep)&1u)){owner=k;break;}
                            }
                        }
                    }
                    row_owner[r]=int8_t(owner);
                }
            }
        }
        __syncthreads();
        const int passes=has_shad?num_leaves:1;
        const int shad_slot_begin=has_comm?(pos-base):0;
        #pragma unroll 1
        for(int lp=0;lp<passes;++lp){
            if(has_shad){
                if(threadIdx.x==0){
                    for(int s=0;s<16;++s)slot_src[s]=-1;
                    int lv=int(tile_leaves[lp]);
                    if(lv>=0){
                        uint32_t am=tree->anc_mask[lv];
                        for(int v=0;v<n_nodes;++v){
                            if((am>>v)&1u){
                                int s=pos+int(tree->depth[v])-base;
                                if(s>=shad_slot_begin&&s<16)slot_src[s]=int8_t(v);
                            }
                        }
                    }
                }
                __syncthreads();
                #pragma unroll
                for(int l=0;l<256;l+=32*G){
                    int u=l+threadIdx.x;
                    if(u<256){
                        int i=u/16,col=(u%16)*8;
                        if(i>=shad_slot_begin){
                            int src_v=int(slot_src[i]);
                            uint4 k={},v={};
                            if(src_v>=0){
                                k=*(const uint4*)&keys[1][src_v][col];
                                v=*(const uint4*)&vals[1][src_v][col];
                            }
                            *(uint4*)&keys[0][i][col]=k;
                            *(uint4*)&vals[0][i][col]=v;
                        }
                    }
                }
                __syncthreads();
            }
            const bool my_row[2]={
                !has_shad||(int(row_owner[rr])==lp),
                !has_shad||(int(row_owner[rr+8])==lp)
            };
            float z[2][4]={};
            #pragma unroll
            for(int i=0;i<8;++i){
                int col=16*i+2*t;
                #pragma unroll
                for(int j=0;j<2;++j){
                    auto w=(const Word*)&keys[0][rr+j*8][col];
                    mm(z[j],qa[i][0],qa[i][1],qa[i][2],qa[i][3],w[0],w[4]);
                }
            }
            float old[2];
            #pragma unroll
            for(int m=0;m<2;++m){
                float mx=peak[m];
                #pragma unroll
                for(int j=0;j<4;++j){
                    int at=base+(j/2)*8+2*t+j%2;
                    auto& u=z[j/2][2*m+j%2];
                    bool ok=at<end&&(at<=pos+d_row[m])&&(Global||pos+d_row[m]-at<2048);
                    u=ok?u*0.08838834764831845f:-CUDART_INF_F;
                    mx=fmaxf(mx,u);
                }
                mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,1));
                mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,2));
                bool active=mx!=-CUDART_INF_F;
                old[m]=my_row[m]?(active?expf(peak[m]-mx):0.f):1.f;
                float den=0;
                #pragma unroll
                for(int j=0;j<4;++j){
                    auto& u=z[j/2][2*m+j%2];
                    u=(my_row[m]&&active)?expf(u-mx):0.f;den+=u;
                }
                den+=__shfl_xor_sync(~0u,den,1);
                den+=__shfl_xor_sync(~0u,den,2);
                if(my_row[m]){mass[m]=mass[m]*old[m]+den;peak[m]=mx;}
            }
            Word hi[4],lo[4];
            #pragma unroll
            for(int j=0;j<4;++j){
                float a=z[j/2][j%2*2],b=z[j/2][j%2*2+1];
                hi[j]=pair(a,b);lo[j]=pair(a-float(B(a)),b-float(B(b)));
            }
            #pragma unroll
            for(int j=0;j<16;++j){
                Word x,y,addr=__cvta_generic_to_shared(&vals[0][lane%16][8*j]);
                asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                    :"=r"(x),"=r"(y):"r"(addr));
                float sv0=acc[j][0],sv1=acc[j][1],sv2=acc[j][2],sv3=acc[j][3];
                #pragma unroll
                for(int i=0;i<4;++i)acc[j][i]*=old[i/2];
                mm(acc[j],hi[0],hi[1],hi[2],hi[3],x,y);
                mm(acc[j],lo[0],lo[1],lo[2],lo[3],x,y);
                if(!my_row[0]){acc[j][0]=sv0;acc[j][1]=sv1;}
                if(!my_row[1]){acc[j][2]=sv2;acc[j][3]=sv3;}
            }
            if(lp+1<passes)__syncthreads();
        }
    }
    #pragma unroll
    for(int m=0;m<2;++m){
        int row=rr+8*m;
        if(row>=rows)continue;
        auto& dst=p[(row*c.heads+h)*records+blockIdx.x];
        if(!t){dst.peak=peak[m];dst.mass=mass[m];}
        #pragma unroll
        for(int j=0;j<16;++j){
            dst.y[j*8+2*t]=acc[j][m*2];dst.y[j*8+2*t+1]=acc[j][m*2+1];
        }
    }
}

}
