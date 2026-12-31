// Run out of process before any peer mapping is established in the caller.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
constexpr int count=1536;
__global__ void post(volatile unsigned* p,unsigned salt){
    for(int i=threadIdx.x;i<count;i+=blockDim.x)p[i]=i^salt;
    __threadfence_system();
}
#define REQUIRE(x) do{if((x)!=cudaSuccess)return 2;}while(0)
int main(int argc,char** argv){
    if(argc==2 && (!std::strcmp(argv[1],"--help") || !std::strcmp(argv[1],"-h"))){
        std::printf("Usage: %s GPU0 GPU1 [GPU2 [GPU3]]\nTest peer transfers between 2 to 4 CUDA devices.\n",argv[0]);
        return 0;
    }
    if(argc<3 || argc>5)return 1;
    const int n=argc-1;
    unsigned *d[4]={}, h[count];
    int gpu[4]={};
    for(int r=0;r<n;r++){
        gpu[r]=std::atoi(argv[r+1]);
        REQUIRE(cudaSetDevice(gpu[r]));REQUIRE(cudaMalloc(d+r,sizeof(h)));
    }
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(i!=j){
        REQUIRE(cudaSetDevice(gpu[i]));
        REQUIRE(cudaDeviceEnablePeerAccess(gpu[j],0));
        for(int mode=0;mode<2;mode++){
            unsigned salt=0x701500u+i*32+j*2+mode;
            REQUIRE(cudaSetDevice(gpu[i]));
            if(mode==0){
                for(int k=0;k<count;k++)h[k]=k^salt;
                REQUIRE(cudaMemcpy(d[i],h,sizeof(h),cudaMemcpyHostToDevice));
                REQUIRE(cudaMemcpyPeer(d[j],gpu[j],d[i],gpu[i],sizeof(h)));
            }else{
                post<<<1,256>>>(d[j],salt);
                REQUIRE(cudaDeviceSynchronize());
            }
            REQUIRE(cudaSetDevice(gpu[j]));
            REQUIRE(cudaMemcpy(h,d[j],sizeof(h),cudaMemcpyDeviceToHost));
            for(int k=0;k<count;k++)if(h[k]!=(k^salt))return 3;
        }
        std::fprintf(stderr,"[probe] %d->%d 6144B memcpy+posted OK\n",gpu[i],gpu[j]);
    }
    return 0;
}
