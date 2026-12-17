#include <cuda_runtime.h>
#include "strata/core/expert_cache.hpp"
#include <cstdio>
#include <string>
#include <vector>
extern void ep_change_placement(bool);
#define CK(x) do{auto rc=(x);if(rc!=cudaSuccess){fprintf(stderr,"pagecheck %d %s\n",__LINE__,cudaGetErrorString(rc));exit(1);}}while(0)
__global__ void words(uint32_t* data,size_t n,int d,bool write,unsigned* bad){
 for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){
  uint32_t v=uint32_t(i)*2654435761u+uint32_t(d)*0xd0a9e331u;
  if(write)data[i]=v;
  else if(data[i]!=v){atomicExch(bad,1u);break;}
 }
}
int main(){
 using namespace strata::core;
 setenv("STRATA_EP","1",1);setenv("STRATA_EP_LOCAL_READ","1",1);setenv("STRATA_EP_SEGMENTS","128",1);
 ExpertCache cache[2];unsigned* bad[2];std::string err;
 for(int i=0;i<2;i++){
  CK(cudaSetDevice(i));CK(cudaFree(nullptr));
  CK(cudaMalloc(&bad[i],4));CK(cudaMemset(bad[i],0,4));
 }
 for(int i=0;i<2;i++){
  CK(cudaSetDevice(i));
  // Use sized arenas just above 10 GiB. First pattern is already present on pairing.
  std::vector<int64_t> sizes(5120,(2<<20)+4096);
  if(!cache[i].open_sized(sizes,40,256,err)){fprintf(stderr,"%s\n",err.c_str());return 2;}
  words<<<8192,256>>>((uint32_t*)cache[i].device_slot(0),cache[i].bytes()/4,i,true,bad[i]);
  CK(cudaDeviceSynchronize());
 }
 for(int t=0;t<5;t++){
  if(t)ep_change_placement(t%2==0);
  for(int i=0;i<2;i++){
   CK(cudaSetDevice(i));
   words<<<8192,256>>>((uint32_t*)cache[i].device_slot(0),cache[i].bytes()/4,i,false,bad[i]);
   CK(cudaDeviceSynchronize());
   unsigned flag=0;CK(cudaMemcpy(&flag,bad[i],4,cudaMemcpyDeviceToHost));
   if(flag){fprintf(stderr,"page mismatch device %d step %d\n",i,t);return 3;}
   printf("%d,%d,%lld,0\n",t,i,(long long)cache[i].bytes());
  }
 }
 for(int i=0;i<2;i++){CK(cudaSetDevice(i));cache[i].close();CK(cudaFree(bad[i]));}
 return 0;
}
