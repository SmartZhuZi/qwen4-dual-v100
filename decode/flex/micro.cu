#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <string>
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/dequant_bf16.hpp"
extern void pair_q8(const void*,const void*,uint16_t*,int,int,void*);
extern void pair_glu(const float*,uint16_t*,int,void*);
struct HotPatch { int count=0; int dst[9]{},ids[9]{}; };
extern void hot_copy(const void*,void*,int32_t*,HotPatch,cudaStream_t);
#define CK(x) do{auto status=(x);if(status!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(status));exit(2);}}while(0)
__global__ void weight(uint16_t* p,int salt){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 unsigned r=(i+salt)*2654435761u;
 p[i*17]=__half_as_ushort(__float2half_rn((int(r%2001)-1000)*0.0000021f));
 for(int k=1;k<=16;k++){r^=r<<13;r^=r>>17;r^=r<<5;p[i*17+k]=uint16_t(r);}
}
__global__ void activation(uint16_t* p){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 p[i]=__half_as_ushort(__float2half_rn((int((i*613u+7)%521)-260)*.00351f));
}
__global__ void mismatch(const unsigned* p,const unsigned* ref,size_t n,unsigned* errors){
 size_t i=size_t(blockIdx.x)*256+threadIdx.x;
 if(i<n && p[i]!=ref[i])atomicAdd(errors,1u);
}
int main(int argc,char** argv){
 const int d=atoi(argv[1]);
 CK(cudaSetDevice(d));
 cudaStream_t stream;CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
 strata::prefill::Gemm gm;std::string err;
 if(!gm.init(stream,32ll<<20,err)){fprintf(stderr,"%s\n",err.c_str());return 2;}
 uint16_t *a,*b,*x,*ref,*out;float* y;unsigned* bad;
 CK(cudaMalloc(&a,8192*2176));CK(cudaMalloc(&b,4096*2176));
 CK(cudaMalloc(&ref,64<<20));CK(cudaMalloc(&out,64<<20));CK(cudaMalloc(&x,16<<20));
 CK(cudaMalloc(&y,32<<20));CK(cudaMalloc(&bad,4));
 weight<<<2048,256,0,stream>>>(a,753);weight<<<1024,256,0,stream>>>(b,481);
 activation<<<32768,256,0,stream>>>(x);
 cudaEvent_t s,e;CK(cudaEventCreate(&s));CK(cudaEventCreate(&e));
 auto diff=[&](size_t n){
   CK(cudaMemsetAsync(bad,0,4,stream));
   mismatch<<<(n+255)/256,256,0,stream>>>((const unsigned*)out,(const unsigned*)ref,n,bad);
   CK(cudaStreamSynchronize(stream));unsigned k;CK(cudaMemcpy(&k,bad,4,cudaMemcpyDeviceToHost));return k;
 };
 int* ids;CK(cudaMalloc(&ids,1024*4));
 HotPatch patch;
 for(int i=0;i<9;i++){patch.ids[i]=8191-i*283;patch.dst[i]=1023-i*2;patch.count++;}
 hot_copy(a,out,ids,patch,stream);CK(cudaStreamSynchronize(stream));
 for(int i=0;i<9;i++){
  int id;CK(cudaMemcpy(&id,ids+patch.dst[i],4,cudaMemcpyDeviceToHost));if(id!=patch.ids[i])return 5;
  char first[2176],second[2176];
  CK(cudaMemcpy(first,a+id*1088,2176,cudaMemcpyDeviceToHost));CK(cudaMemcpy(second,out+patch.dst[i]*1088,2176,cudaMemcpyDeviceToHost));
  if(memcmp(first,second,2176))return 6;
 }
 for(int m:{512,8192}){
  int n=m==512?512:4096;
  auto run=[&](int mode,uint16_t* w){
    if(!mode){
     strata::kernels::dequant_f16(8,a,0,m,2048,w,stream);
     strata::kernels::dequant_f16(8,b,0,n,2048,w+m*2048,stream);
    }else pair_q8(a,b,w,m,n,stream);
  };
  run(0,ref);run(1,out);
  unsigned k=diff((m+n)*1024);
  if(k)return 7;
  double us[2]={};
  for(int i=0;i<8;i++)for(int j=0;j<2;j++){
   int mode=(i+j)%2;CK(cudaEventRecord(s,stream));for(int it=0;it<32;it++)run(mode,out);
   CK(cudaEventRecord(e,stream));CK(cudaEventSynchronize(e));float ms;CK(cudaEventElapsedTime(&ms,s,e));
   if(i>=2)us[mode]+=ms*1000./(6*32);
  }
  printf("%d,dequant,%d,%d,%d,%u,%.3f,%.3f\n",d,m,n,(m+n)*2048,k,us[0],us[1]);
 }
 for(int t:{2,16,64,128,256,258,384,512,768,1024,1536,2048,3072,4096}){
  pair_q8(a,b,gm.scratch(),512,512,stream);
  auto apply=[&](int mode,uint16_t* dst){
    if(mode){
     gm.f16(x,gm.scratch(),y,t,1024,2048);
     pair_glu(y,dst,t,stream);
    }else{
     gm.f16(x,gm.scratch(),y,t,512,2048);
     gm.f16(x,gm.scratch()+512*2048,y+t*512,t,512,2048);
     strata::prefill::swiglu_pair(y,y+t*512,dst,t,stream);
    }
  };
  apply(0,ref);apply(1,out);
  unsigned k=diff(t*256);
  double us[2]={};
  for(int i=0;i<8;i++)for(int j=0;j<2;j++){
   int mode=(i+j)%2;CK(cudaEventRecord(s,stream));for(int it=0;it<16;it++)apply(mode,out);
   CK(cudaEventRecord(e,stream));CK(cudaEventSynchronize(e));float ms;CK(cudaEventElapsedTime(&ms,s,e));
   if(i>=2)us[mode]+=ms*1000./(6*16);
  }
  printf("%d,gate_up,512,%d,%d,%u,%.3f,%.3f\n",d,t,t*512,k,us[0],us[1]);fflush(stdout);
 }
}
