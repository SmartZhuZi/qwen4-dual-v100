#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cstring>
#include <cmath>
#include <algorithm>
#include "strata/kernels/iq_kernels.hpp"
using namespace strata::kernels;
#define CK(c) do{auto rc=(c);if(rc!=cudaSuccess){fprintf(stderr,"%s: %s\n",#c,cudaGetErrorString(rc));exit(1);}}while(0)
void dispatch(int,const NativeExpertLayout&,const unsigned long long*,const int*,const int*,const int*,const int*,int64_t,int64_t,const void*,void*,float*,void*,int64_t);
template<class T>T* upload(const std::vector<T>& a){
 T* p; CK(cudaMalloc(&p,a.size()*sizeof(T)));CK(cudaMemcpy(p,a.data(),a.size()*sizeof(T),cudaMemcpyHostToDevice));return p;
}
#include <cuda.h>
void ep_prepare(void*,int,const void*);
void ep_dispose(void*);
void ep_end();
#define DR(x) do{auto code=(x);if(code!=CUDA_SUCCESS){fprintf(stderr,"driver line %d code %d\n",__LINE__,(int)code);exit(6);}}while(0)
int main(int argc,char**argv){
 if(argc!=7)return 1;
 const int owner=atoi(argv[5]),type=atoi(argv[6]);
 CK(cudaSetDevice(1-owner));CK(cudaFree(nullptr));CK(cudaSetDevice(owner));CK(cudaFree(nullptr));
 setenv("STRATA_RD32_DECODE","11",1);
 setenv("STRATA_EP","2",1);
 setenv("STRATA_SM70_TABLE","1",1);setenv("STRATA_TSUM","1",1);
 FILE*f=fopen(argv[1],"rb");if(!f)return 1;
 constexpr int G=64,D=2048,H=512;
 auto L=native_expert_layout(type,14,D,H);
 size_t free,total;CK(cudaMemGetInfo(&free,&total));if(free<(330ull<<20))return 3;
 std::vector<unsigned char>w(G*L.bytes);
 for(int g=0;g<G;g++){
  size_t dest=g*L.bytes;
  for(int j=2;j<=4;j++){
   size_t n=j==4?D*L.d_row:L.up_off;
   if(fseek(f,atol(argv[j])+g*n,SEEK_SET)||fread(w.data()+dest,1,n,f)!=n)return 2;
   dest+=n;
  }
 }
 fclose(f);
 auto W=upload(w);std::vector<unsigned long long> ptr(G);
 for(int i=0;i<G;i++)ptr[i]=(unsigned long long)(W+L.bytes*i);
 auto P=upload(ptr);auto groups=upload(std::vector<int>{G});
 auto start=upload(std::vector<int>(G+1));auto tok=upload(std::vector<int>(G));auto dst=upload(std::vector<int>(G));
 std::mt19937 rng(39);
 std::vector<unsigned char>x(8*64*36);
 for(int b=0;b<8*64;b++){
  int sum=0;for(int j=0;j<32;j++){int v=b%43==0?0:int(rng()%255)-127;sum+=v;x[b*36+4+j]=v;}
  float d=b%43==0?0.f:(1+rng()%100)*0.0003f;
  half2 h=__floats2half2_rn(d,d*sum);memcpy(&x[b*36],&h,4);
 }
 auto X=upload(x);
 void* scratch;float*y;CK(cudaMalloc(&scratch,G*H*32));CK(cudaMalloc(&y,G*D*4));
 cudaEvent_t t0,t1;CK(cudaEventCreate(&t0));CK(cudaEventCreate(&t1));
 constexpr size_t seg=64ull<<20;
 CUdeviceptr va;CUmemGenericAllocationHandle handles[8];
 DR(cuMemAddressReserve(&va,8*seg,0,0,0));
 CUmemAccessDesc ad[2]{};
 for(int i=0;i<2;i++){
  ad[i].location.type=CU_MEM_LOCATION_TYPE_DEVICE;ad[i].location.id=i;ad[i].flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
 }
 for(int i=0;i<8;i++){
  CUmemAllocationProp prop{};
  prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;prop.location.id=owner^(i%2);
  DR(cuMemCreate(&handles[i],seg,&prop,0));DR(cuMemMap(va+i*seg,seg,0,handles[i],0));
  DR(cuMemSetAccess(va+i*seg,seg,ad,2));
 }
 std::vector<unsigned long long> choices[2];
 for(int d=0;d<2;d++)for(int i=0;i<64;i++){
  auto p=(unsigned long long)(va+seg*(2*(i/16)+d)+(i%16)*L.bytes);
  choices[d].push_back(p);
  CK(cudaMemcpy((void*)p,W+i*L.bytes,L.bytes,cudaMemcpyDeviceToDevice));
 }
 auto p2=upload(ptr);cudaStream_t cs;CK(cudaStreamCreateWithFlags(&cs,cudaStreamNonBlocking));
 for(int n=1;n<=8;n++){
  int cap=n*8;
  cudaGraphExec_t exec[2]{};
  for(int k=0;k<2;k++){
   if(k)ep_prepare(W,n,(void*)va);
   CK(cudaStreamBeginCapture(cs,cudaStreamCaptureModeThreadLocal));
   native_expert_grouped(L,k?p2:P,start,groups,dst,tok,cap,cap,X,scratch,y,cs,0);
   cudaGraph_t graph;CK(cudaStreamEndCapture(cs,&graph));if(k)ep_end();
   size_t cnt=0;CK(cudaGraphGetNodes(graph,nullptr,&cnt));if(k&&cnt<5){fprintf(stderr,"missing ep graph nodes %zu\n",cnt);return 12;}
   CK(cudaGraphInstantiateWithFlags(&exec[k],graph,cudaGraphInstantiateFlagUseNodePriority));CK(cudaGraphDestroy(graph));
  }
  for(int pat=0;pat<5;pat++){
   std::vector<int> sp{0},ix,tx;
   for(int i=0;i<cap;){
    int c=std::min({cap-i,n,pat==1?1+int(rng()%3):pat==2?n:1});
    for(int j=0;j<c;j++){tx.push_back((i+j)%n);ix.push_back(i+j);}i+=c;sp.push_back(i);
   }
   int ng=sp.size()-1;
   std::shuffle(ix.begin(),ix.end(),rng);
   std::vector<unsigned long long> remote(ng);int moved=0;
   for(int i=0;i<ng;i++){
    int d=pat==3?0:pat==4?1:pat==1?(i%4==0):i%2;
    remote[i]=choices[d][i];if(d)moved+=sp[i+1]-sp[i];
   }
   CK(cudaMemcpy(p2,remote.data(),ng*8,cudaMemcpyHostToDevice));
   CK(cudaMemcpy(groups,&ng,4,cudaMemcpyHostToDevice));CK(cudaMemcpy(start,sp.data(),(ng+1)*4,cudaMemcpyHostToDevice));
   CK(cudaMemcpy(tok,tx.data(),cap*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(dst,ix.data(),cap*4,cudaMemcpyHostToDevice));
   std::vector<float> ref(cap*D),out(cap*D);
   for(int i=0;i<2;i++){
    CK(cudaMemsetAsync(y,255-i,cap*D*4,cs));CK(cudaGraphLaunch(exec[i],cs));CK(cudaStreamSynchronize(cs));
    CK(cudaMemcpy(out.data(),y,cap*D*4,cudaMemcpyDeviceToHost));if(!i)ref=out;
    else if(memcmp(out.data(),ref.data(),cap*D*4)){fprintf(stderr,"mismatch owner=%d ty=%d n=%d pat=%d\n",owner,type,n,pat);return 9;}
    for(float v:out)if(!std::isfinite(v))return 7;
   }
   std::vector<double> t[2];
   for(int rep=0;rep<6;rep++)for(int j=0;j<2;j++){
    int k=(rep+j)%2;CK(cudaEventRecord(t0,cs));for(int it=0;it<18;it++)CK(cudaGraphLaunch(exec[k],cs));
    CK(cudaEventRecord(t1,cs));CK(cudaEventSynchronize(t1));float ms;CK(cudaEventElapsedTime(&ms,t0,t1));
    if(rep)t[k].push_back(ms*1000./18);
   }
   for(auto& v:t)std::sort(v.begin(),v.end());
   printf("%d,%d,%d,%d,%d,%d,%d,%.4f,%.4f\n",owner,type,n,pat,ng,moved,cap*D,t[0][2],t[1][2]);fflush(stdout);
  }
  for(auto e:exec)CK(cudaGraphExecDestroy(e));
 }
 ep_dispose(W);
 for(int i=0;i<8;i++){DR(cuMemUnmap(va+i*seg,seg));DR(cuMemRelease(handles[i]));}
 DR(cuMemAddressFree(va,8*seg));
}
