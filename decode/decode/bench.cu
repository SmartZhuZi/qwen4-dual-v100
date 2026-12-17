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
int main(int argc,char**argv){
 if(argc!=5)return 1;
 setenv("STRATA_SM70_TABLE","1",1);setenv("STRATA_TSUM","1",1);
 FILE*f=fopen(argv[1],"rb");if(!f)return 1;
 constexpr int G=64,D=2048,H=512;
 auto L=native_expert_layout(13,14,D,H);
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
 puts("window,pattern,groups,mode,rep,us");
 for(int n:{1,2,3,4,5,6,7,8})for(int pat=0;pat<3;pat++){
  int cap=8*n;
  std::vector<int> sp{0},tokens,ix;
  for(int j=0;j<cap;){
   int c=std::min({cap-j,n,pat==0?1:pat==1?1+int(rng()%3):n});
   for(int z=0;z<c;z++){tokens.push_back((j+z)%n);ix.push_back(j+z);}
   j+=c;sp.push_back(j);
  }
  std::shuffle(ix.begin(),ix.end(),rng);
  int ng=sp.size()-1;
  CK(cudaMemcpy(groups,&ng,4,cudaMemcpyHostToDevice));CK(cudaMemcpy(start,sp.data(),(ng+1)*4,cudaMemcpyHostToDevice));
  CK(cudaMemcpy(tok,tokens.data(),cap*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(dst,ix.data(),cap*4,cudaMemcpyHostToDevice));
  size_t hb=cap*H/32*36,ob=cap*D*4;
  auto run=[&](int mode){dispatch(mode,L,P,start,groups,dst,tok,cap,cap,X,scratch,y,nullptr,0);};
  std::vector<unsigned char>ref(hb+ob),got(hb+ob);
  int modes[]={0,11,12,13,14,21,22,23,24,1,2};
  for(int mode:modes){
   CK(cudaMemset(scratch,mode?0xff:0,G*H*32));CK(cudaMemset(y,mode?0xff:0,ob));
   run(mode);auto& z=mode?got:ref;
   CK(cudaMemcpy(z.data(),(char*)scratch+3*cap*H*4,hb,cudaMemcpyDeviceToHost));CK(cudaMemcpy(z.data()+hb,y,ob,cudaMemcpyDeviceToHost));
   int nz=0;for(size_t k=hb;k<z.size();k+=4){float v;memcpy(&v,&z[k],4);if(!std::isfinite(v))return 7;nz+=v!=0;}if(!nz)return 8;
   if(ref!=z){fprintf(stderr,"Mismatch mode=%d n=%d pat=%d byte=%zu\n",mode,n,pat,size_t(std::mismatch(ref.begin(),ref.end(),z.begin()).first-ref.begin()));return 9;}
  }
  for(int rep=0;rep<12;rep++)for(int i=0;i<11;i++){
   int mode=modes[(rep+i)%11];
   CK(cudaEventRecord(t0));for(int j=0;j<10;j++)run(mode);
   CK(cudaEventRecord(t1));CK(cudaEventSynchronize(t1));float dt;CK(cudaEventElapsedTime(&dt,t0,t1));
   if(rep)printf("%d,%d,%d,%d,%d,%.3f\n",n,pat,ng,mode,rep,dt*100);
  }
  fflush(stdout);
 }
}
