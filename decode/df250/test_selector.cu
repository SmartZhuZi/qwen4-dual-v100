#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <random>
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/pdl.hpp"
namespace strata::kernels {
namespace {
#include "lookahead.cuh"
}
}
#define OK(op) do{auto rc=(op);if(rc!=cudaSuccess){fprintf(stderr,"%s @%d\n",cudaGetErrorString(rc),__LINE__);return 1;}}while(0)
int main(){
 using namespace strata::kernels;
 std::mt19937 rng(36828);
 std::uniform_real_distribution<float> dist(-6,6);
 float *scores,*p;int *tokens,*out;
 OK(cudaMallocManaged(&scores,97*16*sizeof(float)));
 OK(cudaMallocManaged(&p,7*sizeof(float)));
 OK(cudaMallocManaged(&tokens,7*16*sizeof(int)));
 OK(cudaMallocManaged(&out,7*sizeof(int)));
 for(int i=0;i<7*16;i++)tokens[i]=1000+i;
 int cases=0,checked=0,changed=0;double maxerr=0;
 for(int rows=2;rows<=7;rows++)for(float gamma:{0.f,.80f,1.f})for(int trial=0;trial<48;trial++){
  double value[8][16]{},prob[97][16]{};
  int best[97]{},greedy[97]{};
  for(int k=0;k<97*16;k++)scores[k]=trial==0?0:dist(rng);
  for(int i=rows-1;i>=0;i--)for(int pre=0;pre<(i?16:1);pre++){
   int b=i?1+16*(i-1)+pre:0;
   double z=0;
   for(int j=0;j<16;j++){z+=std::exp(double(scores[16*b+j]));if(scores[16*b+j]>scores[16*b+greedy[b]])greedy[b]=j;}
   for(int j=0;j<16;j++){
    double q=std::exp(double(scores[16*b+j]))/z;
    prob[b][j]=q;
    double u=q*(1+gamma*value[i+1][j]);
    if(u>value[i][pre]){best[b]=j;value[i][pre]=u;}
   }
  }
  df2_prefix_value<<<1,32>>>(scores,tokens,rows,out,p,gamma);
  OK(cudaDeviceSynchronize());
  int b=0;
  for(int i=0;i<rows;i++){
   int j=out[i]-1000-16*i;
   if(j!=best[b] || !std::isfinite(p[i]) || std::abs(p[i]-prob[b][j])>2e-6){
    fprintf(stderr,"FAIL length=%d gamma=%g trial=%d depth=%d got=%d want=%d\n",rows,gamma,trial,i,j,best[b]);return 2;
   }
   maxerr=std::max(maxerr,std::abs(p[i]-prob[b][j]));
   changed+=j!=greedy[b];checked++;b=1+16*i+j;
  }
  cases++;
 }
 printf("cases,positions,non_greedy,max_probability_error\n%d,%d,%d,%.9g\n",cases,checked,changed,maxerr);
 return 0;
}
