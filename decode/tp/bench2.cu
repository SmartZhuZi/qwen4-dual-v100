#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include "strata/kernels/native_mmvq.hpp"
void tp_prepare(void*,int);
void tp_end(void*);
void tp_dispose(void*);
void tp_mmvq(int,const void*,const void*,float*,int,int,int,void*);
#define CK(x) do{cudaError_t e_=(x);if(e_!=cudaSuccess){fprintf(stderr,"%d %s %s\n",__LINE__,#x,cudaGetErrorString(e_));exit(1);}}while(0)
__global__ void fill(unsigned char* dst,int n,int size,int seed) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 auto p=dst+size_t(i)*size;
 unsigned v=(i+seed)*2654435761u;
 *reinterpret_cast<half*>(p)=__float2half((int(v%4001)-2000)*0.00000231f);
 for(int j=2;j<size;j++){v^=v<<13;v^=v>>17;v^=v<<5;p[j]=v;}
}
void test(int dev,int m,bool quick) {
 CK(cudaSetDevice(dev));
 cudaStream_t s;CK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
 unsigned char *w,*x; float *y;
 CK(cudaMalloc(&w,size_t(m)*2176));CK(cudaMalloc(&x,8*2304));CK(cudaMalloc(&y,8*m*4));
 fill<<<(m*64+255)/256,256,0,s>>>(w,m*64,34,141);
 CK(cudaStreamSynchronize(s));
 cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));
 for(int c=2;c<=8;c++){
   if(quick && c!=3 && c!=6)continue;
   cudaGraphExec_t exec[2];
   for(int mode=0;mode<2;mode++){
    if(mode)tp_prepare(w,m==106299?-c:c);
    CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    if(mode)tp_mmvq(8,w,x,y,2048,m,c,s);
    else strata::kernels::native_mmvq(8,w,x,y,2048,m,c,s);
    cudaGraph_t g=nullptr;CK(cudaStreamEndCapture(s,&g));
    if(mode)tp_end(w);
    size_t nodes=0;CK(cudaGraphGetNodes(g,nullptr,&nodes));
    if(mode && nodes<(m==4096?3:4)){fprintf(stderr,"split missing %zu\n",nodes);exit(3);}
    CK(cudaGraphInstantiateWithFlags(&exec[mode],g,cudaGraphInstantiateFlagUseNodePriority));
    CK(cudaGraphDestroy(g));
   }
   std::vector<float>ref(m*c),out(m*c);
   for(int trial=0;trial<3;trial++){
    fill<<<2,256,0,s>>>(x,c*64,36,188+c+13*trial);
    for(int i=0;i<2;i++){
     CK(cudaMemsetAsync(y,255-i,c*m*4,s));
     CK(cudaGraphLaunch(exec[i],s));CK(cudaStreamSynchronize(s));
     CK(cudaMemcpy(out.data(),y,c*m*4,cudaMemcpyDeviceToHost));
     if(!i)ref=out;
     else if(memcmp(ref.data(),out.data(),c*m*4)){fprintf(stderr,"different device=%d m=%d c=%d\n",dev,m,c);exit(2);}
    }
    for(float v:ref)if(!std::isfinite(v))exit(4);
   }
   int rep=quick?3:m>100000?24:160;
   std::vector<double>stats[2];
   for(int j=0;j<(quick?2:8);j++)for(int l=0;l<2;l++){
    int mode=(l+j)%2;
    CK(cudaEventRecord(a,s));
    for(int t=0;t<rep;t++)CK(cudaGraphLaunch(exec[mode],s));
    CK(cudaEventRecord(b,s));CK(cudaEventSynchronize(b));
    float ms;CK(cudaEventElapsedTime(&ms,a,b));
    if(j>0)stats[mode].push_back(ms*1000/rep);
   }
   for(auto &t:stats)std::sort(t.begin(),t.end());
   size_t k=stats[0].size()/2;
   printf("%d,%d,%d,%d,%.4f,%.4f,%.4f\n",dev,m,c,3*c*m,stats[0][k],stats[1][k],stats[0][k]/stats[1][k]);fflush(stdout);
   for(auto g:exec)CK(cudaGraphExecDestroy(g));
 }
 tp_dispose(w);CK(cudaFree(y));CK(cudaFree(x));CK(cudaFree(w));CK(cudaStreamDestroy(s));CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));
}
int main(int argc,char**argv){
 setenv("STRATA_Q8_FIXED","2",1);setenv("STRATA_TSUM","1",1);setenv("STRATA_Q80_ROWS1","1",1);
 bool q=argc>1;
 puts("owner,rows,cols,checked,local_us,parallel_us,ratio");
 setenv("STRATA_TP_ROWS","8",1);test(0,4096,q);test(1,4096,q);
 setenv("STRATA_TP_ROWS","16",1);test(1,106299,q);
 setenv("STRATA_TP_ROWS","2",1);test(1,248320,q);
}
