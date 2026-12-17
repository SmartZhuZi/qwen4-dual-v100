#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
__global__ void swap_pages(int4* __restrict__ a,int4* __restrict__ b){
 // Each lane owns one pair of disjoint locations. Load both before
 // either is overwritten. Only odd segments participate.
 size_t i=(size_t(2*blockIdx.y+1)<<22)+blockIdx.x*blockDim.x+threadIdx.x;
 int4 x=a[i],y=b[i];a[i]=y;b[i]=x;
}
void ep_swap_pages(unsigned char* a,unsigned char* b,int n){
 swap_pages<<<dim3(16384,n),256>>>((int4*)a,(int4*)b);
 auto rc=cudaPeekAtLastError();
 if(rc!=cudaSuccess){fprintf(stderr,"swap: %s\n",cudaGetErrorString(rc));abort();}
}
