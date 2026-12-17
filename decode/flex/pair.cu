#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
static void ck_p(){auto e=cudaPeekAtLastError();if(e){fprintf(stderr,"pair kernel: %s\n",cudaGetErrorString(e));abort();}}
// Each warp handles 8 quant blocks. Coalesce eight FP16 values per lane.
__global__ void restore_pair(const uint16_t* a,const uint16_t* b,uint4* dst,int cut){
    int i=int(blockIdx.x)*256+int(threadIdx.x);
    const uint16_t* p=(i<cut?a:b)+((i<cut?i:i-cut)>>2)*17;
    const float scale=__half2float(__ushort_as_half(p[0]));
    uint4 t;
    #pragma unroll
    for(int j=0;j<4;j++){
        unsigned v=p[1+(i&3)*4+j];
        unsigned lo=__half_as_ushort(__float2half_rn(float(int8_t(v&255))*scale));
        unsigned hi=__half_as_ushort(__float2half_rn(float(int8_t(v>>8))*scale));
        if(j==0)t.x=lo|(hi<<16);if(j==1)t.y=lo|(hi<<16);
        if(j==2)t.z=lo|(hi<<16);if(j==3)t.w=lo|(hi<<16);
    }
    dst[i]=t;
}
void pair_q8(const void* a,const void* b,uint16_t* out,int m,int n,void* stream){
    restore_pair<<<m+n,256,0,(cudaStream_t)stream>>>((const uint16_t*)a,(const uint16_t*)b,(uint4*)out,m*256);ck_p();
}
__global__ void gated_pair(const float4* in,uint2* dst){
    int i=blockIdx.x*256+threadIdx.x;
    int j=(i/128)*256+i%128;
    const float4 g=in[j],u=in[j+128];
    float a[4]={g.x,g.y,g.z,g.w},b[4]={u.x,u.y,u.z,u.w};
    unsigned short h[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        float f=a[k]/(1.0f+__expf(-a[k]))*b[k];
        h[k]=__half_as_ushort(__float2half_rn(isnan(f)?f:fminf(fmaxf(f,-65504.0f),65504.0f)));
    }
    dst[i]=make_uint2(unsigned(h[0])|(unsigned(h[1])<<16),unsigned(h[2])|(unsigned(h[3])<<16));
}
void pair_glu(const float* x,uint16_t* out,int t,void* stream){
    if(t&1){fprintf(stderr,"pair_glu requires even token count\n");abort();}
    gated_pair<<<t/2,256,0,(cudaStream_t)stream>>>((const float4*)x,(uint2*)out);ck_p();
}
struct HotPatch { int count=0; int dst[9]{},ids[9]{}; };
__global__ void update_hot(const uint4* full,uint4* vocab,int* idx,HotPatch h){
    int i=blockIdx.x,t=threadIdx.x;
    if(t<136)vocab[h.dst[i]*136+t]=full[h.ids[i]*136+t];
    if(!t)idx[h.dst[i]]=h.ids[i];
}
void hot_copy(const void* a,void* b,int32_t* id,HotPatch h,cudaStream_t s){
    update_hot<<<h.count,160,0,s>>>((const uint4*)a,(uint4*)b,id,h);ck_p();
}
