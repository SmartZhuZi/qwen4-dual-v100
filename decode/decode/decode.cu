// Decode-only RD32 adaptation. Strata's exact lane dot and reduction order,
// not the 8-row prompt HMMA arithmetic. No second copy of the weights.
#include "prefix.cuh"
template<int TY,int NR,int N>
__device__ __forceinline__ void dots(const uint8_t* W, int stride, const block_q8_1* X, int ld, int blocks, float (&sum)[N][NR]){
    int lane=threadIdx.x&31;
    using F=Fmt<TY>;
    #pragma unroll
    for(int j=0;j<N;j++)for(int r=0;r<NR;r++)sum[j][r]=0;
    #pragma unroll 2
    for(int k=lane;k<blocks*F::ipb;k+=32){
        int sb=k/F::ipb,iq=F::step*(k%F::ipb);
        #pragma unroll
        for(int r=0;r<NR;r++){
            auto w=Split<TY>::load(W+r*stride,sb,iq);
            #pragma unroll
            for(int j=0;j<N;j++)
                sum[j][r]+=Split<TY>::apply(w,X+j*ld+sb*8,iq);
        }
    }
    #pragma unroll
    for(int j=0;j<N;j++)for(int r=0;r<NR;r++)sum[j][r]=warp_sum(sum[j][r]);
}
template<int NT,bool REG>
__global__ void __launch_bounds__(NT) gu32(const unsigned long long* ptr,const int* start,const int* ng,const int* tok,const block_q8_1* X,block_q8_1* H){
    int g=blockIdx.y;if(g>=*ng)return;
    int first=start[g],end=start[g+1];if(first>=end)return;
    const uint8_t* w=(const uint8_t*)ptr[g]+blockIdx.x*32*1408;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    __shared__ float pair[4][64];
    __shared__ int storage[4*64*9];
    for(int i=first;i<end;i+=4){
        const int n=min(4,end-i);
        if(i>first)__syncthreads();
        const block_q8_1* x=(const block_q8_1*)storage;
        if(REG && n==1) x=X+tok[i]*64;
        else {
            for(int p=threadIdx.x;p<n*576;p+=NT)
                storage[p]=((const int*)(X+tok[i+p/576]*64))[p%576];
            __syncthreads();
        }
        auto work=[&](auto size){
            constexpr int count=decltype(size)::value;
            #pragma unroll 1
            for(int r=warp;r<32;r+=NT/32){
                float dots2[count][2];
                dots<13,2,count>(w+r*1408,720896,x,64,8,dots2);
                if(!lane){
                    #pragma unroll
                    for(int j=0;j<count;j++){
                        pair[j][r]=dots2[j][0];pair[j][r+32]=dots2[j][1];
                    }
                }
            }
        };
        switch(n){case 1:work(std::integral_constant<int,1>{});break;
            case 2:work(std::integral_constant<int,2>{});break;
            case 3:work(std::integral_constant<int,3>{});break;
            default:work(std::integral_constant<int,4>{});}
        __syncthreads();
        if(warp<n){
            float v=pair[warp][lane];
            float xi=__fmul_rn(v/(1.0f+__expf(-v)),pair[warp][lane+32]);
            float amax=fabsf(xi),sum=xi;
            #pragma unroll
            for(int o=16;o>0;o>>=1){
                amax=fmaxf(amax,__shfl_xor_sync(0xffffffffu,amax,o));
                sum+=__shfl_xor_sync(0xffffffffu,sum,o);
            }
            float d=q8_1_finite(amax/127.0f);
            auto y=H+(i+warp)*16+blockIdx.x;
            y->qs[lane]=q8_1_quant(xi,d,amax);if(!lane)y->ds=q8_1_ds(d,sum);
        }
    }
}
template<int NT,int NR>
__global__ void __launch_bounds__(NT) down32(const unsigned long long* ptr,const int* start,const int* ng,const int* dst,const block_q8_1* H,float* Y){
    int g=blockIdx.y;if(g>=*ng)return;
    int first=start[g],end=start[g+1];if(first>=end)return;
    const uint8_t* w=(const uint8_t*)ptr[g]+1441792;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    __shared__ int storage[4*16*9];
    for(int i=first;i<end;i+=4){
        if(i>first)__syncthreads();
        const int n=min(4,end-i);
        for(int p=threadIdx.x;p<n*144;p+=NT)storage[p]=((const int*)(H+i*16))[p];
        __syncthreads();
        auto work=[&](auto size){
            constexpr int count=decltype(size)::value;
            #pragma unroll 1
            for(int row=warp;row<32;row+=NT/32*NR){
                float s[count][NR];
                int r=blockIdx.x*32+row;
                dots<14,NR,count>(w+r*420,NT/32*420,(const block_q8_1*)storage,16,2,s);
                if(!lane){
                    #pragma unroll
                    for(int j=0;j<count;j++)for(int t=0;t<NR;t++)
                        Y[dst[i+j]*2048+r+t*(NT/32)]=s[j][t];
                }
            }
        };
        switch(n){case 1:work(std::integral_constant<int,1>{});break;
            case 2:work(std::integral_constant<int,2>{});break;
            case 3:work(std::integral_constant<int,3>{});break;
            default:work(std::integral_constant<int,4>{});}
    }
}
} } // close anonymous namespace and strata::kernels in prefix
using namespace strata::kernels;
#define PARAMS const NativeExpertLayout& L,const unsigned long long* ptr,const int* starts,const int* ng,const int* dest,const int* tok,int64_t g,int64_t n,const void* x,void* scratch,float* y,void* stream,int64_t grid
#define PASS L,ptr,starts,ng,dest,tok,g,n,x,scratch,y,stream,grid
extern "C" void base_group(PARAMS) asm("__real_" SYMBOL);
extern "C" void new_group(PARAMS) asm("__wrap_" SYMBOL);
void dispatch(int mode,PARAMS){
 if(!mode||L.gu_type!=13||L.d_type!=14||L.n_embd!=2048||L.n_ff!=512||L.gu_row!=1408||L.d_row!=420||L.up_off!=720896||L.down_off!=1441792||L.gu_nib||L.tail_off||L.had_block||grid!=0||g!=n||g>64||g<1)return base_group(PASS);
 auto s=(cudaStream_t)stream;
 auto H=(block_q8_1*)((char*)scratch+3*n*512*4);
 auto X=(const block_q8_1*)x;
 unsigned groups=(unsigned)g;
 #define GU(nt,reg) gu32<nt,reg><<<dim3(16,groups),nt,0,s>>>(ptr,starts,ng,tok,X,H)
 switch(mode%10){case 1: GU(256,true);break;case 2:GU(512,true);break;case 3:GU(256,false);break;default:GU(512,false);}
 #define DOWN(nt,nr) down32<nt,nr><<<dim3(64,groups),nt,0,s>>>(ptr,starts,ng,dest,H,y)
 switch(mode/10){case 1:DOWN(256,2);break;case 2:DOWN(512,2);break;default:DOWN(256,1);}
 if(cudaPeekAtLastError()!=cudaSuccess){fprintf(stderr,"decode launch failed\n");abort();}
}
extern "C" void new_group(PARAMS){
 static const int mode=[](){auto p=getenv("STRATA_RD32_DECODE");return p?atoi(p):0;}();
 if(mode && grid==0 && g==n&&g>0&&n<=64&&L.gu_type==13&&L.d_type==14){
  static thread_local unsigned count=0;
  if(++count<=3)fprintf(stderr,"decode32 candidate mode=%d cap=%lld\n",mode,(long long)n);
 }
 dispatch(mode,PASS);
}
