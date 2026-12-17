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
template<int NT,int NR>
__global__ void __launch_bounds__(NT) down_peer(const unsigned long long* ptr,const int* start,const int* ng,const int* dst,const block_q8_1* H,float* Y){
    int g=blockIdx.y;if(g>=*ng)return;
    int first=start[g],end=start[g+1];if(first>=end)return;
    const uint8_t* w=(const uint8_t*)ptr[g]+1441792;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    __shared__ float rows[4][32];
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
                        rows[j][row+t*(NT/32)]=s[j][t];
                }
            }
        };
        switch(n){case 1:work(std::integral_constant<int,1>{});break;
            case 2:work(std::integral_constant<int,2>{});break;
            case 3:work(std::integral_constant<int,3>{});break;
            default:work(std::integral_constant<int,4>{});}
        __syncthreads();
        if(warp<n) Y[dst[i+warp]*2048+blockIdx.x*32+lane]=rows[warp][lane];
    }
}
template<int NT,bool REG>
__global__ void __launch_bounds__(NT) gu32_loop(const unsigned long long* ptr,const int* start,const int* ng,const int* tok,const block_q8_1* X,block_q8_1* H){
    for(int g=blockIdx.y;g<*ng;g+=gridDim.y){
    int first=start[g],end=start[g+1];if(first>=end)continue;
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
    if(g+gridDim.y<*ng)__syncthreads();
    }
}
template<int NT,int NR>
__global__ void __launch_bounds__(NT) down_peer_loop(const unsigned long long* ptr,const int* start,const int* ng,const int* dst,const block_q8_1* H,float* Y){
    for(int g=blockIdx.y;g<*ng;g+=gridDim.y){
    int first=start[g],end=start[g+1];if(first>=end)continue;
    const uint8_t* w=(const uint8_t*)ptr[g]+1441792;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    __shared__ float rows[4][32];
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
                        rows[j][row+t*(NT/32)]=s[j][t];
                }
            }
        };
        switch(n){case 1:work(std::integral_constant<int,1>{});break;
            case 2:work(std::integral_constant<int,2>{});break;
            case 3:work(std::integral_constant<int,3>{});break;
            default:work(std::integral_constant<int,4>{});}
        __syncthreads();
        if(warp<n) Y[dst[i+warp]*2048+blockIdx.x*32+lane]=rows[warp][lane];
    }
    if(g+gridDim.y<*ng)__syncthreads();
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
#include <map>
#include <mutex>
namespace expert_parallel {
using U64=unsigned long long;
static void check(cudaError_t rc,int line){
 if(rc!=cudaSuccess){fprintf(stderr,"ep CUDA error %d %s\n",line,cudaGetErrorString(rc));abort();}
}
#define EP_CHECK(call) check((call),__LINE__)
struct alignas(128) Plan {
 U64 ptr[64];
 int start[65],dest[64],tok[64],back[64],ng,entries;
 int4 activation[8*144];
};
struct Meter { U64 windows,entries,groups; };
struct Device {
 int orig;
 Device(int dev){EP_CHECK(cudaGetDevice(&orig));if(orig!=dev)EP_CHECK(cudaSetDevice(dev));}
 ~Device(){EP_CHECK(cudaSetDevice(orig));}
};
struct State {
 int owner,peer,stripes,mode,hits=0;
 U64 base;
 Plan *a,*b;
 void* other_scratch;
 float* buffer;
 cudaStream_t aux;
 cudaEvent_t fork,join;
 Meter* count=nullptr;
 void open(const void* addr,int m){
  mode=m;EP_CHECK(cudaGetDevice(&owner));peer=1-owner;base=(U64)addr;
  stripes=128;
  if(const char* val=getenv("STRATA_EP_SEGMENTS"))stripes=std::min(128,std::max(2,atoi(val)));
  EP_CHECK(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));
  EP_CHECK(cudaMalloc(&a,sizeof(Plan)));
  auto e=cudaDeviceEnablePeerAccess(peer,0);
  if(e==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();else EP_CHECK(e);
  Device guard(peer);
  auto rc=cudaDeviceEnablePeerAccess(owner,0);
  if(rc==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();else EP_CHECK(rc);
  EP_CHECK(cudaMalloc(&b,sizeof(Plan)));
  EP_CHECK(cudaMalloc(&buffer,64*2048*sizeof(float)));
  EP_CHECK(cudaMalloc(&other_scratch,native_expert_scratch_bytes(64,512)));
  EP_CHECK(cudaStreamCreateWithFlags(&aux,cudaStreamNonBlocking));
  EP_CHECK(cudaEventCreateWithFlags(&join,cudaEventDisableTiming));
  if(getenv("STRATA_EP_COUNT")){
   Device c(mode==2?owner:peer);
   EP_CHECK(cudaMalloc(&count,sizeof(Meter)));EP_CHECK(cudaMemset(count,0,sizeof(Meter)));
  }
  fprintf(stderr,"ep opened owner=%d helper=%d stripes=%d mode=%d\n",owner,peer,stripes,mode);
 }
 void close(){
  {Device d(owner);cudaEventDestroy(fork);cudaFree(a);}
  Device d(peer);
  if(count){
   Device c(mode==2?owner:peer);Meter h{};if(cudaMemcpy(&h,count,sizeof h,cudaMemcpyDeviceToHost)==cudaSuccess)
    fprintf(stderr,"ep measured owner=%d layer_windows=%llu remote_rows=%llu remote_groups=%llu\n",owner,h.windows,h.entries,h.groups);
   cudaFree(count);
  }
  cudaStreamDestroy(aux);cudaEventDestroy(join);cudaFree(b);cudaFree(buffer);cudaFree(other_scratch);
 }
};
struct Pool {std::map<void*,State> states;std::mutex lock;};
Pool& pool(){static Pool s;return s;}
thread_local State* active=nullptr;
// Compact by whole expert group. Pack row count in bits 8..15 and group
// count in the low byte so one prefix scan computes both offsets.
template<bool Remote>
__global__ void split_plan(Plan* p,const U64* __restrict__ ptr,const int* gs,const int* ng,
 const int* dest,const int* tok,const int4* x,int cap,U64 arena,int stripes,Meter* count){
 int i=threadIdx.x;
 __shared__ int first;

 if(Remote)for(int j=i;j<cap*18;j+=blockDim.x)p->activation[j]=x[j];
 if(i<64){
  int n=*ng;
  U64 w=i<n?ptr[i]:0;
  U64 seg=(w-arena)>>26;
  bool keep=i<n && (((seg<(U64)stripes) && (seg&1))==Remote);
  int start=keep?gs[i]:0;
  int len=keep?gs[i+1]-start:0;
  int pack=keep?1+(len<<8):0;
  int s=pack;
  #pragma unroll
  for(int j=1;j<32;j*=2){int q=__shfl_up_sync(0xffffffff,s,j);if((i&31)>=j)s+=q;}
  if(i==31)first=s;

  __syncthreads();
  if(i>=32)s+=first;
  if(i==63){
   p->ng=s&255;p->entries=s>>8;p->start[s&255]=s>>8;
   if(Remote && count){atomicAdd(&count->windows,1ull);atomicAdd(&count->entries,(U64)(s>>8));atomicAdd(&count->groups,(U64)(s&255));}
  }
  if(keep){
   int idx=(s-pack)&255,pos=(s-pack)>>8;
   p->ptr[idx]=w;p->start[idx]=pos;
   for(int j=0;j<len;j++){
    int t=pos+j,d=dest[start+j];
    p->tok[t]=tok[start+j];p->dest[t]=Remote?t:d;
    if(Remote)p->back[t]=d;
   }
  }
 }
}
__global__ void scatter(const Plan* p,const float4* in,float4* out){
 int j=blockIdx.y;
 if(j>=p->entries)return;
 int k=blockIdx.x*128+threadIdx.x;
 out[p->back[j]*512+k]=in[j*512+k];
}
// A single CTA issues both plans. The original FFN consumes local input
// directly. The other card gets a coalesced copy, no remote dependent reads.
__global__ void push_plans(Plan* a,Plan* b,const U64* ptr,const int* gs,const int* ng,
 const int* dest,const int* tok,const int4* x,int cap,U64 arena,int stripes,Meter* count){
 const int i=threadIdx.x;
 __shared__ int left[2];
 const int n=*ng;
 const U64 w=i<n?ptr[i]:0;
 const int start=i<n?gs[i]:0;
 const int len=i<n?gs[i+1]-start:0;
 const U64 stripe=(w-arena)>>26;
 const bool remote=(stripe<(U64)stripes) && (stripe&1);
 for(int j=i;j<cap*18;j+=blockDim.x)b->activation[j]=x[j];
 int acc=i<n ? ((1+(len<<8))<<(remote?16:0)):0;
 if(i<64){
  #pragma unroll
  for(int j=1;j<32;j*=2){
   int v=__shfl_up_sync(0xffffffff,acc,j);
   if((i&31)>=j)acc+=v;
  }
  if(i==31)left[0]=acc;
 }
 __syncthreads();
 if(i>=64)return;
 if(i>=32)acc+=left[0];
 if(i==63){
  int n0=acc&255, n1=(acc>>16)&255, e0=(acc>>8)&255,e1=acc>>24;
  a->ng=n0;a->entries=e0;a->start[n0]=e0;
  b->ng=n1;b->entries=e1;b->start[n1]=e1;
  if(count){atomicAdd(&count->windows,1ull);atomicAdd(&count->entries,(U64)e1);atomicAdd(&count->groups,(U64)n1);}
 }
 if(i>=n)return;
 Plan* out=remote?b:a;
 int v=remote?(acc>>16):(acc&65535);
 int slot=(v&255)-1, pos=(v>>8)-len;
 out->ptr[slot]=w;out->start[slot]=pos;
 for(int j=0;j<len;j++){
  int d=dest[start+j];
  out->tok[pos+j]=tok[start+j];out->dest[pos+j]=remote?pos+j:d;
  if(remote)out->back[pos+j]=d;
 }
}

void run(State& st,int mode,PARAMS){
 const int cap=(int)n;
 auto s=(cudaStream_t)stream;
 auto a=st.a;
 if(st.mode==2)push_plans<<<1,256,0,s>>>(a,st.b,ptr,starts,ng,dest,tok,(const int4*)x,cap,st.base,st.stripes,st.count);
 EP_CHECK(cudaEventRecord(st.fork,s));
 if(st.mode!=2)split_plan<false><<<1,64,0,s>>>(a,ptr,starts,ng,dest,tok,(const int4*)x,cap,st.base,st.stripes,nullptr);
 dispatch(mode,L,a->ptr,a->start,&a->ng,a->dest,a->tok,g,n,x,scratch,y,stream,0);
 {
  Device guard(st.peer);
  auto b=st.b;
  EP_CHECK(cudaStreamWaitEvent(st.aux,st.fork,0));
  if(st.mode!=2)split_plan<true><<<1,64,0,st.aux>>>(b,ptr,starts,ng,dest,tok,(const int4*)x,cap,st.base,st.stripes,st.count);
  // Mode 11 is the verified 256-thread gate and 2-row-per-warp down path.
  const bool supported=mode==11 && L.gu_type==13 && L.d_type==14 &&
    L.gu_row==1408 && L.d_row==420 && L.up_off==720896 && L.down_off==1441792 &&
    !L.gu_nib && !L.had_block && !L.tail_off;
  static const int fused=[](){auto e=getenv("STRATA_EP_STORE");return e?atoi(e):0;}();
  if(supported && (fused==1 || fused==2)){
   auto h=(block_q8_1*)((char*)st.other_scratch+3*n*512*4);
   auto in=(const block_q8_1*)b->activation;
   if(fused==2){
    const int blocks=(cap+1)/2;
    gu32_loop<256,true><<<dim3(16,blocks),256,0,st.aux>>>(b->ptr,b->start,&b->ng,b->tok,in,h);
    down_peer_loop<256,2><<<dim3(64,blocks),256,0,st.aux>>>(b->ptr,b->start,&b->ng,b->back,h,y);
   }else{
    gu32<256,true><<<dim3(16,cap),256,0,st.aux>>>(b->ptr,b->start,&b->ng,b->tok,in,h);
    down_peer<256,2><<<dim3(64,cap),256,0,st.aux>>>(b->ptr,b->start,&b->ng,b->back,h,y);
   }
   static thread_local int reported=0;
   if(++reported<=2)fprintf(stderr,"ep direct store mode=%d owner=%d width=%d\n",fused,st.owner,cap/8);
  }else{
  dispatch(mode,L,b->ptr,b->start,&b->ng,b->dest,b->tok,g,n,b->activation,st.other_scratch,st.buffer,st.aux,0);
  scatter<<<dim3(4,cap),128,0,st.aux>>>(b,(const float4*)st.buffer,(float4*)y);
  }
  EP_CHECK(cudaPeekAtLastError());EP_CHECK(cudaEventRecord(st.join,st.aux));
 }
 EP_CHECK(cudaStreamWaitEvent(s,st.join,0));
 ++st.hits;
}
}
void ep_prepare(void* key,int t,const void* addr){
 using namespace expert_parallel;
 auto opt=getenv("STRATA_EP");
 if(!opt||atoi(opt)<=0||!addr||t<1||t>8)return;
 auto& store=pool();std::lock_guard<std::mutex> guard(store.lock);
 auto it=store.states.try_emplace(key);
 auto& a=it.first->second;
 if(it.second)a.open(addr,atoi(opt));
 if(a.base!=(unsigned long long)addr)abort();
 a.hits=0;active=&a;
}
void ep_dispose(void* key){
 using namespace expert_parallel;
 auto& store=pool();std::lock_guard<std::mutex> guard(store.lock);
 auto i=store.states.find(key);if(i!=store.states.end()){i->second.close();store.states.erase(i);}
}
void ep_end(){
 using namespace expert_parallel;
 if(active)fprintf(stderr,"ep capture owner=%d layers=%d\n",active->owner,active->hits);
 active=nullptr;
}
extern "C" void new_group(PARAMS){
 static const int mode=[](){auto p=getenv("STRATA_RD32_DECODE");return p?atoi(p):0;}();
 if(mode && grid==0 && g==n&&g>0&&n<=64&&L.gu_type==13&&L.d_type==14){
  static thread_local unsigned count=0;
  if(++count<=3)fprintf(stderr,"decode32 candidate mode=%d cap=%lld\n",mode,(long long)n);
 }
 if(auto st=expert_parallel::active;st && !grid && g==n && n>0 && n<=64 && n%8==0 &&
    L.n_embd==2048 && L.n_ff==512 && !L.gu_nib && !L.tail_off && !L.had_block)
   return expert_parallel::run(*st,mode,PASS);
 dispatch(mode,PASS);
}
