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
  Device guard(peer);
  auto rc=cudaDeviceEnablePeerAccess(owner,0);
  if(rc==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();else EP_CHECK(rc);
  EP_CHECK(cudaMalloc(&b,sizeof(Plan)));
  EP_CHECK(cudaMalloc(&buffer,64*2048*sizeof(float)));
  EP_CHECK(cudaMalloc(&other_scratch,native_expert_scratch_bytes(64,512)));
  EP_CHECK(cudaStreamCreateWithFlags(&aux,cudaStreamNonBlocking));
  EP_CHECK(cudaEventCreateWithFlags(&join,cudaEventDisableTiming));
  if(getenv("STRATA_EP_COUNT")){
   EP_CHECK(cudaMalloc(&count,sizeof(Meter)));EP_CHECK(cudaMemsetAsync(count,0,sizeof(Meter),aux));EP_CHECK(cudaStreamSynchronize(aux));
  }
  fprintf(stderr,"ep opened owner=%d helper=%d stripes=%d mode=%d\n",owner,peer,stripes,mode);
 }
 void close(){
  {Device d(owner);cudaEventDestroy(fork);cudaFree(a);}
  Device d(peer);
  if(count){
   Meter h{};if(cudaMemcpy(&h,count,sizeof h,cudaMemcpyDeviceToHost)==cudaSuccess)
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
 __shared__ int total;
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
  if(i==63)total=s;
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
void run(State& st,int mode,PARAMS){
 const int cap=(int)n;
 auto s=(cudaStream_t)stream;
 EP_CHECK(cudaEventRecord(st.fork,s));
 auto a=st.a;
 split_plan<false><<<1,64,0,s>>>(a,ptr,starts,ng,dest,tok,(const int4*)x,cap,st.base,st.stripes,nullptr);
 dispatch(mode,L,a->ptr,a->start,&a->ng,a->dest,a->tok,g,n,x,scratch,y,stream,0);
 {
  Device guard(st.peer);
  auto b=st.b;
  EP_CHECK(cudaStreamWaitEvent(st.aux,st.fork,0));
  split_plan<true><<<1,64,0,st.aux>>>(b,ptr,starts,ng,dest,tok,(const int4*)x,cap,st.base,st.stripes,st.count);
  dispatch(mode,L,b->ptr,b->start,&b->ng,b->dest,b->tok,g,n,b->activation,st.other_scratch,st.buffer,st.aux,0);
  scatter<<<dim3(4,cap),128,0,st.aux>>>(b,(const float4*)st.buffer,(float4*)y);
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
