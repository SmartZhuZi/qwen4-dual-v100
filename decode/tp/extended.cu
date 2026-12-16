#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>
#include "q8tail.cuh"
using namespace strata::kernels;
// Fail closed on an incomplete graph. Never expose a half-written output.
static void check(cudaError_t e,const char* call,int line) {
    if(e!=cudaSuccess) {
        fprintf(stderr,"tp error line %d %s: %s\n",line,call,cudaGetErrorString(e));
        std::abort();
    }
}
#define TP(x) check((x),#x,__LINE__)
namespace tp_v100 {
constexpr size_t MiB=1ull<<20;
constexpr int K=2048, Xbytes=K/32*36, Wbytes=K/32*34;
static_assert(sizeof(Q80Block)==34 && sizeof(Q81Block)==36);
struct Device {
    int old;
    explicit Device(int dev){TP(cudaGetDevice(&old));if(old!=dev)TP(cudaSetDevice(dev));}
    ~Device(){TP(cudaSetDevice(old));}
};
// Explicit copy kernels avoid copy-engine graph nodes. Only the small activation
// and output cross NVLink on replay. P2P reads/writes are issued by the helper.
__global__ void tp_pull(const int4* src,int4* dst,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)dst[i]=src[i];
}
__global__ void tp_push(const float4* src,float4* dst,int rows,int pitch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rows)dst[blockIdx.y*pitch+i]=src[blockIdx.y*rows+i];
}
__global__ void tp_push_odd(const float* src,float* dst,int rows,int pitch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rows)dst[blockIdx.y*pitch+i]=src[blockIdx.y*rows+i];
}
struct Part {
    const void* source;
    int rows,remote;
    unsigned char *w,*x;
    float* y;
};
struct Plan {
    int owner=0,helper=1,bits=0,cols=0,take=0;
    unsigned char* pool=nullptr;
    size_t capacity=0,used=0,ready=0;
    cudaStream_t side=nullptr;
    cudaEvent_t start=nullptr,done=nullptr;
    std::vector<Part> parts;
    void setup(int mode) {
        TP(cudaGetDevice(&owner));if(owner<0||owner>1)return;
        helper=1-owner;
        int n=0;TP(cudaGetDeviceCount(&n));if(n!=2)return;
        int possible=0;TP(cudaDeviceCanAccessPeer(&possible,helper,owner));if(!possible)return;
        for(int dev:{0,1}){cudaDeviceProp p;TP(cudaGetDeviceProperties(&p,dev));if(p.major!=7||p.minor!=0)return;}
        if(!owner)mode&=9;
        if(!(mode&31))return;
        size_t need=0;
        if(mode&8)need+=size_t(owner?14:16)*9*MiB;
        if(mode&16)need+=112*MiB;
        if(mode&1)need+=size_t(owner?19:21)*9*MiB;
        if(mode&2)need+=266*MiB;
        if(mode&4)need+=19*5*MiB;
        TP(cudaEventCreateWithFlags(&start,cudaEventDisableTiming));
        Device guard(helper);
        auto pe=cudaDeviceEnablePeerAccess(owner,0);
        if(pe==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();else TP(pe);
        size_t free,total;TP(cudaMemGetInfo(&free,&total));
        // Leave room for capture of additional widths and the long-context graph.
        if(free<need+208*MiB){
            fprintf(stderr,"tp declined owner=%d free=%zu need=%zu MiB\n",owner,free>>20,need>>20);return;
        }
        TP(cudaMalloc(&pool,need));capacity=need;
        TP(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
        TP(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
        bits=mode;
        fprintf(stderr,"tp prepared owner=%d helper=%d mask=%d reserved=%zu MiB free_before=%zu\n",owner,helper,bits,need>>20,free>>20);
    }
    Part* get(const void* w,int m) {
        for(auto& part:parts)if(part.source==w && part.rows==m)return &part;
        // Keep a slightly larger part on the origin to hide the activation transfer.
        int r=m==106299?49152:m==248320?114688:m==8192?3584:(bits&8)?4096:1792;
        size_t bytes=size_t(r)*Wbytes, xlen=8*Xbytes, space=bytes+xlen+size_t(r)*8*4;
        if(used+space>capacity)return nullptr;
        unsigned char* p=pool+used;
        parts.push_back({w,m,r,p,p+bytes,reinterpret_cast<float*>(p+bytes+xlen)});
        used+=space;
        return &parts.back();
    }
    void commit(){
        if(ready==parts.size())return;
        Device guard(helper);
        for(;ready<parts.size();++ready){
            auto& p=parts[ready];
            auto src=static_cast<const unsigned char*>(p.source)+size_t(p.rows-p.remote)*Wbytes;
            TP(cudaMemcpyPeerAsync(p.w,helper,src,owner,size_t(p.remote)*Wbytes,side));
        }
        TP(cudaStreamSynchronize(side));
    }
    void close(){
        if(start){Device d(owner);cudaEventDestroy(start);}
        if(pool){Device d(helper);cudaStreamDestroy(side);cudaEventDestroy(done);cudaFree(pool);}
    }
};
struct Pool{std::mutex lock;std::map<void*,Plan> data;};
Pool& plans(){static Pool p;return p;}
thread_local Plan* active=nullptr;
template<int C> void project(const void* w,const void* x,float* y,int m,int pitch,cudaStream_t stream) {
    using F=SmallTraits<Q80Block,8>;
    tp_q8<F,C,2,2048><<<(m+1)/2,dim3(32,4),0,stream>>>(static_cast<const Q80Block*>(w),static_cast<const Q81Block*>(x),y,m,pitch);
}
template<int C> void both(Plan& a,Part p,const void* x,float* y,cudaStream_t s) {
    int local=p.rows-p.remote;
    TP(cudaEventRecord(a.start,s));
    if(local)project<C>(p.source,x,y,local,p.rows,s);
    {
        Device guard(a.helper);
        TP(cudaStreamWaitEvent(a.side,a.start,0));
        constexpr int count=C*Xbytes/16;
        tp_pull<<<(count+127)/128,128,0,a.side>>>(static_cast<const int4*>(x),reinterpret_cast<int4*>(p.x),count);
        project<C>(p.w,p.x,p.y,p.remote,p.remote,a.side);
        if(p.rows%4)tp_push_odd<<<dim3((p.remote+127)/128,C),128,0,a.side>>>(p.y,y+local,p.remote,p.rows);
        else tp_push<<<dim3((p.remote+511)/512,C),128,0,a.side>>>(reinterpret_cast<float4*>(p.y),reinterpret_cast<float4*>(y+local),p.remote/4,p.rows/4);
        TP(cudaPeekAtLastError());TP(cudaEventRecord(a.done,a.side));
    }
    TP(cudaStreamWaitEvent(s,a.done,0));
    ++a.take;
}
}
using namespace tp_v100;
void tp_prepare(void* key,int t) {
    const char* v=std::getenv("STRATA_TP_ROWS");
    const int mask=v?(std::atoi(v)&(t<0?16:15)):0;
    if(t<0)t=-t;
    if(!mask || t<2 || t>8 || !native_mmvq_multi_exact())return;
    auto& all=plans();std::lock_guard<std::mutex> guard(all.lock);
    auto it=all.data.try_emplace(key);
    Plan& a=it.first->second;
    if(it.second)a.setup(mask);
    if(a.bits){a.cols=t;a.take=0;active=&a;}
}
void tp_dispose(void* key) {
    auto& all=plans();std::lock_guard<std::mutex> guard(all.lock);
    auto it=all.data.find(key);
    if(it!=all.data.end()){it->second.close();all.data.erase(it);}
}
void tp_end(void*) {
    Plan* p=active;active=nullptr;
    if(!p)return;
    p->commit();
    fprintf(stderr,"tp captured owner=%d T=%d splits=%d unique=%zu used=%zu KiB\n",p->owner,p->cols,p->take,p->parts.size(),p->used>>10);
}
void tp_mmvq(int type,const void* w,const void* x,float* y,int k,int m,int c,void* stream) {
    Plan* a=active;
    if(a && c>=2 && c<=8 && type==8 && k==K && !(reinterpret_cast<uintptr_t>(x)%16) && !(reinterpret_cast<uintptr_t>(y)%16)
       && ((m==106299 && (a->bits&16)) || (m==8192 && (a->bits&1)) || (m==248320 && (a->bits&2)) || (m==4096 && (a->bits&12)))){
        if(auto p=a->get(w,m)){
            auto s=static_cast<cudaStream_t>(stream);
#define RUN(T) case T:both<T>(*a,*p,x,y,s);return
            switch(c){RUN(2);RUN(3);RUN(4);RUN(5);RUN(6);RUN(7);RUN(8);}
#undef RUN
        }
    }
    native_mmvq(type,w,x,y,k,m,c,stream);
}
