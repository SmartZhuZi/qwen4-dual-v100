#include <array>
#include <memory>
#include <map>
#include <mutex>

struct HotPatch { int count=0; int dst[9]{},ids[9]{}; };
extern void hot_copy(const void*,void*,int32_t*,HotPatch,cudaStream_t);
namespace {
void gpu_ok(cudaError_t e,const char* step){
    if(e!=cudaSuccess)throw std::runtime_error(std::string("flex ")+step+": "+cudaGetErrorString(e));
}
struct ShortHead {
    static constexpr int hot=1024, stride=2176;
    int rows=0,dim=0,base=0,tail=0,device=-1;
    uint8_t* w=nullptr;
    int32_t* ids=nullptr;
    const uint8_t* full=nullptr;
    cudaGraphExec_t graphs[9]{};
    std::vector<int> where,seed,selected;
    int seen=0,miss=0,refresh=0,backoff=0;
    unsigned recent=0;
    bool ready=false,small=true;
    int rounds=0,compact=0;
    void clear(){
        for(auto& ex:graphs)if(ex){cudaGraphExecDestroy(ex);ex=nullptr;}
    }
    void report(){
        if(rounds)std::fprintf(stderr,"flex stats rows=%d rounds=%d compact=%d examined=%d misses=%d refresh=%d backoff=%d\n",
                 rows,rounds,compact,seen,miss,refresh,backoff);
    }
    ~ShortHead(){
        report();
        clear();
        if(w)cudaFree(w);
        if(ids)cudaFree(ids);
    }
    void create(int dev,int cap,int n,const void* src,const std::vector<int32_t>& original,
                const void* static_head,cudaStream_t cs){
        rows=cap;dim=n;base=cap-hot;device=dev;full=(const uint8_t*)src;
        seed.assign(original.begin(),original.begin()+cap);
        where.assign(n,-1);
        for(int j=0;j<base;j++)where.at(seed[j])=j;
        selected.resize(hot,-1);
        gpu_ok(cudaMalloc((void**)&w,size_t(cap)*stride),"weights");
        gpu_ok(cudaMalloc((void**)&ids,cap*4),"ids");
        gpu_ok(cudaMemcpyAsync(w,static_head,size_t(cap)*stride,cudaMemcpyDeviceToDevice,cs),"copy");
        gpu_ok(cudaMemcpyAsync(ids,seed.data(),cap*4,cudaMemcpyHostToDevice,cs),"map");
        gpu_ok(cudaStreamSynchronize(cs),"init");
        std::fprintf(stderr,"flex enabled rows=%d static=%d hot=%d original=%zu\n",rows,base,hot,original.size());
    }
    void begin(const int32_t* prompt,int64_t n,cudaStream_t cs){
        report();ready=false;
        rounds=compact=seen=miss=refresh=backoff=tail=0;
        recent=0;small=true;
        for(int id:selected)if(id>=0)where[id]=-1;
        int used=0;
        auto add=[&](int id){
            if(used>=hot||id<0||id>=dim||where[id]!=-1)return;
            where[id]=base+used;selected[used++]=id;
        };
        // Only this request contributes IDs. Keep the newest tokens last in FIFO order.
        if(prompt)for(int64_t j=std::max<int64_t>(0,n-hot);j<n;j++)add(prompt[j]);
        tail=used%hot;
        for(int j=base;j<rows;j++)add(seed[j]);
        if(used!=hot)throw std::runtime_error("flex incomplete shortlist");
        gpu_ok(cudaMemcpyAsync(ids+base,selected.data(),hot*4,cudaMemcpyHostToDevice,cs),"reset");
        strata::kernels::gather_rows(full,stride,ids+base,hot,w+size_t(base)*stride,cs);
        gpu_ok(cudaStreamSynchronize(cs),"load recent");
        ready=true;
    }
    bool choose(const std::vector<int32_t>& hist,int64_t pos,int num,int anchor,cudaStream_t cs){
        if(!ready || num>8 || num<1 || pos<0 || pos+num>int64_t(hist.size()))return false;
        HotPatch patch;
        auto take=[&](int id){
            if(id<0||id>=dim)return;
            bool absent=where[id]<0;
            seen++;recent=(recent<<1)|unsigned(absent);
            if(!absent)return;
            miss++;
            where[selected[tail]]=-1;
            selected[tail]=id;
            where[id]=base+tail;
            patch.ids[patch.count]=id;patch.dst[patch.count++]=base+tail;
            tail=(tail+1)%hot;
        };
        // A previous anchor is already in the history, so count it just once.
        for(int j=1;j<num;j++)take(hist[size_t(pos+j)]);
        take(anchor);
        if(patch.count){
            hot_copy(full,w,ids,patch,cs);
            refresh+=patch.count;
        }
        const int bad=__builtin_popcount(recent);
        if(seen>=16 && small && bad>=8){small=false;backoff++;}
        if(!small && bad<=3)small=true;
        ++rounds;
        compact+=small;
        return small;
    }
};
std::map<const void*,std::unique_ptr<ShortHead>> heads;
std::mutex heads_lock;
ShortHead* head_for(const void* key){
    std::lock_guard<std::mutex> l(heads_lock);
    auto it=heads.find(key);
    return it==heads.end()?nullptr:it->second.get();
}
}
