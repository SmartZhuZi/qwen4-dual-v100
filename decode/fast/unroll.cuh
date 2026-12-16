// Opt-in exact Q8_0 path for Volta. Build for sm_70 only.
template<class F,int NCOLS,int ROWS,int K>
__global__ __launch_bounds__(128,4)
void q8_fixed(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
              float* __restrict__ y, int n_out) {
    constexpr int NW=4, B=K/32, N=B/32;
    constexpr bool TS=true;
    static_assert(F::BPI==32 && F::T==4 && F::KBY==1 && K%1024==0);
    const int tid=threadIdx.y*32+threadIdx.x;
    const int row0=ROWS*int(blockIdx.x);
    const int q=F::kqs(tid);
    typename F::W weights[N][ROWS];
#pragma unroll
    for(int t=0;t<N;t++)
#pragma unroll
        for(int i=0;i<ROWS;i++)
            weights[t][i]=F::load(w+(row0+i)*B+tid/4+t*32,q);
    float tmp[NCOLS][ROWS]={};
#pragma unroll
    for(int t=0;t<N;t++)
#pragma unroll
        for(int j=0;j<NCOLS;j++)
#pragma unroll
            for(int i=0;i<ROWS;i++)
                tmp[j][i]+=F::apply(weights[t][i],x+j*B+tid/4+t*32,q);
// TS_EPILOGUE

template<class F,int C>
bool q8_fixed_dispatch(const typename F::Block* w,const Q81Block* x,float* y,int k,int m,cudaStream_t s) {
    if constexpr (std::is_same_v<F, SmallTraits<Q80Block,8>> && C>=2 && C<=8) {
        static const int mode=[](){const char* v=std::getenv("STRATA_Q8_FIXED");return v?std::atoi(v):0;}();
        if(!mode || !g_multi_exact || !s26_tsum_on() || (k!=2048 && k!=4096)
           || m<=0 || m>250000 || (m%2))return false;
        const dim3 block(32,4);
        if(mode==1 || (mode==3 && (k==4096 || C>=5))){
            if(k==2048)q8_fixed<F,C,1,2048><<<m,block,0,s>>>(w,x,y,m);
            else q8_fixed<F,C,1,4096><<<m,block,0,s>>>(w,x,y,m);
        }else if(mode==2 || mode==3){
            if(k==2048)q8_fixed<F,C,2,2048><<<m/2,block,0,s>>>(w,x,y,m);
            else q8_fixed<F,C,2,4096><<<m/2,block,0,s>>>(w,x,y,m);
        }else return false;
        return true;
    }
    return false;
}
