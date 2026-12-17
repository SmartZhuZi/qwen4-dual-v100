// Restricted to the q4_lite Volta build with native, unmodified GGUF Q8_0 rows.
struct PairStats {
    long count[3]{},merged=0;
    ~PairStats(){
        if(count[0] || count[1] || count[2])
            std::fprintf(stderr,"pf pairs gdn=%ld kv=%ld shared=%ld merged=%ld\n",count[0],count[1],count[2],merged);
    }
};
bool pair_run(Gemm& gm, const core::WeightRef* a,const core::WeightRef* b,const uint16_t* x,
              float* y,float* z,uint16_t* out,int64_t t,int kind) {
    static const int mode=[](){auto v=std::getenv("STRATA_PAIR_Q8");return v?std::atoi(v):0;}();
    if(!mode || t<1 || t>4096 || !a->native_data || !b->native_data ||
       a->native_type!=8 || b->native_type!=8 || a->ne0!=2048 || b->ne0!=2048 ||
       a->ne1!=(kind==0?8192:512) || b->ne1!=(kind==0?4096:512) ||
       !gm.scratch() || gemm_dequant_side())return false;
    const int m=int(a->ne1),n=int(b->ne1),k=2048;
    if(gm.scratch_elems()<(m+n)*k)return false;
    const int8_t* q=nullptr;const void* d=nullptr;int ki=0,mo=0;
    if(strata::kernels::native_q8_0_packed_lookup(a->native_data,&q,&d,&ki,&mo) ||
       strata::kernels::native_q8_0_packed_lookup(b->native_data,&q,&d,&ki,&mo))return false;
    static thread_local PairStats stats;
    if(++stats.count[kind]==1)
        std::fprintf(stderr,"pf pair active kind=%d mode=%d rows=%d+%d\n",kind,mode,m,n);
    uint16_t* w=gm.scratch();
    ::pair_q8(a->native_data,b->native_data,w,m,n,gm.stream());
    // A combined output temporary in non-overlapping spare scratch.
    if(kind==2 && mode==2 && (t%2)==0 && out && gm.scratch_elems()>=(m+n)*(k+2*t)){
        auto tmp=reinterpret_cast<float*>(w+(m+n)*k);
        gm.f16(x,w,tmp,t,m+n,k);
        ::pair_glu(tmp,out,int(t),gm.stream());
        ++stats.merged;
    }else{
        gm.f16(x,w,y,t,m,k);
        gm.f16(x,w+m*k,z,t,n,k);
        if(out)swiglu_pair(y,z,out,t,gm.stream());
    }
    return true;
}
