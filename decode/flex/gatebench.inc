    std::vector<float> qf(nq*NH*HD*2);
    for(auto& v:qf)v=nd(rng)*3;
    qf[HD]=100.f;qf[HD+1]=-100.f;
    auto gates=up(qf);
    float* a=nullptr;uint16_t *ref=nullptr,*got=nullptr;
    ck(cudaMalloc(&a,nq*NH*HD*4),"a");
    const int ld=NH*HD+((nq%2)?64:0);
    ck(cudaMalloc(&ref,nq*ld*2),"ref");
    ck(cudaMalloc(&got,nq*ld*2),"test");
    ck(cudaMemset(ref,0x5a,nq*ld*2),"pad1");
    ck(cudaMemset(got,0x5a,nq*ld*2),"pad2");
    auto call=[&](int mode){
        if(mode){
            if(!k::qsa_prompt_attn_batch_gated(d_q,pl,d_ids,d_steps,cap,s,gates,got,ld,nq,nullptr))std::exit(9);
        }else{
            if(!k::qsa_prompt_attn_batch(d_q,pl,d_ids,d_steps,cap,s,a,nq,nullptr))std::exit(8);
            strata::prefill::gate_attn(a,gates,ref,nq,nullptr,ld);
        }
    };
    call(0);call(1);ck(cudaDeviceSynchronize(),"sync");
    std::vector<uint16_t> v(nq*ld),w(nq*ld);
    ck(cudaMemcpy(v.data(),ref,v.size()*2,cudaMemcpyDeviceToHost),"reference");
    ck(cudaMemcpy(w.data(),got,w.size()*2,cudaMemcpyDeviceToHost),"new");
    int mismatch=0;
    for(size_t i=0;i<v.size();++i)if(v[i]!=w[i])mismatch++;
    double us[2]{};
    cudaEvent_t b,e;ck(cudaEventCreate(&b),"start");ck(cudaEventCreate(&e),"end");
    for(int j=0;j<8;j++)for(int z=0;z<2;z++){
        int mode=(z+j)%2;ck(cudaEventRecord(b),"start");
        for(int t=0;t<reps;t++)call(mode);
        ck(cudaEventRecord(e),"end");ck(cudaEventSynchronize(e),"wait");
        float ms;ck(cudaEventElapsedTime(&ms,b,e),"ms");
        if(j>1)us[mode]+=ms*1000./(6*reps);
    }
    int dev;ck(cudaGetDevice(&dev),"dev");
    printf("%d,%lld,%lld,%d,%lld,%d,%.4f,%.4f\n",dev,(long long)ctx,(long long)nq,ld,(long long)(nq*NH*HD),mismatch,us[0],us[1]);
    fflush(stdout);return 0;
}
}
int main(int argc,char**argv){
 if(argc!=4)return 1;
 ck(cudaSetDevice(atoi(argv[1])),"set");setenv("STRATA_GATE70","1",1);
 return run(1,atoll(argv[2]),atoll(argv[3]),8);
}
