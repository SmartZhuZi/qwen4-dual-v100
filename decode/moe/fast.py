from pathlib import Path
s=Path('moe.cu').read_text()
s=s.replace('void run(State& st,int mode,PARAMS){',Path('push.inc').read_text()+'\nvoid run(State& st,int mode,PARAMS){')
s=s.replace(' EP_CHECK(cudaEventRecord(st.fork,s));\n auto a=st.a;\n split_plan<false>', ''' auto a=st.a;
 if(st.mode==2)push_plans<<<1,256,0,s>>>(a,st.b,ptr,starts,ng,dest,tok,(const int4*)x,cap,st.base,st.stripes,st.count);
 EP_CHECK(cudaEventRecord(st.fork,s));
 if(st.mode!=2)split_plan<false>''')
s=s.replace('  split_plan<true>','  if(st.mode!=2)split_plan<true>')
s=s.replace('EP_CHECK(cudaMalloc(&count,sizeof(Meter)));EP_CHECK(cudaMemsetAsync(count,0,sizeof(Meter),aux));EP_CHECK(cudaStreamSynchronize(aux));','''Device c(mode==2?owner:peer);
   EP_CHECK(cudaMalloc(&count,sizeof(Meter)));EP_CHECK(cudaMemset(count,0,sizeof(Meter)));''')
s=s.replace('if(count){\n   Meter h{};', 'if(count){\n   Device c(mode==2?owner:peer);Meter h{};')
s=s.replace('EP_CHECK(cudaMalloc(&a,sizeof(Plan)));','''EP_CHECK(cudaMalloc(&a,sizeof(Plan)));
  auto e=cudaDeviceEnablePeerAccess(peer,0);
  if(e==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();else EP_CHECK(e);''')
s=s.replace(' __shared__ int total;','').replace('  if(i==63)total=s;','')
Path('fast.cu').write_text(s)
s=Path('micro.cu').read_text().replace('setenv("STRATA_EP","1",1)','setenv("STRATA_EP","2",1)').replace('cnt<7','cnt<6')
Path('fastmicro.cu').write_text(s)
