 constexpr size_t seg=64ull<<20;
 CUdeviceptr va;CUmemGenericAllocationHandle handles[8];
 DR(cuMemAddressReserve(&va,8*seg,0,0,0));
 CUmemAccessDesc ad[2]{};
 for(int i=0;i<2;i++){
  ad[i].location.type=CU_MEM_LOCATION_TYPE_DEVICE;ad[i].location.id=i;ad[i].flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
 }
 for(int i=0;i<8;i++){
  CUmemAllocationProp prop{};
  prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;prop.location.id=owner^(i%2);
  DR(cuMemCreate(&handles[i],seg,&prop,0));DR(cuMemMap(va+i*seg,seg,0,handles[i],0));
  DR(cuMemSetAccess(va+i*seg,seg,ad,2));
 }
 std::vector<unsigned long long> choices[2];
 for(int d=0;d<2;d++)for(int i=0;i<64;i++){
  auto p=(unsigned long long)(va+seg*(2*(i/16)+d)+(i%16)*L.bytes);
  choices[d].push_back(p);
  CK(cudaMemcpy((void*)p,W+i*L.bytes,L.bytes,cudaMemcpyDeviceToDevice));
 }
 auto p2=upload(ptr);cudaStream_t cs;CK(cudaStreamCreateWithFlags(&cs,cudaStreamNonBlocking));
 for(int n=1;n<=8;n++){
  int cap=n*8;
  cudaGraphExec_t exec[2]{};
  for(int k=0;k<2;k++){
   if(k)ep_prepare(W,n,(void*)va);
   CK(cudaStreamBeginCapture(cs,cudaStreamCaptureModeThreadLocal));
   native_expert_grouped(L,k?p2:P,start,groups,dst,tok,cap,cap,X,scratch,y,cs,0);
   cudaGraph_t graph;CK(cudaStreamEndCapture(cs,&graph));if(k)ep_end();
   size_t cnt=0;CK(cudaGraphGetNodes(graph,nullptr,&cnt));if(k&&cnt<7){fprintf(stderr,"missing ep graph nodes %zu\n",cnt);return 12;}
   CK(cudaGraphInstantiateWithFlags(&exec[k],graph,cudaGraphInstantiateFlagUseNodePriority));CK(cudaGraphDestroy(graph));
  }
  for(int pat=0;pat<5;pat++){
   std::vector<int> sp{0},ix,tx;
   for(int i=0;i<cap;){
    int c=std::min({cap-i,n,pat==1?1+int(rng()%3):pat==2?n:1});
    for(int j=0;j<c;j++){tx.push_back((i+j)%n);ix.push_back(i+j);}i+=c;sp.push_back(i);
   }
   int ng=sp.size()-1;
   std::shuffle(ix.begin(),ix.end(),rng);
   std::vector<unsigned long long> remote(ng);int moved=0;
   for(int i=0;i<ng;i++){
    int d=pat==3?0:pat==4?1:pat==1?(i%4==0):i%2;
    remote[i]=choices[d][i];if(d)moved+=sp[i+1]-sp[i];
   }
   CK(cudaMemcpy(p2,remote.data(),ng*8,cudaMemcpyHostToDevice));
   CK(cudaMemcpy(groups,&ng,4,cudaMemcpyHostToDevice));CK(cudaMemcpy(start,sp.data(),(ng+1)*4,cudaMemcpyHostToDevice));
   CK(cudaMemcpy(tok,tx.data(),cap*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(dst,ix.data(),cap*4,cudaMemcpyHostToDevice));
   std::vector<float> ref(cap*D),out(cap*D);
   for(int i=0;i<2;i++){
    CK(cudaMemsetAsync(y,255-i,cap*D*4,cs));CK(cudaGraphLaunch(exec[i],cs));CK(cudaStreamSynchronize(cs));
    CK(cudaMemcpy(out.data(),y,cap*D*4,cudaMemcpyDeviceToHost));if(!i)ref=out;
    else if(memcmp(out.data(),ref.data(),cap*D*4)){fprintf(stderr,"mismatch owner=%d ty=%d n=%d pat=%d\n",owner,type,n,pat);return 9;}
    for(float v:out)if(!std::isfinite(v))return 7;
   }
   std::vector<double> t[2];
   for(int rep=0;rep<6;rep++)for(int j=0;j<2;j++){
    int k=(rep+j)%2;CK(cudaEventRecord(t0,cs));for(int it=0;it<18;it++)CK(cudaGraphLaunch(exec[k],cs));
    CK(cudaEventRecord(t1,cs));CK(cudaEventSynchronize(t1));float ms;CK(cudaEventElapsedTime(&ms,t0,t1));
    if(rep)t[k].push_back(ms*1000./18);
   }
   for(auto& v:t)std::sort(v.begin(),v.end());
   printf("%d,%d,%d,%d,%d,%d,%d,%.4f,%.4f\n",owner,type,n,pat,ng,moved,cap*D,t[0][2],t[1][2]);fflush(stdout);
  }
  for(auto e:exec)CK(cudaGraphExecDestroy(e));
 }
 ep_dispose(W);
 for(int i=0;i<8;i++){DR(cuMemUnmap(va+i*seg,seg));DR(cuMemRelease(handles[i]));}
 DR(cuMemAddressFree(va,8*seg));
}
