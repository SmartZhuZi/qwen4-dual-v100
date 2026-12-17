// Called before the second cache has any residents. Both segmented
// allocations were sized locally. Preserve every logical address.
if (ep_wanted) {
    static ExpertCache* first=nullptr;
    int dev=-1; cudaGetDevice(&dev);
    if(seg_!=(64LL<<20) || want<(10ULL<<30)) {
        err="ep requires 64 MiB VMM segments and full caches";return false;
    }
    if(dev==0 && !first) first=this;
    else if(dev==1 && first && first->base_ && first->seg_==seg_) {
        auto& a=*first;
        const auto& v=vmm();
        auto die=[](const char* what){std::fprintf(stderr,"ep initialization failed: %s\n",what);std::abort();};
        // A partially mapped arena is never used, even if the engine would retry a smaller cache.
        for(int d:{0,1}){
            int can=0;
            if(cudaDeviceCanAccessPeer(&can,d,1-d)!=cudaSuccess || !can ||
               cudaSetDevice(d)!=cudaSuccess || cudaDeviceSynchronize()!=cudaSuccess)die("P2P or sync");
        }
        CUmemAccessDesc ac[2]{};
        for(int d:{0,1}){
            ac[d].location.type=CU_MEM_LOCATION_TYPE_DEVICE;
            ac[d].location.id=d;
            ac[d].flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        auto access=[&](CUdeviceptr va){if(v.set_access(va,seg_,ac,2)!=CUDA_SUCCESS)die("peer access");};
        int stripes=128;
        if(auto val=std::getenv("STRATA_EP_SEGMENTS"))stripes=std::clamp(std::atoi(val),2,128);
        if(a.full_bytes()<int64_t(stripes)*seg_+(2LL<<30)||int64_t(want)<int64_t(stripes)*seg_+(2LL<<30))die("tail");
        int moved=0;
        for(int i=0;i<=stripes;i++){
            CUdeviceptr left=(CUdeviceptr)(a.base_+i*seg_);
            CUdeviceptr right=(CUdeviceptr)(base_+i*seg_);
            if(i%2 && i<stripes){
                if(cudaMemcpyPeer((void*)right,1,(void*)left,0,seg_)!=cudaSuccess||
                   cudaDeviceSynchronize()!=cudaSuccess)die("copy");
                if(v.unmap(left,seg_)!=CUDA_SUCCESS||v.unmap(right,seg_)!=CUDA_SUCCESS)die("unmap");
                std::swap(a.segs_[i],segs_[i]);
                if(v.map(left,seg_,0,a.segs_[i],0)!=CUDA_SUCCESS ||
                   v.map(right,seg_,0,segs_[i],0)!=CUDA_SUCCESS)die("map");
                ++moved;
            }
            // Include the following stripe for blobs crossing a boundary.
            access(left);access(right);
        }
        std::fprintf(stderr,"ep VMM paired %d stripes each, %d MiB/side, last %lld/%lld MiB untouched\n",
                     moved,moved*64,(long long)((a.full_bytes()-stripes*seg_)>>20),
                     (long long)((want-stripes*seg_)>>20));
        first=nullptr;
    } else {err="ep requires exactly two stages, 0 then 1";return false;}
}
