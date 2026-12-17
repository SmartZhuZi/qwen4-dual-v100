        if(std::getenv("STRATA_EP_LOCAL_READ")) {
            // This fixed-size benchmark has one pair of arenas, never resized.
            // The callback is cleared on either cache's close.
            ep_left=&a;ep_right=this;
            ep_flip=[this,&a,stripes,dev,striped=true](bool target) mutable {
                if(target==striped)return;
                auto start=std::chrono::steady_clock::now();
                auto fail=[](const char* op){std::fprintf(stderr,"ep transfer error: %s\n",op);std::abort();};
                const auto& v=vmm();
                int orig=-1;if(cudaGetDevice(&orig)!=cudaSuccess)fail("get device");
                for(int id:{1,0})if(cudaSetDevice(id)!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess)fail("drain");
                // Both addresses still refer to their old backing. Exchange
                // contents first, then transfer ownership of the handles.
                ep_swap_pages(a.base_,base_,stripes/2);
                if(cudaDeviceSynchronize()!=cudaSuccess)fail("swap");
                CUmemAccessDesc ac[2]{};
                for(int d:{0,1}){
                    ac[d].location.type=CU_MEM_LOCATION_TYPE_DEVICE;
                    ac[d].location.id=d;
                    ac[d].flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                }
                for(int i=1;i<stripes;i+=2){
                    CUdeviceptr l=(CUdeviceptr)(a.base_+i*seg_),r=(CUdeviceptr)(base_+i*seg_);
                    if(v.unmap(l,seg_)!=CUDA_SUCCESS||v.unmap(r,seg_)!=CUDA_SUCCESS)fail("unmap");
                    std::swap(a.segs_[i],segs_[i]);
                    if(v.map(l,seg_,0,a.segs_[i],0)!=CUDA_SUCCESS || v.map(r,seg_,0,segs_[i],0)!=CUDA_SUCCESS ||
                       v.set_access(l,seg_,ac,2)!=CUDA_SUCCESS || v.set_access(r,seg_,ac,2)!=CUDA_SUCCESS)fail("map");
                }
                if(cudaSetDevice(orig)!=cudaSuccess)fail("restore");
                striped=target;
                std::fprintf(stderr,"ep placement %s %.2f ms\n",target?"split":"local",
                    std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
            };
        }
