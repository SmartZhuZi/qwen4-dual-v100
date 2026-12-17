"""Derive two opt-in V100 kernels from the verified Q5_K / Q6_K exact path."""
from pathlib import Path
s=Path('../moe/fast.cu').read_text()
k=s.index('template<int NT,int NR>\n__global__ void __launch_bounds__(NT) down32')
end=s.index('} } // close anonymous',k)
down=s[k:end]
assert down.count('Y[dst[i+j]*2048+r+t*(NT/32)]=s[j][t];')==1
# Keep the exact DP4A and warp tree; collect final floats, never partial sums.
down=down.replace('down32(', 'down_peer(').replace('    __shared__ int storage','    __shared__ float rows[4][32];\n    __shared__ int storage')
down=down.replace('Y[dst[i+j]*2048+r+t*(NT/32)]=s[j][t];','rows[j][row+t*(NT/32)]=s[j][t];')
tail='''        __syncthreads();
        if(warp<n) Y[dst[i+warp]*2048+blockIdx.x*32+lane]=rows[warp][lane];
'''
i=down.rindex('    }\n}')
down=down[:i]+tail+down[i:]
s=s[:end]+down+s[end:]
# An optional reduced grid strides over overflow groups. All CTA threads
# take the same branch. A final barrier protects shared memory on reuse.
def stride(k):
 src=s[s.index('__global__ void __launch_bounds__(NT) '+k+'('):]
 src=src[:src.index('\n}')+2]
 src=src.replace(k+'(',k+'_loop(')
 src=src.replace('int g=blockIdx.y;if(g>=*ng)return;', 'for(int g=blockIdx.y;g<*ng;g+=gridDim.y){')
 src=src.replace('if(first>=end)return;','if(first>=end)continue;')
 return src[:-1]+'''    if(g+gridDim.y<*ng)__syncthreads();
    }
}
'''
i=s.index('} } // close anonymous')
s=s[:i]+'template<int NT,bool REG>\n'+stride('gu32')+'template<int NT,int NR>\n'+stride('down_peer')+s[i:]
insert='''  // Mode 11 is the verified 256-thread gate and 2-row-per-warp down path.
  const bool supported=mode==11 && L.gu_type==13 && L.d_type==14 &&
    L.gu_row==1408 && L.d_row==420 && L.up_off==720896 && L.down_off==1441792 &&
    !L.gu_nib && !L.had_block && !L.tail_off;
  static const int fused=[](){auto e=getenv("STRATA_EP_STORE");return e?atoi(e):0;}();
  if(supported && (fused==1 || fused==2)){
   auto h=(block_q8_1*)((char*)st.other_scratch+3*n*512*4);
   auto in=(const block_q8_1*)b->activation;
   if(fused==2){
    const int blocks=(cap+1)/2;
    gu32_loop<256,true><<<dim3(16,blocks),256,0,st.aux>>>(b->ptr,b->start,&b->ng,b->tok,in,h);
    down_peer_loop<256,2><<<dim3(64,blocks),256,0,st.aux>>>(b->ptr,b->start,&b->ng,b->back,h,y);
   }else{
    gu32<256,true><<<dim3(16,cap),256,0,st.aux>>>(b->ptr,b->start,&b->ng,b->tok,in,h);
    down_peer<256,2><<<dim3(64,cap),256,0,st.aux>>>(b->ptr,b->start,&b->ng,b->back,h,y);
   }
   static thread_local int reported=0;
   if(++reported<=2)fprintf(stderr,"ep direct store mode=%d owner=%d width=%d\\n",fused,st.owner,cap/8);
  }else{
'''
i=s.index('  dispatch(mode,L,b->ptr')
j=s.index('  EP_CHECK(cudaPeekAtLastError()',i)
s=s[:i]+insert+s[i:j]+'  }\n'+s[j:]
Path('k.cu').write_text(s)
b=Path('../moe/fastmicro.cu').read_text()
assert 'cnt<6' in b
# gu/down on each GPU plus one plan kernel.
b=b.replace('cnt<6','cnt<5')
Path('kmicro.cu').write_text(b)
s=Path('../moe/fastmicro.sh').read_text().replace('./fastmicro','./kmicro')
Path('kmicro.sh').write_text(s)
