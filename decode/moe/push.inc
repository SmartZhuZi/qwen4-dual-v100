// A single CTA issues both plans. The original FFN consumes local input
// directly. The other card gets a coalesced copy, no remote dependent reads.
__global__ void push_plans(Plan* a,Plan* b,const U64* ptr,const int* gs,const int* ng,
 const int* dest,const int* tok,const int4* x,int cap,U64 arena,int stripes,Meter* count){
 const int i=threadIdx.x;
 __shared__ int left[2];
 const int n=*ng;
 const U64 w=i<n?ptr[i]:0;
 const int start=i<n?gs[i]:0;
 const int len=i<n?gs[i+1]-start:0;
 const U64 stripe=(w-arena)>>26;
 const bool remote=(stripe<(U64)stripes) && (stripe&1);
 for(int j=i;j<cap*18;j+=blockDim.x)b->activation[j]=x[j];
 int acc=i<n ? ((1+(len<<8))<<(remote?16:0)):0;
 if(i<64){
  #pragma unroll
  for(int j=1;j<32;j*=2){
   int v=__shfl_up_sync(0xffffffff,acc,j);
   if((i&31)>=j)acc+=v;
  }
  if(i==31)left[0]=acc;
 }
 __syncthreads();
 if(i>=64)return;
 if(i>=32)acc+=left[0];
 if(i==63){
  int n0=acc&255, n1=(acc>>16)&255, e0=(acc>>8)&255,e1=acc>>24;
  a->ng=n0;a->entries=e0;a->start[n0]=e0;
  b->ng=n1;b->entries=e1;b->start[n1]=e1;
  if(count){atomicAdd(&count->windows,1ull);atomicAdd(&count->entries,(U64)e1);atomicAdd(&count->groups,(U64)n1);}
 }
 if(i>=n)return;
 Plan* out=remote?b:a;
 int v=remote?(acc>>16):(acc&65535);
 int slot=(v&255)-1, pos=(v>>8)-len;
 out->ptr[slot]=w;out->start[slot]=pos;
 for(int j=0;j<len;j++){
  int d=dest[start+j];
  out->tok[pos+j]=tok[start+j];out->dest[pos+j]=remote?pos+j:d;
  if(remote)out->back[pos+j]=d;
 }
}
