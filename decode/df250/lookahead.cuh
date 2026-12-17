// Single-warp backward pass over the existing top-16 transition scores.
// Keep the probability of the token actually chosen, not the row maximum.
__global__ void df2_prefix_value(const float* pairs,const int32_t* candidates,int rows,
                                 int32_t* out,float* prob,float discount){
    static_assert(kDf2TopK==16);
    __shared__ float future[2][16];
    __shared__ float chosen_p[97];
    __shared__ int action[97];
    pdl_wait();
    int lane=threadIdx.x;
    if(lane<16)future[rows&1][lane]=0;
    __syncwarp();
    for(int pos=rows-1;pos>=0;--pos){
        if(lane<(pos?16:1)){
            int b=pos?1+16*(pos-1)+lane:0;
            const float* scores=pairs+b*16;
            float maximum=scores[0];
            #pragma unroll
            for(int j=1;j<16;j++)maximum=fmaxf(maximum,scores[j]);
            int best=0;
            float denom=0, utility=-1, weight=0;
            #pragma unroll
            for(int j=0;j<16;j++){
                float q=__expf(scores[j]-maximum);
                denom+=q;
                float value=q*(1.f+discount*future[(pos+1)&1][j]);
                if(value>utility){best=j;utility=value;weight=q;}
            }
            action[b]=best;
            chosen_p[b]=weight/denom;
            future[pos&1][lane]=utility/denom;
        }
        __syncwarp();
    }
    if(lane==0){
        int b=0;
        for(int i=0;i<rows;i++){
            int j=action[b];
            out[i]=candidates[16*i+j];
            prob[i]=chosen_p[b];
            b=1+16*i+j;
        }
    }
    __syncwarp();
    pdl_trigger();
}
