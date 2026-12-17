from pathlib import Path
import sys,difflib,subprocess,shlex
src,build=[Path(x).resolve() for x in sys.argv[1:3]]
p='engine/src/kernels/cuda/qsa_prompt_attn.cu'
s=(src/p).read_text()
i=s.index('template <int KV_MODE>\n__global__ void __launch_bounds__(THREADS) prompt_attn_v70_kernel')
j=s.index('// Volta sm_70 single-FP16-Q/P',i)
z=s[i:j]
assert 'constexpr int kRB = (G <= 8) ? 1 : 2;' in z
z=z.replace('prompt_attn_v70_kernel','prompt_gate70').replace('float* __restrict__ attn, int cap)', 'const float* __restrict__ gate, uint16_t* __restrict__ dst, int64_t ld, int cap)')
z=z.replace('    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;', '''    gate += ((size_t)qi*n_head+kvh*G)*2*HD;
    dst += (size_t)qi*ld+(size_t)kvh*G*HD;''')
a=z.index('                    *reinterpret_cast<float2*>(attn +')
b=z.index('\n                }',a)
z=z[:a]+'''                    const float2 g=*reinterpret_cast<const float2*>(gate+(2*row+1)*HD+d);
                    float v0=__fmul_rn(acc[rb][nt][i],inv);
                    float v1=__fmul_rn(acc[rb][nt][i+1],inv);
                    float f0=v0*(1.0f/(1.0f+expf(-g.x)));
                    float f1=v1*(1.0f/(1.0f+expf(-g.y)));
                    *reinterpret_cast<ushort2*>(dst+row*HD+d)=make_ushort2(
                        __half_as_ushort(__float2half_rn(f0)),
                        __half_as_ushort(__float2half_rn(f1)));'''+z[b:]
assert 'attn +' not in z and 'prompt_gate70' in z
z+='''static bool launch_gate70(const float* q,const QsaAttnPools& pools,
        const int32_t* ids,const int32_t* steps,int64_t cap,const QsaShapes& s,
        const float* qf,uint16_t* o16,int64_t ld,int64_t nq,cudaStream_t st){
    static thread_local bool ready[2]{};
    int dev=0,major=0,minor=0;
    if(cudaGetDevice(&dev)!=cudaSuccess || dev<0 || dev>=2)return false;
    const int bytes=int(sizeof(Smem70<1>));
    if(!ready[dev]){
        if(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev)!=cudaSuccess ||
           cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev)!=cudaSuccess ||
           major!=7 || minor!=0)return false;
        if(cudaFuncSetAttribute(prompt_gate70<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess){
            cudaGetLastError();return false;
        }
        ready[dev]=true;
    }
    const float scale=1.4426950408889634f/sqrtf(float(HD));
    prompt_gate70<1><<<dim3(unsigned(nq),unsigned(s.n_head_kv)),THREADS,bytes,st>>>(
            q,pools,ids,steps,int(s.n_head_kv),int(s.page_size),scale,qf,o16,ld,int(cap));
    auto e=cudaGetLastError();
    if(e!=cudaSuccess){std::fprintf(stderr,"fused gate error %s\\n",cudaGetErrorString(e));std::abort();}
    return true;
}

'''
s2=s[:j]+z+s[j:]
i=s2.index('bool qsa_prompt_attn_batch_gated(')
j=s2.index('        if (pools.k_pool != nullptr',i)
s2=s2[:j]+'''#if defined(STRATA_PA_VOLTA_BUILD)
        static const bool gate70=[](){auto p=std::getenv("STRATA_GATE70");return p && p[0]=='1';}();
        if(gate70 && n_q<=65535 && s.n_head==16 && s.n_head_kv==2 && s.head_dim==256 &&
           !(ld16&1) && !(uintptr_t(o16)%4) && !(uintptr_t(qf)%8) &&
           pools.k_q && pools.v_q && pools.k_scale && pools.v_scale && !pools.k_q4 && !pools.v_q4 &&
           !qsa_pools_fp8(pools) && !std::getenv("STRATA_QSA_PF_F16Q"))
            return launch_gate70(q,pools,ids,steps,cap,s,qf,o16,ld16,n_q,(cudaStream_t)stream);
#endif
'''+s2[j:]
Path("qsa.cu").write_text(s2)
Path('gate.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),s2.splitlines(True),fromfile='a/'+p,tofile='b/'+p)))
text=(build/'build.ninja').read_text().split('\nbuild CMakeFiles/strata_kernels.dir/src/kernels/cuda/qsa_prompt_attn.cu.o: ',1)[1].split('\n\n',1)[0]
opts=dict((k,shlex.split(v)) for k,v in (line.strip().split(' = ',1) for line in text.splitlines() if ' = ' in line))
subprocess.run(['nice','-n','14','/usr/local/cuda/bin/nvcc',*opts['DEFINES'],*opts['FLAGS'],*opts['INCLUDES'],'-I'+str((src/p).parent),'-c','qsa.cu','-o','qsa.o'],check=True)
sys.argv[1]=str(build)
exec(Path('link.py').read_text().replace("objs=['prefill.o'", "objs=['qsa.o','prefill.o'").replace("'strata-flex'","'strata-gate70'"))
