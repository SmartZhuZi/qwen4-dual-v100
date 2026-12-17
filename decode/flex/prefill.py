import sys,shlex,difflib,subprocess
from pathlib import Path
src,build=[Path(x).resolve() for x in sys.argv[1:3]]
p='engine/src/prefill/prefill.cpp'
s=(src/p).read_text()
z=s.replace('#include "strata/prefill/gemm.hpp"', '''#include "strata/prefill/gemm.hpp"
#include "strata/kernels/native_mmvq.hpp"
extern void pair_q8(const void*,const void*,uint16_t*,int,int,void*);
extern void pair_glu(const float*,uint16_t*,int,void*);''')
z=z.replace('bool native_proj(Gemm& gm,',Path('pair.inc').read_text()+'\nbool native_proj(Gemm& gm,',1)
def insert(before,after,call):
 global z
 l=z.index(before)
 e=z.index(after,l)
 z=z[:l]+call+'\n'+z[l:e]+'                    }\n'+z[e:]
insert('                    if (!native_proj(m.gemm, wqkv,', '                    if (!bf16_proj(m.gemm, wa,', '''                    if(loop_on || kva_state_only || !pair_run(m.gemm,wqkv,wg,m.mixed_h,m.qkv,m.z,nullptr,T,0)) {''')
insert('                    if (!native_proj(m.gemm, wk,', '                    // KVA: the query projections', '''                    if(loop_on || !pair_run(m.gemm,wk,wv,m.mixed_h,m.Kc,m.Vc,nullptr,T,1)) {''')
insert('                        if (!native_proj(m.gemm, wsg,','                        if (!native_proj(m.gemm, wsd,','''                        if(loop_on || !pair_run(m.gemm,wsg,wsu,m.mixed_h,m.sgate,m.sup,m.sh_h,T,2)) {''')
i=z.index('                    static const bool kva_gdn_norm =')
j=z.index('                    if ((!kva_state_only',i)
k=z.index('                    if(loop_on || kva_state_only || !pair_run')
assert k<i<j
z=z[:k]+z[i:j]+z[k:i]+z[j:]
Path('prefill.cpp').write_text(z)
Path('prefill.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),z.splitlines(True),fromfile='a/'+p,tofile='b/'+p)))
text=(build/'build.ninja').read_text().split('\nbuild CMakeFiles/strata_prefill.dir/src/prefill/prefill.cpp.o: ',1)[1].split('\n\n',1)[0]
opts=dict((k,shlex.split(v)) for k,v in (line.strip().split(' = ',1) for line in text.splitlines() if ' = ' in line))
subprocess.run(['nice','-n','10','/usr/bin/c++',*opts['DEFINES'],*opts['FLAGS'],*opts['INCLUDES'],'-I'+str((src/p).parent),'-c','prefill.cpp','-o','prefill.o'],check=True)
