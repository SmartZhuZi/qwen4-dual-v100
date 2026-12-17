import sys,subprocess,shlex,difflib
from pathlib import Path
src,build=map(lambda p:Path(p).resolve(),sys.argv[1:3])
p='engine/src/kernels/cuda/dflash2.cu'
s=(src/p).read_text()
i=s.index('__global__ void select_walk_kernel(')
z=s[:i]+Path('lookahead.cuh').read_text()+'\n'+s[i:]
anchor='        launch_pdl(select_walk_kernel, dim3(1), dim3(32), 0, st, pair_scratch, tok, rows, out_tok, out_prob);'
assert z.count(anchor)==1
z=z.replace(anchor,'''        static const float gamma=[](){
            const char* opt=std::getenv("STRATA_DF2_PREFIX_VALUE");
            const float v=opt?float(std::atof(opt)):0.f;
            if(v>0 && v<=1)std::fprintf(stderr,"df2 prefix value enabled discount %.3f\\n",v);
            return v;
        }();
        if(gamma>0 && gamma<=1 && rows<=7) {
            launch_pdl(df2_prefix_value, dim3(1), dim3(32), 0, st, pair_scratch, tok, rows, out_tok, out_prob,gamma);
        }else{
    '''+anchor+'''
        }''')
Path('dflash2.cu').write_text(z)
Path('selector.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),z.splitlines(True),fromfile='a/'+p,tofile='b/'+p)))
text=(build/'build.ninja').read_text().split('\nbuild CMakeFiles/strata_kernels.dir/src/kernels/cuda/dflash2.cu.o: ',1)[1].split('\n\n',1)[0]
opts=dict((k,shlex.split(v)) for k,v in (line.strip().split(' = ',1) for line in text.splitlines() if ' = ' in line))
subprocess.run(['nice','-n','12','/usr/local/cuda/bin/nvcc',*opts['DEFINES'],*opts['FLAGS'],*opts['INCLUDES'],'-I'+str((src/p).parent),'-c','dflash2.cu','-o','selector.o'],check=True)
sys.argv[1]=str(build)
base=Path('../link.py').read_text().split('base=link(')[0]
exec(base.replace("'CMakeFiles/strata.dir/src/program/generate.cpp.o'",repr(str(Path('controller.o').resolve()))))
sym='_ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l'
objs=['selector.o','../moe/verify.o','../moe/relocate.o','../moe/swap.o','../moe/fast.o','../tp/extended.o','../tp/draft.o','../fast/full.o']
print(link('strata-value',['-Wl,--wrap='+sym,*[str(Path(o).resolve()) for o in objs]]))
