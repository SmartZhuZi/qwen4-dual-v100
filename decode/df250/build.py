from pathlib import Path
import difflib,subprocess,sys,shlex
src,build=[Path(x).resolve() for x in sys.argv[1:3]]
p='engine/src/program/generate.cpp'
s=Path('../moe/generate.cpp').read_text()
z='#include "controller.hpp"\n'+s
def replace(old,new):
 global z
 assert old in z,old
 z=z.replace(old,new,1)
replace('            bool first_window = true;', '            DfWindow df_window;\n            bool first_window = true;')
a='                        T = strata::spec::choose_window(wr);'
replace(a,a+"""
                        if(req_df2 && draft_on && !first_window && !merged && !gated_proposal && !dfr_lookup &&
                           o.draft_conf>0 && S_mtp>=2 && S_mtp<=8 &&
                           drafts.size()>=size_t(S_mtp-1) && dprob.size()>=size_t(S_mtp-1)){
                            const int width_cap=int(std::min<int64_t>(S_mtp,o.max_context-p));
                            if(width_cap>=2)
                                T=df_window.choose(std::min(T,width_cap),width_cap,dprob.data(),drafts.data(),x);
                        }""")
a='                    if (sfx_on) sfx.append(outv[(size_t) i]);'
pos=z.index('            DfWindow df_window;')
idx=z.index(a,z.index('const bool initial_round = first_window;',pos))
z=z[:idx]+'                    if(req_df2)df_window.verified(outv[(size_t)i]);\n'+z[idx:]
a='                if (df2_trace != nullptr && timed_round) {'
replace(a,"""                if(req_df2 && timed_round && !merged && !from_sfx && chain_n==0 && !win_forced &&
                   !gated_proposal && !eos && produced_n<cap_now())
                    df_window.observe(T,a,dwin_s.data(),std::chrono::duration<double,std::milli>(Clock::now()-round0).count());
"""+a)
a='            std::fprintf(stderr, "strata serve: prompt %lld tokens'
replace(a,'            df_window.report();\n'+a)
Path('generate.cpp').write_text(z)
Path('window.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),z.splitlines(True),fromfile='a/'+p,tofile='b/'+p)))
text=(build/'build.ninja').read_text().split('\nbuild CMakeFiles/strata.dir/src/program/generate.cpp.o: ',1)[1].split('\n\n',1)[0]
opts=dict((k,shlex.split(v)) for k,v in (line.strip().split(' = ',1) for line in text.splitlines() if ' = ' in line))
subprocess.run(['nice','-n','12','/usr/bin/c++',*opts['DEFINES'],*opts['FLAGS'],*opts['INCLUDES'],'-I'+str((src/p).parent),'-c','generate.cpp','-o','controller.o'],check=True)
sys.argv[1]=str(build)
base=Path('../link.py').read_text().split('base=link(')[0]
exec(base.replace("'CMakeFiles/strata.dir/src/program/generate.cpp.o'",repr(str(Path('controller.o').resolve()))))
sym='_ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l'
objs=['../moe/verify.o','../moe/relocate.o','../moe/swap.o','../moe/fast.o','../tp/extended.o','../tp/draft.o','../fast/full.o']
print(link('strata-flow',['-Wl,--wrap='+sym,*[str(Path(o).resolve()) for o in objs]]))
