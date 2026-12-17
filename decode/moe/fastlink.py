from pathlib import Path
import sys
base=Path('../link.py').read_text().split('base=link(')[0]
exec(base.replace("'CMakeFiles/strata.dir/src/program/generate.cpp.o'",repr(str(Path('local_read.o').resolve()))))
sym='_ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l'
objs=['verify.o','relocate.o','swap.o','fast.o','../tp/extended.o','../tp/draft.o','../fast/full.o']
print(link('strata-switch',['-Wl,--wrap='+sym,*[str(Path(o).resolve()) for o in objs]]))
