from pathlib import Path
import sys
base=Path('../link.py').read_text().split('base=link(')[0]
exec(base.replace("'CMakeFiles/strata.dir/src/program/generate.cpp.o'",repr(str(Path('../df250/controller.o').resolve()))))
sym='_ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l'
objs=['prefill.o','draft.o','pair.o','../moe/verify.o','../moe/relocate.o','../moe/swap.o','../moe/fast.o','../tp/extended.o','../fast/full.o']
print(link('strata-flex',['-Wl,--wrap='+sym,*[str(Path(o).resolve()) for o in objs]]))
