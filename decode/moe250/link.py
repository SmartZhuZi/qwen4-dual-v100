from pathlib import Path
import sys
exec(Path('../link.py').read_text().split('base=link(')[0].replace("'CMakeFiles/strata.dir/src/program/generate.cpp.o'",repr(str(Path('../moe/local_read.o').resolve()))))
sym='_ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l'
objects=['../moe/verify.o','../moe/relocate.o','../moe/swap.o','k.o','../tp/extended.o','../tp/draft.o','../fast/full.o']
print(link('strata-k',['-Wl,--wrap='+sym,*[str(Path(o).resolve()) for o in objects]]))
