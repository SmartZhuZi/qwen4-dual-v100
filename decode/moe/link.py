from pathlib import Path
import sys
exec(Path('../link.py').read_text().split('base=link(')[0])
sym='_ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l'
objs=['verify.o','expert_cache.o','moe.o','../tp/extended.o','../tp/draft.o','../fast/full.o']
print(link('strata-ep',['-Wl,--wrap='+sym,*[str(Path(o).resolve()) for o in objs]]))
