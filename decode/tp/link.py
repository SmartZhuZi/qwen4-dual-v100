from pathlib import Path
import sys
exec(Path('../link.py').read_text().split('base=link(')[0])
sym='_ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l'
objs=['verify.o','split.o','../fast/full.o','../decode/decode.o']
print(link('strata-tp',['-Wl,--wrap='+sym,*[str(Path(o).resolve()) for o in objs]]))
