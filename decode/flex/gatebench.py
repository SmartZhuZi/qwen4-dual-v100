from pathlib import Path
import sys
src=Path(sys.argv[1])
s=(src/'engine/src/kernels/qsa_prompt_attn_parity.cpp').read_text()
s=s[:s.index('    float *d_old =')]
s='#include "strata/prefill/kernels.hpp"\n'+s+Path('gatebench.inc').read_text()
Path('gatebench.cpp').write_text(s)
