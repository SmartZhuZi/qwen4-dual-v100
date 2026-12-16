from pathlib import Path
import sys,difflib
base=Path(sys.argv[1])/'engine/src/kernels/cuda/native_mmvq.cu'
s=base.read_text()
at=s.index('template<typename F, int NCOLS>\nvoid launch_multi_n(')
# Reuse the compiler-visible TSUM epilogue exactly, including the lane permutation.
ep=s[s.index('    __shared__ float partial[NW - 1',s.index('void native_mmvq_multi_kernel(')):]
ep=ep[:ep.index('\n}')+2]
new=s[:at]+Path('unroll.cuh').read_text().replace('// TS_EPILOGUE',ep)+'\n'+s[at:]
hook='    if (b6_launch<F, NCOLS>'
assert new.count(hook)==1
new=new.replace(hook,'    if (q8_fixed_dispatch<F, NCOLS>(w, x, y, n_in, n_out, s)) return;\n'+hook)
Path('native_mmvq.cu').write_text(new)
Path('q8-fixed.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),new.splitlines(True),fromfile='a/engine/src/kernels/cuda/native_mmvq.cu',tofile='b/engine/src/kernels/cuda/native_mmvq.cu')))
