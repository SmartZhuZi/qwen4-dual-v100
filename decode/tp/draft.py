from pathlib import Path
import sys,subprocess,shlex,difflib
src,build=[Path(x).resolve() for x in sys.argv[1:3]]
p='engine/src/core/dflash2.cpp'
s=(src/p).read_text()
h='''extern void tp_prepare(void*,int);
extern void tp_end(void*);
extern void tp_dispose(void*);
extern void tp_mmvq(int,const void*,const void*,float*,int,int,int,void*);
'''
i=s.index('namespace strata::core {')
new=s[:i]+h+s[i:]
new=new.replace('Dflash2Drafter::~Dflash2Drafter() {','Dflash2Drafter::~Dflash2Drafter() {\n    ::tp_dispose(this);')
new=new.replace('native_mmvq(head_type_, head_w_', '::tp_mmvq(head_type_, head_w_')
new=new.replace('    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture";','    ::tp_prepare(this,-ndraft_);\n    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { ::tp_end(this); err = "dflash2: begin capture";')
new=new.replace('cudaError_t ce = cudaStreamEndCapture(cs_, &graph);','cudaError_t ce = cudaStreamEndCapture(cs_, &graph);\n    ::tp_end(this);')
assert new.count('::tp_')==5
Path('draft.cpp').write_text(new)
Path('draft.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),new.splitlines(True),fromfile='a/'+p,tofile='b/'+p)))
data=(build/'build.ninja').read_text().split('\nbuild CMakeFiles/strata_engine.dir/src/core/dflash2.cpp.o: ',1)[1].split('\n\n',1)[0]
opts=dict((k,shlex.split(v)) for k,v in (line.strip().split(' = ',1) for line in data.splitlines() if ' = ' in line))
subprocess.run(['nice','-n','10','/usr/bin/c++',*opts['DEFINES'],*opts['FLAGS'],*opts['INCLUDES'],'-I'+str((src/p).parent),'-c','draft.cpp','-o','draft.o'],check=True)
