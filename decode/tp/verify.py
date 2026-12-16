from pathlib import Path
import sys,subprocess,shlex,difflib
src,build=[Path(x).resolve() for x in sys.argv[1:3]]
p='engine/src/core/verify.cpp'
s=(src/p).read_text()
a=s.index('namespace strata::core {')
h='''// Private SM70 row parallel experiment, restricted to the captured verifier.
extern void tp_prepare(void*,int);
extern void tp_end(void*);
extern void tp_dispose(void*);
extern void tp_mmvq(int,const void*,const void*,float*,int,int,int,void*);
'''
s1=s[:a]+h+s[a:]
a=s1.index('bool Verifier::capture(int T,')
begin='    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {'
end='    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);'
z=s1[:a].replace('native_mmvq(', '::tp_mmvq(')
assert z.count('::tp_mmvq(')==8
z=z.replace('Verifier::~Verifier() {','Verifier::~Verifier() {\n    ::tp_dispose(this);')
z+=s1[a:].replace(begin,'    ::tp_prepare(this,T);\n'+begin+'\n        ::tp_end(this);',1).replace(end,end+'\n    ::tp_end(this);',1)
Path('verify.cpp').write_text(z)
Path('verify.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),z.splitlines(True),fromfile='a/'+p,tofile='b/'+p)))
data=(build/'build.ninja').read_text().split('\nbuild CMakeFiles/strata_engine.dir/src/core/verify.cpp.o: ',1)[1].split('\n\n',1)[0]
opts=dict((k,shlex.split(v)) for k,v in (line.strip().split(' = ',1) for line in data.splitlines() if ' = ' in line))
subprocess.run(['nice','-n','10','/usr/bin/c++',*opts['DEFINES'],*opts['FLAGS'],*opts['INCLUDES'],'-I'+str((src/p).parent),'-c','verify.cpp','-o','verify.o'],check=True)
