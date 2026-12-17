from pathlib import Path
import sys,difflib,subprocess,shlex
src,build=[Path(x).resolve() for x in sys.argv[1:3]]
p='engine/src/program/generate.cpp'
s=(src/p).read_text()
anchor='            auto read_part = [&](int64_t a0, int64_t b0, std::string& e) -> bool {\n'
assert s.count(anchor)==1
new=s.replace('namespace {\n','extern void ep_change_placement(bool);\nnamespace {\n',1)
new=new.replace(anchor,anchor+"""                // Long, single-stream prefill reads each matrix repeatedly. Keep
                // the original cache addresses while returning its pages to the reader.
                struct EpReadScope {
                    bool active;
                    explicit EpReadScope(bool on):active(on){ if (active) ep_change_placement(false); }
                    ~EpReadScope(){ if (active) ep_change_placement(true); }
                } ep_scope(b0-a0>=4096 && o.batch==0 && std::getenv("STRATA_EP_LOCAL_READ")!=nullptr);
""")
Path('generate.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),new.splitlines(True),fromfile='a/'+p,tofile='b/'+p)))
Path('generate.cpp').write_text(new)
text=(build/'build.ninja').read_text().split('\nbuild CMakeFiles/strata.dir/src/program/generate.cpp.o: ',1)[1].split('\n\n',1)[0]
opts={}
for line in text.splitlines():
 if ' = ' in line:
  k,v=line.strip().split(' = ',1)
  opts[k]=shlex.split(v)
subprocess.run(['nice','-n','12','/usr/bin/c++',*opts['DEFINES'],*opts['FLAGS'],*opts['INCLUDES'],'-I'+str((src/p).parent),'-c','generate.cpp','-o','local_read.o'],check=True)
