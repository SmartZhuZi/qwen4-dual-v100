"""Relink from existing, trusted Strata build files without changing the build directory."""
from pathlib import Path
import sys,subprocess,shlex,hashlib
build=Path(sys.argv[1]).resolve()
text=(build/'build.ninja').read_text().split('\nbuild strata: ',1)[1].split('\n\n',1)[0]
args={}
for s in text.splitlines()[1:]:
 if ' = ' in s:
  k,v=s.strip().split(' = ',1);args[k]=shlex.split(v)
def link(name,objects):
 out=Path(name).absolute()
 subprocess.run(['/usr/bin/c++',*args['FLAGS'],'CMakeFiles/strata.dir/src/program/generate.cpp.o',*objects,'-o',str(out),*args['LINK_PATH'],*args['LINK_LIBRARIES']],cwd=build,check=True)
 return hashlib.sha256(out.read_bytes()).hexdigest()
base=link('baseline',[])
print('relinked baseline',base)
if base!='72376b40dd3efa4afd1c26cad63623416097365e9cc6b960c5af315f4fa6f236':
 sys.exit('baseline mismatch; check existing QSA object before using this binary')
print('experimental',link('strata-experimental',[str(Path('full.o').absolute())]))
