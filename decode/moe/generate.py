from pathlib import Path
import sys,subprocess,shlex,difflib
src,build=[Path(x).resolve() for x in sys.argv[1:3]]
def compile_obj(unit,orig,new):
 p='engine/src/core/'+unit+'.cpp'
 Path(unit+'.cpp').write_text(new)
 Path(unit+'.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),new.splitlines(True),fromfile='a/'+p,tofile='b/'+p)))
 data=(build/'build.ninja').read_text().split('\nbuild CMakeFiles/strata_engine.dir/src/core/'+unit+'.cpp.o: ',1)[1].split('\n\n',1)[0]
 opts=dict((k,shlex.split(v)) for k,v in (line.strip().split(' = ',1) for line in data.splitlines() if ' = ' in line))
 subprocess.run(['nice','-n','10','/usr/bin/c++',*opts['DEFINES'],*opts['FLAGS'],*opts['INCLUDES'],'-I'+str((src/p).parent),'-c',unit+'.cpp','-o',unit+'.o'],check=True)
s=(src/'engine/src/core/expert_cache.cpp').read_text()
a='    const uint64_t want = (uint64_t) n_slots * (uint64_t) blob_bytes;'
b='    // Zeroed so a slot read'
assert s.count(a)==s.count(b)==1
z=s.replace(a,a+"""
    const bool ep_wanted=std::getenv("STRATA_EP") && std::atoi(std::getenv("STRATA_EP"))>0 &&
        n_layers==40 && n_expert==256 && blob_bytes==1 && want>(10ULL<<30);
    if(ep_wanted) {
        if(seg_req_!=0){err="expert sharding requires fixed cache";return false;}
        seg_req_=64LL<<20;
    }
""").replace(b,Path('pair.inc').read_text()+b)
compile_obj("expert_cache",s,z)
s=Path('../tp/verify.cpp').read_text()
z=s.replace('extern void tp_prepare','extern void ep_prepare(void*,int,const void*);\nextern void ep_dispose(void*);\nextern void ep_end();\nextern void tp_prepare',1)
z=z.replace('::tp_prepare(this,T);','::tp_prepare(this,T);\n    ::ep_prepare(this,T,ar_on()?hits_.cache_base:nullptr);')
z=z.replace('::tp_end(this);','::ep_end(); ::tp_end(this);').replace('::tp_dispose(this);','::ep_dispose(this); ::tp_dispose(this);')
assert z.count('::ep_')==4
compile_obj('verify',s,z)
