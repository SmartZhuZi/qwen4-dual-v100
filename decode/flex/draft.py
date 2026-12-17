from pathlib import Path
import sys,subprocess,shlex,difflib
src,build=[Path(x).resolve() for x in sys.argv[1:3]]
p='engine/src/core/dflash2.cpp'
s=Path('../tp/draft.cpp').read_text()
z=s.replace('namespace strata::core {',Path('flex.inc').read_text()+'\nnamespace strata::core {',1)
def repl(a,b):
 global z
 assert a in z,a
 z=z.replace(a,b,1)
repl('    if (cs_) cudaStreamSynchronize(cs_);','''    if (cs_) cudaStreamSynchronize(cs_);
    { std::lock_guard<std::mutex> l(heads_lock);heads.erase(this); }''')
a='    if (!bind_raw(embed, hw, head->type(), head_rows, vocab, err)) return false;'
repl(a,a+'''
    if(const char* opt=std::getenv("STRATA_FLEX_ROWS");opt && std::atoi(opt)>0){
        int cap=std::atoi(opt);
        if((cap!=16384 && cap!=32768 && cap!=49152) || head->is_split() || head->on_host() ||
            (head_device>=0 && head_device!=device_) || head->type()!=8 || N_!=2048 ||
            row_bytes!=2176 || vocab.size()!=106299 || vocab_!=248320 || !head->weights()){
            err="flex: this build requires the local full Q8_0 248320-row head";return false;
        }
        auto st=std::make_unique<ShortHead>();
        st->create(device_,cap,(int)vocab_,head->weights(),vocab,hw,cs_);
        std::lock_guard<std::mutex> l(heads_lock);heads[this]=std::move(st);
    }''')
repl('    graph_taps_ = nullptr;','    if(auto st=head_for(this))st->clear();\n    graph_taps_ = nullptr;')
repl('    graph_taps_ = taps;\n    ms_capture', '''    if(!tree_mode_)if(auto st=head_for(this)){
        auto old_w=head_w_;auto old_map=dvocab_;auto old_n=n_dvocab_;
        head_w_=st->w;dvocab_=st->ids;n_dvocab_=st->rows;
        bool ok=true;
        for(int j=0;j<=kRows && ok;++j){
            std::swap(exec_[j],st->graphs[j]);
            if(!exec_[j])ok=capture(j,taps,err);
            std::swap(exec_[j],st->graphs[j]);
        }
        head_w_=old_w;dvocab_=old_map;n_dvocab_=old_n;
        if(!ok)return false;
    }
    graph_taps_ = taps;
    ms_capture''')
i=z.index('bool Dflash2Drafter::begin_request')
j=z.index('    (void) context_wait(err);',i)+len('    (void) context_wait(err);')
z=z[:j]+'''
    if(auto st=head_for(this)){
        const OnDevice od(device_);st->begin(ids,n,cs_);
    }
'''+z[j:]
repl('    if (cudaGraphLaunch(ex, cs_) != cudaSuccess) { err = std::string("dflash2 draft: ")', '''    {
        auto chosen=ex;
        if(!tree_mode_ && !wide){
            if(auto st=head_for(this);st && st->graphs[g_idx] &&
                  st->choose(cur_.hist,pos0,n_new,anchor,cs_)) chosen=st->graphs[g_idx];
        }
        if (cudaGraphLaunch(chosen, cs_) != cudaSuccess) { err = std::string("dflash2 draft: ")''')
repl('    if (timing_) cudaEventRecord(ev_b_, cs_);\n    (void) cudaStreamQuery(cs_);\n    launch_t0_', '    }\n    if (timing_) cudaEventRecord(ev_b_, cs_);\n    (void) cudaStreamQuery(cs_);\n    launch_t0_')
Path('draft.cpp').write_text(z)
Path('flex.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),z.splitlines(True),fromfile='a/'+p,tofile='b/'+p)))
data=(build/'build.ninja').read_text().split('\nbuild CMakeFiles/strata_engine.dir/src/core/dflash2.cpp.o: ',1)[1].split('\n\n',1)[0]
opts=dict((k,shlex.split(v)) for k,v in (line.strip().split(' = ',1) for line in data.splitlines() if ' = ' in line))
subprocess.run(['nice','-n','10','/usr/bin/c++',*opts['DEFINES'],*opts['FLAGS'],*opts['INCLUDES'],'-I'+str((src/p).parent),'-c','draft.cpp','-o','draft.o'],check=True)
