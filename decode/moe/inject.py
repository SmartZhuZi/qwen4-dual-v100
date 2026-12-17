from pathlib import Path
p=Path('../decode/decode.cu').read_text()
a=p.index('extern "C" void new_group(PARAMS){')
p=p[:a]+Path('expert.inc').read_text()+p[a:]
old=' dispatch(mode,PASS);'
assert p.count(old)==1
p=p.replace(old,''' if(auto st=expert_parallel::active;st && !grid && g==n && n>0 && n<=64 && n%8==0 &&
    L.n_embd==2048 && L.n_ff==512 && !L.gu_nib && !L.tail_off && !L.had_block)
   return expert_parallel::run(*st,mode,PASS);
 dispatch(mode,PASS);''')
Path('moe.cu').write_text(p)
