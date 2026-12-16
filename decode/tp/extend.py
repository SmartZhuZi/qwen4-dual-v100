from pathlib import Path
s=Path('split.cu').read_text()
s=s.replace('q8part.cuh','q8tail.cuh')
s=s.replace('struct Part {','''__global__ void tp_push_odd(const float* src,float* dst,int rows,int pitch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rows)dst[blockIdx.y*pitch+i]=src[blockIdx.y*rows+i];
}
struct Part {''')
s=s.replace('if(!owner)mode&=1;', 'if(!owner)mode&=9;').replace('if(!(mode&7))','if(!(mode&31))')
s=s.replace('size_t need=0;', '''size_t need=0;
        if(mode&8)need+=size_t(owner?14:16)*9*MiB;
        if(mode&16)need+=112*MiB;''')
s=s.replace('int r=(m==248320?114688:m==8192?3584:1792);','''int r=m==106299?49152:m==248320?114688:m==8192?3584:(bits&8)?4096:1792;''')
s=s.replace('<<<m/2,dim3','<<<(m+1)/2,dim3')
s=s.replace('    project<C>(p.source,x,y,local,p.rows,s);','    if(local)project<C>(p.source,x,y,local,p.rows,s);')
s=s.replace('        tp_push<<<','''        if(p.rows%4)tp_push_odd<<<dim3((p.remote+127)/128,C),128,0,a.side>>>(p.y,y+local,p.remote,p.rows);
        else tp_push<<<''')
s=s.replace('    if(!v || !std::atoi(v) || t<2', '''    const int mask=v?(std::atoi(v)&(t<0?16:15)):0;
    if(t<0)t=-t;
    if(!mask || t<2''').replace('a.setup(std::atoi(v))','a.setup(mask)')
s=s.replace('m==4096 && (a->bits&4)', 'm==4096 && (a->bits&12)').replace('((m==8192', '((m==106299 && (a->bits&16)) || (m==8192')
Path('extended.cu').write_text(s)
p=Path('q8part.cuh').read_text()
assert p.count('w+(row0+i)*B')==1
Path('q8tail.cuh').write_text(p.replace('w+(row0+i)*B','w+((row0+i<n_out)?row0+i:row0)*B'))
s=Path('bench.cu').read_text().replace('tp_prepare(w,c);','tp_prepare(w,m==106299?-c:c);')
s=s[:s.index(' setenv("STRATA_TP_ROWS"')]+''' setenv("STRATA_TP_ROWS","8",1);test(0,4096,q);test(1,4096,q);
 setenv("STRATA_TP_ROWS","16",1);test(1,106299,q);
 setenv("STRATA_TP_ROWS","2",1);test(1,248320,q);
}
'''
Path('bench2.cu').write_text(s.replace('nodes<4','nodes<(m==4096?3:4)'))
s=Path('link.py').read_text().replace("'split.o'","'extended.o','draft.o'").replace("'strata-tp'","'strata-gate'")
Path('link2.py').write_text(s)
