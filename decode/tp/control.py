from pathlib import Path
s=Path('extended.cu').read_text()
# Launch exactly the same fixed-K/two-row kernel locally; use only in isolated benchmark.
s+="""
void local2(const void* w,const void* x,float* y,int m,int c,cudaStream_t stream){
#define TRY(C) case C:project<C>(w,x,y,m,m,stream);return
 switch(c){TRY(2);TRY(3);TRY(4);TRY(5);TRY(6);TRY(7);TRY(8);}
#undef TRY
}
"""
Path('control.cu').write_text(s)
b=Path('bench2.cu').read_text()
b=b.replace('int main(int argc','int main(int argc').replace('void tp_end(void*);','void tp_end(void*);\nvoid local2(const void*,const void*,float*,int,int,cudaStream_t);')
b=b.replace('else strata::kernels::native_mmvq(8,w,x,y,2048,m,c,s);','else local2(w,x,y,m,c,s);')
b=b.replace('int rep=quick?3:m>100000?24:160;', 'int rep=quick?3:m>100000?48:160;')
b=b[:b.index(' setenv("STRATA_TP_ROWS"')]+''' setenv("STRATA_TP_ROWS","16",1);test(1,106299,q);
}
'''
Path('odd.cu').write_text(b)
