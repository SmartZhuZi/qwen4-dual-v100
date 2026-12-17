from pathlib import Path
s=Path('../decode/bench.cu').read_text().split(' puts("window')[0].replace('if(argc!=5)return 1;', '''if(argc!=7)return 1;
 const int owner=atoi(argv[5]),type=atoi(argv[6]);
 CK(cudaSetDevice(1-owner));CK(cudaFree(nullptr));CK(cudaSetDevice(owner));CK(cudaFree(nullptr));
 setenv("STRATA_RD32_DECODE","11",1);
 setenv("STRATA_EP","1",1);''').replace('layout(13,14,D,H)','layout(type,14,D,H)')
s=s.replace('int main(','''#include <cuda.h>
void ep_prepare(void*,int,const void*);
void ep_dispose(void*);
void ep_end();
#define DR(x) do{auto code=(x);if(code!=CUDA_SUCCESS){fprintf(stderr,"driver line %d code %d\\n",__LINE__,(int)code);exit(6);}}while(0)
int main(''')
Path('micro.cu').write_text(s+Path('micro.inc').read_text())
