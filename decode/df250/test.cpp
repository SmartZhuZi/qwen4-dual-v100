#include "controller.hpp"
#include <cassert>
#include <limits>
int main(){
 int32_t a[7]={10,20,30,40,50,60,70};
 float p[7]={1,1,1,1,1,1,1};
 for(int m=0;m<4;m++){
  DfWindow w;w.mode=m;
  assert(w.choose(3,8,p,a,0)==(m?8:3));
  p[0]=0;assert(w.choose(3,8,p,a,0)==(m?1:3));
  p[0]=std::numeric_limits<float>::quiet_NaN();assert(w.choose(4,8,p,a,0)==4);p[0]=1;
  for(int i=1;i<=8;i++)assert(w.choose(i,i,p,a,0)==i);
  for(int i=1;i<=8;i++){
    int wanted=(m>=2 && i>=7)?i-1:i;
    assert(w.choose(i,i,p,a,0)==wanted);
    w.observe(i,i-1,p,10.0);
  }
 }
 DfWindow w;w.mode=3;
 for(int id:{1,2,3,4,1,2,3,4,1,2,3})w.verified(id);
 p[0]=.1;
 assert(w.choose(1,8,p,a,3)==2 && a[0]==4 && a[1]==20);
 w.observe(2,1,p,11);assert(w.attempted==1&&w.accepted==1);
 DfWindow fresh;fresh.mode=3;a[0]=10;
 assert(fresh.choose(1,8,p,a,3)==1 && a[0]==10);
 DfWindow z;z.mode=2;
 p[0]=.75;
 z.observe(8,0,p,90);assert(z.bin(0,.75).count==1&&z.bin(1,1).count==0&&z.ms[7]==16.8);
 puts("PASS");
}
