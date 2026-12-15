// Each row group packs six inputs next to one another per reduction index.
// All 16 output columns use the original left-to-right FP32 FMA order.
use std::arch::x86_64::*;
#[no_mangle]
pub unsafe extern "C" fn vit_pack6(a:*const f32,lda:usize,rows:usize,k:usize,dst:*mut f32){
    for r in (0..rows/6*6).step_by(6) {
        let out=dst.add(r*k);
        for p in 0..k {
            for i in 0..6 { *out.add(6*p+i)=*a.add((r+i)*lda+p); }
        }
    }
}
#[no_mangle]
#[target_feature(enable="avx2,fma")]
pub unsafe extern "C" fn vit_panel6(a:*const f32,k:usize,r0:usize,m:usize,b:*const f32,p0:usize,kc:usize,c:*mut f32,ldc:usize,init:i32,bias:*const f32){
    for r in (0..m/6*6).step_by(6){
        let y=c.add(r*ldc);
        let x=a.add((r0+r)*k+6*p0);
        let mut t=[_mm256_setzero_ps();12];
        for i in 0..6 {
            for j in 0..2 {
                let v=if init!=0 {_mm256_loadu_ps(y.add(i*ldc+j*8))}else{_mm256_setzero_ps()};
                t[i*2+j]=if init!=1 && !bias.is_null(){_mm256_add_ps(v,_mm256_loadu_ps(bias.add(j*8)))}else{v};
            }
        }
        for p in 0..kc {
            let l=_mm256_loadu_ps(b.add(p*16));
            let h=_mm256_loadu_ps(b.add(p*16+8));
            for i in 0..6 {
                let v=_mm256_set1_ps(*x.add(p*6+i));
                t[i*2]=_mm256_fmadd_ps(v,l,t[i*2]);
                t[i*2+1]=_mm256_fmadd_ps(v,h,t[i*2+1]);
            }
        }
        for i in 0..6 {
            _mm256_storeu_ps(y.add(i*ldc),t[2*i]);
            _mm256_storeu_ps(y.add(i*ldc+8),t[2*i+1]);
        }
    }
}
