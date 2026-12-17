"""Seppia d1d7b4f Qwen4 KV allocation estimate. No model, no network."""
import csv, math
from pathlib import Path
root=Path(__file__).resolve().parent
def estimate(n,kind):
    layers,heads,d=10,2,256
    h=d//128
    idx=layers*((n+3)//4*128+4*128*4)
    ring=backup=0
    if kind=='fp8':
        kv=layers*heads*2*n*d
    else:
        k,v={'seal4':(4,4),'seal42':(4,2),'seal3':(3,3),'seal2':(2,2)}[kind]
        block=2*(k+v)*d+64*h+144*h
        kv=layers*heads*((n+15)//16)*block
        ring=layers*heads*2*(128+256)*d*2
        backup=layers*heads*2*256*d*2
    return [kv,idx,ring,backup,kv+idx+ring+backup]
with (root/'kv.csv').open('w') as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(['ctx','seppia_format','kv_aux_bytes','index_bytes','bf16_fixed_bytes','checkpoint_bytes','estimate_bytes','estimate_GiB','saving_vs_fp8_pct'])
    for n in [20480,15084,83167,242702,262144,524288,974063,1048576]:
        for kind in ('fp8','seal4','seal42','seal3','seal2'):
            fields=estimate(n,kind)
            w.writerow([n,kind,*fields,round(fields[-1]/2**30,5),round(100*(1-fields[-1]/estimate(n,'fp8')[-1]),3)])
assert estimate(1048576,'fp8')[0]==10*2**30
assert estimate(1048576,'seal2')[0]==3080*1048576
assert estimate(1048576,'seal3')==estimate(1048576,'seal42')
with (root.parent.parent/'decode/df250/summary.csv').open(encoding='utf-8-sig') as f:
    a={x['arm']:x for x in csv.DictReader(f) if x['group']=='all'}
rate=lambda x: 1000*int(x['tokens'])/int(x['ms'])
p=a['P'];goal=1.4*rate(a['A'])
window_ms=int(p['ms'])/int(p['windows']);productivity=int(p['tokens'])/int(p['windows'])
print('goal, baseline P, zero draft counterfactual, required tokens/window, required ms/window')
print([round(v,4) for v in (goal,rate(p),productivity*1000/(window_ms-float(p['draft_ms'])),goal*window_ms/1000,productivity*1000/goal)])
