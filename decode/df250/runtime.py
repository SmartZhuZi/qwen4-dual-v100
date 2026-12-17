import csv
from pathlib import Path
r=list(csv.DictReader(Path('details.csv').open(encoding='utf-8-sig')))
ref={x['case']:x for x in r if x['arm']=='A'}
control={x['case']:x for x in r if x['arm']=='D'}
ref=dict(list(ref.items())[:56])
control=dict(list(control.items())[:56])
rows=[]
for arm in dict.fromkeys(x['arm'] for x in r):
 x=[v for v in r if v["arm"]==arm]
 assert len(x)==59
 x=x[:56]
 def total(a,k):return sum(float(v[k]) for v in a)
 rec=dict(arm=arm,total_ms=total(x,'ms'),prompt_ms=total(x,'pp_ms'),wall_s=round(total(x,'seconds'),3))
 for name,b in [('A',ref),('D',control)]:
  diffs=[int(v['ms'])-int(b[v['case']]['ms']) for v in x]
  rec[name+'_slower']=sum(d>0 for d in diffs)
  rec[name+'_wall_change_pct']=round(100*(rec['wall_s']/total(b.values(),'seconds')-1),3)
  rec[name+'_compute_delta_ms']=sum(diffs)
  rec[name+'_slower_cases']=' '.join(v['case'] for v,d in zip(x,diffs) if d>0)
 rows.append(rec)
with open('runtime.csv','w') as f:
 w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
