import csv
from pathlib import Path
r=list(csv.DictReader(Path('results.csv').open(encoding='utf-8-sig')))
ref={x['case']:x for x in r if x['arm']=='Afullcaplong'}
control={x['case']:x for x in r if x['arm']=='Cfullcaplong'}
rows=[]
for arm in dict.fromkeys(x['arm'] for x in r):
 x=[v for v in r if v['arm']==arm]
 if len(x)!=56:continue
 def total(a,k):return sum(float(v[k]) for v in a)
 rec=dict(arm=arm,total_ms=total(x,'ms'),prompt_ms=total(x,'pp_ms'),wall_s=round(total(x,'seconds'),3))
 for name,b in [('A',ref),('C',control)]:
  diffs=[int(v['ms'])-int(b[v['case']]['ms']) for v in x]
  rec[name+'_slower']=sum(d>0 for d in diffs)
  rec[name+'_wall_change_pct']=round(100*(rec['wall_s']/total(b.values(),'seconds')-1),3)
  rec[name+'_compute_delta_ms']=sum(diffs)
  rec[name+'_slower_cases']=' '.join(v['case'] for v,d in zip(x,diffs) if d>0)
 rows.append(rec)
with open('runtime.csv','w') as f:
 w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
