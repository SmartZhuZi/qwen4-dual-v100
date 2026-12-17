"""Check the measured 40% single-stream generation target, not a microbenchmark."""
import csv,sys
from pathlib import Path
summary=list(csv.DictReader(Path("summary.csv").open(encoding="utf-8-sig")))
detail=list(csv.DictReader(Path("results.csv").open(encoding="utf-8-sig")))
base=summary[0]['arm']
def bycase(a):
 return {x['case']:x for x in detail if x['arm']==a}
ref=bycase(base)
assert len(ref)==56
def total(a,key):
 return next(r for r in summary if r['arm']==a and r['group']==key)
rows=[]
for a in dict.fromkeys(x['arm'] for x in summary):
 if a==base:continue
 test=bycase(a)
 if len(test)!=56:continue
 assert ref.keys()==test.keys()
 def ratio(key):
  x,y=total(a,key),total(base,key)
  return int(x['tokens'])*int(y['ms'])/(int(x['ms'])*int(y['tokens']))
 g,all_cases=ratio('graded'),ratio('all')
 changed=[k for k,v in test.items() if any(s!='True' for field,s in v.items() if field.endswith('_same'))]
 regressed=[k for k,v in test.items() if v['passed']!='True' and ref[k]['passed']=='True']
 ok=not changed and not regressed and min(g,all_cases)>=1.40
 rows.append(dict(arm=a,graded_gain_pct=round(100*(g-1),3),all_gain_pct=round(100*(all_cases-1),3),
     outputs_changed=len(changed),regressed=len(regressed),meets_target=ok))
assert rows
with open("gate.csv","w") as f:
 w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
for x in rows:print(x)
if not any(x['meets_target'] for x in rows):sys.exit(2)
