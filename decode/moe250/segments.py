"""Use only public per-case counters to compare similar workloads."""
import csv
from collections import defaultdict
d=defaultdict(list)
for r in csv.DictReader(open('results.csv',encoding='utf-8-sig')):
 d[r['arm'][0]].append(r)
groups={'code_tools':slice(0,4),'reasoning':slice(4,48),'retrieval':slice(48,50),
        'vision':slice(50,53),'retrieval242k':slice(53,54),'generation1536':slice(54,56)}
assert all(len(rs)==56 for rs in d.values())
for rs in d.values():
 assert all(x['case'].startswith('needle') for x in rs[48:50]+rs[53:54])
 assert all(x['case'].startswith('vision') for x in rs[50:53])
def total(rows,key):return sum(float(x[key]) for x in rows)
out=[]
for name,part in groups.items():
 b=d['G'][part]
 for arm,rs in d.items():
  x=rs[part]
  assert [(v['case'],v['tokens']) for v in x]==[(v['case'],v['tokens']) for v in b]
  out.append(dict(group=name,arm=arm,count=len(x),generation_tps=round(total(x,'tokens')*1000/total(x,'ms'),3),
     wall_s=round(total(x,'seconds'),3),gen_saved_ms_vs_G=int(total(b,'ms')-total(x,'ms')),
     read_saved_ms_vs_G=int(total(b,'pp_ms')-total(x,'pp_ms')),wall_saved_s_vs_G=round(total(b,'seconds')-total(x,'seconds'),3)))
with open('segments.csv','w') as f:
 w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
