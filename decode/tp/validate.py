"""Check integrity of complete A/B runs and ensure requested branches were captured."""
from pathlib import Path
import csv,sys,re
from collections import defaultdict
def read(f):
 return list(csv.DictReader(open(f,encoding='utf-8-sig')))
rows=read('results.csv')
groups=defaultdict(list)
for r in rows:groups[r['arm']].append(r)
ref=groups['Afullcaplong']
assert len(ref)==56
for arm,g in groups.items():
 if len(g)!=56:continue
 for x,y in zip(ref,g):
  assert all(x[k]==y[k] for k in ['case','tokens','prompt','passed']), (arm,x['case'])
  assert all(y[k]=='True' for k in y if k.endswith('_same')),(arm,y['case'])
 assert sum(x['passed']=='True' for x in g[:-2])==53
 assert [x['case'] for x in g if x['passed']=='False']==['ledger0']
 if arm[0] in 'AC':continue
 captures=[x for x in read('captures.csv') if x['arm']==arm]
 required={'T':[(0,21),(1,34)],'H':[(1,1)],'X':[(0,21),(1,34),(1,1)],'E':[(1,1)],'G':[(0,16),(1,15),(1,1)]}[arm[0]]
 log=Path('engine-'+arm+'.log').read_text()
 assert 'tp declined' not in log
 for d,n in required:
  assert any(int(x['owner'])==d and int(x['splits'])==n for x in captures),(arm,d,n)
 if arm[0] in 'XGE':assert ('helper=0 mask=16 ' in log and any(int(x['splits'])==1 and 90000<int(x['used_kib'])<120000 for x in captures))
 print(arm, 'scores, output, captures OK')
