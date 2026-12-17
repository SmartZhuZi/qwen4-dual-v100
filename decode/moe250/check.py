"""Public summary-only checks. No source logs or generated text required."""
from pathlib import Path
import csv,sys
def read(name):
 return list(csv.DictReader(Path(name+'.csv').open(encoding='utf-8-sig')))
runs=read('results')
groups={r['arm']:[x for x in runs if x['arm']==r['arm']] for r in runs}
base=groups['Afullcaplong']
assert len(base)==56 and len({r['case'] for r in base})==56
summary={(r['arm'],r['group']):r for r in read('summary')}
gates={r['arm']:r for r in read('gate')}
for a,rows in groups.items():
 assert len(rows)==56
 for r,b in zip(rows,base):
  assert all(r[k]==b[k] for k in ('case','prompt','tokens','passed'))
  assert all(r[k+'_same']=='True' for k in ('content','reasoning_hash','tool_calls','finish','usage')),(a,r['case'])
 assert [r['case'] for r in rows[:-2] if r['passed']=='False']==['ledger0']
 for n,key in [(54,'graded'),(56,'all')]:
  t=sum(int(x['ms']) for x in rows[:n]);tokens=sum(int(x['tokens']) for x in rows[:n])
  rec=summary[a,key]
  assert int(rec['tokens'])==tokens and int(rec['ms'])==t
  assert abs(tokens*1000/t-float(rec['tps']))<0.00051
  if a!='Afullcaplong':
   gain=100*(sum(int(x['ms']) for x in base[:n])/t-1)
   assert abs(gain-float(gates[a][key+'_gain_pct']))<0.00051
 print(a,summary[a,'all']['tps'],summary[a,'all']['over_G_pct'],summary[a,'all']['wall_s'])
for arm in groups:
 if arm[0] in 'AG':continue
 stats=[x for x in read('counters') if x['arm']==arm]
 assert len(stats)==2 and sum(int(x['layers']) for x in stats)==40
 assert all(int(x['offloaded_rows'])>0 for x in stats)
 assert all(int(x['placement_changes'])==6 for x in stats)
assert set(groups)=={a+'fullcaplong' for a in 'AGDFK'}
assert len(runs)==280
assert all(len({r['case'] for r in t})==56 for t in groups.values())
for x in read('hardware'):
 assert int(x['stops'])==int(x['reset_stop']) and int(x['flit60'])<=100
assert len(read('benchmarks'))==960
assert sum(int(x['selected']) for x in read('selection'))==1
if Path('pages.csv').exists():
 p=read('pages')
 assert len(p)==10 and all(int(x['bytes'])>10*2**30 and x['errors']=='0' for x in p)
