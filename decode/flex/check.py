"""Recompute public comparisons, including gate and high-effort parity."""
from pathlib import Path
import csv,sys
def rows(fn):return list(csv.DictReader(open(fn+'.csv',encoding='utf-8-sig')))
data=rows('details')
arms=list(dict.fromkeys(r['arm'] for r in data))
assert set(arms)==set(sys.argv[1] if len(sys.argv)>1 else ''.join(arms))
cases={k:[r for r in data if r['arm']==k] for k in arms}
assert len(set(x['case'] for x in cases['A']))==59
summary={(x['arm'],x['group']):x for x in rows('summary')}
def total(r,k):return sum(int(x[k]) for x in r)
def tps(r):return total(r,'tokens')*1000/total(r,'ms')
def close(x,y):assert abs(float(x)-y)<0.00051,(x,y)
for k,rs in cases.items():
 assert len(rs)==59
 for x,b in zip(rs,cases['A']):
  assert x['case']==b['case'] and x['effort']==b['effort'] and x['prompt']==b['prompt']
  assert (x['same']=='True')==(all(x[t+'_same']=='True' for t in ('content','tool_calls','usage','finish','reasoning_hash')) and x['tokens']==b['tokens'])
 for group,l,u in [('graded',0,54),('all',0,56),('high',56,59),('python',54,55),('zh',55,56),('reasoning_low',4,48)]:
  s=summary[k,group];r=rs[l:u]
  assert int(s['windows'])==total(r,'windows') and int(s['tokens'])==total(r,'tokens')
  assert int(s['same'])==sum(x['same']=='True' for x in r)
  assert int(s['passed'])==sum(x['passed']=='True' for x in r)
  close(s['tps'],tps(r))
  close(s['accept_pct'],100*total(r,'accept')/total(r,'attempts'))
  close(s['tokens_window'],total(r,'tokens')/total(r,'windows'))
  close(s['ms_window'],total(r,'ms')/total(r,'windows'))
  for b in 'AP':close(s['vs_'+b],100*(tps(r)/tps(cases[b][l:u])-1))
 assert all(x['effort']=='high' for x in rs[56:])
 print(k,summary[k,'all']['tps'],summary[k,'all']['accept_pct'],summary[k,'high']['passed'],sum(x['same']=='True' for x in rs))
for x in rows('gate'):
 k=x['arm'];r=cases[k]
 ok=all(x['same']=='True' for x in r) and all(x['has_reasoning']=='True' for x in r[56:])
 ok=ok and not any(a['passed']=='True' and b['passed']!='True' for a,b in zip(cases['A'],r))
 ok=ok and all(tps(r[:n])>=1.4*tps(cases['A'][:n]) for n in [54,56])
 assert ok==(x['meets_target']=='True')


for k in arms:
 if k in 'HXYZ':
  assert sum(int(x['compact']) for x in cases[k])>0
  assert all(int(x['compact'])<=int(x['rounds']) for x in cases[k])
for r in rows('hardware'):
 assert int(r['stops'])==0
assert not any(int(x['mismatches']) for x in rows('micro') if x['kernel']=='dequant')
for x in rows('activations'):
 if x['arm'] in 'JXYQZ':
  assert min(int(x[k]) for k in ('gdn','kv','shared'))>0
  assert int(x['merged'])==0
 if x['arm'] in 'QZ':assert int(x['attn_gate'])==1
if 'Q' in arms or 'Z' in arms:
 assert len(rows('gate-tests'))==14 and all(int(x['mismatches'])==0 for x in rows('gate-tests'))
print('validated',len(data),'requests')
