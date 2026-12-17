import sys,os,csv,json,re,math,statistics
from pathlib import Path
def load(name):
 rows=[json.loads(line) for line in open('result-'+name+'.jsonl')]
 log=Path('engine-'+name+'.log').read_text(errors='replace')
 data=re.findall(r'prompt (\d+) tokens = (\d+) reused .*? read in (\d+) ms .*?, (\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)',log)
 assert len(data)==len(rows)+2,(name,len(data),len(rows))
 assert '100% of the experts resident' in log
 assert len(rows)==(7 if name.endswith('mini') else 56)
 for r,t in zip(rows,data[2:]):
  assert not r.get('error') and r['usage']['prompt_tokens']==int(t[0]) and int(t[1])==0
  r.update(prompt=int(t[0]),pp_ms=int(t[2]),tokens=int(t[3]),ms=int(t[4]),speed=float(t[5]),accept=int(t[6]),attempts=int(t[7]))
 return rows
def metrics(r):
 n=sum(x['tokens'] for x in r);ms=sum(x['ms'] for x in r)
 return dict(n=len(r),passed=sum(x['quality']['ok'] for x in r),tokens=n,ms=ms,tps=round(n*1000/ms,3),stream_tps=round(sum(x['usage']['completion_tokens']-1 for x in r)/sum(x['stream_decode_seconds'] for x in r),3),wall_s=round(sum(x['seconds'] for x in r),3),accept_pct=round(100*sum(x['accept'] for x in r)/sum(x['attempts'] for x in r),2))
def write(path,a):
 with open(path,'w',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,list(a[0]));w.writeheader();w.writerows(a)
arms=sys.argv[1:]
assert arms[:2]==['Afullcaplong','Gfullcaplong']
base,ref=({x['case']:x for x in load(k)} for k in arms[:2])
details=[];summary=[];captures=[]
for arm in arms:
 rows=load(arm)
 if len(rows)==56:assert list(base)==[r['case'] for r in rows]
 for r in rows:
  b=base[r['case']]
  same={k+'_same':r[k]==b[k] for k in ('content','tool_calls','reasoning_hash','usage','finish')}
  r['same']=all(same.values()) and r['tokens']==b['tokens']
  details.append(dict(arm=arm,case=r['case'],passed=r['quality']['ok'],**{k:r[k] for k in ('prompt','pp_ms','tokens','ms','speed','seconds','accept','attempts')},**same))
 for group,rs in [('graded',rows[:-2]),('short',rows[:5]),('python',rows[-2:-1]),('chinese',rows[-1:]),('all',rows)]:
  m=metrics(rs);b=metrics([base[r['case']] for r in rs]);c=metrics([ref[r['case']] for r in rs])
  x=dict(arm=arm,group=group,**m,same=sum(r['same'] for r in rs),gain_pct=round(100*(m['tps']/b['tps']-1),3),over_G_pct=round(100*(m['tps']/c['tps']-1),3),slower_than_A=sum(r['speed']<base[r['case']]['speed'] for r in rs))
  summary.append(x)
  if group in ('graded','all'): print(arm,group,m['tps'],x['gain_pct'],x['over_G_pct'],x['same'],m['passed'],m['wall_s'])
 s=Path('engine-'+arm+'.log').read_text()
 for d,t,splits,unique,kib in re.findall(r'tp captured owner=(\d+) T=(\d+) splits=(\d+) unique=(\d+) used=(\d+) KiB',s):
  captures.append(dict(arm=arm,owner=d,T=t,splits=splits,unique=unique,used_kib=kib))
write('results.csv',details);write('summary.csv',summary)
if captures:write('captures.csv',captures)
