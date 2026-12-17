"""Compare private results on the host. Only export aggregate metrics and per-case flags."""
import csv,json,re,sys,hashlib,statistics as st
from pathlib import Path
sha=lambda x:hashlib.sha256(json.dumps(x,ensure_ascii=False).encode()).hexdigest()
empty=hashlib.sha256(b'').hexdigest()
arms=sys.argv[1:]
assert arms[:2]==['A','P']
def table(name,rows):
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
def load(k):
 name=k+'fullcaplong'
 q=json.load(open('questions-'+name+'.json'))
 assert len(q)==59 and sha(q[:56])=='4dc6ed9deec24ac3ceadf457baab17f3f2b514bb34d422dad93d505119a0d3a4'
 assert all(i['reasoning']=='high' and i['limit']==4096 for i in q[56:])
 r=[json.loads(s) for s in open('result-'+name+'.jsonl')]
 log=Path('engine-'+name+'.log').read_text(errors='replace')
 assert '100% of the experts resident' in log and 'tp declined' not in log
 data=re.findall(r'prompt (\d+) tokens = (\d+) reused .*? read in (\d+) ms .*?, (\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)',log)
 times=re.findall(r'strata decode timing: (\d+) windows, avg T ([\d.]+), .*?verify ([\d.]+) .*?commit/emit ([\d.]+) \+ draft ([\d.]+)',log)
 ctr=re.findall(r'df-window mode=(\d) rounds=(\d+) offered=(\d+) kept=(\d+) shorter=(\d+) longer=(\d+) first_reject=(\d+) corrections=(\d+) correct=(\d+)',log)
 assert len(r)==59 and len(data)==61 and len(times)==61,(k,len(r),len(data),len(times))

 if k!='A':
  assert len(ctr)==61 and set(t[0] for t in ctr)=={'2'},(k,len(ctr))
 if k in 'HXYZ':
  vstats=re.findall(r'^flex stats rows=(\d+) rounds=(\d+) compact=(\d+) examined=(\d+) misses=(\d+) refresh=(\d+) backoff=(\d+)',log,re.M)
  assert len(vstats)==61,(k,len(vstats))
  assert 'flex enabled' in log
 if k in 'JXYZQ':
  assert all(f'pf pair active kind={i}' in log for i in range(3))
  assert 'mode=1 rows=' in log or 'mode=2 rows=' in log
 if k in 'QZ':assert "attention gate in the attention epilogue on" in log
 for i,(x,d,t) in enumerate(zip(r,data[2:],times[2:])):
  x.update(dict(zip("rows rounds compact examined misses refresh backoff".split(),map(int,vstats[i+2] if k in 'HXYZ' else [0]*7))))
  assert x['case']==q[i]['name'] and not x.get('error') and x['usage']['prompt_tokens']==int(d[0]) and int(d[1])==0
  x.update(prompt=int(d[0]),pp_ms=int(d[2]),tokens=int(d[3]),ms=int(d[4]),speed=float(d[5]),accept=int(d[6]),attempts=int(d[7]),
           windows=int(t[0]),avg_width=float(t[1]),verify_ms=float(t[2]),commit_ms=float(t[3]),draft_ms=float(t[4]),effort=q[i].get('reasoning','off'),has_reasoning=x['reasoning_hash']!=empty)
  x.update(dict(zip(['mode','learned','proposed','matched','shorter','longer','reject_first','replaced','replace_hit'],map(int,ctr[i+2] if ctr else [0]*9))))
 return r,sha(q)
records={}; fingerprints=set()
for arm in arms:
 r,h=load(arm);fingerprints.add(h);records[arm]=r
assert len(fingerprints)==1
print("question hash",h)
groups={'graded':(0,54),'python':(54,55),'zh':(55,56),'all':(0,56),'high':(56,59),'reasoning_low':(4,48),'retrieval':(48,50),'vision':(50,53),'longest':(53,54),'33k':(48,49),'83k':(49,50),'code_tools':(0,4)}
def total(r,k):return sum(x[k] for x in r)
def rate(r):return total(r,'tokens')*1e3/total(r,'ms')
keys=['content','tool_calls','reasoning_hash','usage','finish']
export=[];summary=[];gate=[]
for arm,r in records.items():
 for x,y in zip(r,records['A']):
  assert x['case']==y['case']
  flags={k+'_same':x[k]==y[k] for k in keys}
  x['same']=all(flags.values()) and x['tokens']==y['tokens'] and x['prompt']==y['prompt']
  x['passed']=bool(x['quality']['ok'])
  export.append(dict(arm=arm,**{k:x[k] for k in 'case effort rows rounds compact examined misses refresh backoff prompt pp_ms tokens ms speed seconds ttft accept attempts windows avg_width verify_ms commit_ms draft_ms mode learned proposed matched shorter longer reject_first replaced replace_hit has_reasoning passed same'.split()},**flags))
 for label,(l,u) in groups.items():
  rs=r[l:u];a=records['A'][l:u];d=records['P'][l:u]
  n=total(rs,'tokens');ms=total(rs,'ms');w=total(rs,'windows')
  def avg(k):return round(sum(t[k]*t['windows'] for t in rs)/w,4)
  line=dict(arm=arm,group=label,n=len(rs),passed=total(rs,'passed'),same=total(rs,'same'),thought=total(rs,'has_reasoning'),tokens=n,ms=ms,tps=round(rate(rs),4),
    vs_A=round(100*(rate(rs)/rate(a)-1),4),vs_P=round(100*(rate(rs)/rate(d)-1),4),stream_tps=round(1000*(n-len(rs))/(1000*total(rs,'stream_decode_seconds')),3),
    pref_tps=round(total(rs,'prompt')*1000/total(rs,'pp_ms'),4),compact_pct=round(100*total(rs,'compact')/max(1,total(rs,'rounds')),3),miss_pct=round(100*total(rs,'misses')/max(1,total(rs,'examined')),3),backoffs=total(rs,'backoff'),
    wall_s=round(total(rs,'seconds'),3),pp_ms=total(rs,'pp_ms'),accept_pct=round(100*total(rs,'accept')/max(1,total(rs,'attempts')),3),
    windows=w,tokens_window=round(n/w,4),ms_window=round(ms/w,4),avg_width=avg('avg_width'),verify_ms=avg('verify_ms'),draft_ms=avg('draft_ms'),commit_ms=avg('commit_ms'),
    slower_A=sum(x['ms']>y['ms'] for x,y in zip(rs,a)),slower_P=sum(x['ms']>y['ms'] for x,y in zip(rs,d)),
    **{k:total(rs,k) for k in 'accept attempts shorter longer reject_first replaced replace_hit'.split()})
  summary.append(line)
  if label in ['all','high','graded']:print(arm,label,line['tps'],line['vs_A'],line['vs_P'],line['accept_pct'],line['windows'],line['same'],line['passed'],line['thought'])
 if arm!='A':
  match=all(x['same'] for x in r)
  regress=sum(y['quality']['ok'] and not x['passed'] for x,y in zip(r,records['A']))
  high=all(x['has_reasoning'] for x in r[56:])
  gains=[rate(r[:n])/rate(records['A'][:n]) for n in [54,56]]
  gate.append(dict(arm=arm,identical=match,regressions=regress,high_reasoning_present=high,**{f'ratio{n}':v for n,v in zip([54,56],gains)},meets_target=match and high and not regress and min(gains)>=1.40))
table('details',export);table('summary',summary);table('gate',gate)
