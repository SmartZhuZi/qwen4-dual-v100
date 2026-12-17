from pathlib import Path
import csv,re,sys,json,statistics
def write(name,data):
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,data[0]);w.writeheader();w.writerows(data)
def read(name):return list(csv.DictReader(open(name+'.csv',encoding='utf-8-sig')))
arms=sys.argv[1:]
logs=[]
for k in arms:
 name=k+'fullcaplong'
 s=Path('engine-'+name+'.log').read_text(errors='replace')
 p=json.loads(Path(name+'.json').read_text())
 ev=p['env']
 assert not ev.get('STRATA_PROMPT_ATTN_OLD')
 assert p['layer_split']=='21' and p['args'][p['args'].index('--max-context')+1]=='1048576'
 assert ev['STRATA_DECODE_TIMING']=='1'
 groups=re.findall(r'pf pairs gdn=(\d+) kv=(\d+) shared=(\d+) merged=(\d+)',s)
 counts=[sum(int(t[i]) for t in groups) for i in range(4)]
 if k in 'JXYQZ':assert min(counts[:3])>0 and not counts[3]
 if k in 'HXYZ':assert 'flex enabled' in s
 if k in 'QZ':assert 'attention gate in the attention epilogue on' in s
 logs.append(dict(arm=k,table=int(ev.get('STRATA_FLEX_ROWS',0)),fuse_mode=int(ev.get('STRATA_PAIR_Q8',0)),gdn=counts[0],kv=counts[1],shared=counts[2],merged=counts[3],attn_gate=int('attention gate in the attention epilogue on' in s),high_budget_events=Path('server-'+name+'.log').read_text().count('thinking limited to 3072 of max_tokens 4096')))
write('activations',logs)
details=read('details')
data={k:[r for r in details if r['arm']==k] for k in arms}
def sumcol(k,ids,col):return sum(float(data[k][i][col]) for i in ids)
subsets=[('original56',range(56)),('reasoning',range(4,48)),('short48',range(48)),('retrievals',[48,49,53]),('images',[50,51,52]),('code',[54]),('zh',[55]),('high',[56,57,58])]
comparisons=[]
for a,b in [('P','A'),('J','P'),('H','P'),('X','P'),('X','J'),('X','H'),('Y','X'),('Q','J'),('Z','X'),('Z','Q'),('Z','P')]:
 if a not in arms or b not in arms:continue
 for group,idx in subsets:
  def f(k,col):return sumcol(k,idx,col)
  def tps(k):return 1000*f(k,'tokens')/f(k,'ms')
  comparisons.append(dict(candidate=a,control=b,group=group,count=len(idx),decode_gain_pct=round(100*(tps(a)/tps(b)-1),4),
   prefill_gain_pct=round(100*(f(b,'pp_ms')/f(a,'pp_ms')-1),4),gen_saved_ms=int(f(b,'ms')-f(a,'ms')),read_saved_ms=int(f(b,'pp_ms')-f(a,'pp_ms')),wall_saved_s=round(f(b,'seconds')-f(a,'seconds'),4),
   compact_pct=round(100*f(a,'compact')/max(1,f(a,'rounds')),2),miss_pct=round(100*f(a,'misses')/max(1,f(a,'examined')),2)))
write('ablation',comparisons)
