from pathlib import Path
import sqlite3,sys,statistics,csv
# Two separate synthetic full-model replays. No profile duration enters the speed gate.
conn=sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True)
q=conn.execute
names=list(q("""select k.globalPid,s.value,deviceId,gridX,count(*),sum(end-start)/1e6
from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
where s.value in ('tp_q8','tp_push','tp_push_odd','tp_pull','wait_handoff_kernel','q8_fixed')
group by 1,2,3,4 order by 1,2,3,4"""))
pids={x[0] for x in names if x[1]=='tp_q8'}
with open('model-nodes.csv','w') as f:
 w=csv.writer(f);w.writerow(('process','kernel','gpu','gridX','count','sum_ms'));w.writerows(names)
def merge(iv):
 merged=[]
 for s,e in sorted(iv):
  if merged and s<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],e)
  else:merged.append([s,e])
 return merged
def total(iv):return sum(e-s for s,e in merge(iv))
def nodes(pid,d,name,grids):
 return list(q("""select start,end from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on id=shortName
   where value=? and gridX in (?,?) and deviceId=? and globalPid=? order by start""",(name,*grids,d,pid)))
with open('model-overlap.csv','w') as f:
 w=csv.writer(f);w.writerow('variant shape GPU0_calls GPU1_calls gpu0_ms gpu1_ms overlap_ms short_branch_overlap_pct'.split())
 for pid in sorted(pids):
  variant='G' if any(x[0]==pid and x[1]=='tp_q8' and x[3]==2048 for x in names) else 'X'
  def emit(name,l,r):
   a,b=total(l),total(r);both=a+b-total(l+r)
   if not min(a,b):return
   y=[variant,name,len(l),len(r),*[round(v/1e6,4) for v in (a,b,both)],round(100*both/min(a,b),2)]
   print(y);w.writerow(y)
  for label,m,n in [('main_head',66816,57344),('draft_head',28574,24576),('qkv_or_q',2304,1792),('gate_split',1152,896)]:
   emit(label,*[nodes(pid,d,'tp_q8',(m,n)) for d in range(2)])
  if variant=='G':
   for d in (0,1):
    a=nodes(pid,d,'q8_fixed',(4096,4096))
    b=nodes(pid,1-d,'tp_q8',(2048,2048))
    emit('gate_vs_8192_owner'+str(d),*([a,b] if d==0 else [b,a]))
