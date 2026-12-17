from pathlib import Path
import csv,json,datetime,sys,collections
def utc(t):return datetime.datetime.fromtimestamp(t,datetime.timezone.utc).isoformat()
def write(name,fields,rows):
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
summary=[]; events=[]
for f in sys.argv[1:]:
 a=[json.loads(line) for line in open(f)]
 start=a[0]
 keys=[k for k in start if k.endswith(('FLIT','Data','Recovery','Replay','CE','UE'))]
 assert len([k for k in keys if k.endswith('FLIT')])==12
 for x,y in zip(a,a[1:]):
  for k in keys:
   if y[k]!=x[k]:
    events.append(dict(log=f,time=utc(y['t']),kind=('reset' if y[k]<x[k] else 'increment'),counter=k,old=x[k],new=y[k],flit60=y['flit60'],warning=y['warning'],stop=bool(y['stop'])))
 assert all(x['GPU0_limit']==x['GPU1_limit']==250 for x in a)
 tags=['cpu','GPU0_C','GPU1_C','GPU0_HBM','GPU1_HBM','GPU0_W','GPU1_W','flit60']
 def total(suffixes):
  return sum((y[k]-x[k] if y[k]>=x[k] else y[k]) for k in keys if k.endswith(suffixes) for x,y in zip(a,a[1:]))
 assert total('FLIT')==sum(x['flit_delta'] for x in a)
 summary.append(dict(log=f,samples=len(a),first=utc(start['t']),last=utc(a[-1]['t']),**{k:max(x[k] for x in a) for k in tags},
   gpu1_link4_start=start['GPU1_4_FLIT'],gpu1_link4_end=a[-1]['GPU1_4_FLIT'],link4_start=start['GPU0_4_FLIT'],link4_end=a[-1]['GPU0_4_FLIT'],all_flit=sum(x['flit_delta'] for x in a),
   data=total('Data'),replays=total('Replay'),recovery=total('Recovery'),ecc=total(('CE','UE')),
   resets=sum(y[k]<x[k] for k in keys for x,y in zip(a,a[1:])),
   reset_stop=sum(x['stop']==['counter reset GPU0_4_FLIT'] for x in a),
   xid=int(any(x['xid'] for x in a)),warn_samples=sum(x['warning'] for x in a),stops=sum(bool(x['stop']) for x in a)))
print(summary)
write('hardware',list(summary[0]),summary)
write('events','log time kind counter old new flit60 warning stop'.split(),events)
