from pathlib import Path
import re,sys,csv
stats=[]
for arm in sys.argv[1:]:
 s=Path('engine-'+arm+'.log').read_text(errors='replace')
 assert 'ep VMM paired 64 stripes each' in s and 'tp declined' not in s
 moves=re.findall(r'^ep placement (local|split) ([\d.]+) ms',s,re.M)
 assert [x[0] for x in moves]==['local','split']*(len(moves)//2)
 calls=re.findall(r'^ep measured owner=(\d) layer_windows=(\d+) remote_rows=(\d+) remote_groups=(\d+)',s,re.M)
 assert len(calls)==2
 for dev,n,r,g in calls:
  layers=21 if dev=='0' else 19
  assert 'ep capture owner='+dev+' layers='+str(layers) in s and int(n)%layers==0
  stats.append(dict(arm=arm,device=dev,layers=layers,layer_windows=n,offloaded_rows=r,offloaded_groups=g,placement_changes=len(moves),placement_ms=round(sum(float(v) for _,v in moves),2)))
with open('counters.csv','w') as f:
 w=csv.DictWriter(f,stats[0]);w.writeheader();w.writerows(stats)
