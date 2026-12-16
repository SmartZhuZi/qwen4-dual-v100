import csv,json,sys
rows=[]
for f in sys.argv[1:]:
 a=[json.loads(x) for x in open(f)]
 active=['cpu','GPU0_C','GPU1_C','GPU0_HBM','GPU1_HBM','GPU0_W','GPU1_W']
 errors=[k for k in a[0] if k.endswith(('CE','UE','FLIT','Replay','Recovery','Data'))]
 assert all(x['GPU0_limit']==x['GPU1_limit']==250 for x in a)
 assert all(x['GPU0_thermal']==x['GPU1_thermal']==0 for x in a)
 rows.append(dict(log=f,samples=len(a),duration=round(a[-1]['t']-a[0]['t'],1),
  **{k:max(x[k] for x in a) for k in active},crc_start=a[0]['GPU0_4_FLIT'],crc_end=a[-1]['GPU0_4_FLIT'],
  counter_changes=sum(any(x[k]!=a[0][k] for x in a) for k in errors)))
with open('hardware.csv','w') as f:
 w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
for x in rows:print(x)
