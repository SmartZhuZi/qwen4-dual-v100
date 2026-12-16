import csv,statistics as st,sys
from collections import defaultdict
rows=defaultdict(list)
for p in sys.argv[1:]:
 with open(p) as f:
  for x in csv.DictReader(f):rows[p,x['owner'],x['rows']].append(x)
with open('micro-summary.csv','w') as f:
 w=csv.writer(f);w.writerow('file owner rows checked local_mean_us dual_mean_us min_ratio max_ratio'.split())
 for k,r in rows.items():
  assert sorted(int(x['cols']) for x in r)==list(range(2,9))
  w.writerow([*k,sum(int(x['checked']) for x in r),*[round(st.mean(float(x[z]) for x in r),3) for z in ['local_us','parallel_us']],*[fn(float(x['ratio']) for x in r) for fn in (min,max)]])
