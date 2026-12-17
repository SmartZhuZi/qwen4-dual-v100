"""Aggregate historical selector confidence on actually tested prefix positions only."""
from collections import defaultdict
import csv,sys
b=defaultdict(list)
for line in open(sys.argv[1]):
 if not line.startswith('R '):continue
 pieces=line.split('|')
 header=pieces[0].split()
 width,keep,lookup=map(int,header[2:5])
 if lookup:continue
 # The first mismatch is a negative. Later guesses were never tested.
 for i,p in enumerate(map(float,pieces[1].split()[:min(keep+1,width-1)])):
  assert 0<=p<=1
  for scope in ('all',str(i+1)):
   b[scope,min(9,int(p*10))].append((p,i<keep))
with open('historical.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['depth','lower','upper','reached','hits','mean_confidence','observed'])
 for (depth,i),a in sorted(b.items()):
  w.writerow([depth,i/10,(i+1)/10,len(a),sum(ok for _,ok in a),round(sum(p for p,_ in a)/len(a),5),round(sum(ok for _,ok in a)/len(a),5)])
