from pathlib import Path
import csv,statistics as st,sqlite3,sys
def summary(f):
 db=sqlite3.connect('file:'+str(f)+'?mode=ro',uri=True)
 q=db.execute
 seq=list(q("select start,end,deviceId,gridX,gridY,graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on id=shortName where value='tp_q8' order by start"))
 assert len(seq)>0
 # Isolated graphs launched one at a time. The two branches may start in either order.
 pairs={}
 for a,b in zip(seq[::2],seq[1::2]):
  assert a[2]!=b[2] and a[5]>>32==b[5]>>32
  assert b[0]-a[0]<1000000
  rows=2*(a[3]+b[3])
  owner=a[2] if a[3]>b[3] else b[2]
  pairs.setdefault((owner,rows),[]).append((max(0,min(a[1],b[1])-b[0])/1e3,(a[1]-a[0])/1e3,(b[1]-b[0])/1e3))
 with open('overlap.csv','w') as out:
  w=csv.writer(out)
  w.writerow(['owner','rows','calls','with_overlap','median_overlap_us','overlap_fraction_of_shorter'])
  for (d,m),r in sorted(pairs.items()):
   a=[x[0] for x in r]
   w.writerow([d,m,len(r),sum(v>0 for v in a),round(st.median(a),3),round(sum(a)/sum(min(x[1:]) for x in r),4)])
if __name__=='__main__':summary('trace.sqlite')
