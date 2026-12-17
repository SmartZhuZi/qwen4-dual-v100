from pathlib import Path
import csv,statistics
rows=list(csv.DictReader(open('benchmarks.csv')))
assert len(rows)==960
for i in range(6):
 r=[x for x in rows if int(x['trial'])==i]
 assert len(r)==160 and sum(int(x['checked']) for x in r)==11796480
assert [x['mode'] for x in rows[::160]]==list('012210')
with open('kernel-summary.csv','w') as f:
 w=csv.writer(f)
 w.writerow('format pattern width samples local_us buffer_us direct_us loop_us'.split())
 for fmt in ['13','14']:
  for pattern in ['mixed','0','1','2','3','4']:
   for width in ['all']+list('12345678'):
    r=[x for x in rows if x['type']==fmt and (width=='all' or width==x['width']) and (x['pattern']==pattern or (pattern=='mixed' and int(x['pattern'])<3))]
    times=[statistics.mean(float(x['ep_us']) for x in r if x['mode']==m) for m in ['0','1','2']]
    w.writerow([fmt,pattern,width,len(r),round(statistics.mean(float(x['local_us']) for x in r),4),*[round(x,4) for x in times]])
print('FP32 values checked',sum(int(r['checked']) for r in rows))
