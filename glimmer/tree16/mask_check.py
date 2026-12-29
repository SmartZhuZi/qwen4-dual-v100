for i in range(16):
 depth=i if i<10 else i-9
 ancestors=[j for j in range(16) if (((1<<depth)-1)|(1<<i))&(1<<j)]
 assert ancestors==list(range(depth))+[i]
 for p in [0,2047,2558,2560,52480,1048500]:
  for h in [0,2048]:
   start=max(0,p+depth+1-h) if h else 0
   visible=list(range(start,p))+[p+j for j in ancestors]
   if h:
    assert len(set(t%2560 for t in visible))==len(visible)
    assert len(visible)==min(p+depth+1,h)
   else:assert len(visible)==p+depth+1
print('all masks and ring boundary cases passed')
