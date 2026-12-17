from collections import deque
class Health:
    """Sum positive increments over all card/link FLIT counters in (t-60,t]."""
    def __init__(self,initial):
        self.prev=initial.copy()
        self.events=deque()
    def check(self,t,d,xid=False):
        stop=[]; resets=[]
        if xid:stop.append("Xid")
        inc=0
        for k,v in d.items():
            if not k.endswith(('FLIT','Data','Replay','Recovery','UE','CE')):continue
            delta=v-self.prev[k]
            if delta<0:
                resets.append(k)
                delta=v
            if k.endswith('FLIT'):inc+=delta
            elif delta and not k.endswith('CE'):stop.append(k)
        self.prev=d.copy()
        if inc:self.events.append((t,inc))
        while self.events and self.events[0][0]<=t-60:self.events.popleft()
        rolling=sum(x[1] for x in self.events)
        if rolling>100:stop.append('FLIT >100/60s')
        return dict(resets=resets,flit_delta=inc,flit60=rolling,warning=rolling>10,xid=xid,stop=stop)

if __name__=='__main__':
    d=dict(FLIT=20,peer_FLIT=0,UE=0,CE=0,Data=0,Replay=0,Recovery=0)
    h=Health(d)
    for t,inc,warn,halt in [(0,1,False,False),(1,9,False,False),(3,1,True,False),(4,89,True,False),(5,1,True,True),(60,0,True,False),(65,0,False,False)]:
        d['peer_FLIT' if t==3 else 'FLIT']+=inc
        r=h.check(t,d)
        assert (r['warning'],bool(r['stop']))==(warn,halt)
    for k in ('UE','Data','Replay','Recovery','CE'):
        assert bool(Health(d).check(2,{**d,k:1})['stop'])==(k!='CE')
    assert Health(d).check(1,d,True)['stop']==['Xid']
    h=Health(d)
    assert h.check(1,{**d,'FLIT':d['FLIT']+99})['flit60']==99
    r=h.check(2,{**d,'FLIT':0})
    assert not r['stop'] and r['resets']==['FLIT'] and r['flit60']==99
    assert h.check(3,{**d,'FLIT':2})['stop']
    assert not Health(dict(Data=1)).check(1,dict(Data=0))['stop']
    assert Health(dict(Data=2)).check(1,dict(Data=1))['stop']
    print('17 policy checks passed')
