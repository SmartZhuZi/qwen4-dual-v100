import torch,time,sys,json
torch.set_num_threads(int(sys.argv[1]))
torch.set_num_interop_threads(1)
torch.manual_seed(27)
print(torch.__version__,torch.backends.mkl.is_available(),torch.get_num_threads(),flush=True)
for n in [1320,4096]:
    def dense(m,k,r):
        x=torch.randn(m,k,device='cpu');w=torch.randn(r,k,device='cpu');y=torch.empty(m,r,device='cpu')
        torch.mm(x,w.T,out=y)
        t=time.perf_counter()
        for i in range(5):torch.mm(x,w.T,out=y)
        return (time.perf_counter()-t)/5
    a=torch.randn(16,n,72,device='cpu');b=torch.randn_like(a);c=torch.empty(16,n,n,device='cpu')
    def att():
        torch.bmm(a,b.transpose(-1,-2),out=c);torch.bmm(c,b,out=a)
    att();t=time.perf_counter()
    for _ in range(3):att()
    at=(time.perf_counter()-t)/3
    ts=[dense(n,1152,3456),dense(n,1152,1152),dense(n,1152,4304),dense(n,4304,1152)]
    print(json.dumps(dict(n=n,linear27=27*sum(ts),attention27=27*at,partial_seconds=27*(sum(ts)+at))),flush=True)
