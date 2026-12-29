import ctypes, torch, statistics
exec(open("test_bw.py").read().split("ok=True")[0])
from torch.profiler import profile, ProfilerActivity
B,T,H=8,2048,8; q,k,v,g,beta=inputs(B,T,H); sc=128**-0.5; do=torch.randn(B,T,H,128,device="cuda").bfloat16()
o=torch.empty(B,T,H,128,device="cuda",dtype=torch.bfloat16); saved=torch.empty(lib.drb_saved_bytes(B,T,H),dtype=torch.uint8,device="cuda")
scr=torch.empty(lib.drb_bwd_scratch_bytes(B,T,H),dtype=torch.uint8,device="cuda"); gr=[torch.empty_like(t) for t in (q,k,v,g,beta)]
fw=lambda: lib.drb_forward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,o,saved)),None,B,T,H,128,128,ctypes.c_float(sc),None)
bw=lambda: lib.drb_backward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,do,saved,scr)),*(P(t.data_ptr()) for t in gr),B,T,H,128,128,ctypes.c_float(sc),None)
def pt(): fw(); bw()
xf=[t.clone().requires_grad_() for t in (q,k,v)]+[g.bfloat16().clone().requires_grad_(),beta.bfloat16().clone().requires_grad_()]
def fl():
    of,_=chunk_gated_delta_rule(*xf,scale=sc); of.backward(do)
def wall(fn):
    r=[]
    for _ in range(7): r.append(tm(fn,30))
    return statistics.median(r)
def gpu(fn):
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(10): fn()
        torch.cuda.synchronize()
    return sum(e.self_device_time_total for e in p.key_averages())/1000/10
for nm,fn in (("PromeTorch",pt),("PyTorch+fla",fl)):
    print(f"{nm:12s} вперёд+назад: по часам {wall(fn):.3f} мс, время ядер {gpu(fn):.3f} мс")
