"""Обратный проход bf16-ядер delta-rule PromeTorch: сверка с fp64-эталоном и замер рядом с PyTorch+fla."""
import ctypes, torch
exec(open("test_bf.py").read().split("from fla.ops")[0])
lib.drb_bwd_scratch_bytes.restype = ctypes.c_int64
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
def bwd(q,k,v,g,beta,do,saved,scale):
    B,T,H,K=q.shape
    scr=torch.empty(lib.drb_bwd_scratch_bytes(B,T,H),dtype=torch.uint8,device="cuda")
    gr=[torch.empty_like(q),torch.empty_like(k),torch.empty_like(v),torch.empty_like(g),torch.empty_like(beta)]
    rc=lib.drb_backward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,do,saved,scr)),*(P(t.data_ptr()) for t in gr),B,T,H,K,K,ctypes.c_float(scale),None); assert rc==0,rc
    return gr
def tm(fn,n=20):
    fn(); torch.cuda.synchronize(); s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True); s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)/n
def rel(a,b): return float((a.double()-b).abs().max()/b.abs().max())
ok=True
for B,T,H,gs in ((1,64,1,0.2),(2,192,2,0.2),(1,512,2,0.2),(2,256,2,3.0)):
    q,k,v,g,beta=inputs(B,T,H); g=g/0.2*gs; sc=128**-0.5
    do=torch.randn(B,T,H,128,device="cuda").bfloat16()
    o,_,saved=fwd(q,k,v,g,beta,sc); gr=bwd(q,k,v,g,beta,do,saved,sc); torch.cuda.synchronize()
    xs=[t.double().clone().requires_grad_() for t in (q,k,v,g,beta)]
    o_r,_=ref(*xs,sc); o_r.backward(do.double())
    xf=[t.clone().requires_grad_() for t in (q,k,v)]+[g.bfloat16().clone().requires_grad_(),beta.bfloat16().clone().requires_grad_()]
    of,_=chunk_gated_delta_rule(*xf,scale=sc); of.backward(do)
    names=["dq","dk","dv","dg","dβ"]
    e_p=[rel(a,x.grad) for a,x in zip(gr,xs)]; e_f=[rel(x2.grad,x.grad) for x2,x in zip(xf,xs)]
    good=all(e<3e-2 for e in e_p) and rel(o,o_r)<2e-2; ok&=good
    print(("OK  " if good else "FAIL"),B,T,H,f"g×{gs}"," ".join(f"{nm} {a:.1e}/{b:.1e}" for nm,a,b in zip(names,e_p,e_f)), "(PromeTorch/fla)")
print("ИТОГ:","СОВПАЛО" if ok else "РАСХОЖДЕНИЕ")
B,T,H=8,2048,8; q,k,v,g,beta=inputs(B,T,H); sc=128**-0.5; do=torch.randn(B,T,H,128,device="cuda").bfloat16()
o=torch.empty(B,T,H,128,device="cuda",dtype=torch.bfloat16); saved=torch.empty(lib.drb_saved_bytes(B,T,H),dtype=torch.uint8,device="cuda")
scr=torch.empty(lib.drb_bwd_scratch_bytes(B,T,H),dtype=torch.uint8,device="cuda"); gr=[torch.empty_like(t) for t in (q,k,v,g,beta)]
fw=lambda: lib.drb_forward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,o,saved)),None,B,T,H,128,128,ctypes.c_float(sc),None)
bw=lambda: lib.drb_backward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,do,saved,scr)),*(P(t.data_ptr()) for t in gr),B,T,H,128,128,ctypes.c_float(sc),None)
def both(): fw(); bw()
xf=[t.clone().requires_grad_() for t in (q,k,v)]+[g.bfloat16().clone().requires_grad_(),beta.bfloat16().clone().requires_grad_()]
def fla_fb():
    of,_=chunk_gated_delta_rule(*xf,scale=sc); of.backward(do)
def fla_f():
    with torch.no_grad(): chunk_gated_delta_rule(*xf,scale=sc)
pf,pb,ff,fb=tm(fw),tm(both),tm(fla_f),tm(fla_fb)
print(f"B8 T2048 H8 K=V=128, мс:  вперёд PromeTorch {pf:.3f} | fla {ff:.3f};  назад PromeTorch {pb-pf:.3f} | fla {fb-ff:.3f};  вперёд+назад PromeTorch {pb:.3f} | fla {fb:.3f}")
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as p:
    bw(); torch.cuda.synchronize()
for ev in sorted(p.key_averages(), key=lambda x: -x.device_time_total)[:5]: print(f"  {ev.key[:40]:40s} {ev.device_time_total/1000:7.3f} мс")
