"""Проверка и замер слитых bf16-ядер delta-rule PromeTorch против эталона fp64 и PyTorch+fla bf16."""
import ctypes, sys, torch
exec(open("test_dr.py").read().split("def run(")[0].replace('ctypes.CDLL("./libdeltarule.so")','ctypes.CDLL("./libdrb.so")').replace("lib.dr_fwd_saved_floats.restype = ctypes.c_int64\nlib.dr_bwd_scratch_floats.restype = ctypes.c_int64\n",""))
lib.drb_saved_bytes.restype = ctypes.c_int64
def fwd(q,k,v,g,beta,scale):
    B,T,H,K=q.shape; V=v.shape[-1]
    o=torch.empty(B,T,H,V,device="cuda",dtype=torch.bfloat16); saved=torch.empty(lib.drb_saved_bytes(B,T,H),dtype=torch.uint8,device="cuda"); Sf=torch.empty(B,H,K,V,device="cuda")
    rc=lib.drb_forward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,o,saved,Sf)),B,T,H,K,V,ctypes.c_float(scale),None); assert rc==0,rc
    return o,Sf,saved
def inputs(B,T,H,seed=0,K=128,V=128):
    torch.manual_seed(seed)
    q=torch.nn.functional.normalize(torch.randn(B,T,H,K,device="cuda"),dim=-1).bfloat16(); k=torch.nn.functional.normalize(torch.randn(B,T,H,K,device="cuda"),dim=-1).bfloat16()
    v=torch.randn(B,T,H,V,device="cuda").bfloat16(); g=-torch.rand(B,T,H,device="cuda")*0.2; beta=torch.rand(B,T,H,device="cuda")
    return q,k,v,g,beta
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
ok=True
for B,T,H in ((1,64,1),(2,192,2),(1,512,2)):
    q,k,v,g,beta=inputs(B,T,H); sc=128**-0.5
    o,Sf,_=fwd(q,k,v,g,beta,sc); torch.cuda.synchronize()
    o_r,S_r=ref(*(t.double() for t in (q,k,v,g,beta)),sc)
    eo=float((o.double()-o_r).abs().max()/o_r.abs().max()); es=float((Sf.double()-S_r).abs().max()/S_r.abs().max())
    of,Sff=chunk_gated_delta_rule(q,k,v,g.bfloat16(),beta.bfloat16(),scale=sc,output_final_state=True)
    efo=float((of.double()-o_r).abs().max()/o_r.abs().max()); efs=float((Sff.double().transpose(-1,-2).contiguous() if Sff.shape!=S_r.shape else Sff.double()-S_r).abs().max()/S_r.abs().max()) if False else float((Sff.double()-S_r).abs().max()/S_r.abs().max())
    good=eo<2e-2 and es<2e-2; ok&=good
    print(("OK  " if good else "FAIL"),B,T,H,f"PromeTorch: o {eo:.1e} S {es:.1e} | fla bf16: o {efo:.1e} S {efs:.1e}")
print("ИТОГ:","СОВПАЛО" if ok else "РАСХОЖДЕНИЕ")
B,T,H=8,2048,8; q,k,v,g,beta=inputs(B,T,H); sc=128**-0.5
o=torch.empty(B,T,H,128,device="cuda",dtype=torch.bfloat16); saved=torch.empty(lib.drb_saved_bytes(B,T,H),dtype=torch.uint8,device="cuda")
f=lambda: lib.drb_forward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,o,saved)),None,B,T,H,128,128,ctypes.c_float(sc),None)
gb,bb=g.bfloat16(),beta.bfloat16()
ff=lambda: chunk_gated_delta_rule(q,k,v,gb,bb,scale=sc)
def tm(fn,n=20):
    fn(); torch.cuda.synchronize(); s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True); s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)/n
print(f"вперёд B8 T2048 H8: PromeTorch bf16 {tm(f):.3f} мс | PyTorch+fla bf16 {tm(ff):.3f} мс")
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as p:
    f(); torch.cuda.synchronize()
for ev in sorted(p.key_averages(), key=lambda x: -x.device_time_total)[:5]: print(f"  {ev.key[:40]:40s} {ev.device_time_total/1000:7.3f} мс")
