import ctypes, sys, torch
sys.argv=["x"]
exec(open("test_dr.py").read().split("def run(")[0])   # ref() и lib
lib.drf_saved_floats.restype = ctypes.c_int64
lib.drf_scratch_floats.restype = ctypes.c_int64
def fwd_fast(q,k,v,g,beta,scale):
    B,T,H,K=q.shape; V=v.shape[-1]
    o=torch.empty(B,T,H,V,device="cuda"); saved=torch.empty(lib.drf_saved_floats(B,T,H,K,V),device="cuda")
    scr=torch.empty(lib.drf_scratch_floats(B,T,H,K,V),device="cuda"); Sf=torch.empty(B,H,K,V,device="cuda")
    rc=lib.drf_forward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,o,saved,scr,Sf)),B,T,H,K,V,ctypes.c_float(scale),None)
    assert rc==0, rc
    return o,Sf,saved,scr
ok=True
for B,T,H,K,V in ((1,64,1,32,32),(2,192,2,64,64),(1,256,2,128,128)):
    torch.manual_seed(0)
    q=torch.nn.functional.normalize(torch.randn(B,T,H,K,device="cuda"),dim=-1); k=torch.nn.functional.normalize(torch.randn(B,T,H,K,device="cuda"),dim=-1)
    v=torch.randn(B,T,H,V,device="cuda"); g=-torch.rand(B,T,H,device="cuda")*0.2; beta=torch.rand(B,T,H,device="cuda"); sc=K**-0.5
    o,Sf,_,_=fwd_fast(q,k,v,g,beta,sc); torch.cuda.synchronize()
    o_r,S_r=ref(*(t.double() for t in (q,k,v,g,beta)),sc)
    eo=float((o.double()-o_r).abs().max()/o_r.abs().max()); es=float((Sf.double()-S_r).abs().max()/S_r.abs().max())
    good=eo<3e-3 and es<3e-3; ok&=good
    print(("OK  " if good else "FAIL"), B,T,H,K,V, f"o {eo:.1e}  S {es:.1e}")
print("ИТОГ:", "СОВПАЛО" if ok else "РАСХОЖДЕНИЕ")
