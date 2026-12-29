import ctypes, sys, torch
sys.argv=["x"]
exec(open("test_dr.py").read().split("def run(")[0])
lib.drf_saved_floats.restype=ctypes.c_int64; lib.drf_scratch_floats.restype=ctypes.c_int64
ok=True
for B,T,H,K,V in ((1,64,1,32,32),(2,192,2,64,64),(2,256,2,128,128)):
    torch.manual_seed(1)
    q=torch.nn.functional.normalize(torch.randn(B,T,H,K,device="cuda"),dim=-1); k=torch.nn.functional.normalize(torch.randn(B,T,H,K,device="cuda"),dim=-1)
    v=torch.randn(B,T,H,V,device="cuda"); g=-torch.rand(B,T,H,device="cuda")*0.2; beta=torch.rand(B,T,H,device="cuda"); do=torch.randn(B,T,H,V,device="cuda"); sc=K**-0.5
    o=torch.empty(B,T,H,V,device="cuda"); saved=torch.empty(lib.drf_saved_floats(B,T,H,K,V),device="cuda"); scr=torch.empty(lib.drf_scratch_floats(B,T,H,K,V),device="cuda")
    assert lib.drf_forward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,o,saved,scr)),None,B,T,H,K,V,ctypes.c_float(sc),None)==0
    grads=[torch.empty_like(t) for t in (q,k,v,g,beta)]
    rc=lib.drf_backward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,do,saved,scr)),*(P(t.data_ptr()) for t in grads[:3]),P(grads[3].data_ptr()),P(grads[4].data_ptr()),B,T,H,K,V,ctypes.c_float(sc),None)
    assert rc==0, rc
    torch.cuda.synchronize()
    xs=[t.double().clone().requires_grad_() for t in (q,k,v,g,beta)]
    o_r,_=ref(*xs,sc); o_r.backward(do.double())
    print(B,T,H,K,V)
    for nm,mine,xx in zip(("dq","dk","dv","dg","dbeta"),grads,xs):
        e=float((mine.double()-xx.grad).abs().max()/xx.grad.abs().max()); good=e<5e-3; ok&=good
        print(("  OK  " if good else "  FAIL"), nm, f"{e:.1e}")
print("ИТОГ:", "СОВПАЛО" if ok else "РАСХОЖДЕНИЕ")
