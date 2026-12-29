import ctypes, torch
lib=ctypes.CDLL("./libdeltarule.so"); P=ctypes.c_void_p
lib.drf_saved_floats.restype=ctypes.c_int64; lib.drf_scratch_floats.restype=ctypes.c_int64
B,T,H,K,V=8,2048,8,128,128
torch.manual_seed(0)
q=torch.nn.functional.normalize(torch.randn(B,T,H,K,device="cuda"),dim=-1); k=torch.nn.functional.normalize(torch.randn(B,T,H,K,device="cuda"),dim=-1)
v=torch.randn(B,T,H,V,device="cuda"); g=-torch.rand(B,T,H,device="cuda")*0.1; beta=torch.rand(B,T,H,device="cuda")
o=torch.empty(B,T,H,V,device="cuda"); saved=torch.empty(lib.drf_saved_floats(B,T,H,K,V),device="cuda"); scr=torch.empty(lib.drf_scratch_floats(B,T,H,K,V),device="cuda")
f=lambda: lib.drf_forward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,o,saved,scr)),None,B,T,H,K,V,ctypes.c_float(K**-0.5),None)
f(); torch.cuda.synchronize()
s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True); s.record()
for _ in range(10): f()
e.record(); torch.cuda.synchronize(); print(f"PromeTorch (cuBLAS TF32) вперёд: {s.elapsed_time(e)/10:.2f} мс")
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as p:
    f(); torch.cuda.synchronize()
for ev in sorted(p.key_averages(), key=lambda x: -x.device_time_total)[:8]: print(f"  {ev.key[:50]:50s} {ev.device_time_total/1000:7.3f} мс  x{ev.count}")
do=torch.randn(B,T,H,V,device="cuda"); grads=[torch.empty_like(t) for t in (q,k,v,g,beta)]
fb=lambda: lib.drf_backward(*(P(t.data_ptr()) for t in (q,k,v,g,beta,do,saved,scr)),*(P(t.data_ptr()) for t in grads),B,T,H,K,V,ctypes.c_float(K**-0.5),None)
fb(); torch.cuda.synchronize(); s.record()
for _ in range(10): fb()
e.record(); torch.cuda.synchronize(); print(f"PromeTorch (cuBLAS TF32) назад: {s.elapsed_time(e)/10:.2f} мс")
with profile(activities=[ProfilerActivity.CUDA]) as p2:
    fb(); torch.cuda.synchronize()
tot=sum(x.device_time_total for x in p2.key_averages())/1000
print(f"  сумма ядер назад {tot:.2f} мс")
for ev in sorted(p2.key_averages(), key=lambda x: -x.device_time_total)[:8]: print(f"  {ev.key[:50]:50s} {ev.device_time_total/1000:7.3f} мс  x{ev.count}")
