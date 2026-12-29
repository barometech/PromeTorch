"""Эталон для сверки тренера PromeTorch: тот же пакет, та же модель в PyTorch (autocast bf16, fla).
Пишет пакет (int32 idx, tgt), потерю, градиенты в раскладке тренера; замеряет шаг PyTorch."""
import sys, time, statistics, numpy as np, torch
sys.path.insert(0, ".")
from models import Cfg, LM
from pt2bin import flat
ck = torch.load("pir_delta_236m_model.pt", map_location="cpu", weights_only=False)
c = Cfg(**ck["cfg"]); m = LM(c).cuda(); m.load_state_dict(ck["model"])
import os
B, T = int(os.environ.get("REFB", 8)), 2048
tok = np.memmap("val.u16", dtype=np.uint16, mode="r")
rng = np.random.default_rng(7); st = rng.integers(0, len(tok) - T - 2, B)
x = np.stack([tok[s:s + T] for s in st]).astype(np.int64); y = np.stack([tok[s + 1:s + T + 1] for s in st]).astype(np.int64)
np.concatenate([x.reshape(-1), y.reshape(-1)]).astype(np.int32).tofile("batch.bin")
X, Y = torch.tensor(x).cuda(), torch.tensor(y).cuda()
L = len(m.blocks)
for prec in ("fp32", "bf16"):  # fp32 — истина для оценки шума bf16
    m.zero_grad()
    with torch.autocast("cuda", torch.bfloat16, enabled=prec == "bf16"):
        loss = m(X, Y)
    loss.backward()
    print(f"PyTorch {prec}: loss {loss.item():.6f}")
    flat({n: p.grad for n, p in m.named_parameters()}, L).tofile("grads_torch.bin" if prec == "bf16" else "grads_fp32.bin")
if len(sys.argv) > 1 and sys.argv[1] == "time":
    for mode in ("eager", "compile"):
        f = torch.compile(m) if mode == "compile" else m
        def step():
            with torch.autocast("cuda", torch.bfloat16):
                l = f(X, Y)
            l.backward()
        for _ in range(3): step()
        torch.cuda.synchronize(); r = []
        for _ in range(5):
            t0 = time.time(); step(); torch.cuda.synchronize(); r.append(time.time() - t0)
        print(f"PyTorch {mode}: вперёд+назад {statistics.median(r)*1000:.1f} мс на {B}×{T} токенов, {B*T/statistics.median(r):.0f} ток/с")
