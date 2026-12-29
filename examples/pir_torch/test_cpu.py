"""Проверки лаборатории на CPU (эталонные ядра). На GPU тот же файл сверяет fla-ядра с эталоном."""
import math
import sys

import torch

import scans
from models import Cfg, LM, matched, n_params

torch.manual_seed(0)
dev = "cuda" if (len(sys.argv) > 1 and sys.argv[1] == "gpu") else "cpu"
ok = True


def check(name, cond, info=""):
    global ok
    print(("OK  " if cond else "FAIL"), name, info, flush=True)
    ok &= bool(cond)


# 1. Скан: малые гейты не дают NaN (баг исходного порта: exp(-A) при a <= 0.004)
x = torch.randn(2, 64, 8, device=dev)
g = torch.full((2, 64, 8), math.log(1e-3), device=dev)
o, _ = scans.hgrn_scan(x, g)
check("hgrn: гейт 1e-3 без NaN", torch.isfinite(o).all().item())

# 2. Delta-rule: запись пары ключ→значение и чтение по тому же ключу возвращает значение
B, T, H, K = 1, 3, 1, 8
k = torch.nn.functional.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
v = torch.randn(B, T, H, K, device=dev)
q = k.clone() * K ** 0.5  # компенсируем scale = K^-0.5 внутри
gz = torch.zeros(B, T, H, device=dev)
beta = torch.ones(B, T, H, device=dev)
oo, _ = scans.gdn_ref(q, k, v, gz, beta)
check("delta-rule: чтение по ключу = записанное значение", torch.allclose(oo[0, 0], v[0, 0], atol=1e-4),
      f"err={float((oo[0,0]-v[0,0]).abs().max()):.2e}")
# перезапись того же ключа стирает старое значение (в отличие от суммирования)
k2 = torch.cat([k[:, :1], k[:, :1]], 1)
v2 = torch.randn(B, 2, H, K, device=dev)
o2, _ = scans.gdn_ref(k2 * K ** 0.5, k2, v2, gz[:, :2], beta[:, :2])
check("delta-rule: перезапись ключа", torch.allclose(o2[0, 1], v2[0, 1], atol=1e-4))

# 3. На GPU: fla-ядра против эталона, вперёд и градиенты
if dev == "cuda" and scans.have_fla():
    for T_ in (64, 1000):
        x = torch.randn(2, T_, 64, device=dev, requires_grad=True)
        g = (torch.rand(2, T_, 64, device=dev) * -3).requires_grad_()
        o1, _ = scans.hgrn_scan(x, g)
        scans.FORCE_REF = True
        o2, _ = scans.hgrn_scan(x, g)
        scans.FORCE_REF = False
        gr1 = torch.autograd.grad(o1.sum(), (x, g))
        gr2 = torch.autograd.grad(o2.sum(), (x, g))
        check(f"fla hgrn = эталон T={T_}", torch.allclose(o1, o2, atol=1e-3, rtol=1e-3),
              f"{float((o1-o2).abs().max()):.1e}")
        check(f"fla hgrn градиенты T={T_}", all(torch.allclose(a_, b_, atol=1e-2, rtol=1e-2) for a_, b_ in zip(gr1, gr2)))
        Bq, Hq, Kq = 2, 4, 64
        q = torch.nn.functional.normalize(torch.randn(Bq, T_, Hq, Kq, device=dev), dim=-1).bfloat16().requires_grad_()
        kk = torch.nn.functional.normalize(torch.randn(Bq, T_, Hq, Kq, device=dev), dim=-1).bfloat16().requires_grad_()
        vv = torch.randn(Bq, T_, Hq, Kq, device=dev).bfloat16().requires_grad_()
        gg = (-torch.rand(Bq, T_, Hq, device=dev) * 0.1).requires_grad_()
        bb = torch.rand(Bq, T_, Hq, device=dev).bfloat16().requires_grad_()
        o1, _ = scans.gdn_scan(q, kk, vv, gg, bb)
        scans.FORCE_REF = True
        o2, _ = scans.gdn_scan(q, kk, vv, gg, bb)
        scans.FORCE_REF = False
        err = float((o1.float() - o2.float()).abs().max() / o2.float().abs().max())
        check(f"fla gated delta = эталон T={T_}", err < 2e-2, f"отн.ошибка {err:.1e}")

# 4. Все модели: вперёд/назад, loss ~ ln V на старте, подгонка параметров
V = 16064
for layers in ("attn*4", "pir*4", "gdn*4", "pir2*4", "pir2,attn,pir2,attn", "pir2nodiag*4"):
    c = Cfg(vocab=V, d=128, layers=layers, gdn_heads=2, pir_np=2)
    c = matched(c, 3_000_000)
    m = LM(c).to(dev)
    idx = torch.randint(0, V, (2, 32), device=dev)
    loss = m(idx, torch.randint(0, V, (2, 32), device=dev))
    loss.backward()
    nograd = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    check(f"{layers:22s} params={n_params(m)/1e6:.2f}M loss={loss.item():.3f}",
          abs(loss.item() - math.log(V)) < 0.5 and not nograd, f"без градиента: {nograd[:3]}")

# 5. PIR: начальный горизонт памяти больше 2 токенов (баг порта: все слои ~2 токена)
c = Cfg(vocab=V, d=128, layers="pir*1", pir_np=4, horizon_min=4, horizon_max=4096)
m = LM(c)
a0 = torch.sigmoid(torch.cat([s.bias for s in m.blocks[0].mix.scans])).detach()
hor = 1 / (1 - a0)
check("PIR: спектр горизонтов на старте", hor.min() > 3 and hor.max() > 1000,
      f"min={hor.min():.1f} max={hor.max():.0f}")

print("ИТОГ:", "ВСЁ ПРОШЛО" if ok else "ЕСТЬ ОШИБКИ")
sys.exit(0 if ok else 1)
