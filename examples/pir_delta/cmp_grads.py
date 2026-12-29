"""Градиенты тренера PromeTorch (bf16) и PyTorch (bf16) против истины PyTorch fp32 — по типам тензоров,
худшее по всем слоям: показывает, что расхождение PromeTorch того же порядка, что шум bf16 у самого PyTorch."""
import numpy as np
P = np.fromfile("grads_prome.bin", np.float32); Tb = np.fromfile("grads_torch.bin", np.float32); R = np.fromfile("grads_fp32.bin", np.float32)
D, H, F, V, L = 1024, 8, 2752, 16064, 16
sizes = [("Win", (4 * D + 2 * H) * D), ("conv", 3 * D * 4), ("o", D * D), ("wi", 2 * F * D), ("wo", D * F),
         ("n1", D), ("n2", D), ("A_log", H), ("dt_bias", H), ("b.bias", H), ("onorm", 128)]
rel = lambda x, y: float(np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-30))
off = 0; worst = {}
def put(nm, sl):
    a, b = rel(P[sl], R[sl]), rel(Tb[sl], R[sl])
    w = worst.setdefault(nm, [0, 0, 0, 0]); w[0] = max(w[0], a); w[1] = max(w[1], b); w[2] += a; w[3] += b
for l in range(L):
    for nm, n in sizes:
        put(nm, slice(off, off + n)); off += n
for nm, n in (("emb", V * D), ("norm", D)):
    put(nm, slice(off, off + n)); off += n
assert off == P.size == Tb.size == R.size
print(f"  {'тензор':10s} {'PromeTorch bf16':>22s} {'PyTorch bf16':>22s}   (худшее / среднее по слоям, отн. ошибка к fp32)")
for nm, (a, b, sa, sb) in worst.items():
    k = L if nm not in ("emb", "norm") else 1
    print(f"  {nm:10s} {a:10.2e} / {sa/k:9.2e} {b:10.2e} / {sb/k:9.2e}")
cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
print(f"косинус с fp32 всего градиента: PromeTorch {cos(P, R):.6f}, PyTorch bf16 {cos(Tb, R):.6f}")
