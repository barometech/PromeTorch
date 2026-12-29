"""Сверка CUDA-ядер delta-rule PromeTorch (libdeltarule.so) с эталонной рекурсией в fp64.
Эталон — прямая последовательная формула и autograd (только как оракул для проверки)."""
import ctypes
import sys

import torch

lib = ctypes.CDLL("./libdeltarule.so")
lib.dr_fwd_saved_floats.restype = ctypes.c_int64
lib.dr_bwd_scratch_floats.restype = ctypes.c_int64
P = ctypes.c_void_p


def ref(q, k, v, g, beta, scale):
    B, T, H, K = q.shape
    V = v.shape[-1]
    S = torch.zeros(B, H, K, V, dtype=q.dtype, device=q.device)
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        pred = torch.einsum('bhk,bhkv->bhv', k[:, t], S)
        S = S + torch.einsum('bhk,bhv->bhkv', k[:, t], (v[:, t] - pred) * beta[:, t][..., None])
        out.append(torch.einsum('bhk,bhkv->bhv', q[:, t] * scale, S))
    return torch.stack(out, 1), S


def run(B, T, H, K, V, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    q = torch.nn.functional.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
    v = torch.randn(B, T, H, V, device=dev)
    g = -torch.rand(B, T, H, device=dev) * 0.2
    beta = torch.rand(B, T, H, device=dev)
    do = torch.randn(B, T, H, V, device=dev)
    scale = K ** -0.5
    # эталон fp64 + autograd
    xs = [t.double().clone().requires_grad_() for t in (q, k, v, g, beta)]
    o_ref, S_ref = ref(*xs, scale)
    o_ref.backward(do.double())
    # PromeTorch-ядра
    o = torch.empty(B, T, H, V, device=dev)
    saved = torch.empty(lib.dr_fwd_saved_floats(B, T, H, K, V), device=dev)
    Sf = torch.empty(B, H, K, V, device=dev)
    rc = lib.dr_forward(P(q.data_ptr()), P(k.data_ptr()), P(v.data_ptr()), P(g.data_ptr()), P(beta.data_ptr()),
                        P(o.data_ptr()), P(saved.data_ptr()), P(Sf.data_ptr()),
                        B, T, H, K, V, ctypes.c_float(scale), None)
    assert rc == 0, f"forward rc={rc}"
    scratch = torch.empty(lib.dr_bwd_scratch_floats(B, T, H, K, V), device=dev)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dg, db = torch.empty_like(g), torch.empty_like(beta)
    rc = lib.dr_backward(P(q.data_ptr()), P(k.data_ptr()), P(v.data_ptr()), P(g.data_ptr()), P(beta.data_ptr()),
                         P(do.data_ptr()), P(saved.data_ptr()), P(scratch.data_ptr()),
                         P(dq.data_ptr()), P(dk.data_ptr()), P(dv.data_ptr()), P(dg.data_ptr()), P(db.data_ptr()),
                         B, T, H, K, V, ctypes.c_float(scale), None)
    assert rc == 0, f"backward rc={rc}"
    torch.cuda.synchronize()
    ok = True

    def cmp(name, a, b):
        nonlocal ok
        err = float((a.double() - b).abs().max() / b.abs().max().clamp(min=1e-12))
        good = err < 2e-4
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'} {name:6s} отн.ошибка {err:.2e}")

    print(f"B={B} T={T} H={H} K={K} V={V}")
    cmp("o", o, o_ref.detach())
    cmp("Sfin", Sf, S_ref.detach())
    for name, mine, x in zip(("dq", "dk", "dv", "dg", "dbeta"), (dq, dk, dv, dg, db), xs):
        cmp(name, mine, x.grad)
    return ok


if __name__ == "__main__":
    allok = True
    for shp in ((1, 64, 1, 32, 32), (2, 192, 2, 64, 64), (1, 256, 2, 128, 128)):
        allok &= run(*shp)
    print("ИТОГ:", "ВСЁ СОВПАЛО" if allok else "ЕСТЬ РАСХОЖДЕНИЯ")
    sys.exit(0 if allok else 1)
