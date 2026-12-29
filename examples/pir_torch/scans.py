"""Рекуррентные ядра для PIR-лаборатории.

На GPU берутся ядра flash-linear-attention (MIT, fla-org). На CPU и для проверки
работают эталонные последовательные реализации на fp32 — медленные, но точные.

hgrn_scan:   h_t = exp(g_t) * h_{t-1} + x_t           (диагональное векторное состояние)
gdn_scan:    S_t = exp(g_t) * S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T,  o_t = S_t q_t
             (gated delta rule, матричное состояние на голову)
"""
import torch
import torch.nn.functional as F

try:  # GPU-ядра
    from fla.ops.hgrn import chunk_hgrn as _fla_hgrn
except Exception:  # pragma: no cover
    _fla_hgrn = None
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gdn
except Exception:  # pragma: no cover
    _fla_gdn = None

FORCE_REF = False  # тесты выставляют True, чтобы сравнить ядро с эталоном


def hgrn_ref(x, g, h0=None):
    """x, g: [B, T, D]; g = log a_t <= 0. Возвращает (o [B,T,D], h_T [B,D])."""
    B, T, D = x.shape
    xf, gf = x.float(), g.float()
    h = torch.zeros(B, D, dtype=torch.float32, device=x.device) if h0 is None else h0.float()
    out = []
    for t in range(T):
        h = gf[:, t].exp() * h + xf[:, t]
        out.append(h)
    return torch.stack(out, 1).to(x.dtype), h


def hgrn_scan(x, g, h0=None, final_state=False):
    if (not FORCE_REF) and _fla_hgrn is not None and x.is_cuda:
        o, hT = _fla_hgrn(x, g, initial_state=h0, output_final_state=final_state)
        return o, hT
    o, hT = hgrn_ref(x, g, h0)
    return o, (hT if final_state else None)


def gdn_ref(q, k, v, g, beta, S0=None):
    """q,k: [B,T,H,K]; v: [B,T,H,V]; g, beta: [B,T,H]. q,k уже L2-нормированы.
    Возвращает (o [B,T,H,V], S_T [B,H,K,V])."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    qf, kf, vf, gf, bf = (t.float() for t in (q, k, v, g, beta))
    S = torch.zeros(B, H, K, V, dtype=torch.float32, device=q.device) if S0 is None else S0.float()
    scale = K ** -0.5
    out = []
    for t in range(T):
        kt, vt, qt = kf[:, t], vf[:, t], qf[:, t]          # [B,H,K] [B,H,V] [B,H,K]
        S = S * gf[:, t].exp()[..., None, None]
        pred = torch.einsum('bhk,bhkv->bhv', kt, S)          # что сейчас хранится по ключу
        S = S + torch.einsum('bhk,bhv->bhkv', kt, (vt - pred) * bf[:, t][..., None])
        out.append(torch.einsum('bhk,bhkv->bhv', qt * scale, S))
    return torch.stack(out, 1).to(q.dtype), S


def gdn_scan(q, k, v, g, beta, S0=None, final_state=False):
    if (not FORCE_REF) and _fla_gdn is not None and q.is_cuda:
        o, ST = _fla_gdn(q, k, v, g, beta, scale=q.shape[-1] ** -0.5, initial_state=S0,
                         output_final_state=final_state, use_qk_l2norm_in_kernel=False)
        return o, ST
    o, ST = gdn_ref(q, k, v, g, beta, S0)
    return o, (ST if final_state else None)


def have_fla():
    return _fla_hgrn is not None and _fla_gdn is not None
