"""Модели PIR-лаборатории: одинаковый каркас (pre-norm, SwiGLU, tied-эмбеддинги),
отличается только смеситель последовательности.

mixer:
  attn  — причинное внимание (SDPA/FlashAttention) с RoPE, бейзлайн-трансформер;
  pir   — PIR как был (NP последовательных диагональных сканов в блоке), но с тремя
          исправлениями аудита: скан без NaN (log-пространство только у неположительных
          сумм), гейты в fp32, начальный горизонт памяти задаётся bias'ом, а не ~2 токена;
  gdn   — Gated DeltaNet (arXiv:2412.06464): матричное состояние, delta-rule, бейзлайн;
  pir2  — PIR v-next: delta-rule с многомасштабным спектром распада по головам (идея PIR)
          + параллельный многомасштабный диагональный путь PIR;
слои задаются строкой, например "pir2*5,attn,pir2*5,attn" — гибрид.
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from scans import hgrn_scan, gdn_scan


@dataclass
class Cfg:
    vocab: int = 16004
    d: int = 512
    layers: str = "attn*8"
    head_dim: int = 64          # внимание
    gdn_heads: int = 4          # delta-rule: головы (head_dim = d // gdn_heads)
    pir_np: int = 4             # PIR: число последовательных сканов в блоке
    mlp_hidden: int = 0         # 0 = 8/3*d, округлённо до 64
    neg_eig: bool = False       # beta в (0, 2): отрицательные собственные значения
    horizon_min: float = 4.0    # спектр горизонтов памяти, токенов
    horizon_max: float = 4096.0
    max_len: int = 4096
    rope_base: float = 10000.0
    extra: dict = field(default_factory=dict)

    def layer_list(self):
        out = []
        for part in self.layers.split(","):
            if "*" in part:
                name, n = part.split("*")
                out += [name.strip()] * int(n)
            else:
                out.append(part.strip())
        return out


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w


def horizons(n, hmin, hmax):
    """n горизонтов памяти, равномерно в лог-шкале."""
    return torch.exp(torch.linspace(math.log(hmin), math.log(hmax), n))


def rope_cache(T, dim, base, device):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x [B,H,T,Dh], полный спектр (урок «RoPE dim/2» из журнала)
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)


class Attn(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.h = c.d // c.head_dim
        self.dh = c.head_dim
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)
        self.base = c.rope_base

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        cos, sin = rope_cache(T, self.dh, self.base, x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class DiagScan(nn.Module):
    """Один диагональный скан PIR: a = sigmoid(z + b) в fp32, h = a*h + (1-a)*v (EMA-форма,
    норма состояния ограничена — урок журнала 2026-07-31). bias задаёт горизонт 1/(1-a)."""

    def __init__(self, d_in, d, hmin, hmax):
        super().__init__()
        self.z = nn.Linear(d_in, d, bias=False)
        self.v = nn.Linear(d_in, d, bias=False)
        h = horizons(d, hmin, hmax)[torch.randperm(d)]
        a0 = 1.0 - 1.0 / h
        self.bias = nn.Parameter(torch.log(a0) - torch.log1p(-a0))  # logit(a0)

    def forward(self, s):
        z = self.z(s).float() + self.bias
        g = F.logsigmoid(z)                     # log a <= 0
        x = torch.sigmoid(-z) * self.v(s).float()   # (1 - a) * v
        y, _ = hgrn_scan(x, g)
        return y.to(s.dtype)


class PIR(nn.Module):
    """PIR-смеситель: pir_np последовательных диагональных сканов с разными диапазонами
    горизонтов; каждый — с остатком внутри смесителя (как в исходной архитектуре)."""

    def __init__(self, c: Cfg):
        super().__init__()
        hs = horizons(c.pir_np + 1, c.horizon_min, c.horizon_max).tolist()
        self.norms = nn.ModuleList([RMSNorm(c.d) for _ in range(c.pir_np)])
        self.scans = nn.ModuleList([DiagScan(c.d, c.d, hs[i], hs[i + 1]) for i in range(c.pir_np)])
        self.outs = nn.ModuleList([nn.Linear(c.d, c.d, bias=False) for _ in range(c.pir_np)])

    def forward(self, x):
        h = x
        for n, s, o in zip(self.norms, self.scans, self.outs):
            h = h + o(s(n(h)))
        return h - x


class ShortConv(nn.Module):
    def __init__(self, d, k=4):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, groups=d, padding=k - 1, bias=False)

    def forward(self, x):  # [B,T,D]
        return F.silu(self.conv(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2))


class DeltaMixer(nn.Module):
    """Gated delta rule (arXiv:2412.06464). spectrum=True — PIR-спектр: каждая голова
    стартует со своим горизонтом памяти от horizon_min до horizon_max (лог-шкала);
    diag=True — плюс параллельный многомасштабный диагональный путь PIR."""

    def __init__(self, c: Cfg, spectrum: bool, diag: bool):
        super().__init__()
        d, H = c.d, c.gdn_heads
        self.H, self.K = H, d // H
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.cq, self.ck, self.cv = ShortConv(d), ShortConv(d), ShortConv(d)
        self.b = nn.Linear(d, H, bias=True)
        self.a = nn.Linear(d, H, bias=False)
        self.gate = nn.Linear(d, d, bias=False)
        self.onorm = RMSNorm(self.K)
        self.neg = c.neg_eig
        # распад g = -exp(A_log) * softplus(a(x) + dt_bias); на старте g ~ -1/горизонт
        if spectrum:
            h = horizons(H, c.horizon_min, c.horizon_max)
        else:  # как в Mamba2/GDN: dt ~ U(1e-3, 1e-1) в лог-шкале, A ~ U(1, 16)
            h = 1.0 / (torch.exp(torch.empty(H).uniform_(math.log(1e-3), math.log(1e-1)))
                       * torch.empty(H).uniform_(1, 16))
        dt = (1.0 / h).clamp(min=1e-6)
        self.A_log = nn.Parameter(torch.zeros(H))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # softplus^-1(dt)
        self.diag = DiagScan(d, d, c.horizon_min, c.horizon_max) if diag else None
        self.o = nn.Linear(d * (2 if diag else 1), d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        H, K = self.H, self.K
        q = F.normalize(self.cq(self.q(x)).view(B, T, H, K).float(), dim=-1)
        k = F.normalize(self.ck(self.k(x)).view(B, T, H, K).float(), dim=-1)
        v = self.cv(self.v(x)).view(B, T, H, K)
        beta = torch.sigmoid(self.b(x).float()) * (2.0 if self.neg else 1.0)
        g = -self.A_log.float().exp() * F.softplus(self.a(x).float() + self.dt_bias)
        dt = v.dtype  # под autocast это bf16: q, k, v, beta в ядро идут одного типа, g — fp32
        o, _ = gdn_scan(q.to(dt), k.to(dt), v, g, beta.to(dt))
        o = self.onorm(o).reshape(B, T, D) * F.silu(self.gate(x))
        if self.diag is not None:
            o = torch.cat([o, self.diag(x)], -1)
        return self.o(o)


class MLP(nn.Module):
    def __init__(self, d, hid):
        super().__init__()
        self.wi = nn.Linear(d, 2 * hid, bias=False)
        self.wo = nn.Linear(hid, d, bias=False)

    def forward(self, x):
        a, b = self.wi(x).chunk(2, -1)
        return self.wo(F.silu(a) * b)


def make_mixer(name, c):
    if name == "attn":
        return Attn(c)
    if name == "pir":
        return PIR(c)
    if name == "gdn":
        return DeltaMixer(c, spectrum=False, diag=False)
    if name == "pir2":
        return DeltaMixer(c, spectrum=True, diag=True)
    if name == "pir2nodiag":
        return DeltaMixer(c, spectrum=True, diag=False)
    raise ValueError(name)


class Block(nn.Module):
    def __init__(self, name, c, hid):
        super().__init__()
        self.n1, self.n2 = RMSNorm(c.d), RMSNorm(c.d)
        self.mix = make_mixer(name, c)
        self.mlp = MLP(c.d, hid)

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        return x + self.mlp(self.n2(x))


class LM(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        hid = c.mlp_hidden or int(round(8 / 3 * c.d / 64)) * 64
        self.emb = nn.Embedding(c.vocab, c.d)
        names = c.layer_list()
        self.blocks = nn.ModuleList([Block(n, c, hid) for n in names])
        self.norm = RMSNorm(c.d)
        self.apply(self._init)
        # выходные проекции ветвей — меньше, чтобы остаточный поток не раздувался по глубине
        s = 0.02 / math.sqrt(2 * len(names))
        for n_, p in self.named_parameters():
            if n_.endswith(("mlp.wo.weight", "mix.o.weight")) or ".outs." in n_:
                nn.init.normal_(p, std=s)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None and m.bias.dim() == 1 and m.bias.numel() > 64:
                pass  # bias сканов задан осмысленно в конструкторе
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None, loss_mask=None):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        logits = F.linear(self.norm(x), self.emb.weight)  # tied
        if targets is None:
            return logits
        lf = logits.float().view(-1, logits.size(-1))
        if loss_mask is None:
            return F.cross_entropy(lf, targets.reshape(-1), ignore_index=-100)
        l = F.cross_entropy(lf, targets.reshape(-1), reduction="none")
        m = loss_mask.reshape(-1).float()
        return (l * m).sum() / m.sum().clamp(min=1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def matched(c: Cfg, target: int):
    """Подбирает mlp_hidden так, чтобы число параметров совпало с target (±1%)."""
    lo, hi = 64, 16 * c.d
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2 // 64 * 64 or 64
        c.mlp_hidden = mid
        n = n_params(LM(c))
        best = (mid, n)
        if abs(n - target) / target < 0.01:
            break
        if n < target:
            lo = mid + 64
        else:
            hi = mid - 64
    c.mlp_hidden = best[0]
    return c
