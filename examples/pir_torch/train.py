"""Обучение моделей PIR-лаборатории (1 GPU или DDP через torchrun).

Честное сравнение: у всех моделей один порядок батчей (seed), одно расписание LR, одни
токены; число параметров подгоняется под --params через ширину MLP.
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist

from models import Cfg, LM, matched, n_params


def ready_shards(data):
    out = []
    for p in sorted(glob.glob(os.path.join(data, "*_*.bin"))):
        if os.path.exists(p + ".done"):
            out.append(p)
    return out


class Loader:
    """Случайные окна длины T+1 из готовых шардов, вероятность шарда ∝ его размеру.
    Хвост шарда, ушедший в val, исключается. Каждые 200 шагов список шардов обновляется,
    так что обучение может начаться, пока данные ещё докачиваются."""

    def __init__(self, data, T, B, seed, rank, world):
        self.data, self.T, self.B = data, T, B
        self.rng = np.random.default_rng(seed * 1000 + rank)
        vf = open(os.path.join(data, "VAL_FROM")).read().split()
        self.val_shard, self.val_from = vf[0], int(vf[1])
        self.refresh()

    def refresh(self):
        self.shards, self.sizes = [], []
        for p in ready_shards(self.data):
            m = np.memmap(p, dtype=np.uint16, mode="r")
            n = self.val_from if os.path.basename(p) == self.val_shard else m.size
            if n > self.T + 1:
                self.shards.append(m)
                self.sizes.append(n)
        w = np.asarray(self.sizes, dtype=np.float64)
        self.p = w / w.sum()
        self.total = int(w.sum())

    def batch(self):
        idx = self.rng.choice(len(self.shards), size=self.B, p=self.p)
        rows = []
        for i in idx:
            s = self.rng.integers(0, self.sizes[i] - self.T - 1)
            rows.append(np.asarray(self.shards[i][s: s + self.T + 1], dtype=np.int64))
        x = torch.from_numpy(np.stack(rows))
        return x[:, :-1].contiguous(), x[:, 1:].contiguous()


def val_batches(data, T, B, n):
    v = np.memmap(os.path.join(data, "val.bin"), dtype=np.uint16, mode="r")
    step = (v.size - T - 1) // (n * B)
    out = []
    for j in range(n):
        rows = [np.asarray(v[(j * B + i) * step:(j * B + i) * step + T + 1], dtype=np.int64) for i in range(B)]
        x = torch.from_numpy(np.stack(rows))
        out.append((x[:, :-1], x[:, 1:]))
    return out


class SftLoader:
    """SFT: окна длины T, начинающиеся на границе диалога (doc-aligned); маска лосса —
    только ответ ассистента и EOS (биты из корпуса v8)."""

    def __init__(self, d, split, T, B, seed, rank):
        self.T, self.B = T, B
        self.t = np.memmap(os.path.join(d, f"{split}.u16"), dtype=np.uint16, mode="r")
        self.m = np.unpackbits(np.fromfile(os.path.join(d, f"{split}.maskbits"), dtype=np.uint8))[: self.t.size]
        doc = np.fromfile(os.path.join(d, f"{split}.docidx"), dtype=np.int64)
        self.starts = doc[doc < self.t.size - T - 1]
        self.rng = np.random.default_rng(seed * 1000 + rank)
        self.total = int(self.t.size)

    def refresh(self):
        pass

    def _rows(self, starts):
        x = np.stack([np.asarray(self.t[s: s + self.T + 1], dtype=np.int64) for s in starts])
        m = np.stack([self.m[s + 1: s + self.T + 1] for s in starts])
        x = torch.from_numpy(x)
        return x[:, :-1].contiguous(), x[:, 1:].contiguous(), torch.from_numpy(m.astype(np.float32))

    def batch(self):
        return self._rows(self.rng.choice(self.starts, size=self.B))

    def val(self, n):
        idx = np.linspace(0, len(self.starts) - 1, n * self.B).astype(np.int64)
        return [self._rows(self.starts[idx[j * self.B:(j + 1) * self.B]]) for j in range(n)]


def flops_per_token(model, c, T):
    n = n_params(model) - c.vocab * c.d  # эмбеддинги не считаются, голова tied — считается ниже
    f = 6 * (n + c.vocab * c.d)
    n_attn = sum(1 for x in c.layer_list() if x == "attn")
    f += 6 * n_attn * c.d * T  # QK^T и PV, причинная половина * 2 прохода
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--gdn_heads", type=int, default=4)
    ap.add_argument("--pir_np", type=int, default=4)
    ap.add_argument("--neg_eig", type=int, default=0)
    ap.add_argument("--params", type=float, default=0, help="подогнать число параметров, млн")
    ap.add_argument("--vocab", type=int, default=16064)
    ap.add_argument("--tokens", type=float, required=True, help="млрд токенов обучения")
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--bs_tokens", type=int, default=262144, help="токенов на шаг (глобально)")
    ap.add_argument("--micro", type=int, default=16, help="последовательностей на GPU за проход")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--resume", default="")
    ap.add_argument("--max_minutes", type=float, default=0, help="жёсткий предел времени")
    ap.add_argument("--sft", default="", help="папка SFT-корпуса (train/val .u16 .maskbits .docidx)")
    ap.add_argument("--init", default="", help="веса претрейна для старта (оптимизатор новый)")
    a = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    dev = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    master = rank == 0
    os.makedirs(a.out, exist_ok=True)

    torch.manual_seed(a.seed)
    c = Cfg(vocab=a.vocab, d=a.d, layers=a.layers, gdn_heads=a.gdn_heads, pir_np=a.pir_np,
            neg_eig=bool(a.neg_eig), max_len=a.T)
    if a.params:
        c = matched(c, int(a.params * 1e6))
    torch.manual_seed(a.seed)
    model = LM(c).to(dev)
    N = n_params(model)
    fpt = flops_per_token(model, c, a.T)

    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (decay if p.dim() >= 2 and "emb" not in n_ else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=dev.type == "cuda")
    step0 = 0
    if a.init:
        sd = torch.load(a.init, map_location=dev)["model"]
        model.load_state_dict(sd)
        if master:
            print("старт с весов", a.init, flush=True)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step0 = ck["step"]
    fwd = torch.compile(model) if (a.compile and dev.type == "cuda") else model
    if ddp:
        fwd = torch.nn.parallel.DistributedDataParallel(fwd, device_ids=[local])

    per_step_seqs = a.bs_tokens // a.T
    assert per_step_seqs % (a.micro * world) == 0, "bs_tokens должен делиться на T*micro*world"
    accum = per_step_seqs // (a.micro * world)
    steps = int(a.tokens * 1e9 // a.bs_tokens)
    if a.sft:
        loader = SftLoader(a.sft, "train", a.T, a.micro, a.seed, rank)
        vb = SftLoader(a.sft, "val", a.T, a.micro, a.seed, 0).val(16)
    else:
        while not os.path.exists(os.path.join(a.data, "VAL_FROM")):
            time.sleep(10)
        loader = Loader(a.data, a.T, a.micro, a.seed, rank, world)
        vb = [(x, y, None) for x, y in val_batches(a.data, a.T, a.micro, 8)]

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = (s - a.warmup) / max(1, steps - a.warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot = 0.0
        f = fwd.module if ddp else fwd
        for x, y, mk in vb:
            with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
                tot += f(x.to(dev), y.to(dev), None if mk is None else mk.to(dev)).item()
        model.train()
        return tot / len(vb)

    log = open(os.path.join(a.out, "log.jsonl"), "a") if master else None
    if master:
        meta = dict(name=a.name, layers=a.layers, d=a.d, params=N, mlp_hidden=c.mlp_hidden,
                    steps=steps, accum=accum, world=world, tokens=a.tokens, T=a.T, lr=a.lr,
                    flops_per_token=fpt)
        print(json.dumps(meta, ensure_ascii=False), flush=True)
        log.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")

    t_start = time.time()
    t0, tok0 = time.time(), 0
    model.train()
    for s in range(step0, steps):
        if s % 200 == 0:
            loader.refresh()
        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        loss_acc = 0.0
        for k in range(accum):
            bt = loader.batch()
            x, y = bt[0].to(dev, non_blocking=True), bt[1].to(dev, non_blocking=True)
            mk = bt[2].to(dev, non_blocking=True) if len(bt) > 2 else None
            ctx = fwd.no_sync() if (ddp and k < accum - 1) else torch.enable_grad()
            with ctx:
                with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
                    loss = fwd(x, y, mk)
                (loss / accum).backward()
            loss_acc += loss.item() / accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tok0 += a.bs_tokens
        if master and (s % 20 == 0 or s == steps - 1):
            el = time.time() - t0
            tps = tok0 / el
            mfu = tps * fpt / (312e12 * world)
            rec = dict(step=s, loss=round(loss_acc, 4), lr=lr_at(s), gnorm=round(float(gn), 3),
                       tok_s=int(tps), mfu=round(mfu, 3), data_tokens=loader.total,
                       elapsed_min=round((time.time() - t_start) / 60, 1))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t0, tok0 = time.time(), 0
        if (s + 1) % a.eval_every == 0 or s == steps - 1:
            vl = evaluate()
            if master:
                rec = dict(step=s, val_loss=round(vl, 4), tokens_seen=(s + 1) * a.bs_tokens)
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
        stop = a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes
        if master and ((s + 1) % a.save_every == 0 or s == steps - 1 or stop):
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s + 1,
                        "cfg": c.__dict__}, os.path.join(a.out, "ckpt.pt.tmp"))
            os.replace(os.path.join(a.out, "ckpt.pt.tmp"), os.path.join(a.out, "ckpt.pt"))
        if stop:
            if master:
                print("СТОП по времени", flush=True)
            break
    if master:
        vl = evaluate()
        res = dict(name=a.name, params=N, final_val_loss=round(vl, 4), steps_done=s + 1,
                   minutes=round((time.time() - t_start) / 60, 1))
        print("RESULT", json.dumps(res), flush=True)
        open(os.path.join(a.out, "result.json"), "w").write(json.dumps(res))
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
