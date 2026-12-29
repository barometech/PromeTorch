"""Веса PyTorch-лаборатории (models.py, mixer gdn) ↔ плоский fp32-блоб в раскладке train_pir_delta.cu.
   python pt2bin.py модель.pt выход.bin         — веса
Раскладка слоя: [Win = q,k,v,gate,b.weight,a.weight | conv = cq,ck,cv | o | mlp.wi | mlp.wo]
                [n1, n2, A_log, dt_bias, b.bias, onorm]; в конце emb, norm."""
import sys
import numpy as np
import torch


def order(sd, L):
    out = []
    for l in range(L):
        p = f"blocks.{l}."
        m = p + "mix."
        out += [m + "q.weight", m + "k.weight", m + "v.weight", m + "gate.weight", m + "b.weight", m + "a.weight",
                m + "cq.conv.weight", m + "ck.conv.weight", m + "cv.conv.weight", m + "o.weight",
                p + "mlp.wi.weight", p + "mlp.wo.weight",
                p + "n1.w", p + "n2.w", m + "A_log", m + "dt_bias", m + "b.bias", m + "onorm.w"]
    return out + ["emb.weight", "norm.w"]


def flat(d, L):
    return np.concatenate([d[n].detach().float().reshape(-1).cpu().numpy() for n in order(d, L)]).astype(np.float32)


if __name__ == "__main__":
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    L = len([1 for k in ck["model"] if k.endswith("n1.w")])
    a = flat(ck["model"], L)
    a.tofile(sys.argv[2])
    print("параметров", a.size, "слоёв", L)
