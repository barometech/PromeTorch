"""Генерация и многоходовые беседы для проверки весов (всегда печатается «промпт → ответ»).

Формат беседы — как у PIR v7/v8: [USER=16001] реплика [ASST=16002] ответ [EOS=16003].
Режимы: жадный и с температурой (0.5, top_p 0.9, штраф повтора 1.1) — оба, как в стендах проекта.
"""
import argparse
import json

import sentencepiece as spm
import torch

from models import Cfg, LM

USER, ASST, EOS = 16001, 16002, 16003

CONTINUE = ["Россия — ", "Лев Николаевич Толстой родился", "Фотосинтез — это процесс,",
            "В 1961 году Юрий Гагарин"]
DIALOGS = [
    ["Привет!", "Как тебя зовут?"],
    ["Меня зовут Аня, я учусь на врача.", "Посоветуй, как готовиться к экзамену по анатомии.",
     "А как меня зовут и на кого я учусь?"],
    ["Мне тревожно перед собеседованием завтра.", "Что мне сказать, если спросят про слабые стороны?"],
    ["Кто написал «Войну и мир»?", "А в каком веке он жил?"],
    ["Меня повысили на работе!", "Как отметить?"],
    ["Объясни простыми словами, что такое фотосинтез."],
    ["Сколько будет 17 умножить на 3?"],
    ["У меня умерла собака."],
]


@torch.no_grad()
def sample(model, ids, max_new, temp, top_p, rep, stop, dev):
    x = torch.tensor([ids], device=dev)
    out = []
    for _ in range(max_new):
        with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
            logits = model(x)[0, -1].float()
        logits[16004:] = -1e9
        if rep != 1.0 and out:
            prev = torch.tensor(sorted(set(out[-64:])), device=dev)
            pl = logits[prev]
            logits[prev] = torch.where(pl > 0, pl / rep, pl * rep)
        if temp <= 0:
            nxt = int(logits.argmax())
        else:
            p = torch.softmax(logits / temp, -1)
            sp, si = p.sort(descending=True)
            keep = sp.cumsum(0) - sp < top_p  # токен, пересекающий порог, включается
            sp = sp * keep
            nxt = int(si[torch.multinomial(sp / sp.sum(), 1)])
        if nxt in stop:
            break
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device=dev)], 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spm", default="ru_bpe_16k.model")
    ap.add_argument("--mode", choices=["continue", "chat"], default="chat")
    ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev)
    c = Cfg(**{k: v for k, v in ck["cfg"].items() if k in Cfg.__dataclass_fields__})
    model = LM(c).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    sp = spm.SentencePieceProcessor(model_file=a.spm)
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    say(f"# {a.ckpt}  шаг {ck.get('step')}")
    for name, temp, rep in (("жадно", 0.0, 1.1), ("t=0.5", 0.5, 1.1)):
        say(f"\n## режим: {name}")
        if a.mode == "continue":
            for pr in CONTINUE:
                ids = sp.encode(pr)
                o = sample(model, ids, a.max_new, temp, 0.9, rep, {3}, dev)
                say(f"\n[промпт] {pr}\n[ответ] {sp.decode(o)}")
        else:
            for dlg in DIALOGS:
                ctx = []
                say("\n--- беседа")
                for turn in dlg:
                    ctx += [USER] + sp.encode(turn) + [ASST]
                    o = sample(model, ctx, a.max_new, temp, 0.9, rep, {EOS, 16000, 3}, dev)
                    ctx += o + [EOS]
                    say(f"[человек] {turn}\n[модель]  {sp.decode(o)}")
    if a.out:
        open(a.out, "w", encoding="utf-8").write("\n".join(lines))


if __name__ == "__main__":
    main()
