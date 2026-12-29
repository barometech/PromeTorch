"""Беседы с моделью PIR-Δ, которую считает PromeTorch (train_pir_delta --serve): сэмплинг как в gen.py
лаборатории (жадно и t=0.5, top_p 0.9, штраф повтора 1.1), печать всегда «промпт → ответ»."""
import argparse, subprocess, numpy as np, sentencepiece as spm

USER, ASST, EOS = 16001, 16002, 16003
CONTINUE = ["Россия — ", "Лев Николаевич Толстой родился", "Фотосинтез — это процесс,", "В 1961 году Юрий Гагарин"]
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


class Prome:
    def __init__(self, exe, weights):
        self.p = subprocess.Popen([exe, "--serve", "--init", weights], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def logits(self, ids):
        self.p.stdin.write((f"{len(ids)} " + " ".join(map(str, ids)) + "\n").encode()); self.p.stdin.flush()
        return np.frombuffer(self.p.stdout.read(16064 * 4), np.float32).copy()


def sample(m, ids, max_new, temp, top_p, rep, stop, rng):
    out = []
    for _ in range(max_new):
        lg = m.logits(ids + out)
        lg[16004:] = -1e9
        if rep != 1.0 and out:
            prev = np.array(sorted(set(out[-64:])))
            pl = lg[prev]; lg[prev] = np.where(pl > 0, pl / rep, pl * rep)
        if temp <= 0:
            nxt = int(lg.argmax())
        else:
            p = np.exp((lg - lg.max()) / temp); p /= p.sum()
            si = np.argsort(-p); sp = p[si]; keep = np.cumsum(sp) - sp < top_p
            sp = sp * keep; nxt = int(si[rng.choice(len(sp), p=sp / sp.sum())])
        if nxt in stop:
            break
        out.append(nxt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="./train_pir_delta")
    ap.add_argument("--w", required=True)
    ap.add_argument("--spm", default="ru_bpe_16k.model")
    ap.add_argument("--mode", choices=["continue", "chat"], default="chat")
    ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = Prome(a.exe, a.w); sp = spm.SentencePieceProcessor(model_file=a.spm); rng = np.random.default_rng(0)
    lines = []
    def say(s):
        print(s, flush=True); lines.append(s)
    say(f"# {a.w} (PromeTorch)")
    for name, temp in (("жадно", 0.0), ("t=0.5", 0.5)):
        say(f"\n## режим: {name}")
        if a.mode == "continue":
            for pr in CONTINUE:
                o = sample(m, sp.encode(pr), a.max_new, temp, 0.9, 1.1, {3}, rng)
                say(f"\n[промпт] {pr}\n[ответ] {sp.decode(o)}")
        else:
            for dlg in DIALOGS:
                ctx = []; say("\n--- беседа")
                for turn in dlg:
                    ctx += [USER] + sp.encode(turn) + [ASST]
                    o = sample(m, ctx, a.max_new, temp, 0.9, 1.1, {EOS, 16000, 3}, rng)
                    ctx += o + [EOS]
                    say(f"[человек] {turn}\n[модель]  {sp.decode(o)}")
    if a.out:
        open(a.out, "w", encoding="utf-8").write("\n".join(lines))


if __name__ == "__main__":
    main()
