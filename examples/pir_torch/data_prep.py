"""Скачивание и токенизация претрейн-корпуса прямо на арендованной машине.

Источники (все без токена HF):
  wiki  — wikimedia/wikipedia 20231101.ru (весь, ~1.6 млрд токенов)
  hq    — epfml/FineWeb2-HQ rus_Cyrl, читается ТОЛЬКО столбец text (embeddings занимают 2/3 файла)
  fw2   — HuggingFaceFW/fineweb-2 rus_Cyrl (добивка)
Выход: <out>/<src>_<NNNN>.bin — uint16, документы разделены EOS (id 3) — и <out>/val.bin
(последние ~5 млн токенов Википедии, в обучение не попадают). Файл .done пишется, когда шард
готов целиком: тренер берёт только готовые шарды, поэтому может стартовать до конца скачивания.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

EOS = 3
SP = None


def _init(model):
    global SP
    import sentencepiece as spm
    SP = spm.SentencePieceProcessor(model_file=model)


def _encode(texts):
    ids = SP.encode(texts)
    out = []
    for t in ids:
        out.extend(t)
        out.append(EOS)
    return np.asarray(out, dtype=np.uint16)


def tokenize_file(args):
    src, path, out_path, model, column = args
    if os.path.exists(out_path + ".done"):
        return out_path, int(os.path.getsize(out_path) // 2)
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    global SP
    if SP is None:
        _init(model)
    fs = HfFileSystem()
    pf = pq.ParquetFile(path, filesystem=fs)
    n = 0
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        for rg in range(pf.num_row_groups):
            texts = pf.read_row_group(rg, columns=[column]).column(0).to_pylist()
            arr = _encode([t for t in texts if t])
            arr.tofile(f)
            n += arr.size
    os.replace(tmp, out_path)
    open(out_path + ".done", "w").write(str(n))
    return out_path, n


def list_files(repo, pattern):
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    return sorted(fs.glob(f"datasets/{repo}/{pattern}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--spm", required=True)
    ap.add_argument("--hq_files", type=int, default=50)
    ap.add_argument("--fw2_files", type=int, default=0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--val_tokens", type=int, default=5_000_000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    jobs = []
    wiki = list_files("wikimedia/wikipedia", "20231101.ru/*.parquet")
    hq = list_files("epfml/FineWeb2-HQ", "rus_Cyrl/*.parquet")[: a.hq_files]
    fw2 = list_files("HuggingFaceFW/fineweb-2", "data/rus_Cyrl/train/*.parquet")[: a.fw2_files]
    print(f"wiki {len(wiki)} файлов, hq {len(hq)}, fw2 {len(fw2)}", flush=True)
    # чередуем источники, чтобы ранние готовые шарды были смесью, а не одной Википедией
    order = []
    for i in range(max(len(wiki), len(hq), len(fw2))):
        for src, lst in (("wiki", wiki), ("hq", hq), ("fw2", fw2)):
            if i < len(lst):
                order.append((src, lst[i]))
    for k, (src, p) in enumerate(order):
        jobs.append((src, p, os.path.join(a.out, f"{src}_{k:04d}.bin"), a.spm, "text"))

    t0 = time.time()
    # первый шард Википедии — сразу: его хвост становится val, и тренер вырезает этот хвост
    # из обучения (файл VAL_FROM: имя шарда и смещение) ещё до того, как начнёт читать данные
    first_out, n0 = tokenize_file(jobs[0])
    arr = np.memmap(first_out, dtype=np.uint16, mode="r")
    np.array(arr[-a.val_tokens:]).tofile(os.path.join(a.out, "val.bin"))
    open(os.path.join(a.out, "VAL_FROM"), "w").write(f"{os.path.basename(first_out)} {arr.size - a.val_tokens}")
    total = n0
    print(f"val готов: {a.val_tokens/1e6:.1f}M токенов из {os.path.basename(first_out)}", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.spm,)) as ex:
        for out_path, n in ex.map(tokenize_file, jobs[1:]):
            total += n
            el = time.time() - t0
            print(f"{os.path.basename(out_path)} {n/1e6:.1f}M  всего {total/1e9:.2f} млрд  "
                  f"{el/60:.1f} мин  {total/max(el,1)/1e6:.1f} M ток/с", flush=True)
    open(os.path.join(a.out, "ALL.done"), "w").write(str(total))
    print("ГОТОВО", total, flush=True)


if __name__ == "__main__":
    sys.exit(main())
