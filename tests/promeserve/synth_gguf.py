"""
Детерминированный генератор крошечных синтетических GGUF-моделей для
интеграционных тестов PromeServe (карточка аудита A15).

Чистый Python (только stdlib: struct/random/hashlib) — без numpy/gguf, чтобы
полный inference-контракт PromeServe гонялся в CI, где стоит один pytest.
Модели НЕ обучены: веса синтетические, seed фиксирован, файл побайтно
воспроизводим (SHA256 стабилен, см. EXPECTED_SHA256 и fixtures/A15).

Токенизатор — байтовый GPT-2 BPE: 256 байтовых токенов (id == значение байта),
служебные токены Qwen3, одна фиктивная merge-пара (чтобы токенизатор шёл по
штатному BPE-пути) и, для toolcall-модели, один «составной» токен с JSON
вызова инструмента. Словарь добит [PAD*] до 512.

Виды моделей (--kind):
  cycle     детерминированная цепочка: после ЛЮБОГО промпта модель бесконечно
            печатает " Жё中😀" байт за байтом (каждый многобайтный символ разбит
            на несколько токенов) и никогда не выдаёт EOS/стоп-токены. Для
            длинной генерации (отмена, дедлайны, медленный читатель) и для
            проверки разрыва UTF-8 на границах NDJSON-чанков.
  random    случайные веса (seed): ответ зависит от всего контекста
            (внимание/KV), greedy детерминирован. Для изоляции запросов.
  toolcall  цепочка '\\n' -> <tool_call> -> {JSON} -> </tool_call> -> <|im_end|>:
            на каждой итерации tool-loop модель вызывает инструмент --tool-json.

Устройство cycle/toolcall: веса блоков нулевые (блоки — тождественные
остаточные), эмбеддинги one-hot, lm_head переводит one-hot текущего токена в
логит следующего (sqrt(H) против 0): выбор next однозначен при любом
сэмплинге. Q8_0 квантует нули и one-hot точно.

CLI:  python synth_gguf.py OUT.gguf --kind cycle --arch qwen3 --ctx 4096
"""
import argparse
import hashlib
import math
import random
import struct
import sys

# ---------------------------------------------------------------------------
# Минимальный GGUF v3 writer
# ---------------------------------------------------------------------------
GGUF_MAGIC = b"GGUF"
ALIGN = 32
T_UINT32, T_INT32, T_FLOAT32, T_BOOL, T_STRING, T_ARRAY = 4, 5, 6, 7, 8, 9
GGML_F32, GGML_Q8_0 = 0, 8


def _s(b):
    b = b.encode("utf-8") if isinstance(b, str) else b
    return struct.pack("<Q", len(b)) + b


def _kv(key, vtype, value):
    out = _s(key) + struct.pack("<I", vtype)
    if vtype == T_UINT32:
        out += struct.pack("<I", value)
    elif vtype == T_INT32:
        out += struct.pack("<i", value)
    elif vtype == T_FLOAT32:
        out += struct.pack("<f", value)
    elif vtype == T_BOOL:
        out += struct.pack("<B", 1 if value else 0)
    elif vtype == T_STRING:
        out += _s(value)
    elif vtype == T_ARRAY:
        etype, items = value
        out += struct.pack("<IQ", etype, len(items))
        if etype == T_STRING:
            out += b"".join(_s(x) for x in items)
        elif etype == T_INT32:
            out += struct.pack(f"<{len(items)}i", *items)
        else:
            raise ValueError(etype)
    else:
        raise ValueError(vtype)
    return out


def _f16(x):
    return struct.pack("<e", x)


def quant_q8_0(rows):
    """rows: list[list[float]] (cols % 32 == 0) -> bytes в раскладке ggml block_q8_0."""
    out = bytearray()
    for r in rows:
        for b in range(0, len(r), 32):
            blk = r[b:b + 32]
            amax = max(abs(v) for v in blk)
            d = amax / 127.0
            inv = 1.0 / d if d else 0.0
            qs = [max(-128, min(127, int(math.floor(v * inv + 0.5)) if v * inv >= 0
                              else -int(math.floor(-v * inv + 0.5)))) for v in blk]
            out += _f16(d) + struct.pack("<32b", *qs)
    return bytes(out)


class Tensor:
    def __init__(self, name, shape, gtype, data):
        self.name, self.shape, self.gtype, self.data = name, shape, gtype, data


def f32_tensor(name, rows_or_vec):
    if rows_or_vec and isinstance(rows_or_vec[0], list):
        flat = [v for r in rows_or_vec for v in r]
        shape = (len(rows_or_vec), len(rows_or_vec[0]))
    else:
        flat = list(rows_or_vec)
        shape = (len(flat),)
    return Tensor(name, shape, GGML_F32, struct.pack(f"<{len(flat)}f", *flat))


def q8_tensor(name, rows):
    return Tensor(name, (len(rows), len(rows[0])), GGML_Q8_0, quant_q8_0(rows))


def write_file(path, arch, kvs, tensors):
    head = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k in kvs:
        head += k
    offs, off = [], 0
    for t in tensors:
        offs.append(off)
        off += len(t.data)
        off += (-off) % ALIGN
    for t, o in zip(tensors, offs):
        dims = list(reversed(t.shape))  # ggml: ne0 = число столбцов
        head += _s(t.name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        head += struct.pack("<IQ", t.gtype, o)
    head += b"\0" * ((-len(head)) % ALIGN)
    with open(path, "wb") as f:
        f.write(head)
        pos = 0
        for t, o in zip(tensors, offs):
            f.write(b"\0" * (o - pos))
            f.write(t.data)
            pos = o + len(t.data)


# ---------------------------------------------------------------------------
# Токенизатор: байтовый GPT-2 BPE
# ---------------------------------------------------------------------------
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = bytes_to_unicode()
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>",
            "<tool_call>", "</tool_call>", "<think>", "</think>"]
VOCAB_SIZE = 512
DEFAULT_TOOL_JSON = '{"name":"list_dir","arguments":{}}'
CYCLE_TEXT = " Жё中😀"


def build_vocab(tool_jsons):
    tokens = [B2U[b] for b in range(256)]
    types = [1] * 256  # NORMAL
    ids = {}
    for s in SPECIALS:
        ids[s] = len(tokens)
        tokens.append(s)
        types.append(3)  # CONTROL
    ids["ĠĠ"] = len(tokens)
    tokens.append("ĠĠ")
    types.append(1)
    merges = ["Ġ Ġ"]
    tool_ids = []
    for tj in tool_jsons:
        tool_ids.append(len(tokens))
        tokens.append("".join(B2U[b] for b in tj.encode("utf-8")))
        types.append(1)
    while len(tokens) < VOCAB_SIZE:
        tokens.append(f"[PAD{len(tokens)}]")
        types.append(5)  # UNUSED
    return tokens, types, merges, ids, tool_ids


# ---------------------------------------------------------------------------
# Веса
# ---------------------------------------------------------------------------
def chain_next_map(kind, ids, tool_ids):
    nxt = {}
    if kind == "cycle":
        seq = list(CYCLE_TEXT.encode("utf-8"))
        assert len(set(seq)) == len(seq), "cycle bytes must be distinct"
        for a, b in zip(seq, seq[1:] + seq[:1]):
            nxt[a] = b
        return nxt, seq[0]
    if kind == "toolcall":
        nl = ord("\n")
        nxt[nl] = ids["<tool_call>"]
        nxt[ids["<tool_call>"]] = tool_ids[0]
        nxt[tool_ids[0]] = ids["</tool_call>"]
        nxt[ids["</tool_call>"]] = ids["<|im_end|>"]
        return nxt, nl
    raise ValueError(kind)


def zeros(r, c):
    row = [0.0] * c
    return [row for _ in range(r)]  # строки неизменяемы при квантовании — шарим


def build_tensors(kind, arch, H, L, nh, nkv, hd, F, ids, tool_ids, seed):
    rng = random.Random(seed)
    V = VOCAB_SIZE
    q_dim, kv_dim = nh * hd, nkv * hd
    T = []
    if kind in ("cycle", "toolcall"):
        nxt, default_next = chain_next_map(kind, ids, tool_ids)
        keys = sorted(nxt)
        assert len(keys) + 1 <= H
        dim_of = {t: i for i, t in enumerate(keys)}
        other = len(keys)
        emb = []
        for t in range(V):
            r = [0.0] * H
            r[dim_of.get(t, other)] = 1.0
            emb.append(r)
        out = [[0.0] * H for _ in range(V)]
        for t, j in nxt.items():
            out[j][dim_of[t]] = 1.0
        out[default_next][other] = 1.0
        mk = zeros
    else:
        emb = [[rng.gauss(0.0, 1.0) for _ in range(H)] for _ in range(V)]
        out = [[rng.gauss(0.0, 0.5) for _ in range(H)] for _ in range(V)]

        def mk(r, c):
            s = 1.0 / math.sqrt(c)
            return [[rng.gauss(0.0, s) for _ in range(c)] for _ in range(r)]
    T.append(f32_tensor("token_embd.weight", emb))
    T.append(f32_tensor("output_norm.weight", [1.0] * H))
    T.append(q8_tensor("output.weight", out))
    for i in range(L):
        p = f"blk.{i}."
        T.append(f32_tensor(p + "attn_norm.weight", [1.0] * H))
        T.append(q8_tensor(p + "attn_q.weight", mk(q_dim, H)))
        T.append(q8_tensor(p + "attn_k.weight", mk(kv_dim, H)))
        T.append(q8_tensor(p + "attn_v.weight", mk(kv_dim, H)))
        T.append(q8_tensor(p + "attn_output.weight", mk(H, q_dim)))
        if arch == "qwen3":
            T.append(f32_tensor(p + "attn_q_norm.weight", [1.0] * hd))
            T.append(f32_tensor(p + "attn_k_norm.weight", [1.0] * hd))
        T.append(f32_tensor(p + "ffn_norm.weight", [1.0] * H))
        T.append(q8_tensor(p + "ffn_gate.weight", mk(F, H)))
        T.append(q8_tensor(p + "ffn_up.weight", mk(F, H)))
        T.append(q8_tensor(p + "ffn_down.weight", mk(H, F)))
    return T


# Пресеты моделей, которыми пользуются тесты tests/promeserve/.
PRESETS = {
    # длинная детерминированная генерация, ctx 4096 (как у сервера по умолчанию)
    "synth-cycle": dict(kind="cycle", arch="qwen3", ctx=4096),
    # та же цепочка, но маленький контекст — для граничных промптов/KV
    "synth-small": dict(kind="cycle", arch="qwen3", ctx=128),
    # контекстно-зависимые модели (две архитектуры для смены шаблона)
    "synth-rand": dict(kind="random", arch="qwen3", H=64, L=2, nh=4, nkv=2, hd=16, F=128, ctx=4096),
    "synth-llama": dict(kind="random", arch="llama", H=64, L=2, nh=4, nkv=2, hd=16, F=128, ctx=4096,
                        seed=4321),
    # tool-loop: на каждой итерации вызывает list_dir
    "synth-tool": dict(kind="toolcall", arch="qwen3", ctx=4096),
}


def write_gguf(path, kind="cycle", arch="qwen3", H=256, L=4, nh=4, nkv=2, hd=64,
               F=768, ctx=4096, seed=1234, tool_json=DEFAULT_TOOL_JSON, name=None):
    tool_jsons = [tool_json] if kind == "toolcall" else []
    tokens, types, merges, ids, tool_ids = build_vocab(tool_jsons)
    tensors = build_tensors(kind, arch, H, L, nh, nkv, hd, F, ids, tool_ids, seed)
    a = arch
    kvs = [
        _kv("general.architecture", T_STRING, arch),
        _kv("general.name", T_STRING, name or f"synth-{kind}-{arch}"),
        _kv(f"{a}.context_length", T_UINT32, ctx),
        _kv(f"{a}.embedding_length", T_UINT32, H),
        _kv(f"{a}.block_count", T_UINT32, L),
        _kv(f"{a}.feed_forward_length", T_UINT32, F),
        _kv(f"{a}.attention.head_count", T_UINT32, nh),
        _kv(f"{a}.attention.head_count_kv", T_UINT32, nkv),
        _kv(f"{a}.attention.key_length", T_UINT32, hd),
        _kv(f"{a}.attention.value_length", T_UINT32, hd),
        _kv(f"{a}.rope.freq_base", T_FLOAT32, 1000000.0),
        _kv(f"{a}.attention.layer_norm_rms_epsilon", T_FLOAT32, 1e-6),
        _kv("tokenizer.ggml.model", T_STRING, "gpt2"),
        _kv("tokenizer.ggml.pre", T_STRING, "qwen2"),
        _kv("tokenizer.ggml.tokens", T_ARRAY, (T_STRING, tokens)),
        _kv("tokenizer.ggml.token_type", T_ARRAY, (T_INT32, types)),
        _kv("tokenizer.ggml.merges", T_ARRAY, (T_STRING, merges)),
        _kv("tokenizer.ggml.eos_token_id", T_UINT32, ids["<|im_end|>"]),
        _kv("tokenizer.ggml.padding_token_id", T_UINT32, ids["<|endoftext|>"]),
        _kv("tokenizer.ggml.bos_token_id", T_UINT32, ids["<|endoftext|>"]),
        _kv("tokenizer.ggml.add_bos_token", T_BOOL, False),
    ]
    write_file(path, arch, kvs, tensors)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--kind", default="cycle", choices=["cycle", "random", "toolcall"])
    ap.add_argument("--arch", default="qwen3", choices=["qwen3", "llama"])
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tool-json", default=DEFAULT_TOOL_JSON)
    a = ap.parse_args(argv)
    if a.preset:
        sha = write_gguf(a.out, **PRESETS[a.preset])
    else:
        sha = write_gguf(a.out, kind=a.kind, arch=a.arch, ctx=a.ctx, seed=a.seed,
                         tool_json=a.tool_json)
    print(f"{sha}  {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
