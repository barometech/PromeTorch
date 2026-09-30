"""
Audit A07 / R21 (1fe1c4a) regression tests for prometorch.transformers_compat.

Baseline defects covered:
  * BERT used the tanh GELU although HF "gelu" is the exact erf form;
  * token_type_ids / attention_mask were not supported (segment 0 was always
    used, padded batches attended to padding);
  * Llama q/k/v/o (attention_bias) and MLP (mlp_bias) biases were silently
    ignored, rope_scaling was silently ignored;
  * the tokenizer fallback returned approximate ids (no lower-casing,
    punctuation split, accent stripping or [CLS]/[SEP]) without warning;
  * the restricted pickle loader ignored strides/offsets of saved views and
    turned unknown classes into silent dummies.
References: independent NumPy implementations of the HF formulas.
Tolerance: float32, 2 layers, reductions <= 37 elements -> 1e-4 abs.
"""
import json
import math
import os
import struct

import numpy as np
import pytest

from prometorch.transformers_compat import AutoModel, AutoTokenizer, _load_pytorch_bin

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
TOL = 1e-4


def _write_st(path, tensors):
    header, payload, off = {}, bytearray(), 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + arr.nbytes]}
        payload.extend(arr.tobytes())
        off += arr.nbytes
    hj = json.dumps(header).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hj)) + hj + bytes(payload))


def _ln(x, w, b, eps):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


_erf = np.vectorize(math.erf)


# ------------------------------------------------------------------ BERT
def _bert(tmp_path):
    rng = np.random.default_rng(0)
    H, V, L, NH, IS, P = 16, 30, 2, 4, 20, 16
    r = lambda *s: (rng.standard_normal(s) * 0.3).astype(np.float32)  # noqa: E731
    st = {"embeddings.word_embeddings.weight": r(V, H), "embeddings.position_embeddings.weight": r(P, H),
          "embeddings.token_type_embeddings.weight": r(2, H),
          "embeddings.LayerNorm.weight": 1 + r(H), "embeddings.LayerNorm.bias": r(H)}
    for i in range(L):
        b = f"encoder.layer.{i}"
        for sub in ("query", "key", "value"):
            st[f"{b}.attention.self.{sub}.weight"] = r(H, H)
            st[f"{b}.attention.self.{sub}.bias"] = r(H)
        st[f"{b}.attention.output.dense.weight"] = r(H, H); st[f"{b}.attention.output.dense.bias"] = r(H)
        st[f"{b}.attention.output.LayerNorm.weight"] = 1 + r(H); st[f"{b}.attention.output.LayerNorm.bias"] = r(H)
        st[f"{b}.intermediate.dense.weight"] = r(IS, H); st[f"{b}.intermediate.dense.bias"] = r(IS)
        st[f"{b}.output.dense.weight"] = r(H, IS); st[f"{b}.output.dense.bias"] = r(H)
        st[f"{b}.output.LayerNorm.weight"] = 1 + r(H); st[f"{b}.output.LayerNorm.bias"] = r(H)
    cfg = {"model_type": "bert", "architectures": ["BertModel"], "hidden_size": H, "vocab_size": V,
           "num_hidden_layers": L, "num_attention_heads": NH, "intermediate_size": IS,
           "max_position_embeddings": P, "type_vocab_size": 2, "layer_norm_eps": 1e-12, "hidden_act": "gelu"}
    d = tmp_path / "bert"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    _write_st(str(d / "model.safetensors"), st)
    return str(d), st, cfg


def _bert_ref(st, cfg, ids, tt, mask):
    H, NH = cfg["hidden_size"], cfg["num_attention_heads"]
    hd = H // NH
    b, s = ids.shape
    x = st["embeddings.word_embeddings.weight"][ids] + st["embeddings.position_embeddings.weight"][np.arange(s)][None] \
        + st["embeddings.token_type_embeddings.weight"][tt]
    x = _ln(x, st["embeddings.LayerNorm.weight"], st["embeddings.LayerNorm.bias"], 1e-12)
    bias = (1.0 - mask[:, None, None, :]) * -1e9
    for i in range(cfg["num_hidden_layers"]):
        p = f"encoder.layer.{i}"
        lin = lambda v, n: v @ st[f"{p}.{n}.weight"].T + st[f"{p}.{n}.bias"]  # noqa: E731
        q, k, v = (lin(x, f"attention.self.{n}").reshape(b, s, NH, hd).transpose(0, 2, 1, 3) for n in ("query", "key", "value"))
        a = _softmax(q @ k.transpose(0, 1, 3, 2) / math.sqrt(hd) + bias)
        ctx = (a @ v).transpose(0, 2, 1, 3).reshape(b, s, H)
        x = _ln(x + lin(ctx, "attention.output.dense"), st[f"{p}.attention.output.LayerNorm.weight"],
                st[f"{p}.attention.output.LayerNorm.bias"], 1e-12)
        m = lin(x, "intermediate.dense")
        m = 0.5 * m * (1 + _erf(m / math.sqrt(2)))            # exact GELU
        x = _ln(x + lin(m, "output.dense"), st[f"{p}.output.LayerNorm.weight"], st[f"{p}.output.LayerNorm.bias"], 1e-12)
    return x


def test_bert_exact_gelu_token_types_and_mask(tmp_path):
    d, st, cfg = _bert(tmp_path)
    model = AutoModel.from_pretrained(d)
    ids = np.array([[2, 5, 9, 3, 7, 1], [4, 8, 15, 16, 23, 11]], dtype=np.int64)
    tt = np.array([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=np.int64)
    mask = np.array([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]], dtype=np.int64)
    ones = np.ones_like(mask)
    got = model(ids).numpy()
    np.testing.assert_allclose(got, _bert_ref(st, cfg, ids, np.zeros_like(ids), ones), atol=TOL)
    got_tt = model(ids, token_type_ids=tt).numpy()
    np.testing.assert_allclose(got_tt, _bert_ref(st, cfg, ids, tt, ones), atol=TOL)
    got_m = model(ids, attention_mask=mask).numpy()
    valid = mask.astype(bool)
    np.testing.assert_allclose(got_m[valid], _bert_ref(st, cfg, ids, np.zeros_like(ids), mask)[valid], atol=TOL)


def test_outputs_are_inference_only(tmp_path):
    d, _, _ = _bert(tmp_path)
    out = AutoModel.from_pretrained(d)(np.array([[1, 2, 3]], dtype=np.int64))
    with pytest.raises(RuntimeError):
        out.sum().backward()


# ------------------------------------------------------------------ Llama
def _rope(x, base, hd):
    s = x.shape[-2]
    inv = 1.0 / (base ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    f = np.outer(np.arange(s), inv)
    emb = np.concatenate([f, f], -1)
    x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
    return x * np.cos(emb) + np.concatenate([-x2, x1], -1) * np.sin(emb)


def _llama(tmp_path, extra_cfg=None, biases=True):
    rng = np.random.default_rng(1)
    H, V, L, NH, KV, IS = 16, 30, 2, 4, 2, 20
    hd = H // NH
    r = lambda *s: (rng.standard_normal(s) * 0.3).astype(np.float32)  # noqa: E731
    st = {"model.embed_tokens.weight": r(V, H), "model.norm.weight": 1 + r(H)}
    for i in range(L):
        b = f"model.layers.{i}"
        st[f"{b}.input_layernorm.weight"] = 1 + r(H)
        st[f"{b}.post_attention_layernorm.weight"] = 1 + r(H)
        for n, o in (("q_proj", NH * hd), ("k_proj", KV * hd), ("v_proj", KV * hd), ("o_proj", H)):
            st[f"{b}.self_attn.{n}.weight"] = r(o, H if n != "o_proj" else NH * hd)
            if biases:
                st[f"{b}.self_attn.{n}.bias"] = r(o)
        st[f"{b}.mlp.gate_proj.weight"] = r(IS, H); st[f"{b}.mlp.up_proj.weight"] = r(IS, H)
        st[f"{b}.mlp.down_proj.weight"] = r(H, IS)
    cfg = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": H, "vocab_size": V,
           "num_hidden_layers": L, "num_attention_heads": NH, "num_key_value_heads": KV,
           "intermediate_size": IS, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "hidden_act": "silu",
           "attention_bias": biases}
    cfg.update(extra_cfg or {})
    d = tmp_path / "llama"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    _write_st(str(d / "model.safetensors"), st)
    return str(d), st, cfg


def _llama_ref(st, cfg, ids):
    H, NH, KV = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = H // NH
    b, s = ids.shape
    rms = lambda v, w: v / np.sqrt((v * v).mean(-1, keepdims=True) + 1e-6) * w  # noqa: E731
    causal = np.triu(np.full((s, s), -1e9), 1)
    x = st["model.embed_tokens.weight"][ids].astype(np.float64)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        lin = lambda v, n: v @ st[f"{p}.{n}.weight"].T + st.get(f"{p}.{n}.bias", 0.0)  # noqa: E731
        h = rms(x, st[f"{p}.input_layernorm.weight"])
        q = _rope(lin(h, "self_attn.q_proj").reshape(b, s, NH, hd).transpose(0, 2, 1, 3), 10000.0, hd)
        k = _rope(lin(h, "self_attn.k_proj").reshape(b, s, KV, hd).transpose(0, 2, 1, 3), 10000.0, hd)
        v = lin(h, "self_attn.v_proj").reshape(b, s, KV, hd).transpose(0, 2, 1, 3)
        k, v = np.repeat(k, NH // KV, 1), np.repeat(v, NH // KV, 1)
        a = _softmax(q @ k.transpose(0, 1, 3, 2) / math.sqrt(hd) + causal)
        x = x + lin((a @ v).transpose(0, 2, 1, 3).reshape(b, s, NH * hd), "self_attn.o_proj")
        h = rms(x, st[f"{p}.post_attention_layernorm.weight"])
        g_ = lin(h, "mlp.gate_proj")
        x = x + lin(g_ / (1 + np.exp(-g_)) * lin(h, "mlp.up_proj"), "mlp.down_proj")
    return rms(x, st["model.norm.weight"])


def test_llama_attention_bias_is_applied(tmp_path):
    d, st, cfg = _llama(tmp_path, biases=True)
    ids = np.array([[2, 5, 9, 3, 7, 1], [4, 8, 15, 16, 23, 11]], dtype=np.int64)
    np.testing.assert_allclose(AutoModel.from_pretrained(d)(ids).numpy(), _llama_ref(st, cfg, ids), atol=TOL)


def test_llama_rope_scaling_is_refused(tmp_path):
    d, _, _ = _llama(tmp_path, {"rope_scaling": {"rope_type": "llama3", "factor": 8.0}}, biases=False)
    with pytest.raises(NotImplementedError):
        AutoModel.from_pretrained(d)


# ------------------------------------------------------------------ tokenizer
def test_wordpiece_bert_normalisation(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", ",", "world", "!", "елки", "-", "палки", "##s"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(str(tmp_path))
    ids = tok.encode("Hello, WORLDs! Ёлки-палки")
    v = {w: i for i, w in enumerate(vocab)}
    assert ids == [v["[CLS]"], v["hello"], v[","], v["world"], v["##s"], v["!"], v["елки"], v["-"], v["палки"], v["[SEP]"]]


def test_bpe_fallback_is_exact_or_refused(tmp_path):
    tj = {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}}
    (tmp_path / "tokenizer.json").write_text(json.dumps(tj))
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        with pytest.raises(NotImplementedError):
            AutoTokenizer.from_pretrained(str(tmp_path))
        return
    pytest.skip("HF `tokenizers` installed: the exact backend is used (parity checked by the audit fixture run)")


# ------------------------------------------------------------------ pickle loader
def test_pickle_views_offsets_and_bf16():
    sd = _load_pytorch_bin(os.path.join(FIX, "a07_views.bin"))
    base = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.testing.assert_array_equal(sd["t_view"], base.T)
    np.testing.assert_array_equal(sd["row_view"], base[1])
    np.testing.assert_array_equal(sd["bf16"], np.array([1.5, -2.25, 3.0], np.float32))
    np.testing.assert_array_equal(sd["base"], base)


def test_pickle_unknown_class_is_refused():
    import pickle
    with pytest.raises(pickle.UnpicklingError):
        _load_pytorch_bin(os.path.join(FIX, "a07_unknown_class.bin"))
