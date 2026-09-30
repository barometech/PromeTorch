"""
Audit A07 (1fe1c4a) regression tests: NumPy interop and op semantics of the
Python bindings (all of these returned silently wrong values on the baseline).
"""
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import prometorch as pt


def _run(code, timeout=60):
    p = subprocess.run([sys.executable, "-W", "ignore", "-c", textwrap.dedent(code)],
                       capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


# ------------------------------------------------------------------ NumPy
@pytest.mark.parametrize("make", [
    lambda: np.arange(6, dtype=np.float32).reshape(2, 3).T,     # transposed view
    lambda: np.arange(8, dtype=np.float32)[::2],                # strided view
    lambda: np.arange(4, dtype=np.float32)[::-1],               # negative stride (was an OOB read)
    lambda: np.asfortranarray(np.arange(6, dtype=np.float64).reshape(2, 3)),
])
def test_from_numpy_non_contiguous_values(make):
    a = make()
    np.testing.assert_array_equal(pt.from_numpy(a).numpy(), a)
    np.testing.assert_array_equal(pt.tensor(a).numpy(), a)


@pytest.mark.parametrize("dt", [np.int64, np.int32, np.int16, np.int8, np.uint8, np.bool_, np.float64])
def test_from_numpy_dtypes(dt):
    a = np.array([1, 0, 1], dtype=dt)
    t = pt.from_numpy(a)
    np.testing.assert_array_equal(t.numpy(), a)
    assert t.numpy().dtype == a.dtype


def test_tensor_from_python_ints_is_int64():
    t = pt.tensor([1, 2, 3])
    assert "int64" in str(t.dtype)
    assert t.numpy().tolist() == [1, 2, 3]


def test_item_and_tolist_types():
    assert pt.tensor([3.0]).long().item() == 3 and isinstance(pt.tensor([3.0]).long().item(), int)
    assert isinstance(pt.tensor([2.5]).item(), float)
    assert pt.tensor([[1.0, 2.0]]).tolist() == [[1.0, 2.0]]
    np.testing.assert_array_equal(np.asarray(pt.tensor([1.0, 2.0])), [1.0, 2.0])


# ------------------------------------------------------------------ ops
def test_scatter_any_rank_and_bounds_checked():
    idx = pt.from_numpy(np.array([2], dtype=np.int64))
    assert pt.zeros([4]).scatter(0, idx, pt.tensor([7.0])).numpy().tolist() == [0.0, 0.0, 7.0, 0.0]
    r3 = pt.zeros([2, 2, 2]).scatter(0, pt.from_numpy(np.zeros((1, 1, 1), np.int64)), pt.ones([1, 1, 1]))
    assert float(r3.numpy().sum()) == 1.0
    bad = pt.from_numpy(np.array([[1000000, 0]], dtype=np.int64))
    with pytest.raises(Exception):
        pt.zeros([2, 2]).scatter(0, bad, pt.ones([1, 2]))


def test_clamp_isnan_float64_and_views():
    t64 = pt.tensor(np.array([-5.0, 0.5, 5.0]), dtype=pt.float64)
    assert t64.clamp(-1.0, 1.0).numpy().tolist() == [-1.0, 0.5, 1.0]
    base = pt.tensor(np.array([-5.0, -5.0, -5.0, -5.0], np.float32))
    with pt.no_grad():
        base[::2].clamp_(0.0)
    assert base.numpy().tolist() == [0.0, -5.0, 0.0, -5.0]
    nan64 = pt.tensor(np.array([np.nan, 1.0, np.inf]), dtype=pt.float64)
    assert pt.isnan(nan64).numpy().tolist() == [True, False, False]
    assert pt.isinf(nan64).numpy().tolist() == [False, False, True]
    tt = pt.tensor(np.array([[1.0, np.nan], [2.0, 3.0]], np.float32)).t()
    assert pt.isnan(tt).numpy().tolist() == [[False, False], [True, False]]


def test_multinomial_semantics():
    s = pt.multinomial(pt.tensor([1.0, 1.0]), 2000, True).numpy()
    assert 0.4 < float((s == 1).mean()) < 0.6            # unnormalised weights
    for _ in range(20):
        draw = pt.multinomial(pt.tensor([0.25] * 4), 4, False).numpy().tolist()
        assert sorted(draw) == [0, 1, 2, 3]                # without replacement
    pt.manual_seed(7)
    a = pt.multinomial(pt.tensor([0.1, 0.2, 0.3, 0.4]), 20, True).numpy().tolist()
    pt.manual_seed(7)
    b = pt.multinomial(pt.tensor([0.1, 0.2, 0.3, 0.4]), 20, True).numpy().tolist()
    assert a == b
    with pytest.raises(ValueError):
        pt.multinomial(pt.tensor([0.5, 0.5]), 3, False)


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_nan_to_num_replaces_nonfinite(dt):
    # must also hold in -ffast-math builds (E2K: LCC -ffast), where std::isnan/isinf fold to false
    a = np.array([np.nan, np.inf, -np.inf, 1.5], dtype=dt)
    r = pt.nan_to_num(pt.tensor(a, dtype=getattr(pt, dt)), 0.0, 9.0, -9.0).numpy()
    np.testing.assert_array_equal(r, np.array([0.0, 9.0, -9.0, 1.5], dtype=dt))


@pytest.mark.parametrize("bad", [[0.5, np.nan], [np.inf, 1.0], [-0.1, 1.0]])
def test_multinomial_rejects_nonfinite(bad):
    with pytest.raises(ValueError):
        pt.multinomial(pt.tensor(np.array(bad, np.float32)), 1, True)


def test_einsum_single_and_multi_operand():
    a = pt.tensor(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32))
    assert pt.einsum("ij->ji", a).numpy().tolist() == [[1.0, 3.0], [2.0, 4.0]]
    assert pt.einsum("ii->i", a).numpy().tolist() == [1.0, 4.0]
    assert float(pt.einsum("ij->", a).numpy()) == 10.0


def test_norm_p():
    t = pt.tensor([3.0, -4.0])
    assert abs(float(t.norm(1).numpy()) - 7.0) < 1e-6
    assert abs(float(pt.norm(t, float("inf")).numpy()) - 4.0) < 1e-6
    assert abs(float(pt.norm(t).numpy()) - 5.0) < 1e-6


def test_init_functions():
    t = pt.zeros([4000])
    pt.nn.init.normal_(t, 0.0, 1.0)
    a = t.numpy()
    assert np.isfinite(a).all() and abs(a.mean()) < 0.1 and 0.9 < a.std() < 1.1
    d = pt.zeros([2, 3], dtype=pt.float64)
    pt.nn.init.uniform_(d, 0.5, 1.0)
    assert ((d.numpy() >= 0.5) & (d.numpy() <= 1.0)).all()


def test_manual_seed_reproducible():
    rc, out = _run("""
        import numpy as np, prometorch as pt
        pt.manual_seed(123); a = pt.randn([6]).numpy()
        pt.manual_seed(123); b = pt.randn([6]).numpy()
        pt.manual_seed(5); t1 = pt.zeros([6]); pt.nn.init.uniform_(t1, -1, 1)
        pt.manual_seed(5); t2 = pt.zeros([6]); pt.nn.init.uniform_(t2, -1, 1)
        print("RESULT", bool(np.array_equal(a, b)), bool(np.array_equal(t1.numpy(), t2.numpy())))
    """)
    assert rc == 0 and "RESULT True True" in out, out


def test_dtype_aliases_exported():
    for n in ("float32", "float64", "int64", "bool", "float", "long"):
        assert getattr(pt, n) is not None
    assert pt.bool == pt._C.bool and pt.float64 == pt._C.float64
