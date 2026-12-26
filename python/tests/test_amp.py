"""
Tests for prometorch.amp (autocast + GradScaler) — R02.

Before the fix prometorch.amp was a no-op shim: autocast switched nothing,
GradScaler.scale returned the loss, unscale_/update did nothing and step()
always called optimizer.step() (an overflowed step was applied). These tests
drive the public Python API end to end through the C++ torch::amp bindings
(_C.amp) and check values, not just "no exception".

Loss scales are powers of two, so scaled/unscaled gradients are exact and are
compared with ==.

Runs under pytest OR as a standalone script:
    python -m pytest python/tests/test_amp.py -q
"""

from __future__ import annotations
import os
import sys
import warnings

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pytest

import prometorch as pt

if not getattr(pt, "_C_AVAILABLE", False):
    pytest.skip("prometorch._C is not built", allow_module_level=True)

C_AMP = pt._C_module.amp
DT = pt._C_module.dtype


def vals(t):
    return np.asarray(t.numpy(), dtype=np.float64).ravel().tolist()


def leaf(values):
    return pt.tensor(values, requires_grad=True)


def scaled_backward(scaler, w, x):
    """y = w * x (autograd mul), backward of scaler.scale(y) with ones."""
    y = w * x
    sy = scaler.scale(y)
    sy.backward(pt.ones_like(sy))
    return sy


# ----------------------------------------------------------------------------
# autocast
# ----------------------------------------------------------------------------

def test_autocast_switches_cpp_state_and_restores():
    assert C_AMP.is_autocast_enabled("cpu") is False
    with pt.amp.autocast("cpu"):
        assert C_AMP.is_autocast_enabled("cpu") is True
        assert C_AMP.get_autocast_dtype("cpu") == DT.bfloat16       # PyTorch CPU default
        assert pt.amp.is_autocast_enabled("cpu") is True
        with pt.amp.autocast("cpu", enabled=False):
            assert C_AMP.is_autocast_enabled("cpu") is False
        assert C_AMP.is_autocast_enabled("cpu") is True
        with pt.amp.autocast("cpu", dtype=DT.float16):
            assert C_AMP.get_autocast_dtype("cpu") == DT.float16
        assert C_AMP.get_autocast_dtype("cpu") == DT.bfloat16
    assert C_AMP.is_autocast_enabled("cpu") is False
    assert C_AMP.is_autocast_enabled("cuda") is False


def test_autocast_restores_state_on_exception():
    with pytest.raises(ValueError):
        with pt.amp.autocast("cpu"):
            raise ValueError("boom")
    assert C_AMP.is_autocast_enabled("cpu") is False


def test_autocast_as_decorator():
    @pt.amp.autocast("cpu")
    def inside():
        return C_AMP.is_autocast_enabled("cpu")

    assert inside() is True
    assert C_AMP.is_autocast_enabled("cpu") is False


def test_autocast_unsupported_dtype_warns_and_disables():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ctx = pt.amp.autocast("cpu", dtype=DT.float64)
    assert any("not supported" in str(x.message) for x in w)
    with ctx:
        assert C_AMP.is_autocast_enabled("cpu") is False


def test_autocast_rejects_unknown_device_type():
    with pytest.raises(RuntimeError):
        pt.amp.autocast("tpu")


@pytest.mark.skipif(pt.cuda.is_available(), reason="CPU-only build expectation")
def test_autocast_cuda_without_cuda_is_disabled_with_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ctx = pt.amp.autocast("cuda")
    assert any("CUDA is not available" in str(x.message) for x in w)
    with ctx:
        assert C_AMP.is_autocast_enabled("cuda") is False


def test_autocast_bfloat16_on_cpu():
    # Computed in bfloat16, never silently in float32; 8 bits of mantissa: 0.4% per operation.
    lin = pt.nn.Linear(4, 2)
    x = pt.tensor([[0.1, 0.2, 0.3, 0.4]])
    y = lin(x)
    assert str(y.dtype).endswith("float32")
    with pt.amp.autocast("cpu", dtype=DT.bfloat16):
        low = lin(x)
    assert low.dtype == DT.bfloat16
    np.testing.assert_allclose(vals(low.to(DT.float32)), vals(y), rtol=0.02, atol=0.01)
    y2 = lin(x)                                  # state restored after the block
    assert vals(y2) == vals(y)


# ----------------------------------------------------------------------------
# GradScaler
# ----------------------------------------------------------------------------

def test_grad_scaler_is_the_cpp_scaler():
    s = pt.amp.GradScaler()
    assert isinstance(s._impl, C_AMP.GradScaler)
    assert s.get_scale() == 65536.0
    assert s.is_enabled() is True


def test_scale_backward_unscale_step_update():
    w = leaf([2.0, -3.0])
    opt = pt.optim.SGD([w], lr=1.0)
    s = pt.amp.GradScaler(init_scale=256.0)
    sy = scaled_backward(s, w, pt.tensor([0.5, 4.0]))
    assert vals(sy) == [256.0, -3072.0]
    assert vals(w.grad) == [128.0, 1024.0]            # scaled gradient
    s.unscale_(opt)
    assert vals(w.grad) == [0.5, 4.0]                  # written back, visible from Python
    s.step(opt)
    assert vals(w) == [1.5, -7.0]
    s.update()
    assert s.get_scale() == 256.0


def test_overflow_skips_step_and_backs_off():
    w = leaf([1.0, 1.0])
    opt = pt.optim.SGD([w], lr=1.0)
    s = pt.amp.GradScaler(init_scale=65536.0)
    scaled_backward(s, w, pt.tensor([1e38, 1.0]))      # 1e38 * 65536 overflows float32
    s.step(opt)
    assert s.found_inf() is True
    assert vals(w) == [1.0, 1.0]                        # step skipped
    s.update()
    assert s.get_scale() == 32768.0
    # next, finite iteration steps with correctly unscaled gradients
    opt.zero_grad()
    scaled_backward(s, w, pt.tensor([0.5, 2.0]))
    s.step(opt)
    assert vals(w) == [0.5, -1.0]


def test_two_optimizers_only_overflowing_one_is_skipped():
    wa, wb = leaf([1.0]), leaf([1.0])
    opt_a, opt_b = pt.optim.SGD([wa], lr=1.0), pt.optim.SGD([wb], lr=1.0)
    s = pt.amp.GradScaler(init_scale=65536.0)
    scaled_backward(s, wa, pt.tensor([1e38]))           # A overflows
    scaled_backward(s, wb, pt.tensor([0.25]))           # B finite
    s.unscale_(opt_a)
    s.unscale_(opt_b)
    s.step(opt_a)
    s.step(opt_b)
    assert vals(wa) == [1.0]
    assert vals(wb) == [0.75]
    s.update()
    assert s.get_scale() == 32768.0


def test_second_step_before_update_raises():
    w = leaf([1.0])
    opt = pt.optim.SGD([w], lr=1.0)
    s = pt.amp.GradScaler(init_scale=4.0)
    scaled_backward(s, w, pt.tensor([1.0]))
    s.step(opt)
    with pytest.raises(RuntimeError):
        s.step(opt)
    assert vals(w) == [0.0]


def test_state_dict_roundtrip_and_growth():
    w = leaf([0.0])
    opt = pt.optim.SGD([w], lr=1.0)
    s = pt.amp.GradScaler(init_scale=8.0, growth_interval=2)
    for _ in range(3):
        opt.zero_grad()
        scaled_backward(s, w, pt.tensor([1.0]))
        s.step(opt)
        s.update()
    sd = s.state_dict()
    assert sd == {"scale": 16.0, "growth_factor": 2.0, "backoff_factor": 0.5,
                  "growth_interval": 2, "_growth_tracker": 1}
    r = pt.amp.GradScaler(init_scale=1.0)
    r.load_state_dict(sd)
    assert r.state_dict() == sd
    opt.zero_grad()
    scaled_backward(r, w, pt.tensor([1.0]))
    r.step(opt)
    r.update()
    assert r.get_scale() == 32.0
    with pytest.raises(RuntimeError):
        r.load_state_dict({})


def test_disabled_scaler_is_explicit_passthrough():
    w = leaf([1.0])
    opt = pt.optim.SGD([w], lr=1.0)
    s = pt.amp.GradScaler(enabled=False)
    y = w * pt.tensor([3.0])
    sy = s.scale(y)
    assert sy.data_ptr() == y.data_ptr()
    assert s.get_scale() == 1.0
    assert s.state_dict() == {}
    sy.backward(pt.ones_like(sy))
    s.step(opt)
    assert vals(w) == [-2.0]


def test_invalid_options_raise():
    with pytest.raises(RuntimeError):
        pt.amp.GradScaler(growth_factor=0.5)
    with pytest.raises(RuntimeError):
        pt.amp.GradScaler(backoff_factor=1.5)
    with pytest.raises(RuntimeError):
        pt.amp.GradScaler(init_scale=0.0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
