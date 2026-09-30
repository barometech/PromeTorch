"""
Audit A07 (1fe1c4a) regression tests: optimizer checkpoints and LR schedulers
from Python.

On the baseline Optimizer.state_dict() returned only {'lr'}: Adam/AdamW
moments and step counters, SGD momentum buffers and RMSprop averages were
silently lost, so a run resumed from a checkpoint diverged from the
uninterrupted run. LR schedulers kept a raw pointer to their optimizer
without keeping it alive (heap-use-after-free once the optimizer was
collected, see audit/1fe1c4a/logs/A07/scheduler_keepalive_asan_before.log).
The optimizer constructor also switched requires_grad on for every tensor,
so frozen parameters were trained again.
"""
import gc
import weakref

import numpy as np
import pytest

import prometorch as pt

X = np.array([[0.5, -1.0, 2.0], [1.5, 0.2, -0.3], [-0.7, 0.9, 1.1], [0.3, -0.4, 0.8]], np.float32)
Y = np.array([[1.0, -1.0], [0.5, 0.0], [-0.5, 2.0], [0.2, 0.3]], np.float32)
W0 = np.array([[0.1, -0.2, 0.3], [0.05, 0.4, -0.1]], np.float32)
B0 = np.array([0.01, -0.02], np.float32)


OPTIMIZERS = {
    "sgd_momentum": lambda p: pt.optim.SGD(p, 0.05, momentum=0.9),
    "sgd_nesterov": lambda p: pt.optim.SGD(p, 0.05, momentum=0.9, nesterov=True),
    "adam": lambda p: pt.optim.Adam(p, 0.01),
    "adam_amsgrad": lambda p: pt.optim.Adam(p, 0.01, amsgrad=True),
    "adamw": lambda p: pt.optim.AdamW(p, 0.01, weight_decay=0.1),
    "rmsprop_centered": lambda p: pt.optim.RMSprop(p, 0.01, momentum=0.5, centered=True),
}


def _set(t, values):
    # plain in-place copy (independent of nn.Module.state_dict, which has its own tests)
    with pt.no_grad():
        t.zero_()
        t.add_(pt.tensor(np.asarray(values, np.float32)))


def _make(name):
    lin = pt.nn.Linear(3, 2)
    weight, bias = lin.parameters()
    _set(weight, W0)
    _set(bias, B0)
    return lin, OPTIMIZERS[name](lin.parameters())


def _steps(lin, opt, n):
    # d mean((out - Y)^2) / d out is fed to backward() directly: these tests are about
    # the optimizer, independent of the loss modules (which have their own tests)
    x = pt.tensor(X)
    for _ in range(n):
        opt.zero_grad()
        out = lin(x)
        out.backward(pt.tensor((2.0 * (out.numpy() - Y) / Y.size).astype(np.float32)))
        opt.step()


def _assert_same_params(a, b):
    for p, q in zip(a.parameters(), b.parameters()):
        np.testing.assert_allclose(p.numpy(), q.numpy(), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
def test_resume_from_state_dict_matches_uninterrupted_run(name):
    ref, ref_opt = _make(name)
    _steps(ref, ref_opt, 6)

    a, a_opt = _make(name)
    _steps(a, a_opt, 3)
    opt_sd = a_opt.state_dict()

    b, b_opt = _make(name)
    for p, q in zip(a.parameters(), b.parameters()):
        _set(q, p.numpy())
    b_opt.load_state_dict(opt_sd)
    _steps(b, b_opt, 3)
    _assert_same_params(ref, b)


def test_resume_from_file_matches_uninterrupted_run(tmp_path):
    ref, ref_opt = _make("adam")
    _steps(ref, ref_opt, 6)

    a, a_opt = _make("adam")
    _steps(a, a_opt, 3)
    a_opt.save_state(str(tmp_path / "opt.ptor"))
    a_weight, a_bias = a.parameters()
    pt.save_state_dict({"weight": a_weight, "bias": a_bias}, str(tmp_path / "model.ptor"))

    b, b_opt = _make("adam")
    saved = pt.load_state_dict(str(tmp_path / "model.ptor"))
    b_weight, b_bias = b.parameters()
    _set(b_weight, saved["weight"].numpy())
    _set(b_bias, saved["bias"].numpy())
    b_opt.load_state(str(tmp_path / "opt.ptor"))
    _steps(b, b_opt, 3)
    _assert_same_params(ref, b)


def test_state_dict_layout_and_snapshot_semantics():
    lin, opt = _make("adam")
    _steps(lin, opt, 2)
    sd = opt.state_dict()
    assert set(sd) == {"state", "param_groups"}
    assert sorted(sd["state"]) == [0, 1]
    st = sd["state"][0]
    assert set(st) == {"step", "exp_avg", "exp_avg_sq"}
    assert float(st["step"].item()) == 2.0
    assert st["exp_avg"].numpy().shape == (2, 3)
    g = sd["param_groups"][0]
    assert g["params"] == [0, 1]
    assert abs(g["lr"] - 0.01) < 1e-12 and tuple(g["betas"]) == (0.9, 0.999) and g["amsgrad"] is False
    before = st["exp_avg"].numpy().copy()
    _steps(lin, opt, 1)
    np.testing.assert_array_equal(st["exp_avg"].numpy(), before)  # a snapshot, not the live buffer


def test_load_restores_hyperparameters():
    _, src = _make("adam")
    src.lr = 0.005
    _, dst = _make("adam")
    dst.load_state_dict(src.state_dict())
    assert abs(dst.lr - 0.005) < 1e-12


def test_load_rejects_malformed_state_without_touching_optimizer():
    lin, opt = _make("adam")
    _steps(lin, opt, 2)
    good = opt.state_dict()

    def variant(edit):
        sd = opt.state_dict()
        edit(sd)
        return sd

    bad = [
        variant(lambda sd: sd["state"][0].__setitem__("exp_avg", pt.zeros([1]))),          # wrong shape
        variant(lambda sd: sd["state"][1].pop("exp_avg_sq")),                               # incomplete
        variant(lambda sd: sd["state"][0].__setitem__("momentum_buffer", pt.zeros([2, 3]))),  # not an Adam entry
        variant(lambda sd: sd["state"][0].__setitem__("exp_avg", pt.zeros([2, 3], dtype=pt.float64))),
        variant(lambda sd: sd["param_groups"][0].__setitem__("params", [0])),              # group size
        variant(lambda sd: sd["state"].__setitem__(7, sd["state"].pop(0))),                 # unknown id
        variant(lambda sd: sd["param_groups"][0].__setitem__("momentum", 0.9)),             # not an Adam option
        {"foo": 1},
    ]
    lin2, opt2 = _make("adam")
    _steps(lin2, opt2, 1)
    before = opt2.state_dict()
    for sd in bad:
        with pytest.raises((ValueError, TypeError)):
            opt2.load_state_dict(sd)
    after = opt2.state_dict()
    assert float(after["state"][0]["step"].item()) == 1.0
    np.testing.assert_array_equal(after["state"][0]["exp_avg"].numpy(), before["state"][0]["exp_avg"].numpy())

    opt2.load_state_dict(good)
    assert float(opt2.state_dict()["state"][0]["step"].item()) == 2.0


def test_load_rejects_non_finite_hyperparameters():
    _, opt = _make("adam")
    for key, val in (("lr", float("nan")), ("eps", float("inf")), ("betas", (float("nan"), 0.999))):
        sd = opt.state_dict()
        sd["param_groups"][0][key] = val
        with pytest.raises(ValueError):
            opt.load_state_dict(sd)
    assert abs(opt.lr - 0.01) < 1e-12


def test_load_of_fresh_state_resets_moments():
    lin, opt = _make("adam")
    _, fresh = _make("adam")
    _steps(lin, opt, 3)
    opt.load_state_dict(fresh.state_dict())
    assert opt.state_dict()["state"] == {}


def test_legacy_lr_only_checkpoint_warns():
    _, opt = _make("sgd_momentum")
    with pytest.warns(UserWarning):
        opt.load_state_dict({"lr": 0.2})
    assert abs(opt.lr - 0.2) < 1e-12


def test_optimizer_keeps_frozen_parameters_frozen():
    lin = pt.nn.Linear(2, 2)
    weight, bias = lin.parameters()
    bias.requires_grad_(False)
    opt = pt.optim.SGD(lin.parameters(), 0.1)
    assert bias.requires_grad is False
    w0, b0 = weight.numpy().copy(), bias.numpy().copy()
    out = lin(pt.tensor([[1.0, 2.0]]))
    out.backward(pt.ones([1, 2]))
    opt.step()
    np.testing.assert_array_equal(bias.numpy(), b0)
    assert not np.array_equal(weight.numpy(), w0)


def test_optimizer_refuses_non_leaf_tensors():
    t = pt.tensor([1.0], requires_grad=True) * 2.0
    with pytest.raises(ValueError):
        pt.optim.SGD([t], 0.1)


SCHEDULERS = {
    "StepLR": lambda o: pt.optim.lr_scheduler.StepLR(o, 1, 0.5),
    "ExponentialLR": lambda o: pt.optim.lr_scheduler.ExponentialLR(o, 0.5),
    "CosineAnnealingLR": lambda o: pt.optim.lr_scheduler.CosineAnnealingLR(o, 4),
    "MultiStepLR": lambda o: pt.optim.lr_scheduler.MultiStepLR(o, [1, 2], 0.5),
    "LinearLR": lambda o: pt.optim.lr_scheduler.LinearLR(o),
    "ReduceLROnPlateau": lambda o: pt.optim.lr_scheduler.ReduceLROnPlateau(o),
    "OneCycleLR": lambda o: pt.optim.lr_scheduler.OneCycleLR(o, 0.1, 10),
}


@pytest.mark.parametrize("name", sorted(SCHEDULERS))
def test_scheduler_keeps_its_optimizer_alive(name):
    lin = pt.nn.Linear(2, 2)
    opt = pt.optim.SGD(lin.parameters(), 0.1)
    ref = weakref.ref(opt)
    sched = SCHEDULERS[name](opt)
    del opt
    gc.collect()
    assert ref() is not None, "scheduler holds a raw pointer to a collected optimizer"
    del sched
    gc.collect()
    assert ref() is None

