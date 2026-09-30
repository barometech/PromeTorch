"""
Audit A07 (1fe1c4a) regression tests: exposed ecosystem APIs (autograd extras,
distributed, trainer, nn utilities) must either work or refuse explicitly.
"""
import subprocess
import sys
import tempfile
import textwrap

import numpy as np
import pytest

import prometorch as pt
from prometorch.trainer import LightningModule, Trainer, TrainerConfig


def _run(code, timeout=60):
    p = subprocess.run([sys.executable, "-W", "ignore", "-c", textwrap.dedent(code)],
                       capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


# ------------------------------------------------------------ autograd extras
def test_vmap_moves_dim_like_movedim():
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    got = pt.autograd.vmap(lambda t: t.reshape([6]), pt.tensor(a), 2, 0).numpy()
    want = np.stack([a[:, :, i].reshape(6) for i in range(4)], 0)
    np.testing.assert_array_equal(got, want)
    got2 = pt.autograd.vmap(lambda t: t * 2.0, pt.tensor(a), 0, 2).numpy()
    np.testing.assert_array_equal(got2, np.moveaxis(a * 2.0, 0, 2))


def test_dual_level_exit_pops_level():
    lvl = pt.autograd.DualLevel()
    with lvl:
        pt.autograd.make_dual(pt.tensor([1.0]), pt.tensor([5.0]))
    with pytest.raises(RuntimeError):
        pt.autograd.make_dual(pt.tensor([1.0]), pt.tensor([5.0]))


def test_jvp_never_returns_silent_zero():
    # exact value when the engine supports it, otherwise an explicit error —
    # the baseline returned a zero tangent for every ordinary op
    x = pt.tensor([1.0, 2.0, 3.0])
    try:
        _, tan = pt.autograd.jvp(lambda t: t * t, x, pt.tensor([1.0, 1.0, 1.0]))
    except RuntimeError:
        return
    np.testing.assert_allclose(tan.numpy(), [2.0, 4.0, 6.0], rtol=1e-5)


# ------------------------------------------------------------ distributed
def test_init_process_group_single_rank():
    from prometorch import distributed as d
    pg = d.init_process_group(backend="shared_memory", rank=0, world_size=1)
    assert pg is not None and d.get_rank() == 0 and d.get_world_size() == 1


def test_intra_process_all_reduce_from_threads_does_not_deadlock():
    rc, out = _run("""
        import os, threading, prometorch as pt
        C = pt._C.distributed
        pgs = C.init_process_group("shared_memory", 2)
        ts = [pt.ones([4]), pt.ones([4]) * 2.0]
        th = [threading.Thread(target=lambda r=r: pgs[r].all_reduce(ts[r], C.ReduceOp.SUM)) for r in range(2)]
        [t.start() for t in th]; [t.join(20) for t in th]
        alive = any(t.is_alive() for t in th)
        print("RESULT", alive, ts[0].numpy().tolist() if not alive else None, flush=True)
        os._exit(3 if alive else 0)
    """, timeout=60)
    assert rc == 0 and "RESULT False [3.0, 3.0, 3.0, 3.0]" in out, out


# ------------------------------------------------------------ nn utilities
def test_clip_grad_norm_inf():
    lin = pt.nn.Linear(2, 1, False)
    y = lin(pt.tensor(np.array([[3.0, -4.0]], np.float32)))
    y.sum().backward()
    assert abs(pt.nn.utils.clip_grad_norm_(lin.parameters(), 100.0, float("inf")) - 4.0) < 1e-5


def test_clip_grad_norm_float64_and_generator():
    # float64 gradients were read as float32 (total_norm 2.125 instead of 5); torch accepts any iterable
    p = pt.tensor(np.array([0.0, 0.0]), dtype=pt.float64, requires_grad=True)
    (p * pt.tensor(np.array([3.0, -4.0]), dtype=pt.float64)).sum().backward()
    total = pt.nn.utils.clip_grad_norm_((q for q in [p]), 1.0)
    assert abs(total - 5.0) < 1e-9
    np.testing.assert_allclose(p.grad.numpy(), [0.6, -0.8], rtol=1e-5)


def test_pad_refuses_unsupported_mode_and_keeps_grad():
    f = pt.nn.functional
    t = pt.tensor(np.array([[[1.0, 2.0, 3.0]]], np.float32), requires_grad=True)
    with pytest.raises(RuntimeError):
        pt._C.nn.functional.pad(t, [1, 1], "reflect", 0.0)
    out = pt._C.nn.functional.pad(t, [1, 2], "constant", 0.5)
    assert out.numpy().tolist() == [[[0.5, 1.0, 2.0, 3.0, 0.5, 0.5]]]
    out.sum().backward()
    np.testing.assert_allclose(t.grad.numpy(), np.ones((1, 1, 3)))


def test_linear_weight_assignment_is_not_silently_ignored():
    emb = pt.nn.Embedding(5, 3)
    head = pt.nn.Linear(3, 5, False)
    with pytest.warns(UserWarning):
        head.weight = emb.weight
    np.testing.assert_array_equal(head.weight.numpy(), emb.weight.numpy())


def test_nn_wrappers_state_dict_roundtrip():
    pt.manual_seed(3)
    for make in (lambda: pt.nn.Linear(2, 3), lambda: pt.nn.Embedding(5, 3), lambda: pt.nn.LayerNorm(4)):
        src, dst = make(), make()
        with pt.no_grad():
            for p in src.parameters():
                p.add_(1.5)
        sd = src.state_dict()
        assert len(sd) == len(src.parameters()) > 0, f"{type(src).__name__}: state_dict misses parameters"
        dst.load_state_dict(sd)
        for a, b in zip(src.parameters(), dst.parameters()):
            np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_wrapped_modules_expose_their_parameters_as_attributes():
    lin = pt.nn.Linear(3, 2)
    assert lin.bias is not None and lin.bias.numpy().shape == (2,)
    assert pt.nn.Linear(3, 2, False).bias is None
    ln = pt.nn.LayerNorm(4)
    assert ln.weight.numpy().shape == (4,) and ln.bias.numpy().shape == (4,)
    with pytest.raises(AttributeError):
        lin.no_such_attribute


def test_vision_mobilenet_v2_is_callable():
    # the C++ model reaches Python as a plain _C.nn.Module; it had neither forward nor __call__
    m = pt.vision.mobilenet_v2(10, 1.0)
    out = m(pt.zeros([1, 3, 32, 32])).numpy()
    assert out.shape == (1, 10) and np.isfinite(out).all()
    np.testing.assert_array_equal(m.forward(pt.zeros([1, 3, 32, 32])).numpy(), out)


def test_module_zero_grad_before_backward():
    class Wrap(pt.nn.Module):
        def __init__(self):
            super().__init__()
            self.l = pt.nn.Linear(2, 2)
    Wrap().zero_grad()


# ------------------------------------------------------------ trainer
class _M(LightningModule):
    def __init__(self, loss="module"):
        super().__init__()
        self.lin = pt.nn.Linear(2, 1, False)
        self.loss_kind = loss

    def training_step(self, batch, idx):
        x, y = batch
        if self.loss_kind == "nograd":
            return (self.lin(x) - y).detach().sum()
        return pt.nn.MSELoss()(self.lin(x), y)

    def configure_optimizer(self):
        return pt.optim.SGD(self.lin.parameters(), 0.1)


def _batch():
    return pt.tensor(np.array([[1.0, 2.0]], np.float32)), pt.tensor(np.array([[3.0]], np.float32))


def _fit(module, batches, k=1):
    cfg = TrainerConfig(max_epochs=1, checkpoint_dir=tempfile.mkdtemp(), enable_progress_bar=False,
                        accumulate_grad_batches=k, save_every_n_epochs=0)
    Trainer(cfg).fit(module, batches)
    return module.lin.weight.numpy().copy()


def test_trainer_updates_weights_and_accumulation_scales_gradients():
    m1, m2 = _M(), _M()
    with pt.no_grad():
        m1.lin.weight.zero_()
        m2.lin.weight.zero_()
    w_one = _fit(m1, [_batch()], k=1)
    w_acc = _fit(m2, [_batch(), _batch()], k=2)
    assert not np.allclose(w_one, 0.0)
    np.testing.assert_allclose(w_acc, w_one, rtol=1e-6, atol=1e-7)


def test_trainer_surfaces_backward_errors():
    with pytest.raises(RuntimeError):
        _fit(_M("nograd"), [_batch()])


def test_lightning_module_state_dict_includes_python_submodules():
    m = _M()
    sd = m.state_dict()
    assert "lin.weight" in sd and len(m.parameters()) == 1
    m2 = _M()
    m2.load_state_dict(sd)
    np.testing.assert_array_equal(m2.lin.weight.numpy(), m.lin.weight.numpy())
