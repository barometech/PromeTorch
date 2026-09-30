"""
Audit A07 (1fe1c4a) regression tests: every public Python form of an op must
build the autograd graph and give the analytic gradient.

Baseline behaviour (fails these tests):
  * Tensor methods (x.sum(), x.exp(), x.reshape(), ...) and prometorch.*
    free functions called raw aten ops: no grad_fn, native views copied
    requires_grad=True onto a disconnected tensor, backward() silently did
    nothing -> `loss.sum().backward()` left parameters without gradients
    (also reported by A05 as A05-022).
  * nn.functional.* and the nn.*Loss modules had no backward either;
    CrossEntropyLoss read int64 targets as float32 bits.
  * backward() on a tensor without grad was a silent no-op; .grad of a tensor
    without gradient returned an undefined-tensor sentinel instead of None;
    in-place ops on graph tensors silently produced wrong gradients.

References are analytic NumPy formulas (no upstream torch in the process).
Tolerances: float32 elementwise/reduction over <= 12 elements -> rtol 1e-5, atol 1e-6.
"""
import numpy as np
import pytest

import prometorch as pt

X0 = np.array([[0.5, -1.25, 2.0], [1.5, 0.25, -0.75]], dtype=np.float32)
W0 = np.array([[0.3, -0.2], [0.1, 0.4], [-0.5, 0.6]], dtype=np.float32)
RTOL, ATOL = 1e-5, 1e-6


def leaf(a=X0):
    return pt.tensor(np.array(a, dtype=np.float32), requires_grad=True)


def g(t):
    assert t.grad is not None, "gradient missing"
    return np.asarray(t.grad.numpy(), dtype=np.float64)


def seed_like(y):
    n = int(np.prod(y.shape)) if len(y.shape) else 1
    return np.linspace(0.5, 1.5, n).reshape(y.shape).astype(np.float32)


def check(fn, ref_grad_fn):
    x = leaf()
    y = fn(x)
    assert y.requires_grad, "output lost requires_grad"
    s = seed_like(y)
    y.backward(pt.tensor(s))
    np.testing.assert_allclose(g(x), ref_grad_fn(X0.astype(np.float64), s.astype(np.float64)), rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# A05-022: loss.sum().backward() / .mean().backward()
# --------------------------------------------------------------------------
def test_sum_backward_scalar_loss():
    x = leaf()
    loss = (x * x).sum()
    loss.backward()
    np.testing.assert_allclose(g(x), 2 * X0, rtol=RTOL, atol=ATOL)


def test_mean_backward_scalar_loss():
    x = leaf()
    loss = (x * x).mean()
    loss.backward()
    np.testing.assert_allclose(g(x), 2 * X0 / X0.size, rtol=RTOL, atol=ATOL)


def test_free_function_sum_mean_backward():
    x = leaf()
    pt.sum(x * 3.0).backward()
    np.testing.assert_allclose(g(x), np.full_like(X0, 3.0), rtol=RTOL, atol=ATOL)
    y = leaf()
    pt.mean(y, 0).sum().backward()
    np.testing.assert_allclose(g(y), np.full_like(X0, 0.5), rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# three forms of the same op
# --------------------------------------------------------------------------
def test_three_forms_same_graph():
    grads = []
    for form in (lambda a, b: a + b * 2.0, lambda a, b: a.add(b.mul(2.0)), lambda a, b: pt.add(a, pt.mul(b, 2.0))):
        a, b = leaf(), leaf(X0 * 0.5)
        form(a, b).sum().backward()
        grads.append((g(a), g(b)))
    for ga, gb in grads:
        np.testing.assert_allclose(ga, np.ones_like(X0), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(gb, np.full_like(X0, 2.0), rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# methods
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name,fn,ref", [
    ("reshape", lambda t: t.reshape([3, 2]), lambda x, s: s.reshape(2, 3)),
    ("view", lambda t: t.view(6), lambda x, s: s.reshape(2, 3)),
    ("transpose", lambda t: t.transpose(0, 1), lambda x, s: s.T),
    ("t", lambda t: t.t(), lambda x, s: s.T),
    ("permute", lambda t: t.permute(1, 0), lambda x, s: s.T),
    ("flatten", lambda t: t.flatten(), lambda x, s: s.reshape(2, 3)),
    ("unsqueeze_squeeze", lambda t: t.unsqueeze(0).squeeze(0), lambda x, s: s),
    ("expand", lambda t: t.unsqueeze(0).expand(2, 2, 3), lambda x, s: s.sum(0)),
    ("repeat", lambda t: t.repeat(2, 1), lambda x, s: s[:2] + s[2:]),
    ("getitem", lambda t: t[1], lambda x, s: np.stack([np.zeros(3), s])),
    ("slice", lambda t: t[0:1], lambda x, s: np.concatenate([s, np.zeros((1, 3))])),
    ("clone", lambda t: t.clone(), lambda x, s: s),
    ("contiguous", lambda t: t.t().contiguous(), lambda x, s: s.T),
    ("sum_dim", lambda t: t.sum(1), lambda x, s: np.repeat(s[:, None], 3, 1)),
    ("mean_dim", lambda t: t.mean(0), lambda x, s: np.repeat(s[None, :], 2, 0) / 2),
    ("exp", lambda t: t.exp(), lambda x, s: s * np.exp(x)),
    ("log", lambda t: (t * t + 1.0).log(), lambda x, s: s * 2 * x / (x * x + 1)),
    ("sigmoid", lambda t: t.sigmoid(), lambda x, s: s * (1 / (1 + np.exp(-x))) * (1 - 1 / (1 + np.exp(-x)))),
    ("tanh", lambda t: t.tanh(), lambda x, s: s * (1 - np.tanh(x) ** 2)),
    ("relu", lambda t: t.relu(), lambda x, s: s * (x > 0)),
    ("pow", lambda t: t.pow(2.0), lambda x, s: s * 2 * x),
    ("mm", lambda t: t.mm(pt.tensor(W0)), lambda x, s: s @ W0.T.astype(np.float64)),
    ("matmul", lambda t: t @ pt.tensor(W0), lambda x, s: s @ W0.T.astype(np.float64)),
    ("max_dim", lambda t: t.max(1)[0], lambda x, s: np.eye(3)[x.argmax(1)] * s[:, None]),
    ("min_all", lambda t: t.min(), lambda x, s: (x == x.min()) * s),
    ("clamp", lambda t: t.clamp(-1.0, 1.0), lambda x, s: s * ((x >= -1) & (x <= 1))),
    ("cumsum", lambda t: t.cumsum(1), lambda x, s: np.cumsum(s[:, ::-1], 1)[:, ::-1]),
    ("var", lambda t: t.var(), lambda x, s: s * 2 * (x - x.mean()) / (x.size - 1)),
    ("norm", lambda t: t.norm(), lambda x, s: s * x / np.sqrt((x * x).sum())),
])
def test_method_gradients(name, fn, ref):
    check(fn, ref)


# --------------------------------------------------------------------------
# free functions / functional
# --------------------------------------------------------------------------
def _softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@pytest.mark.parametrize("name,fn,ref", [
    ("pt.exp", lambda t: pt.exp(t), lambda x, s: s * np.exp(x)),
    ("pt.relu", lambda t: pt.relu(t), lambda x, s: s * (x > 0)),
    ("pt.softmax", lambda t: pt.softmax(t, 1),
     lambda x, s: _softmax(x) * (s - (s * _softmax(x)).sum(1, keepdims=True))),
    ("pt.log_softmax", lambda t: pt.log_softmax(t, 1),
     lambda x, s: s - _softmax(x) * s.sum(1, keepdims=True)),
    ("pt.cat", lambda t: pt.cat([t, t * 2.0], 0), lambda x, s: s[:2] + 2 * s[2:]),
    ("pt.stack", lambda t: pt.stack([t, t], 0), lambda x, s: s[0] + s[1]),
    ("pt.where", lambda t: pt.where(t > 0.0, t, t * 2.0), lambda x, s: s * np.where(x > 0, 1, 2)),
    ("F.linear", lambda t: pt.nn.functional.linear(t, pt.tensor(W0.T.copy())), lambda x, s: s @ W0.T.astype(np.float64)),
    ("F.gelu_exact", lambda t: pt.nn.functional.gelu(t),
     lambda x, s: s * (0.5 * (1 + np.vectorize(__import__("math").erf)(x / np.sqrt(2)))
                       + x * np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi))),
])
def test_free_and_functional_gradients(name, fn, ref):
    check(fn, ref)


def test_functional_losses_and_modules_are_differentiable():
    y = np.zeros_like(X0)
    for loss_fn in (lambda a: pt.nn.functional.mse_loss(a, pt.tensor(y)), lambda a: pt.nn.MSELoss()(a, pt.tensor(y))):
        x = leaf()
        loss_fn(x).backward()
        np.testing.assert_allclose(g(x), 2 * X0 / X0.size, rtol=RTOL, atol=ATOL)
    for loss_fn in (lambda a: pt.nn.functional.l1_loss(a, pt.tensor(y)), lambda a: pt.nn.L1Loss()(a, pt.tensor(y))):
        x = leaf()
        loss_fn(x).backward()
        np.testing.assert_allclose(g(x), np.sign(X0) / X0.size, rtol=RTOL, atol=ATOL)


def test_cross_entropy_int64_targets_and_weight():
    tgt = np.array([2, 0], dtype=np.int64)
    w = np.array([10.0, 1.0, 0.1], dtype=np.float32)
    p = _softmax(X0.astype(np.float64))
    for weight in (None, w):
        for fn in (lambda a, wt: pt.nn.functional.cross_entropy(a, pt.from_numpy(tgt), None if wt is None else pt.tensor(wt)),
                   lambda a, wt: pt.nn.CrossEntropyLoss(weight=None if wt is None else pt.tensor(wt))(a, pt.from_numpy(tgt))):
            x = leaf()
            loss = fn(x, weight)
            sw = np.ones(2) if weight is None else w[tgt].astype(np.float64)
            ref_loss = (sw * -np.log(p[[0, 1], tgt])).sum() / sw.sum()
            np.testing.assert_allclose(float(loss.item()), ref_loss, rtol=1e-5)
            loss.backward()
            onehot = np.eye(3)[tgt]
            ref_g = sw[:, None] * (p - onehot) / sw.sum()
            np.testing.assert_allclose(g(x), ref_g, rtol=1e-5, atol=1e-6)


def test_nn_python_activation_wrappers_pass_gradient():
    for act in ("Sigmoid", "Tanh", "SiLU"):
        l1, l2 = pt.nn.Linear(3, 4), pt.nn.Linear(4, 1)
        y = l2(getattr(pt.nn, act)()(l1(pt.tensor(X0))))
        y.sum().backward()
        assert np.abs(g(l1.weight)).sum() > 0, f"{act}: first layer got no gradient"


def test_silu_module_gradient_value():
    x = leaf(np.array([[0.5, -1.0, 2.0]], np.float32))
    pt.nn.SiLU()(x).sum().backward()
    v = np.array([0.5, -1.0, 2.0])
    sg = 1 / (1 + np.exp(-v))
    np.testing.assert_allclose(g(x).ravel(), sg * (1 + v * (1 - sg)), rtol=1e-5)


# --------------------------------------------------------------------------
# backward / grad contract
# --------------------------------------------------------------------------
def test_backward_on_tensor_without_grad_raises():
    with pytest.raises(RuntimeError, match="does not require grad"):
        (pt.tensor([1.0, 2.0]) * 2.0).sum().backward()


def test_grad_is_none_before_backward():
    x = pt.tensor([1.0, 2.0], requires_grad=True)
    assert x.grad is None


def test_inplace_on_graph_tensor_refused_and_allowed_under_no_grad():
    x = pt.tensor([1.0, 2.0], requires_grad=True)
    y = x * 2.0
    with pytest.raises(RuntimeError, match="in-place"):
        y *= 3.0
    with pytest.raises(RuntimeError, match="in-place"):
        x.add_(pt.tensor([1.0, 1.0]))
    with pt.no_grad():
        x.sub_(pt.tensor([0.5, 0.5]))
    np.testing.assert_allclose(x.numpy(), [0.5, 1.5])


# --------------------------------------------------------------------------
# E03-style Python training step through the public API
# --------------------------------------------------------------------------
def test_python_training_step_updates_all_layers():
    pt.manual_seed(0)
    l1, l2 = pt.nn.Linear(3, 4), pt.nn.Linear(4, 1)
    params = l1.parameters() + l2.parameters()
    opt = pt.optim.SGD(params, 0.05)
    x = pt.tensor(X0)
    y = pt.tensor(np.array([[1.0], [-1.0]], np.float32))
    before = [p.numpy().copy() for p in params]
    losses = []
    for _ in range(5):
        opt.zero_grad()
        loss = pt.nn.MSELoss()(l2(pt.nn.Tanh()(l1(x))), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]
    for b, p in zip(before, params):
        assert not np.allclose(b, p.numpy()), "a parameter was not updated"


def test_set_grad_enabled_call_and_context_manager():
    x = pt.tensor([1.0], requires_grad=True)
    try:
        with pt.set_grad_enabled(False):
            assert (x * 2).requires_grad is False
            with pt.set_grad_enabled(True):
                assert (x * 2).requires_grad is True
            assert pt.is_grad_enabled() is False
        assert pt.is_grad_enabled() and (x * 2).requires_grad
        pt.set_grad_enabled(False)      # plain call form keeps working
        assert not pt.is_grad_enabled()
    finally:
        # restore through the C++ function: a failure above must not leave grad
        # mode disabled for the rest of the test session
        pt._C.set_grad_enabled(True)
    assert pt.is_grad_enabled()
