#!/usr/bin/env python3
"""
wheel_smoke.py — настоящий smoke-тест УСТАНОВЛЕННОГО колеса prometorch.

Запускается cibuildwheel (pyproject.toml: tool.cibuildwheel.test-command) и
wheels.yml после установки колеса в чистое окружение, из каталога ВНЕ дерева
исходников. Код выхода != 0, если:

  * C++-расширение prometorch._C не загрузилось. `import prometorch` в этом
    случае НЕ падает: __init__.py подменяет _C stub-модулем и выдаёт только
    warning, а `import prometorch._C` возвращает этот stub. Поэтому проверяем
    _C_AVAILABLE и реальный файл расширения (.so/.pyd), а не факт импорта;
  * пакет импортирован из дерева исходников, а не из site-packages
    (PT_SMOKE_ALLOW_SOURCE_TREE=1 отключает эту проверку для dev-прогона);
  * не работают: создание тензора, нетривиальный backward, шаг оптимизатора,
    save/load (значения сравниваются с аналитическими, NaN не проходит).

Использование:  python scripts/wheel_smoke.py
"""
import math
import os
import sys
import sysconfig
import tempfile


def fail(msg):
    print(f"WHEEL SMOKE FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def close(a, b, tol=1e-5):
    """Поэлементное сравнение с проверкой конечности (NaN не проходит)."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        if abs(x - y) > tol * max(1.0, abs(y)):
            return False
    return True


def flat(t):
    """Плоский список float. Tensor.tolist() в prometorch может вернуть numpy-массив
    (а не вложенный list, как в PyTorch), поэтому нормализуем через numpy."""
    import numpy as np
    return [float(v) for v in np.asarray(t.tolist(), dtype=np.float64).ravel()]


def main():
    import prometorch as pt

    # --- 1. _C действительно загружен, а не подменён stub'ом ------------------
    if not getattr(pt, "_C_AVAILABLE", False):
        fail(f"prometorch._C не загрузился: {getattr(pt, '_C_ERROR', None)!r}")
    if getattr(pt, "_C_ERROR", None):
        fail(f"prometorch._C_ERROR = {pt._C_ERROR!r}")
    import prometorch._C as C
    c_file = getattr(C, "__file__", None) or ""
    if not c_file.endswith((".so", ".pyd", ".dylib")):
        fail(f"prometorch._C не является скомпилированным расширением: {C!r}")
    # normcase: Windows, Python 3.9/3.10 — sysconfig отдаёт "Lib", а __file__ содержит "lib".
    pkg_dir = os.path.normcase(os.path.realpath(os.path.dirname(pt.__file__)))
    site_dirs = {os.path.normcase(os.path.realpath(p)) for p in (sysconfig.get_paths().get("purelib"),
                                               sysconfig.get_paths().get("platlib")) if p}
    installed = any(os.path.commonpath([pkg_dir, s]) == s for s in site_dirs)
    if not installed and os.environ.get("PT_SMOKE_ALLOW_SOURCE_TREE") != "1":
        fail(f"prometorch импортирован не из site-packages: {pkg_dir} (site: {sorted(site_dirs)})")
    print(f"prometorch {pt.__version__} from {pkg_dir}")
    print(f"_C = {c_file}")

    # --- 2. Tensor + нетривиальный backward: y = x^3 (цепочка из двух mul),
    #        VJP с v = ones  ->  dy/dx = 3x^2.
    #        Редукции sum()/mean() в Python-API на 1fe1c4a рвут граф (requires_grad
    #        результата = False, backward молча ничего не делает) — это дефект
    #        привязок (аудит A01 -> A07), поэтому smoke упаковки использует явный
    #        grad_output вместо `.sum().backward()`.
    x = pt.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x * x * x
    if not close(flat(y), [1.0, 8.0, 27.0]):
        fail(f"forward x^3 = {flat(y)}, ожидалось [1, 8, 27]")
    if not y.requires_grad:
        fail("y = x*x*x не требует градиента — граф не построен")
    y.backward(pt.ones([3]))
    try:
        g = flat(x.grad)
    except Exception as e:  # неопределённый grad -> Tensor.h: Check failed: defined()
        fail(f"x.grad не вычислен после backward: {e}")
    if not close(g, [3.0, 12.0, 27.0]):
        fail(f"grad x^3 = {g}, ожидалось [3, 12, 27]")
    print("backward OK:", g)

    # --- 3. nn.Linear + SGD: ровно один шаг w <- w - lr * dL/dw ----------------
    lin = pt.nn.Linear(3, 2)
    params = lin.parameters()
    before = [flat(p) for p in params]
    opt = pt.optim.SGD(params, lr=0.1)
    opt.zero_grad()
    inp = pt.tensor([[1.0, 2.0, 3.0]])
    out = lin(inp)                        # [1, 2]
    out.backward(pt.ones([1, 2]))         # dL/dW = [[1,2,3],[1,2,3]], dL/db = [1,1]
    opt.step()
    after = [flat(p) for p in lin.parameters()]
    expect = []
    for b in before:
        if len(b) == 6:
            g = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
        elif len(b) == 2:
            g = [1.0, 1.0]
        else:
            fail(f"неожиданная форма параметра Linear(3,2): {len(b)} элементов")
        expect.append([w - 0.1 * gi for w, gi in zip(b, g)])
    for i, (a, e) in enumerate(zip(after, expect)):
        if not close(a, e):
            fail(f"SGD step: параметр {i} = {a}, ожидалось {e}")
    print("optimizer step OK")

    # --- 4. save/load тензора и state_dict ------------------------------------
    with tempfile.TemporaryDirectory() as d:
        p1 = os.path.join(d, "t.ptor")
        t = pt.tensor([[1.5, -2.0], [0.25, 8.0]])
        pt.save(t, p1)
        t2 = pt.load(p1)
        if list(t2.shape) != [2, 2] or not close(flat(t2), flat(t), tol=0.0):
            fail(f"save/load тензора: {flat(t2)} vs {flat(t)}")
        p2 = os.path.join(d, "sd.ptor")
        sd = {"w": t, "b": pt.tensor([3.0])}
        pt.save_state_dict(sd, p2)
        sd2 = pt.load_state_dict(p2)
        if set(sd2) != {"w", "b"} or not close(flat(sd2["w"]), flat(t), tol=0.0) \
                or not close(flat(sd2["b"]), [3.0], tol=0.0):
            fail(f"save/load state_dict: {sorted(sd2)}")
    print("save/load OK")
    print("WHEEL SMOKE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
