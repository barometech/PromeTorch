"""
Политика python/tests (аудит A01).

Тесты гоняются против импортируемого пакета prometorch с РЕАЛЬНО загруженным
C++-расширением _C:
  * по умолчанию — установленный пакет (колесо / `pip install .`); если он не
    установлен, берётся python/prometorch из дерева (dev-сборка CMake кладёт
    туда _C);
  * если _C не загрузился, `import prometorch` сам по себе НЕ падает (подставляет
    stub'ы с warning) — поэтому сессия прерывается здесь с ненулевым кодом, а не
    превращается в каскад однотипных ошибок/пропусков;
  * PT_TEST_REQUIRE_INSTALLED=1 (CI) — дополнительно требует, чтобы пакет был
    импортирован из site-packages, а не из дерева исходников.

conftest импортирует пакет ДО тест-модулей, поэтому их собственный
`sys.path.insert(0, <repo>/python)` не подменяет установленный пакет деревом.
Допустимые пропуски — только явно условные (например, нет upstream torch для
interop-тестов); CI печатает их причины (`pytest -rs`).
"""
import os
import sys
import sysconfig

import pytest


def _import_prometorch():
    try:
        import prometorch
        return prometorch
    except ImportError:
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, os.path.abspath(os.path.join(here, "..")))
        import prometorch
        return prometorch


_pt = _import_prometorch()

if not getattr(_pt, "_C_AVAILABLE", False):
    pytest.exit(
        f"prometorch._C не загружен ({getattr(_pt, '_C_ERROR', None)!r}); python/tests "
        f"требуют собранного расширения (pip install . или dev-сборка с PT_BUILD_PYTHON=ON)",
        returncode=1,
    )

if os.environ.get("PT_TEST_REQUIRE_INSTALLED") == "1":
    _pkg = os.path.normcase(os.path.realpath(os.path.dirname(_pt.__file__)))
    _site = {os.path.normcase(os.path.realpath(p)) for p in (sysconfig.get_paths().get("purelib"),
                                           sysconfig.get_paths().get("platlib")) if p}
    if not any(os.path.commonpath([_pkg, s]) == s for s in _site):
        pytest.exit(f"prometorch импортирован не из site-packages: {_pkg}", returncode=1)
