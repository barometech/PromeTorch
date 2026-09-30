#!/usr/bin/env python3
"""
check_versions.py — версии PromeTorch во всех местах, где они захардкожены, согласованы.

  * числовая версия C++: CMakeLists.txt project(VERSION) == c10/macros/Macros.h
    PT_VERSION_STRING == версии PromeServe (/api/version, баннер, MCP clientInfo);
  * версия Python-пакета (PEP 440): pyproject.toml [project].version ==
    python/prometorch/__init__.py __version__ == python/csrc/init.cpp __version__;
  * релизная часть версии пакета (без a/b/rc/dev/post) == версии C++.

CI: .github/workflows/ci.yml (stats-check). Код выхода 1 при расхождении (аудит A01).
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def grab(rel, pattern, flags=0):
    txt = (REPO / rel).read_text(encoding="utf-8", errors="replace")
    m = re.search(pattern, txt, flags)
    return m.group(1) if m else None


def main():
    cpp = {
        "CMakeLists.txt project(VERSION)": grab("CMakeLists.txt", r"project\(\s*PromeTorch\s+VERSION\s+([0-9][0-9.]*)", re.S),
        "c10/macros/Macros.h PT_VERSION_STRING": grab("c10/macros/Macros.h", r'#define\s+PT_VERSION_STRING\s+"([^"]+)"'),
        "promeserve/api_handlers.h /api/version": grab("promeserve/api_handlers.h", r'\\"version\\":\\"([0-9][0-9.]*)-promeserve'),
        "promeserve/promeserve.h banner": grab("promeserve/promeserve.h", r"PromeServe v([0-9][0-9.]*)"),
        "promeserve/mcp_client.h clientInfo": grab("promeserve/mcp_client.h", r'\["version"\]\.s\s*=\s*"([^"]+)"'),
    }
    py = {
        "pyproject.toml [project].version": grab("pyproject.toml", r'^version\s*=\s*"([^"]+)"', re.M),
        "python/prometorch/__init__.py __version__": grab("python/prometorch/__init__.py", r'^__version__\s*=\s*"([^"]+)"', re.M),
        "python/csrc/init.cpp __version__": grab("python/csrc/init.cpp", r'm\.attr\("__version__"\)\s*=\s*"([^"]+)"'),
    }
    errors = []
    for k, v in {**cpp, **py}.items():
        print(f"{v!s:12s} {k}")
        if v is None:
            errors.append(f"не найдена версия: {k}")
    cvals = {v for v in cpp.values() if v}
    pvals = {v for v in py.values() if v}
    if len(cvals) > 1:
        errors.append(f"C++/PromeServe версии расходятся: {sorted(cvals)}")
    if len(pvals) > 1:
        errors.append(f"версии Python-пакета расходятся: {sorted(pvals)}")
    if len(cvals) == 1 and len(pvals) == 1:
        c, p = next(iter(cvals)), next(iter(pvals))
        m = re.match(r"^(\d+(?:\.\d+)*)", p)
        release = m.group(1) if m else p
        if release != c:
            errors.append(f"релизная часть версии пакета {p!r} ({release}) != версии C++ {c!r}")
    if errors:
        for e in errors:
            print("VERSION MISMATCH:", e, file=sys.stderr)
        return 1
    print("versions consistent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
