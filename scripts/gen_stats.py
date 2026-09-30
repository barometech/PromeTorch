#!/usr/bin/env python3
"""
gen_stats.py — single source of truth для числовых характеристик PromeTorch.

Считает реальные счётчики из исходников (backward functions, CUDA kernels,
optimizers, LR schedulers, tests, строки кода) и пишет STATS.md + STATS.json.

Зачем: README/CLAUDE/JOURNAL накопили противоречия (backward 112/119/121,
CUDA 92/99/149, optimizers 10/16) — audit 2026-06-02 _claims_drift нашёл
30 находок. Этот скрипт — единственный авторитетный источник. CI-гейт
(`python scripts/gen_stats.py --check`) валит сборку если STATS.md
разошёлся с реальностью.

Usage:
    python scripts/gen_stats.py            # перегенерировать STATS.md/json
    python scripts/gen_stats.py --check    # CI: упасть если есть drift
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

def _tracked_files():
    """git ls-files — только tracked (детерминированно, без build-мусора и
    untracked dev-папок типа nm_quad_qwen/)."""
    try:
        out = subprocess.check_output(["git", "ls-files"], cwd=REPO, text=True)
    except Exception:
        return []
    return [REPO / line for line in out.splitlines() if line]


_ALL_TRACKED = None


def _iter_files(exts):
    global _ALL_TRACKED
    if _ALL_TRACKED is None:
        _ALL_TRACKED = _tracked_files()
    for p in _ALL_TRACKED:
        if p.suffix in exts and p.is_file():
            yield p


def count_backward_functions():
    """struct/class *Backward в torch/csrc/autograd/functions/.
    По git-tracked (rglob по ФС ловил untracked/локальные файлы → дрейф
    между dev-деревом и чистым CI-checkout'ом)."""
    sub = "torch/csrc/autograd/functions/"
    pat = re.compile(r"^\s*(?:struct|class)\s+([A-Za-z_]\w*Backward)\b", re.M)
    names = set()
    for p in _iter_files({".h"}):
        if p.relative_to(REPO).as_posix().startswith(sub):
            names.update(pat.findall(p.read_text(encoding="utf-8", errors="replace")))
    return len(names)


def count_cuda_kernels():
    """__global__ kernel definitions в aten/src/ATen/cuda/ (git-tracked)."""
    sub = "aten/src/ATen/cuda/"
    n = 0
    for p in _iter_files({".cu"}):
        if p.relative_to(REPO).as_posix().startswith(sub):
            txt = p.read_text(encoding="utf-8", errors="replace")
            n += len(re.findall(r"__global__\s+\w", txt))
    return n


def count_optimizers():
    """Классы-оптимизаторы: `class X : public Optimizer` в torch/optim/*.h
    (git-tracked). Раньше считались ФАЙЛЫ (15), хотя adam.h содержит и Adam, и
    AdamW — классов 16 (аудит A01, R12)."""
    sub = "torch/optim/"
    pat = re.compile(r"^\s*class\s+([A-Za-z_]\w*)\s*(?:final\s*)?:\s*public\s+"
                     r"(?:torch::optim::)?Optimizer\b", re.M)
    names = set()
    for p in _iter_files({".h"}):
        if p.relative_to(REPO).as_posix().startswith(sub):
            names.update(pat.findall(p.read_text(encoding="utf-8", errors="replace")))
    return len(names)


def count_lr_schedulers():
    """class *LR / *Scheduler / WarmRestarts в torch/optim/lr_scheduler.h."""
    f = REPO / "torch" / "optim" / "lr_scheduler.h"
    if not f.exists():
        return 0
    txt = f.read_text(encoding="utf-8", errors="replace")
    names = set(re.findall(r"\bclass\s+([A-Za-z_]\w+)", txt))
    sched = {n for n in names if re.search(r"(LR|Scheduler|WarmRestarts|Cyclic|OneCycle)$", n)}
    return len(sched)


def count_tests():
    """Статические счётчики тестового кода (НЕ число выполненных тестов).

    gtest_macros       — вызовы TEST/TEST_F/TEST_P/TYPED_TEST(_P) в исходниках,
                         подключающих <gtest/gtest.h>, под test/ и tests/;
    standalone_programs — самостоятельные тест-программы (свой main(), без gtest)
                         под test/ и tests/.
    Раньше метрика `tests` (833) суммировала подстроку "TEST(" во всех .cpp с
    "test" в пути — вместе с самодельными макросами `#define TEST(name)` в
    standalone-программах, файлами, которые не собирает ни одна цель, и
    backend-only сьютами. Это число макросов, а не выполненных кейсов:
    выполненные/прошедшие — только из ctest (см. .github/workflows/ci.yml)
    (аудит A01, R12)."""
    gtest_pat = re.compile(r"^\s*(?:TEST|TEST_F|TEST_P|TYPED_TEST|TYPED_TEST_P)\s*\(", re.M)
    gtest_macros = 0
    standalone = 0
    for p in _iter_files({".cpp", ".cc"}):
        rel = p.relative_to(REPO).as_posix()
        if not rel.startswith(("test/", "tests/")):
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if "<gtest/gtest.h>" in txt:
            gtest_macros += len(gtest_pat.findall(txt))
        elif re.search(r"\bint\s+main\s*\(", txt):
            standalone += 1
    return {"gtest_macros": gtest_macros, "standalone_programs": standalone}


def count_lines():
    """Строки кода по категориям через wc-эквивалент (чистый Python).
    cpp_h/cuda/python — ВСЕ git-tracked файлы (включая тесты, примеры, бенчмарки,
    экспериментальные каталоги); cpp_h_core — только ядро c10/, aten/, torch/."""
    cats = {"cpp_h": {".cpp", ".h", ".hpp"}, "cuda": {".cu", ".cuh"},
            "python": {".py"}}
    core_prefixes = ("c10/", "aten/", "torch/")
    out = {}
    for name, exts in cats.items():
        total = 0
        core = 0
        for p in _iter_files(exts):
            try:
                # Чистый счёт \n-байтов (как wc -l): CRLF/LF дают одинаковое
                # число \n, а вот `sum(1 for _ in open)` добавлял финальную
                # строку без \n по-разному на Windows-checkout vs чистом Linux
                # (git трогает финальный перевод) → STATS drift между dev и CI.
                n = p.read_bytes().count(b"\n")
            except OSError:
                continue
            total += n
            if p.relative_to(REPO).as_posix().startswith(core_prefixes):
                core += n
        out[name] = total
        if name == "cpp_h":
            out["cpp_h_core"] = core
    return out


def git_short_head():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
            text=True).strip()
    except Exception:
        return "unknown"


def collect():
    lines = count_lines()
    tests = count_tests()
    return {
        "head": git_short_head(),
        "backward_functions": count_backward_functions(),
        "cuda_kernels": count_cuda_kernels(),
        "optimizers": count_optimizers(),
        "lr_schedulers": count_lr_schedulers(),
        "test_gtest_macros": tests["gtest_macros"],
        "test_standalone_programs": tests["standalone_programs"],
        "lines_cpp_h": lines["cpp_h"],
        "lines_cpp_h_core": lines["cpp_h_core"],
        "lines_cuda": lines["cuda"],
        "lines_python": lines["python"],
    }


def render_md(s):
    return f"""# PromeTorch — STATS (auto-generated)

**НЕ редактировать вручную.** Сгенерировано `scripts/gen_stats.py` из
исходников. README/docs должны ссылаться на эти числа, не хардкодить их.
CI-гейт: `python scripts/gen_stats.py --check`.

Это **статические счётчики исходного кода**, а не число работающих или
проверенных возможностей: класс `*Backward` не означает проверенную производную,
определение `__global__` — рабочее ядро, макрос `TEST` — выполненный тест.
Число реально выполненных тестов даёт только `ctest` (CI: `.github/workflows/ci.yml`).

HEAD: `{s['head']}`

| Метрика | Значение | Что считается |
|---------|---------:|---------------|
| Backward functions | {s['backward_functions']} | классы/структуры `*Backward` в `torch/csrc/autograd/functions/` |
| CUDA kernels | {s['cuda_kernels']} | определения `__global__` в `aten/src/ATen/cuda/*.cu` |
| Optimizers | {s['optimizers']} | классы `: public Optimizer` в `torch/optim/` |
| LR schedulers | {s['lr_schedulers']} | классы `*LR`/`*Scheduler`/... в `torch/optim/lr_scheduler.h` |
| Test macros (gtest) | {s['test_gtest_macros']} | `TEST`/`TEST_F`/`TEST_P`/`TYPED_TEST` в `test/`, `tests/` (с `<gtest/gtest.h>`), включая не собираемые по умолчанию |
| Standalone test programs | {s['test_standalone_programs']} | тест-программы со своим `main()` без gtest в `test/`, `tests/` |
| Строк C++/headers (всё) | {s['lines_cpp_h']:,} | все tracked `.cpp/.h/.hpp`, включая тесты и примеры |
| Строк C++/headers (ядро) | {s['lines_cpp_h_core']:,} | только `c10/`, `aten/`, `torch/` |
| Строк CUDA | {s['lines_cuda']:,} | все tracked `.cu/.cuh` |
| Строк Python | {s['lines_python']:,} | все tracked `.py` |
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="CI mode: exit 1 if STATS.md/json out of date")
    args = ap.parse_args()

    stats = collect()
    md_path = REPO / "STATS.md"
    json_path = REPO / "STATS.json"
    new_md = render_md(stats)
    new_json = json.dumps(stats, indent=2, ensure_ascii=False) + "\n"

    if args.check:
        old_md = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
        old_json = json_path.read_text(encoding="utf-8") if json_path.exists() else ""
        # Поле `head` (git-хэш) исключаем из сравнения: оно ПРИНЦИПИАЛЬНО
        # не может совпасть — хэш коммита неизвестен до самого коммита, значит
        # committed STATS всегда содержит head предыдущего коммита, а CI на
        # checkout считает свой. Это chicken-and-egg, а не реальный drift.
        def _nh_json(s):
            return re.sub(r'"head":\s*"[^"]*"', '"head": "*"', s)
        def _nh_md(s):
            return re.sub(r'HEAD: `[^`]*`', 'HEAD: `*`', s)
        if _nh_md(old_md) != _nh_md(new_md) or _nh_json(old_json) != _nh_json(new_json):
            print("STATS drift detected. Run: python scripts/gen_stats.py",
                  file=sys.stderr)
            print("--- current ---", file=sys.stderr)
            print(new_json, file=sys.stderr)
            return 1
        print("STATS up to date.")
        return 0

    md_path.write_text(new_md, encoding="utf-8")
    json_path.write_text(new_json, encoding="utf-8")
    print(f"Wrote {md_path.name} + {json_path.name}")
    print(new_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
