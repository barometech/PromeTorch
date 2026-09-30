#!/usr/bin/env python3
"""privacy_check.py — не дать приватному попасть в публичный репозиторий.

Что ищет (общие шаблоны, безопасно держать в открытом репо):
  * приватные ключи (PEM/OpenSSH/PuTTY), типовые форматы API-ключей и токенов;
  * пароли/учётки в явном виде (password=..., пароль: ..., user:pass@host в URL);  # privacy-check: allow (описание правила)
  * SSH/SCP/plink-команды с конкретным портом (-p/-P <число>) — адрес стенда не публикуем;
  * имена файлов приватных ключей (*.ppk, id_rsa, id_ed25519 без .pub);  # privacy-check: allow (описание правила)
  * пути вида C:\\Users\\<реальное имя>\\...;
  * публичные IPv4-адреса (кроме loopback/документационных/частных диапазонов).

Плюс локальный список запрещённых строк `.privacy-denylist` (в .gitignore, в репо НЕ коммитится):
по строке на запись — точная подстрока или `re:<регулярка>`. Туда владелец вносит адреса своих
серверов, имена партнёров и т.п. — сами эти строки публиковать нельзя, поэтому список локальный.

Режимы:
  python scripts/privacy_check.py                 # tracked-файлы рабочего дерева (CI и вручную)
  python scripts/privacy_check.py --staged        # только индекс (pre-commit)
  python scripts/privacy_check.py --history A..B  # добавленные строки в диапазоне коммитов (перед публикацией)
Подавить ложное срабатывание в конкретной строке: комментарий `privacy-check: allow` на этой строке.
Код выхода: 0 — чисто, 1 — найдены совпадения, 2 — ошибка запуска.
"""
from __future__ import annotations

import argparse
import ipaddress
import os
import re
import subprocess
import sys

ALLOW_MARK = "privacy-check: allow"

# (имя правила, регулярка). Регулярки намеренно узкие: цель — ноль шума на текущем дереве.
GENERIC_RULES = [
    ("private-key-block", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE KEY-----")),
    ("putty-private-key", re.compile(r"PuTTY-User-Key-File-\d")),
    ("google-api-key", re.compile(r"AIza[0-9A-Za-z_\-]{35}")),
    ("openai-style-key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{32,}")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("hf-token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("url-with-credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@'\"<>]+:[^\s/@'\"<>]+@[^\s/'\"<>]+", re.I)),
    ("password-assignment", re.compile(
        r"(?i)(?<![$\w])(?:password|passwd|pwd|пароль)\b\s*[:=]\s*['\"]?(?!<|\$\{|\$\(|\*{3}|x{3}|your|changeme|none|null|\"\"|''|os\.environ|getenv)[^\s'\"<>]{4,}")),
    ("ssh-with-port", re.compile(r"\b(?:ssh|scp|sftp|plink(?:\.exe)?|pscp(?:\.exe)?)\b[^\n]*?\s-[pP]\s+\d{2,5}\b")),
    ("private-key-filename", re.compile(r"[\w.\-]+\.ppk\b|\bid_(?:rsa|ed25519|ecdsa|dsa)\b(?!\.pub)")),
    ("windows-user-path", re.compile(r"(?i)\b[A-Z]:[\\/]+Users[\\/]+(?!USER\b|<user>|user\b|%USERNAME%|Public\b|Default\b|\$env)[A-Za-z0-9._-]+[\\/]")),
]

IPV4 = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")

BINARY_EXT = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".woff", ".woff2", ".ttf", ".otf", ".zip", ".gz",
    ".tar", ".xz", ".bz2", ".7z", ".a", ".o", ".so", ".dll", ".exe", ".lib", ".pyd", ".abs", ".bin",
    ".gguf", ".pt", ".pth", ".onnx", ".npy", ".npz", ".tokens", ".mask", ".whl",
}

# Пути, где заведомо лежат синтетические примеры/фикстуры для security-тестов.
SKIP_PATH_PREFIXES = ("tests/promeserve/fixtures/", "audit/")


def ip_is_publishable(s: str) -> bool:
    try:
        ip = ipaddress.ip_address(s)
    except ValueError:
        return True  # не IP (версия вида 1.2.3.4 с числами >255 и т.п.)
    if ip.is_loopback or ip.is_private or ip.is_unspecified or ip.is_link_local or ip.is_multicast or ip.is_reserved:
        return True
    for net in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24", "100.64.0.0/10"):
        if ip in ipaddress.ip_network(net):
            return True
    # Похоже на номер версии/раздела (1.0.0.0, 3.1.4.2, 9.1.4.1 ...): все октеты маленькие.
    parts = [int(p) for p in s.split(".")]
    if max(parts) <= 20 or (parts[0] < 10 and parts[3] == 0):
        return True
    return False


def load_denylist(root: str) -> list[tuple[str, re.Pattern | str]]:
    path = os.path.join(root, ".privacy-denylist")
    out: list[tuple[str, re.Pattern | str]] = []
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if line.startswith("re:"):
                out.append(("denylist-regex", re.compile(line[3:])))
            else:
                out.append(("denylist", line))
    return out


def scan_text(rel: str, text: str, deny) -> list[tuple[str, int, str]]:
    hits = []
    for no, line in enumerate(text.splitlines(), 1):
        if ALLOW_MARK in line:
            continue
        for name, rx in GENERIC_RULES:
            if rx.search(line):
                hits.append((name, no, line))
        for m in IPV4.finditer(line):
            if not ip_is_publishable(m.group(1)):
                hits.append(("public-ipv4", no, line))
                break
        for name, pat in deny:
            if (pat.search(line) if isinstance(pat, re.Pattern) else pat in line):
                hits.append((name, no, line))
    return hits


def git(root: str, *args: str) -> str:
    return subprocess.run(["git", "-C", root, *args], check=True, capture_output=True,
                          text=True, encoding="utf-8", errors="replace").stdout


def mask(line: str) -> str:
    """Не печатать найденное значение целиком: оставляем начало строки и маскируем хвост."""
    line = line.strip()
    return (line[:48] + " …[скрыто]") if len(line) > 48 else line[: max(8, len(line) // 2)] + " …[скрыто]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--staged", action="store_true")
    g.add_argument("--history", metavar="RANGE")
    ap.add_argument("--no-denylist", action="store_true", help="игнорировать локальный .privacy-denylist")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    deny = [] if a.no_denylist else load_denylist(root)

    findings: list[tuple[str, str, int, str]] = []
    try:
        if a.history:
            patch = git(root, "log", "-p", "--no-color", "--unified=0", "--format=commit %H", a.history)
            cur_file, cur_commit = "?", "?"
            added: dict[tuple[str, str], list[str]] = {}
            for ln in patch.splitlines():
                if ln.startswith("commit "):
                    cur_commit = ln.split()[1][:10]
                elif ln.startswith("+++ "):
                    cur_file = ln[6:] if ln.startswith("+++ b/") else ln[4:]
                elif ln.startswith("+") and not ln.startswith("+++"):
                    added.setdefault((cur_commit, cur_file), []).append(ln[1:])
            for (commit, rel), lines in added.items():
                if rel.startswith(SKIP_PATH_PREFIXES) or os.path.splitext(rel)[1].lower() in BINARY_EXT:
                    continue
                for name, no, line in scan_text(rel, "\n".join(lines), deny):
                    findings.append((name, f"{commit}:{rel}", no, line))
        else:
            if a.staged:
                files = [f for f in git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines() if f]
            else:
                files = [f for f in git(root, "ls-files").splitlines() if f]
            for rel in files:
                if rel.startswith(SKIP_PATH_PREFIXES) or os.path.splitext(rel)[1].lower() in BINARY_EXT:
                    continue
                if a.staged:
                    try:
                        text = git(root, "show", f":{rel}")
                    except subprocess.CalledProcessError:
                        continue
                else:
                    p = os.path.join(root, rel)
                    if not os.path.isfile(p) or os.path.getsize(p) > 8 * 1024 * 1024:
                        continue
                    with open(p, "rb") as fh:
                        blob = fh.read()
                    if b"\x00" in blob[:4096]:
                        continue
                    text = blob.decode("utf-8", errors="replace")
                for name, no, line in scan_text(rel, text, deny):
                    findings.append((name, rel, no, line))
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"privacy_check: не удалось выполнить git: {e}", file=sys.stderr)
        return 2

    if not findings:
        print(f"privacy_check: чисто (правил: {len(GENERIC_RULES) + 1}, локальный denylist: {len(deny)} записей)")
        return 0
    print(f"privacy_check: найдено {len(findings)} совпадений — публиковать нельзя, пока не исправлено:")
    for name, where, no, line in findings:
        print(f"  [{name}] {where}:{no}: {mask(line)}")
    print(f"Ложное срабатывание — поставить на строке комментарий '{ALLOW_MARK}'.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
