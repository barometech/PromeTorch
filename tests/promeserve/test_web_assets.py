"""
Web UI assets: сервер обязан отдавать UI независимо от текущего каталога.

Регрессия аудита A01 (R19/E29), база 1fe1c4a: GET / искал web/index.html только
относительно CWD, а mcp.js (его подключает index.html) не раздавался вовсе (404).
Release-архив/`cmake --install` кладут бинарь в <prefix>/bin, ассеты — в
<prefix>/share/promeserve/web, поэтому установленный сервер, запущенный из
произвольного каталога, отдавал вместо UI текст "PromeServe is running".

Тесты:
  * основной сервер сессии (conftest, CWD = корень репозитория): / → HTML UI,
    /mcp.js → JavaScript;
  * «перемещённая установка»: копия бинаря в <tmp>/bin, ассеты в
    <tmp>/share/promeserve/web, сервер стартует из пустого каталога без
    checkout'а — / и /mcp.js всё равно отдают UI.
"""
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from conftest import REPO_ROOT, find_promeserve_bin

WEB_SRC = REPO_ROOT / "promeserve" / "web"


def _get(url, timeout=5.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _assert_ui(base_url):
    status, ctype, body = _get(base_url + "/")
    assert status == 200
    assert ctype.startswith("text/html"), f"GET / отдал {ctype!r}: {body[:80]!r} — UI не найден"
    assert b"<html" in body.lower()
    assert b'src="mcp.js"' in body, "index.html больше не подключает mcp.js — обнови тест"
    status, ctype, body = _get(base_url + "/mcp.js")
    assert status == 200
    assert "javascript" in ctype, f"GET /mcp.js отдал {ctype!r}"
    assert b"PromeMcp" in body


def test_ui_and_js_served(promeserve_url):
    _assert_ui(promeserve_url)


def test_ui_from_relocated_install(tmp_path):
    """Бинарь + ассеты в layout установки, запуск из пустого каталога."""
    src_bin = find_promeserve_bin()
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "lib").mkdir()
    web = prefix / "share" / "promeserve" / "web"
    web.mkdir(parents=True)
    bin_copy = prefix / "bin" / src_bin.name
    shutil.copy2(src_bin, bin_copy)
    # Разделяемые библиотеки для установленного бинаря (RUNPATH $ORIGIN/../lib).
    # Бинарь из build-дерева находит их по абсолютному build-RPATH и без копии.
    for d in (src_bin.parent / ".." / "lib", src_bin.parent / "..", src_bin.parent):
        for lib in list(d.glob("libc10*")) + list(d.glob("c10*.dll")):
            if lib.is_file():
                shutil.copy2(lib, (prefix / "bin" if lib.suffix == ".dll" else prefix / "lib") / lib.name)
    for name in ("index.html", "mcp.js"):
        shutil.copy2(WEB_SRC / name, web / name)
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    home = tmp_path / "home"
    home.mkdir()

    port = _free_port()
    env = dict(os.environ, HOME=str(home), USERPROFILE=str(home))
    env.pop("PROMESERVE_WEB_DIR", None)
    log = open(tmp_path / "server.log", "w")
    proc = subprocess.Popen([str(bin_copy), "--port", str(port), "--device", "cpu"],
                            cwd=str(cwd), env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 30.0
        while True:
            try:
                if _get(base + "/api/version", timeout=1.5)[0] == 200:
                    break
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            if proc.poll() is not None or time.monotonic() > deadline:
                log.flush()
                pytest.fail("перемещённый promeserve не поднялся:\n" +
                            (tmp_path / "server.log").read_text(errors="replace")[-2000:])
            time.sleep(0.3)
        _assert_ui(base)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
