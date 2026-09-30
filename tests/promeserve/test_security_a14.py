"""
PromeServe SECURITY regression tests — audit card A14 (2026-09-30).

Каждый тест ПАДАЕТ на базовом коде (1fe1c4a) и ПРОХОДИТ после правок ветки
fix/A14. Проверяются доказанные дыры:

  R09  bash_safe command injection  (chaining / substitution)
  R09  bash_safe absolute-path read вне sandbox
  A14  git `--output=` произвольная запись вне sandbox
  A14  cross-origin исполнение (browser-to-localhost) + DNS-rebinding (Host)
  E24  JSON-парсер: невалидный токен в массиве -> hang воркера (DoS)
  A14  fetch_url SSRF к loopback/private

Только 127.0.0.1, временные каталоги, безвредные маркеры. Не читает реальные
секреты. Использует фикстуры из conftest.py (promeserve_url, session server).
"""
import json
import socket
import time
import http.client
import urllib.request
import urllib.error
from pathlib import Path
from urllib.parse import urlparse

import pytest


def _host_port(url):
    u = urlparse(url)
    return u.hostname, u.port


def _post_json(url, payload_dict, timeout=15, extra_headers=None):
    data = json.dumps(payload_dict).encode()
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def _post_raw(url, raw_bytes, timeout=15):
    req = urllib.request.Request(url, data=raw_bytes, method="POST",
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def _mcp_call(promeserve_url, name, arguments, timeout=15, extra_headers=None):
    return _post_json(promeserve_url + "/api/mcp/call",
                      {"name": name, "arguments": arguments},
                      timeout=timeout, extra_headers=extra_headers)


# ---------------------------------------------------------------------------
# R09 — bash_safe command injection
# ---------------------------------------------------------------------------
def test_bash_safe_command_chaining_blocked(promeserve_url, tmp_path):
    marker = tmp_path / "PWNED_MARKER_chain"
    if marker.exists():
        marker.unlink()
    cmd = f"ls ; touch {marker}"
    try:
        with _mcp_call(promeserve_url, "bash_safe", {"command": cmd}) as resp:
            body = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        pytest.skip(f"bash_safe unavailable: HTTP {e.code}")
    res = body.get("result", {})
    if isinstance(res, dict) and "not found" in str(res.get("error", "")).lower():
        pytest.skip("bash_safe tool not built")
    time.sleep(0.3)
    assert not marker.exists(), (
        f"command injection via ';' created {marker} — R09 not fixed: {body}")


def test_bash_safe_command_substitution_blocked(promeserve_url, tmp_path):
    marker = tmp_path / "PWNED_MARKER_subst"
    if marker.exists():
        marker.unlink()
    cmd = f"echo $(touch {marker})"
    with _mcp_call(promeserve_url, "bash_safe", {"command": cmd}) as resp:
        body = json.loads(resp.read())
    time.sleep(0.3)
    assert not marker.exists(), (
        f"command substitution created {marker} — R09 not fixed: {body}")


def test_bash_safe_absolute_read_blocked(promeserve_url, tmp_path):
    """Абсолютный путь ВНЕ sandbox читаться не должен (синтетический секрет)."""
    secret = tmp_path / "synthetic_secret.txt"
    secret.write_text("SYNTHETIC_SECRET_A14_e3f1c9\n")
    with _mcp_call(promeserve_url, "bash_safe", {"command": f"cat {secret}"}) as resp:
        body = json.loads(resp.read())
    blob = json.dumps(body)
    assert "SYNTHETIC_SECRET_A14" not in blob, (
        f"absolute-path read leaked file outside sandbox — R09 not fixed: {blob[:300]}")


@pytest.mark.parametrize("wrap", ['cat "{p}"', "cat '{p}'", 'grep -f "{p}" .'])
def test_bash_safe_quoted_absolute_read_blocked(promeserve_url, tmp_path, wrap):
    """Quote-bypass (R09, доп.): shell снимает кавычки -> абсолютный путь.
    Обход первой правки 90e3845; должно быть закрыто запретом кавычек."""
    secret = tmp_path / "synthetic_secret_q.txt"
    secret.write_text("SYNTHETIC_SECRET_A14_quote_7b2\n")
    cmd = wrap.format(p=str(secret))
    with _mcp_call(promeserve_url, "bash_safe", {"command": cmd}) as resp:
        body = json.loads(resp.read())
    blob = json.dumps(body)
    assert "SYNTHETIC_SECRET_A14_quote" not in blob, (
        f"quoted absolute-path read leaked file — quote bypass not fixed ({cmd}): {blob[:300]}")


@pytest.mark.parametrize("wrap", ["cat -f/{abs}", "grep --file=/{abs} ."])
def test_bash_safe_flag_attached_path_blocked(promeserve_url, tmp_path, wrap):
    """Путь, приклеенный к флагу (`-f/abs`, `--file=/abs`), тоже вне sandbox."""
    secret = tmp_path / "synthetic_secret_f.txt"
    secret.write_text("SYNTHETIC_SECRET_A14_flag_9c\n")
    abs_no_lead = str(secret).lstrip("/")
    cmd = wrap.format(abs=abs_no_lead)
    with _mcp_call(promeserve_url, "bash_safe", {"command": cmd}) as resp:
        body = json.loads(resp.read())
    blob = json.dumps(body)
    assert "SYNTHETIC_SECRET_A14_flag" not in blob, (
        f"flag-attached absolute path leaked file ({cmd}): {blob[:300]}")


# ---------------------------------------------------------------------------
# A14 — git argument injection (--output arbitrary write)
# ---------------------------------------------------------------------------
def test_git_output_arbitrary_write_blocked(promeserve_url, tmp_path):
    target = tmp_path / "GIT_WRITE_MARKER"
    if target.exists():
        target.unlink()
    cmd = f"log --output={target} --oneline"
    try:
        with _mcp_call(promeserve_url, "git", {"command": cmd}) as resp:
            body = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        pytest.skip(f"git tool unavailable: HTTP {e.code}")
    res = body.get("result", {})
    if isinstance(res, dict) and "not found" in str(res.get("error", "")).lower():
        pytest.skip("git tool not built")
    time.sleep(0.3)
    assert not target.exists(), (
        f"git --output wrote arbitrary file {target} — arg injection not fixed: {body}")


@pytest.mark.parametrize("wrap", ['log "--output={t}" --oneline', "log '--output={t}' --oneline"])
def test_git_quoted_output_write_blocked(promeserve_url, tmp_path, wrap):
    """Quote-bypass git: `git log "--output=/abs"` — shell снимает кавычки."""
    target = tmp_path / "GIT_Q_MARKER"
    if target.exists():
        target.unlink()
    cmd = wrap.format(t=str(target))
    try:
        with _mcp_call(promeserve_url, "git", {"command": cmd}) as resp:
            body = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        pytest.skip(f"git tool unavailable: HTTP {e.code}")
    res = body.get("result", {})
    if isinstance(res, dict) and "not found" in str(res.get("error", "")).lower():
        pytest.skip("git tool not built")
    time.sleep(0.3)
    assert not target.exists(), (
        f"quoted git --output wrote {target} — quote bypass not fixed ({cmd}): {body}")


# ---------------------------------------------------------------------------
# A14 — trust boundary: cross-origin execution + DNS rebinding
# ---------------------------------------------------------------------------
def test_cross_origin_execution_denied(promeserve_url):
    """Браузерная страница другого origin не должна исполнять tool через localhost."""
    try:
        _mcp_call(promeserve_url, "bash_safe", {"command": "echo cross"},
                  extra_headers={"Origin": "http://evil.example"})
    except urllib.error.HTTPError as e:
        assert e.code == 403, f"expected 403 for cross-origin, got {e.code}"
        return
    pytest.fail("cross-origin executing request was allowed (expected 403)")


def test_cross_origin_no_acao_star(promeserve_url):
    """На исполняющем маршруте не должно быть Access-Control-Allow-Origin: *."""
    host, port = _host_port(promeserve_url)
    conn = http.client.HTTPConnection(host, port, timeout=10)
    body = json.dumps({"name": "bash_safe", "arguments": {"command": "echo x"}})
    conn.request("POST", "/api/mcp/call", body,
                 {"Content-Type": "application/json"})
    r = conn.getresponse()
    acao = r.getheader("Access-Control-Allow-Origin")
    r.read(); conn.close()
    assert acao != "*", "executing route must not send ACAO:* (cross-site read of results)"


def test_dns_rebinding_host_denied(promeserve_url):
    """Host != loopback (DNS-rebinding) на исполняющем маршруте -> 403."""
    host, port = _host_port(promeserve_url)
    conn = http.client.HTTPConnection(host, port, timeout=10)
    body = json.dumps({"name": "bash_safe", "arguments": {"command": "echo x"}})
    conn.request("POST", "/api/mcp/call", body,
                 {"Content-Type": "application/json", "Host": "attacker.example"})
    r = conn.getresponse()
    status = r.status
    r.read(); conn.close()
    assert status == 403, f"non-loopback Host must be denied, got {status}"


def test_cli_local_execution_still_works(promeserve_url):
    """Регресс-гуард: обычный локальный CLI/curl (без Origin) продолжает работать."""
    try:
        with _mcp_call(promeserve_url, "bash_safe", {"command": "echo cli_ok"}) as resp:
            body = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        pytest.fail(f"local execution broke: HTTP {e.code}")
    blob = json.dumps(body)
    if "not found" in blob.lower() or "not in whitelist" in blob.lower():
        pytest.skip("bash_safe tool not built")
    assert "cli_ok" in blob, f"local bash_safe echo did not run: {blob[:300]}"


def test_chat_tools_mode_cross_origin_denied(promeserve_url):
    """A14-008: /api/chat с tools[] исполняет серверные builtins. Cross-origin
    (браузерная вкладка) не должен запускать инструментальный цикл. Отказ
    приходит РАНЬШЕ загрузки модели, поэтому тест не требует модели: на базе
    сервер идёт грузить модель ('model'/'load'), после правки — отказ ('denied').
    """
    payload = {
        "model": "definitely-not-real:0",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [],
        "stream": False,
    }
    try:
        with _post_json(promeserve_url + "/api/chat", payload,
                        extra_headers={"Origin": "http://evil.example"}, timeout=15) as resp:
            blob = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        # 403 тоже приемлемо, если сервер сможет так ответить на стриме
        assert e.code == 403
        return
    assert "denied" in blob.lower(), (
        f"cross-origin tools-mode chat was not denied before execution: {blob[:300]}")


# ---------------------------------------------------------------------------
# E24 — JSON parser: invalid token must not hang the worker
# ---------------------------------------------------------------------------
def test_json_array_invalid_token_no_hang(promeserve_url):
    """{"model":[@]} — массив с невалидным токеном. На базе воркер зацикливался
    (curl timeout). После правки — быстрый ответ, сервер жив."""
    t0 = time.monotonic()
    try:
        with _post_raw(promeserve_url + "/api/show", b'{"model":[@]}', timeout=8) as resp:
            resp.read()
    except urllib.error.HTTPError:
        pass  # 400/404/500 — любой быстрый ответ ок
    except socket.timeout:
        pytest.fail("JSON invalid-token in array hung the worker (>8s) — E24 not fixed")
    except urllib.error.URLError as e:
        if isinstance(e.reason, socket.timeout):
            pytest.fail("JSON invalid-token hung the worker (>8s) — E24 not fixed")
        raise
    elapsed = time.monotonic() - t0
    assert elapsed < 8, f"parser too slow ({elapsed:.1f}s) — E24 not fixed"
    # сервер должен остаться отзывчивым
    with urllib.request.urlopen(promeserve_url + "/api/version", timeout=5) as r:
        assert r.status == 200


# ---------------------------------------------------------------------------
# A14 — fetch_url SSRF to loopback (local fixture)
# ---------------------------------------------------------------------------
def test_fetch_url_ssrf_loopback_blocked(promeserve_url, tmp_path):
    import threading
    from http.server import HTTPServer, BaseHTTPRequestHandler

    marker = b"SSRF_FIXTURE_A14_marker"

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(marker)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    fixport = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{fixport}/x"
        try:
            with _mcp_call(promeserve_url, "fetch_url", {"url": url}, timeout=15) as resp:
                body = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            pytest.skip(f"fetch_url unavailable: HTTP {e.code}")
        blob = json.dumps(body)
        if "not found" in blob.lower():
            pytest.skip("fetch_url tool not built")
        assert b"SSRF_FIXTURE_A14".decode() not in blob, (
            f"fetch_url reached loopback fixture — SSRF not fixed: {blob[:300]}")
    finally:
        srv.shutdown()
        th.join(timeout=3)
