#!/usr/bin/env python3
"""Счётчик токенов и денег: локальный посредник между обвязкой и сервером моделей.

Обе сравниваемые обвязки ходят в модель через него, поэтому расход считается одинаково
и не зависит от того, что обвязка сама о себе сообщает. Настоящий ключ знает только счётчик:
обвязке выдаётся адрес вида

    http://127.0.0.1:<порт>/u/<источник>/<метка прогона>/v1

и любой ключ-заглушка. Каждый запрос к модели — одна строка JSON в журнале: метка прогона,
модель, токены входа, из кэша, выхода, на размышление, стоимость, время, причина остановки.

  python bench/meter.py serve  --config <источники.json> --log <журнал.jsonl> [--port 8790] [--budget 5]
  python bench/meter.py report --log <журнал.jsonl> [--json]

Источники (файл с ключами и адресами лежит вне репозитория):
  {"openrouter": {"base_url": "https://openrouter.ai/api/v1",
                  "key_file": "C:/.../key",            # или key_env, или key_json: ["файл.json", "поле"]
                  "force_model": "deepseek/...",       # необязательно: подменить модель в запросе
                  "usage_include": true,               # просить у OpenRouter стоимость в ответе
                  "prices": {"*": {"in": 0.015, "out": 0.06, "cache_read": 0.0}},   # $ за миллион токенов
                  "proxy": "http://user:pass@host:port"}}                           # необязательно   # privacy-check: allow

--budget — предел расхода в долларах на весь журнал: после него счётчик отвечает 402 и в модель не ходит.
Только стандартная библиотека.
"""
import argparse
import base64
import http.client
import json
import os
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"cfg": {}, "log": None, "budget": None, "spent": 0.0, "lock": threading.Lock(), "keys": {}}
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "content-length", "content-encoding"}


def load_key(name, up):
    """Ключ источника читается один раз и нигде не печатается."""
    if name in STATE["keys"]:
        return STATE["keys"][name]
    key = ""
    if up.get("key_file"):
        with open(os.path.expanduser(up["key_file"]), encoding="utf-8") as f:
            key = f.read().strip()
    elif up.get("key_json"):
        path, field = up["key_json"]
        with open(os.path.expanduser(path), encoding="utf-8") as f:
            key = str(json.load(f)[field]).strip()
    elif up.get("key_env"):
        key = os.environ.get(up["key_env"], "").strip()
    STATE["keys"][name] = key
    return key


def price_for(up, model):
    prices = up.get("prices") or {}
    return prices.get(model) or prices.get("*")


def cost_of(up, model, usage):
    """Стоимость запроса: из ответа, если сервер её сообщил, иначе по таблице цен источника."""
    if isinstance(usage.get("cost"), (int, float)):
        return float(usage["cost"]), "ответ"
    p = price_for(up, model)
    if not p:
        return None, "нет цены"
    cached = usage.get("cached_tokens", 0)
    fresh = max(0, usage.get("prompt_tokens", 0) - cached)
    cost = (fresh * p.get("in", 0) + cached * p.get("cache_read", p.get("in", 0)) +
            usage.get("completion_tokens", 0) * p.get("out", 0)) / 1e6
    return cost, "таблица"


def flat_usage(u):
    """Счётчики из ответа OpenAI-совместимого сервера в одном плоском виде."""
    if not isinstance(u, dict):
        return {}
    pd = u.get("prompt_tokens_details") or {}
    cd = u.get("completion_tokens_details") or {}
    out = {"prompt_tokens": int(u.get("prompt_tokens") or 0),
           "completion_tokens": int(u.get("completion_tokens") or 0),
           "cached_tokens": int(pd.get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0),
           "reasoning_tokens": int(cd.get("reasoning_tokens") or 0)}
    if isinstance(u.get("cost"), (int, float)):
        out["cost"] = float(u["cost"])
    return out


def connect(up, url):
    u = urllib.parse.urlsplit(url)
    port = u.port or (443 if u.scheme == "https" else 80)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    timeout = float(up.get("timeout_s", 600))
    proxy = up.get("proxy")
    if proxy:
        p = urllib.parse.urlsplit(proxy)
        conn = cls(p.hostname, p.port or 8080, timeout=timeout)
        headers = {}
        if p.username:
            cred = "%s:%s" % (urllib.parse.unquote(p.username), urllib.parse.unquote(p.password or ""))
            headers["Proxy-Authorization"] = "Basic " + base64.b64encode(cred.encode()).decode()
        conn.set_tunnel(u.hostname, port, headers=headers)
    else:
        conn = cls(u.hostname, port, timeout=timeout)
    path = u.path + ("?" + u.query if u.query else "")
    return conn, path


def write_record(rec):
    with STATE["lock"]:
        if rec.get("cost"):
            STATE["spent"] += rec["cost"]
        if STATE["log"]:
            with open(STATE["log"], "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _route(self):
        """/u/<источник>/<метка>/[v1/]<остаток> → (имя, источник, метка, остаток)."""
        parts = self.path.split("?", 1)[0].split("/")
        if len(parts) < 5 or parts[1] != "u" or parts[2] not in STATE["cfg"]:
            return None
        rest = parts[4:]
        if rest and rest[0] == "v1":
            rest = rest[1:]
        query = "?" + self.path.split("?", 1)[1] if "?" in self.path else ""
        return parts[2], STATE["cfg"][parts[2]], urllib.parse.unquote(parts[3]), "/" + "/".join(rest) + query

    def do_GET(self):
        if self.path == "/health":
            with STATE["lock"]:
                return self._json(200, {"ok": True, "spent": round(STATE["spent"], 6), "budget": STATE["budget"]})
        r = self._route()
        if not r:
            return self._json(404, {"error": {"message": "meter: неизвестный путь"}})
        self._forward("GET", r, None)

    def do_POST(self):
        r = self._route()
        if not r:
            return self._json(404, {"error": {"message": "meter: неизвестный путь"}})
        n = int(self.headers.get("Content-Length") or 0)
        self._forward("POST", r, self.rfile.read(n) if n else b"")

    def _forward(self, method, route, raw):
        name, up, run, rest = route
        t0 = time.time()
        rec = {"ts": round(t0, 3), "upstream": name, "run": run, "path": rest.split("?")[0]}
        is_chat = method == "POST" and rec["path"].endswith("/chat/completions")
        body = None
        if is_chat:
            with STATE["lock"]:
                over = STATE["budget"] is not None and STATE["spent"] >= STATE["budget"]
            if over:
                rec.update({"status": 402, "error": "предел расхода"})
                write_record(rec)
                return self._json(402, {"error": {"message": "meter: предел расхода %.2f $ исчерпан" % STATE["budget"],
                                                  "type": "budget_exceeded"}})
            try:
                body = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._json(400, {"error": {"message": "meter: тело запроса не JSON"}})
            if up.get("force_model"):
                body["model"] = up["force_model"]
            if body.get("stream"):
                so = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
                so["include_usage"] = True
                body["stream_options"] = so
            if up.get("usage_include"):
                body["usage"] = {"include": True}
            for k, v in (up.get("extra_body") or {}).items():
                body.setdefault(k, v)
            body.update(up.get("force_body") or {})   # одинаковые настройки модели для всех обвязок
            msgs = body.get("messages") or []
            rec.update({"model": body.get("model"), "stream": bool(body.get("stream")), "messages": len(msgs),
                        "tools": len(body.get("tools") or []), "request_bytes": len(raw)})
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")

        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in HOP and k.lower() not in ("host", "authorization", "accept-encoding", "x-api-key")}
        key = load_key(name, up)
        if key:
            headers["Authorization"] = "Bearer " + key
        headers["Accept-Encoding"] = "identity"
        if raw is not None:
            headers["Content-Length"] = str(len(raw))
        try:
            conn, path = connect(up, up["base_url"].rstrip("/") + rest)
            conn.request(method, path, body=raw, headers=headers)
            resp = conn.getresponse()
        except Exception as e:  # сеть, прокси, таймаут — обвязка получает обычную ошибку шлюза
            rec.update({"status": 502, "error": "%s: %s" % (type(e).__name__, e), "ms": int((time.time() - t0) * 1000)})
            write_record(rec)
            return self._json(502, {"error": {"message": "meter: сервер моделей недоступен (%s)" % type(e).__name__}})

        rec["status"] = resp.status
        ctype = resp.getheader("Content-Type") or "application/json"
        usage, finish, calls, model_out, ttft = {}, None, set(), None, None
        try:
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            if "text/event-stream" in ctype:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(b"%x\r\n" % len(line) + line + b"\r\n")
                    self.wfile.flush()
                    s = line.strip()
                    if not s.startswith(b"data:") or s[5:].strip() == b"[DONE]":
                        continue
                    try:
                        j = json.loads(s[5:].decode("utf-8"))
                    except ValueError:
                        continue
                    if ttft is None and j.get("choices"):
                        ttft = int((time.time() - t0) * 1000)
                    model_out = j.get("model") or model_out
                    if j.get("usage"):
                        usage = flat_usage(j["usage"])
                    for ch in j.get("choices") or []:
                        finish = ch.get("finish_reason") or finish
                        for tc in (ch.get("delta") or {}).get("tool_calls") or []:
                            calls.add(tc.get("index", 0))
                self.wfile.write(b"0\r\n\r\n")
            else:
                data = resp.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                if is_chat:
                    try:
                        j = json.loads(data.decode("utf-8"))
                        usage = flat_usage(j.get("usage"))
                        model_out = j.get("model")
                        for i, ch in enumerate(j.get("choices") or []):
                            finish = ch.get("finish_reason") or finish
                            for k in range(len((ch.get("message") or {}).get("tool_calls") or [])):
                                calls.add((i, k))
                        if resp.status >= 400:
                            rec["error"] = json.dumps(j.get("error", j), ensure_ascii=False)[:300]
                    except ValueError:
                        rec["error"] = data[:200].decode("utf-8", "replace")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            rec["client_gone"] = True   # обвязка оборвала поток (прерывание хода) — счётчиков может не быть
        finally:
            conn.close()
        if is_chat:
            rec.update(usage)
            rec.update({"model_out": model_out, "finish": finish, "tool_calls": len(calls),
                        "ms": int((time.time() - t0) * 1000), "ttft_ms": ttft})
            if usage:
                rec["cost"], rec["cost_source"] = cost_of(up, body.get("model"), usage)
            write_record(rec)


def spent_in(log):
    total = 0.0
    if log and os.path.exists(log):
        with open(log, encoding="utf-8") as f:
            for line in f:
                try:
                    total += json.loads(line).get("cost") or 0.0
                except ValueError:
                    pass
    return total


def summarize(log):
    """Итог по каждой метке прогона."""
    runs = {}
    with open(log, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "model" not in r:
                continue
            s = runs.setdefault(r["run"], {"run": r["run"], "upstream": r["upstream"], "model": r.get("model"),
                                           "requests": 0, "errors": 0, "prompt_tokens": 0, "cached_tokens": 0,
                                           "completion_tokens": 0, "reasoning_tokens": 0, "tool_calls": 0,
                                           "cost": 0.0, "unpriced": 0, "model_ms": 0, "first_ts": r["ts"], "last_ts": r["ts"]})
            s["requests"] += 1
            s["errors"] += 1 if r.get("status", 0) >= 400 else 0
            for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "tool_calls"):
                s[k] += r.get(k) or 0
            if r.get("cost") is None and r.get("status", 0) < 400:
                s["unpriced"] += 1
            s["cost"] += r.get("cost") or 0.0
            s["model_ms"] += r.get("ms") or 0
            s["last_ts"] = max(s["last_ts"], r["ts"] + (r.get("ms") or 0) / 1000)
    return list(runs.values())


def cmd_report(a):
    rows = summarize(a.log)
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return
    print("%-34s %5s %10s %10s %9s %9s %9s" % ("прогон", "запр.", "вход", "из кэша", "выход", "размышл.", "$"))
    for s in rows:
        print("%-34s %5d %10d %10d %9d %9d %9.4f" % (s["run"][:34], s["requests"], s["prompt_tokens"], s["cached_tokens"],
                                                      s["completion_tokens"], s["reasoning_tokens"], s["cost"]))
    print("всего: %.4f $" % sum(s["cost"] for s in rows))


def cmd_serve(a):
    with open(a.config, encoding="utf-8") as f:
        STATE["cfg"] = json.load(f)
    STATE["log"] = a.log
    STATE["budget"] = a.budget
    STATE["spent"] = spent_in(a.log)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    print("meter: http://127.0.0.1:%d  источники: %s  израсходовано: %.4f $%s" % (
        srv.server_address[1], ", ".join(sorted(STATE["cfg"])), STATE["spent"],
        "  предел: %.2f $" % a.budget if a.budget is not None else ""), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser(description="Счётчик токенов и денег между обвязкой и сервером моделей")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--config", required=True)
    s.add_argument("--log", required=True)
    s.add_argument("--port", type=int, default=8790)
    s.add_argument("--budget", type=float)
    s.set_defaults(fn=cmd_serve)
    r = sub.add_parser("report")
    r.add_argument("--log", required=True)
    r.add_argument("--json", action="store_true")
    r.set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    main()
