#!/usr/bin/env python3
"""Тесты сервера окна (promecode --serve / --window) на подставном сервере моделей.

  python tests/web_api.py <путь к promecode>

Каждый тест поднимает свой сервер моделей и свой promecode в пустой временной папке,
подписывается на поток событий так же, как страница, и шлёт те же запросы.
Проверяются: защита (ключ, Host, Origin), поток событий и его повтор для новой страницы,
запрос разрешения, очередь, прерывание, откат, сессии, смена режима и модели,
запуск окна и выход вместе с ним.
"""
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import urllib.parse
import threading
import time

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = None
KEY = "testkey-0123456789abcdef"
WIN = os.name == "nt"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Events:
    """Подписка на /api/events: читает поток в отдельной нити и хранит разобранные события."""

    def __init__(self, port, key=KEY):
        self.items = []
        self.cv = threading.Condition()
        self.closed = False
        # Свой сокет, а не http.client: закрыть подключение нужно так же резко, как это делает закрытая страница.
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        self.sock.sendall(("GET /api/events HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nAccept: text/event-stream\r\n"
                           "Authorization: Bearer %s\r\n\r\n" % (port, key)).encode("ascii"))
        self.fp = self.sock.makefile("rb")
        status = self.fp.readline().decode("ascii", "replace")
        assert " 200 " in status, "поток событий: " + status.strip()
        while self.fp.readline() not in (b"\r\n", b"\n", b""):
            pass
        self.sock.settimeout(None)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            while True:
                line = self.fp.readline()
                if not line:
                    break
                line = line.decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith("data: "):
                    ev = json.loads(line[6:])
                    with self.cv:
                        self.items.append(ev)
                        self.cv.notify_all()
        except Exception:
            pass
        with self.cv:
            self.closed = True
            self.cv.notify_all()

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass

    def wait(self, pred, timeout=15, what="событие"):
        """Ждёт первое событие, для которого pred истинно; возвращает его."""
        end = time.time() + timeout
        seen = 0
        with self.cv:
            while True:
                while seen < len(self.items):
                    ev = self.items[seen]
                    seen += 1
                    if pred(ev):
                        return ev
                left = end - time.time()
                if left <= 0 or self.closed:
                    raise AssertionError("не дождался: %s; последние события: %s" %
                                         (what, [e.get("type") for e in self.items[-12:]]))
                self.cv.wait(left)

    def wait_type(self, t, timeout=15, after=0):
        end = time.time() + timeout
        with self.cv:
            while True:
                for i in range(after, len(self.items)):
                    if self.items[i].get("type") == t:
                        return self.items[i]
                left = end - time.time()
                if left <= 0 or self.closed:
                    raise AssertionError("не дождался события %s; последние: %s" % (t, [e.get("type") for e in self.items[-12:]]))
                self.cv.wait(left)

    def mark(self):
        with self.cv:
            return len(self.items)

    def meta(self):
        with self.cv:
            for ev in reversed(self.items):
                if ev.get("type") == "meta":
                    return ev
        return {}

    def wait_meta(self, pred, timeout=15, what="состояние"):
        end = time.time() + timeout
        with self.cv:
            while True:
                for ev in reversed(self.items):
                    if ev.get("type") == "meta":
                        if pred(ev):
                            return ev
                        break
                left = end - time.time()
                if left <= 0 or self.closed:
                    raise AssertionError("не дождался: %s; сейчас: %s" % (what, {k: self.meta().get(k) for k in ("busy", "queue", "permission", "mode", "model")}))
                self.cv.wait(left)

    def types(self, start=0):
        with self.cv:
            return [e.get("type") for e in self.items[start:] if e.get("type") != "meta"]


class Stack:
    def __init__(self, responses, extra_cfg=None, args=(), env_extra=None, key=KEY):
        self.dir = tempfile.mkdtemp(prefix="pa_web_")
        self.proj = os.path.join(self.dir, "proj")
        self.home = os.path.join(self.dir, "home")
        os.makedirs(self.proj)
        os.makedirs(self.home)
        self.llm_log = os.path.join(self.dir, "requests.jsonl")
        scen = os.path.join(self.dir, "scenario.json")
        with open(scen, "w", encoding="utf-8") as f:
            json.dump({"responses": responses}, f, ensure_ascii=False)
        self.llm = subprocess.Popen([sys.executable, os.path.join(HERE, "mock_llm.py"), "--scenario", scen, "--log", self.llm_log],
                                    stdout=subprocess.PIPE, text=True)
        llm_port = int(self.llm.stdout.readline().strip())
        cfg = {"model": "mock/mock-model", "providers": {"mock": {"type": "openai", "base_url": "http://127.0.0.1:%d/v1" % llm_port}}}
        cfg.update(extra_cfg or {})
        with open(os.path.join(self.home, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False)
        self.key = key
        self.args = list(args)
        self.env_extra = env_extra or {}
        self.proc = None
        self.port = None
        self.out_path = os.path.join(self.dir, "server.out")

    def write(self, rel, text):
        with open(os.path.join(self.proj, rel), "w", encoding="utf-8", newline="") as f:
            f.write(text)

    def read(self, rel):
        with open(os.path.join(self.proj, rel), encoding="utf-8", newline="") as f:
            return f.read()

    def start(self, port=None, serve_flag="--serve"):
        env = dict(os.environ)
        env["PROMECODE_HOME"] = self.home
        env.pop("PROMECODE_WEB_DIR", None)
        if self.key:
            env["PROMECODE_KEY"] = self.key
        else:
            env.pop("PROMECODE_KEY", None)
        env.update(self.env_extra)
        self.port = port or free_port()
        self.out = open(self.out_path, "wb")
        self.proc = subprocess.Popen([BIN, serve_flag, "--port", str(self.port), "--cwd", self.proj] + self.args,
                                     stdout=self.out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        end = time.time() + 10
        while time.time() < end:
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.3).close()
                return self
            except OSError:
                if self.proc.poll() is not None:
                    break
                time.sleep(0.03)
        raise AssertionError("сервер не поднялся: " + self.output())

    def output(self):
        try:
            self.out.flush()
        except Exception:
            pass
        with open(self.out_path, "rb") as f:
            return f.read().decode("utf-8", "replace")

    def req(self, method, path, body=None, headers=None, auth=True, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {}
        if auth:
            h["Authorization"] = "Bearer " + self.key
        data = raw
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        text = r.read().decode("utf-8", "replace")
        hdrs = {k.lower(): v for k, v in r.getheaders()}
        c.close()
        try:
            j = json.loads(text)
        except Exception:
            j = None
        return r.status, hdrs, text, j

    def post(self, path, body=None, expect=200):
        st, _, text, j = self.req("POST", path, body or {})
        assert st == expect, "%s → %d (ждал %d): %s" % (path, st, expect, text[:200])
        return j

    def events(self):
        return Events(self.port, self.key)

    def llm_requests(self):
        if not os.path.exists(self.llm_log):
            return []
        with open(self.llm_log, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    def stop(self):
        for p in (self.proc, self.llm):
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(5)
                except Exception:
                    p.kill()
        try:
            self.out.close()
        except Exception:
            pass
        shutil.rmtree(self.dir, ignore_errors=True)


STATS = 'def mean(values):\n    total = 0\n    for v in values:\n        total += v\n    return total / (len(values) - 1)\n'
EDIT = {"name": "edit_file", "arguments": {"path": "stats.py", "old_string": "(len(values) - 1)", "new_string": "len(values)"}}


def call(name, **args):
    return {"name": name, "arguments": args}


# ---------------------------------------------------------------- тесты

def test_security():
    s = Stack([{"text": "ок"}])
    try:
        s.start()
        st, h, text, _ = s.req("GET", "/", auth=False)
        assert st == 401 and "ключ" in text, (st, text[:80])
        assert "content-security-policy" in h and "script-src 'self'" in h["content-security-policy"]
        st, _, _, _ = s.req("GET", "/?t=wrong", auth=False)
        assert st == 403, st
        st, h, _, _ = s.req("GET", "/?t=" + KEY, auth=False)
        assert st == 302 and h["location"] == "/", (st, h)
        cookie = h["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and KEY in cookie, cookie
        name = cookie.split("=")[0]
        st, h, text, _ = s.req("GET", "/", auth=False, headers={"Cookie": cookie.split(";")[0]})
        assert st == 200 and "<title>promecode</title>" in text, st
        assert "unsafe-inline" not in h["content-security-policy"] and h["x-content-type-options"] == "nosniff"
        assert name.endswith(str(s.port)), "имя cookie должно зависеть от порта: " + name
        # чужой сайт в том же браузере: подмена имени сервера и запрос с другой страницы
        st, _, _, _ = s.req("GET", "/api/changes", headers={"Host": "evil.example"})
        assert st == 403, st
        st, _, _, _ = s.req("GET", "/api/changes", headers={"Host": "evil.example:%d" % s.port})
        assert st == 403, st
        st, _, _, j = s.req("POST", "/api/mode", {"mode": "yolo"}, headers={"Origin": "http://evil.example"})
        assert st == 403 and j["ok"] is False, (st, j)
        st, _, _, j = s.req("POST", "/api/mode", {"mode": "yolo"}, headers={"Origin": "http://127.0.0.1:%d" % s.port})
        assert st == 200, st
        for path in ("/api/changes", "/api/events", "/api/models"):
            st, _, _, _ = s.req("GET", path, auth=False)
            assert st == 401, (path, st)
        st, _, _, _ = s.req("POST", "/api/prompt", {"text": "x"}, auth=False)
        assert st == 401, st
        st, _, _, _ = s.req("GET", "/api/changes", auth=False, headers={"Authorization": "Bearer " + KEY[:-1] + "x"})
        assert st == 401, st
        # файлы интерфейса — только свои имена
        for path in ("/app.js", "/app.css", "/icon.svg"):
            st, h, text, _ = s.req("GET", path, auth=False)
            assert st == 200 and len(text) > 100, (path, st)
        assert s.req("GET", "/app.js", auth=False)[1]["content-type"].startswith("text/javascript")
        for path in ("/..%2f..%2fsrc/main.cpp", "/%2e%2e/config.json", "/web/app.js", "/nope.js", "/APP.JS"):
            st, _, _, _ = s.req("GET", path, auth=False)
            assert st == 404, (path, st)
        st, _, _, _ = s.req("PUT", "/api/mode", {"mode": "ask"})
        assert st == 405, st
        st, _, _, _ = s.req("POST", "/api/nope", {})
        assert st == 404, st
        st, _, _, j = s.req("POST", "/api/mode", raw="{не json".encode("utf-8"), headers={"Content-Type": "application/json"})
        assert st == 400, st
        st, _, _, _ = s.req("POST", "/api/mode", {"mode": "root"})
        assert st == 400, st
        # слишком большие заголовок и тело
        c = socket.create_connection(("127.0.0.1", s.port))
        c.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nX-Big: " % s.port + b"a" * 70000)
        c.settimeout(5)
        assert b" 431 " in c.recv(200)
        c.close()
        c = socket.create_connection(("127.0.0.1", s.port))
        c.sendall(b"POST /api/prompt HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Length: 99999999\r\n\r\n" % s.port)
        c.settimeout(5)
        assert b" 413 " in c.recv(200)
        c.close()
        assert s.proc.poll() is None, "сервер упал: " + s.output()
    finally:
        s.stop()


def test_turn_permission_diff_replay():
    s = Stack([
        {"reasoning": "Смотрю файл.", "text": "Читаю файл.", "tool_calls": [call("read_file", path="stats.py")]},
        {"text": "Исправляю **делитель**.", "tool_calls": [EDIT]},
        {"tool_calls": [call("run_command", command="echo проверено")]},
        {"text": "Готово: делитель исправлен.", "usage": {"prompt_tokens": 900, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 450}}},
    ])
    try:
        s.write("stats.py", STATS)
        s.start()
        ev = s.events()
        ev.wait_type("ready")
        m = ev.meta()
        assert m["model"] == "mock/mock-model" and m["mode"] == "ask" and m["busy"] is False and m["project"] == "proj", m
        assert m["sessions"] == [] and m["changes"] == [] and m["can_undo"] is False and m["clients"] == 1, m
        r = s.post("/api/prompt", {"text": "Почини среднее"})
        assert r["queued"] is False
        p = ev.wait_type("permission")
        assert p["tool"] == "edit_file" and p["kind"] == "edit" and p["subject"] == "stats.py", p
        d = p["diff"]
        assert d["added"] == 1 and d["removed"] == 1, d
        lines = [l for h in d["hunks"] for l in h["lines"]]
        minus = [l for l in lines if l["o"] == "-"][0]
        plus = [l for l in lines if l["o"] == "+"][0]
        assert minus["a"] == 5 and "b" not in minus and plus["b"] == 5, (minus, plus)
        assert minus["h"] == ["    return total / ", "(len(values) - 1", ")"], minus
        assert plus["h"] == ["    return total / ", "len(values", ")"], plus
        assert s.read("stats.py") == STATS, "файл изменён до ответа на запрос разрешения"
        ev.wait_meta(lambda m: m["permission"] == p["id"] and m["busy"], what="ожидание решения")
        # пока агент ждёт решения, команды «только в покое» не проходят
        s.post("/api/undo", expect=409)
        s.post("/api/clear", expect=409)
        st, _, _, _ = s.req("GET", "/api/models")
        assert st == 409, st
        s.post("/api/permission", {"id": p["id"] + 7, "answer": "yes"}, expect=409)
        s.post("/api/permission", {"id": p["id"], "answer": "maybe"}, expect=400)
        s.post("/api/permission", {"id": p["id"], "answer": "yes"})
        done = ev.wait_type("permission_done")
        assert done["answer"] == "yes" and done["id"] == p["id"], done
        te = ev.wait(lambda e: e.get("type") == "tool_end" and e.get("tool") == "edit_file")
        assert te["is_error"] is False and te["diff"]["added"] == 1, te
        assert "len(values)\n" in s.read("stats.py") and "- 1" not in s.read("stats.py")
        p2 = ev.wait(lambda e: e.get("type") == "permission" and e.get("tool") == "run_command")
        assert p2["kind"] == "exec" and "echo" in p2["subject"] and "diff" not in p2, p2
        s.post("/api/permission", {"id": p2["id"], "answer": "always"})
        end = ev.wait_type("turn_end")
        assert end["reason"] == "done" and end["steps"] == 4, end
        assert end["prompt_tokens"] == 100 * 3 + 900 and end["completion_tokens"] == 20 * 3 + 30, end
        assert end["cached_tokens"] == 60 * 3 + 450 and end["ms"] > 0, end
        m = ev.wait_meta(lambda m: m["busy"] is False and m["sessions"], what="конец хода")
        assert m["changes"] == [{"path": "stats.py", "added": 1, "removed": 1, "created": False, "deleted": False}], m["changes"]
        assert m["can_undo"] is True and m["ctx_tokens"] == 930 and m["stats"]["requests"] == 4, m
        assert len(m["sessions"]) == 1 and m["sessions"][0]["current"] and m["sessions"][0]["title"] == "Почини среднее", m["sessions"]
        types = ev.types()
        order = ["user", "turn_start", "thinking_delta", "text_delta", "assistant_done", "tool_start", "tool_end", "permission",
                 "permission_done", "tool_start", "tool_end", "turn_end"]
        pos = 0
        for t in types:
            if pos < len(order) and t == order[pos]:
                pos += 1
        assert pos == len(order), "порядок событий: %s" % types
        out = ev.wait(lambda e: e.get("type") == "tool_end" and e.get("tool") == "run_command")
        assert "проверено" in out["content"] and out["is_error"] is False, out
        # вторая страница, открытая позже, получает ту же ленту целиком
        ev2 = s.events()
        ev2.wait_type("ready")
        join = lambda items, t: "".join(e["text"] for e in items if e.get("type") == t)
        with ev.cv:
            a = list(ev.items)
        with ev2.cv:
            b = list(ev2.items)
        assert b[0]["type"] == "reset" and b[1]["type"] == "meta", [e["type"] for e in b[:3]]
        assert join(a, "text_delta") == join(b, "text_delta") == "Читаю файл.Исправляю **делитель**.Готово: делитель исправлен."
        assert join(a, "thinking_delta") == join(b, "thinking_delta") == "Смотрю файл."
        strip = lambda items: [e["type"] for e in items if e["type"] not in ("meta", "reset", "ready", "text_delta", "thinking_delta", "usage", "step_start", "tool_pending")]
        assert strip(a) == strip(b), (strip(a), strip(b))
        assert len([e for e in b if e["type"] == "text_delta"]) == 3, "кусочки текста в повторе должны быть склеены по сообщениям"
        ev.wait_meta(lambda m: m["clients"] == 2, what="два подключения")
        ev2.close()
        ev.wait_meta(lambda m: m["clients"] == 1, what="одно подключение")
        # изменения за сессию и разрешение «всегда»
        st, _, _, j = s.req("GET", "/api/changes?path=stats.py")
        assert st == 200 and len(j["files"]) == 1 and j["files"][0]["path"] == "stats.py" and j["files"][0]["removed"] == 1, j
        st, _, _, j = s.req("GET", "/api/changes?path=nope.py")
        assert j["files"] == [], j
        ev.close()
    finally:
        s.stop()


def test_deny_with_feedback_and_cancel():
    s = Stack([
        {"tool_calls": [EDIT]},
        {"text": "Понял, не трогаю."},
        {"text": "очень длинный ответ " * 400, "chunk": 8, "delay_ms": 25},
        {"tool_calls": [call("write_file", path="new.txt", content="x")]},
    ])
    try:
        s.write("stats.py", STATS)
        s.start()
        ev = s.events()
        ev.wait_type("ready")
        s.post("/api/prompt", {"text": "правь"})
        p = ev.wait_type("permission")
        s.post("/api/permission", {"id": p["id"], "answer": "no", "feedback": "сначала покажи план"})
        d = ev.wait_type("permission_done")
        assert d["answer"] == "no" and d["feedback"] == "сначала покажи план", d
        assert ev.wait_type("turn_end")["reason"] == "done"
        assert s.read("stats.py") == STATS
        assert "tool_start" not in ev.types(), "отклонённый вызов не должен выглядеть выполненным: %s" % ev.types()
        # пояснение дошло до модели как результат вызова, и она ответила на него
        last = s.llm_requests()[-1]["body"]["messages"][-1]
        assert last["role"] == "tool" and "сначала покажи план" in last["content"], last
        # прерывание посреди ответа
        ev.wait_meta(lambda m: not m["busy"])
        mark = ev.mark()
        s.post("/api/prompt", {"text": "расскажи длинно"})
        ev.wait_type("text_delta", after=mark)
        t0 = time.time()
        s.post("/api/cancel")
        end = ev.wait_type("turn_end", after=mark)
        assert end["reason"] == "cancelled" and time.time() - t0 < 3, (end, time.time() - t0)
        ev.wait_meta(lambda m: not m["busy"])
        # прерывание во время запроса разрешения: отказ без пояснения, ход останавливается
        mark = ev.mark()
        s.post("/api/prompt", {"text": "создай файл"})
        p = ev.wait_type("permission", after=mark)
        s.post("/api/cancel")
        d = ev.wait_type("permission_done", after=mark)
        assert d["answer"] == "no" and d["id"] == p["id"], d
        end = ev.wait_type("turn_end", after=mark)
        assert end["reason"] in ("denied", "cancelled"), end
        assert not os.path.exists(os.path.join(s.proj, "new.txt"))
        ev.wait_meta(lambda m: not m["busy"] and m["permission"] == 0)
        ev.close()
    finally:
        s.stop()


def test_queue_mode_model():
    s = Stack([
        {"text": "первый " * 60, "chunk": 6, "delay_ms": 30},
        {"text": "второй ответ"},
        {"text": "третий ответ"},
    ], extra_cfg={"mode": "ask"})
    try:
        s.start()
        ev = s.events()
        ev.wait_type("ready")
        s.post("/api/prompt", {"text": "раз"})
        ev.wait_type("text_delta")
        assert s.post("/api/prompt", {"text": "два"})["queued"] is True
        assert s.post("/api/prompt", {"text": "лишний"})["queued"] is True
        assert s.post("/api/prompt", {"text": "три"})["queued"] is True
        ev.wait_meta(lambda m: m["queue"] == ["два", "лишний", "три"], what="очередь из трёх")
        s.post("/api/queue/remove", {"index": 1})
        ev.wait_meta(lambda m: m["queue"] == ["два", "три"], what="очередь из двух")
        s.post("/api/queue/remove", {"index": 5}, expect=409)
        s.post("/api/prompt", {"text": "   "}, expect=400)
        # режим меняется прямо во время хода
        s.post("/api/mode", {"mode": "plan"})
        ev.wait_meta(lambda m: m["mode"] == "plan")
        ev.wait_meta(lambda m: not m["busy"] and m["queue"] == [] and m["stats"]["turns"] == 3, timeout=30, what="три хода из очереди")
        users = [e["text"] for e in ev.items if e.get("type") == "user"]
        assert users == ["раз", "два", "три"], users
        assert [e["turn"] for e in ev.items if e.get("type") == "user"] == [1, 2, 3]
        st, _, _, j = s.req("GET", "/api/models")
        assert st == 200 and j["models"] == ["mock-model", "mock-small"] and j["current"] == "mock/mock-model", j
        s.post("/api/model", {"model": "mock-small"})
        ev.wait_meta(lambda m: m["model"] == "mock/mock-small")
        s.post("/api/model", {"model": "nope/x"}, expect=400)
        assert ev.meta()["model"] == "mock/mock-small"
        ev.close()
    finally:
        s.stop()


def test_undo_sessions_history():
    s = Stack([
        {"text": "Привет."},
        {"text": "Правлю.", "tool_calls": [EDIT, call("write_file", path="NOTES.md", content="заметка\n")]},
        {"text": "Сделано."},
        {"text": "Сделано ещё раз."},
        {"text": "Ответ в новой сессии."},
        {"text": "## Сводка\nработали над stats.py"},
    ], extra_cfg={"mode": "auto-edit", "control": {"gate_verify": False}})   # приёмка проверяется в e2e.py
    try:
        s.write("stats.py", STATS)
        s.start()
        ev = s.events()
        ev.wait_type("ready")
        s.post("/api/undo", expect=409)  # откатывать нечего
        s.post("/api/prompt", {"text": "привет"})
        ev.wait_meta(lambda m: not m["busy"] and m["stats"]["turns"] == 1)
        s.post("/api/prompt", {"text": "почини и запиши заметку"})
        m = ev.wait_meta(lambda m: not m["busy"] and m["stats"]["turns"] == 2)
        assert sorted(c["path"] for c in m["changes"]) == ["NOTES.md", "stats.py"], m["changes"]
        created = [c for c in m["changes"] if c["path"] == "NOTES.md"][0]
        assert created["created"] is True and created["added"] == 1, created
        assert os.path.exists(os.path.join(s.proj, "NOTES.md"))
        first_session = m["session"]
        # откат: файлы возвращаются, второй ход уходит из ленты, первый остаётся
        s.post("/api/undo")
        assert s.read("stats.py") == STATS and not os.path.exists(os.path.join(s.proj, "NOTES.md"))
        m = ev.wait_meta(lambda m: m["changes"] == [] and m["can_undo"] is False, what="после отката")
        ev2 = s.events()
        ev2.wait_type("ready")
        users = [e["text"] for e in ev2.items if e.get("type") == "user"]
        assert users == ["привет"], users
        assert not any(e.get("type") == "tool_start" for e in ev2.items), ev2.types()
        assert any(e.get("type") == "notice" and "возвращено файлов: 2" in e["text"] for e in ev2.items), ev2.types()
        ev2.close()
        # новая сессия и возврат в прежнюю: лента собирается из сохранённой истории
        s.post("/api/prompt", {"text": "почини ещё раз"})
        ev.wait_meta(lambda m: not m["busy"] and m["stats"]["turns"] == 3)
        s.post("/api/clear")
        m = ev.wait_meta(lambda m: m["session"] != first_session, what="новая сессия")
        assert [x["id"] for x in m["sessions"]] == [first_session] and m["sessions"][0]["current"] is False, m["sessions"]
        assert m["sessions"][0]["title"] == "привет" and m["stats"]["turns"] == 0
        mark = ev.mark()
        assert ev.types(mark) == [] or "user" not in ev.types(mark)
        s.post("/api/prompt", {"text": "вопрос в новой"})
        m = ev.wait_meta(lambda m: not m["busy"] and len(m["sessions"]) == 2, what="две сессии")
        second = m["session"]
        s.post("/api/resume", {"id": "../../etc/passwd"}, expect=409)
        s.post("/api/resume", {"id": "20200101-000000-0000"}, expect=409)
        mark = ev.mark()
        s.post("/api/resume", {"id": first_session})
        ev.wait_type("ready", after=mark)
        m = ev.wait_meta(lambda m: m["session"] == first_session)
        with ev.cv:
            tail = ev.items[mark:]
        users = [e["text"] for e in tail if e.get("type") == "user"]
        assert users == ["привет", "почини ещё раз"], users
        texts = "".join(e["text"] for e in tail if e.get("type") == "text_delta")
        assert texts == "Привет.Сделано ещё раз.", texts
        assert [x["id"] for x in m["sessions"] if x["current"]] == [first_session]
        assert sorted(x["id"] for x in m["sessions"]) == sorted([first_session, second])
        # сжатие истории
        mark = ev.mark()
        s.post("/api/compact", expect=202)
        n = ev.wait(lambda e: e.get("type") in ("notice", "error") and "сжат" in e.get("text", ""), timeout=20, what="итог сжатия")
        assert n["type"] == "notice" and "история сжата" in n["text"], n
        ev.wait_meta(lambda m: not m["busy"])
        ev.close()
    finally:
        s.stop()


def test_history_after_restart():
    """Сервер перезапущен с --resume: лента с вызовами инструментов восстанавливается с диска."""
    s = Stack([{"text": "Читаю.", "reasoning": "надо прочитать", "tool_calls": [call("read_file", path="stats.py")]}, {"text": "В файле **одна** функция."}])
    try:
        s.write("stats.py", STATS)
        s.start()
        ev = s.events()
        ev.wait_type("ready")
        s.post("/api/prompt", {"text": "что в файле?"})
        ev.wait_meta(lambda m: not m["busy"] and m["stats"]["turns"] == 1)
        ev.close()
        s.proc.terminate()
        s.proc.wait(5)
        s.args = ["--resume"]
        s.start()
        ev = s.events()
        ev.wait_type("ready")
        t = ev.types()
        assert t == ["reset", "user", "thinking_delta", "text_delta", "assistant_done", "tool_start", "tool_end", "text_delta",
                     "assistant_done", "turn_end", "ready"], t
        ts = [e for e in ev.items if e.get("type") == "tool_start"][0]
        te = [e for e in ev.items if e.get("type") == "tool_end"][0]
        assert ts["tool"] == "read_file" and ts["subject"] == "stats.py" and ts["id"] == te["id"], (ts, te)
        assert "def mean" in te["content"] and te["is_error"] is False
        assert [e for e in ev.items if e.get("type") == "turn_end"][0]["reason"] == "history"
        ev.close()
    finally:
        s.stop()


def test_random_key_and_banner():
    """Без заданного ключа он случайный, длинный и печатается только в ссылке для --serve."""
    s = Stack([{"text": "ок"}], key=None)
    try:
        s.key = ""
        s.start()
        out = ""
        for _ in range(100):
            out = s.output()
            if "?t=" in out:
                break
            time.sleep(0.05)
        line = [l for l in out.splitlines() if "?t=" in l][0]
        url = line.split()[-1]
        assert url.startswith("http://127.0.0.1:%d/?t=" % s.port), line
        key = url.split("?t=")[1]
        assert len(key) == 64 and all(c in "0123456789abcdef" for c in key), key
        st, _, _, _ = s.req("GET", "/api/changes", auth=False, headers={"Authorization": "Bearer " + key})
        assert st == 200, st
        st, _, _, _ = s.req("GET", "/api/changes", auth=False, headers={"Authorization": "Bearer " + KEY})
        assert st == 401, st
    finally:
        s.stop()


def make_browser_stub(d, seconds):
    """Подставной «браузер»: записывает свои аргументы и живёт заданное время, как открытое окно."""
    args_file = os.path.join(d, "browser_args.txt")
    if WIN:
        path = os.path.join(d, "browser.cmd")
        with open(path, "w", encoding="ascii") as f:
            f.write('@echo off\r\necho %%* > "%s"\r\nping -n %d 127.0.0.1 > nul\r\n' % (args_file, seconds + 1))
    else:
        path = os.path.join(d, "browser.sh")
        with open(path, "w", encoding="utf-8") as f:
            f.write('#!/bin/sh\necho "$@" > "%s"\nsleep %d\n' % (args_file, seconds))
        os.chmod(path, 0o755)
    return path, args_file


def test_window_lifecycle():
    """--window: браузер запускается отдельным окном (--app) со ссылкой с ключом; окно закрыто — программа вышла."""
    s = Stack([{"text": "ок"}])
    try:
        stub, args_file = make_browser_stub(s.dir, 6)
        s.env_extra = {"PROMECODE_BROWSER": stub}
        s.start(serve_flag="--window")
        end = time.time() + 5
        while time.time() < end and not os.path.exists(args_file):
            time.sleep(0.05)
        with open(args_file, encoding="utf-8", errors="replace") as f:
            args = f.read()
        assert "--app=http://127.0.0.1:%d/?t=%s" % (s.port, KEY) in args, args
        assert "--user-data-dir=" in args and "window" in args, args
        assert KEY not in s.output(), "в режиме окна ключ в консоль не печатается: " + s.output()
        assert s.proc.poll() is None
        t0 = time.time()
        rc = s.proc.wait(15)
        took = time.time() - t0
        assert rc == 0 and 3 < took < 12, (rc, took)
        assert "остановлен" in s.output(), s.output()
    finally:
        s.stop()


def test_window_closes_with_page():
    """Браузер сразу вышел (передал окно уже открытому): программа живёт, пока страница подключена, и выходит после её закрытия."""
    s = Stack([{"text": "ок"}])
    try:
        stub, _ = make_browser_stub(s.dir, 0)
        s.env_extra = {"PROMECODE_BROWSER": stub}
        s.start(serve_flag="--window")
        time.sleep(2.5)
        assert s.proc.poll() is None, "вышла, хотя страницу ещё никто не открывал: " + s.output()
        ev = s.events()
        ev.wait_type("ready")
        time.sleep(6.5)
        assert s.proc.poll() is None, "вышла при открытой странице: " + s.output()
        ev.close()
        t0 = time.time()
        rc = s.proc.wait(12)
        assert rc == 0 and time.time() - t0 > 3, (rc, time.time() - t0)
    finally:
        s.stop()


def test_irreversible_command_asks_in_yolo():
    # Цель безвредна: папки с таким именем нет, и тест отвечает «нет».
    s = Stack([
        {"tool_calls": [call("run_command", command="rm -rf ../pa_no_such_dir_zzz")]},
        {"text": "Не удаляю."},
    ])
    try:
        s.start()
        ev = s.events()
        ev.wait_type("ready")
        s.post("/api/mode", {"mode": "yolo"})
        ev.wait_meta(lambda m: m["mode"] == "yolo", what="режим yolo")
        s.post("/api/prompt", {"text": "почисти"})
        p = ev.wait_type("permission")
        assert p["tool"] == "run_command" and p["kind"] == "exec", p
        assert "за пределами проекта" in p.get("reason", ""), p
        assert p["always_label"] == "", p
        s.post("/api/permission", {"id": p["id"], "answer": "no", "feedback": "не трогай чужое"})
        done = ev.wait_type("permission_done")
        assert done["answer"] == "no", done
        end = ev.wait_type("turn_end")
        assert end["reason"] == "done", end
        tools = [e for e in ev.all() if e.get("type") == "tool_start"] if hasattr(ev, "all") else []
        assert tools == [], tools
    finally:
        s.stop()


def test_stop_during_permission():
    """Остановка программы, пока агент ждёт решения: отказ, файл не тронут, процесс выходит сам."""
    if WIN:
        return "пропущен на Windows: дочернему процессу здесь нельзя послать Ctrl+C, не задев свой"
    s = Stack([{"tool_calls": [EDIT]}])
    try:
        s.write("stats.py", STATS)
        s.start()
        ev = s.events()
        ev.wait_type("ready")
        s.post("/api/prompt", {"text": "правь"})
        ev.wait_type("permission")
        import signal
        s.proc.send_signal(signal.SIGINT)
        rc = s.proc.wait(8)
        assert rc == 0 and "остановлен" in s.output(), (rc, s.output())
        assert s.read("stats.py") == STATS
    finally:
        s.stop()


def test_files_and_view():
    s = Stack([{"text": "ок"}])
    try:
        os.makedirs(os.path.join(s.proj, "site", "css"))
        os.makedirs(os.path.join(s.proj, ".git"))
        os.makedirs(os.path.join(s.proj, "node_modules", "x"))
        s.write("site/index.html", "<!doctype html><link rel=stylesheet href=css/a.css><h1>Привет</h1>")
        s.write("site/css/a.css", "h1 { color: red; }")
        s.write("stats.py", STATS)
        s.write("Заметки.md", "# Заголовок\n")
        with open(os.path.join(s.proj, "data.db"), "wb") as f:
            f.write(b"SQLite\0\0\1\2")
        with open(os.path.join(s.proj, "blob.txt"), "wb") as f:
            f.write(b"text\0binary")
        with open(os.path.join(s.dir, "secret.txt"), "w") as f:
            f.write("секрет вне проекта")
        s.start()
        ev = s.events()
        key = ev.wait_meta(lambda m: m.get("view_key"), what="ключ просмотра")["view_key"]
        assert len(key) >= 32 and key != KEY, key
        ev.close()
        q = urllib.parse.quote

        # список: папки первыми, служебные папки скрыты, у файлов размер и вид
        st, _, _, j = s.req("GET", "/api/files")
        assert st == 200 and j["ok"], (st, j)
        names = [e["name"] for e in j["entries"]]
        assert names[0] == "site" and j["entries"][0]["dir"] is True, names
        assert ".git" not in names and "node_modules" not in names, names
        by = {e["name"]: e for e in j["entries"]}
        assert by["stats.py"]["kind"] == "text" and by["stats.py"]["size"] == len(STATS.encode()), by["stats.py"]
        assert by["data.db"]["kind"] == "binary" and by["Заметки.md"]["kind"] == "markdown", by
        st, _, _, j = s.req("GET", "/api/files?dir=site")
        assert st == 200 and [e["name"] for e in j["entries"]] == ["css", "index.html"], j
        assert j["entries"][1]["kind"] == "html"
        for bad in ("..", "site/../..", "/etc", "C:\\Windows", "C:/Windows", "нет-такой", "stats.py", "site/../../" + os.path.basename(s.dir)):
            st, _, _, j = s.req("GET", "/api/files?dir=" + q(bad))
            assert st == 404 and j["ok"] is False, (bad, st, j)
        st, _, _, _ = s.req("GET", "/api/files", auth=False)
        assert st == 401, st

        # чтение файла
        st, _, _, j = s.req("GET", "/api/file?path=stats.py")
        assert st == 200 and j["text"] == STATS and j["kind"] == "text" and j["truncated"] is False, j
        st, _, _, j = s.req("GET", "/api/file?path=" + q("Заметки.md"))
        assert st == 200 and j["text"].startswith("# Заголовок"), j
        st, _, _, j = s.req("GET", "/api/file?path=data.db")
        assert st == 200 and j["kind"] == "binary" and "text" not in j, j
        st, _, _, j = s.req("GET", "/api/file?path=blob.txt")
        assert st == 200 and j["kind"] == "binary" and "text" not in j, j
        s.write("big.txt", "строка\n" * 60000)
        st, _, _, j = s.req("GET", "/api/file?path=big.txt")
        assert st == 200 and j["truncated"] is True and 100000 < len(j["text"]) < 420000, (j["truncated"], len(j["text"]))
        for bad in ("../secret.txt", "site/../../secret.txt", os.path.join(s.dir, "secret.txt"), "site", "", "nope.txt"):
            st, _, text, j = s.req("GET", "/api/file?path=" + q(bad))
            assert st == 404 and "секрет" not in text, (bad, st, text[:80])
        st, _, _, _ = s.req("GET", "/api/file?path=stats.py", auth=False)
        assert st == 401, st
        st, _, _, _ = s.req("GET", "/api/file?path=stats.py", headers={"Host": "evil.example"})
        assert st == 403, st

        # просмотр: файл отдаётся по ключу просмотра в «песочнице», ключ окна не нужен и не подходит
        st, h, text, _ = s.req("GET", "/view/%s/site/index.html" % key, auth=False)
        assert st == 200 and "Привет" in text and h["content-type"].startswith("text/html"), (st, h)
        csp = h["content-security-policy"]
        assert csp.startswith("sandbox") and "allow-same-origin" not in csp and "allow-top-navigation" not in csp, csp
        assert h["x-content-type-options"] == "nosniff"
        st, h, text, _ = s.req("GET", "/view/%s/site/css/a.css" % key, auth=False)
        assert st == 200 and h["content-type"].startswith("text/css") and "color: red" in text, (st, h)
        st, _, text, _ = s.req("GET", "/view/%s/site/" % key, auth=False)
        assert st == 200 and "Привет" in text, st
        st, _, text, _ = s.req("GET", "/view/%s/" % key + q("Заметки.md"), auth=False)
        assert st == 200 and "Заголовок" in text, st
        for bad_key in (KEY, key[:-1] + ("0" if key[-1] != "0" else "1"), "", "x"):
            st, _, text, _ = s.req("GET", "/view/%s/site/index.html" % bad_key)
            assert st == 403 and "Привет" not in text, (bad_key, st)
        for bad in ("../secret.txt", "%2e%2e/secret.txt", "site/%2e%2e/%2e%2e/secret.txt", "..%2fsecret.txt", "..%5csecret.txt",
                    "nope.html", q(os.path.join(s.dir, "secret.txt"))):
            st, _, text, _ = s.req("GET", "/view/%s/%s" % (key, bad), auth=False)
            assert st == 404 and "секрет" not in text, (bad, st, text[:80])
        if os.name != "nt":
            os.symlink(os.path.join(s.dir, "secret.txt"), os.path.join(s.proj, "link.txt"))
            os.symlink(s.dir, os.path.join(s.proj, "outside"))
            for path in ("/view/%s/link.txt" % key, "/view/%s/outside/secret.txt" % key, "/api/file?path=link.txt", "/api/files?dir=outside"):
                st, _, text, _ = s.req("GET", path)
                assert st == 404 and "секрет" not in text, (path, st, text[:80])
        st, _, _, _ = s.req("POST", "/view/%s/site/index.html" % key, {})
        assert st == 405, st
        assert s.proc.poll() is None, "сервер упал: " + s.output()
    finally:
        s.stop()


def test_plan_and_subagents():
    plan1 = [{"text": "Найти точку входа", "status": "in_progress"}, {"text": "Написать ответ", "status": "pending"}]
    plan2 = [{"text": "Найти точку входа", "status": "completed"}, {"text": "Написать ответ", "status": "completed"}]
    s = Stack([
        {"tool_calls": [call("update_plan", items=plan1)]},
        {"tool_calls": [call("task", description="Найти точку входа", prompt="Найди файл с main.", kind="explore")]},
        {"tool_calls": [call("read_file", path="stats.py")]},          # субагент
        {"text": "Точка входа — stats.py."},                           # отчёт субагента
        {"tool_calls": [call("update_plan", items=plan2)]},
        {"text": "Готово: точка входа в stats.py."},
    ], extra_cfg={"control": {"gate_verify": False}})
    try:
        s.write("stats.py", STATS)
        s.start()
        ev = s.events()
        ev.wait_type("ready")
        s.post("/api/prompt", {"text": "Где точка входа?"})
        ev.wait_type("turn_end", timeout=30)
        m = ev.wait_meta(lambda m: not m.get("busy") and m.get("plan"), what="список задач")
        assert [p["status"] for p in m["plan"]] == ["completed", "completed"], m["plan"]
        assert [p["text"] for p in m["plan"]] == ["Найти точку входа", "Написать ответ"], m["plan"]
        items = ev.items
        sub = [e for e in items if e.get("type") == "agent"]
        kinds = [e["kind"] for e in sub]
        assert kinds == ["tool_start", "tool_end", "end"], kinds
        assert sub[0]["tool"] == "read_file" and "stats.py" in sub[0]["subject"], sub[0]
        assert sub[2]["reason"] == "done", sub[2]
        task_start = [e for e in items if e.get("type") == "tool_start" and e["tool"] == "task"]
        assert len(task_start) == 1 and sub[0]["agent"] == task_start[0]["id"], (task_start, sub[0])
        # текст и чтение субагента в ленту основного агента не попадают
        main_tools = [e["tool"] for e in items if e.get("type") == "tool_start"]
        assert main_tools == ["update_plan", "task", "update_plan"], main_tools
        text = "".join(e["text"] for e in items if e.get("type") == "text_delta")
        assert text == "Готово: точка входа в stats.py.", text
        # вторая страница получает то же: события субагента и список задач
        ev2 = s.events()
        ev2.wait_type("ready")
        assert [e["kind"] for e in ev2.items if e.get("type") == "agent"] == kinds
        assert [p["status"] for p in ev2.meta()["plan"]] == ["completed", "completed"]
        ev.close()
        ev2.close()
    finally:
        s.stop()


TESTS = [
    ("защита: ключ, Host, Origin, имена файлов, размеры", test_security),
    ("ход: поток событий, запрос разрешения с диффом, повтор ленты для второй страницы", test_turn_permission_diff_replay),
    ("отказ с пояснением и прерывание — в ответе и в запросе разрешения", test_deny_with_feedback_and_cancel),
    ("очередь запросов, смена режима на ходу, список и смена модели", test_queue_mode_model),
    ("откат, новая сессия, возврат в прежнюю, сжатие", test_undo_sessions_history),
    ("лента из сохранённой истории после перезапуска", test_history_after_restart),
    ("случайный ключ и ссылка при запуске", test_random_key_and_banner),
    ("окно: запуск браузера и выход вместе с окном", test_window_lifecycle),
    ("окно: выход после закрытия страницы", test_window_closes_with_page),
    ("остановка во время запроса разрешения", test_stop_during_permission),
    ("необратимая команда: вопрос и в режиме без вопросов, «всегда» не предлагается", test_irreversible_command_asks_in_yolo),
    ("файлы проекта и просмотр: список, чтение, выход за проект, ключ просмотра, песочница", test_files_and_view),
    ("список задач и субагенты в потоке событий", test_plan_and_subagents),
]


def main():
    global BIN
    if len(sys.argv) < 2:
        print(__doc__)
        return 64
    BIN = os.path.abspath(sys.argv[1])
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    failed = 0
    for name, fn in TESTS:
        if only and only not in fn.__name__:
            continue
        t0 = time.time()
        try:
            note = fn()
            print("  ok    %s%s  (%.1f с)" % (name, " — " + note if note else "", time.time() - t0))
        except AssertionError as e:
            failed += 1
            print("  FAIL  %s\n        %s" % (name, str(e)[:1200]))
        except Exception as e:
            failed += 1
            print("  FAIL  %s\n        %s: %s" % (name, type(e).__name__, str(e)[:1200]))
    print("\n%d из %d" % (len(TESTS) - failed, len(TESTS)) if not only else "")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
