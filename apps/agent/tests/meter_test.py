#!/usr/bin/env python3
"""Тесты счётчика bench/meter.py на подставном сервере моделей.

  python tests/meter_test.py [путь к promecode]

С путём к программе добавляется сквозная проверка: promecode ходит в модель через счётчик.
"""
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
METER = os.path.join(HERE, "..", "bench", "meter.py")
REAL_KEY = "real-key-must-stay-in-meter"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_port(port, proc, what):
    for _ in range(100):
        if proc.poll() is not None:
            raise RuntimeError(what + " не запустился")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(what + " не слушает порт")


class Stack:
    """Подставная модель и счётчик перед ней."""

    def __init__(self, responses, budget=None, upstream=None):
        self.tmp = tempfile.mkdtemp(prefix="meter_")
        self.llm_log = os.path.join(self.tmp, "llm.jsonl")
        self.log = os.path.join(self.tmp, "meter.jsonl")
        scen = os.path.join(self.tmp, "scenario.json")
        with open(scen, "w", encoding="utf-8") as f:
            json.dump({"responses": responses}, f, ensure_ascii=False)
        keyfile = os.path.join(self.tmp, "key")
        with open(keyfile, "w", encoding="utf-8") as f:
            f.write(REAL_KEY + "\n")
        self.llm_port, self.port = free_port(), free_port()
        up = {"base_url": "http://127.0.0.1:%d/v1" % self.llm_port, "key_file": keyfile,
              "prices": {"*": {"in": 1.0, "out": 2.0, "cache_read": 0.1}}}
        up.update(upstream or {})
        cfg = os.path.join(self.tmp, "upstreams.json")
        with open(cfg, "w", encoding="utf-8") as f:
            json.dump({"mock": up}, f)
        self.llm = subprocess.Popen([sys.executable, os.path.join(HERE, "mock_llm.py"), "--scenario", scen,
                                     "--log", self.llm_log, "--port", str(self.llm_port)],
                                    stdout=subprocess.DEVNULL)
        wait_port(self.llm_port, self.llm, "подставная модель")
        cmd = [sys.executable, METER, "serve", "--config", cfg, "--log", self.log, "--port", str(self.port)]
        if budget is not None:
            cmd += ["--budget", str(budget)]
        self.meter = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
        wait_port(self.port, self.meter, "счётчик")

    def base(self, run):
        return "http://127.0.0.1:%d/u/mock/%s/v1" % (self.port, run)

    def chat(self, run, body, key="dummy"):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        conn.request("POST", "/u/mock/%s/v1/chat/completions" % run, body=json.dumps(body).encode("utf-8"),
                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
        r = conn.getresponse()
        data = r.read().decode("utf-8")
        conn.close()
        return r.status, data

    def records(self, want=1):
        """Строки журнала. Счётчик пишет строку после того, как отдал ответ, поэтому её нужно дождаться."""
        rows = []
        for _ in range(100):
            if os.path.exists(self.log):
                with open(self.log, encoding="utf-8") as f:
                    rows = [json.loads(x) for x in f if x.strip()]
            if len(rows) >= want:
                break
            time.sleep(0.05)
        return rows

    def upstream_requests(self):
        if not os.path.exists(self.llm_log):
            return []
        with open(self.llm_log, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    def close(self):
        for p in (self.meter, self.llm):
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        shutil.rmtree(self.tmp, ignore_errors=True)


def sse_text(data):
    out = ""
    for line in data.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            for ch in json.loads(line[6:]).get("choices") or []:
                out += (ch.get("delta") or {}).get("content") or ""
    return out


def test_stream_is_counted_and_key_replaced():
    s = Stack([{"text": "Привет из модели"}], upstream={"force_model": "forced-model"})
    try:
        st, data = s.chat("run-a", {"model": "whatever", "stream": True, "messages": [{"role": "user", "content": "привет"}],
                                    "tools": [{"type": "function", "function": {"name": "t", "parameters": {}}}]}, key="client-key")
        assert st == 200, st
        assert sse_text(data) == "Привет из модели", data[:200]
        up = s.upstream_requests()
        assert len(up) == 1
        assert up[0]["headers"]["authorization"] == "Bearer " + REAL_KEY, "ключ обвязки не должен уходить наверх"
        assert up[0]["body"]["model"] == "forced-model"
        assert up[0]["body"]["stream_options"]["include_usage"] is True
        rec = s.records()
        assert len(rec) == 1, rec
        r = rec[0]
        assert (r["run"], r["upstream"], r["model"]) == ("run-a", "mock", "forced-model"), r
        assert (r["prompt_tokens"], r["cached_tokens"], r["completion_tokens"]) == (100, 60, 20), r
        assert r["messages"] == 1 and r["tools"] == 1 and r["finish"] == "stop" and r["status"] == 200, r
        assert abs(r["cost"] - (40 * 1.0 + 60 * 0.1 + 20 * 2.0) / 1e6) < 1e-12 and r["cost_source"] == "таблица", r
        assert REAL_KEY not in json.dumps(rec), "ключ не должен попадать в журнал"
    finally:
        s.close()


def test_tool_calls_and_server_cost():
    usage = {"prompt_tokens": 500, "completion_tokens": 30, "cost": 0.00123,
             "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 12}}
    s = Stack([{"tool_calls": [{"name": "read_file", "arguments": {"path": "a.txt"}},
                               {"name": "read_file", "arguments": {"path": "b.txt"}}], "usage": usage}])
    try:
        st, _ = s.chat("run-b", {"model": "m", "stream": True, "messages": []})
        assert st == 200
        r = s.records()[0]
        assert r["tool_calls"] == 2 and r["finish"] == "tool_calls", r
        assert r["reasoning_tokens"] == 12 and r["cost"] == 0.00123 and r["cost_source"] == "ответ", r
    finally:
        s.close()


def test_budget_stops_requests():
    s = Stack([{"text": "раз"}, {"text": "два"}], budget=0.00005)
    try:
        st, _ = s.chat("run-c", {"model": "m", "stream": True, "messages": []})
        assert st == 200
        st, data = s.chat("run-c", {"model": "m", "stream": True, "messages": []})
        assert st == 402 and "budget_exceeded" in data, (st, data)
        assert len(s.upstream_requests()) == 1, "после предела запрос в модель уходить не должен"
        assert [r["status"] for r in s.records(2)] == [200, 402]
    finally:
        s.close()


def test_upstream_error_passes_through():
    s = Stack([{"status": 429, "body": {"error": {"message": "слишком часто"}}}])
    try:
        st, data = s.chat("run-d", {"model": "m", "stream": True, "messages": []})
        assert st == 429 and "слишком часто" in data, (st, data)
        r = s.records()[0]
        assert r["status"] == 429 and "cost" not in r and "слишком часто" in r["error"], r
    finally:
        s.close()


def test_report_sums_by_run():
    s = Stack([{"text": "а"}, {"text": "б"}, {"text": "в"}])
    try:
        for run in ("x", "x", "y"):
            assert s.chat(run, {"model": "m", "stream": True, "messages": []})[0] == 200
        assert len(s.records(3)) == 3
        out = subprocess.run([sys.executable, METER, "report", "--log", s.log, "--json"], capture_output=True, check=True)
        rows = {r["run"]: r for r in json.loads(out.stdout.decode("utf-8"))}
        assert rows["x"]["requests"] == 2 and rows["x"]["prompt_tokens"] == 200 and rows["x"]["cached_tokens"] == 120, rows
        assert rows["y"]["requests"] == 1 and abs(rows["x"]["cost"] - 2 * rows["y"]["cost"]) < 1e-12, rows
    finally:
        s.close()


def test_promecode_through_meter(binary):
    # Запись и проверка запуском в одном ответе: иначе внутренняя приёмка вернёт работу и запросов станет три.
    s = Stack([{"tool_calls": [{"name": "write_file", "arguments": {"path": "hello.txt", "content": "привет\n"}},
                               {"name": "run_command", "arguments": {"command": "echo ok"}}]},
               {"text": "Файл создан."}])
    home = tempfile.mkdtemp(prefix="meter_home_")
    work = tempfile.mkdtemp(prefix="meter_work_")
    try:
        with open(os.path.join(home, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"model": "m/any-model", "mode": "yolo",
                       "providers": {"m": {"type": "openai", "base_url": s.base("promecode-e2e"),
                                            "api_key_env": "METER_TEST_KEY"}}}, f)
        env = dict(os.environ, PROMECODE_HOME=home, NO_COLOR="1", METER_TEST_KEY="dummy")
        p = subprocess.run([binary, "-p", "создай hello.txt"], cwd=work, env=env, capture_output=True, timeout=60)
        out = p.stdout.decode("utf-8", "replace")
        assert p.returncode == 0, (p.returncode, out[-400:], p.stderr.decode("utf-8", "replace")[-400:])
        assert os.path.exists(os.path.join(work, "hello.txt")), out[-400:]
        rec = s.records(2)
        assert [r["run"] for r in rec] == ["promecode-e2e"] * 2, rec
        assert rec[0]["tool_calls"] == 2 and rec[1]["finish"] == "stop" and rec[0]["tools"] >= 5, rec
        assert all(u["headers"]["authorization"] == "Bearer " + REAL_KEY for u in s.upstream_requests())
    finally:
        s.close()
        shutil.rmtree(home, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    binary = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None
    tests = [test_stream_is_counted_and_key_replaced, test_tool_calls_and_server_cost, test_budget_stops_requests,
             test_upstream_error_passes_through, test_report_sums_by_run]
    failed = 0
    for t in tests + ([lambda: test_promecode_through_meter(binary)] if binary else []):
        name = getattr(t, "__name__", "test_promecode_through_meter")
        if name == "<lambda>":
            name = "test_promecode_through_meter"
        t0 = time.time()
        try:
            t()
            print("  ok    %-44s %.1f с" % (name, time.time() - t0))
        except Exception as e:  # noqa: BLE001 — тест печатает причину и идёт дальше
            failed += 1
            print("  СБОЙ  %-44s %s: %s" % (name, type(e).__name__, str(e)[:600]))
    total = len(tests) + (1 if binary else 0)
    print("%d из %d" % (total - failed, total))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
