"""
Минимальный фейковый MCP-сервер (JSON-RPC 2.0 over stdio, line-delimited) для
тестов жизненного цикла MCP в PromeServe (карточка аудита A15).

Параметры:
  --init-delay S   задержка перед ответом на `initialize` (медленный старт)
  --tools N        сколько инструментов отдать в tools/list (tool0..toolN-1 + sleep)
  --call-delay S   задержка ответа на tools/call (медленный инструмент)
  --die-after-init после ответа на tools/list закрыть stdout и выйти (EOF/crash)
  --pidfile PATH   дописать свой PID в файл (учёт порождённых процессов)

Инструмент `sleep` спит arguments.seconds (или --call-delay) и возвращает текст.
"""
import argparse
import json
import os
import sys
import time


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-delay", type=float, default=0.0)
    ap.add_argument("--tools", type=int, default=2)
    ap.add_argument("--call-delay", type=float, default=0.0)
    ap.add_argument("--die-after-init", action="store_true")
    ap.add_argument("--pidfile", default="")
    a = ap.parse_args()
    if a.pidfile:
        with open(a.pidfile, "a") as f:
            f.write(f"{os.getpid()}\n")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        mid = msg.get("id")
        method = msg.get("method", "")
        if mid is None:
            continue  # notification
        if method == "initialize":
            time.sleep(a.init_delay)
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": "2025-11-25", "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "0"}}})
        elif method == "tools/list":
            tools = [{"name": f"tool{i}", "description": f"fake tool {i}",
                      "inputSchema": {"type": "object"}} for i in range(a.tools)]
            tools.append({"name": "sleep", "description": "sleep N seconds",
                          "inputSchema": {"type": "object"}})
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": tools}})
            if a.die_after_init:
                sys.stdout.close()
                os._exit(0)
        elif method == "tools/call":
            p = msg.get("params", {})
            secs = float(p.get("arguments", {}).get("seconds", a.call_delay) or 0)
            time.sleep(secs)
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": f"slept {secs}"}]}})
        else:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "no method"}})


if __name__ == "__main__":
    main()
