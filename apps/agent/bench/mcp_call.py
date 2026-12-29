#!/usr/bin/env python3
"""Вызов одного инструмента тестового пользователя по протоколу MCP.

  python bench/mcp_call.py bench_status '{"run": "l1-pc-1", "wait_s": 50}'
  python bench/mcp_call.py --list

Запускает bench/user_mcp.py, проходит рукопожатие и делает tools/call — тем же путём,
каким сервер вызывает любой клиент MCP.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    if len(sys.argv) < 2:
        print(__doc__)
        return 64
    srv = subprocess.Popen([sys.executable, os.path.join(HERE, "user_mcp.py")], cwd=HERE,
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8")

    def rpc(method, params=None, mid=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if mid is not None:
            msg["id"] = mid
        srv.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        srv.stdin.flush()
        return json.loads(srv.stdout.readline()) if mid is not None else None

    try:
        rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "mcp_call", "version": "0.1"}}, 1)
        rpc("notifications/initialized")
        if sys.argv[1] == "--list":
            for t in rpc("tools/list", {}, 2)["result"]["tools"]:
                print("%-16s %s" % (t["name"], t["description"][:110]))
            return 0
        args = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
        out = rpc("tools/call", {"name": sys.argv[1], "arguments": args}, 2)
        if "error" in out:
            print("ошибка протокола: %s" % out["error"]["message"])
            return 2
        print(out["result"]["content"][0]["text"])
        return 1 if out["result"].get("isError") else 0
    finally:
        srv.stdin.close()
        srv.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(main())
