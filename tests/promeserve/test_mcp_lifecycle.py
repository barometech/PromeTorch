"""
Жизненный цикл MCP-серверов: медленный handshake и медленный инструмент не
задерживают остановку promeserve и не блокируют остальной API, дочерние
процессы не переживают сервер.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from conftest import HOST, find_promeserve_bin

pytestmark = pytest.mark.skipif(os.name == "nt", reason="SIGTERM: только POSIX")
FAKE = Path(__file__).with_name("fake_mcp.py")


def free_port():
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, home: Path, servers: dict):
        cfg = home / ".promeserve"
        cfg.mkdir()
        self.pidfile = home / "pids"
        spec = {name: {"command": sys.executable, "args": [str(FAKE), "--pidfile", str(self.pidfile), *args]}
                for name, args in servers.items()}
        (cfg / "mcp.json").write_text(json.dumps({"mcpServers": spec}))
        self.url = f"http://{HOST}:{free_port()}"
        env = dict(os.environ, HOME=str(home), PROMESERVE_TOOL_ROOT=str(home))
        self.log = open(home / "log", "w")
        self.proc = subprocess.Popen(
            [str(find_promeserve_bin()), "--port", self.url.rsplit(":", 1)[1], "--device", "cpu"],
            stdout=self.log, stderr=subprocess.STDOUT, env=env, cwd=str(home))
        self.wait(lambda: self.get("/api/version"))

    def get(self, path, body=None, timeout=10):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    @staticmethod
    def wait(cond, timeout=20):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                got = cond()
                if got:
                    return got
            except OSError:
                pass
            time.sleep(0.05)
        raise AssertionError("condition not reached")

    def pids(self):
        return [int(p) for p in self.pidfile.read_text().split()] if self.pidfile.exists() else []

    def status(self, name):
        return next((s for s in self.get("/api/mcp/servers")["servers"] if s["name"] == name), None)

    def terminate(self):
        """Seconds from SIGTERM to exit."""
        t0 = time.monotonic()
        self.proc.send_signal(signal.SIGTERM)
        self.proc.wait(timeout=20)
        return time.monotonic() - t0

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.log.close()


@pytest.fixture
def start(tmp_path):
    started = []

    def make(servers):
        started.append(Server(tmp_path, servers))
        return started[-1]

    yield make
    for s in started:
        s.close()


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_tools_are_registered_and_callable(start):
    s = start({"fake": ["--tools", "2"]})
    s.wait(lambda: (s.status("fake") or {}).get("available"))
    r = s.get("/api/mcp/call", {"name": "mcp__fake__sleep", "arguments": {"seconds": 0}})
    assert "slept" in json.dumps(r)
    old = s.pids()
    s.get("/api/mcp/reconnect", {"server": "fake"})
    s.wait(lambda: len(s.pids()) == 2 and s.status("fake")["available"])
    s.wait(lambda: not alive(old[0]))
    assert s.terminate() < 5
    assert not any(alive(p) for p in s.pids())


def test_sigterm_interrupts_slow_handshake(start):
    # started in alphabetical order: "unreached" waits for the handshake of "slow"
    s = start({"slow": ["--init-delay", "60"], "unreached": []})
    s.wait(s.pids)
    assert s.get("/api/mcp/servers", timeout=2) is not None   # not blocked by the handshake
    assert s.terminate() < 5
    assert len(s.pids()) == 1, "a server was spawned after shutdown"
    assert not any(alive(p) for p in s.pids())


def test_slow_tool_does_not_block_api_or_shutdown(start):
    s = start({"fake": []})
    s.wait(lambda: (s.status("fake") or {}).get("available"))

    def call():
        try:
            s.get("/api/mcp/call", {"name": "mcp__fake__sleep", "arguments": {"seconds": 25}}, timeout=30)
        except OSError:
            pass

    t = threading.Thread(target=call)
    t.start()
    time.sleep(0.5)
    t0 = time.monotonic()
    s.get("/api/mcp/servers", timeout=5)
    assert time.monotonic() - t0 < 2
    assert s.terminate() < 6
    t.join()
    assert not any(alive(p) for p in s.pids())
