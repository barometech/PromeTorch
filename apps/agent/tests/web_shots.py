#!/usr/bin/env python3
"""Снимки окна promecode: проходит демо-сценарий в настоящем браузере без окна и сохраняет PNG.

  python tests/web_shots.py <путь к promecode> <папка для снимков>

Поднимает подставной сервер моделей и promecode --serve во временной папке, запускает
Edge или Chromium в режиме без окна (на экране ничего не появляется) и управляет страницей
по отладочному протоколу браузера: ждёт нужное состояние, нажимает кнопки, снимает экран.
Запросы агенту и ответы на разрешения идут теми же вызовами, что шлёт страница.
Заодно это проверка, что страница проходит сценарий без ошибок в консоли: при любой ошибке
JavaScript код выхода ненулевой. Браузер берётся из PROMECODE_BROWSER или стандартных мест.
"""
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = os.name == "nt"
KEY = "shots-key-0123456789abcdef"
PY = "python" if WIN else "python3"

STATS = '''"""Простая статистика по списку чисел."""


def mean(values):
    """Среднее арифметическое."""
    total = 0
    for v in values:
        total += v
    return total / (len(values) - 1)


def spread(values):
    """Размах: разница между наибольшим и наименьшим."""
    return max(values) - min(values)
'''
TEST = '''from stats import mean, spread

got = mean([2, 4, 6])
assert got == 4, "mean([2, 4, 6]) = %s, ожидалось 4" % got
assert spread([3, 9, 5]) == 6
print("все проверки прошли")
'''
FINAL1 = '''Готово: тест проходит.

## Что было не так

В `mean` сумма делилась на `len(values) - 1` вместо `len(values)`, поэтому среднее выходило завышенным: для `[2, 4, 6]` получалось **6.0** вместо **4**.

## Что изменил

- `stats.py:9` — делитель исправлен на `len(values)`;
- остальной код не трогал, `spread` работает верно.

```python
def mean(values):
    """Среднее арифметическое."""
    total = 0
    for v in values:
        total += v
    return total / len(values)
```

| Проверка | До | После |
|---|---|---|
| `mean([2, 4, 6])` | 6.0 | 4.0 |
| `%s test_stats.py` | падает | проходит |

Пустой список по-прежнему даёт деление на ноль — скажите, если нужно обработать и его.''' % PY
MEDIAN = ('def median(values):\n    """Медиана: середина отсортированного списка."""\n    ordered = sorted(values)\n'
          '    mid = len(ordered) // 2\n    if len(ordered) % 2:\n        return ordered[mid]\n'
          '    return (ordered[mid - 1] + ordered[mid]) / 2\n\n\ndef spread(values):')


REPORT = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>stats-lib — отчёт</title>
<style>
  :root { color-scheme: light; }
  body { margin: 0; font: 15px/1.5 system-ui, "Segoe UI", sans-serif; background: #f6f4f0; color: #1d1b18; }
  main { max-width: 640px; margin: 0 auto; padding: 40px 28px; }
  h1 { font-size: 26px; margin: 0 0 4px; letter-spacing: -.01em; }
  p.lead { color: #6b655c; margin: 0 0 28px; }
  .cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 28px; }
  .card { background: #fff; border: 1px solid #e4dfd6; border-radius: 12px; padding: 14px 16px; }
  .card b { display: block; font-size: 24px; }
  .card span { color: #6b655c; font-size: 13px; }
  .row { display: grid; grid-template-columns: 90px 1fr 48px; align-items: center; gap: 12px; margin: 10px 0; }
  .row code { font: 13px ui-monospace, Consolas, monospace; }
  .track { height: 10px; border-radius: 5px; background: #e9e4da; overflow: hidden; }
  .track i { display: block; height: 100%; border-radius: 5px; background: #d5531c; }
  .row em { font-style: normal; color: #6b655c; text-align: right; font-size: 13px; }
  button { margin-top: 24px; padding: 9px 16px; border-radius: 9px; border: 1px solid #d5531c; background: #d5531c; color: #fff; font: inherit; cursor: pointer; }
  #out { margin-left: 12px; color: #1c8a57; }
</style>
</head>
<body>
<main>
  <h1>stats-lib</h1>
  <p class="lead">Отчёт о состоянии библиотеки: функции, проверки, покрытие.</p>
  <div class="cards">
    <div class="card"><b>3</b><span>функции</span></div>
    <div class="card"><b>4</b><span>проверки</span></div>
    <div class="card"><b>100%</b><span>проходят</span></div>
  </div>
  <div class="row"><code>mean</code><div class="track"><i style="width:100%"></i></div><em>1 тест</em></div>
  <div class="row"><code>median</code><div class="track"><i style="width:100%"></i></div><em>2 теста</em></div>
  <div class="row"><code>spread</code><div class="track"><i style="width:100%"></i></div><em>1 тест</em></div>
  <button id="go">Посчитать пример</button><span id="out"></span>
</main>
<script>
  document.getElementById('go').addEventListener('click', function () {
    var v = [4, 1, 3, 2].sort(function (a, b) { return a - b; });
    document.getElementById('out').textContent = 'median([4, 1, 3, 2]) = ' + (v[1] + v[2]) / 2;
  });
</script>
</body>
</html>
"""
PLAN = ["Разобрать функции и тесты", "Собрать страницу отчёта report.html", "Проверить тестами", "Дописать README"]


def plan(*statuses):
    return call("update_plan", items=[{"text": t, "status": st} for t, st in zip(PLAN, statuses)])


def usage(p, c, cached):
    return {"prompt_tokens": p, "completion_tokens": c, "prompt_tokens_details": {"cached_tokens": cached}}


def call(name, **args):
    return {"name": name, "arguments": args}


SCENARIO = [
    {"reasoning": "Тест падает на проверке среднего. Сначала посмотрю, что именно проверяет тест, потом саму функцию mean в stats.py. "
                  "Скорее всего ошибка в делителе или в накоплении суммы.",
     "text": "Посмотрю, что проверяет тест и как считается среднее.",
     "tool_calls": [call("read_file", path="test_stats.py"), call("read_file", path="stats.py")], "usage": usage(1180, 64, 0)},
    {"text": "Нашёл: в `mean` делитель `len(values) - 1`, а должен быть `len(values)`. Исправляю.",
     "tool_calls": [call("edit_file", path="stats.py", old_string="    return total / (len(values) - 1)", new_string="    return total / len(values)")],
     "usage": usage(1420, 58, 1180)},
    {"text": "Проверяю тестом.", "tool_calls": [call("run_command", command=PY + " test_stats.py")], "usage": usage(1530, 22, 1420)},
    {"text": FINAL1, "usage": usage(1590, 212, 1530)},
    {"reasoning": "Нужна медиана: отсортировать копию, для чётной длины взять среднее двух центральных. И тест на оба случая.",
     "text": "Добавлю `median` в `stats.py` и проверки в тест.",
     "tool_calls": [call("edit_file", path="stats.py", old_string="def spread(values):", new_string=MEDIAN)], "usage": usage(1890, 120, 1590)},
    {"tool_calls": [call("edit_file", path="test_stats.py", old_string="from stats import mean, spread", new_string="from stats import mean, median, spread"),
                    call("edit_file", path="test_stats.py", old_string="assert spread([3, 9, 5]) == 6",
                         new_string="assert spread([3, 9, 5]) == 6\nassert median([5, 1, 3]) == 3\nassert median([4, 1, 3, 2]) == 2.5"),
                    call("write_file", path="CHANGELOG.md", content="# Изменения\n\n- исправлено среднее: делитель `len(values)`\n- добавлена медиана\n")],
     "usage": usage(2100, 140, 1890)},
    {"tool_calls": [call("run_command", command=PY + " test_stats.py")], "usage": usage(2300, 18, 2100)},
    {"text": "Медиана добавлена и покрыта тестом: нечётная и чётная длина. Все проверки проходят, список изменений записан в `CHANGELOG.md`.",
     "usage": usage(2360, 40, 2300)},
    # третий ход: список задач, два субагента одновременно, страница-результат, возврат приёмки
    {"text": "Работа из нескольких частей — веду список задач и отдаю разбор кода двум помощникам.",
     "tool_calls": [plan("in_progress", "pending", "pending", "pending")], "usage": usage(2500, 70, 2360)},
    {"tool_calls": [call("task", description="Разобрать функции stats.py", prompt="Перечисли функции stats.py и что каждая считает.", kind="explore"),
                    call("task", description="Проверить покрытие тестами", prompt="Найди, какие функции покрыты проверками в test_stats.py.", kind="explore")],
     "usage": usage(2620, 90, 2500)},
    {"reasoning": "Читаю файл целиком, чтобы перечислить функции и их назначение. " * 3, "chunk": 6, "delay_ms": 45,
     "tool_calls": [call("read_file", path="stats.py")], "usage": usage(700, 30, 0)},
    {"reasoning": "Ищу проверки в тестах, чтобы сопоставить их с функциями библиотеки. " * 3, "chunk": 6, "delay_ms": 45,
     "tool_calls": [call("grep", pattern="assert", path="test_stats.py")], "usage": usage(700, 30, 0)},
    {"reasoning": "Собираю отчёт по прочитанному, коротко и по делу. " * 4, "chunk": 6, "delay_ms": 45,
     "text": "В stats.py три функции: mean, median, spread.", "usage": usage(1100, 40, 700)},
    {"reasoning": "Сопоставляю найденные проверки с функциями библиотеки. " * 4, "chunk": 6, "delay_ms": 45,
     "text": "Покрыты все три функции: mean — 1 проверка, median — 2, spread — 1.", "usage": usage(1100, 40, 700)},
    {"text": "Помощники вернули разбор. Собираю страницу отчёта.",
     "tool_calls": [plan("completed", "in_progress", "pending", "pending"), call("write_file", path="report.html", content=REPORT)],
     "usage": usage(2900, 620, 2620)},
    {"tool_calls": [plan("completed", "completed", "in_progress", "pending"), call("run_command", command=PY + " test_stats.py")],
     "usage": usage(3600, 40, 2900)},
    {"text": "Готово: отчёт лежит в `report.html`.", "usage": usage(3700, 20, 3600)},
    {"text": "Не всё закрыто: остался README.",
     "tool_calls": [call("edit_file", path="README.md", old_string="Маленькая библиотека статистики.",
                         new_string="Маленькая библиотека статистики. Отчёт о состоянии — в `report.html`."),
                    plan("completed", "completed", "completed", "completed"),
                    call("run_command", command=PY + " test_stats.py")],
     "usage": usage(3900, 110, 3700)},
    {"text": "Готово. Отчёт — в `report.html`, его можно открыть рядом с лентой; README дополнен, проверки проходят.",
     "usage": usage(4100, 40, 3900)},
]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def find_browser():
    over = os.environ.get("PROMECODE_BROWSER")
    if over:
        return over
    if WIN:
        for tail in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe", r"Chromium\Application\chrome.exe"):
            for base in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData"):
                p = os.path.join(os.environ.get(base, ""), tail)
                if os.path.isfile(p):
                    return p
        return None
    for n in ("microsoft-edge", "microsoft-edge-stable", "chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        p = shutil.which(n)
        if p:
            return p
    return None


LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # к своему же компьютеру — мимо системного прокси


class CDP:
    """Отладочный протокол браузера поверх своего маленького клиента WebSocket (в стандартной библиотеке его нет)."""

    def __init__(self, ws_url):
        u = urllib.parse.urlparse(ws_url)
        self.s = socket.create_connection((u.hostname, u.port), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(("GET %s HTTP/1.1\r\nHost: %s:%d\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        "Sec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n" % (u.path, u.hostname, u.port, key)).encode())
        self.buf = b""
        while b"\r\n\r\n" not in self.buf:
            d = self.s.recv(4096)
            if not d:
                raise RuntimeError("браузер закрыл отладочное подключение")
            self.buf += d
        head, self.buf = self.buf.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise RuntimeError("отладочное подключение отклонено: " + head.decode("latin-1")[:200])
        self.next_id = 0
        self.errors = []
        self.requests = []   # адреса запросов страницы; заполняется после Network.enable

    def _need(self, n):
        while len(self.buf) < n:
            d = self.s.recv(1 << 16)
            if not d:
                raise RuntimeError("браузер закрыл отладочное подключение")
            self.buf += d
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _send(self, opcode, payload):
        mask = os.urandom(4)
        n = len(payload)
        head = bytes([0x80 | opcode])
        if n < 126:
            head += bytes([0x80 | n])
        elif n < 65536:
            head += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            head += bytes([0x80 | 127]) + struct.pack(">Q", n)
        self.s.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def _recv(self):
        data = b""
        while True:
            b0, b1 = self._need(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._need(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._need(8))[0]
            payload = self._need(n)
            op = b0 & 0x0F
            if op == 9:
                self._send(10, payload)
                continue
            if op == 8:
                raise RuntimeError("браузер закрыл отладочное подключение")
            if op in (0, 1, 2):
                data += payload
                if b0 & 0x80:
                    return json.loads(data.decode("utf-8"))

    def call(self, method, **params):
        self.next_id += 1
        mid = self.next_id
        self._send(1, json.dumps({"id": mid, "method": method, "params": params}).encode("utf-8"))
        while True:
            m = self._recv()
            if m.get("id") == mid:
                if "error" in m:
                    raise RuntimeError("%s: %s" % (method, m["error"]))
                return m.get("result", {})
            if m.get("method") == "Runtime.exceptionThrown":
                d = m["params"]["exceptionDetails"]
                self.errors.append((d.get("exception") or {}).get("description") or d.get("text", "ошибка"))
            elif m.get("method") == "Runtime.consoleAPICalled" and m["params"].get("type") == "error":
                self.errors.append(" ".join(str(a.get("value", a.get("description", ""))) for a in m["params"].get("args", [])))
            elif m.get("method") == "Network.requestWillBeSent":
                self.requests.append(m["params"]["request"]["url"])
            elif m.get("method") == "Log.entryAdded" and m["params"]["entry"].get("level") == "error":
                self.errors.append(m["params"]["entry"].get("text", "") + " " + m["params"]["entry"].get("url", ""))

    def js(self, expr):
        r = self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError("ошибка в выражении: %s\n%s" % (expr[:120], r["exceptionDetails"].get("exception", {}).get("description", "")))
        return r.get("result", {}).get("value")

    def wait(self, expr, what, timeout=15):
        end = time.time() + timeout
        while time.time() < end:
            if self.js(expr):
                return
            time.sleep(0.05)
        raise RuntimeError("страница не дошла до состояния: " + what)

    def shot(self, path):
        self.js("new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")
        r = self.call("Page.captureScreenshot", format="png")
        with open(path, "wb") as f:
            f.write(base64.b64decode(r["data"]))


class Api:
    def __init__(self, port):
        self.port = port

    def post(self, path, body=None):
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), data=json.dumps(body or {}).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
        with LOCAL.open(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 64
    agent = os.path.abspath(sys.argv[1])
    out = os.path.abspath(sys.argv[2])
    browser = find_browser()
    if not browser:
        print("не найден Edge или Chromium; путь можно задать в PROMECODE_BROWSER")
        return 2
    os.makedirs(out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="pa_shots_")
    proj = os.path.join(tmp, "stats-lib")
    home = os.path.join(tmp, "home")
    os.makedirs(proj)
    os.makedirs(home)
    for name, text in (("stats.py", STATS), ("test_stats.py", TEST),
                       ("README.md", "# stats-lib\n\nМаленькая библиотека статистики. Проверка: `%s test_stats.py`.\n" % PY)):
        with open(os.path.join(proj, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    scen = os.path.join(tmp, "scenario.json")
    with open(scen, "w", encoding="utf-8") as f:
        json.dump({"responses": SCENARIO}, f, ensure_ascii=False)
    procs = []
    cdp = None
    made = []
    try:
        llm = subprocess.Popen([sys.executable, os.path.join(HERE, "mock_llm.py"), "--scenario", scen], stdout=subprocess.PIPE, text=True)
        procs.append(llm)
        llm_port = int(llm.stdout.readline().strip())
        with open(os.path.join(home, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"model": "demo/scripted", "context_window": 32768,
                       "providers": {"demo": {"type": "openai", "base_url": "http://127.0.0.1:%d/v1" % llm_port}}}, f)
        port = free_port()
        env = dict(os.environ)
        env.update({"PROMECODE_HOME": home, "PROMECODE_KEY": KEY})
        srv = subprocess.Popen([agent, "--serve", "--port", str(port), "--cwd", proj], env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(srv)
        dbg = free_port()
        br = subprocess.Popen([browser, "--headless=new", "--remote-debugging-port=%d" % dbg, "--user-data-dir=" + os.path.join(tmp, "profile"),
                               "--no-first-run", "--no-default-browser-check", "--disable-sync", "--disable-extensions", "--hide-scrollbars",
                               "--window-size=1360,860", "about:blank"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(br)
        page = None
        end = time.time() + 30
        while time.time() < end and not page:
            try:
                with LOCAL.open("http://127.0.0.1:%d/json/list" % dbg, timeout=2) as r:
                    for t in json.loads(r.read().decode("utf-8")):
                        if t.get("type") == "page":
                            page = t["webSocketDebuggerUrl"]
            except Exception:
                time.sleep(0.2)
        if not page:
            print("браузер не открыл отладочный порт")
            return 2
        cdp = CDP(page)
        for d in ("Page", "Runtime", "Log"):
            cdp.call(d + ".enable")

        def view(w, h, scale=2, dark=True):
            cdp.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=scale, mobile=False)
            cdp.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "dark" if dark else "light"}])

        def shot(name):
            p = os.path.join(out, name + ".png")
            cdp.shot(p)
            made.append(p)
            print("  " + p)

        api = Api(port)
        ready = "!!document.getElementById('model') && document.getElementById('model').textContent.includes('demo')"
        idle = "!document.getElementById('send').classList.contains('stop') && !document.querySelector('.perm')"
        perm = lambda text: "[...document.querySelectorAll('.perm')].some((p) => p.textContent.includes(%s))" % json.dumps(text)
        bottom = "(() => { const s = document.getElementById('scroll'); s.scrollTop = s.scrollHeight; })()"

        view(1360, 860)
        cdp.call("Page.navigate", url="http://127.0.0.1:%d/?t=%s" % (port, KEY))
        cdp.wait(ready, "страница загрузилась и подключилась")
        shot("window-1-start")

        api.post("/api/prompt", {"text": "Тест test_stats.py падает. Найди ошибку в stats.py и почини."})
        cdp.wait(perm("stats.py"), "запрос разрешения на правку")
        shot("window-2-permission")
        cdp.js("document.querySelector('.perm button').click()")
        cdp.wait(perm("test_stats.py"), "запрос разрешения на команду")
        cdp.js("document.querySelectorAll('.perm button')[1].click()")  # «Всегда» для этой команды
        cdp.wait("document.querySelectorAll('.summary, .turn-end, .turn-sum').length > 0 || " + idle + " && !!document.querySelector('table')",
                 "конец первого хода")
        cdp.wait(idle, "агент свободен")
        cdp.js(bottom)
        shot("window-3-answer")
        cdp.js("document.getElementById('scroll').scrollTop = 0")
        shot("window-4-turn")

        api.post("/api/prompt", {"text": "Добавь медиану и тест на неё."})
        cdp.wait(perm("stats.py"), "запрос разрешения на вторую правку")
        api.post("/api/prompt", {"text": "А потом обнови README"})
        cdp.wait("document.getElementById('queue').textContent.includes('README')", "запрос в очереди")
        cdp.js(bottom)
        shot("window-5-queue")
        api.post("/api/queue/remove", {"index": 0})
        cdp.js("document.querySelectorAll('.perm button')[1].click()")  # «Всегда» для правок
        cdp.wait(perm("CHANGELOG.md"), "запрос разрешения на новый файл")
        cdp.js("document.querySelector('.perm button').click()")
        cdp.wait(idle + " && document.getElementById('changes-count').textContent.trim() === '3'", "конец второго хода")
        cdp.js("document.getElementById('changes-btn').click()")
        cdp.wait("!document.getElementById('panel').hidden && !!document.querySelector('#panel-body .diff')", "панель изменений")
        cdp.js(bottom)
        shot("window-6-changes")
        cdp.js("document.getElementById('diff-mode').click()")
        cdp.wait("!!document.querySelector('#panel-body .diff.split')", "дифф в два столбца")
        shot("window-7-side-by-side")
        cdp.js("document.getElementById('diff-mode').click(); document.getElementById('panel-close').click()")
        # список сессий убирается кнопкой, и лента при этом занимает всю ширину
        cdp.js("document.getElementById('side-open').click()")
        cdp.wait("document.getElementById('side').offsetWidth === 0 && document.querySelector('.main').offsetWidth > 1300", "лента на всю ширину без списка сессий")
        cdp.js("document.getElementById('side-open').click()")
        cdp.wait("document.getElementById('side').offsetWidth > 200", "список сессий вернулся")

        view(1360, 860, dark=False)
        cdp.js("localStorage.setItem('pa.theme', 'light'); location.reload()")
        cdp.wait(ready + " && " + idle + " && document.querySelectorAll('#feed .tool').length >= 7", "лента после перезагрузки страницы")
        cdp.js("document.getElementById('scroll').scrollTop = 0")
        shot("window-8-light")

        view(390, 800, scale=3, dark=True)
        cdp.js("localStorage.setItem('pa.theme', 'dark'); location.reload()")
        cdp.wait(ready + " && " + idle + " && document.querySelectorAll('#feed .tool').length >= 7", "лента на узком экране")
        cdp.js(bottom)
        shot("window-9-narrow")

        # ---- третий ход: список задач, субагенты, приёмка, файлы, просмотр результата
        view(1360, 860)
        cdp.js("location.reload()")
        cdp.wait(ready + " && " + idle, "страница перед третьим ходом")
        api.post("/api/mode", {"mode": "auto-edit"})
        api.post("/api/prompt", {"text": "Сделай страницу-отчёт о библиотеке: функции, проверки, покрытие. И допиши про неё в README."})
        cdp.wait("!document.getElementById('tasks-btn').hidden", "кнопка «Задачи» появилась")
        cdp.js("document.getElementById('tasks-btn').click()")
        cdp.wait("document.querySelectorAll('#tab-tasks .agent.run').length === 2 && document.querySelectorAll('#feed .sub-log div').length >= 1",
                 "два субагента работают одновременно")
        cdp.js(bottom)
        shot("window-10-subagents")
        cdp.wait(idle + " && document.getElementById('tasks-count').textContent.trim() === '4/4'", "конец третьего хода", 60)
        cdp.wait("document.querySelectorAll('#tab-tasks .task.completed').length === 4 && !document.querySelector('#tab-tasks .agent.run') && "
                 "!!document.querySelector('#tab-tasks .gate-row.back')", "задачи закрыты, субагенты закончили, возврат приёмки виден")
        cdp.js(bottom)
        shot("window-11-tasks")

        cdp.js("document.getElementById('files-btn').click()")
        cdp.wait("[...document.querySelectorAll('#files-body .entry .name')].some((n) => n.textContent === 'report.html')", "список файлов проекта")
        shot("window-12-files")
        cdp.js("[...document.querySelectorAll('#files-body .entry')].find((b) => b.textContent.includes('stats.py') && !b.textContent.includes('test_')).click()")
        cdp.wait("document.querySelectorAll('#files-body .file-text .ln').length > 15 && !!document.querySelector('#files-body .file-text .tk-k')",
                 "файл с номерами строк и подсветкой")
        shot("window-13-file")

        cdp.js("[...document.querySelectorAll('#feed .tool')].find((t) => t.textContent.includes('report.html') && t.querySelector('.tool-open')).querySelector('.tool-open').click()")
        cdp.wait("document.querySelector('.tab[data-tab=view]').getAttribute('aria-selected') === 'true' && !!document.querySelector('#view-body iframe')",
                 "вкладка просмотра с рамкой")
        cdp.wait("document.getElementById('view-path').textContent === 'report.html'", "путь открытого файла")
        # Рамка — отдельный документ в своём процессе: её загрузку со страницы окна не видно (это и есть изоляция),
        # а подмену плотности пикселей браузер без окна на такие рамки не переносит — этот снимок делается 1:1.
        view(1360, 860, scale=1)
        time.sleep(1.2)
        shot("window-14-view")
        # рамка изолирована: у неё нет доступа к странице окна, а у страницы — к ней
        iso = cdp.js("(() => { const f = document.querySelector('#view-body iframe'); try { return f.contentDocument === null; } catch (e) { return true; } })()")
        assert iso, "рамка просмотра должна быть изолирована от страницы окна"

        if cdp.errors:
            print("\nошибки на странице:")
            for e in cdp.errors:
                print("  " + e[:400])
            return 1
        print("\nснимков: %d, ошибок на странице нет" % len(made))
        return 0
    finally:
        if cdp:
            try:
                cdp.call("Browser.close")
            except Exception:
                pass
        for p in reversed(procs):
            try:
                p.wait(3) if p is procs[-1] else None
            except Exception:
                pass
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(5)
                except Exception:
                    p.kill()
        time.sleep(0.3)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
