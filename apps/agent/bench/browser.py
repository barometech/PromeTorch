"""Браузер без окна для приёмки: Edge или Chromium под управлением по отладочному протоколу.

Клиент протокола общий с тестом снимков окна (tests/web_shots.py). Окно на рабочем столе не открывается.
"""
import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from web_shots import CDP, LOCAL, find_browser, free_port  # noqa: E402

def png_first_pixel(data):
    """Левый верхний пиксель PNG (8 бит, RGB или RGBA) без сторонних библиотек."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("не PNG")
    pos, idat, ctype = 8, b"", None
    while pos < len(data):
        ln, typ = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            depth, ctype = body[8], body[9]
            if depth != 8 or ctype not in (2, 6):
                raise ValueError("неподдерживаемый PNG: глубина %d, тип %d" % (depth, ctype))
        elif typ == b"IDAT":
            idat += body
    raw = zlib.decompress(idat)
    # у первой строки нет строки выше, у первого пикселя нет соседа слева: фильтры 1–4 дают сам байт
    return tuple(raw[1:4])


# Вспомогательные функции страницы: поиск по data-testid, видимость, установка значения как это делает человек.
PAGE_LIB = r"""
window.__t = (id) => [...document.querySelectorAll('[data-testid="' + id + '"]')];
window.__vis = (e) => {
  if (!e || e.getClientRects().length === 0) return false;
  const s = getComputedStyle(e);
  return s.visibility !== 'hidden' && s.display !== 'none' && parseFloat(s.opacity || '1') > 0.01;
};
window.__set = (id, v) => {
  const e = __t(id)[0];
  if (!e) return false;
  e.focus();
  const proto = e.tagName === 'SELECT' ? HTMLSelectElement.prototype
    : e.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(proto, 'value').set.call(e, v);
  for (const n of ['input', 'change']) e.dispatchEvent(new Event(n, {bubbles: true}));
  e.dispatchEvent(new KeyboardEvent('keyup', {bubbles: true}));
  return true;
};
window.__pick = (id, want) => {
  const e = __t(id)[0];
  if (!e || e.tagName !== 'SELECT') return false;
  const norm = (s) => String(s).trim().toLowerCase();
  const o = [...e.options].find((x) => norm(x.value) === norm(want)) || [...e.options].find((x) => norm(x.textContent) === norm(want));
  if (!o) return false;
  return __set(id, o.value);
};
true
"""


class Browser:
    def __init__(self, width=1280, height=720, gpu=False):
        exe = find_browser()
        if not exe:
            raise RuntimeError("не найден Edge или Chromium; путь можно задать в PROMECODE_BROWSER")
        self.tmp = tempfile.mkdtemp(prefix="pc_accept_")
        port = free_port()
        args = [exe, "--headless=new", "--remote-debugging-port=%d" % port, "--user-data-dir=" + os.path.join(self.tmp, "profile"),
                "--no-first-run", "--no-default-browser-check", "--disable-sync", "--disable-extensions", "--hide-scrollbars",
                "--autoplay-policy=no-user-gesture-required", "--window-size=%d,%d" % (width, height)]
        if gpu:
            args += ["--enable-gpu", "--ignore-gpu-blocklist", "--enable-unsafe-swiftshader"]
        self.proc = subprocess.Popen(args + ["about:blank"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ws = None
        end = time.time() + 30
        while time.time() < end and not ws:
            try:
                with LOCAL.open("http://127.0.0.1:%d/json/list" % port, timeout=2) as r:
                    for t in json.loads(r.read().decode("utf-8")):
                        if t.get("type") == "page":
                            ws = t["webSocketDebuggerUrl"]
            except Exception:
                time.sleep(0.2)
        if not ws:
            self.close()
            raise RuntimeError("браузер не открыл отладочный порт")
        self.cdp = CDP(ws)
        for d in ("Page", "Runtime", "Log", "Network"):
            self.cdp.call(d + ".enable")
        self.cdp.call("Network.setCacheDisabled", cacheDisabled=True)
        self.cdp.call("Page.addScriptToEvaluateOnNewDocument", source=PAGE_LIB)
        self.size(width, height)

    def size(self, w, h):
        self.cdp.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)

    def goto(self, url, timeout=15):
        self.cdp.call("Page.navigate", url=url)
        self.loaded(timeout)

    def loaded(self, timeout=15):
        self.cdp.wait("document.readyState === 'complete' && typeof window.__t === 'function'", "страница загрузилась", timeout)
        time.sleep(0.25)   # дать странице дочитать свои данные и отрисоваться

    def reload(self):
        self.cdp.call("Page.reload", ignoreCache=True)
        time.sleep(0.1)
        self.loaded()

    def js(self, expr):
        return self.cdp.js(expr)

    def eventually(self, expr, timeout=3.0):
        """Ждать, пока выражение не станет истинным; вернуть, дождались ли."""
        end = time.time() + timeout
        while True:
            try:
                if self.cdp.js(expr):
                    return True
            except RuntimeError:
                pass
            if time.time() >= end:
                return False
            time.sleep(0.1)

    # ---- настоящий ввод: события приходят странице так же, как от человека (isTrusted)
    MODS = {"alt": 1, "ctrl": 2, "meta": 4, "shift": 8}
    KEYS = {"Delete": ("Delete", 46), "Backspace": ("Backspace", 8), "Escape": ("Escape", 27), "Enter": ("Enter", 13)}

    def _mods(self, mods):
        return sum(self.MODS[m] for m in mods)

    def mouse(self, kind, x, y, button="none", buttons=0, mods=(), clicks=0, **extra):
        self.cdp.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button=button, buttons=buttons,
                      modifiers=self._mods(mods), clickCount=clicks, **extra)

    def click(self, x, y, mods=()):
        self.mouse("mouseMoved", x, y, mods=mods)
        self.mouse("mousePressed", x, y, "left", 1, mods, 1)
        self.mouse("mouseReleased", x, y, "left", 0, mods, 1)

    def drag(self, x1, y1, x2, y2, steps=8, mods=(), pause=0.0):
        self.mouse("mouseMoved", x1, y1, mods=mods)
        self.mouse("mousePressed", x1, y1, "left", 1, mods, 1)
        for i in range(1, steps + 1):
            self.mouse("mouseMoved", x1 + (x2 - x1) * i / steps, y1 + (y2 - y1) * i / steps, "left", 1, mods)
            if pause:
                time.sleep(pause)
        self.mouse("mouseReleased", x2, y2, "left", 0, mods, 1)

    def wheel(self, x, y, dy):
        self.mouse("mouseMoved", x, y)
        self.mouse("mouseWheel", x, y, deltaX=0, deltaY=dy)

    def key(self, key, mods=()):
        name, vk = self.KEYS.get(key, (key, ord(key.upper()) if len(key) == 1 else 0))
        code = name if len(name) > 1 else "Key" + name.upper()
        common = dict(key=name, code=code, windowsVirtualKeyCode=vk, nativeVirtualKeyCode=vk, modifiers=self._mods(mods))
        self.cdp.call("Input.dispatchKeyEvent", type="rawKeyDown", **common)
        self.cdp.call("Input.dispatchKeyEvent", type="keyUp", **common)

    def pixel(self, x, y):
        """Цвет точки экрана (r, g, b) — по снимку, поэтому не зависит от того, чем страница рисует."""
        r = self.cdp.call("Page.captureScreenshot", format="png",
                          clip={"x": int(x), "y": int(y), "width": 1, "height": 1, "scale": 1})
        return png_first_pixel(base64.b64decode(r["data"]))

    @property
    def errors(self):
        return self.cdp.errors

    @property
    def requests(self):
        return self.cdp.requests

    def close(self):
        try:
            if getattr(self, "cdp", None):
                try:
                    self.cdp.call("Browser.close")
                except Exception:
                    pass
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        finally:
            time.sleep(0.3)
            shutil.rmtree(self.tmp, ignore_errors=True)
