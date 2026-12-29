#!/usr/bin/env python3
"""Проверка терминального интерфейса через псевдотерминал.

  python tests/tui_pty.py <путь к promecode> [--show]

Запускает promecode в псевдотерминале против подставного сервера, нажимает клавиши и
сверяет то, что оказалось на экране. На Linux это pty, на Windows — псевдоконсоль (ConPTY,
Windows 10 1809 и новее). Экран восстанавливается маленьким эмулятором терминала.
--show печатает снимки экрана на каждом шаге.
"""
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata

WINDOWS = os.name == "nt"
if WINDOWS:
    import ctypes
    import ctypes.wintypes as wt
else:
    import fcntl
    import pty
    import select
    import signal
    import struct
    import termios

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW = "--show" in sys.argv


def char_width(ch):
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


class Screen:
    """Эмулятор: текст без цветов, прокрутка сохраняется."""

    def __init__(self, cols, rows):
        self.cols, self.rows = cols, rows
        self.lines = [[] for _ in range(rows)]
        self.scrollback = []
        self.r = self.c = 0
        self.buf = ""
        self.cursor_visible = True
        self.unknown = set()
        self.overflow = 0  # сколько раз символ ушёл за правый край

    def _put(self, ch):
        w = char_width(ch)
        if w == 0:
            return
        if self.c + w > self.cols:
            self.overflow += 1
            self._lf()
            self.c = 0
        line = self.lines[self.r]
        while len(line) < self.c:
            line.append(" ")
        if self.c < len(line):
            line[self.c] = ch
        else:
            line.append(ch)
        self.c += w

    def _lf(self):
        if self.r == self.rows - 1:
            self.scrollback.append("".join(self.lines.pop(0)).rstrip())
            self.lines.append([])
        else:
            self.r += 1

    def feed(self, data):
        self.buf += data
        i = 0
        s = self.buf
        while i < len(s):
            ch = s[i]
            if ch == "\x1b":
                m = re.match(r"\x1b\[([0-9;?]*)([@-~])", s[i:])
                if not m:
                    o = re.match(r"\x1b\][^\x07\x1b]*(\x07|\x1b\\)", s[i:])  # заголовок окна и подобное
                    if o:
                        i += o.end()
                        continue
                    if len(s) - i < 12 or s[i:i + 2] == "\x1b]":
                        break  # последовательность ещё не пришла целиком
                    self.unknown.add(repr(s[i:i + 6]))
                    i += 1
                    continue
                self._csi(m.group(1), m.group(2))
                i += m.end()
            elif ch == "\r":
                self.c = 0
                i += 1
            elif ch == "\n":
                self._lf()
                i += 1
            elif ch == "\x07" or ch == "\x08":
                i += 1
            else:
                self._put(ch)
                i += 1
        self.buf = s[i:]

    def _csi(self, p, f):
        n = int(p) if p.isdigit() else 1
        if f == "A":
            self.r = max(0, self.r - n)
        elif f == "B":
            self.r = min(self.rows - 1, self.r + n)
        elif f == "C":
            self.c = min(self.cols - 1, self.c + n)
        elif f == "D":
            self.c = max(0, self.c - n)
        elif f == "J":
            if p in ("", "0"):
                self.lines[self.r] = self.lines[self.r][:self.c]
                for k in range(self.r + 1, self.rows):
                    self.lines[k] = []
            elif p == "2":
                self.lines = [[] for _ in range(self.rows)]
        elif f == "H":
            parts = (p.split(";") + ["", ""])[:2]
            self.r = min(self.rows - 1, max(0, int(parts[0] or 1) - 1))
            self.c = min(self.cols - 1, max(0, int(parts[1] or 1) - 1))
        elif f == "G":
            self.c = min(self.cols - 1, max(0, n - 1))
        elif f == "K":
            if p in ("", "0"):
                self.lines[self.r] = self.lines[self.r][:self.c]
            elif p == "2":
                self.lines[self.r] = []
        elif f == "X":
            line = self.lines[self.r]
            for k in range(self.c, min(len(line), self.c + n)):
                line[k] = " "
        elif f in "mt":
            pass
        elif f in "hl" and p.startswith("?"):
            if p == "?25":
                self.cursor_visible = f == "h"
        else:
            self.unknown.add("CSI %s%s" % (p, f))

    def text(self):
        rows = ["".join(l).rstrip() for l in self.lines]
        while rows and not rows[-1]:
            rows.pop()
        return "\n".join(self.scrollback + rows)

    def visible(self):
        return "\n".join("".join(l).rstrip() for l in self.lines)


class AppBase:
    def __init__(self, cols, rows):
        self.screen = Screen(cols, rows)
        self.raw = b""
        self.code = None

    def _got(self, data):
        self.raw += data
        self._tail = getattr(self, "_tail", b"") + data
        # Многобайтный символ может прийти разорванным между чтениями.
        cut = len(self._tail)
        while cut > 0 and cut > len(self._tail) - 4 and (self._tail[cut - 1] & 0xC0) == 0x80:
            cut -= 1
        if cut > 0 and self._tail[cut - 1] >= 0xC0:
            cut -= 1
        else:
            cut = len(self._tail)
        text, self._tail = self._tail[:cut], self._tail[cut:]
        self.screen.feed(text.decode("utf-8", "replace"))

    def wait_for(self, needle, timeout=10, where="text"):
        end = time.time() + timeout
        while time.time() < end:
            self.pump(0.05)
            hay = self.screen.text() if where == "text" else self.screen.visible()
            if needle in hay:
                self.pump(0.2)
                return True
        raise AssertionError("не дождался %r; экран:\n%s" % (needle, self.screen.text()[-3000:]))

    def send(self, data, pause=0.2):
        self.write(data.encode("utf-8") if isinstance(data, str) else data)
        self.pump(pause)


class PosixApp(AppBase):
    def __init__(self, binary, args, env, cols=100, rows=32):
        AppBase.__init__(self, cols, rows)
        pid, fd = pty.fork()
        if pid == 0:
            os.execvpe(binary, [binary] + args, env)
        self.pid, self.fd = pid, fd
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        os.kill(pid, signal.SIGWINCH)

    def write(self, data):
        os.write(self.fd, data)

    def pump(self, t=0.05):
        end = time.time() + t
        while True:
            left = end - time.time()
            r, _, _ = select.select([self.fd], [], [], max(0, left))
            if not r:
                break
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                break
            if not data:
                break
            self._got(data)

    def wait_exit(self, timeout=5):
        end = time.time() + timeout
        while time.time() < end:
            self.pump(0.05)
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self.code = os.waitstatus_to_exitcode(status)
                return self.code
        self.kill()
        raise AssertionError("процесс не завершился")

    def kill(self):
        try:
            os.kill(self.pid, signal.SIGKILL)
        except Exception:
            pass


if WINDOWS:
    class COORD(ctypes.Structure):
        _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]

    class STARTUPINFOW(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("lpReserved", wt.LPWSTR), ("lpDesktop", wt.LPWSTR), ("lpTitle", wt.LPWSTR),
                    ("dwX", wt.DWORD), ("dwY", wt.DWORD), ("dwXSize", wt.DWORD), ("dwYSize", wt.DWORD),
                    ("dwXCountChars", wt.DWORD), ("dwYCountChars", wt.DWORD), ("dwFillAttribute", wt.DWORD),
                    ("dwFlags", wt.DWORD), ("wShowWindow", wt.WORD), ("cbReserved2", wt.WORD),
                    ("lpReserved2", ctypes.c_void_p), ("hStdInput", wt.HANDLE), ("hStdOutput", wt.HANDLE),
                    ("hStdError", wt.HANDLE)]

    class STARTUPINFOEXW(ctypes.Structure):
        _fields_ = [("StartupInfo", STARTUPINFOW), ("lpAttributeList", ctypes.c_void_p)]

    class PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [("hProcess", wt.HANDLE), ("hThread", wt.HANDLE), ("dwProcessId", wt.DWORD), ("dwThreadId", wt.DWORD)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreatePipe.argtypes = [ctypes.POINTER(wt.HANDLE), ctypes.POINTER(wt.HANDLE), ctypes.c_void_p, wt.DWORD]
    k32.CreatePseudoConsole.argtypes = [COORD, wt.HANDLE, wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.HANDLE)]
    k32.CreatePseudoConsole.restype = ctypes.c_long
    k32.ClosePseudoConsole.argtypes = [wt.HANDLE]
    k32.ClosePseudoConsole.restype = None
    k32.InitializeProcThreadAttributeList.argtypes = [ctypes.c_void_p, wt.DWORD, wt.DWORD, ctypes.POINTER(ctypes.c_size_t)]
    k32.UpdateProcThreadAttribute.argtypes = [ctypes.c_void_p, wt.DWORD, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                              ctypes.c_void_p, ctypes.c_void_p]
    k32.CreateProcessW.argtypes = [wt.LPCWSTR, wt.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wt.BOOL, wt.DWORD,
                                   ctypes.c_void_p, wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(PROCESS_INFORMATION)]
    k32.ReadFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
    k32.WriteFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
    k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    k32.GetExitCodeProcess.argtypes = [wt.HANDLE, ctypes.POINTER(wt.DWORD)]
    k32.TerminateProcess.argtypes = [wt.HANDLE, wt.UINT]
    k32.CloseHandle.argtypes = [wt.HANDLE]

    class WinApp(AppBase):
        """Запуск в псевдоконсоли Windows: тот же путь, что у настоящего окна терминала."""

        def __init__(self, binary, args, env, cols=100, rows=32):
            AppBase.__init__(self, cols, rows)
            in_r, in_w, out_r, out_w = wt.HANDLE(), wt.HANDLE(), wt.HANDLE(), wt.HANDLE()
            if not k32.CreatePipe(ctypes.byref(in_r), ctypes.byref(in_w), None, 0):
                raise ctypes.WinError(ctypes.get_last_error())
            if not k32.CreatePipe(ctypes.byref(out_r), ctypes.byref(out_w), None, 0):
                raise ctypes.WinError(ctypes.get_last_error())
            self.hpc = wt.HANDLE()
            hr = k32.CreatePseudoConsole(COORD(cols, rows), in_r, out_w, 0, ctypes.byref(self.hpc))
            if hr != 0:
                raise OSError("CreatePseudoConsole: 0x%08x" % (hr & 0xFFFFFFFF))
            size = ctypes.c_size_t(0)
            k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
            self._attrs = ctypes.create_string_buffer(size.value)
            if not k32.InitializeProcThreadAttributeList(self._attrs, 1, 0, ctypes.byref(size)):
                raise ctypes.WinError(ctypes.get_last_error())
            PSEUDOCONSOLE = 0x00020016
            if not k32.UpdateProcThreadAttribute(self._attrs, 0, PSEUDOCONSOLE, self.hpc, ctypes.sizeof(wt.HANDLE), None, None):
                raise ctypes.WinError(ctypes.get_last_error())
            si = STARTUPINFOEXW()
            si.StartupInfo.cb = ctypes.sizeof(STARTUPINFOEXW)
            si.StartupInfo.dwFlags = 0x00000100  # STARTF_USESTDHANDLES: не наследовать перенаправленные потоки родителя
            si.lpAttributeList = ctypes.cast(self._attrs, ctypes.c_void_p)
            pi = PROCESS_INFORMATION()
            cmd = ctypes.create_unicode_buffer(subprocess.list2cmdline([binary] + args))
            block = ctypes.create_unicode_buffer("".join("%s=%s\0" % kv for kv in env.items()) + "\0")
            flags = 0x00080000 | 0x00000400  # EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT
            if not k32.CreateProcessW(None, cmd, None, None, False, flags, block, None, ctypes.byref(si), ctypes.byref(pi)):
                raise ctypes.WinError(ctypes.get_last_error())
            k32.CloseHandle(pi.hThread)
            k32.CloseHandle(in_r)
            k32.CloseHandle(out_w)
            self.proc, self.pid = pi.hProcess, pi.dwProcessId
            self.in_w, self.out_r = in_w, out_r
            self.q = queue.Queue()
            self.reader = threading.Thread(target=self._read_loop, daemon=True)
            self.reader.start()
            self.closed = False

        def _read_loop(self):
            buf = ctypes.create_string_buffer(65536)
            n = wt.DWORD(0)
            while k32.ReadFile(self.out_r, buf, 65536, ctypes.byref(n), None) and n.value:
                self.q.put(buf.raw[:n.value])

        def write(self, data):
            n = wt.DWORD(0)
            k32.WriteFile(self.in_w, data, len(data), ctypes.byref(n), None)

        def pump(self, t=0.05):
            end = time.time() + t
            while True:
                try:
                    self._got(self.q.get(timeout=max(0.001, end - time.time())))
                except queue.Empty:
                    break
                if time.time() >= end:
                    while not self.q.empty():
                        self._got(self.q.get())
                    break

        def _close(self):
            if not self.closed:
                self.closed = True
                k32.ClosePseudoConsole(self.hpc)
                k32.CloseHandle(self.in_w)

        def wait_exit(self, timeout=5):
            if k32.WaitForSingleObject(self.proc, int(timeout * 1000)) != 0:
                self.kill()
                raise AssertionError("процесс не завершился")
            code = wt.DWORD(0)
            k32.GetExitCodeProcess(self.proc, ctypes.byref(code))
            self.pump(0.3)
            self._close()
            self.code = code.value
            return self.code

        def kill(self):
            # Только свой процесс, по его описателю.
            k32.TerminateProcess(self.proc, 1)
            self._close()


App = WinApp if WINDOWS else PosixApp


def shot(app, title):
    if SHOW:
        print("\n===== %s =====" % title)
        print(app.screen.text())
        print("===== курсор: строка %d, столбец %d, виден: %s =====" % (app.screen.r, app.screen.c, app.screen.cursor_visible))


def see(app, needles, msg, timeout=8):
    """Ждёт, пока все строки появятся на видимой части экрана: машина может быть занята."""
    if isinstance(needles, str):
        needles = [needles]
    end = time.time() + timeout
    while time.time() < end:
        vis = app.screen.visible()
        if all(n in vis for n in needles):
            return
        app.pump(0.05)
    raise AssertionError("%s; экран:\n%s" % (msg, app.screen.visible()))


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


FINAL = """Готово.

## Что сделано

- заменил **мир** на `Прометей` в hello.txt:2
- проверил *сборку*

```cpp
int main() { return 0; }
```

Длинная строка для проверки переноса по словам: агент читает файлы проекта, правит их точечно, запускает команды и показывает каждую правку диффом прямо в ленте терминала.
"""


def main():
    binary = os.path.abspath([a for a in sys.argv[1:] if not a.startswith("--")][0])
    d = tempfile.mkdtemp(prefix="pa_tui_")
    proj, home = os.path.join(d, "proj"), os.path.join(d, "home")
    os.makedirs(proj)
    os.makedirs(home)
    original = "первая строка\nпривет, мир\nтретья строка\n"
    with open(os.path.join(proj, "hello.txt"), "w", encoding="utf-8") as f:
        f.write(original)
    responses = [
        {"reasoning": "Нужно сначала прочитать файл, потом заменить слово.", "text": "Читаю файл.",
         "tool_calls": [{"name": "read_file", "arguments": {"path": "hello.txt"}}], "delay_ms": 15},
        {"tool_calls": [{"name": "edit_file", "arguments": {"path": "hello.txt", "old_string": "привет, мир",
                                                             "new_string": "привет, Прометей"}}]},
        {"tool_calls": [{"name": "run_command", "arguments": {"command": "echo build ok&& echo tests ok"}}]},
        {"text": FINAL, "delay_ms": 5},
        {"text": "Второй ответ из очереди."},
        {"text": "x" * 30, "delay_ms": 400, "chunk": 1},
    ]
    scen = os.path.join(d, "scenario.json")
    log = os.path.join(d, "requests.jsonl")
    with open(scen, "w", encoding="utf-8") as f:
        json.dump({"responses": responses}, f, ensure_ascii=False)
    srv = subprocess.Popen([sys.executable, os.path.join(HERE, "mock_llm.py"), "--scenario", scen, "--log", log],
                           stdout=subprocess.PIPE, text=True)
    port = int(srv.stdout.readline().strip())
    with open(os.path.join(home, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"model": "mock/mock-model", "providers": {"mock": {"type": "openai", "base_url": "http://127.0.0.1:%d/v1" % port}}}, f)
    env = dict(os.environ)
    env.pop("NO_COLOR", None)  # проверяется цветной режим; без цвета разметка внутри строки намеренно остаётся как есть
    env.update({"PROMECODE_HOME": home, "TERM": "xterm-256color", "COLORTERM": "truecolor", "PROMECODE_GLYPHS": "rich"})
    failed = 0
    app = App(binary, ["--cwd", proj], env)
    try:
        app.wait_for("promecode")
        app.wait_for("задача, вопрос или / для команд")
        shot(app, "старт")
        check(app.screen.cursor_visible, "курсор должен быть виден в поле ввода")
        vis = app.screen.visible().split("\n")
        box_row = [i for i, l in enumerate(vis) if "задача, вопрос" in l][0]
        check(app.screen.r == box_row and app.screen.c == 4, "курсор не в поле ввода: %d,%d (поле в строке %d)" % (app.screen.r, app.screen.c, box_row))

        # Ввод с правкой: набрали лишнее, стёрли, дописали; подсказка команд по «/».
        app.send("/mo")
        see(app, ["/model", "/mode"], "нет подсказок команд")
        app.send("\x7f\x7f\x7f")
        app.send("замени мир на Промете")
        app.send("й")
        see(app, "замени мир на Прометей", "набранный текст не виден")
        app.send("\r", pause=0.05)

        # Чтение проходит без вопроса, правка в режиме ask — с вопросом и диффом.
        app.wait_for("Изменить файл?")
        shot(app, "запрос разрешения")
        t = app.screen.text()
        check("замени мир на Прометей" in t, "нет сообщения пользователя в ленте")
        check("размышлял" in t, "нет строки о размышлениях")
        check("Читаю файл." in t, "нет текста ассистента")
        check(re.search(r"● read_file\s+hello.txt\s+·", t), "нет карточки read_file")
        check("- привет, мир" in t and "+ привет, Прометей" in t, "нет диффа в запросе разрешения")
        check("1 да" in t and "3 нет" in t, "нет вариантов ответа")
        if not WINDOWS:  # псевдоконсоль Windows не передаёт дальше скрытие курсора
            check(not app.screen.cursor_visible, "курсор должен быть скрыт во время вопроса")
        with open(os.path.join(proj, "hello.txt"), encoding="utf-8") as f:
            check(f.read() == original, "файл изменён до разрешения")
        app.send("1", pause=0.05)

        # Команда тоже требует разрешения.
        app.wait_for("Выполнить команду?")
        shot(app, "запрос на команду")
        see(app, "echo build ok&& echo tests ok", "команда не показана")
        # Пока ждём — печатаем следующий запрос: он должен встать в очередь.
        app.send("2", pause=0.05)
        app.wait_for("Что сделано")
        app.wait_for("ток/с")
        shot(app, "ход завершён")
        t = app.screen.text()
        check("разрешено всегда: run_command(echo build ok&& echo tests ok)" in t, "нет отметки «всегда»: %s" % t[-1500:])
        check(re.search(r"● edit_file\s+hello.txt", t) and "+1 −1" in t, "нет карточки правки")
        check(re.search(r"● run_command\s+echo build ok", t) and "│ build ok" in t and "│ tests ok" in t, "нет вывода команды")
        check("• заменил мир на Прометей в hello.txt:2" in t, "список/жирный/код не отрисованы: %s" % t[-1500:])
        check("**" not in t and "```" not in t and "## " not in t, "в ленте осталась сырая разметка")
        check("│ int main() { return 0; }" in t, "блок кода не отрисован")
        check(re.search(r"· 4 шага · .* · ↑\d+ ↓\d+ ток · кэш 60% · \d+ ток/с", t), "нет итоговой строки хода: %s" % t[-600:])
        see(app, "контекст <1%", "нет доли контекста в нижней строке")
        with open(os.path.join(proj, "hello.txt"), encoding="utf-8") as f:
            check("привет, Прометей" in f.read(), "файл не изменён")
        check(app.screen.overflow == 0, "строки вылезли за правый край: %d" % app.screen.overflow)
        # Ни одна строка ленты не длиннее ширины терминала.
        too_long = [l for l in t.split("\n") if sum(char_width(c) for c in l) > 99]
        check(not too_long, "длинные строки: %r" % too_long[:2])

        # Многострочный ввод: Ctrl+J и обратная черта.
        app.send("первая\nвторая\\")
        app.send("\r")
        app.send("третья")
        see(app, ["❯ первая", "  вторая", "  третья"], "многострочный ввод не виден")
        app.send("\r", pause=0.05)
        app.wait_for("Второй ответ из очереди.")
        shot(app, "второй ход")

        # Режимы и команды.
        app.send("\x1b[Z")
        see(app, "auto-edit", "Shift+Tab не сменил режим")
        app.send("/stats\r")
        app.wait_for("токенов на вход")
        app.send("/undo\r")
        app.wait_for("возвращено файлов: 1")
        with open(os.path.join(proj, "hello.txt"), encoding="utf-8") as f:
            check(f.read() == original, "откат не вернул файл")
        app.send("/diff\r")
        app.send("/help\r")
        app.wait_for("история запросов")
        shot(app, "команды")

        # История: стрелка вверх возвращает прошлый ввод.
        app.send("\x1b[A")
        see(app, "❯ /help", "история не работает")
        app.send("\x15")

        # Прерывание: медленный ответ обрывается по Esc, интерфейс остаётся живым.
        app.send("долгий запрос\r", pause=0.05)
        app.wait_for("Esc — прервать", where="visible")
        app.wait_for("xx")
        t0 = time.time()
        app.send("\x1b", pause=0.05)
        app.wait_for("прервано", timeout=5)
        took = time.time() - t0
        shot(app, "после прерывания")
        check(took < 2.0, "прерывание заняло %.2f с" % took)
        check("x" * 30 not in app.screen.text(), "ответ не был оборван")

        app.send("\x04")
        code = app.wait_exit()
        check(code == 0, "код выхода %d" % code)
        if not WINDOWS:  # псевдоконсоль Windows пересказывает вывод по-своему, дословно его не сверить
            check(b"\x1b[?2004l" in app.raw[-64:], "терминал не возвращён в исходное состояние")
            check(not app.screen.unknown, "незнакомые последовательности: %s" % app.screen.unknown)
        print("  ok    интерфейс в псевдотерминале: ввод, разрешения, дифф, очередь, команды, откат, прерывание")
    except Exception as e:  # noqa
        failed = 1
        print("  FAIL  %s: %s" % (type(e).__name__, str(e)[:3500]))
        app.kill()
    finally:
        srv.terminate()
        if SHOW or failed:
            with open(os.path.join(tempfile.gettempdir(), "pa_tui_last.ansi"), "wb") as f:
                f.write(app.raw)
        shutil.rmtree(d, ignore_errors=True)
    return failed


if __name__ == "__main__":
    sys.exit(main())
