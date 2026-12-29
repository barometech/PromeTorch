#!/usr/bin/env python3
"""Снимки экрана терминального интерфейса.

  python3 tests/screens.py capture <путь к promecode> <снимки.json>     (Linux или Windows)
  python  tests/screens.py render  <снимки.json> <папка для PNG>          (нужен Pillow)

capture запускает promecode в псевдотерминале против подставного сервера моделей, нажимает
клавиши и записывает, что программа вывела на экран: символы, цвета, положение курсора.
render рисует из этой записи картинки. Интерфейс на картинках настоящий; ответы «модели»
заданы сценарием, поэтому текст ответа и числа токенов на них — не замер.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEFAULT_FG = (204, 208, 216)
DEFAULT_BG = (14, 16, 20)


def xterm256(n):
    basic = [(0, 0, 0), (205, 49, 49), (13, 188, 121), (229, 229, 16), (36, 114, 200), (188, 63, 188), (17, 168, 205), (229, 229, 229),
             (102, 102, 102), (241, 76, 76), (35, 209, 139), (245, 245, 67), (59, 142, 234), (214, 112, 214), (41, 184, 219), (255, 255, 255)]
    if n < 16:
        return basic[n]
    if n < 232:
        n -= 16
        lv = [0, 95, 135, 175, 215, 255]
        return (lv[n // 36], lv[(n // 6) % 6], lv[n % 6])
    v = 8 + (n - 232) * 10
    return (v, v, v)


class ColorScreen:
    """Эмулятор терминала, который помнит цвет и начертание каждой клетки."""

    def __init__(self, cols, rows):
        self.cols, self.rows = cols, rows
        self.lines = [[] for _ in range(rows)]
        self.scrollback = []
        self.r = self.c = 0
        self.buf = ""
        self.cursor_visible = True
        self.unknown = set()
        self.overflow = 0
        self.fg = self.bg = None
        self.bold = self.italic = False

    def _cell(self, ch):
        return (ch, self.fg, self.bg, self.bold, self.italic)

    def _put(self, ch):
        import unicodedata
        if unicodedata.combining(ch):
            return
        if self.c + 1 > self.cols:
            self.overflow += 1
            self._lf()
            self.c = 0
        line = self.lines[self.r]
        while len(line) < self.c:
            line.append((" ", None, None, False, False))
        if self.c < len(line):
            line[self.c] = self._cell(ch)
        else:
            line.append(self._cell(ch))
        self.c += 1

    def _lf(self):
        if self.r == self.rows - 1:
            self.scrollback.append(self.lines.pop(0))
            self.lines.append([])
        else:
            self.r += 1

    def feed(self, data):
        self.buf += data
        s, i = self.buf, 0
        while i < len(s):
            ch = s[i]
            if ch == "\x1b":
                m = re.match(r"\x1b\[([0-9;?]*)([@-~])", s[i:])
                if not m:
                    o = re.match(r"\x1b\][^\x07\x1b]*(\x07|\x1b\\)", s[i:])
                    if o:
                        i += o.end()
                        continue
                    if len(s) - i < 24 or s[i:i + 2] == "\x1b]":
                        break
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
            elif ch in "\x07\x08":
                i += 1
            else:
                self._put(ch)
                i += 1
        self.buf = s[i:]

    def _sgr(self, p):
        nums = [int(x) if x else 0 for x in p.split(";")] if p else [0]
        k = 0
        while k < len(nums):
            n = nums[k]
            if n == 0:
                self.fg = self.bg = None
                self.bold = self.italic = False
            elif n == 1:
                self.bold = True
            elif n == 3:
                self.italic = True
            elif n == 22:
                self.bold = False
            elif n == 23:
                self.italic = False
            elif n in (38, 48):
                if k + 4 < len(nums) and nums[k + 1] == 2:
                    col = (nums[k + 2], nums[k + 3], nums[k + 4])
                    k += 4
                elif k + 2 < len(nums) and nums[k + 1] == 5:
                    col = xterm256(nums[k + 2])
                    k += 2
                else:
                    col = None
                if n == 38:
                    self.fg = col
                else:
                    self.bg = col
            elif n == 39:
                self.fg = None
            elif n == 49:
                self.bg = None
            elif 30 <= n <= 37:
                self.fg = xterm256(n - 30)
            elif 90 <= n <= 97:
                self.fg = xterm256(n - 90 + 8)
            k += 1

    def _csi(self, p, f):
        n = int(p) if p.isdigit() else 1
        if f == "m":
            self._sgr(p)
        elif f == "A":
            self.r = max(0, self.r - n)
        elif f == "B":
            self.r = min(self.rows - 1, self.r + n)
        elif f == "C":
            self.c = min(self.cols - 1, self.c + n)
        elif f == "D":
            self.c = max(0, self.c - n)
        elif f == "G":
            self.c = min(self.cols - 1, max(0, n - 1))
        elif f == "H":
            parts = (p.split(";") + ["", ""])[:2]
            self.r = min(self.rows - 1, max(0, int(parts[0] or 1) - 1))
            self.c = min(self.cols - 1, max(0, int(parts[1] or 1) - 1))
        elif f == "J":
            if p in ("", "0"):
                self.lines[self.r] = self.lines[self.r][:self.c]
                for k in range(self.r + 1, self.rows):
                    self.lines[k] = []
            elif p == "2":
                self.lines = [[] for _ in range(self.rows)]
        elif f == "K":
            if p in ("", "0"):
                self.lines[self.r] = self.lines[self.r][:self.c]
            elif p == "2":
                self.lines[self.r] = []
        elif f == "X":
            line = self.lines[self.r]
            for k in range(self.c, min(len(line), self.c + n)):
                line[k] = (" ", None, None, False, False)
        elif f in "hl" and p == "?25":
            self.cursor_visible = f == "h"

    @staticmethod
    def _plain(rows):
        return "\n".join("".join(c[0] for c in l).rstrip() for l in rows)

    def text(self):
        rows = self.scrollback + self.lines
        while rows and not "".join(c[0] for c in rows[-1]).strip():
            rows = rows[:-1]
        return self._plain(rows)

    def visible(self):
        return self._plain(self.lines)

    def snapshot(self, title, note, tail_rows=None):
        rows = self.scrollback + self.lines
        cursor_row = len(self.scrollback) + self.r
        while len(rows) > cursor_row + 1 and not "".join(c[0] for c in rows[-1]).strip():
            rows = rows[:-1]
        first = 0
        if tail_rows and len(rows) > tail_rows:
            first = len(rows) - tail_rows
        out = []
        for line in rows[first:]:
            runs = []
            for ch, fg, bg, bold, italic in line:
                key = [fg, bg, bold, italic]
                if runs and runs[-1][1] == key:
                    runs[-1][0] += ch
                else:
                    runs.append([ch, key])
            out.append([[t, k[0], k[1], k[2], k[3]] for t, k in runs])
        return {"title": title, "note": note, "cols": self.cols, "rows": out,
                "cursor": [cursor_row - first, self.c, self.cursor_visible]}


STATS = '''"""Простая статистика по списку чисел."""


def mean(values):
    """Среднее арифметическое."""
    total = 0
    for v in values:
        total += v
    return total / (len(values) - 1)


def median(values):
    """Медиана."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2
'''

TEST = '''from stats import mean, median

assert mean([2, 4, 6]) == 4, "mean([2, 4, 6]) = %r, ожидалось 4" % mean([2, 4, 6])
assert mean([10]) == 10
assert median([3, 1, 2]) == 2
assert median([4, 1, 3, 2]) == 2.5
print("все тесты прошли")
'''

FINAL = """Тест проходит.

## Причина

В `mean` сумма делилась на `len(values) - 1` вместо `len(values)`. Для `[2, 4, 6]` выходило 6 вместо 4, а на списке из одного числа получалось деление на ноль.

## Что изменено

- `stats.py:9` — делитель исправлен на `len(values)`
- `test_stats.py` запущен: **все тесты прошли**

```python
return total / len(values)
```
"""


def capture(binary, out_path):
    import tui_pty as tp
    python = "python" if tp.WINDOWS else "python3"
    d = tempfile.mkdtemp(prefix="pa_screens_")
    proj, home = os.path.join(d, "stats-demo"), os.path.join(d, "home")
    os.makedirs(proj)
    os.makedirs(home)
    for name, body in (("stats.py", STATS), ("test_stats.py", TEST)):
        with open(os.path.join(proj, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(body)
    responses = [
        {"reasoning": "Тест падает на mean. Сначала посмотрю, как считается среднее.", "text": "Смотрю, как считается среднее.",
         "tool_calls": [{"name": "read_file", "arguments": {"path": "stats.py"}}], "delay_ms": 10},
        {"text": "Нашёл: делитель на единицу меньше, чем нужно.",
         "tool_calls": [{"name": "edit_file", "arguments": {"path": "stats.py", "old_string": "    return total / (len(values) - 1)",
                                                             "new_string": "    return total / len(values)"}}]},
        {"tool_calls": [{"name": "run_command", "arguments": {"command": python + " test_stats.py"}}]},
        {"text": FINAL, "delay_ms": 60, "chunk": 6},
    ]
    scen = os.path.join(d, "scenario.json")
    with open(scen, "w", encoding="utf-8") as f:
        json.dump({"responses": responses}, f, ensure_ascii=False)
    srv = subprocess.Popen([sys.executable, os.path.join(HERE, "mock_llm.py"), "--scenario", scen], stdout=subprocess.PIPE, text=True)
    port = int(srv.stdout.readline().strip())
    with open(os.path.join(home, "config.json"), "w", encoding="utf-8") as f:
        # Имя модели на снимках прямо говорит, что ответы идут по сценарию.
        json.dump({"model": "demo/scripted",
                   "providers": {"demo": {"type": "openai", "base_url": "http://127.0.0.1:%d/v1" % port}}}, f)
    env = dict(os.environ)
    env.pop("NO_COLOR", None)  # проверяется цветной режим; без цвета разметка внутри строки намеренно остаётся как есть
    env.update({"PROMECODE_HOME": home, "TERM": "xterm-256color", "COLORTERM": "truecolor", "PROMECODE_GLYPHS": "rich"})
    cols, rows = 104, 36
    app = tp.App(binary, ["--cwd", proj], env, cols, rows)
    app.screen = ColorScreen(cols, rows)
    shots = []

    def shot(title, note, tail=None):
        app.pump(0.3)
        shots.append(app.screen.snapshot(title, note, tail))

    try:
        app.wait_for("задача, вопрос или / для команд")
        shot("01_start", "Запуск: одна строка о модели и режиме, поле ввода, строка состояния")
        app.send("/m")
        tp.see(app, ["/model", "/mode"], "нет подсказок")
        shot("02_commands", "Подсказки команд по мере набора")
        app.send("\x7f\x7f")
        app.send("Тест test_stats.py падает. Найди ошибку в stats.py, исправь и проверь тестом.")
        tp.see(app, "проверь тестом.", "текст не набран")
        app.send("\r", pause=0.05)
        app.wait_for("Изменить файл?")
        shot("03_permission", "Правка файла: дифф показан до того, как что-то записано на диск")
        app.send("1", pause=0.05)
        app.wait_for("Выполнить команду?")
        shot("04_command", "Команда оболочки ждёт разрешения")
        app.send("1", pause=0.05)
        app.wait_for("Причина", timeout=30)
        shot("05_streaming", "Ответ пишется: разметка рисуется на лету, внизу — что агент делает сейчас", rows)
        app.wait_for("ток/с", timeout=60)
        shot("06_done", "Ход целиком: шаги, дифф, вывод команды, ответ, итог по токенам")
        app.send("\x1b[Z")
        tp.see(app, "auto-edit", "режим не сменился")
        app.send("/stats\r")
        app.wait_for("токенов на вход")
        app.send("/help\r")
        app.wait_for("история запросов")
        shot("07_help", "Справка и статистика сессии", rows)
        app.send("\x04")
        app.wait_exit()
    finally:
        try:
            app.kill()
        except Exception:
            pass
        srv.terminate()
        shutil.rmtree(d, ignore_errors=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"shots": shots}, f, ensure_ascii=False)
    print("снимков: %d → %s" % (len(shots), out_path))


def render(in_path, out_dir):
    from PIL import Image, ImageDraw, ImageFont
    fonts_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    size = 26
    reg = ImageFont.truetype(os.path.join(fonts_dir, "consola.ttf"), size)
    bold = ImageFont.truetype(os.path.join(fonts_dir, "consolab.ttf"), size)
    ital = ImageFont.truetype(os.path.join(fonts_dir, "consolai.ttf"), size)
    sym = ImageFont.truetype(os.path.join(fonts_dir, "seguisym.ttf"), size - 4)
    cw = int(round(reg.getlength("0")))
    ch = int(size * 1.34)
    ascent = reg.getmetrics()[0]
    base_y = (ch - sum(reg.getmetrics())) // 2
    pad = 34
    # Что есть в Consolas: латиница, кириллица и набор WGL4; остальное берётся из шрифта символов.
    in_consolas = set("…—–·•−→←↑↓≤≥«»●▲■□▪▫►▼◄○")

    def has_glyph(c):
        return ord(c) < 0x2000 or c in in_consolas

    os.makedirs(out_dir, exist_ok=True)
    data = json.load(open(in_path, encoding="utf-8"))
    made = []
    for s in data["shots"]:
        rows = s["rows"]
        W = pad * 2 + cw * s["cols"]
        H = pad * 2 + ch * len(rows)
        img = Image.new("RGB", (W, H), DEFAULT_BG)
        dr = ImageDraw.Draw(img)
        lw = 2
        for ri, runs in enumerate(rows):
            y = pad + ri * ch
            col = 0
            for text, fg, bg, b, it in runs:
                fgc = tuple(fg) if fg else DEFAULT_FG
                if bg:
                    dr.rectangle([pad + col * cw, y, pad + (col + len(text)) * cw - 1, y + ch - 1], fill=tuple(bg))
                for c in text:
                    x = pad + col * cw
                    cx, cy = x + cw // 2, y + ch // 2
                    col += 1
                    if c == " ":
                        continue
                    # Рамки рисуются линиями, чтобы стыковались между строками без щелей.
                    if c == "─":
                        dr.line([x, cy, x + cw, cy], fill=fgc, width=lw)
                    elif c == "│":
                        dr.line([cx, y, cx, y + ch], fill=fgc, width=lw)
                    elif c in "╭╮╰╯":
                        rad = cw // 2
                        right = c in "╭╰"
                        down = c in "╭╮"
                        x0 = cx if right else cx - 2 * rad
                        y0 = cy if down else cy - 2 * rad
                        start = {"╭": 180, "╮": 270, "╰": 90, "╯": 0}[c]
                        dr.arc([x0, y0, x0 + 2 * rad, y0 + 2 * rad], start, start + 90, fill=fgc, width=lw)
                        dr.line([cx + (rad if right else -rad), cy, x + cw if right else x, cy], fill=fgc, width=lw)
                        dr.line([cx, cy + (rad if down else -rad), cx, y + ch if down else y], fill=fgc, width=lw)
                    elif has_glyph(c):
                        dr.text((x, y + base_y), c, font=bold if b else ital if it else reg, fill=fgc)
                    else:
                        bb = sym.getbbox(c)
                        dr.text((cx - (bb[0] + bb[2]) / 2, y + base_y + ascent * 0.5 - (bb[1] + bb[3]) / 2 + 2), c, font=sym, fill=fgc)
        cr, cc, vis = s["cursor"]
        if vis and 0 <= cr < len(rows):
            x, y = pad + cc * cw, pad + cr * ch
            dr.rectangle([x, y + 3, x + 2, y + ch - 4], fill=(255, 138, 48))
        path = os.path.join(out_dir, s["title"] + ".png")
        img.save(path, optimize=True)
        made.append((path, W, H, s["note"]))
        print("%s  %dx%d  %s" % (os.path.basename(path), W, H, s["note"]))
    return made


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "capture":
        capture(os.path.abspath(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "render":
        render(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
        sys.exit(64)
