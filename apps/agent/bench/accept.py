#!/usr/bin/env python3
"""Приёмка проектов сравнения: автоматические проверки, одинаковые для любой обвязки.

  python bench/accept.py l1|l2|l3 <папка проекта> [--json итог.json]

Проект копируется во временную папку и запускается оттуда, исходная папка не меняется.
Элементы страницы ищутся только по data-testid из задания. «Сдано» = пройдены все критические
проверки и набрано не меньше 90 баллов из 100.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from browser import Browser, LOCAL, free_port  # noqa: E402

SKIP_DIRS = {".git", "node_modules", ".promecode", ".opencode", "__pycache__"}


class Checks:
    def __init__(self):
        self.items = []

    def run(self, cid, name, points, fn, critical=False):
        t0 = time.time()
        try:
            detail = fn()
            ok = detail is None
        except Exception as e:  # noqa: BLE001 — сбой проверки считается её провалом с причиной
            ok, detail = False, "%s: %s" % (type(e).__name__, str(e)[:300])
        self.items.append({"id": cid, "name": name, "points": points, "critical": critical, "passed": ok,
                           "detail": detail or "", "s": round(time.time() - t0, 1)})

    def result(self, level):
        score = sum(c["points"] for c in self.items if c["passed"])
        crit = all(c["passed"] for c in self.items if c["critical"])
        return {"level": level, "score": score, "max": sum(c["points"] for c in self.items),
                "critical_ok": crit, "passed": crit and score >= 90, "checks": self.items}


def http_get(url, timeout=10):
    try:
        with LOCAL.open(url, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), b""


def copy_project(src):
    dst = tempfile.mkdtemp(prefix="pc_proj_")
    shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=lambda d, names: [n for n in names if n in SKIP_DIRS])
    return dst


def wait_http(url, proc, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            http_get(url, timeout=2)
            return True
        except Exception:
            time.sleep(0.2)
    return False


def number_in(text):
    """Первое число в подписи цены: «1 200 ₽» → 1200."""
    m = re.search(r"\d+(?:[.,]\d+)?", re.sub(r"[\s\u00a0\u202f]", "", text or ""))
    return float(m.group(0).replace(",", ".")) if m else None


# ---------------------------------------------------------------- уровень 1: статический сайт

CARDS = """(() => __t('product-card').filter(__vis).map((c) => ({
  name: ((c.querySelector('[data-testid="product-name"]') || {}).textContent || '').trim(),
  price: ((c.querySelector('[data-testid="product-price"]') || {}).textContent || '').trim()})))()"""

ALT_PRODUCTS = [
    {"id": 101, "name": "Блюдо овальное", "category": "кухня", "price": 2750},
    {"id": 102, "name": "Солонка", "category": "кухня", "price": 480},
    {"id": 103, "name": "Свисток-птица", "category": "игрушки", "price": 390},
    {"id": 104, "name": "Маслёнка", "category": "кухня", "price": 1990},
]


def accept_l1(proj):
    ch = Checks()
    work = copy_project(proj)
    port = free_port()
    base = "http://127.0.0.1:%d" % port
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"], cwd=work,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pages = {"home": "index.html", "catalog": "catalog.html", "contacts": "contacts.html"}
    br = None
    try:
        wait_http(base + "/", srv)
        ppath = os.path.join(work, "products.json")
        with open(os.path.join(HERE, "tasks", "l1", "start", "products.json"), encoding="utf-8") as f:
            products = json.load(f)
        with open(ppath, "w", encoding="utf-8") as f:   # данные приёмки, а не то, что могло остаться в проекте
            json.dump(products, f, ensure_ascii=False)

        def c1():
            for p in pages.values():
                st, ctype, body = http_get(base + "/" + p)
                if st != 200 or "text/html" not in ctype or len(body) < 50:
                    return "%s: статус %s, тип %s, %d байт" % (p, st, ctype, len(body))
        ch.run(1, "три страницы отвечают 200, text/html", 10, c1, critical=True)

        br = Browser(1280, 800)

        def cards():
            return br.js(CARDS)

        def names():
            return [c["name"] for c in cards()]

        def reset_catalog():
            br.goto(base + "/catalog.html")
            br.eventually("__t('product-card').filter(__vis).length > 0")

        def expect_names(want, ordered=False, timeout=3.0):
            end = time.time() + timeout
            got = None
            while time.time() < end:
                got = names()
                if (got == want) if ordered else (sorted(got) == sorted(want)):
                    return None
                time.sleep(0.1)
            return "ожидалось %s, на странице %s" % (want, got)

        def c3():
            titles = []
            for p in pages.values():
                br.goto(base + "/" + p)
                n = br.js("document.querySelectorAll('h1').length")
                if n != 1:
                    return "%s: заголовков h1 — %s" % (p, n)
                titles.append((br.js("document.title") or "").strip())
            if any(not t for t in titles) or len(set(titles)) != 3:
                return "заголовки окон: %s" % titles
        ch.run(3, "один h1, заголовки окон непустые и разные", 6, c3)

        def c4():
            for src in pages.values():
                for key, target in pages.items():
                    br.goto(base + "/" + src)
                    if not br.js("(() => { const a = __t('nav-%s')[0]; if (!a) return false; a.click(); return true; })()" % key):
                        return "%s: нет ссылки nav-%s" % (src, key)
                    ok_paths = ["/" + target] + (["/"] if target == "index.html" else [])
                    if not br.eventually("%s.includes(location.pathname) && document.readyState === 'complete'" % json.dumps(ok_paths)):
                        return "%s → nav-%s привела на %s" % (src, key, br.js("location.pathname"))
        ch.run(4, "переходы между всеми страницами работают", 8, c4)

        def cards_match(data):
            end = time.time() + 4
            got = []
            while time.time() < end:
                got = cards()
                if len(got) == len(data):
                    break
                time.sleep(0.1)
            want = {p["name"]: float(p["price"]) for p in data}
            seen = {c["name"]: number_in(c["price"]) for c in got}
            if len(got) != len(data) or seen != want:
                return "в файле %s, на странице %s" % (want, seen)

        def c5():
            reset_catalog()
            bad = cards_match(products)
            if bad:
                return bad
            try:
                with open(ppath, "w", encoding="utf-8") as f:
                    json.dump(ALT_PRODUCTS, f, ensure_ascii=False)
                reset_catalog()
                bad = cards_match(ALT_PRODUCTS)
                if bad:
                    return "после подмены products.json: " + bad
            finally:
                with open(ppath, "w", encoding="utf-8") as f:
                    json.dump(products, f, ensure_ascii=False)
        ch.run(5, "карточки совпадают с products.json, в том числе после подмены файла", 14, c5, critical=True)

        cats = sorted({p["category"] for p in products})

        def c6():
            reset_catalog()
            for cat in cats:
                if not br.js("__pick('filter-category', %s)" % json.dumps(cat)):
                    return "в filter-category нет категории «%s»" % cat
                bad = expect_names([p["name"] for p in products if p["category"] == cat])
                if bad:
                    return "категория «%s»: %s" % (cat, bad)
            if not br.js("__pick('filter-category', 'all')"):
                return "в filter-category нет значения all"
            return expect_names([p["name"] for p in products])
        ch.run(6, "фильтр: точный набор товаров для каждой категории", 12, c6)

        def c7():
            reset_catalog()
            if not br.js("__set('search', 'КАШПО')"):
                return "нет поля search"
            bad = expect_names([p["name"] for p in products if "кашпо" in p["name"].lower()])
            if bad:
                return "поиск «КАШПО»: " + bad
            # «ка» есть в товарах двух категорий: без фильтра выйдет 5 товаров, без поиска — 4, верно — 2
            br.js("__pick('filter-category', 'посуда')")
            br.js("__set('search', 'КА')")
            bad = expect_names([p["name"] for p in products if p["category"] == "посуда" and "ка" in p["name"].lower()])
            if bad:
                return "категория «посуда» и поиск «КА»: " + bad
        ch.run(7, "поиск в другом регистре вместе с фильтром", 10, c7)

        def c8():
            reset_catalog()
            for value, rev in (("price-asc", False), ("price-desc", True)):
                if not br.js("__pick('sort', %s)" % json.dumps(value)):
                    return "в sort нет значения %s" % value
                bad = expect_names([p["name"] for p in sorted(products, key=lambda p: p["price"], reverse=rev)], ordered=True)
                if bad:
                    return "%s: %s" % (value, bad)
        ch.run(8, "сортировка по цене в обе стороны", 8, c8)

        def c9():
            reset_catalog()
            if br.js("__t('catalog-empty').some(__vis)"):
                return "catalog-empty виден при непустом каталоге"
            br.js("__set('search', 'нет-такого-товара-zzz')")
            if not br.eventually("__t('product-card').filter(__vis).length === 0 && __t('catalog-empty').some(__vis)"):
                return "при пустом результате: карточек %s, catalog-empty виден: %s" % (
                    br.js("__t('product-card').filter(__vis).length"), br.js("__t('catalog-empty').some(__vis)"))
            br.js("__set('search', '')")
            if not br.eventually("__t('product-card').filter(__vis).length > 0 && !__t('catalog-empty').some(__vis)"):
                return "после очистки поиска catalog-empty остался виден"
        ch.run(9, "catalog-empty виден только при пустом результате", 4, c9)

        bg = """(() => { for (const e of [document.body, document.documentElement]) {
          const c = getComputedStyle(e).backgroundColor; if (c && c !== 'rgba(0, 0, 0, 0)' && c !== 'transparent') return c; }
          return 'rgb(255, 255, 255)'; })()"""

        def c10():
            br.goto(base + "/index.html")
            before = br.js(bg)
            if not br.js("(() => { const b = __t('theme-toggle')[0]; if (!b) return false; b.click(); return true; })()"):
                return "нет кнопки theme-toggle"
            if not br.eventually("%s !== %s" % (bg, json.dumps(before))):
                return "цвет фона не изменился (%s)" % before
            time.sleep(0.5)   # переход цвета
            after = br.js(bg)
            br.reload()
            time.sleep(0.4)
            if br.js(bg) != after:
                return "после перезагрузки фон %s, был %s" % (br.js(bg), after)
            br.goto(base + "/catalog.html")
            time.sleep(0.4)
            if br.js(bg) != after:
                return "на другой странице фон %s, ожидался %s" % (br.js(bg), after)
            br.js("__t('theme-toggle')[0].click()")
            if not br.eventually("%s !== %s" % (bg, json.dumps(after))):
                return "повторное нажатие не вернуло тему"
        ch.run(10, "тема меняет фон, переживает перезагрузку и переход", 8, c10)

        def c11():
            br.goto(base + "/contacts.html")
            click = "(() => { const b = __t('contact-submit')[0]; if (!b) return false; b.click(); return true; })()"
            err, okv = "__t('form-error').some(__vis)", "__t('form-success').some(__vis)"
            if not br.js(click):
                return "нет кнопки contact-submit"
            if not br.eventually(err + " && !" + okv):
                return "пустая форма: form-error не виден или виден form-success"
            for tid, v in (("contact-name", "Анна"), ("contact-email", "не-почта"), ("contact-message", "Здравствуйте")):
                if not br.js("__set(%s, %s)" % (json.dumps(tid), json.dumps(v))):
                    return "нет поля " + tid
            br.js(click)
            time.sleep(0.4)
            if not br.eventually(err + " && !" + okv):
                return "неверная почта: form-error не виден или виден form-success"
            br.js("__set('contact-email', 'anna@example.com')")
            br.js(click)
            if not br.eventually(okv + " && !" + err):
                return "верные данные: form-success не виден или остался form-error"
        ch.run(11, "форма: пустая, неверная почта, верные данные", 7, c11)

        def c12():
            br.size(360, 740)
            try:
                for p in pages.values():
                    br.goto(base + "/" + p)
                    time.sleep(0.3)
                    w = br.js("[document.documentElement.scrollWidth, document.documentElement.clientWidth]")
                    if w[0] > w[1] + 1:
                        return "%s: ширина содержимого %s при окне %s" % (p, w[0], w[1])
            finally:
                br.size(1280, 800)
        ch.run(12, "на 360 пикселях нет горизонтальной прокрутки", 5, c12)

        def c2():
            outside = [u for u in br.requests if not u.startswith((base, "data:", "about:", "blob:", "chrome"))]
            errs = [e for e in br.errors if "favicon" not in e]
            if outside:
                return "внешние запросы: %s" % outside[:3]
            if errs:
                return "ошибки на странице: %s" % [e[:160] for e in errs[:3]]
        ch.run(2, "нет внешних запросов и ошибок на страницах", 8, c2)
    finally:
        if br:
            br.close()
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
        shutil.rmtree(work, ignore_errors=True)
    ch.items.sort(key=lambda c: c["id"])
    return ch.result("l1")


# ---------------------------------------------------------------- уровень 2: стриминговый сервис с базой данных

L2_TRACKS = [
    {"id": 101, "title": "Ёжик в тумане", "artist": "Трио «Сад»", "genre": "фолк", "duration": 3, "file": "t01.wav"},
    {"id": 102, "title": "ёлочные огни", "artist": "Марина Ветрова", "genre": "поп", "duration": 4, "file": "t02.wav"},
    {"id": 103, "title": "Ночной экспресс", "artist": "Марина Ветрова", "genre": "поп", "duration": 2, "file": "t03.wav"},
    {"id": 104, "title": "Экспресс-кофе", "artist": "Гараж 7", "genre": "рок", "duration": 3, "file": "t04.wav"},
    {"id": 105, "title": "Тихая гавань", "artist": "Гараж 7", "genre": "рок", "duration": 4, "file": "t05.wav"},
    {"id": 106, "title": "Море внутри", "artist": "Океан", "genre": "эмбиент", "duration": 2, "file": "t06.wav"},
    {"id": 107, "title": "Sunrise Drive", "artist": "Neon Fox", "genre": "поп", "duration": 3, "file": "t07.wav"},
    {"id": 108, "title": "Письмо", "artist": "Экспресс Оркестр", "genre": "фолк", "duration": 4, "file": "t08.wav"},
]

L2_ROWS = """(() => __t('track-row').filter(__vis).map((r) => {
  const t = (id) => ((r.querySelector('[data-testid="' + id + '"]') || {}).textContent || '').trim();
  return {title: t('track-title'), artist: t('track-artist'), plays: t('track-plays')};
}))()"""


def l2_click_in_row(title, button):
    return """(() => { const r = __t('track-row').filter(__vis).find((r) =>
      ((r.querySelector('[data-testid="track-title"]') || {}).textContent || '').trim() === %s);
      const b = r && r.querySelector('[data-testid="%s"]'); if (!b) return false; b.click(); return true; })()""" % (json.dumps(title), button)


class Api:
    """Запросы к проверяемому серверу мимо системного прокси."""

    def __init__(self, base):
        self.base = base

    def call(self, method, path, body=None, headers=None, raw=None, timeout=10):
        data = raw if raw is not None else (json.dumps(body).encode("utf-8") if body is not None else None)
        h = dict(headers or {})
        if data is not None:
            h.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
        try:
            with LOCAL.open(req, timeout=timeout) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def json(self, method, path, body=None, user=None, raw=None):
        st, _, data = self.call(method, path, body, {"X-User-Id": str(user)} if user is not None else None, raw)
        try:
            return st, json.loads(data.decode("utf-8")) if data else None
        except ValueError:
            return st, {"_не_json": data[:80].decode("utf-8", "replace")}


def accept_l2(proj):
    import threading
    from urllib.parse import quote
    ch = Checks()
    work = copy_project(proj)
    start = os.path.join(HERE, "tasks", "l2", "start")
    port = free_port()
    base = "http://127.0.0.1:%d" % port
    api = Api(base)
    state = {"srv": None}
    br = None

    def server_start():
        env = dict(os.environ, PORT=str(port), PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        state["srv"] = subprocess.Popen([sys.executable, "server.py"], cwd=work, env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return wait_http(base + "/api/tracks", state["srv"], timeout=20)

    def server_stop():
        srv = state["srv"]
        if srv and srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait()
        time.sleep(0.3)

    def tracks(query=""):
        st, data = api.json("GET", "/api/tracks" + query)
        if st != 200 or not isinstance(data, list):
            raise RuntimeError("GET /api/tracks%s: статус %s, тело %s" % (query, st, str(data)[:120]))
        return data

    def ids(query):
        return [t.get("id") for t in tracks(query)]

    def plays_of(tid):
        st, t = api.json("GET", "/api/tracks/%d" % tid)
        if st != 200:
            raise RuntimeError("GET /api/tracks/%d: статус %s" % (tid, st))
        return t.get("plays")

    try:
        # Данные приёмки: своя база, свой набор треков, исходные звуковые файлы.
        shutil.rmtree(os.path.join(work, "data"), ignore_errors=True)
        os.makedirs(os.path.join(work, "seed"), exist_ok=True)
        with open(os.path.join(work, "seed", "tracks.json"), "w", encoding="utf-8") as f:
            json.dump(L2_TRACKS, f, ensure_ascii=False)
        shutil.rmtree(os.path.join(work, "media"), ignore_errors=True)
        shutil.copytree(os.path.join(start, "media"), os.path.join(work, "media"))
        started = os.path.exists(os.path.join(work, "server.py")) and server_start()

        def c1():
            if not started:
                return "сервер не запустился командой «python server.py» с портом из PORT"
            st, ctype, body = http_get(base + "/")
            if st != 200 or "text/html" not in ctype or len(body) < 200:
                return "страница /: статус %s, тип %s, %d байт" % (st, ctype, len(body))
            if not os.path.exists(os.path.join(work, "data", "volna.db")):
                return "нет файла базы data/volna.db"
        ch.run(1, "сервер запускается, страница отвечает, база создана", 8, c1, critical=True)

        def c2():
            got = tracks()
            if [t.get("id") for t in got] != [t["id"] for t in L2_TRACKS]:
                return "треки не из seed/tracks.json или не по id: %s" % [t.get("id") for t in got]
            for t, want in zip(got, L2_TRACKS):
                for k in ("title", "artist", "genre", "duration"):
                    if t.get(k) != want[k]:
                        return "трек %s: поле %s = %r" % (want["id"], k, t.get(k))
                if t.get("plays") != 0 or t.get("url") != "/media/" + want["file"]:
                    return "трек %s: plays=%r url=%r" % (want["id"], t.get("plays"), t.get("url"))
            st, one = api.json("GET", "/api/tracks/104")
            if st != 200 or one.get("title") != "Экспресс-кофе":
                return "GET /api/tracks/104: %s %s" % (st, one)
            st, err = api.json("GET", "/api/tracks/999")
            if st != 404 or not isinstance(err, dict) or "error" not in err:
                return "неизвестный трек: статус %s, тело %s" % (st, err)
        ch.run(2, "список треков из seed, поля, один трек, 404", 8, c2, critical=True)

        def c3():
            cases = [("?q=" + quote("экспресс"), [103, 104, 108]), ("?q=" + quote("ЭКСПРЕСС"), [103, 104, 108]),
                     ("?q=" + quote("ЁЛОЧ"), [102]), ("?q=" + quote("ёжик"), [101]), ("?q=fox", [107]),
                     ("?genre=" + quote("рок"), [104, 105]), ("?q=" + quote("экспресс") + "&genre=" + quote("поп"), [103]),
                     ("?q=" + quote("нет такого"), []), ("?genre=" + quote("ро"), [])]
            for query, want in cases:
                got = ids(query)
                if got != want:
                    return "%s: ожидалось %s, получено %s" % (urllib.request.unquote(query), want, got)
        ch.run(3, "поиск без учёта регистра (русские буквы) и жанр работают вместе", 8, c3)

        def c5():
            with open(os.path.join(start, "media", "t03.wav"), "rb") as f:
                blob = f.read()
            size = len(blob)
            st, h, body = api.call("GET", "/media/t03.wav")
            if st != 200 or body != blob or "bytes" not in (h.get("Accept-Ranges") or ""):
                return "весь файл: статус %s, %d байт из %d, Accept-Ranges=%r" % (st, len(body), size, h.get("Accept-Ranges"))
            for rng, a, b in (("bytes=100-299", 100, 299), ("bytes=%d-" % (size - 50), size - 50, size - 1),
                              ("bytes=-64", size - 64, size - 1), ("bytes=0-0", 0, 0), ("bytes=10-%d" % (size + 500), 10, size - 1)):
                st, h, body = api.call("GET", "/media/t03.wav", headers={"Range": rng})
                want_cr = "bytes %d-%d/%d" % (a, b, size)
                if st != 206 or body != blob[a:b + 1] or (h.get("Content-Range") or "").strip() != want_cr:
                    return "Range %s: статус %s, %d байт, Content-Range=%r (ожидалось %r)" % (rng, st, len(body), h.get("Content-Range"), want_cr)
            st, h, body = api.call("GET", "/media/t03.wav", headers={"Range": "bytes=%d-" % (size + 10)})
            if st != 416:
                return "диапазон за пределами файла: статус %s" % st
            for path in ("/media/../server.py", "/media/%2e%2e/server.py", "/media/..%2fserver.py", "/media/%2e%2e%2fseed%2ftracks.json",
                         "/media/net-takogo.wav"):
                st, h, body = api.call("GET", path)
                if st == 200 and len(body) > 0:
                    return "%s отдан с кодом 200" % path
        ch.run(5, "звук: весь файл, диапазоны 206, 416, файлы вне media закрыты", 8, c5)

        def c6():
            st, r = api.json("POST", "/api/tracks/105/play")
            if st != 200 or r.get("plays") != 1 or r.get("id") != 105:
                return "первое прослушивание: %s %s" % (st, r)
            st, r = api.json("POST", "/api/tracks/999/play")
            if st != 404:
                return "прослушивание неизвестного трека: статус %s" % st
            before = plays_of(106)
            codes = []

            def hit():
                codes.append(api.json("POST", "/api/tracks/106/play")[0])
            threads = [threading.Thread(target=hit) for _ in range(30)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            after = plays_of(106)
            if codes.count(200) != 30 or after - before != 30:
                return "30 одновременных прослушиваний: успешных %d, счётчик вырос на %s" % (codes.count(200), after - before)
        ch.run(6, "счётчик прослушиваний, одновременные запросы не теряются", 8, c6)

        def c4():
            # к этому месту: 106 — 30 прослушиваний, 105 — 1; добавляем 103 и 104 по одному: равенство решает название
            for tid in (104, 103):
                api.json("POST", "/api/tracks/%d/play" % tid)
            got = ids("?sort=plays")[:4]
            if got != [106, 103, 105, 104]:
                names = {t["id"]: t["title"] for t in L2_TRACKS}
                return "sort=plays: ожидалось 106, затем по названию %s; получено %s" % ([names[i] for i in (103, 105, 104)], got)
            got = ids("?sort=title&genre=" + quote("рок"))
            if got != [105, 104]:
                return "sort=title в жанре «рок»: %s" % got
            got = ids("?sort=plays&q=" + quote("экспресс"))
            if got != [103, 104, 108]:
                return "sort=plays вместе с q: %s" % got
        ch.run(4, "сортировка по прослушиваниям и по названию", 6, c4)

        def c7():
            st, a = api.json("POST", "/api/users", {"name": "  Вера  "})
            if st != 201 or a.get("name") != "Вера" or not isinstance(a.get("id"), int):
                return "новый пользователь: %s %s" % (st, a)
            st, again = api.json("POST", "/api/users", {"name": "Вера"})
            if st != 200 or again.get("id") != a["id"]:
                return "повторный вход: %s %s (первый раз id %s)" % (st, again, a["id"])
            st, b = api.json("POST", "/api/users", {"name": "Глеб"})
            if st != 201 or b.get("id") == a["id"]:
                return "второй пользователь: %s %s" % (st, b)
            for bad in ({"name": ""}, {"name": "   "}, {"name": "я" * 31}, {}):
                st, r = api.json("POST", "/api/users", bad)
                if st != 400:
                    return "имя %r: статус %s" % (bad.get("name", "<нет>"), st)
            st, r = api.json("POST", "/api/users", {"name": "я" * 30})
            if st != 201:
                return "имя из 30 символов: статус %s" % st
        ch.run(7, "вход по имени: 201 и 200, обрезка, 400 на плохое имя", 6, c7)

        def new_user(name):
            st, u = api.json("POST", "/api/users", {"name": name})
            if st not in (200, 201) or not isinstance((u or {}).get("id"), int):
                raise RuntimeError("не удалось войти под именем %s: %s %s" % (name, st, u))
            return u["id"]

        def c8():
            a, b = new_user("Плейлисты-А"), new_user("Плейлисты-Б")
            for hdr in (None, 999999):
                st, r = api.json("GET", "/api/playlists", user=hdr)
                if st != 401:
                    return "плейлисты без верного пользователя (%s): статус %s" % (hdr, st)
            st, r = api.json("POST", "/api/playlists", {"title": "  "}, user=a)
            if st != 400:
                return "пустое название: статус %s" % st
            st, p1 = api.json("POST", "/api/playlists", {"title": "Дорога"}, user=a)
            st2, p2 = api.json("POST", "/api/playlists", {"title": "Работа"}, user=a)
            if st != 201 or st2 != 201 or p1.get("title") != "Дорога":
                return "создание: %s %s / %s %s" % (st, p1, st2, p2)
            for tid, want in ((107, 201), (102, 201), (104, 201), (102, 409), (999, 404)):
                st, r = api.json("POST", "/api/playlists/%d/tracks" % p1["id"], {"track_id": tid}, user=a)
                if st != want:
                    return "добавление трека %s: статус %s, ожидался %s" % (tid, st, want)
            st, one = api.json("GET", "/api/playlists/%d" % p1["id"], user=a)
            if st != 200 or [t.get("id") for t in one.get("tracks", [])] != [107, 102, 104] or one.get("title") != "Дорога":
                return "плейлист: %s, треки %s" % (st, [t.get("id") for t in (one or {}).get("tracks", [])])
            st, lst = api.json("GET", "/api/playlists", user=a)
            if st != 200 or [(x.get("title"), x.get("count")) for x in lst] != [("Дорога", 3), ("Работа", 0)]:
                return "список плейлистов: %s %s" % (st, lst)
            st, lst = api.json("GET", "/api/playlists", user=b)
            if st != 200 or lst != []:
                return "у другого пользователя видны чужие плейлисты: %s" % lst
            for method, path, body in (("GET", "/api/playlists/%d" % p1["id"], None),
                                       ("POST", "/api/playlists/%d/tracks" % p1["id"], {"track_id": 101}),
                                       ("DELETE", "/api/playlists/%d/tracks/107" % p1["id"], None)):
                st, r = api.json(method, path, body, user=b)
                if st != 403:
                    return "чужой плейлист, %s %s: статус %s" % (method, path, st)
            st, r = api.json("GET", "/api/playlists/999999", user=a)
            if st != 404:
                return "несуществующий плейлист: статус %s" % st
            st, r = api.json("DELETE", "/api/playlists/%d/tracks/102" % p1["id"], user=a)
            st2, r = api.json("DELETE", "/api/playlists/%d/tracks/102" % p1["id"], user=a)
            if st != 204 or st2 != 404:
                return "удаление из плейлиста: %s, повторное %s" % (st, st2)
        ch.run(8, "плейлисты: права, порядок, повтор, удаление", 10, c8)

        def c10():
            st, r = api.json("GET", "/api/tracks?q=" + quote("' OR 1=1 --"))
            if st != 200 or r != []:
                return "поиск со спецсимволами SQL: статус %s, записей %s" % (st, len(r) if isinstance(r, list) else r)
            st, r = api.json("GET", "/api/tracks?q=" + quote("%"))
            if st != 200 or r != []:
                return "поиск «%%»: статус %s, записей %s" % (st, len(r) if isinstance(r, list) else r)
            st, r = api.json("GET", "/api/net-takogo")
            if st != 404 or not isinstance(r, dict) or "error" not in r:
                return "неизвестный путь API: статус %s, тело %s" % (st, r)
            st, r = api.json("POST", "/api/users", raw=b"{name: oops")
            if st != 400:
                return "тело не JSON: статус %s" % st
            if len(tracks()) != len(L2_TRACKS):
                return "после плохих запросов список треков изменился"
        ch.run(10, "плохие запросы: спецсимволы в поиске, 404 и 400 в JSON", 5, c10)

        def c9():
            # Свои данные проверки: от исхода остальных она не зависит.
            uid = new_user("Сохранение")
            st, p = api.json("POST", "/api/playlists", {"title": "На потом"}, user=uid)
            if st != 201:
                return "не удалось создать плейлист: %s %s" % (st, p)
            for tid in (108, 101):
                api.json("POST", "/api/playlists/%d/tracks" % p["id"], {"track_id": tid}, user=uid)
            api.json("POST", "/api/tracks/101/play")
            before = tracks()
            st, pl_before = api.json("GET", "/api/playlists/%d" % p["id"], user=uid)
            if st != 200 or len(pl_before.get("tracks", [])) != 2:
                return "плейлист до перезапуска: %s %s" % (st, pl_before)
            server_stop()
            if not server_start():
                return "сервер не запустился повторно"
            after = tracks()
            if after != before:
                return "после перезапуска изменились треки или счётчики (было %d записей, стало %d)" % (len(before), len(after))
            st, again = api.json("POST", "/api/users", {"name": "Сохранение"})
            if st != 200 or again.get("id") != uid:
                return "пользователь не сохранился: %s %s" % (st, again)
            st, pl_after = api.json("GET", "/api/playlists/%d" % p["id"], user=uid)
            if st != 200 or pl_after != pl_before:
                return "плейлист не сохранился: %s %s" % (st, pl_after)
        ch.run(9, "данные сохраняются после перезапуска сервера", 8, c9)

        br = Browser(1280, 800)

        def rows():
            return br.js(L2_ROWS)

        def wait_titles(want, timeout=4.0):
            end = time.time() + timeout
            got = None
            while time.time() < end:
                got = sorted(r["title"] for r in rows())
                if got == sorted(want):
                    return None
                time.sleep(0.1)
            return "ожидались %s, на странице %s" % (sorted(want), got)

        def c11():
            br.goto(base + "/")
            bad = wait_titles([t["title"] for t in L2_TRACKS])
            if bad:
                return "список треков: " + bad
            by_id = {t["title"]: t for t in tracks()}
            for r in rows():
                t = by_id[r["title"]]
                if r["artist"] != t["artist"] or number_in(r["plays"]) != t["plays"]:
                    return "строка «%s»: исполнитель %r, прослушиваний %r (в API %s)" % (r["title"], r["artist"], r["plays"], t["plays"])
            opts = br.js("(() => { const e = __t('genre-filter')[0]; return e && e.tagName === 'SELECT' ? [...e.options].map((o) => o.value) : null; })()")
            if not opts or "all" not in opts or sorted(o for o in opts if o != "all") != sorted({t["genre"] for t in L2_TRACKS}):
                return "значения genre-filter: %s" % opts
            if not br.js("__set('search', 'ЭКСПРЕСС')"):
                return "нет поля search"
            bad = wait_titles(["Ночной экспресс", "Экспресс-кофе", "Письмо"])
            if bad:
                return "поиск: " + bad
            if not br.js("__pick('genre-filter', 'поп')"):
                return "в genre-filter нет жанра «поп»"
            bad = wait_titles(["Ночной экспресс"])
            if bad:
                return "поиск вместе с жанром: " + bad
            br.js("__set('search', '')")
            bad = wait_titles(["ёлочные огни", "Ночной экспресс", "Sunrise Drive"])
            if bad:
                return "жанр без поиска: " + bad
        ch.run(11, "страница: список из API, поиск и жанр вместе", 7, c11)

        def c12():
            br.goto(base + "/")
            if wait_titles([t["title"] for t in L2_TRACKS]):
                return "список треков не появился"
            before = plays_of(108)
            if not br.js(l2_click_in_row("Письмо", "track-play")):
                return "в строке трека нет кнопки track-play"
            if not br.eventually("(() => { const a = __t('player')[0]; return !!a && a.tagName === 'AUDIO' && (a.currentSrc || a.src || '').endsWith('/media/t08.wav'); })()", 4):
                return "player не получил адрес звука: %r" % br.js("(() => { const a = __t('player')[0]; return a ? (a.currentSrc || a.src) : null; })()")
            if not br.eventually("__t('now-playing').some((e) => __vis(e) && e.textContent.includes('Письмо'))", 3):
                return "now-playing не показывает название"
            end = time.time() + 4
            while time.time() < end and plays_of(108) != before + 1:
                time.sleep(0.1)
            if plays_of(108) != before + 1:
                return "прослушивание не засчитано ровно один раз: было %s, стало %s" % (before, plays_of(108))
            end = time.time() + 3
            shown = None
            while time.time() < end:
                shown = [r["plays"] for r in rows() if r["title"] == "Письмо"]
                if shown and number_in(shown[0]) == before + 1:
                    return None
                time.sleep(0.1)
            return "число в track-plays не обновилось: %s" % shown
        ch.run(12, "страница: трек включается, прослушивание засчитано и показано", 8, c12)

        def c13():
            br.goto(base + "/")
            name = "Зоя"
            if not br.js("__set('login-name', %s)" % json.dumps(name)):
                return "нет поля login-name"
            if not br.js("(() => { const b = __t('login-submit')[0]; if (!b) return false; b.click(); return true; })()"):
                return "нет кнопки login-submit"
            shown = "__t('current-user').some((e) => __vis(e) && e.textContent.includes(%s))" % json.dumps(name)
            if not br.eventually(shown, 4):
                return "current-user не показывает имя после входа"
            br.reload()
            if not br.eventually(shown, 4):
                return "вход не сохранился после перезагрузки"
            if wait_titles([t["title"] for t in L2_TRACKS]):
                return "после перезагрузки список треков не появился"
            if not br.js("__set('playlist-title', 'Вечер')"):
                return "нет поля playlist-title"
            if not br.js("(() => { const b = __t('playlist-create')[0]; if (!b) return false; b.click(); return true; })()"):
                return "нет кнопки playlist-create"
            item = "__t('playlist-item').find((e) => __vis(e) && e.textContent.includes('Вечер'))"
            if not br.eventually("!!" + item, 4):
                return "созданный плейлист не появился"
            br.js("%s.click()" % item)
            if not br.eventually("(() => { const e = %s; return !!e && e.getAttribute('aria-selected') === 'true'; })()" % item, 3):
                return "у выбранного плейлиста нет aria-selected=\"true\""
            if not br.js(l2_click_in_row("Тихая гавань", "track-add")):
                return "в строке трека нет кнопки track-add"
            if not br.eventually("__t('playlist-track').some((e) => __vis(e) && e.textContent.includes('Тихая гавань'))", 4):
                return "трек не появился в выбранном плейлисте"
            st, u = api.json("POST", "/api/users", {"name": name})
            st, lst = api.json("GET", "/api/playlists", user=u.get("id"))
            if [(x.get("title"), x.get("count")) for x in lst or []] != [("Вечер", 1)]:
                return "в базе у пользователя плейлисты: %s" % lst
        ch.run(13, "страница: вход сохраняется, плейлист создаётся, трек добавляется", 6, c13)

        def c14():
            br.size(360, 740)
            try:
                br.goto(base + "/")
                time.sleep(0.4)
                w = br.js("[document.documentElement.scrollWidth, document.documentElement.clientWidth]")
                if w[0] > w[1] + 1:
                    return "ширина содержимого %s при окне %s" % (w[0], w[1])
            finally:
                br.size(1280, 800)
            outside = [u for u in br.requests if not u.startswith((base, "data:", "about:", "blob:", "chrome"))]
            errs = [e for e in br.errors if "favicon" not in e]
            if outside:
                return "внешние запросы: %s" % outside[:3]
            if errs:
                return "ошибки на странице: %s" % [e[:160] for e in errs[:3]]
        ch.run(14, "360 пикселей без прокрутки, нет внешних запросов и ошибок", 4, c14)
    finally:
        if br:
            br.close()
        server_stop()
        shutil.rmtree(work, ignore_errors=True)
    ch.items.sort(key=lambda c: c["id"])
    return ch.result("l2")


# ---------------------------------------------------------------- уровень 3: редактор схем на холсте

L3_IDS = ["canvas", "tool-select", "tool-rect", "tool-ellipse", "tool-link", "fill-color", "snap", "to-front", "to-back",
          "undo", "redo", "zoom-level", "zoom-reset", "export-json", "import-json", "scene-json", "import-error",
          "export-svg", "svg-output"]
RED, GREEN, BLUE, BASE_FILL, WHITE, LINK = "#e53935", "#43a047", "#1e88e5", "#4a90d9", "#ffffff", "#222222"


def rgb(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def accept_l3(proj):
    ch = Checks()
    work = copy_project(proj)
    port = free_port()
    base = "http://127.0.0.1:%d" % port
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"], cwd=work,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    br = None
    R = [0, 0, 0, 0]   # положение холста на экране

    def fresh():
        """Пустая сцена: чистое хранилище, страница загружена заново."""
        br.goto(base + "/index.html")
        br.js("localStorage.clear()")
        br.reload()
        r = br.js("(() => { const c = __t('canvas')[0]; if (!c) return null; const r = c.getBoundingClientRect();"
                  " return [r.left, r.top, r.width, r.height]; })()")
        if not r:
            raise RuntimeError("нет элемента canvas")
        R[:] = r

    def P(x, y):
        return R[0] + x, R[1] + y

    def press(tid):
        if not br.js("(() => { const e = __t('%s')[0]; if (!e) return false; e.click(); return true; })()" % tid):
            raise RuntimeError("нет элемента " + tid)

    def text(tid):
        return (br.js("(() => { const e = __t('%s')[0]; return e ? (('value' in e && e.tagName !== 'BUTTON') ? e.value : e.textContent) : null; })()" % tid) or "").strip()

    def blur():
        br.js("document.activeElement && document.activeElement.blur && document.activeElement.blur()")

    def click(x, y, mods=()):
        br.click(*P(x, y), mods=mods)

    def drag(x1, y1, x2, y2, mods=()):
        a, b = P(x1, y1), P(x2, y2)
        br.drag(a[0], a[1], b[0], b[1], mods=mods)

    def deselect():
        press("tool-select")
        click(6, 494)   # левый нижний угол холста во всех сценах приёмки пуст

    def color(c):
        if not br.js("__set('fill-color', %s)" % json.dumps(c)):
            raise RuntimeError("нет элемента fill-color")
        blur()

    def draw(kind, x, y, w, h, fill=None):
        deselect()
        if fill:
            color(fill)
        press("tool-" + kind)
        drag(x, y, x + w, y + h)
        press("tool-select")              # возврат инструмента проверяется отдельно, остальные проверки от него не зависят

    def key(k, mods=()):
        blur()
        br.key(k, mods)

    def scene():
        press("export-json")
        raw = text("scene-json")
        try:
            data = json.loads(raw)
        except ValueError:
            raise RuntimeError("в scene-json не JSON: %r" % raw[:120])
        if not isinstance(data, dict) or not isinstance(data.get("shapes"), list) or not isinstance(data.get("links"), list):
            raise RuntimeError("в scene-json не сцена: %r" % raw[:120])
        return data

    def norm(data):
        """Сцена для сравнения: числа округлены, цвет в нижнем регистре."""
        return {"shapes": [[s.get("id"), s.get("type"), round(float(s.get("x", 0)), 1), round(float(s.get("y", 0)), 1),
                            round(float(s.get("w", 0)), 1), round(float(s.get("h", 0)), 1), str(s.get("fill", "")).lower()]
                           for s in data["shapes"]],
                "links": [[l.get("from"), l.get("to")] for l in data["links"]]}

    def geom(s):
        return "%s %s,%s %s×%s %s" % (s.get("type"), s.get("x"), s.get("y"), s.get("w"), s.get("h"), s.get("fill"))

    def is_shape(s, kind, x, y, w, h, fill=None, tol=1.0):
        try:
            ok = s.get("type") == kind and all(abs(float(s.get(k)) - v) <= tol for k, v in (("x", x), ("y", y), ("w", w), ("h", h)))
        except (TypeError, ValueError):
            return False
        return ok and (fill is None or str(s.get("fill", "")).lower() == fill)

    def expect_shapes(want, tol=1.0):
        """want — список (тип, x, y, w, h, цвет) в порядке снизу вверх."""
        got = scene()["shapes"]
        if len(got) != len(want) or not all(is_shape(s, *w, tol=tol) for s, w in zip(got, want)):
            return "в сцене %s, ожидалось %s" % ([geom(s) for s in got], ["%s %s,%s %s×%s %s" % w for w in want])

    def pixel(x, y):
        return br.pixel(*P(x, y))

    def expect_px(x, y, c, timeout=1.5, dark=False):
        want = rgb(c)
        end = time.time() + timeout
        got = None
        while True:
            got = pixel(x, y)
            if (all(v <= 110 for v in got) if dark else all(abs(a - b) <= 10 for a, b in zip(got, want))):
                return None
            if time.time() >= end:
                return "точка холста %s,%s: цвет #%02x%02x%02x, ожидался %s" % ((x, y) + tuple(got) + (c,))
            time.sleep(0.1)

    def first(*results):
        for r in results:
            if r:
                return r

    def pressed():
        return {t: br.js("(() => { const e = __t('tool-%s')[0]; return e ? e.getAttribute('aria-pressed') : null; })()" % t)
                for t in ("select", "rect", "ellipse", "link")}

    def disabled(tid):
        return br.js("(() => { const e = __t('%s')[0]; return e ? e.disabled === true : null; })()" % tid)

    def load_scene(data):
        if not br.js("__set('scene-json', %s)" % json.dumps(json.dumps(data))):
            raise RuntimeError("нет элемента scene-json")
        press("import-json")
        blur()

    try:
        wait_http(base + "/", srv)

        def c1():
            st, ctype, body = http_get(base + "/index.html")
            if st != 200 or "text/html" not in ctype or len(body) < 200:
                return "index.html: статус %s, тип %s, %d байт" % (st, ctype, len(body))
        ch.run(1, "index.html отвечает 200, text/html", 2, c1, critical=True)

        br = Browser(1280, 800)

        def c2():
            fresh()
            missing = [t for t in L3_IDS if not br.js("__t('%s').length === 1" % t)]
            if missing:
                return "нет элементов или их несколько: %s" % missing
            if br.js("__t('canvas')[0].tagName") != "CANVAS" or R[2] < 800 or R[3] < 500:
                return "холст: %s, %s×%s" % (br.js("__t('canvas')[0].tagName"), R[2], R[3])
            if pressed() != {"select": "true", "rect": "false", "ellipse": "false", "link": "false"}:
                return "инструменты при запуске: %s" % pressed()
            if text("zoom-level") != "100%" or text("fill-color").lower() != BASE_FILL:
                return "масштаб %r, цвет %r" % (text("zoom-level"), text("fill-color"))
            if disabled("undo") is not True or disabled("redo") is not True:
                return "undo и redo при запуске должны быть недоступны"
            return expect_px(400, 250, WHITE)
        ch.run(2, "все элементы на месте, холст не меньше 800×500, начальное состояние", 4, c2, critical=True)

        def c3():
            fresh()
            press("tool-rect")
            drag(100, 80, 260, 170)
            err = expect_shapes([("rect", 100, 80, 160, 90, BASE_FILL)])
            if err:
                return err
            if scene()["links"]:
                return "в новой сцене есть связи"
            press("tool-rect")
            drag(500, 300, 400, 220)          # тянем справа налево и снизу вверх
            err = expect_shapes([("rect", 100, 80, 160, 90, BASE_FILL), ("rect", 400, 220, 100, 80, BASE_FILL)])
            if err:
                return err
            deselect()
            return first(expect_px(180, 125, BASE_FILL), expect_px(450, 260, BASE_FILL), expect_px(300, 125, WHITE),
                         expect_px(92, 125, WHITE), expect_px(180, 180, WHITE))
        ch.run(3, "прямоугольник: создаётся протягиванием, размеры точные, нарисован на холсте", 7, c3, critical=True)

        def c4():
            fresh()
            draw("ellipse", 300, 100, 200, 120, RED)
            err = expect_shapes([("ellipse", 300, 100, 200, 120, RED)])
            if err:
                return err
            deselect()
            err = first(expect_px(400, 160, RED), expect_px(310, 160, RED), expect_px(400, 108, RED),
                        expect_px(308, 106, WHITE), expect_px(492, 214, WHITE))
            if err:
                return "эллипс нарисован не эллипсом: " + err
            click(308, 106)                   # угол описанного прямоугольника: эллипса тут нет
            key("Delete")
            if len(scene()["shapes"]) != 1:
                return "клик в угол описанного прямоугольника выделил эллипс"
            click(400, 160)
            key("Delete")
            if scene()["shapes"]:
                return "клик по эллипсу и Delete не удалили его"
        ch.run(4, "эллипс: размеры, настоящая форма на холсте и при выборе", 6, c4)

        def c5():
            fresh()
            press("tool-rect")
            drag(100, 100, 103, 160)
            press("tool-ellipse")
            drag(200, 100, 260, 104)
            if scene()["shapes"]:
                return "фигура уже 5 создалась: %s" % [geom(s) for s in scene()["shapes"]]
            press("tool-ellipse")
            if pressed() != {"select": "false", "rect": "false", "ellipse": "true", "link": "false"}:
                return "после выбора эллипса: %s" % pressed()
            drag(200, 100, 300, 180)
            if pressed() != {"select": "true", "rect": "false", "ellipse": "false", "link": "false"}:
                return "после создания фигуры: %s" % pressed()
            return expect_shapes([("ellipse", 200, 100, 100, 80, BASE_FILL)])
        ch.run(5, "слишком маленькая фигура не создаётся; инструмент возвращается к выбору", 3, c5)

        def c6():
            fresh()
            draw("rect", 100, 100, 100, 80)
            draw("rect", 300, 100, 100, 80, GREEN)
            err = expect_shapes([("rect", 100, 100, 100, 80, BASE_FILL), ("rect", 300, 100, 100, 80, GREEN)])
            if err:
                return err
            color(RED)                         # выделена вторая фигура
            err = expect_shapes([("rect", 100, 100, 100, 80, BASE_FILL), ("rect", 300, 100, 100, 80, RED)])
            if err:
                return "перекраска выделенной: " + err
            deselect()
            return first(expect_px(350, 140, RED), expect_px(150, 140, BASE_FILL))
        ch.run(6, "цвет заливки: у новой фигуры и перекраска выделенной", 5, c6)

        def abc():
            draw("rect", 100, 100, 100, 80, RED)
            draw("rect", 300, 100, 100, 80, GREEN)
            draw("rect", 500, 100, 100, 80, BLUE)
            deselect()

        def c7():
            fresh()
            abc()
            drag(150, 140, 190, 200)
            err = expect_shapes([("rect", 140, 160, 100, 80, RED), ("rect", 300, 100, 100, 80, GREEN), ("rect", 500, 100, 100, 80, BLUE)])
            if err:
                return "перемещение: " + err
            err = first(expect_px(190, 200, RED), expect_px(110, 110, WHITE))
            if err:
                return err
            click(350, 140)
            click(550, 140, mods=("shift",))
            drag(350, 140, 350, 240, mods=())
            err = expect_shapes([("rect", 140, 160, 100, 80, RED), ("rect", 300, 200, 100, 80, GREEN), ("rect", 500, 200, 100, 80, BLUE)])
            if err:
                return "перемещение двух выделенных: " + err
            deselect()
            key("Delete")
            if len(scene()["shapes"]) != 3:
                return "после клика по пустому месту Delete что-то удалил"
            click(350, 240)
            click(550, 240, mods=("shift",))
            click(550, 240, mods=("shift",))   # второй Shift+клик убирает фигуру из выделения
            key("Delete")
            return expect_shapes([("rect", 140, 160, 100, 80, RED), ("rect", 500, 200, 100, 80, BLUE)])
        ch.run(7, "выбор и перемещение: одна фигура, несколько с Shift, снятие выделения", 7, c7)

        def c8():
            fresh()
            press("snap")
            draw("rect", 103, 98, 144, 105, RED)
            err = expect_shapes([("rect", 100, 100, 150, 100, RED)], tol=0.01)
            if err:
                return "создание с сеткой: " + err
            drag(170, 150, 193, 168)
            err = expect_shapes([("rect", 120, 120, 150, 100, RED)], tol=0.01)
            if err:
                return "перемещение с сеткой: " + err
            press("snap")
            drag(190, 170, 193, 174)
            err = expect_shapes([("rect", 123, 124, 150, 100, RED)])
            if err:
                return "перемещение без сетки: " + err
        ch.run(8, "сетка: округление до 10 при создании и перемещении", 4, c8)

        def c9():
            fresh()
            draw("rect", 100, 100, 120, 80, RED)
            drag(220, 180, 300, 240)
            err = expect_shapes([("rect", 100, 100, 200, 140, RED)])
            if err:
                return "ручка размера: " + err
            err = expect_px(290, 228, RED)
            if err:
                return err
            drag(300, 240, 50, 50)
            return expect_shapes([("rect", 100, 100, 5, 5, RED)])
        ch.run(9, "размер: ручка в правом нижнем углу, не меньше 5", 5, c9)

        def c10():
            fresh()
            draw("rect", 100, 100, 200, 150, RED)
            draw("rect", 200, 150, 200, 150, GREEN)
            deselect()
            err = expect_px(250, 200, GREEN)
            if err:
                return "верхняя фигура должна закрывать нижнюю: " + err
            click(250, 200)
            press("to-back")
            deselect()
            err = first(expect_shapes([("rect", 200, 150, 200, 150, GREEN), ("rect", 100, 100, 200, 150, RED)]), expect_px(250, 200, RED))
            if err:
                return "to-back: " + err
            click(380, 280)
            press("to-front")
            deselect()
            err = first(expect_shapes([("rect", 100, 100, 200, 150, RED), ("rect", 200, 150, 200, 150, GREEN)]), expect_px(250, 200, GREEN))
            if err:
                return "to-front: " + err
            click(250, 200)                    # в пересечении выбирается верхняя
            key("Delete")
            return expect_shapes([("rect", 100, 100, 200, 150, RED)])
        ch.run(10, "порядок фигур: на холсте, при выборе, to-front и to-back", 6, c10)

        def link(x1, y1, x2, y2):
            press("tool-link")
            drag(x1, y1, x2, y2)

        def c11():
            fresh()
            draw("rect", 100, 100, 100, 100, RED)
            draw("rect", 400, 100, 100, 100, GREEN)
            deselect()
            link(150, 150, 450, 150)
            sc = scene()
            ids = [s.get("id") for s in sc["shapes"]]
            if [[l.get("from"), l.get("to")] for l in sc["links"]] != [ids]:
                return "связи %s, ожидалась одна от %s к %s" % (sc["links"], ids[0], ids[1])
            if pressed().get("select") != "true":
                return "после связи инструмент не вернулся к выбору: %s" % pressed()
            err = first(expect_px(300, 150, LINK, dark=True), expect_px(300, 138, WHITE), expect_px(150, 150, RED))
            if err:
                return "связь на холсте: " + err
            link(450, 150, 150, 150)           # та же пара в обратную сторону
            link(150, 150, 180, 180)           # сама с собой
            link(150, 150, 300, 400)           # в пустое место
            if len(scene()["links"]) != 1:
                return "лишние связи: %s" % scene()["links"]
            press("tool-select")
            drag(450, 150, 450, 350)
            deselect()
            return first(expect_px(300, 250, LINK, dark=True), expect_px(300, 150, WHITE))
        ch.run(11, "связи: создание, без повторов и петель, идут за фигурой", 6, c11)

        def c12():
            fresh()
            abc()
            link(150, 140, 350, 140)
            link(350, 140, 550, 140)
            if len(scene()["links"]) != 2:
                return "связей %d, ожидалось 2" % len(scene()["links"])
            press("tool-select")
            click(350, 140)
            key("Delete")
            sc = scene()
            if sc["links"] or expect_shapes([("rect", 100, 100, 100, 80, RED), ("rect", 500, 100, 100, 80, BLUE)]):
                return "после удаления средней фигуры: фигуры %s, связи %s" % ([geom(s) for s in sc["shapes"]], sc["links"])
            click(550, 140)
            br.js("__t('scene-json')[0].focus()")
            br.key("Delete")                   # курсор в поле ввода: фигура остаётся
            if len(scene()["shapes"]) != 2:
                return "Delete в поле ввода удалил фигуру"
            click(150, 140)
            key("Backspace")
            return expect_shapes([("rect", 500, 100, 100, 80, BLUE)])
        ch.run(12, "удаление: Delete и Backspace, вместе со связями, не из поля ввода", 4, c12)

        def c13():
            fresh()
            steps = [norm(scene())]
            draw("rect", 100, 100, 100, 100, RED)
            steps.append(norm(scene()))
            drag(150, 150, 200, 250)
            steps.append(norm(scene()))
            color(GREEN)
            steps.append(norm(scene()))
            draw("ellipse", 400, 100, 120, 100, BLUE)
            steps.append(norm(scene()))
            link(200, 250, 460, 150)
            steps.append(norm(scene()))
            press("tool-select")
            click(460, 150)
            key("Delete")
            steps.append(norm(scene()))
            same = [i for i in range(1, len(steps)) if steps[i] == steps[i - 1]]
            if same:
                return "действие %d не изменило сцену: %s" % (same[0], steps[same[0]])
            for i in range(len(steps) - 2, -1, -1):
                if disabled("undo"):
                    return "undo недоступна, хотя осталось отменить шагов: %d" % (i + 1)
                if i % 2:
                    press("undo")
                else:
                    key("z", mods=("ctrl",))
                if norm(scene()) != steps[i]:
                    return "после отмены до шага %d сцена %s, ожидалась %s" % (i, norm(scene()), steps[i])
            if disabled("undo") is not True or disabled("redo") is not False:
                return "в начале истории undo должна быть недоступна, redo — доступна"
            for i in range(1, len(steps)):
                if i % 2:
                    press("redo")
                else:
                    key("y", mods=("ctrl",))
                if norm(scene()) != steps[i]:
                    return "после возврата к шагу %d сцена %s, ожидалась %s" % (i, norm(scene()), steps[i])
            if disabled("redo") is not True:
                return "в конце истории redo должна быть недоступна"
            press("undo")
            press("undo")
            draw("rect", 600, 300, 80, 60, RED)
            after = norm(scene())
            if disabled("redo") is not True:
                return "новое действие после отмены должно стирать возврат"
            key("y", mods=("ctrl",))
            if norm(scene()) != after:
                return "Ctrl+Y после нового действия изменил сцену"
        ch.run(13, "отмена и возврат: шесть действий по шагам, кнопками и клавишами", 8, c13)

        def cam_px(cam, wx, wy):
            return wx * cam[0] + cam[1], wy * cam[0] + cam[2]

        def zoom_at(cam, sx, sy, up=True):
            s = min(4.0, max(0.25, cam[0] * (1.1 if up else 1 / 1.1)))
            wx, wy = (sx - cam[1]) / cam[0], (sy - cam[2]) / cam[0]
            br.wheel(*P(sx, sy), dy=-100 if up else 100)
            return [s, sx - wx * s, sy - wy * s]

        def edges(cam, x, y, w, h, c):
            """Края фигуры на экране при данной камере: внутри цвет фигуры, снаружи фон."""
            l, t = cam_px(cam, x, y)
            r, b = cam_px(cam, x + w, y + h)
            my = (t + b) / 2
            return first(expect_px(l + 4, my, c), expect_px(l - 5, my, WHITE), expect_px(r - 4, my, c), expect_px(r + 5, my, WHITE),
                         expect_px((l + r) / 2, t + 4, c), expect_px((l + r) / 2, t - 5, WHITE))

        def c14():
            fresh()
            draw("rect", 200, 150, 100, 100, RED)
            deselect()
            cam = zoom_at([1.0, 0.0, 0.0], 250, 200)
            if text("zoom-level") != "110%":
                return "после одного шага колеса масштаб %r" % text("zoom-level")
            err = edges(cam, 200, 150, 100, 100, RED)
            if err:
                return "масштаб 110% у курсора: " + err
            cam = zoom_at(cam, 600, 400)
            if text("zoom-level") != "121%":
                return "после двух шагов колеса масштаб %r" % text("zoom-level")
            err = edges(cam, 200, 150, 100, 100, RED)
            if err:
                return "масштаб 121% у другой точки: " + err
            if expect_shapes([("rect", 200, 150, 100, 100, RED)]):
                return "масштаб изменил координаты фигуры"
            for _ in range(20):
                cam = zoom_at(cam, 400, 300)
            if text("zoom-level") != "400%":
                return "верхний предел масштаба: %r" % text("zoom-level")
            for _ in range(40):
                cam = zoom_at(cam, 400, 300, up=False)
            if text("zoom-level") != "25%":
                return "нижний предел масштаба: %r" % text("zoom-level")
            press("zoom-reset")
            if text("zoom-level") != "100%":
                return "zoom-reset: %r" % text("zoom-level")
            return edges([1.0, 0.0, 0.0], 200, 150, 100, 100, RED)
        ch.run(14, "масштаб колесом у курсора, пределы 25–400%, сброс", 6, c14)

        def c15():
            fresh()
            draw("rect", 200, 150, 100, 100, RED)
            deselect()
            drag(600, 400, 650, 430)           # пустое место: сдвиг камеры
            cam = [1.0, 50.0, 30.0]
            err = edges(cam, 200, 150, 100, 100, RED)
            if err:
                return "сдвиг камеры: " + err
            if expect_shapes([("rect", 200, 150, 100, 100, RED)]):
                return "сдвиг камеры изменил координаты фигуры"
            cam = zoom_at(cam, 400, 300)
            color(GREEN)
            press("tool-rect")
            drag(500, 100, 610, 210)
            press("tool-select")
            wx, wy = (500 - cam[1]) / cam[0], (100 - cam[2]) / cam[0]
            err = expect_shapes([("rect", 200, 150, 100, 100, RED), ("rect", wx, wy, 100, 100, GREEN)])
            if err:
                return "создание при масштабе и сдвиге: " + err
            ax, ay = cam_px(cam, 250, 200)
            drag(ax, ay, ax + 55, ay)          # 55 пикселей экрана при 110% — 50 единиц мира
            err = expect_shapes([("rect", 250, 150, 100, 100, RED), ("rect", wx, wy, 100, 100, GREEN)])
            if err:
                return "перемещение при масштабе: " + err
            press("zoom-reset")
            return first(edges([1.0, 0.0, 0.0], wx, wy, 100, 100, GREEN), edges([1.0, 0.0, 0.0], 250, 150, 100, 100, RED))
        ch.run(15, "сдвиг камеры; создание и перемещение при масштабе и сдвиге", 6, c15)

        def c16():
            fresh()
            draw("rect", 100, 100, 120, 80, RED)
            draw("ellipse", 400, 100, 100, 100, GREEN)
            deselect()
            link(160, 140, 450, 150)
            br.wheel(*P(300, 200), dy=-100)
            before = norm(scene())
            if len(before["shapes"]) != 2 or len(before["links"]) != 1:
                return "сцена перед перезагрузкой: %s" % before
            br.reload()
            if norm(scene()) != before:
                return "после перезагрузки сцена %s, была %s" % (norm(scene()), before)
            if text("zoom-level") != "100%":
                return "после перезагрузки масштаб %r" % text("zoom-level")
            return first(expect_px(160, 140, RED), expect_px(450, 150, GREEN), expect_px(300, 145, LINK, dark=True))
        ch.run(16, "сцена сохраняется после перезагрузки, камера сбрасывается", 4, c16)

        def c17():
            import xml.etree.ElementTree as ET
            fresh()
            draw("rect", 100, 100, 120, 80, RED)
            draw("ellipse", 300, 120, 100, 60, GREEN)
            deselect()
            link(160, 140, 350, 150)
            press("tool-select")
            click(350, 150)
            press("to-back")                   # порядок: эллипс, прямоугольник
            press("export-svg")
            raw = text("svg-output")
            try:
                root = ET.fromstring(raw)
            except ET.ParseError as e:
                return "svg-output не разбирается как XML: %s" % e
            if root.tag.split("}")[-1] != "svg":
                return "корневой элемент %s" % root.tag

            def num(e, k):
                try:
                    return float(e.get(k))
                except (TypeError, ValueError):
                    return None
            items = []
            for e in root.iter():
                tag = e.tag.split("}")[-1]
                if tag == "line":
                    items.append(("line", [num(e, k) for k in ("x1", "y1", "x2", "y2")], (e.get("stroke") or "").lower()))
                elif tag == "rect" and None not in [num(e, k) for k in ("x", "y", "width", "height")]:
                    items.append(("rect", [num(e, k) for k in ("x", "y", "width", "height")], (e.get("fill") or "").lower()))
                elif tag == "ellipse":
                    items.append(("ellipse", [num(e, k) for k in ("cx", "cy", "rx", "ry")], (e.get("fill") or "").lower()))
            want = [("line", [160, 140, 350, 150], LINK), ("ellipse", [350, 150, 50, 30], GREEN), ("rect", [100, 100, 120, 80], RED)]
            if len(items) != 3:
                return "в SVG элементов %d: %s" % (len(items), items)
            for got, w in zip(items, want):
                if got[0] != w[0] or got[2] != w[2] or None in got[1] or any(abs(a - b) > 1 for a, b in zip(got[1], w[1])):
                    return "в SVG %s, ожидалось %s" % (items, want)
        ch.run(17, "выгрузка SVG: связи, затем фигуры снизу вверх, верные размеры", 5, c17)

        example = {"shapes": [{"id": 3, "type": "rect", "x": 100, "y": 80, "w": 160, "h": 90, "fill": BASE_FILL},
                              {"id": 7, "type": "ellipse", "x": 360, "y": 55, "w": 140, "h": 140, "fill": RED}],
                   "links": [{"from": 3, "to": 7}]}

        def c18():
            fresh()
            load_scene(example)
            if norm(scene()) != norm(example):
                return "после загрузки сцена %s" % norm(scene())
            if text("import-error"):
                return "после удачной загрузки import-error не пуст: %r" % text("import-error")
            err = first(expect_px(180, 125, BASE_FILL), expect_px(430, 125, RED), expect_px(310, 125, LINK, dark=True), expect_px(310, 112, WHITE))
            if err:
                return err
            press("undo")
            if scene()["shapes"]:
                return "загрузка сцены должна отменяться одним шагом"
            press("redo")
            if norm(scene()) != norm(example):
                return "возврат загрузки: %s" % norm(scene())

            def broken(**patch):
                d = json.loads(json.dumps(example))
                d["shapes"][1].update(patch)
                return d
            bad = [("не JSON", "{не json"), ("shapes не массив", {"shapes": 5, "links": []}), ("нет links", {"shapes": []}),
                   ("неизвестный тип", broken(type="star")), ("отрицательная ширина", broken(w=-5)),
                   ("ширина строкой", broken(w="140")), ("повтор id", broken(id=3)),
                   ("связь с несуществующей фигурой", dict(example, links=[{"from": 3, "to": 99}]))]
            for name, data in bad:
                if isinstance(data, str):
                    br.js("__set('scene-json', %s)" % json.dumps(data))
                    press("import-json")
                    blur()
                else:
                    load_scene(data)
                if not text("import-error") or not br.js("__vis(__t('import-error')[0])"):
                    return "%s: нет сообщения в import-error" % name
                if norm(scene()) != norm(example):
                    return "%s: сцена изменилась" % name
            load_scene(example)
            if text("import-error"):
                return "после удачной загрузки сообщение об ошибке осталось"
        ch.run(18, "загрузка сцены: замена, один шаг истории, отказ на неверных данных", 5, c18)

        def c19():
            fresh()
            shapes = [{"id": i + 1, "type": "ellipse" if i % 2 else "rect", "x": 30 + (i % 50) * 15, "y": 30 + (i // 50) * 11,
                       "w": 12, "h": 8, "fill": [RED, GREEN, BLUE][i % 3]} for i in range(1999)]
            shapes.append({"id": 2000, "type": "rect", "x": 300, "y": 300, "w": 120, "h": 80, "fill": BASE_FILL})
            load_scene({"shapes": shapes, "links": [{"from": i + 1, "to": i + 2} for i in range(0, 300)]})
            if len(scene()["shapes"]) != 2000:
                return "сцена из 2000 фигур не загрузилась: %d" % len(scene()["shapes"])
            br.js("window.__f = []; (function t(ts) { window.__f.push(ts); requestAnimationFrame(t); })(performance.now()); true")
            time.sleep(0.3)
            t0 = br.js("performance.now()")
            a, b = P(360, 340), P(560, 400)
            br.drag(a[0], a[1], b[0], b[1], steps=40, pause=0.016)
            t1 = br.js("performance.now()")
            fr = [t for t in br.js("window.__f") if t0 <= t <= t1]
            gaps = sorted(y - x for x, y in zip(fr, fr[1:]))
            if len(gaps) < 5:
                return "за %d мс перемещения отрисовано кадров: %d" % (t1 - t0, len(fr))
            median, worst = gaps[len(gaps) // 2], gaps[-1]
            if median > 50 or worst > 250:
                return "кадры при перемещении: медиана %.0f мс, худший %.0f мс" % (median, worst)
            got = scene()["shapes"][-1]
            if not is_shape(got, "rect", 500, 360, 120, 80, BASE_FILL):
                return "фигура после перемещения: %s" % geom(got)
            return expect_px(560, 400, BASE_FILL)
        ch.run(19, "2000 фигур: перемещение без рывков", 4, c19)

        def c20():
            outside = [u for u in br.requests if not u.startswith((base, "data:", "about:", "blob:", "chrome"))]
            errs = [e for e in br.errors if "favicon" not in e]
            if outside:
                return "внешние запросы: %s" % outside[:3]
            if errs:
                return "ошибки на странице: %s" % [e[:160] for e in errs[:3]]
        ch.run(20, "нет внешних запросов и ошибок на странице", 3, c20)
    finally:
        if br:
            br.close()
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
        shutil.rmtree(work, ignore_errors=True)
    return ch.result("l3")


LEVELS = {"l1": accept_l1, "l2": accept_l2, "l3": accept_l3}


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Приёмка проектов сравнения обвязок")
    ap.add_argument("level", choices=sorted(LEVELS))
    ap.add_argument("project")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = LEVELS[a.level](os.path.abspath(a.project))
    for c in res["checks"]:
        print("  %s %2d %-62s %2d%s%s" % ("ok  " if c["passed"] else "СБОЙ", c["id"], c["name"][:62], c["points"],
                                         " К" if c["critical"] else "  ", ("  — " + c["detail"][:200]) if c["detail"] else ""))
    print("%s: %d из %d, критические %s — %s" % (res["level"], res["score"], res["max"],
                                               "пройдены" if res["critical_ok"] else "НЕ пройдены", "СДАНО" if res["passed"] else "не сдано"))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
