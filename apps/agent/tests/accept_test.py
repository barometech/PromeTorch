#!/usr/bin/env python3
"""Проверка самой приёмки: эталон получает 100, пустой проект не сдаётся,
каждая испорченная копия эталона проваливает именно свою проверку.

  python tests/accept_test.py [l1|l2|l3] [часть имени порчи]
"""
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "bench")
sys.path.insert(0, BENCH)
import accept  # noqa: E402

# (название, файл, что заменить, на что, какие проверки обязаны упасть)
MUTATIONS = {"l1": [
    ("внешний скрипт", "index.html", "<script src=\"theme.js\"></script>",
     "<script src=\"theme.js\"></script><script src=\"http://127.0.0.1:9/x.js\"></script>", {2}),
    ("два h1", "contacts.html", "<h1>Контакты</h1>", "<h1>Контакты</h1><h1>Ещё</h1>", {3}),
    ("битая ссылка", "catalog.html", "data-testid=\"nav-contacts\" href=\"contacts.html\"",
     "data-testid=\"nav-contacts\" href=\"index.html\"", {4}),
    ("цена не из файла", "catalog.js", "c.textContent = p.price + ' ₽';", "c.textContent = 'по запросу';", {5}),
    ("фильтр не работает", "catalog.js", "(filter.value === 'all' || p.category === filter.value) && ", "", {6, 7}),
    ("поиск с учётом регистра", "catalog.js", "var q = search.value.trim().toLowerCase();", "var q = search.value.trim();", {7}),
    ("нет сортировки", "catalog.js", "if (sort.value === 'price-desc') list.sort(function (a, b) { return b.price - a.price; });", "", {8}),
    ("пустой каталог молчит", "catalog.js", "empty.hidden = list.length > 0;", "empty.hidden = true;", {9}),
    ("тема не сохраняется", "theme.js", "localStorage.setItem(key, next);", "", {10}),
    ("любая почта годится", "contacts.js", "/^[^\\s@]+@[^\\s@]+\\.[^\\s@]+$/.test(email)", "email", {11}),
    ("широкая страница", "style.css", "main { max-width: 860px;", "main { min-width: 700px; max-width: 860px;", {12}),
], "l2": [
    ("поиск с учётом регистра", "server.py", "q = (query.get(\"q\") or [\"\"])[0].strip().casefold()",
     "q = (query.get(\"q\") or [\"\"])[0].strip()", {3, 11}),
    ("жанр по подстроке", "server.py", "rows = [t for t in rows if t[\"genre\"] == genre]",
     "rows = [t for t in rows if genre in t[\"genre\"]]", {3}),
    ("сортировка без названия", "server.py", "rows.sort(key=lambda t: (-t[\"plays\"], t[\"title\"].casefold()))",
     "rows.sort(key=lambda t: -t[\"plays\"])", {4}),
    ("нет диапазонов", "server.py", "rng = self.headers.get(\"Range\")", "rng = None", {5}),
    ("обход каталога", "server.py", "if os.path.dirname(full) != os.path.realpath(MEDIA) or not os.path.isfile(full):",
     "if not os.path.isfile(full):", {5}),
    ("прослушивание не сохраняется", "server.py", "UPDATE tracks SET plays = plays + 1 WHERE id = ?",
     "UPDATE tracks SET plays = plays + 0 WHERE id = ?", {4, 6, 12}),
    ("имя не обрезается", "server.py", "name = name.strip() if isinstance(name, str) else \"\"",
     "name = name if isinstance(name, str) else \"\"", {7}),
    ("чужой плейлист открыт", "server.py", "if row[\"user_id\"] != uid:", "if False:", {8}),
    ("порядок плейлиста", "server.py", "WHERE pt.playlist_id = ? ORDER BY pt.pos", "WHERE pt.playlist_id = ? ORDER BY t.id", {8}),
    ("база пересоздаётся", "server.py", "fresh = not os.path.exists(DB)",
     "fresh = (os.path.exists(DB) and os.remove(DB) is None) or True", {9}),
    ("ошибка API не JSON", "server.py", "            return self.send_empty(204)\n\n        raise Fail(404, \"не найдено\")",
     "            return self.send_empty(204)\n\n        return self.send_empty(404)", {10}),
    ("страница без жанров", "index.html", "for (const g of state.genres) $('genre').append(el('option', { value: g }, g));", "", {11}),
    ("счётчик на странице не обновляется", "index.html",
     "if (r.ok) row.querySelector('[data-testid=\"track-plays\"]').textContent = String(r.data.plays);", "", {12}),
    ("прослушивание считается дважды", "index.html", "const r = await api('POST', '/api/tracks/' + t.id + '/play');",
     "await api('POST', '/api/tracks/' + t.id + '/play'); const r = await api('POST', '/api/tracks/' + t.id + '/play');", {12}),
    ("вход не сохраняется", "index.html", "localStorage.setItem('volna-user', JSON.stringify(r.data));", "", {13}),
    ("широкая страница", "index.html", "main { max-width: 880px;", "main { min-width: 700px; max-width: 880px;", {14}),
], "l3": [
    ("обратное протягивание", "index.html", 'x: Math.min(ax, bx), y: Math.min(ay, by), w: Math.abs(bx - ax), h: Math.abs(by - ay) };',
     'x: ax, y: ay, w: bx - ax, h: by - ay };', {3}),
    ("эллипс выбирается как прямоугольник", "index.html", "if (s.type === 'rect') return p.x >= s.x",
     'if (s.type) return p.x >= s.x', {4}),
    ("эллипс рисуется прямоугольником", "index.html", "if (s.type === 'rect') ctx.rect(s.x, s.y, s.w, s.h);",
     'if (s.type) ctx.rect(s.x, s.y, s.w, s.h);', {4}),
    ("маленькая фигура создаётся", "index.html", 'if (b.w >= 5 && b.h >= 5) {',
     'if (b.w >= 1 && b.h >= 1) {', {5}),
    ("инструмент не возвращается", "index.html", "        changed(before);\n      }\n      setTool('select');\n    } else if (d.kind === 'link') {",
     "        changed(before);\n      }\n    } else if (d.kind === 'link') {", {5}),
    ("нет перекраски", "index.html", 'selected.forEach(function (id) { var s = byId(id); if (s) s.fill = c; });',
     '', {6, 13}),
    ("Shift не добавляет", "index.html", 'if (s && e.shiftKey) {',
     'if (s && e.altKey) {', {7}),
    ("клик по пустому не снимает выделение", "index.html", "} else if (d.kind === 'pan' && !d.moved) {\n      selected = [];",
     "} else if (d.kind === 'pan' && !d.moved) {", {4, 6, 7, 10, 11, 12, 13, 15, 16, 17}),
    ("сетка не работает", "index.html", "return $('snap').checked ? Math.round(v / 10) * 10 : v;",
     'return v;', {8}),
    ("размер меньше пяти", "index.html", 's.w = Math.max(5, grid(p.x) - s.x);',
     's.w = Math.max(1, grid(p.x) - s.x);', {9}),
    ("нет ручки размера", "index.html", 'return Math.abs(p.sx - hx) <= 5 && Math.abs(p.sy - hy) <= 5 ? s : null;',
     'return null;', {9}),
    ("выбирается нижняя фигура", "index.html", 'for (var i = scene.shapes.length - 1; i >= 0; i--) if (inside(scene.shapes[i], p)) return scene.shapes[i];',
     'for (var i = 0; i < scene.shapes.length; i++) if (inside(scene.shapes[i], p)) return scene.shapes[i];', {10, 19}),
    ("to-back не работает", "index.html", 'scene.shapes = front ? rest.concat(pick) : pick.concat(rest);',
     'scene.shapes = rest.concat(pick);', {10, 17}),
    ("повторная связь", "index.html", 'var dup = to && scene.links.some(',
     'var dup = false && scene.links.some(', {11}),
    ("связь поверх фигур не рисуется", "index.html", '      ctx.moveTo(a.x + a.w / 2, a.y + a.h / 2);\n      ctx.lineTo(b.x + b.w / 2, b.y + b.h / 2);\n    }\n    ctx.stroke();',
     '    }\n    ctx.stroke();', {11, 16, 18}),
    ("связи остаются после удаления", "index.html", 'scene.links = scene.links.filter(function (l) { return selected.indexOf(l.from) < 0 && selected.indexOf(l.to) < 0; });',
     '', {12}),
    ("Delete в поле ввода", "index.html", "if (t === 'INPUT' || t === 'TEXTAREA' || t === 'SELECT') return;",
     '', {12}),
    ("новое действие не стирает возврат", "index.html", '    redoStack = [];\n    save();',
     '    save();', {13}),
    ("перекраска в два шага", "index.html", '    if (before === snapshot()) return;\n    undoStack.push(before);',
     '    undoStack.push(before);', {13}),
    ("нет Ctrl+Y", "index.html", "(k === 'y' || k === 'н' || (e.shiftKey",
     "(k === 'q' || (e.shiftKey", {13}),
    ("масштаб от угла", "index.html", 'cam.ox = p.sx - p.x * ns;\n    cam.oy = p.sy - p.y * ns;',
     '', {14, 15}),
    ("масштаб без предела", "index.html", 'ns = Math.min(4, Math.max(0.25, ',
     'ns = Math.min(40, Math.max(0.25, ', {14}),
    ("нет сдвига камеры", "index.html", 'if (drag.moved) { cam.ox = drag.ox + p.sx - drag.sx; cam.oy = drag.oy + p.sy - drag.sy; }',
     '', {15}),
    ("координаты без учёта масштаба", "index.html", 'return { x: (e.clientX - r.left - cam.ox) / cam.s, y: (e.clientY - r.top - cam.oy) / cam.s,',
     'return { x: (e.clientX - r.left - cam.ox), y: (e.clientY - r.top - cam.oy),', {14, 15}),
    ("сцена не сохраняется", "index.html", 'try { localStorage.setItem(KEY, snapshot()); } catch (e) { /* хранилище недоступно */ }',
     '', {16}),
    ("SVG: фигуры раньше связей", "index.html", "    scene.links.forEach(function (l) {\n      var a = byId(l.from), b = byId(l.to);\n      out.push(' <line",
     "    scene.links.slice(0, 0).forEach(function (l) {\n      var a = byId(l.from), b = byId(l.to);\n      out.push(' <line", {17}),
    ("SVG: эллипс по углу", "index.html", 'out.push(\' <ellipse cx="\' + (s.x + s.w / 2) + \'"',
     'out.push(\' <ellipse cx="\' + s.x + \'"', {17}),
    ("загрузка без проверки типа", "index.html", "if (s.type !== 'rect' && s.type !== 'ellipse') return",
     'if (!s.type) return', {18}),
    ("ошибка загрузки не сбрасывается", "index.html", "    $('import-error').textContent = '';\n    var before = snapshot();",
     '    var before = snapshot();', {18}),
    ("загрузка не в истории", "index.html", '    scene = res;\n    selected = [];\n    changed(before);',
     '    scene = res;\n    selected = [];\n    save();', {18}),
    ("тяжёлая отрисовка", "index.html", '    for (i = 0; i < scene.shapes.length; i++) {\n      s = scene.shapes[i];\n      if (s.x > x1',
     '    for (var w = 0, z = 0; w < 4e7; w++) z += Math.sqrt(w);\n    for (i = 0; i < scene.shapes.length; i++) {\n      s = scene.shapes[i];\n      if (s.x > x1', {19}),
    ("внешний запрос", "index.html", "  var KEY = 'schema.scene';",
     "  var KEY = 'schema.scene';\n  new Image().src = 'http://127.0.0.1:9/x.png';", {20}),
    ("ошибка в консоли", "index.html", "  var KEY = 'schema.scene';",
     "  var KEY = 'schema.scene';\n  console.error('сбой');", {20}),
]}


def failed_ids(res):
    return {c["id"] for c in res["checks"] if not c["passed"]}


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    level = sys.argv[1] if len(sys.argv) > 1 else "l1"
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    ref = os.path.join(BENCH, "tasks", level, "reference")
    start = os.path.join(BENCH, "tasks", level, "start")
    run = accept.LEVELS[level]
    bad = 0

    def report(name, ok, note, t0):
        nonlocal bad
        bad += 0 if ok else 1
        print("  %s  %-34s %5.1f с  %s" % ("ok  " if ok else "СБОЙ", name, time.time() - t0, note), flush=True)

    if not only:
        t0 = time.time()
        res = run(ref)
        report("эталон", res["passed"] and res["score"] == res["max"], "%d из %d" % (res["score"], res["max"]), t0)
        t0 = time.time()
        res = run(start)
        report("пустой проект", not res["passed"], "%d из %d, сдано: %s" % (res["score"], res["max"], res["passed"]), t0)
    for name, fname, old, new, want in MUTATIONS[level]:
        if only and only not in name:
            continue
        t0 = time.time()
        tmp = tempfile.mkdtemp(prefix="pc_mut_")
        try:
            proj = os.path.join(tmp, "p")
            shutil.copytree(ref, proj)
            path = os.path.join(proj, fname)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            if text.count(old) != 1:
                report(name, False, "строка для порчи найдена %d раз" % text.count(old), t0)
                continue
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text.replace(old, new))
            got = failed_ids(run(proj))
            report(name, got == want, "упали %s, ожидалось %s" % (sorted(got), sorted(want)), t0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print("сбоев: %d" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
