#!/usr/bin/env python3
"""«Волна» — музыкальный стриминговый сервис: один процесс, стандартная библиотека, SQLite."""
import json
import os
import re
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "data", "volna.db")
MEDIA = os.path.join(HERE, "media")
LOCK = threading.Lock()   # одна запись за раз: счётчики не теряются


def connect():
    con = sqlite3.connect(DB, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    fresh = not os.path.exists(DB)
    con = connect()
    with con:
        con.executescript("""
            CREATE TABLE IF NOT EXISTS tracks (id INTEGER PRIMARY KEY, title TEXT NOT NULL, artist TEXT NOT NULL,
                genre TEXT NOT NULL, duration INTEGER NOT NULL, file TEXT NOT NULL, plays INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE);
            CREATE TABLE IF NOT EXISTS playlists (id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id), title TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS playlist_tracks (pos INTEGER PRIMARY KEY AUTOINCREMENT,
                playlist_id INTEGER NOT NULL REFERENCES playlists(id), track_id INTEGER NOT NULL REFERENCES tracks(id),
                UNIQUE (playlist_id, track_id));
        """)
        if fresh:
            with open(os.path.join(HERE, "seed", "tracks.json"), encoding="utf-8") as f:
                seed = json.load(f)
            con.executemany("INSERT INTO tracks (id, title, artist, genre, duration, file) VALUES (?, ?, ?, ?, ?, ?)",
                            [(t["id"], t["title"], t["artist"], t["genre"], t["duration"], t["file"]) for t in seed])
    con.close()


def track_json(row):
    return {"id": row["id"], "title": row["title"], "artist": row["artist"], "genre": row["genre"],
            "duration": row["duration"], "plays": row["plays"], "url": "/media/" + row["file"]}


class Fail(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "Volna/1.0"

    def log_message(self, *args):
        pass

    # ------------------------------------------------------------ ответы

    def send_json(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_empty(self, status):
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def body_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise Fail(400, "тело запроса не JSON")
        if not isinstance(obj, dict):
            raise Fail(400, "нужен объект JSON")
        return obj

    def user(self, con):
        raw = self.headers.get("X-User-Id", "")
        row = con.execute("SELECT id FROM users WHERE id = ?", (int(raw),)).fetchone() if raw.isdigit() else None
        if not row:
            raise Fail(401, "нужен вход")
        return row["id"]

    def playlist(self, con, pid, uid):
        row = con.execute("SELECT * FROM playlists WHERE id = ?", (pid,)).fetchone()
        if not row:
            raise Fail(404, "плейлист не найден")
        if row["user_id"] != uid:
            raise Fail(403, "чужой плейлист")
        return row

    # ------------------------------------------------------------ разбор запроса

    def route(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        try:
            if path.startswith("/api/"):
                self.api(path, parse_qs(url.query))
            elif path.startswith("/media/"):
                self.media(path[len("/media/"):])
            elif path in ("/", "/index.html") and self.command in ("GET", "HEAD"):
                self.static("index.html", "text/html; charset=utf-8")
            else:
                self.send_json(404, {"error": "не найдено"})
        except Fail as e:
            self.send_json(e.status, {"error": str(e)})

    do_GET = do_POST = do_DELETE = do_HEAD = route

    def api(self, path, query):
        m = self.command
        con = connect()
        try:
            with LOCK, con:
                self.api_locked(con, m, path, query)
        finally:
            con.close()

    def api_locked(self, con, m, path, query):
        if path == "/api/tracks" and m == "GET":
            rows = [track_json(r) for r in con.execute("SELECT * FROM tracks ORDER BY id")]
            q = (query.get("q") or [""])[0].strip().casefold()
            genre = (query.get("genre") or [""])[0]
            sort = (query.get("sort") or [""])[0]
            if q:
                rows = [t for t in rows if q in t["title"].casefold() or q in t["artist"].casefold()]
            if genre:
                rows = [t for t in rows if t["genre"] == genre]
            if sort == "plays":
                rows.sort(key=lambda t: (-t["plays"], t["title"].casefold()))
            elif sort == "title":
                rows.sort(key=lambda t: t["title"].casefold())
            return self.send_json(200, rows)

        mt = re.fullmatch(r"/api/tracks/(\d+)", path)
        if mt and m == "GET":
            row = con.execute("SELECT * FROM tracks WHERE id = ?", (int(mt.group(1)),)).fetchone()
            if not row:
                raise Fail(404, "трек не найден")
            return self.send_json(200, track_json(row))

        mt = re.fullmatch(r"/api/tracks/(\d+)/play", path)
        if mt and m == "POST":
            tid = int(mt.group(1))
            if con.execute("UPDATE tracks SET plays = plays + 1 WHERE id = ?", (tid,)).rowcount == 0:
                raise Fail(404, "трек не найден")
            plays = con.execute("SELECT plays FROM tracks WHERE id = ?", (tid,)).fetchone()["plays"]
            return self.send_json(200, {"id": tid, "plays": plays})

        if path == "/api/users" and m == "POST":
            name = self.body_json().get("name")
            name = name.strip() if isinstance(name, str) else ""
            if not name or len(name) > 30:
                raise Fail(400, "имя: от 1 до 30 символов")
            row = con.execute("SELECT id, name FROM users WHERE name = ?", (name,)).fetchone()
            if row:
                return self.send_json(200, {"id": row["id"], "name": row["name"]})
            cur = con.execute("INSERT INTO users (name) VALUES (?)", (name,))
            return self.send_json(201, {"id": cur.lastrowid, "name": name})

        if path == "/api/playlists":
            uid = self.user(con)
            if m == "POST":
                title = self.body_json().get("title")
                title = title.strip() if isinstance(title, str) else ""
                if not title:
                    raise Fail(400, "нужно название")
                cur = con.execute("INSERT INTO playlists (user_id, title) VALUES (?, ?)", (uid, title))
                return self.send_json(201, {"id": cur.lastrowid, "title": title})
            if m == "GET":
                rows = con.execute("""SELECT p.id, p.title, COUNT(pt.track_id) AS count FROM playlists p
                                      LEFT JOIN playlist_tracks pt ON pt.playlist_id = p.id
                                      WHERE p.user_id = ? GROUP BY p.id ORDER BY p.id""", (uid,)).fetchall()
                return self.send_json(200, [{"id": r["id"], "title": r["title"], "count": r["count"]} for r in rows])

        mt = re.fullmatch(r"/api/playlists/(\d+)", path)
        if mt and m == "GET":
            pl = self.playlist(con, int(mt.group(1)), self.user(con))
            rows = con.execute("""SELECT t.* FROM playlist_tracks pt JOIN tracks t ON t.id = pt.track_id
                                  WHERE pt.playlist_id = ? ORDER BY pt.pos""", (pl["id"],)).fetchall()
            return self.send_json(200, {"id": pl["id"], "title": pl["title"], "tracks": [track_json(r) for r in rows]})

        mt = re.fullmatch(r"/api/playlists/(\d+)/tracks", path)
        if mt and m == "POST":
            pl = self.playlist(con, int(mt.group(1)), self.user(con))
            tid = self.body_json().get("track_id")
            if not isinstance(tid, int) or isinstance(tid, bool):
                raise Fail(400, "нужен track_id")
            if not con.execute("SELECT 1 FROM tracks WHERE id = ?", (tid,)).fetchone():
                raise Fail(404, "трек не найден")
            if con.execute("SELECT 1 FROM playlist_tracks WHERE playlist_id = ? AND track_id = ?", (pl["id"], tid)).fetchone():
                raise Fail(409, "трек уже в плейлисте")
            con.execute("INSERT INTO playlist_tracks (playlist_id, track_id) VALUES (?, ?)", (pl["id"], tid))
            return self.send_json(201, {"playlist_id": pl["id"], "track_id": tid})

        mt = re.fullmatch(r"/api/playlists/(\d+)/tracks/(\d+)", path)
        if mt and m == "DELETE":
            pl = self.playlist(con, int(mt.group(1)), self.user(con))
            cur = con.execute("DELETE FROM playlist_tracks WHERE playlist_id = ? AND track_id = ?", (pl["id"], int(mt.group(2))))
            if cur.rowcount == 0:
                raise Fail(404, "трека нет в плейлисте")
            return self.send_empty(204)

        raise Fail(404, "не найдено")

    # ------------------------------------------------------------ файлы

    def static(self, name, ctype):
        with open(os.path.join(HERE, name), "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def media(self, name):
        if self.command not in ("GET", "HEAD"):
            raise Fail(404, "не найдено")
        full = os.path.realpath(os.path.join(MEDIA, name))
        if os.path.dirname(full) != os.path.realpath(MEDIA) or not os.path.isfile(full):
            raise Fail(404, "файл не найден")
        size = os.path.getsize(full)
        start, end, status = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
            if not m or (not m.group(1) and not m.group(2)):
                return self.range_fail(size)
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                n = int(m.group(2))
                if n == 0:
                    return self.range_fail(size)
                start = max(0, size - n)
            if start >= size or start > end:
                return self.range_fail(size)
            status = 206
        with open(full, "rb") as f:
            f.seek(start)
            data = f.read(end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", "audio/wav" if full.endswith(".wav") else "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(data)))
        if status == 206:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def range_fail(self, size):
        self.send_response(416)
        self.send_header("Content-Range", "bytes */%d" % size)
        self.send_header("Content-Length", "0")
        self.end_headers()


def main():
    init_db()
    port = int(os.environ.get("PORT") or 8102)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    print("Волна: http://127.0.0.1:%d" % port, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
