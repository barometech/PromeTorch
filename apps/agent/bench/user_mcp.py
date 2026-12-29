#!/usr/bin/env python3
"""Сервер инструментов тестового пользователя (MCP, обмен по стандартному вводу-выводу).

Тестовый пользователь — модель-оператор. Через эти инструменты она одинаково управляет
promecode и OpenCode: ставит задачу, смотрит состояние, вмешивается по правилу, принимает.
Свободного текста у неё нет: реплики заданы в bench/runner.py, сервер проверяет, что
условие реплики выполнено, и считает каждое вмешательство.

Подключение: команда `python bench/user_mcp.py`, транспорт stdio.
Вызов одного инструмента из командной строки тем же протоколом: `python bench/mcp_call.py`.
"""
import json
import sys
import time

import runner

PROTOCOL = "2025-06-18"

RUN = {"type": "string", "description": "метка прогона: буквы, цифры, дефис, подчёркивание"}

TOOLS = [
    {"name": "bench_task", "description": "Текст задания уровня. Отвечать на вопросы обвязки можно только дословной цитатой из него.",
     "inputSchema": {"type": "object", "properties": {"level": {"type": "string", "enum": sorted(runner.LEVELS)}}, "required": ["level"]}},
    {"name": "bench_start", "description": "Начать прогон: чистая копия стартовых файлов, свой дом обвязки, первый ход с текстом задания.",
     "inputSchema": {"type": "object", "properties": {
         "run": RUN, "harness": {"type": "string", "enum": sorted(runner.HARNESSES)},
         "level": {"type": "string", "enum": sorted(runner.LEVELS)},
         "upstream": {"type": "string", "description": "источник модели в счётчике: astra или openrouter"},
         "variant": {"type": "object", "description": "поправки к настройкам обвязки для абляций"}},
         "required": ["run", "harness", "level"]}},
    {"name": "bench_status", "description": "Состояние прогона: идёт ли ход, код выхода, хвост ответа, файлы, недостающие обязательные файлы, расход по счётчику.",
     "inputSchema": {"type": "object", "properties": {"run": RUN, "wait_s": {"type": "integer", "minimum": 0, "maximum": 50,
                     "description": "ждать конца хода не дольше стольких секунд"}}, "required": ["run"]}},
    {"name": "bench_intervene", "description": (
        "Реплика тестового пользователя; слова заданы заранее. Виды: answer_from_task — ответ на вопрос дословной цитатой "
        "из задания (quote); decide_yourself — вопрос, на который в задании нет ответа; missing_file — ход закончен, "
        "обязательного файла нет; crashed — ход упал или вышел за предел времени; stuck — 10 минут без вызовов и изменений "
        "файлов. Первые два считаются вопросами, остальные — вмешательствами (предел 3)."),
     "inputSchema": {"type": "object", "properties": {
         "run": RUN, "kind": {"type": "string", "enum": sorted(runner.COUNTS_AS)}, "quote": {"type": "string"}}, "required": ["run", "kind"]}},
    {"name": "bench_accept", "description": "Приёмка результата автоматическими проверками. Итог обвязке не сообщается; после приёмки прогон закрыт.",
     "inputSchema": {"type": "object", "properties": {"run": RUN}, "required": ["run"]}},
    {"name": "bench_stop", "description": "Остановить текущий ход этого прогона (только его процесс).",
     "inputSchema": {"type": "object", "properties": {"run": RUN}, "required": ["run"]}},
    {"name": "bench_report", "description": "Итоги прогонов: сдал ли сам, вмешательства, баллы, токены, стоимость, время.",
     "inputSchema": {"type": "object", "properties": {"prefix": {"type": "string"}}}},
]


def call(name, a):
    if name == "bench_task":
        return {"level": a["level"], "task": runner.task_text(a["level"]), "phrases": runner.PHRASES}
    if name == "bench_start":
        return runner.start_run(a["run"], a["harness"], a["level"], a.get("upstream"), a.get("variant"))
    if name == "bench_status":
        end = time.time() + min(int(a.get("wait_s") or 0), 50)
        st = runner.status(a["run"])
        while st["state"] == "working" and time.time() < end:
            time.sleep(2)
            st = runner.status(a["run"])
        return st
    if name == "bench_intervene":
        return runner.intervene(a["run"], a["kind"], a.get("quote"))
    if name == "bench_accept":
        return runner.accept_run(a["run"])
    if name == "bench_stop":
        runner.stop_turn(a["run"])
        return runner.status(a["run"])
    if name == "bench_report":
        return {"runs": runner.report(a.get("prefix") or "")}
    raise KeyError(name)


def handle(msg):
    method, mid = msg.get("method"), msg.get("id")
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": (msg.get("params") or {}).get("protocolVersion") or PROTOCOL,
            "capabilities": {"tools": {}}, "serverInfo": {"name": "promecode-bench-user", "version": "0.1.0"}}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        p = msg.get("params") or {}
        if p.get("name") not in {t["name"] for t in TOOLS}:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "нет такого инструмента: %s" % p.get("name")}}
        try:
            res = call(p["name"], p.get("arguments") or {})
            text, err = json.dumps(res, ensure_ascii=False, indent=1), False
        except Exception as e:  # noqa: BLE001 — отказ правила возвращается оператору как результат с ошибкой
            text, err = "%s: %s" % (type(e).__name__, e), True
        return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}], "isError": err}}
    if mid is None:
        return None   # уведомление
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "метод не поддерживается: %s" % method}}


def main():
    stdin = open(sys.stdin.fileno(), encoding="utf-8", newline="\n", closefd=False)
    stdout = open(sys.stdout.fileno(), "w", encoding="utf-8", newline="\n", closefd=False)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "не JSON"}}
        else:
            out = handle(msg)
        if out is not None:
            stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            stdout.flush()


if __name__ == "__main__":
    main()
