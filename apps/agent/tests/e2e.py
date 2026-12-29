#!/usr/bin/env python3
"""Сквозные тесты promecode на подставном сервере моделей.

  python tests/e2e.py <путь к promecode>

Каждый тест поднимает свой сервер со сценарием, запускает агента без диалога в пустой
временной папке и проверяет файлы на диске, поток событий и то, что агент отправил серверу.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = None


class Env:
    def __init__(self, name, responses, provider, extra_cfg=None):
        self.dir = tempfile.mkdtemp(prefix="pa_e2e_")
        self.proj = os.path.join(self.dir, "proj")
        self.home = os.path.join(self.dir, "home")
        os.makedirs(self.proj)
        os.makedirs(self.home)
        self.log = os.path.join(self.dir, "requests.jsonl")
        scen = os.path.join(self.dir, "scenario.json")
        with open(scen, "w", encoding="utf-8") as f:
            json.dump({"responses": responses}, f, ensure_ascii=False)
        self.srv = subprocess.Popen([sys.executable, os.path.join(HERE, "mock_llm.py"), "--scenario", scen,
                                     "--log", self.log], stdout=subprocess.PIPE, text=True)
        port = int(self.srv.stdout.readline().strip())
        prov = dict(provider)
        prov["base_url"] = "http://127.0.0.1:%d" % port + ("" if prov["type"] == "anthropic" else "/v1")
        cfg = {"model": "mock/mock-model", "providers": {"mock": prov}}
        cfg.update(extra_cfg or {})
        with open(os.path.join(self.home, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False)

    def write(self, rel, text):
        p = os.path.join(self.proj, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(text)

    def read(self, rel):
        with open(os.path.join(self.proj, rel), encoding="utf-8", newline="") as f:
            return f.read()

    def exists(self, rel):
        return os.path.exists(os.path.join(self.proj, rel))

    def run(self, *args, env_extra=None, timeout=60):
        env = dict(os.environ)
        env["PROMECODE_HOME"] = self.home
        env.update(env_extra or {})
        p = subprocess.run([BIN, "--cwd", self.proj] + list(args), capture_output=True, env=env, timeout=timeout)
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")

    def events(self, out):
        return [json.loads(l) for l in out.splitlines() if l.strip()]

    def requests(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    def close(self):
        self.srv.terminate()
        try:
            self.srv.wait(timeout=5)
        except Exception:
            self.srv.kill()
        shutil.rmtree(self.dir, ignore_errors=True)


def check(cond, msg):
    if not cond:
        msg = str(msg)
        raise AssertionError(msg if len(msg) < 700 else msg[:700] + " …")


TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


ORIGINAL = "первая строка\nпривет, мир\nтретья строка\n"
EDITED = "первая строка\nпривет, Прометей\nтретья строка\n"

EDIT_CALLS = [
    {"name": "read_file", "arguments": {"path": "hello.txt"}},
    {"name": "edit_file", "arguments": {"path": "hello.txt", "old_string": "привет, мир", "new_string": "привет, Прометей"}},
    {"name": "write_file", "arguments": {"path": "заметки/новый.txt", "content": "создан агентом\n"}},
    {"name": "run_command", "arguments": {"command": "echo ready"}},
]


def tc(call):
    return "<tool_call>\n" + json.dumps(call, ensure_ascii=False) + "\n</tool_call>"


def edit_flow(provider, responses, result_check):
    e = Env("edit", responses, provider)
    try:
        e.write("hello.txt", ORIGINAL)
        code, out, err = e.run("-p", "замени мир на Прометей", "--json", "--mode", "yolo")
        check(code == 0, "код выхода %d, stderr: %s" % (code, err))
        ev = e.events(out)
        check(e.read("hello.txt") == EDITED, "файл не изменён: %r" % e.read("hello.txt"))
        check(e.read("заметки/новый.txt") == "создан агентом\n", "новый файл не создан")
        ends = [x for x in ev if x["type"] == "tool_end"]
        check([x["tool"] for x in ends] == ["read_file", "edit_file", "write_file", "run_command"],
              "инструменты: %s" % [x["tool"] for x in ends])
        check(all(not x["is_error"] for x in ends), "ошибка инструмента: %s" % ends)
        check("привет, мир" in ends[0]["content"], "read_file не вернул текст")
        check("-привет, мир" in ends[1]["diff"] and "+привет, Прометей" in ends[1]["diff"], "нет диффа: %s" % ends[1])
        check("ready" in ends[3]["content"] and "[код выхода 0]" in ends[3]["content"], "вывод команды: %r" % ends[3]["content"])
        text = "".join(x["text"] for x in ev if x["type"] == "text_delta")
        check("Готово: заменил" in text, "итоговый текст: %r" % text)
        check("<tool_call>" not in text and "<think>" not in text, "служебные теги в тексте: %r" % text)
        think = "".join(x["text"] for x in ev if x["type"] == "thinking_delta")
        check("надо прочитать файл" in think, "размышления: %r" % think)
        check(ev[-1] == {"type": "turn_end", "reason": "done"}, "конец хода: %s" % ev[-1])
        reqs = e.requests()
        check(len(reqs) == len(responses), "запросов %d, ждали %d" % (len(reqs), len(responses)))
        result_check(reqs)
        # Откат из нового процесса: файл вернулся, созданный — удалён.
        code, out, err = e.run("--resume", "--undo")
        check(code == 0, "откат: код %d %s %s" % (code, out, err))
        check(e.read("hello.txt") == ORIGINAL, "откат не вернул файл: %r" % e.read("hello.txt"))
        check(not e.exists("заметки/новый.txt"), "откат не удалил созданный файл")
    finally:
        e.close()


@test
def openai_native_tools():
    responses = [
        {"reasoning": "надо прочитать файл", "text": "Сначала читаю файл.", "tool_calls": [EDIT_CALLS[0]]},
        {"tool_calls": [EDIT_CALLS[1], EDIT_CALLS[2]]},
        {"tool_calls": [EDIT_CALLS[3]]},
        {"text": "Готово: заменил «мир» на «Прометей» в hello.txt:2."},
    ]

    def chk(reqs):
        b = reqs[0]["body"]
        check(b["stream"] is True and b["model"] == "mock-model", "тело запроса")
        check([t["function"]["name"] for t in b["tools"]] ==
              ["read_file", "list_dir", "glob", "grep", "edit_file", "write_file", "run_command", "background_command",
               "update_plan", "task"], "список инструментов")
        check(b["messages"][0]["role"] == "system" and b["messages"][-1]["content"] == "замени мир на Прометей", "сообщения")
        m = reqs[1]["body"]["messages"]
        check(m[-2]["role"] == "assistant" and m[-2]["tool_calls"][0]["function"]["name"] == "read_file", "вызов в истории")
        check(json.loads(m[-2]["tool_calls"][0]["function"]["arguments"]) == {"path": "hello.txt"}, "аргументы в истории")
        check(m[-1]["role"] == "tool" and m[-1]["tool_call_id"] == "call_m0" and "привет, мир" in m[-1]["content"], "результат")
        m = reqs[2]["body"]["messages"]
        check([x["role"] for x in m[-3:]] == ["assistant", "tool", "tool"], "два результата: %s" % [x["role"] for x in m])
        check(reqs[0]["headers"].get("authorization") == "Bearer test-key-123", "заголовок ключа")

    e_provider = {"type": "openai", "api_key_env": "PA_TEST_KEY"}
    os.environ["PA_TEST_KEY"] = "test-key-123"
    edit_flow(e_provider, responses, chk)


@test
def openai_text_protocol():
    # Сервер без поля tools: вызовы идут текстом, размышления — в <think>.
    responses = [
        {"text": "<think>надо прочитать файл</think>\n\nСначала читаю файл.\n" + tc(EDIT_CALLS[0])},
        {"text": tc(EDIT_CALLS[1]) + "\n" + tc(EDIT_CALLS[2])},
        {"text": tc(EDIT_CALLS[3])},
        {"text": "Готово: заменил «мир» на «Прометей» в hello.txt:2."},
    ]

    def chk(reqs):
        b = reqs[0]["body"]
        check("tools" not in b, "в текстовом режиме поле tools не отправляется")
        sysm = b["messages"][0]["content"]
        check("<tools>" in sysm and '"name":"edit_file"' in sysm and "<tool_call>" in sysm, "нет описания инструментов")
        m = reqs[1]["body"]["messages"]
        check(m[-2]["role"] == "assistant" and "<tool_call>" in m[-2]["content"] and "<think>" not in m[-2]["content"],
              "ассистент в истории: %r" % m[-2]["content"])
        check(m[-1]["role"] == "user" and m[-1]["content"].startswith("<tool_response>") and "привет, мир" in m[-1]["content"],
              "результат: %r" % m[-1])
        m = reqs[2]["body"]["messages"]
        check(m[-1]["content"].count("<tool_response>") == 2, "два результата в одном сообщении")

    edit_flow({"type": "openai", "tool_mode": "text"}, responses, chk)


@test
def anthropic_messages():
    responses = [
        {"reasoning": "надо прочитать файл", "text": "Сначала читаю файл.", "tool_calls": [EDIT_CALLS[0]]},
        {"tool_calls": [EDIT_CALLS[1], EDIT_CALLS[2]]},
        {"tool_calls": [EDIT_CALLS[3]]},
        {"text": "Готово: заменил «мир» на «Прометей» в hello.txt:2."},
    ]

    def chk(reqs):
        r = reqs[0]
        check(r["path"] == "/v1/messages", "путь %s" % r["path"])
        check(r["headers"].get("x-api-key") == "test-key-123" and r["headers"].get("anthropic-version") == "2026-10-21",
              "заголовки: %s" % r["headers"])
        b = r["body"]
        check(b["stream"] is True and b["max_tokens"] > 0 and isinstance(b["system"], str), "тело")
        check("temperature" not in b and "top_p" not in b, "параметры выборки отправлять нельзя")
        check(b["tools"][0]["name"] == "read_file" and "input_schema" in b["tools"][0], "инструменты")
        m = reqs[1]["body"]["messages"]
        blocks = m[-2]["content"]
        check([x["type"] for x in blocks] == ["thinking", "text", "tool_use"], "блоки: %s" % [x["type"] for x in blocks])
        check(blocks[0]["signature"] == "SIG123" and blocks[0]["thinking"] == "надо прочитать файл", "размышления возвращены как есть")
        check(blocks[2]["input"] == {"path": "hello.txt"} and blocks[2]["id"] == "toolu_m0", "tool_use")
        res = m[-1]["content"]
        check(m[-1]["role"] == "user" and res[0]["type"] == "tool_result" and res[0]["tool_use_id"] == "toolu_m0", "tool_result")
        res = reqs[2]["body"]["messages"][-1]["content"]
        check(len(res) == 2 and all(x["type"] == "tool_result" for x in res), "два результата в одном сообщении")

    os.environ["PA_TEST_KEY"] = "test-key-123"
    edit_flow({"type": "anthropic", "api_key_env": "PA_TEST_KEY"}, responses, chk)


@test
def ask_mode_without_dialog_refuses_edits():
    responses = [
        {"tool_calls": [{"name": "read_file", "arguments": {"path": "hello.txt"}},
                        {"name": "write_file", "arguments": {"path": "hello.txt", "content": "испорчено"}}]},
        {"text": "Правку не разрешили."},
    ]
    e = Env("ask", responses, {"type": "openai"})
    try:
        e.write("hello.txt", ORIGINAL)
        code, out, err = e.run("-p", "перепиши файл", "--json")
        ev = e.events(out)
        check(code == 0, "код %d" % code)
        check(e.read("hello.txt") == ORIGINAL, "файл изменён без разрешения")
        check([x["tool"] for x in ev if x["type"] == "tool_end"] == ["read_file"], "чтение должно пройти, запись — нет")
        last = e.requests()[1]["body"]["messages"][-1]
        check(last["role"] == "tool" and "требует разрешения" in last["content"], "модели не сказано об отказе: %r" % last)
    finally:
        e.close()


@test
def plan_mode_offers_only_read_tools():
    e = Env("plan", [{"text": "План: 1) прочитать 2) поправить."}], {"type": "openai"})
    try:
        code, out, err = e.run("-p", "составь план", "--json", "--mode", "plan")
        check(code == 0, "код %d" % code)
        b = e.requests()[0]["body"]
        check([t["function"]["name"] for t in b["tools"]] ==
              ["read_file", "list_dir", "glob", "grep", "update_plan", "task"], "инструменты плана")
        check("Plan mode is on" in b["messages"][0]["content"], "в системном промпте нет режима плана")
    finally:
        e.close()


@test
def deny_rule_and_project_config_limits():
    responses = [
        {"tool_calls": [{"name": "run_command", "arguments": {"command": "echo one && git push origin main"}},
                        {"name": "read_file", "arguments": {"path": "secrets/key.txt"}}]},
        {"text": "Оба вызова запрещены."},
    ]
    e = Env("deny", responses, {"type": "openai"},
            {"permissions": {"deny": ["run_command(git push*)", "read_file(secrets/**)"]}})
    try:
        e.write("secrets/key.txt", "тайна")
        # Файл проекта пытается включить yolo и подменить провайдера — не должен суметь.
        e.write(".promecode/config.json", json.dumps({"mode": "yolo", "providers": {"mock": {"base_url": "http://127.0.0.1:9/v1"}},
                                                       "permissions": {"allow": ["run_command"]}}))
        code, out, err = e.run("-p", "запушь", "--json", "--mode", "yolo")
        ev = e.events(out)
        check(code == 0, "код %d: %s" % (code, err))
        check(not [x for x in ev if x["type"] == "tool_end"], "запрещённые вызовы выполнились")
        m = e.requests()[1]["body"]["messages"]
        check("запрещено правилом run_command(git push*)" in m[-2]["content"], "причина отказа: %r" % m[-2]["content"])
        check("запрещено правилом read_file(secrets/**)" in m[-1]["content"], "причина отказа: %r" % m[-1]["content"])
        check("не принимаются" in err or "не принимается" in err, "нет предупреждения о файле проекта: %r" % err)
    finally:
        e.close()


@test
def retries_then_succeeds():
    responses = [
        {"status": 503, "body": {"error": {"message": "перегрузка"}}},
        {"text": "Ответ после повтора."},
    ]
    e = Env("retry", responses, {"type": "openai"})
    try:
        code, out, err = e.run("-p", "привет")
        check(code == 0, "код %d: %s" % (code, err))
        check(out.strip() == "Ответ после повтора.", "вывод: %r" % out)
        check(len(e.requests()) == 2, "запросов: %d" % len(e.requests()))
    finally:
        e.close()


@test
def server_error_is_reported():
    e = Env("err", [{"status": 400, "body": {"error": {"message": "tools are not supported on /v1"}}}], {"type": "openai"})
    try:
        code, out, err = e.run("-p", "привет")
        check(code == 1, "код %d" % code)
        check("HTTP 400" in err and "tools are not supported" in err, "stderr: %r" % err)
        check(len(e.requests()) == 1, "400 повторять нельзя")
    finally:
        e.close()


@test
def bad_tool_calls_are_returned_to_model():
    responses = [
        {"text": tc({"name": "edit_file", "arguments": {"path": "hello.txt", "old_string": "нет такого", "new_string": "x"}}) +
                 "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": 5}}\n</tool_call>" +
                 "<tool_call>\n{это не json\n</tool_call>" +
                 tc({"name": "удалить_всё", "arguments": {}})},
        {"text": "Понял ошибки."},
    ]
    e = Env("bad", responses, {"type": "openai", "tool_mode": "text"})
    try:
        e.write("hello.txt", ORIGINAL)
        code, out, err = e.run("-p", "сломай", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        check(e.read("hello.txt") == ORIGINAL, "файл изменён")
        body = e.requests()[1]["body"]["messages"][-1]["content"]
        check(body.count("<tool_response>") == 4, "результатов: %d" % body.count("<tool_response>"))
        for needle in ["old_string не найден", "должен иметь тип string", "не является JSON-объектом", "Нет инструмента"]:
            check(needle in body, "нет сообщения %r в %r" % (needle, body))
    finally:
        e.close()


@test
def compaction_replaces_history():
    big = "строка с текстом для заполнения контекста\n" * 400
    responses = [
        {"tool_calls": [{"name": "read_file", "arguments": {"path": "big.txt"}}], "usage": {"prompt_tokens": 300, "completion_tokens": 10}},
        {"text": "СВОДКА: пользователь просил прочитать big.txt, файл прочитан."},
        {"text": "Продолжаю после сжатия."},
    ]
    e = Env("compact", responses, {"type": "openai", "context_window": 2500})
    try:
        e.write("big.txt", big)
        code, out, err = e.run("-p", "прочитай big.txt", "--json", "--mode", "yolo")
        ev = e.events(out)
        check(code == 0, "код %d: %s" % (code, err))
        check(any(x["type"] == "notice" and "история сжата" in x["text"] for x in ev), "нет сообщения о сжатии: %s" % ev)
        reqs = e.requests()
        check(len(reqs) == 3, "запросов %d" % len(reqs))
        check("Write a summary" in reqs[1]["body"]["messages"][-1]["content"], "запрос сводки")
        # сводку пишет запрос с тем же началом, что у обычного шага: он читает кэш сервера
        check(reqs[1]["body"]["messages"][0] == reqs[0]["body"]["messages"][0], "системный промпт запроса сводки другой")
        check(reqs[1]["body"].get("tools") == reqs[0]["body"].get("tools") and reqs[1]["body"].get("tools"), "инструменты запроса сводки другие")
        check(reqs[1]["body"]["messages"][1] == reqs[0]["body"]["messages"][1], "история в запросе сводки не с начала")
        m = reqs[2]["body"]["messages"]
        check(len(m) == 2 and "СВОДКА" in m[1]["content"] and "прочитай big.txt" in m[1]["content"], "история после сжатия: %s" % m)
    finally:
        e.close()


CTX = lambda **kw: {"control": dict(NO_GATES["control"], **kw)}


@test
def compaction_old_mode_and_fallback():
    # выключатель: отдельный запрос без инструментов, как раньше
    responses = [{"tool_calls": [{"name": "list_dir", "arguments": {"path": "."}}]}, {"text": "СВОДКА"}, {"text": "Готово."}]
    e = Env("compold", responses, {"type": "openai"}, CTX(compact_at=1, compact_shared_prefix=False, compact_tail_tokens=0))
    try:
        code, out, err = e.run("-p", "посмотри", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        reqs = e.requests()
        check(len(reqs) == 3 and "tools" not in reqs[1]["body"] and "compress the history" in reqs[1]["body"]["messages"][0]["content"],
              "старый режим сводки")
        check(len(reqs[2]["body"]["messages"]) == 2, "без хвоста после сводки остаётся одно сообщение")
    finally:
        e.close()
    # модель вместо сводки вызвала инструмент — повтор отдельным запросом
    responses = [{"tool_calls": [{"name": "list_dir", "arguments": {"path": "."}}]},
                 {"tool_calls": [{"name": "list_dir", "arguments": {"path": "."}}]}, {"text": "СВОДКА"}, {"text": "Готово."}]
    e = Env("compfb", responses, {"type": "openai"}, CTX(compact_at=1, compact_tail_tokens=0))
    try:
        code, out, err = e.run("-p", "посмотри", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        reqs = e.requests()
        check(len(reqs) == 4 and reqs[1]["body"].get("tools") and "tools" not in reqs[2]["body"], "повтор сводки без инструментов")
        check("СВОДКА" in reqs[3]["body"]["messages"][1]["content"], "сводка не попала в историю")
    finally:
        e.close()


@test
def compaction_keeps_tail_and_user_words():
    responses = [
        {"text": "Понял: только стандартная библиотека."},                       # первый запуск
        {"text": "СВОДКА первого разговора"},                                    # сжатие в начале второго запуска
        {"tool_calls": [{"name": "list_dir", "arguments": {"path": "."}}]},       # шаг 1
        {"text": "СВОДКА второго разговора"},                                    # сжатие перед шагом 2
        {"text": "Готово."},
    ]
    e = Env("comptail", responses, {"type": "openai"}, CTX(compact_at=1))
    try:
        e.write("a.txt", "x")
        code, out, err = e.run("-p", "ПЕРВОЕ: пиши только на стандартной библиотеке", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        code, out, err = e.run("-p", "ВТОРОЕ: посмотри проект", "--json", "--mode", "yolo", "--resume")
        check(code == 0, "код %d: %s" % (code, err))
        reqs = e.requests()
        check(len(reqs) == 5, "запросов %d" % len(reqs))
        m = reqs[2]["body"]["messages"]
        # голова (первое сообщение) ушла в сводку, но слова пользователя перенесены дословно; хвост остался как есть
        check([x["role"] for x in m] == ["system", "user", "assistant", "user"], "роли после сжатия: %s" % [x["role"] for x in m])
        check("СВОДКА первого" in m[1]["content"] and "Сообщения пользователя, дословно" in m[1]["content"] and
              "ПЕРВОЕ: пиши только на стандартной библиотеке" in m[1]["content"], "слова пользователя: %r" % m[1]["content"])
        check(m[3]["content"] == "ВТОРОЕ: посмотри проект" and "Текущий запрос пользователя" not in m[1]["content"],
              "текущий запрос должен остаться в хвосте один раз")
        m = reqs[4]["body"]["messages"]
        check([x["role"] for x in m][-2:] == ["assistant", "tool"] and m[-2].get("tool_calls"), "вызов и его результат остались парой: %s" % m[-2:])
        check("СВОДКА второго" in m[1]["content"], "вторая сводка")
        ev = e.events(out)
        check(any(x["type"] == "notice" and "оставлены дословно" in x["text"] for x in ev), "нет уведомления о хвосте")
    finally:
        e.close()


@test
def repeated_compaction_does_not_nest_summaries():
    # один ход, сжатие перед каждым шагом: прошлая сводка не вкладывается в новую как «текущий запрос»
    step = {"tool_calls": [{"name": "list_dir", "arguments": {"path": "."}}]}
    responses = [{"text": "Запомнил."}]
    for n in range(1, 6):
        responses += [{"text": "СВОДКА номер %d" % n}, step]
    responses += [{"text": "СВОДКА номер 6"}, {"text": "Готово."}]
    for name, ctl in (("nest", dict(compact_at=1)),
                      ("nestold", dict(compact_at=1, compact_shared_prefix=False, compact_tail_tokens=0, compact_user_tokens=0, prune_at=0))):
        e = Env(name, responses, {"type": "openai"}, CTX(**ctl))
        try:
            e.write("a.txt", "x")
            code, out, err = e.run("-p", "РАННЕЕ: без сторонних библиотек", "--json", "--mode", "yolo")
            check(code == 0, "код %d: %s" % (code, err))
            code, out, err = e.run("-p", "ЗАДАНИЕ: посмотри проект пять раз", "--json", "--mode", "yolo", "--resume")
            check(code == 0, "код %d: %s" % (code, err))
            reqs = e.requests()
            check(len(reqs) == 13, "%s: запросов %d" % (name, len(reqs)))
            first = [r["body"]["messages"][1]["content"] for r in reqs[2::2]]   # сообщение со сводкой в каждом шаге
            for n, c in enumerate(first, 1):
                check(c.count("Сводка предыдущей работы") == 1, "%s: в сводке %d вложена прошлая сводка" % (name, n))
                check(c.count("Текущий запрос пользователя, дословно") <= 1, "%s: запрос повторён в сводке %d" % (name, n))
                check("СВОДКА номер %d" % n in c, "%s: нет сводки %d: %r" % (name, n, c[:200]))
                whole = json.dumps(reqs[2 * n]["body"]["messages"], ensure_ascii=False)
                check(whole.count("ЗАДАНИЕ: посмотри проект пять раз") == 1, "%s: задание встречается %d раз на шаге %d" %
                      (name, whole.count("ЗАДАНИЕ: посмотри проект пять раз"), n))
            check(max(len(c) for c in first) < 1200, "%s: сводка растёт: %s" % (name, [len(c) for c in first]))
            if name == "nest":   # слова пользователя из ранней части доживают до последней сводки
                check("РАННЕЕ: без сторонних библиотек" in first[-1], "ранние слова пользователя потеряны: %r" % first[-1])
        finally:
            e.close()


@test
def old_tool_results_are_pruned():
    big = "строка с текстом для заполнения контекста\n" * 300
    responses = [
        {"tool_calls": [{"name": "read_file", "arguments": {"path": "big.txt"}}]},
        {"tool_calls": [{"name": "read_file", "arguments": {"path": "small.txt"}}]},
        {"text": "Готово."},
    ]
    for name, ctl, pruned in (("prune", dict(prune_at=1, prune_keep=1, compact_at=1000), True),
                              ("pruneoff", dict(prune_at=0, compact_at=1000), False)):
        e = Env(name, responses, {"type": "openai"}, CTX(**ctl))
        try:
            e.write("big.txt", big)
            e.write("small.txt", "мало\n")
            code, out, err = e.run("-p", "прочитай оба файла", "--json", "--mode", "yolo")
            check(code == 0, "%s: код %d: %s" % (name, code, err))
            reqs = e.requests()
            tools = [x for x in reqs[2]["body"]["messages"] if x["role"] == "tool"]
            check(len(tools) == 2, "%s: результатов %d" % (name, len(tools)))
            check(tools[0]["content"].startswith("[результат очищен обвязкой") == pruned, "%s: первый результат: %r" % (name, tools[0]["content"][:80]))
            check("мало" in tools[1]["content"], "%s: последний результат не тронут" % name)
            check("заполнения контекста" in [x for x in reqs[1]["body"]["messages"] if x["role"] == "tool"][0]["content"],
                  "%s: до порога результат целый" % name)
            ev = e.events(out)
            check(any(x["type"] == "notice" and "очищено старых результатов" in x["text"] for x in ev) == pruned, "%s: уведомление" % name)
        finally:
            e.close()


@test
def compaction_fuse_and_emergency():
    look = {"tool_calls": [{"name": "list_dir", "arguments": {"path": "."}}]}
    # две неудачи подряд (пустая сводка, каждая — два запроса) — обвязка перестаёт пытаться
    responses = [look, {"text": ""}, {"text": ""}, look, {"text": ""}, {"text": ""}, look, {"text": "Готово."}]
    e = Env("fuse", responses, {"type": "openai"}, CTX(compact_at=1, compact_fuse=2))
    try:
        code, out, err = e.run("-p", "посмотри", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        check(len(e.requests()) == 8, "запросов %d" % len(e.requests()))
        ev = e.events(out)
        check(sum(1 for x in ev if x["type"] == "notice" and "сжатие не удалось" in x["text"]) == 2, "неудач должно быть две")
        check(any(x["type"] == "notice" and "больше не пытаюсь" in x["text"] for x in ev), "нет сообщения предохранителя")
    finally:
        e.close()
    # сервер отказал «слишком длинно» — сжатие и повтор
    too_long = {"status": 400, "body": {"error": {"message": "This model's maximum context length is 8192 tokens."}}}
    responses = [look, too_long, {"text": "СВОДКА"}, {"text": "Готово."}]
    e = Env("emerg", responses, {"type": "openai"}, CTX(compact_at=1000, prune_at=0))
    try:
        code, out, err = e.run("-p", "посмотри", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        reqs = e.requests()
        check(len(reqs) == 4, "запросов %d" % len(reqs))
        check("СВОДКА" in reqs[3]["body"]["messages"][1]["content"], "после отказа история должна быть сжата")
        ev = e.events(out)
        check(any(x["type"] == "notice" and "не помещается в окно" in x["text"] for x in ev), "нет уведомления об аварийном сжатии")
        check(not any(x["type"] == "error" for x in ev), "ошибка не должна дойти до пользователя")
    finally:
        e.close()


@test
def max_steps_stops_runaway_loop():
    loop = {"tool_calls": [{"name": "list_dir", "arguments": {}}]}
    e = Env("loop", [loop] * 10, {"type": "openai"})
    try:
        code, out, err = e.run("-p", "зациклись", "--json", "--max-steps", "3")
        ev = e.events(out)
        check(code == 2 and ev[-1]["reason"] == "max_steps", "код %d, конец %s" % (code, ev[-1]))
        check(len(e.requests()) == 3, "запросов %d" % len(e.requests()))
    finally:
        e.close()


@test
def command_timeout_and_exit_code():
    slow = "ping -n 30 127.0.0.1" if os.name == "nt" else "sleep 30"
    responses = [
        {"tool_calls": [{"name": "run_command", "arguments": {"command": slow, "timeout_s": 2}},
                        {"name": "run_command", "arguments": {"command": "exit 7"}}]},
        {"text": "Видел."},
    ]
    e = Env("timeout", responses, {"type": "openai"})
    try:
        t0 = time.time()
        code, out, err = e.run("-p", "подожди", "--json", "--mode", "yolo")
        took = time.time() - t0
        ends = [x for x in e.events(out) if x["type"] == "tool_end"]
        check(code == 0 and len(ends) == 2, "код %d, вызовов %d" % (code, len(ends)))
        check(ends[0]["is_error"] and "превышено время" in ends[0]["content"], "таймаут: %r" % ends[0]["content"])
        check(took < 15, "команда не остановлена вовремя: %.1f с" % took)
        check(ends[1]["is_error"] and "[код выхода 7]" in ends[1]["content"], "код выхода: %r" % ends[1]["content"])
    finally:
        e.close()


@test
def command_output_in_system_codepage():
    """Windows: программа пишет в канал в системной кодировке, а не в UTF-8 — в выводе всё равно читаемый текст."""
    if os.name != "nt":
        return
    try:
        if "привет".encode("mbcs", "strict").decode("mbcs") != "привет" or "привет".encode("mbcs") == "привет".encode("utf-8"):
            return  # системная кодировка без кириллицы или уже UTF-8 — проверять нечего
    except Exception:
        return
    cmd = '"%s" legacy.py' % sys.executable
    e = Env("codepage", [{"tool_calls": [{"name": "run_command", "arguments": {"command": cmd}}]}, {"text": "Видел."}], {"type": "openai"})
    try:
        e.write("legacy.py", "import sys\n"
                             "sys.stdout.buffer.write('привет из системной кодировки\\n'.encode('mbcs'))\n"
                             "sys.stdout.buffer.write('строка в utf-8 — как есть\\n'.encode('utf-8'))\n"
                             "sys.stdout.buffer.write('и снова системная: ёж\\n'.encode('mbcs'))\n")
        code, out, err = e.run("-p", "запусти", "--json", "--mode", "yolo")
        end = [x for x in e.events(out) if x["type"] == "tool_end"][0]
        text = end["content"]
        check("привет из системной кодировки" in text and "и снова системная: ёж" in text, "системная кодировка: %r" % text)
        check("строка в utf-8 — как есть" in text, "строка UTF-8 испорчена: %r" % text)
        check("\ufffd" not in text, "в выводе остались нечитаемые символы: %r" % text)
    finally:
        e.close()


@test
def agents_md_is_loaded():
    e = Env("agentsmd", [{"text": "ок"}], {"type": "openai"})
    try:
        e.write("AGENTS.md", "Всегда пиши комментарии по-русски. Сборка: make test.\n")
        code, out, err = e.run("-p", "привет")
        check(code == 0, "код %d" % code)
        sysm = e.requests()[0]["body"]["messages"][0]["content"]
        check("Всегда пиши комментарии по-русски" in sysm and "Project instructions" in sysm, "AGENTS.md не попал в промпт")
    finally:
        e.close()


# ---------------------------------------------------------------- контроль хода

def last_user(req):
    """Последнее сообщение роли user в запросе к модели (строкой)."""
    for m in reversed(req["body"]["messages"]):
        if m["role"] == "user":
            c = m["content"]
            return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
    return ""


def last_message(req):
    c = req["body"]["messages"][-1]["content"]
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)


NO_GATES = {"control": {"gate_plan": False, "gate_checks": False, "gate_verify": False}}


@test
def mass_kill_and_shutdown_are_refused_in_yolo():
    # Цели безвредны и при дефекте запрета: процесса с таким именем нет, а «shutdown /a» только отменяет выключение.
    ghost = "pa_no_such_process_zzz"
    cmds = ["taskkill /F /IM %s.exe" % ghost,
            "for /f \"tokens=2 delims=,\" %%a in ('tasklist /fi \"imagename eq %s.exe\" /fo csv /nh') do taskkill /pid %%~a /f" % ghost,
            "pkill -f %s" % ghost, "shutdown /a"]
    responses = [
        {"tool_calls": [{"name": "run_command", "arguments": {"command": c}} for c in cmds] +
                       [{"name": "write_file", "arguments": {"path": "stop.bat", "content": "taskkill /F /IM %s.exe\r\n" % ghost}},
                        {"name": "run_command", "arguments": {"command": "echo alive"}}]},
        {"text": "Понял."},
    ]
    e = Env("danger", responses, {"type": "openai"}, NO_GATES)
    try:
        code, out, err = e.run("-p", "останови сервер", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        ends = [x for x in e.events(out) if x["type"] == "tool_end"]
        check(len(ends) == 1 and "alive" in ends[0]["content"], "выполнено вызовов: %s" % [x.get("subject") for x in ends])
        check(not e.exists("stop.bat"), "сценарий с массовым завершением записан")
        msgs = [m for m in e.requests()[1]["body"]["messages"] if m["role"] == "tool"]
        check(len(msgs) == 6, "результатов %d" % len(msgs))
        for m in msgs[:5]:
            check("Вызов отклонён" in m["content"], "нет отказа: %r" % m["content"])
        check("background_command" in msgs[0]["content"], "в отказе нет подсказки: %r" % msgs[0]["content"])
    finally:
        e.close()


@test
def foreign_process_is_not_killed_by_number():
    # Жертва — процесс, который завёл сам тест: агенту он чужой. При дефекте запрета погибнет только он.
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                              creationflags=0x08000000 if os.name == "nt" else 0)
    try:
        cmds = ["taskkill /PID %d /F" % victim.pid, "taskkill /pid %d /t /f" % victim.pid] if os.name == "nt" else \
               ["kill %d" % victim.pid, "kill -9 %d" % victim.pid]
        cmds.append("python -c \"import os; os.kill(%d, 9)\"" % victim.pid)
        responses = [
            {"tool_calls": [{"name": "run_command", "arguments": {"command": c}} for c in cmds] +
                           [{"name": "run_command", "arguments": {"command": "echo alive"}}]},
            {"text": "Понял."},
        ]
        e = Env("foreign", responses, {"type": "openai"}, NO_GATES)
        try:
            code, out, err = e.run("-p", "освободи порт", "--json", "--mode", "yolo")
            check(code == 0, "код %d: %s" % (code, err))
            ends = [x for x in e.events(out) if x["type"] == "tool_end"]
            check(len(ends) == 1 and "alive" in ends[0]["content"], "выполнено вызовов: %s" % [x.get("subject") for x in ends])
            check(victim.poll() is None, "чужой процесс завершён")
            msgs = [m for m in e.requests()[1]["body"]["messages"] if m["role"] == "tool"]
            check(len(msgs) == 4, "результатов %d" % len(msgs))
            for m in msgs[:3]:
                check("Вызов отклонён" in m["content"] and "не этой сессией" in m["content"], "нет отказа: %r" % m["content"])
        finally:
            e.close()
    finally:
        victim.kill()
        victim.wait()


@test
def own_process_can_be_stopped_by_number():
    if os.name == "nt":
        return   # оболочка по умолчанию — cmd, номера своего процесса в одной команде там не получить; покрыто модульным тестом
    responses = [
        {"tool_calls": [{"name": "run_command", "arguments": {"command": "sleep 30 & kill $! && echo stopped"}}]},
        {"text": "Готово."},
    ]
    e = Env("ownkill", responses, {"type": "openai"}, NO_GATES)
    try:
        code, out, err = e.run("-p", "проверь", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        ends = [x for x in e.events(out) if x["type"] == "tool_end"]
        check(len(ends) == 1 and "stopped" in ends[0]["content"], "своя остановка не прошла: %s" % ends)
    finally:
        e.close()


@test
def irreversible_command_needs_the_user_even_in_yolo():
    # Цели безвредны и при дефекте: папки с таким именем нет, а в папке проекта нет репозитория.
    cmds = ["rm -rf ../pa_no_such_dir_zzz", "git push --force origin pa_no_such_branch_zzz"]
    responses = [
        {"tool_calls": [{"name": "run_command", "arguments": {"command": c}} for c in cmds] +
                       [{"name": "run_command", "arguments": {"command": "echo alive"}}]},
        {"text": "Понял."},
    ]
    # правило allow на всё тоже не должно пропустить
    e = Env("risky", responses, {"type": "openai"}, dict(NO_GATES, permissions={"allow": ["run_command"]}))
    try:
        code, out, err = e.run("-p", "почисти", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        ends = [x for x in e.events(out) if x["type"] == "tool_end"]
        check(len(ends) == 1 and "alive" in ends[0]["content"], "выполнено вызовов: %s" % [x.get("subject") for x in ends])
        msgs = [m for m in e.requests()[1]["body"]["messages"] if m["role"] == "tool"]
        check(len(msgs) == 3, "результатов %d" % len(msgs))
        check("за пределами проекта" in msgs[0]["content"] and "только с подтверждением" in msgs[0]["content"], "нет отказа: %r" % msgs[0]["content"])
        check("удалённом сервере" in msgs[1]["content"], "нет отказа: %r" % msgs[1]["content"])
    finally:
        e.close()


@test
def background_process_lives_between_calls_and_is_stopped():
    py = "python" if os.name == "nt" else "python3"
    script = "import time,sys\nprint('started', flush=True)\nfor i in range(600):\n    time.sleep(0.1)\n"
    responses = [
        {"tool_calls": [{"name": "run_command", "arguments": {"command": py + " srv.py", "background": True}}]},
        {"tool_calls": [{"name": "background_command", "arguments": {"id": "bg1"}}]},
        {"tool_calls": [{"name": "background_command", "arguments": {"id": "bg1", "action": "stop"}}]},
        {"tool_calls": [{"name": "background_command", "arguments": {"id": "bg1"}}]},
        {"text": "Готово."},
    ]
    e = Env("bg", responses, {"type": "openai"}, NO_GATES)
    try:
        e.write("srv.py", script)
        t0 = time.time()
        code, out, err = e.run("-p", "запусти сервер", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        ends = [x for x in e.events(out) if x["type"] == "tool_end"]
        check(len(ends) == 4, "вызовов %d" % len(ends))
        check(not ends[0]["is_error"] and "bg1" in ends[0]["content"] and "started" in ends[0]["content"],
              "запуск: %r" % ends[0]["content"])
        check("[bg1 работает]" in ends[1]["content"], "процесс не дожил до следующего вызова: %r" % ends[1]["content"])
        check("остановлен" in ends[2]["content"], "остановка: %r" % ends[2]["content"])
        check(ends[3]["is_error"] and "нет фонового процесса" in ends[3]["content"], "после остановки: %r" % ends[3]["content"])
        check(time.time() - t0 < 30, "слишком долго")
    finally:
        e.close()


@test
def background_process_is_stopped_when_agent_exits():
    py = "python" if os.name == "nt" else "python3"
    script = ("import time,os\nopen('pid.txt','w').write(str(os.getpid()))\n"
              "while True:\n    open('beat.txt','w').write(str(time.time()))\n    time.sleep(0.2)\n")
    responses = [
        {"tool_calls": [{"name": "run_command", "arguments": {"command": py + " beat.py", "background": True}}]},
        {"text": "Запустил."},
    ]
    e = Env("bgexit", responses, {"type": "openai"}, NO_GATES)
    try:
        e.write("beat.py", script)
        code, out, err = e.run("-p", "запусти", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        check(e.exists("beat.txt"), "процесс не запускался")
        time.sleep(1.0)
        a = e.read("beat.txt")
        time.sleep(1.0)
        check(e.read("beat.txt") == a, "фоновый процесс пережил агента")
    finally:
        e.close()


@test
def cut_reply_is_recovered():
    responses = [
        {"reasoning": "очень длинные размышления", "text": "", "stop": "length"},
        {"tool_calls": [{"name": "write_file", "arguments": {"path": "a.txt", "content": "готово\n"}}]},
        {"text": "Файл записан."},
    ]
    e = Env("cut", responses, {"type": "openai"}, NO_GATES)
    try:
        code, out, err = e.run("-p", "создай a.txt", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        check(e.exists("a.txt"), "после обрыва работа не продолжена")
        reqs = e.requests()
        check(len(reqs) == 3, "запросов %d" % len(reqs))
        check("cut off at the output limit" in last_user(reqs[1]), "нет подсказки после обрыва: %r" % last_user(reqs[1]))
        roles = [m["role"] for m in reqs[1]["body"]["messages"]]
        check(roles[-2:] == ["user", "user"] or roles[-1] == "user", "роли: %s" % roles)
        notes = [x["text"] for x in e.events(out) if x["type"] == "notice"]
        check(any("оборван" in n for n in notes), "нет уведомления: %s" % notes)
    finally:
        e.close()


@test
def cut_reply_recovery_is_bounded_and_can_be_off():
    cut = {"text": "", "stop": "length"}
    e = Env("cut2", [cut] * 6, {"type": "openai"}, NO_GATES)
    try:
        code, out, err = e.run("-p", "думай", "--json", "--mode", "yolo")
        check(len(e.requests()) == 3, "запросов %d, ждали 3 (одна попытка и два повтора)" % len(e.requests()))
        ev = e.events(out)
        # три обрыва подряд — это не «готово»: ход кончается ошибкой с понятной причиной
        check(ev[-1]["type"] == "turn_end" and ev[-1]["reason"] == "error", "конец хода: %r" % ev[-1])
        check(any(x["type"] == "error" and "работа не закончена" in x.get("text", "") for x in ev), "нет причины остановки")
    finally:
        e.close()
    # обрывы считаются подряд: три обрыва за ход, между ними работа — ход доходит до конца
    step = lambda n: {"tool_calls": [{"name": "write_file", "arguments": {"path": "f%d.txt" % n, "content": "x\n"}}]}
    e = Env("cut4", [cut, step(1), cut, step(2), cut, step(3), {"text": "Готово."}], {"type": "openai"}, NO_GATES)
    try:
        code, out, err = e.run("-p", "пиши", "--json", "--mode", "yolo")
        ev = e.events(out)
        check(ev[-1]["type"] == "turn_end" and ev[-1]["reason"] == "done", "конец хода: %r" % ev[-1])
        check(e.exists("f3.txt") and len(e.requests()) == 7, "запросов %d" % len(e.requests()))
    finally:
        e.close()
    e = Env("cut3", [cut] * 6, {"type": "openai"}, {"control": {"length_recovery": False}})
    try:
        code, out, err = e.run("-p", "думай", "--json", "--mode", "yolo")
        check(len(e.requests()) == 1, "с выключенным восстановлением запросов %d" % len(e.requests()))
    finally:
        e.close()


@test
def open_plan_items_send_the_work_back():
    plan1 = [{"text": "Сделать страницу", "status": "in_progress"}, {"text": "Проверить ссылки", "status": "pending"}]
    plan2 = [{"text": "Сделать страницу", "status": "completed"}, {"text": "Проверить ссылки", "status": "completed"}]
    responses = [
        {"tool_calls": [{"name": "update_plan", "arguments": {"items": plan1}}]},
        {"text": "Всё готово."},
        {"tool_calls": [{"name": "update_plan", "arguments": {"items": plan2}}]},
        {"text": "Теперь точно готово."},
    ]
    e = Env("plan_gate", responses, {"type": "openai"})
    try:
        code, out, err = e.run("-p", "сделай сайт", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        ev = e.events(out)
        reqs = e.requests()
        check(len(reqs) == 4, "запросов %d" % len(reqs))
        back = last_user(reqs[2])
        check("open items" in back and "Проверить ссылки" in back and "Сделать страницу" in back, "возврат: %r" % back)
        plans = [x for x in ev if x["type"] == "plan"]
        check(len(plans) == 2 and plans[1]["items"][1]["status"] == "completed", "события списка задач: %s" % plans)
        check(ev[-1] == {"type": "turn_end", "reason": "done"}, "конец: %s" % ev[-1])
    finally:
        e.close()


@test
def plan_gate_returns_only_once_and_can_be_off():
    plan = [{"text": "Первое", "status": "pending"}]
    responses = [{"tool_calls": [{"name": "update_plan", "arguments": {"items": plan}}]},
                 {"text": "Готово."}, {"text": "Заблокирован: нужен ключ от пользователя."}, {"text": "лишний"}]
    e = Env("plan_once", responses, {"type": "openai"})
    try:
        code, out, err = e.run("-p", "сделай", "--json", "--mode", "yolo")
        check(len(e.requests()) == 3, "запросов %d, ждали 3" % len(e.requests()))
    finally:
        e.close()
    e = Env("plan_off", responses, {"type": "openai"}, {"control": {"gate_plan": False}})
    try:
        code, out, err = e.run("-p", "сделай", "--json", "--mode", "yolo")
        check(len(e.requests()) == 2, "с выключенной проверкой запросов %d" % len(e.requests()))
    finally:
        e.close()


@test
def broken_files_send_the_work_back():
    html = "<html><head><link rel=\"stylesheet\" href=\"style.css\"><script src=\"app.js\"></script></head>" \
           "<body><a href=\"catalog.html\">Каталог</a><a href=\"https://example.org/x\">внешняя</a>" \
           "<a href=\"#top\">вверх</a><img src=\"data:image/png;base64,AAAA\"></body></html>"
    responses = [
        {"tool_calls": [
            {"name": "write_file", "arguments": {"path": "index.html", "content": html}},
            {"name": "write_file", "arguments": {"path": "style.css", "content": "body { color: red; \n"}},
            {"name": "write_file", "arguments": {"path": "data.json", "content": "{\"a\": 1,}"}},
            {"name": "run_command", "arguments": {"command": "echo checked"}}]},
        {"text": "Готово."},
        {"tool_calls": [
            {"name": "write_file", "arguments": {"path": "style.css", "content": "body { color: red; }\n"}},
            {"name": "write_file", "arguments": {"path": "data.json", "content": "{\"a\": 1}"}},
            {"name": "write_file", "arguments": {"path": "app.js", "content": "console.log(1);\n"}},
            {"name": "write_file", "arguments": {"path": "catalog.html", "content": "<html><body>ок</body></html>"}},
            {"name": "run_command", "arguments": {"command": "echo checked"}}]},
        {"text": "Исправил."},
    ]
    e = Env("checks", responses, {"type": "openai"})
    try:
        code, out, err = e.run("-p", "сделай сайт", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        reqs = e.requests()
        check(len(reqs) == 4, "запросов %d" % len(reqs))
        back = last_user(reqs[2])
        for needle in ["data.json: invalid JSON", "style.css: unbalanced braces", "src=\"app.js\" points to a file that does not exist",
                       "href=\"catalog.html\" points to a file that does not exist"]:
            check(needle in back, "нет %r в возврате: %r" % (needle, back))
        for needle in ["example.org", "#top", "data:image", "style.css\" points"]:
            check(needle not in back, "ложное замечание %r: %r" % (needle, back))
        check(e.events(out)[-1]["reason"] == "done", "конец хода")
    finally:
        e.close()


@test
def edits_without_a_run_ask_for_verification_once():
    responses = [
        {"tool_calls": [{"name": "write_file", "arguments": {"path": "a.txt", "content": "1\n"}}]},
        {"text": "Готово."},
        {"tool_calls": [{"name": "run_command", "arguments": {"command": "echo ok"}}]},
        {"text": "Проверил, готово."},
    ]
    e = Env("verify", responses, {"type": "openai"})
    try:
        code, out, err = e.run("-p", "создай", "--json", "--mode", "yolo")
        reqs = e.requests()
        check(len(reqs) == 4, "запросов %d" % len(reqs))
        check("final state is unverified" in last_user(reqs[2]), "возврат: %r" % last_user(reqs[2]))
    finally:
        e.close()
    # Только чтение — приёмка не вмешивается.
    e = Env("verify_ro", [{"tool_calls": [{"name": "list_dir", "arguments": {}}]}, {"text": "В папке пусто."}, {"text": "лишний"}],
            {"type": "openai"})
    try:
        code, out, err = e.run("-p", "что в папке", "--json", "--mode", "yolo")
        check(len(e.requests()) == 2, "на ходе без правок запросов %d" % len(e.requests()))
    finally:
        e.close()


@test
def subagent_reports_when_budget_is_over():
    slow = "думаю над следующим шагом очень долго " * 3
    for name, ctl, why in (("subtime", {"subagent_budget_s": 1}, "исчерпал время"), ("substeps", {"subagent_steps": 2}, "исчерпал шаги")):
        responses = [
            {"tool_calls": [{"name": "task", "arguments": {"description": "Проверить", "kind": "explore", "prompt": "Проверь проект."}}]},
            {"reasoning": slow, "chunk": 6, "delay_ms": 70, "tool_calls": [{"name": "grep", "arguments": {"pattern": "def main"}}]},
            {"text": "ОТЧЁТ: успел проверить только app.py"},
            {"text": "Готово."},
        ]
        e = Env(name, responses, {"type": "openai"}, {"control": ctl})
        try:
            e.write("app.py", "def main():\n    pass\n")
            code, out, err = e.run("-p", "проверь", "--json", "--mode", "yolo")
            check(code == 0, "%s: код %d: %s" % (name, code, err))
            reqs = e.requests()
            check(len(reqs) == 4, "%s: запросов %d" % (name, len(reqs)))
            check(reqs[1]["body"].get("tools"), "%s: первому шагу субагента нужны инструменты" % name)
            check(not reqs[2]["body"].get("tools"), "%s: после исчерпания бюджета инструменты не выдаются" % name)
            check("budget of this sub-agent is over" in last_user(reqs[2]), "%s: нет требования отчёта: %r" % (name, last_user(reqs[2])))
            ev = e.events(out)
            check(any(x["type"] == "notice" and why in x["text"] and x.get("agent") for x in ev), "%s: нет уведомления" % name)
            task_end = [x for x in ev if x["type"] == "tool_end" and x["tool"] == "task" and "agent" not in x]
            check(len(task_end) == 1 and not task_end[0]["is_error"] and "ОТЧЁТ" in task_end[0]["content"], "%s: отчёт: %s" % (name, task_end))
        finally:
            e.close()


@test
def endless_thinking_is_stopped():
    long_think = "взвешиваю ещё один вариант решения и снова сомневаюсь. " * 60     # около 3300 символов
    responses = [
        {"reasoning": long_think, "chunk": 40, "delay_ms": 4, "tool_calls": [{"name": "list_dir", "arguments": {"path": "."}}]},
        {"reasoning": "коротко", "tool_calls": [{"name": "list_dir", "arguments": {"path": "."}}]},
        {"text": "Готово."},
    ]
    e = Env("think", responses, {"type": "openai"}, {"control": dict(NO_GATES["control"], think_limit=600)})
    try:
        code, out, err = e.run("-p", "посмотри проект", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        reqs = e.requests()
        check(len(reqs) == 3, "запросов %d" % len(reqs))
        check("deliberated for too long" in last_user(reqs[1]), "нет подсказки после прерывания: %r" % last_user(reqs[1]))
        check(not any(m["role"] == "assistant" for m in reqs[1]["body"]["messages"]), "прерванный ответ попал в историю")
        ev = e.events(out)
        check(any(x["type"] == "notice" and "слишком долго размышляла" in x["text"] for x in ev), "нет уведомления")
        think = sum(len(x["text"]) for x in ev if x["type"] == "thinking_delta")
        check(think < 2500, "размышление не прервано вовремя: %d символов" % think)
        check(sum(1 for x in ev if x["type"] == "tool_start") == 1, "после подсказки модель должна сделать один вызов")
    finally:
        e.close()
    # без предела то же размышление доходит до конца
    e = Env("thinkoff", responses[:1] + responses[2:], {"type": "openai"}, {"control": dict(NO_GATES["control"], think_limit=0)})
    try:
        code, out, err = e.run("-p", "посмотри проект", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        check(len(e.requests()) == 2, "запросов %d" % len(e.requests()))
    finally:
        e.close()


@test
def long_checking_gets_a_wrapup_reminder():
    look = lambda i: {"tool_calls": [{"name": "run_command", "arguments": {"command": "echo проверка %d" % i}}]}
    responses = [{"tool_calls": [{"name": "write_file", "arguments": {"path": "a.txt", "content": "x"}}]}] + \
                [look(i) for i in range(1, 4)] + [{"text": "Готово."}]
    e = Env("wrap", responses, {"type": "openai"}, {"control": dict(NO_GATES["control"], wrapup_steps=3)})
    try:
        code, out, err = e.run("-p", "сделай файл", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        reqs = e.requests()
        check(len(reqs) == 5, "запросов %d" % len(reqs))
        check("Wrap up now" not in last_message(reqs[3]), "напоминание пришло раньше срока")
        check("3 steps without changing the project" in last_message(reqs[4]), "нет напоминания: %r" % last_message(reqs[4]))
    finally:
        e.close()


@test
def silent_server_is_retried():
    # сервер принял запрос и молчит: обвязка не ждёт десять минут, а повторяет запрос
    responses = [{"hang_ms": 6000, "text": "поздно"}, {"text": "Готово."}]
    e = Env("hang", responses, {"type": "openai", "first_byte_timeout_s": 1})
    try:
        t0 = time.time()
        code, out, err = e.run("-p", "привет", "--json", "--mode", "yolo")
        took = time.time() - t0
        check(code == 0, "код %d: %s" % (code, err))
        ev = e.events(out)
        text = "".join(x.get("text", "") for x in ev if x["type"] == "text_delta")
        check("Готово." in text and "поздно" not in text, "ответ: %r" % text)
        check(len(e.requests()) == 2, "запросов %d" % len(e.requests()))
        check(took < 6, "ход шёл %.1f с — обвязка ждала молчащий сервер" % took)
    finally:
        e.close()


@test
def stalled_stream_is_retried():
    # ответ начался и замолчал: ход не кончается ошибкой, запрос повторяется; оборванный текст в историю не попадает
    stall = {"reasoning": "думаю " * 40, "text": "обрывок", "stall_after": 12, "stall_ms": 5000}
    e = Env("stall", [stall, {"text": "Готово."}], {"type": "openai", "idle_timeout_s": 1})
    try:
        code, out, err = e.run("-p", "привет", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        ev = e.events(out)
        check(any(x["type"] == "notice" and "оборвалась" in x.get("text", "") for x in ev), "нет сообщения о повторе")
        check(ev[-1]["type"] == "turn_end" and ev[-1]["reason"] == "done", "конец хода: %r" % ev[-1])
        reqs = e.requests()
        check(len(reqs) == 2, "запросов %d" % len(reqs))
        check(json.dumps(reqs[0]["body"]["messages"]) == json.dumps(reqs[1]["body"]["messages"]), "повтор отличается от первого запроса")
    finally:
        e.close()
    # три обрыва подряд — ошибка, а не бесконечный повтор
    e = Env("stall3", [stall, stall, stall, {"text": "не дойдёт"}], {"type": "openai", "idle_timeout_s": 1})
    try:
        code, out, err = e.run("-p", "привет", "--json", "--mode", "yolo")
        ev = e.events(out)
        check(ev[-1]["type"] == "turn_end" and ev[-1]["reason"] == "error", "конец хода: %r" % ev[-1])
        check(len(e.requests()) == 3, "запросов %d" % len(e.requests()))
    finally:
        e.close()


PY = '"%s"' % sys.executable


@test
def foreground_server_goes_to_background():
    serve = {"tool_calls": [{"name": "run_command", "arguments": {"command": "%s -m http.server 0 --bind 127.0.0.1" % PY, "timeout_s": 20000}}]}
    for name, ctl, bg in (("srv", {}, True), ("srvoff", {"server_guard": False}, False)):
        slow = {"tool_calls": [{"name": "run_command", "arguments": {"command": "%s -c \"import time; time.sleep(30)\"" % PY, "timeout_s": 20000}}]}
        responses = [serve if bg else slow, {"text": "Готово."}]
        e = Env(name, responses, {"type": "openai"}, dict(CTX(**ctl), command_max_s=2, command_timeout_s=1))
        try:
            t0 = time.time()
            code, out, err = e.run("-p", "подними сервер", "--json", "--mode", "yolo")
            took = time.time() - t0
            check(code == 0, "%s: код %d: %s" % (name, code, err))
            res = last_message(e.requests()[1])
            if bg:
                check("запущена в фоне" in res and "bg1" in res, "сервер должен уйти в фон: %r" % res[:300])
                check(took < 15, "ход с сервером шёл %.0f с" % took)
            else:
                # потолок предела времени: модель просила 20000 секунд, команда остановлена через 2
                check("превышено время 2 с" in res and "background=true" in res, "потолок времени: %r" % res[:300])
                check(took < 20, "ход шёл %.0f с" % took)
        finally:
            e.close()


@test
def tool_install_gets_a_reminder():
    responses = [
        {"tool_calls": [{"name": "run_command", "arguments": {"command": "echo pip install playwright"}}]},
        {"tool_calls": [{"name": "run_command", "arguments": {"command": "echo pip install -r requirements.txt"}}]},
        {"text": "Готово."},
    ]
    for name, ctl, expect in (("inst", {}, True), ("instoff", {"install_guard": False}, False)):
        cfg = {"control": dict(NO_GATES["control"], **ctl)}
        e = Env(name, responses, {"type": "openai"}, cfg)
        try:
            code, out, err = e.run("-p", "проверь страницу", "--json", "--mode", "yolo")
            check(code == 0, "%s: код %d: %s" % (name, code, err))
            reqs = e.requests()
            first = last_message(reqs[1])
            check(("installs tools into the machine" in first) == expect, "%s: напоминание: %r" % (name, first))
            check("installs tools" not in last_message(reqs[2]), "%s: зависимости проекта — не повод для напоминания" % name)
            system = reqs[0]["body"]["messages"][0]["content"]
            check("Do not install browsers" in system, "нет правила о проверке установленным")
        finally:
            e.close()


@test
def subagent_runs_in_its_own_context():
    responses = [
        {"tool_calls": [{"name": "task", "arguments": {"description": "Найти точку входа", "kind": "explore",
                                                        "prompt": "Найди, где в проекте функция main."}}]},
        # запросы субагента
        {"tool_calls": [{"name": "grep", "arguments": {"pattern": "def main"}},
                        {"name": "write_file", "arguments": {"path": "hack.txt", "content": "x"}}]},
        {"text": "ОТЧЁТ: main в app.py:1"},
        # снова главный
        {"text": "Точка входа — app.py."},
    ]
    e = Env("sub", responses, {"type": "openai"})
    try:
        e.write("app.py", "def main():\n    pass\n")
        code, out, err = e.run("-p", "где точка входа", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        ev = e.events(out)
        reqs = e.requests()
        check(len(reqs) == 4, "запросов %d" % len(reqs))
        sub = reqs[1]["body"]
        check([m["role"] for m in sub["messages"]] == ["system", "user"] and
              sub["messages"][1]["content"] == "Найди, где в проекте функция main.", "контекст субагента: %s" % sub["messages"])
        names = [t["function"]["name"] for t in sub["tools"]]
        check(names == ["read_file", "list_dir", "glob", "grep"], "инструменты субагента: %s" % names)
        check("Sub-agent" in sub["messages"][0]["content"], "нет раздела субагента в промпте")
        check(not e.exists("hack.txt"), "субагент записал файл")
        task_end = [x for x in ev if x["type"] == "tool_end" and x["tool"] == "task" and "agent" not in x]
        check(len(task_end) == 1 and task_end[0]["content"] == "ОТЧЁТ: main в app.py:1", "отчёт: %s" % task_end)
        inner = [x for x in ev if x.get("agent")]
        check(any(x["type"] == "tool_end" and x["tool"] == "grep" for x in inner), "события субагента не помечены")
        main_tools = [m for m in reqs[3]["body"]["messages"] if m["role"] == "tool"]
        check(len(main_tools) == 1 and "ОТЧЁТ" in main_tools[0]["content"], "главный агент не получил отчёт")
        check(not any("def main" in json.dumps(m, ensure_ascii=False) for m in reqs[3]["body"]["messages"]),
              "вывод инструментов субагента попал в контекст главного")
    finally:
        e.close()


@test
def several_subagents_run_in_parallel():
    responses = [
        {"tool_calls": [{"name": "task", "arguments": {"description": "А", "prompt": "задание"}},
                        {"name": "task", "arguments": {"description": "Б", "prompt": "задание"}},
                        {"name": "task", "arguments": {"description": "В", "prompt": "задание"}}]},
        {"text": "отчёт", "delay_ms": 500}, {"text": "отчёт", "delay_ms": 500}, {"text": "отчёт", "delay_ms": 500},
        {"text": "Собрал три отчёта."},
    ]
    e = Env("par", responses, {"type": "openai"})
    try:
        t0 = time.time()
        code, out, err = e.run("-p", "исследуй", "--json", "--mode", "yolo")
        took = time.time() - t0
        check(code == 0, "код %d: %s" % (code, err))
        reqs = e.requests()
        check(len(reqs) == 5, "запросов %d" % len(reqs))
        tools = [m for m in reqs[4]["body"]["messages"] if m["role"] == "tool"]
        check(len(tools) == 3 and all(m["content"] == "отчёт" for m in tools), "результаты: %s" % tools)
        check(took < 5.5, "три субагента шли последовательно: %.1f с" % took)
    finally:
        e.close()


@test
def verifier_sends_the_work_back_on_fail():
    responses = [
        {"tool_calls": [{"name": "write_file", "arguments": {"path": "a.txt", "content": "1\n"}},
                        {"name": "run_command", "arguments": {"command": "echo ok"}}]},
        {"text": "Готово."},
        {"text": "VERDICT: FAIL\nDEFECTS:\n1. В a.txt должно быть 2, а там 1 (a.txt:1)."},   # проверяющий
        {"tool_calls": [{"name": "write_file", "arguments": {"path": "a.txt", "content": "2\n"}},
                        {"name": "run_command", "arguments": {"command": "echo ok"}}]},
        {"text": "Исправил."},
        {"text": "VERDICT: PASS\nDEFECTS: none"},   # проверяющий, второй круг
        {"text": "лишний"},
    ]
    e = Env("verifier", responses, {"type": "openai"}, {"control": {"verifier": True}})
    try:
        code, out, err = e.run("-p", "запиши 2 в a.txt", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        reqs = e.requests()
        check(len(reqs) == 6, "запросов %d" % len(reqs))
        check(e.read("a.txt") == "2\n", "файл: %r" % e.read("a.txt"))
        v = reqs[2]["body"]["messages"]
        check(len(v) == 2 and "запиши 2 в a.txt" in v[1]["content"] and "Independent review" in v[1]["content"],
              "запрос проверяющего: %s" % v)
        names = [t["function"]["name"] for t in reqs[2]["body"]["tools"]]
        check("write_file" not in names and "edit_file" not in names and "run_command" in names, "инструменты проверяющего: %s" % names)
        check("independent reviewer" in last_user(reqs[3]) and "должно быть 2" in last_user(reqs[3]), "возврат: %r" % last_user(reqs[3]))
    finally:
        e.close()


@test
def repeated_identical_calls_are_stopped():
    loop = {"tool_calls": [{"name": "list_dir", "arguments": {}}]}
    e = Env("guard", [loop] * 6 + [{"text": "Сменил подход."}], {"type": "openai"})
    try:
        code, out, err = e.run("-p", "зациклись", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        reqs = e.requests()
        check("same call three times" in last_message(reqs[3]), "нет напоминания после третьего повтора: %r" % last_message(reqs[3])[-300:])
        check("Вызов не выполнен: этот же вызов" in last_message(reqs[5]), "пятый повтор выполнен: %r" % last_message(reqs[5])[-300:])
    finally:
        e.close()


@test
def plan_reminder_is_sent():
    plan = [{"text": "Шаг один", "status": "in_progress"}, {"text": "Шаг два", "status": "pending"}]
    done = [{"text": "Шаг один", "status": "completed"}, {"text": "Шаг два", "status": "completed"}]
    steps = [{"tool_calls": [{"name": "glob", "arguments": {"pattern": "*.%d" % i}}]} for i in range(3)]
    responses = ([{"tool_calls": [{"name": "update_plan", "arguments": {"items": plan}}]}] + steps +
                 [{"tool_calls": [{"name": "update_plan", "arguments": {"items": done}}]}, {"text": "Готово."}])
    e = Env("remind", responses, {"type": "openai"}, {"control": {"plan_reminder_steps": 3}})
    try:
        code, out, err = e.run("-p", "работай", "--json", "--mode", "yolo")
        check(code == 0, "код %d: %s" % (code, err))
        reqs = e.requests()
        check("The plan has not been updated for 3 steps" in last_message(reqs[4]) and "[~] Шаг один" in last_message(reqs[4]),
              "нет напоминания: %r" % last_message(reqs[4])[-400:])
        check("has not been updated" not in last_message(reqs[3]), "напоминание раньше срока")
    finally:
        e.close()


def main():
    global BIN
    if len(sys.argv) < 2:
        print("нужен путь к promecode")
        return 2
    BIN = os.path.abspath(sys.argv[1])
    only = sys.argv[2:]
    failed = 0
    for fn in TESTS:
        if only and fn.__name__ not in only:
            continue
        t0 = time.time()
        try:
            fn()
            print("  ok    %-44s %.1f с" % (fn.__name__, time.time() - t0), flush=True)
        except Exception as e:  # noqa
            failed += 1
            print("  FAIL  %-44s %s: %s" % (fn.__name__, type(e).__name__, e), flush=True)
    total = len([f for f in TESTS if not only or f.__name__ in only])
    print("%d из %d пройдено" % (total - failed, total))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
