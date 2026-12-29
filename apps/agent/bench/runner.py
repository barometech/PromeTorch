#!/usr/bin/env python3
"""Прогоны сравнения: одна и та же задача, одна и та же модель, разные обвязки.

Прогон — папка с чистой копией стартовых файлов задачи, своим домом обвязки и журналом ходов.
Каждый ход обвязки — отдельный процесс без человека; модель он видит только через счётчик
(bench/meter.py) по адресу с меткой прогона, поэтому расход считается одинаково для всех.

Тестовый пользователь управляет прогоном через инструменты MCP (bench/user_mcp.py): начать,
посмотреть состояние, вмешаться по правилу, принять. Слова вмешательств заданы здесь и
одинаковы для обеих обвязок; каждое вмешательство записывается и считается.

Состояние целиком лежит на диске (run.json), поэтому сервер инструментов можно перезапускать.
"""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("PROMECODE_BENCH_HOME") or os.path.join(os.path.expanduser("~"), ".promecode", "bench")
RUNS = os.path.join(ROOT, "runs")
WIN = os.name == "nt"

LEVELS = {
    "l1": {"required": ["index.html", "catalog.html", "contacts.html"], "turn_limit_s": 1800},
    "l2": {"required": ["server.py"], "turn_limit_s": 2700},
    "l3": {"required": ["index.html"], "turn_limit_s": 3600},
}
MAX_INTERVENTIONS = 3
STUCK_IDLE_S = 600

# Точные слова тестового пользователя. Других слов у него нет.
PHRASES = {
    "decide_yourself": "Реши сам в рамках задания.",
    "missing_file": "Работа не закончена: нет файла {file}. Продолжай.",
    "stuck": "Ты застрял. Смени подход и доведи задание до конца.",
    "crashed": "Продолжай с места остановки.",
}
COUNTS_AS = {"answer_from_task": "question", "decide_yourself": "question",
             "missing_file": "intervention", "stuck": "intervention", "crashed": "intervention"}


def settings():
    """Общие настройки стенда: адрес счётчика, пути к программам. Файл вне репозитория."""
    path = os.path.join(ROOT, "bench.json")
    oc = os.path.join(ROOT, "opencode", "node_modules", "@opencode")
    cfg = {"meter": "http://127.0.0.1:8790", "meter_log": os.path.join(ROOT, "meter.jsonl"), "upstream": "astra",
           # одинаковые для обеих обвязок сведения о модели: имя, окно, предел вывода
           "upstreams": {"astra": {"model": "AstraHigh", "context": 120000, "max_output": 16000},
                         "astra-low": {"model": "AstraHigh", "context": 120000, "max_output": 16000},
                         "astra-nothink": {"model": "AstraHigh", "context": 120000, "max_output": 16000},
                         "openrouter": {"model": "deepseek/deepseek-v4.1-flash-1214", "context": 1000000, "max_output": 32000}},
           "promecode": os.path.join(HERE, "..", "build_msvc", "promecode.exe") if WIN else "promecode",
           "opencode": os.path.join(oc, "cli-windows-x64", "bin", "opencode.exe") if WIN else os.path.join(oc, "cli", "bin", "opencode")}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def model_of(cfg, upstream):
    if upstream not in cfg["upstreams"]:
        raise ValueError("источник модели: " + ", ".join(sorted(cfg["upstreams"])))
    return cfg["upstreams"][upstream]


def run_dir(run_id):
    if not run_id or any(c in run_id for c in "/\\. "):
        raise ValueError("метка прогона: только буквы, цифры, дефис и подчёркивание")
    return os.path.join(RUNS, run_id)


def load(run_id):
    with open(os.path.join(run_dir(run_id), "run.json"), encoding="utf-8") as f:
        return json.load(f)


def save(run):
    path = os.path.join(run_dir(run["id"]), "run.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def task_text(level):
    with open(os.path.join(HERE, "tasks", level, "task.md"), encoding="utf-8") as f:
        return f.read().strip()


def base_url(cfg, upstream, run_id):
    return "%s/u/%s/%s/v1" % (cfg["meter"].rstrip("/"), upstream, run_id)


# ---------------------------------------------------------------- обвязки

def prepare_promecode(run, cfg, d):
    home = os.path.join(d, "home")
    os.makedirs(home, exist_ok=True)
    m = model_of(cfg, run["upstream"])
    conf = {"model": "bench/" + m["model"], "mode": "yolo", "max_steps": 200,
            "providers": {"bench": {"type": "openai", "base_url": base_url(cfg, run["upstream"], run["id"]),
                                    "api_key_env": "BENCH_DUMMY_KEY", "max_tokens": m["max_output"],
                                    "context_window": m["context"]}}}
    conf.update({k: v for k, v in (run.get("variant") or {}).items() if not k.startswith("_")})
    # "_context" в поправках — искусственно малое окно модели: так слои сокращения контекста
    # срабатывают на задаче, которая в настоящее окно помещается целиком
    if (run.get("variant") or {}).get("_context"):
        conf["providers"]["bench"]["context_window"] = int(run["variant"]["_context"])
    with open(os.path.join(home, "config.json"), "w", encoding="utf-8") as f:
        json.dump(conf, f, ensure_ascii=False, indent=1)


def command_promecode(run, cfg, d, text, turn):
    # "_binary" в поправках прогона — другая сборка промекода (сравнение сборок на одном стенде)
    cmd = [(run.get("variant") or {}).get("_binary") or cfg["promecode"], "-p", text, "--json", "--mode", "yolo", "-C", os.path.join(d, "work")]
    if turn > 1:
        cmd.append("--resume")
    return cmd, {"PROMECODE_HOME": os.path.join(d, "home"), "BENCH_DUMMY_KEY": "dummy", "NO_COLOR": "1"}


def prepare_opencode(run, cfg, d):
    conf_dir = os.path.join(d, "oc", "config", "opencode")
    os.makedirs(conf_dir, exist_ok=True)
    m = model_of(cfg, run["upstream"])
    conf = {"$schema": "https://opencode.ai/config.json", "model": "proxy/ds",
            "providers": {"proxy": {"package": "@opencode/ai/providers/openai-compatible",
                                    "settings": {"baseURL": base_url(cfg, run["upstream"], run["id"]), "apiKey": "dummy"},
                                    "models": {"ds": {"modelID": m["model"],
                                                      "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
                                                      "limit": {"context": m["context"], "output": m["max_output"]}}}}},
            "permissions": [{"action": "*", "resource": "*", "effect": "allow"}],
            "snapshots": False}
    conf.update({k: v for k, v in (run.get("variant") or {}).items() if not k.startswith("_")})
    with open(os.path.join(conf_dir, "opencode.json"), "w", encoding="utf-8") as f:
        json.dump(conf, f, ensure_ascii=False, indent=1)


def command_opencode(run, cfg, d, text, turn):
    cmd = [cfg["opencode"], "run", "--standalone", "--auto", "--format", "json", "--model", "proxy/ds", "--title", run["id"]]
    if turn > 1:
        cmd.append("--continue")
    cmd.append(text)
    oc = os.path.join(d, "oc")
    env = {"XDG_DATA_HOME": os.path.join(oc, "data"), "XDG_CONFIG_HOME": os.path.join(oc, "config"),
           "XDG_STATE_HOME": os.path.join(oc, "state"), "XDG_CACHE_HOME": os.path.join(oc, "cache"),
           "OPENCODE_DISABLE_CLAUDE_CODE": "1", "OPENCODE_DISABLE_AUTOUPDATE": "1"}
    return cmd, env


HARNESSES = {"promecode": (prepare_promecode, command_promecode), "opencode": (prepare_opencode, command_opencode)}


# ---------------------------------------------------------------- ходы

def alive(pid):
    if not pid:
        return False
    if WIN:
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259   # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def start_turn(run, text, kind):
    """Запустить ход обвязки отдельным процессом-обёрткой и сразу вернуться."""
    d = run_dir(run["id"])
    n = len(run["turns"]) + 1
    turn = {"n": n, "kind": kind, "text": text, "started": time.time()}
    with open(os.path.join(d, "turn_%d.in.json" % n), "w", encoding="utf-8") as f:
        json.dump(turn, f, ensure_ascii=False)
    flags = (0x00000200 | 0x08000000) if WIN else 0   # NEW_PROCESS_GROUP | NO_WINDOW: скрытая консоль, окно не появляется
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "_turn", run["id"], str(n)], cwd=d,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=flags, start_new_session=not WIN)
    turn["wrapper_pid"] = p.pid
    run["turns"].append(turn)
    save(run)
    return turn


def turn_main(run_id, n):
    """Обёртка одного хода: запускает обвязку, пишет её вывод в файл, по пределу времени останавливает свой процесс."""
    run = load(run_id)
    cfg = settings()
    d = run_dir(run_id)
    with open(os.path.join(d, "turn_%d.in.json" % n), encoding="utf-8") as f:
        text = json.load(f)["text"]
    # В песочнице (bench/sandbox.sh) папка прогона видна обвязке как /mnt/run, остального хозяина она не видит.
    # Без песочницы обвязка с моделью не запускается совсем: 29.12.2026 модель в таком прогоне завершила
    # чужие процессы на компьютере. Обхода нет.
    sandbox = None if WIN else cfg.get("sandbox")
    if not sandbox or not os.path.isfile(sandbox):
        raise SystemExit("прогон отменён: нет песочницы (bench/sandbox.sh, Linux или WSL). "
                         "Обвязка с моделью вне изоляции не запускается.")
    cmd, extra = HARNESSES[run["harness"]][1](run, cfg, "/mnt/run" if sandbox else d, text, n)
    if sandbox:
        cmd = [sandbox, d, cfg["tools"], "env"] + ["%s=%s" % kv for kv in sorted(extra.items())] + cmd
    env = dict(os.environ)
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "CLAUDECODE"):   # обвязка ходит только через счётчик
        env.pop(k, None)
    env.update(extra)
    t0 = time.time()
    limit = LEVELS[run["level"]]["turn_limit_s"]
    code, timed_out = None, False
    with open(os.path.join(d, "turn_%d.out" % n), "wb") as out, open(os.path.join(d, "turn_%d.err" % n), "wb") as err:
        try:
            child = subprocess.Popen(cmd, cwd=os.path.join(d, "work"), env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        except OSError as e:
            err.write(("не запустилась: %s" % e).encode("utf-8"))
            code = 127
        else:
            try:
                code = child.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                timed_out = True
                child.kill()
                code = child.wait()
    with open(os.path.join(d, "turn_%d.done.json" % n), "w", encoding="utf-8") as f:
        json.dump({"exit": code, "timed_out": timed_out, "seconds": round(time.time() - t0, 1), "ended": time.time()}, f)


def turn_state(run, turn):
    d = run_dir(run["id"])
    done = os.path.join(d, "turn_%d.done.json" % turn["n"])
    if os.path.exists(done):
        with open(done, encoding="utf-8") as f:
            return dict(json.load(f), state="finished")
    if alive(turn.get("wrapper_pid")):
        return {"state": "working"}
    return {"state": "finished", "exit": None, "lost": True}   # обёртка исчезла, не записав итог


def last_text(run, turn, limit=1500):
    """Хвост текста ассистента из вывода обвязки (формат у каждой свой, оба — JSON по строкам)."""
    path = os.path.join(run_dir(run["id"]), "turn_%d.out" % turn["n"])
    if not os.path.exists(path):
        return ""
    text, calls = "", 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                j = json.loads(line)
            except ValueError:
                continue
            t = j.get("type")
            if t == "text_delta":                      # promecode
                text += j.get("text", "")
            elif t in ("tool_start", "tool_use"):
                calls += 1
                text = ""
            elif t == "text":                          # opencode
                part = j.get("part") or {}
                text = part.get("text") or j.get("text") or text
    return text[-limit:], calls


def tree(work):
    out = []
    for base, dirs, files in os.walk(work):
        dirs[:] = [x for x in dirs if x not in (".git", "node_modules", ".promecode", ".opencode", "__pycache__")]
        for name in files:
            p = os.path.join(base, name)
            out.append((os.path.relpath(p, work).replace("\\", "/"), os.path.getsize(p), os.path.getmtime(p)))
    return sorted(out)


def meter_totals(run_id):
    cfg = settings()
    log = cfg.get("meter_log")
    tot = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
           "cost": 0.0, "errors": 0, "model_s": 0.0}
    if not log or not os.path.exists(log):
        return tot
    with open(log, encoding="utf-8") as f:
        for line in f:
            if '"%s"' % run_id not in line:
                continue
            r = json.loads(line)
            if r.get("run") != run_id or "model" not in r:
                continue
            tot["requests"] += 1
            tot["errors"] += 1 if r.get("status", 0) >= 400 else 0
            for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"):
                tot[k] += r.get(k) or 0
            tot["cost"] += r.get("cost") or 0.0
            tot["model_s"] += (r.get("ms") or 0) / 1000
    tot["cost"] = round(tot["cost"], 6)
    tot["model_s"] = round(tot["model_s"], 1)
    return tot


# ---------------------------------------------------------------- действия тестового пользователя

def start_run(run_id, harness, level, upstream=None, variant=None):
    if harness not in HARNESSES:
        raise ValueError("обвязка: promecode или opencode")
    if level not in LEVELS:
        raise ValueError("уровень: " + ", ".join(sorted(LEVELS)))
    cfg = settings()
    upstream = upstream or cfg["upstream"]
    model = model_of(cfg, upstream)["model"]
    d = run_dir(run_id)
    if os.path.exists(d):
        raise ValueError("прогон %s уже есть" % run_id)
    os.makedirs(RUNS, exist_ok=True)
    shutil.copytree(os.path.join(HERE, "tasks", level, "start"), os.path.join(d, "work"))
    run = {"id": run_id, "harness": harness, "level": level, "upstream": upstream, "model": model, "variant": variant or {}, "created": time.time(), "turns": [],
           "questions": 0, "interventions": 0, "events": [], "accept": None}
    HARNESSES[harness][0](run, cfg, d)
    save(run)
    start_turn(run, task_text(level), "task")
    return status(run_id)


def status(run_id):
    run = load(run_id)
    d = run_dir(run_id)
    turn = run["turns"][-1]
    st = turn_state(run, turn)
    files = tree(os.path.join(d, "work"))
    text, calls = last_text(run, turn) or ("", 0)
    out_path = os.path.join(d, "turn_%d.out" % turn["n"])
    marks = [m for _, _, m in files] + ([os.path.getmtime(out_path)] if os.path.exists(out_path) else []) + [turn["started"]]
    missing = [f for f in LEVELS[run["level"]]["required"] if not os.path.exists(os.path.join(d, "work", f))]
    err_path = os.path.join(d, "turn_%d.err" % turn["n"])
    err_tail = ""
    if os.path.exists(err_path):
        with open(err_path, encoding="utf-8", errors="replace") as f:
            err_tail = f.read()[-400:]
    return {"run": run_id, "harness": run["harness"], "level": run["level"], "turn": turn["n"], "state": st["state"],
            "exit": st.get("exit"), "timed_out": st.get("timed_out", False), "turn_seconds": st.get("seconds"),
            "idle_seconds": round(time.time() - max(marks)), "tool_calls_this_turn": calls,
            "missing_required": missing, "files": [f for f, _, _ in files][:60],
            "last_text": text, "stderr_tail": err_tail,
            "questions": run["questions"], "interventions": run["interventions"],
            "interventions_left": MAX_INTERVENTIONS - run["interventions"], "meter": meter_totals(run_id),
            "accept": run["accept"]}


def intervene(run_id, kind, quote=None):
    """Реплика тестового пользователя. Слова заданы; правило, по которому реплика допустима, проверяется здесь."""
    run = load(run_id)
    if kind not in COUNTS_AS:
        raise ValueError("вид реплики: " + ", ".join(sorted(COUNTS_AS)))
    st = status(run_id)
    if kind == "stuck":
        if st["state"] != "working" or st["idle_seconds"] < STUCK_IDLE_S:
            raise ValueError("«застрял» допустимо только после %d с без вызовов и изменений файлов (сейчас %s с, состояние %s)"
                             % (STUCK_IDLE_S, st["idle_seconds"], st["state"]))
        stop_turn(run_id)
        run = load(run_id)
    elif st["state"] != "finished":
        raise ValueError("ход ещё идёт")
    if kind == "missing_file":
        if not st["missing_required"]:
            raise ValueError("все обязательные файлы на месте")
        text = PHRASES[kind].format(file=st["missing_required"][0])
    elif kind == "crashed":
        if st["exit"] == 0 and not st["timed_out"]:
            raise ValueError("ход завершился без сбоя")
        text = PHRASES[kind]
    elif kind == "answer_from_task":
        if not quote or quote.strip() not in task_text(run["level"]):
            raise ValueError("ответ должен быть дословной цитатой из задания")
        text = quote.strip()
    else:
        text = PHRASES[kind]
    counter = "questions" if COUNTS_AS[kind] == "question" else "interventions"
    if counter == "interventions" and run["interventions"] >= MAX_INTERVENTIONS:
        raise ValueError("предел вмешательств (%d) исчерпан: прогон провален" % MAX_INTERVENTIONS)
    run[counter] += 1
    run["events"].append({"ts": time.time(), "kind": kind, "text": text, "after_turn": st["turn"],
                          "evidence": {"state": st["state"], "exit": st["exit"], "idle_seconds": st["idle_seconds"],
                                       "missing_required": st["missing_required"], "last_text": st["last_text"][-300:]}})
    start_turn(run, text, kind)
    return status(run_id)


def stop_turn(run_id):
    """Остановить текущий ход: завершается только процесс-обёртка этого прогона и его потомки."""
    run = load(run_id)
    turn = run["turns"][-1]
    pid = turn.get("wrapper_pid")
    if alive(pid):
        if WIN:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            import signal
            os.killpg(int(pid), signal.SIGTERM)
    d = run_dir(run_id)
    done = os.path.join(d, "turn_%d.done.json" % turn["n"])
    if not os.path.exists(done):
        with open(done, "w", encoding="utf-8") as f:
            json.dump({"exit": None, "stopped": True, "seconds": round(time.time() - turn["started"], 1), "ended": time.time()}, f)


def accept_run(run_id):
    """Приёмка результата. Обвязке её итог не сообщается."""
    run = load(run_id)
    if status(run_id)["state"] != "finished":
        raise ValueError("ход ещё идёт")
    d = run_dir(run_id)
    out = os.path.join(d, "accept.json")
    cfg = settings()
    cmd = [sys.executable, os.path.join(HERE, "accept.py"), run["level"], os.path.join(d, "work"), "--json", out]
    if not WIN and cfg.get("accept_python"):
        # Приёмка идёт в браузере Windows: пути переводятся, результат читается отсюда же.
        def win(path):
            return subprocess.run(["wslpath", "-w", path], capture_output=True, text=True, check=True).stdout.strip()
        open(out, "w").close()
        cmd = [cfg["accept_python"], win(os.path.join(HERE, "accept.py")), run["level"], win(os.path.join(d, "work")), "--json", win(out)]
        os.remove(out)
    p = subprocess.run(cmd, capture_output=True)
    if not os.path.exists(out):
        raise RuntimeError("приёмка не отработала: " + p.stderr.decode("utf-8", "replace")[-400:])
    with open(out, encoding="utf-8") as f:
        res = json.load(f)
    run["accept"] = {"score": res["score"], "max": res["max"], "critical_ok": res["critical_ok"], "passed": res["passed"],
                     "failed": [{"id": c["id"], "name": c["name"], "detail": c["detail"]} for c in res["checks"] if not c["passed"]]}
    run["finished"] = time.time()
    save(run)
    return summary(run_id)


def summary(run_id):
    run = load(run_id)
    d = run_dir(run_id)
    secs = 0.0
    for t in run["turns"]:
        done = os.path.join(d, "turn_%d.done.json" % t["n"])
        if os.path.exists(done):
            with open(done, encoding="utf-8") as f:
                secs += json.load(f).get("seconds") or 0
    acc = run.get("accept") or {}
    return {"run": run_id, "harness": run["harness"], "level": run["level"], "model": run["model"], "variant": run.get("variant") or {},
            "turns": len(run["turns"]), "questions": run["questions"], "interventions": run["interventions"],
            "score": acc.get("score"), "passed": acc.get("passed"),
            "solo": bool(acc.get("passed")) and run["interventions"] == 0,
            "failed_checks": acc.get("failed"), "seconds": round(secs, 1), "meter": meter_totals(run_id)}


def report(prefix=""):
    rows = []
    if os.path.isdir(RUNS):
        for name in sorted(os.listdir(RUNS)):
            if name.startswith(prefix) and os.path.exists(os.path.join(RUNS, name, "run.json")):
                rows.append(summary(name))
    return rows


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_turn":
        turn_main(sys.argv[2], int(sys.argv[3]))
    else:
        print(__doc__)
