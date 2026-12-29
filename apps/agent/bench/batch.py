#!/usr/bin/env python3
"""Очередь прогонов без участия человека: держит заданное число прогонов одновременно, каждый
законченный принимает и дописывает итог строкой JSON. Вмешательств нет: считается только «сдал сам».

  python bench/batch.py <задания.json> --parallel 3 --out итоги.jsonl

Задания — массив объектов {"run", "harness", "level", "upstream", "variant"}; variant — поправки к
настройкам промекода (раздел control), это и есть абляции. Прогон, который уже есть, не повторяется.
Застрявший (10 минут без единого события) останавливается и принимается как есть.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runner  # noqa: E402

PRICE = {"in": 0.078, "out": 0.31, "cached": 0.0034}   # долларов за миллион токенов; выведено из счетов OpenRouter (781 запрос)
STUCK_S = 600


def cost(m):
    fresh = m["prompt_tokens"] - m["cached_tokens"]
    return round((fresh * PRICE["in"] + m["cached_tokens"] * PRICE["cached"] + m["completion_tokens"] * PRICE["out"]) / 1e6, 6)


def main():
    ap = argparse.ArgumentParser(description="Очередь прогонов сравнения")
    ap.add_argument("jobs")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.jobs, encoding="utf-8") as f:
        todo = json.load(f)
    running = []

    def log(msg):
        print(time.strftime("%H:%M:%S"), msg, flush=True)

    def finish(job, note=""):
        try:
            res = runner.accept_run(job["run"])
        except Exception as e:  # noqa: BLE001 — сбой приёмки записывается итогом, очередь идёт дальше
            res = dict(runner.summary(job["run"]), error="%s: %s" % (type(e).__name__, str(e)[:300]))
        res["label"] = job.get("label", "")
        res["note"] = note
        res["usd"] = cost(res["meter"])
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
        log("%-14s %-22s баллы %s сдал сам %s, %s с, $%s %s" % (job["run"], res["label"], res.get("score"), res.get("solo"),
                                                                 res.get("seconds"), res["usd"], note))

    while todo or running:
        limit = a.parallel
        if os.path.exists(a.out + ".parallel"):          # число одновременных прогонов можно менять на ходу
            try:
                with open(a.out + ".parallel", encoding="utf-8") as f:
                    limit = int(f.read().strip())
            except ValueError:
                pass
        while todo and len(running) < limit:
            job = todo.pop(0)
            if os.path.exists(os.path.join(runner.run_dir(job["run"]), "run.json")):
                st = runner.status(job["run"])
                if st["accept"]:
                    log("%s уже принят — пропуск" % job["run"])
                    continue
            else:
                runner.start_run(job["run"], job["harness"], job["level"], job.get("upstream"), job.get("variant"))
                log("%s запущен (%s)" % (job["run"], job.get("label", "")))
            running.append(job)
        time.sleep(10)
        for job in list(running):
            st = runner.status(job["run"])
            if st["state"] == "finished":
                running.remove(job)
                finish(job, "предел времени" if st.get("timed_out") else "")
            elif st["idle_seconds"] > STUCK_S:
                runner.stop_turn(job["run"])
                running.remove(job)
                finish(job, "застрял: остановлен")
    log("очередь пуста")


if __name__ == "__main__":
    main()
