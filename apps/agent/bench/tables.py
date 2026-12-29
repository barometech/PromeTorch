#!/usr/bin/env python3
"""Таблицы сравнения из принятых прогонов: по строке на группу прогонов.

  python bench/tables.py "OpenCode=p1-oc-low,p2-oc-low" "promecode=p7-pc-low,p8-pc-low" [--json]

Цена: для прогонов, где счётчик получил стоимость от поставщика (OpenRouter), берётся она — это
настоящие деньги. Для остальных (хаб денег не берёт) — пересчёт по тарифу PRICE, выведенному из
оплаченных запросов к DeepSeek через OpenRouter.
"""
import json
import statistics as st
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runner  # noqa: E402

PRICE = {"in": 0.078, "cached": 0.0034, "out": 0.31}   # долларов за миллион токенов; по 781 оплаченному запросу, сумма сходится со счётом в пределах 5%


def usd(m):
    if m.get("cost"):
        return m["cost"], True
    fresh = m["prompt_tokens"] - m["cached_tokens"]
    return (fresh * PRICE["in"] + m["cached_tokens"] * PRICE["cached"] + m["completion_tokens"] * PRICE["out"]) / 1e6, False


def group(name, ids):
    rows = [runner.summary(i) for i in ids]
    for r in rows:
        if r["score"] is None:
            raise SystemExit("прогон %s не принят" % r["run"])
    costs = [usd(r["meter"]) for r in rows]
    return {"name": name, "runs": len(rows), "solo": sum(1 for r in rows if r["solo"]),
            "scores": [r["score"] for r in rows], "seconds": [round(r["seconds"]) for r in rows],
            "mean_s": st.mean(r["seconds"] for r in rows),
            "requests": st.mean(r["meter"]["requests"] for r in rows),
            "out": st.mean(r["meter"]["completion_tokens"] for r in rows),
            "reasoning": st.mean(r["meter"]["reasoning_tokens"] for r in rows),
            "in": st.mean(r["meter"]["prompt_tokens"] for r in rows),
            "usd": st.mean(c for c, _ in costs), "billed": all(b for _, b in costs)}


def main():
    args = [a for a in sys.argv[1:] if a != "--json"]
    groups = [group(a.split("=", 1)[0], a.split("=", 1)[1].split(",")) for a in args]
    if "--json" in sys.argv:
        print(json.dumps(groups, ensure_ascii=False, indent=1))
        return
    print("| Вариант | Сдал сам | Баллы | Время хода, с | Среднее, с | Запросов | Токенов выхода | Цена прогона |")
    print("|---|---|---|---|---|---|---|---|")
    for g in groups:
        print("| %s | %d из %d | %s | %s | %.0f | %.0f | %s | $%.4f%s |" % (
            g["name"], g["solo"], g["runs"], " · ".join(str(x) for x in g["scores"]), " · ".join(str(x) for x in g["seconds"]),
            g["mean_s"], g["requests"], "{:,.0f}".format(g["out"]).replace(",", " "), g["usd"], "" if g["billed"] else " *"))


if __name__ == "__main__":
    main()
