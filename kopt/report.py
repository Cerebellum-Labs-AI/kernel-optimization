"""Metrics from graded files.

    python -m kopt.report runs/graded_a.jsonl [runs/graded_b.jsonl ...] [--margin 1.05]

fast_p is STRICT: correct, every op in Triton, and speedup > p. All denominators are
all tasks in the level (failed or missing samples count as failures).
  @1      : expected value for one sample per task (mean over samples)
  best@k  : expected value when keeping the best of k samples per task (exact, over subsets)
"""
import json
import math
import sys
from collections import Counter, defaultdict


def best_of_k(flags, k):
    """P(at least one success among k drawn without replacement from this task's samples)."""
    n, s = len(flags), sum(flags)
    if n == 0:
        return 0.0
    k = min(k, n)
    return 1.0 - math.comb(n - s, k) / math.comb(n, k)


def fit_tasks(path="results/exp0_reference_L4.jsonl"):
    """Tasks whose reference runs on the grading GPU. Others are excluded everywhere."""
    return {r["id"] for r in map(json.loads, open(path)) if r["ok"]}


def summarize(rows, margin=1.0, ks=(1, 2, 4, 8)):
    out = {}
    fit = fit_tasks()
    rows = [r for r in rows if r["task"] in fit]
    for level in sorted({r["task"].split("_")[0] for r in rows}):
        rs = [r for r in rows if r["task"].startswith(level + "_")]
        by = defaultdict(list)
        for r in rs:
            by[r["task"]].append(r)
        ntask = sum(1 for t in fit if t.startswith(level + "_"))
        def rate(pred, k):
            return sum(best_of_k([pred(r) for r in v], k) for v in by.values()) / ntask
        strict = lambda r: r["status"] == "ok"
        sp = [r["speedup"] for r in rs if strict(r)]
        d = {"n_tasks": ntask, "samples": len(rs), "tasks_seen": len(by), "k_max": max(len(v) for v in by.values()),
             "status": dict(Counter(r["status"] for r in rs).most_common()),
             "geomean_speedup_of_strict_correct": math.exp(sum(map(math.log, sp)) / len(sp)) if sp else None,
             "needs_review": sum(1 for r in rs if r.get("needs_review") and strict(r))}
        for k in ks:
            if k > d["k_max"]:
                continue
            d[f"correct_strict@{k}"] = rate(strict, k)
            d[f"correct_hybrid@{k}"] = rate(lambda r: r["correct"], k)
            d[f"fast1@{k}"] = rate(lambda r: strict(r) and r["speedup"] > margin, k)
            d[f"fast1_hybrid@{k}"] = rate(lambda r: r["correct"] and r["speedup"] > margin, k)
        out[level] = d
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    margin = float(sys.argv[sys.argv.index("--margin") + 1]) if "--margin" in sys.argv else 1.0
    for p in args:
        rows = [json.loads(l) for l in open(p)]
        print(p)
        print(json.dumps(summarize(rows, margin), indent=1))
