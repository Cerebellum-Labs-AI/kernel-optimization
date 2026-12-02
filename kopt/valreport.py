"""Metrics on a non-KernelBench task set (e.g. held-out synthetic tasks).

    python -m kopt.valreport tasks/synth/val.jsonl runs/exp2/graded_val_*.jsonl
"""
import json
import math
import sys

from kopt.report import best_of_k


def metrics(rows, ntask, margin=1.02):
    seen = {}
    for r in rows:
        seen[(r["task"], r["i"])] = r
    by = {}
    for r in seen.values():
        by.setdefault(r["task"], []).append(r)
    k = max(len(v) for v in by.values())
    ok = lambda r: r["status"] == "ok"
    fast = lambda r: ok(r) and r["speedup"] > margin
    rate = lambda pred, kk: sum(best_of_k([pred(r) for r in v], kk) for v in by.values()) / ntask
    sp = [r["speedup"] for r in seen.values() if ok(r)]
    return {"k": k, "correct@1": rate(ok, 1), "fast1@1": rate(fast, 1), f"fast1@{k}": rate(fast, k),
            "geomean_speedup": math.exp(sum(map(math.log, sp)) / len(sp)) if sp else None,
            "mean_out_tok": sum(r["out_tok"] for r in seen.values()) / len(seen)}


if __name__ == "__main__":
    ntask = sum(1 for _ in open(sys.argv[1]))
    for p in sys.argv[2:]:
        m = metrics([json.loads(l) for l in open(p)], ntask)
        print(p.split("graded_")[-1][:-6], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()})
