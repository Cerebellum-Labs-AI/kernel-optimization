"""Markdown table of baseline metrics.  python -m kopt.table runs/exp1/graded_*.jsonl"""
import json
import sys

from kopt.report import summarize

rows = []
for p in sys.argv[1:]:
    rs = [json.loads(l) for l in open(p)]
    name = p.split("graded_")[1][:-6]
    for margin in (1.0, 1.02):
        s = summarize(rs, margin)
        for lv, d in s.items():
            rows.append((lv, name, margin, d))
for lv in ("L2", "L1"):
    print(f"\n### {lv}\n")
    print("| model | tasks | k | correct@1 | fast_1@1 | fast_1@1 (>1.02x) | fast_1 best-of-k | geomean speedup (correct) | >3x to review |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in sorted({r[1] for r in rows}):
        a = next(d for l, n, m, d in rows if l == lv and n == name and m == 1.0)
        b = next(d for l, n, m, d in rows if l == lv and n == name and m == 1.02)
        k = a["k_max"]
        g = a["geomean_speedup_of_strict_correct"]
        print(f"| {name} | {a['n_tasks']} | {k} | {a['correct_strict@1']:.3f} | {a['fast1@1']:.3f} | {b['fast1@1']:.3f} | "
              f"{a[f'fast1@{k}']:.3f} | {g:.2f}x | {a['needs_review']} |" if g else
              f"| {name} | {a['n_tasks']} | {k} | {a['correct_strict@1']:.3f} | 0 | 0 | 0 | - | 0 |")
