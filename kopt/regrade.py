"""Drop graded rows whose verdict may change under a newer grader, so `kopt.grade` redoes them.

    python -m kopt.regrade runs/exp1/samples_x.jsonl runs/exp1/graded_x.jsonl
"""
import json
import sys

from grader.static_check import static_check

REDO = {"inconsistent_launches"}   # L1 tasks that do not fit the L4 stay excluded


def main(src, dst):
    S = {(r["task"], r["i"]): r for r in map(json.loads, open(src))}
    keep, drop = [], 0
    for g in map(json.loads, open(dst)):
        redo = g["status"] in REDO
        if g["status"] == "static_reject":
            redo = static_check(S[(g["task"], g["i"])]["code"])[0]
        if redo:
            drop += 1
        else:
            keep.append(g)
    with open(dst, "w") as f:
        for g in keep:
            f.write(json.dumps(g) + "\n")
    print(dst, "dropped", drop)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
