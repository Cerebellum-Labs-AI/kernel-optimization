"""Build an SFT set from refinement chains.

    python -m kopt.sft_repair tasks/hard/train.jsonl runs/exp4/train runs/exp4/sft.jsonl [--max-repairs 2000]

Two kinds of example, both with the model's own reasoning kept:
  first : task -> (reasoning, code), from first attempts the grader verified as correct and faster
          than the reference; the fastest one per task.
  repair: task, previous code, grader feedback[, ...] -> (reasoning, code), from revisions that turned
          a failing or slow attempt into a correct one. Revisions that ended correct AND faster are
          preferred; correctness-only fixes fill the remainder.
"""
import json
import random
import sys

from kopt.refine import feedback, load, solved


def main(tasks_path, d, out, max_repairs=2000, seed=0):
    tasks = {t["id"]: t for t in map(json.loads, open(tasks_path))}
    S = {t: load(f"{d}/samples_t{t}.jsonl") for t in (1, 2, 3)}
    G = {t: load(f"{d}/graded_t{t}.jsonl") for t in (1, 2, 3)}
    rows = []
    best = {}
    for key, g in G[1].items():
        s = S[1][key]
        if solved(g) and s.get("thinking", "").strip() and s.get("code"):
            if key[0] not in best or g["speedup"] > best[key[0]][0]:
                best[key[0]] = (g["speedup"], s)
    for tid, (sp, s) in best.items():
        rows.append({"kind": "first", "task": tid, "speedup": sp, "src": tasks[tid]["src"], "history": [],
                     "thinking": s["thinking"], "code": s["code"].strip()})
    full, partial = [], []
    for t in (2, 3):
        for key, g in G[t].items():
            s = S[t].get(key)
            if not s or g["status"] != "ok" or not s.get("thinking", "").strip() or not s.get("code"):
                continue
            hist = []
            for u in range(1, t):
                code = S[u][key].get("code")
                hist.append({"role": "assistant", "content": f"```python\n{code}\n```" if code
                             else "(no complete code was produced)"})
                hist.append({"role": "user", "content": feedback(G[u][key])})
            prev = G[t - 1][key]
            row = {"kind": "repair", "task": key[0], "turn": t, "speedup": g["speedup"], "src": tasks[key[0]]["src"],
                   "history": hist, "thinking": s["thinking"], "code": s["code"].strip(), "from": prev["status"]}
            if solved(g):
                full.append(row)
            elif prev["status"] != "ok":       # failing -> correct (not yet fast) is still a real repair
                partial.append(row)
    rng = random.Random(seed)
    rng.shuffle(full)
    rng.shuffle(partial)
    repairs = (full + partial)[:max_repairs]
    rows += repairs
    rng.shuffle(rows)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"first-attempt examples {len(best)}; repairs available: {len(full)} to correct+fast, {len(partial)} to correct only; "
          f"used {len(repairs)}; total {len(rows)} -> {out}")


if __name__ == "__main__":
    mr = int(sys.argv[sys.argv.index("--max-repairs") + 1]) if "--max-repairs" in sys.argv else 2000
    main(sys.argv[1], sys.argv[2], sys.argv[3], mr)
