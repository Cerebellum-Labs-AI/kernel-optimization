"""Grade a samples file on the Modal grader.

    python -m kopt.grade runs/samples.jsonl runs/graded.jsonl

One Modal call per task (all of that task's candidates share one live reference worker).
Resumable. Samples with no extractable code are scored locally as `no_code`.
"""
import json
import os
import sys
from collections import defaultdict

import modal

from kopt.tasks import load_tasks

GRADER_VERSION = "g6"
CHUNK = 4


def main(src, dst, task_spec=None, n_trials=None):
    specs = [task_spec] if task_spec else ["kb:1", "kb:2"]
    tasks = {t["id"]: t for sp in specs for t in load_tasks(sp)}
    done = set()
    if os.path.exists(dst):
        done = {(r["task"], r["i"]) for r in map(json.loads, open(dst))}
    by_task = defaultdict(list)
    out = open(dst, "a")
    for r in map(json.loads, open(src)):
        if (r["task"], r["i"]) in done:
            continue
        if not r.get("code"):
            row = {k: r[k] for k in ("task", "i", "model", "in_tok", "out_tok")}
            row.update(status="no_code", correct=False, strict_ok=False, speedup=None,
                       detail="truncated" if "length" in str(r.get("stop")) else "no code block")
            out.write(json.dumps(row) + "\n")
            continue
        by_task[r["task"]].append(r)
    out.flush()
    jobs = []
    for tid, rs in by_task.items():
        for j in range(0, len(rs), CHUNK):
            jobs.append((tid, rs[j:j + CHUNK]))
    fn = modal.Function.from_name("kernel-grader", "grade")
    # tighter limits than the grader defaults: broken kernels should fail fast
    cfg = {"first_call_timeout": 120.0, "call_timeout_min": 6.0, "call_timeout_factor": 40.0}
    if n_trials:
        cfg["n_trials"] = int(n_trials)

    def call(job):
        tid, rs = job
        try:
            return job, fn.remote(tasks[tid]["src"], [r["code"] for r in rs], cfg)
        except Exception as e:
            return job, [{"status": "infra_error", "detail": repr(e)[:500], "correct": False,
                          "strict_ok": False, "speedup": None}] * len(rs)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    n = 0
    with ThreadPoolExecutor(24) as ex:
        for fut in as_completed([ex.submit(call, j) for j in jobs]):
            (tid, rs), res = fut.result()
            for r, g in zip(rs, res):
                assert g.get("grader_version", GRADER_VERSION) == GRADER_VERSION, g.get("grader_version")
                g.pop("tb", None)
                out.write(json.dumps({"task": r["task"], "i": r["i"], "model": r["model"],
                                      "in_tok": r["in_tok"], "out_tok": r["out_tok"], **g}) + "\n")
            out.flush()
            n += len(rs)
            print(f"{n} graded ({tid}: {[g['status'] for g in res]})", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
