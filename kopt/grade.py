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
    if os.environ.get("KG_REF_TF32") == "1":   # grade against a PyTorch reference that may use TF32 for matmul
        cfg["ref_tf32"] = True

    # Calls are spawned (they run on Modal whether or not this process survives) and their
    # ids are journalled next to the output, so a restarted driver collects instead of resubmitting.
    journal = dst + ".calls"
    pending = {}
    if os.path.exists(journal):
        for line in open(journal):
            j = json.loads(line)
            keys = [tuple(k) for k in j["keys"]]
            if not all(k in done for k in keys):
                pending[j["call"]] = keys
    covered = {k for keys in pending.values() for k in keys}
    by_key = {(r["task"], r["i"]): r for rs in by_task.values() for r in rs}
    with open(journal, "a") as jf:
        for tid, rs in jobs:
            rs = [r for r in rs if (r["task"], r["i"]) not in covered]
            if not rs:
                continue
            call = fn.spawn(tasks[tid]["src"], [r["code"] for r in rs], cfg)
            keys = [(r["task"], r["i"]) for r in rs]
            pending[call.object_id] = keys
            jf.write(json.dumps({"call": call.object_id, "keys": keys}) + "\n")
            jf.flush()
    print(f"{len(pending)} calls outstanding", flush=True)
    import time
    n = 0
    while pending:
        progressed = False
        for cid in list(pending):
            keys = pending[cid]
            try:
                res = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError:
                continue
            except Exception as e:
                res = [{"status": "infra_error", "detail": repr(e)[:500], "correct": False,
                        "strict_ok": False, "speedup": None}] * len(keys)
            for k, g in zip(keys, res):
                r = by_key[k]
                g.pop("tb", None)
                out.write(json.dumps({"task": r["task"], "i": r["i"], "model": r["model"],
                                      "in_tok": r["in_tok"], "out_tok": r["out_tok"], **g}) + "\n")
            out.flush()
            del pending[cid]
            progressed = True
            n += len(keys)
            print(f"{n} graded, {len(pending)} calls left ({keys[0][0]}: {[g['status'] for g in res]})", flush=True)
        if not progressed:
            time.sleep(5)


if __name__ == "__main__":
    main(*sys.argv[1:])
