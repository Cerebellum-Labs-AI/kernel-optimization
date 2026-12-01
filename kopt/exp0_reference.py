"""Exp 0b: run every KernelBench L1/L2 reference on the grading GPU; A/A timing noise."""
import json
import sys

import modal

from kopt import kernelbench

tasks = kernelbench.load(1) + kernelbench.load(2)
fn = modal.Function.from_name("kernel-grader", "reference")
out = sys.argv[1]
if len(sys.argv) > 2:  # retry only tasks that failed in a previous file
    bad = {json.loads(l)["id"] for l in open(sys.argv[2]) if not json.loads(l)["ok"]}
    tasks = [t for t in tasks if t["id"] in bad]
with open(out, "w") as f:
    def call(t):
        try:
            return t, fn.remote(t["src"])
        except Exception as e:
            return t, {"ok": False, "err": repr(e)[:500]}
    from concurrent.futures import ThreadPoolExecutor, as_completed
    ex = ThreadPoolExecutor(40)
    for fut in as_completed([ex.submit(call, t) for t in tasks]):
        t, r = fut.result()
        f.write(json.dumps({"id": t["id"], "name": t["name"], **r}) + "\n")
        f.flush()
        print(t["id"], r.get("ok"), r.get("ref_ms"), r.get("aa_speedup"), (r.get("err") or "")[:100], flush=True)
