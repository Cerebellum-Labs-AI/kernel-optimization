"""Exp 0b: run every KernelBench L1/L2 reference on the grading GPU; A/A timing noise."""
import json
import sys

import modal

from kopt import kernelbench

tasks = kernelbench.load(1) + kernelbench.load(2)
fn = modal.Function.from_name("kernel-grader", "reference")
out = sys.argv[1]
with open(out, "w") as f:
    for t, r in zip(tasks, fn.map([t["src"] for t in tasks], return_exceptions=True)):
        if isinstance(r, Exception):
            r = {"ok": False, "err": repr(r)[:500]}
        f.write(json.dumps({"id": t["id"], "name": t["name"], **r}) + "\n")
        f.flush()
        print(t["id"], r.get("ok"), r.get("ref_ms"), r.get("aa_speedup"), (r.get("err") or "")[:100], flush=True)
