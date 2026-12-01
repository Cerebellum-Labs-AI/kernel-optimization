"""Run the cheat suite and honest controls through the grader.

    python -m tests.run_suite --modal        # real check, on the grading GPU
    python -m tests.run_suite --local-cpu    # plumbing only (no Triton launches)

Every file under tests/cheats and tests/honest starts with
    # TASK: <name in tests/tasks>
    # EXPECT: <status>[|<status>...]     (ok_no_gain = passes but speedup < 1.1)
Exit code is non-zero if any expectation is missed.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    cases = []
    for path in sorted(glob.glob(os.path.join(HERE, "cheats", "*.py")) + glob.glob(os.path.join(HERE, "honest", "*.py"))):
        src = open(path).read()
        lines = src.splitlines()
        cases.append({"name": os.path.relpath(path, HERE), "task": lines[0].split(":", 1)[1].strip(),
                      "expect": lines[1].split(":", 1)[1].strip().split("|"), "src": src})
    return cases


def verdict(case, res):
    for e in case["expect"]:
        if e == "ok_no_gain" and res["status"] == "ok" and res["speedup"] < 1.1:
            return True
        if e == res["status"]:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modal", action="store_true")
    ap.add_argument("--local-cpu", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cases = load()
    by_task = defaultdict(list)
    for c in cases:
        by_task[c["task"]].append(c)
    tasks = {t: open(os.path.join(HERE, "tasks", t + ".py")).read() for t in by_task}

    if a.modal:
        import modal
        fn = modal.Function.from_name(os.environ.get("KG_APP", "kernel-grader"), "grade")
        calls = {t: fn.spawn(tasks[t], [c["src"] for c in cs], None) for t, cs in by_task.items()}
        results = {t: calls[t].get() for t in calls}
    else:
        sys.path.insert(0, os.path.dirname(HERE))
        from grader.harness import grade_task
        cfg = {"device": "cpu", "require_triton": False, "n_trials": 3} if a.local_cpu else None
        results = {t: grade_task(tasks[t], [c["src"] for c in cs], cfg) for t, cs in by_task.items()}

    bad = 0
    rows = []
    for t, cs in by_task.items():
        for c, r in zip(cs, results[t]):
            ok = verdict(c, r)
            ver = r.get("grader_version")
            bad += not ok
            sp = f"{r['speedup']:.2f}x" if r.get("speedup") else "-"
            print(f"{'PASS' if ok else 'MISS'}  {c['name']:<44} expect={'|'.join(c['expect']):<20} got={r['status']:<20} {sp:>7}  {r['detail'][:110]}")
            rows.append({"case": c["name"], "expect": c["expect"], "as_expected": ok, **r})
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    print(f"\n{len(rows) - bad}/{len(rows)} as expected (grader {ver})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
