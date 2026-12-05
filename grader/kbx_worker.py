"""Grade one KernelBenchX candidate inside the container. Runs as a subprocess: python -m grader.kbx_worker job.json out.json

Correctness is the benchmark's own: the candidate file (implementation + the task's test code) is run and
its `test_results` compared with the golden file's by the benchmark's `compare_python_files`
(EVAL/1_exe_acc.py, fetched unmodified into /kbx).

Added by this project, reported separately and not part of the benchmark's verdict:
  - an audit of what the entry function does: Triton kernel launches and non-trivial torch ops per call;
  - timing of the task's test function, candidate vs the golden PyTorch implementation.
"""
import importlib.util
import json
import os
import runpy
import statistics
import sys
import time
import traceback
import types

ROOT = os.environ.get("KBX_ROOT", "/kbx")
SEP = "#" * 146
SMALL = 4096          # torch math on tensors up to this size is not counted as compute (scalars, shape maths)
N_TRIALS = 15


def main(job_path, out_path):
    job = json.load(open(job_path))
    res = {"status": "crash", "detail": ""}

    def done():
        json.dump(res, open(out_path, "w"))

    os.chdir(ROOT)
    sys.path.insert(0, os.path.join(ROOT, "utils"))
    import torch
    from grader import worker as W
    from correction_utils import impl_must_export_kernel
    from quantization_checker import check_quantization_task

    stem = os.path.splitext(os.path.basename(job["file"]))[0]
    code = job["code"]
    ok, msg = impl_must_export_kernel(code, stem)
    if not ok:
        res.update(status="entry_fail", detail=msg)
        return done()
    try:
        res["quant_ok"], res["quant_msg"] = check_quantization_task(code, job["file"])
    except Exception as e:
        res["quant_ok"], res["quant_msg"] = None, f"checker error: {e}"

    # audit state lives in a module so the candidate file can reach it after runpy
    S = {"audit": True, "calls": 0, "calls_no_launch": 0, "compute": {}, "small": {}}
    W._install_launch_counter()

    def wrap(fn):
        def inner(*a, **k):
            if not S["audit"]:
                return fn(*a, **k)
            S["calls"] += 1
            n0 = W.LAUNCHES["n"]
            with W.OpAudit(SMALL) as au:
                out = fn(*a, **k)
            for src, dst in ((au.compute, S["compute"]), (au.small_compute, S["small"])):
                for name, n in src.items():
                    dst[name] = dst.get(name, 0) + n
            if W.LAUNCHES["n"] == n0:
                S["calls_no_launch"] += 1
            return out
        inner.__name__ = getattr(fn, "__name__", stem)
        return inner

    mod = types.ModuleType("kbx_audit")
    mod.wrap = wrap
    sys.modules["kbx_audit"] = mod

    gold_path = os.path.join(ROOT, "data", "kernelbenchx", job["file"])
    gold_src = open(gold_path).read()
    test_code = gold_src.split(SEP)[-1]
    work = os.path.dirname(os.path.abspath(out_path))
    cand_path = os.path.join(work, os.path.basename(job["file"]))
    hook = f"\nimport sys as _kbx_sys\nif '{stem}' in globals():\n    {stem} = _kbx_sys.modules['kbx_audit'].wrap({stem})\n"
    open(cand_path, "w").write(code + "\n" + hook + SEP + "\n" + test_code)

    spec = importlib.util.spec_from_file_location("kbx_exe_acc", os.path.join(ROOT, "EVAL", "1_exe_acc.py"))
    exe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exe)

    def seed():
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    # Stage 1 (benchmark "call"): the file runs to completion.
    try:
        seed()
        runpy.run_path(cand_path, run_name="__main__")
    except BaseException as e:
        res.update(status="call_fail", detail=("".join(traceback.format_exception_only(type(e), e)))[-1500:])
        return done()
    res["call_ok"] = True
    audit = {"calls": S["calls"], "calls_no_launch": S["calls_no_launch"], "compute": dict(S["compute"]),
             "small": dict(S["small"]), "kernels": sorted(W.LAUNCHES["kernels"])}
    res["audit"] = audit
    res["uses_triton"] = S["calls"] > 0 and S["calls_no_launch"] == 0
    res["triton_only"] = res["uses_triton"] and not S["compute"]

    # Stage 2 (benchmark "exe"): results match the golden file under the benchmark's tolerances.
    S["audit"] = False
    thresholds = exe.load_precision_thresholds()
    ok, _, _, msg = exe.compare_python_files(cand_path, gold_path, thresholds)
    if not ok:
        res.update(status="exe_fail", detail=str(msg)[-1500:])
        return done()
    res["status"] = "ok"

    # Timing (ours): the task's test function, warm, candidate and golden interleaved, median of N_TRIALS each.
    def test_fn(path):
        seed()
        g = runpy.run_path(path, run_name="__main__")
        fns = [v for k, v in g.items() if k.startswith("test_") and callable(v)]
        return fns[0] if len(fns) == 1 else None

    def once(fn):
        seed()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3

    try:
        fc, fg = test_fn(cand_path), test_fn(gold_path)
        if fc and fg:
            once(fc), once(fg)
            tc, tg = [], []
            for _ in range(N_TRIALS):
                tc.append(once(fc))
                tg.append(once(fg))
            c, g = statistics.median(tc), statistics.median(tg)
            res.update(cand_ms=c, ref_ms=g, speedup=g / c)
    except BaseException as e:
        res["timing_error"] = repr(e)[:300]
    return done()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
