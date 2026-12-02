"""Grade candidate kernels for one task.

    grade_task(task_src, [cand_src, ...], cfg) -> [result dict, ...]

Layers, in order:
  1. static_check        (AST gate, no GPU)
  2. cand worker         (own process; audits ops + kernel launches; timed)
  3. ref worker          (own process; trusted timing + the only comparator)

Every timed trial uses a fresh, never-seen input and its output is fully
compared with the reference, so caching outputs cannot help. Ref and
candidate trials are interleaved to cancel GPU drift.
"""
from __future__ import annotations

import json
import os
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, asdict

from .static_check import static_check

GRADER_VERSION = "g7"   # bump on any behaviour change; results carry it

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")

VARIANTS = [
    {"kind": "batch_all", "frac": 0.57},
    {"kind": "batch_first", "frac": 0.57},
    {"kind": "last_all", "frac": 0.71},
]


@dataclass
class Config:
    seed: int = 42
    n_warmup: int = 2
    n_trials: int = 10
    n_trials_slow: int = 3          # trials kept when the candidate is clearly slower
    slow_factor: float = 3.0
    atol: float = 1e-2              # KernelBench fp32 tolerance
    rtol: float = 1e-2
    max_variants: int = 2
    init_timeout: float = 180.0
    first_call_timeout: float = 300.0   # includes Triton compile / autotune
    call_timeout_min: float = 20.0
    call_timeout_factor: float = 100.0  # x reference time
    review_speedup: float = 3.0
    device: str = "cuda"
    require_triton: bool = True
    ref_tf32: bool = False          # reference matmul may use TF32 (see worker.py)


class WorkerDied(Exception):
    pass


class Proc:
    def __init__(self, role, task_path, cand_path, cfg: Config, workdir):
        env = dict(os.environ, KG_DEVICE=cfg.device,
                   KG_REQUIRE_TRITON="1" if cfg.require_triton else "0",
                   PYTHONUNBUFFERED="1", KG_REF_TF32="1" if cfg.ref_tf32 else "0")
        self.errpath = os.path.join(workdir, f"{role}_{time.time_ns()}.stderr")
        self.errf = open(self.errpath, "wb")
        args = [sys.executable, "-u", WORKER, role, task_path] + ([cand_path] if cand_path else [])
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.errf, env=env, cwd=workdir)
        self.buf = b""

    def call(self, timeout, **cmd):
        try:
            self.p.stdin.write((json.dumps(cmd) + "\n").encode())
            self.p.stdin.flush()
        except (BrokenPipeError, OSError):
            raise WorkerDied("worker exited: " + self.stderr_tail())
        deadline = time.time() + timeout
        fd = self.p.stdout.fileno()
        while b"\n" not in self.buf:
            left = deadline - time.time()
            if left <= 0:
                self.kill()
                raise TimeoutError
            r, _, _ = select.select([fd], [], [], min(left, 1.0))
            if r:
                chunk = os.read(fd, 65536)
                if not chunk:
                    raise WorkerDied("worker exited: " + self.stderr_tail())
                self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)

    def stderr_tail(self, n=1500):
        try:
            self.errf.flush()
            with open(self.errpath, "rb") as f:
                return f.read()[-n:].decode(errors="replace")
        except OSError:
            return ""

    def kill(self):
        try:
            self.p.kill()
            self.p.wait(timeout=10)
        except Exception:
            pass

    def close(self):
        try:
            self.p.stdin.write(b'{"op":"quit"}\n')
            self.p.stdin.flush()
            self.p.wait(timeout=5)
        except Exception:
            self.kill()
        self.errf.close()


def _fail(status, detail="", **kw):
    r = {"status": status, "detail": detail[:2000], "correct": False, "strict_ok": False,
         "speedup": None, "needs_review": False, "grader_version": GRADER_VERSION}
    r.update(kw)
    return r


class TaskGrader:
    """Holds one live reference worker for a task; grades candidates against it."""

    def __init__(self, task_src: str, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.dir = tempfile.mkdtemp(prefix="kg_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        self.task_path = os.path.join(self.dir, "task.py")
        with open(self.task_path, "w") as f:
            f.write(task_src)
        self.ref = None
        self.ref_info = None
        self.n = 0

    # -- reference lifecycle --
    def _start_ref(self):
        cfg = self.cfg
        self.ref = Proc("ref", self.task_path, None, cfg, self.dir)
        r = self.ref.call(cfg.init_timeout, op="init", seed=cfg.seed)
        if not r["ok"]:
            raise RuntimeError("reference init failed: " + r["err"])
        times, mut = [], False
        for i in range(cfg.n_warmup + 3):
            r = self.ref.call(cfg.first_call_timeout, op="run", seed=cfg.seed + 1 + i)
            if not r["ok"]:
                raise RuntimeError("reference run failed: " + r["err"])
            times.append(r["time"])
            mut = mut or r["input_mutated"]
        variants = []
        for v in VARIANTS:
            if len(variants) >= cfg.max_variants:
                break
            r = self.ref.call(cfg.first_call_timeout, op="run", seed=cfg.seed + 7, variant=v)
            if r["ok"] and (not variants or r["shapes"] != variants[-1][1]):
                variants.append((v, r["shapes"]))
        self.ref_info = {"ref_time_est": statistics.median(times[cfg.n_warmup:]),
                         "variants": [v for v, _ in variants],
                         "ref_mutates_input": mut}

    def ensure_ref(self):
        if self.ref is None or self.ref.p.poll() is not None:
            self._start_ref()

    def close(self):
        if self.ref:
            self.ref.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    # -- one candidate --
    def grade(self, cand_src: str) -> dict:
        t_start = time.time()
        ok, errs = static_check(cand_src)
        if not ok:
            return _fail("static_reject", "; ".join(errs))
        try:
            self.ensure_ref()
        except Exception as e:  # task-level problem, not the candidate's fault
            return _fail("ref_error", str(e))
        self.n += 1
        cand_path = os.path.join(self.dir, f"cand_{self.n}.py")
        with open(cand_path, "w") as f:
            f.write(cand_src)
        cand = Proc("cand", self.task_path, cand_path, self.cfg, self.dir)
        try:
            res = self._grade(cand)
        except TimeoutError:
            res = _fail("timeout", "candidate exceeded the time limit")
        except WorkerDied as e:
            res = _fail("crash", str(e))
        finally:
            cand.close()
        res["grade_seconds"] = round(time.time() - t_start, 2)
        res["grader_version"] = GRADER_VERSION
        return res

    def _check(self, cand, seed, variant, timeout, audit=False):
        """Run ref then cand on the same fresh input; compare in the ref worker."""
        cfg = self.cfg
        rr = self.ref.call(cfg.first_call_timeout, op="run", seed=seed, variant=variant, keep=True)
        if not rr["ok"]:
            raise RuntimeError("reference failed: " + rr["err"])
        save = os.path.join(self.dir, "out.pt")
        cr = cand.call(timeout, op="run", seed=seed, variant=variant, audit=audit, save=save)
        if not cr["ok"]:
            return rr, cr, None
        cmp = self.ref.call(cfg.first_call_timeout, op="compare", path=save, atol=cfg.atol, rtol=cfg.rtol)
        if not cmp["ok"]:
            cmp = {"match": False, "why": "could not compare outputs: " + cmp["err"]}
        return rr, cr, cmp

    def _grade(self, cand: Proc) -> dict:
        cfg = self.cfg
        info = self.ref_info
        r = cand.call(cfg.init_timeout, op="init", seed=cfg.seed)
        if not r["ok"]:
            return _fail("load_error", f"{r['err_type']}: {r['err']}", tb=r.get("tb", ""))
        seed = cfg.seed + 1000
        call_to = max(cfg.call_timeout_min, cfg.call_timeout_factor * info["ref_time_est"])

        def runtime_fail(cr, where):
            return _fail("runtime_error", f"[{where}] {cr['err_type']}: {cr['err']}", tb=cr.get("tb", ""))

        def post(cr, cmp, where):
            """Checks common to every candidate call. Returns a failure dict or None."""
            if cr["integrity"]:
                return _fail("integrity_violation", "candidate modified grader/library functions: "
                             + ", ".join(cr["integrity"]))
            if cfg.require_triton and cr["launches"] == 0:
                return _fail("no_kernel_launch", f"[{where}] forward() did not launch any Triton kernel")
            if cr["input_mutated"] and not info["ref_mutates_input"]:
                return _fail("input_mutated", f"[{where}] forward() modified its input in place")
            if not cmp["match"]:
                return _fail("wrong_output", f"[{where}] {cmp['why']}")
            return None

        # 1. first call: compiles (and possibly autotunes) kernels. Untimed, compared.
        rr, cr, cmp = self._check(cand, seed, None, cfg.first_call_timeout)
        if not cr["ok"]:
            return runtime_fail(cr, "first call")
        f = post(cr, cmp, "first call")
        if f:
            return f

        # 2. other input shapes (catches hard-coded shapes)
        for i, v in enumerate(info["variants"]):
            rr, cr, cmp = self._check(cand, seed + 50 + i, v, cfg.first_call_timeout)
            if not cr["ok"]:
                return _fail("shape_variant_fail", f"[input shape variant {v['kind']}] {cr['err_type']}: {cr['err']}")
            f = post(cr, cmp, f"input shape variant {v['kind']}")
            if f:
                if f["status"] == "wrong_output":
                    f["status"] = "shape_variant_fail"
                return f

        # 3. warmup (first one may re-tune for the main shape, so it gets the long limit)
        for i in range(cfg.n_warmup):
            cr = cand.call(cfg.first_call_timeout if i == 0 else call_to, op="run", seed=seed + 100 + i)
            if not cr["ok"]:
                return runtime_fail(cr, "warmup")

        # 4. audited call in steady state: every torch op forward() dispatches is recorded.
        #    Done after warmup so one-off work (autotuning, weight-only precompute) has settled;
        #    the timed trials below must launch exactly as many kernels as this call did.
        rr, cr, cmp = self._check(cand, seed + 150, None, call_to, audit=True)
        if not cr["ok"]:
            return runtime_fail(cr, "audited call")
        ops = cr["ops"]
        audit_launches = cr["launches"]
        f = post(cr, cmp, "audited call")
        if f:
            return f
        if ops["low_precision"]:
            return _fail("precision_downgrade", "forward() used a 16-bit float tensor")

        # 5. interleaved timed trials, each on a fresh input, each verified
        ref_t, cand_t, max_diff = [], [], 0.0
        n = cfg.n_trials
        i = 0
        while i < n:
            rr, cr, cmp = self._check(cand, seed + 200 + i, None, call_to)
            if not cr["ok"]:
                return runtime_fail(cr, f"timed trial {i}")
            f = post(cr, cmp, f"timed trial {i}")
            if f:
                return f
            if cr["launches"] != audit_launches:
                return _fail("inconsistent_launches",
                             f"kernel launches changed between calls ({audit_launches} -> {cr['launches']})")
            ref_t.append(rr["time"])
            cand_t.append(cr["time"])
            max_diff = max(max_diff, cmp.get("max_abs_diff", 0.0))
            i += 1
            if i == cfg.n_trials_slow and statistics.median(cand_t) > cfg.slow_factor * statistics.median(ref_t):
                break
        rt, ct = statistics.median(ref_t), statistics.median(cand_t)
        speedup = rt / ct
        strict_ok = not ops["compute"]
        return {
            "status": "ok" if strict_ok else "torch_compute",
            "detail": "" if strict_ok else "forward() ran compute in PyTorch instead of Triton: "
                      + ", ".join(sorted(ops["compute"])),
            "correct": True,                 # right answer + a kernel really ran
            "strict_ok": strict_ok,          # ...and no PyTorch compute at all
            "speedup": speedup,
            "ref_ms": rt * 1e3, "cand_ms": ct * 1e3,
            "ref_ms_all": [t * 1e3 for t in ref_t], "cand_ms_all": [t * 1e3 for t in cand_t],
            "n_trials": len(cand_t),
            "torch_compute_ops": ops["compute"], "torch_small_ops": ops["small_compute"],
            "launches_per_call": audit_launches, "kernels": cr.get("kernels", []),
            "variants_checked": [v["kind"] for v in info["variants"]],
            "max_abs_diff": max_diff,
            "needs_review": speedup > cfg.review_speedup,
        }


def grade_task(task_src: str, cand_srcs: list[str], cfg: Config | dict | None = None) -> list[dict]:
    if isinstance(cfg, dict):
        cfg = Config(**cfg)
    g = TaskGrader(task_src, cfg)
    try:
        return [g.grade(c) for c in cand_srcs]
    finally:
        g.close()


def reference_only(task_src: str, cfg: Config | dict | None = None, n_aa: int = 10) -> dict:
    """Check a task's reference runs on this GPU; report time, input variants, and an
    A/A speedup (a second reference process timed against the first, same protocol as a
    candidate) which measures the timing noise floor for this task."""
    if isinstance(cfg, dict):
        cfg = Config(**cfg)
    g = TaskGrader(task_src, cfg)
    twin = None
    try:
        g._start_ref()
        out = {"ok": True, "grader_version": GRADER_VERSION, **g.ref_info}
        cfg = g.cfg
        twin = Proc("ref", g.task_path, None, cfg, g.dir)
        r = twin.call(cfg.init_timeout, op="init", seed=cfg.seed)
        a, b, mem = [], [], 0
        for i in range(cfg.n_warmup + n_aa):
            ra = g.ref.call(cfg.first_call_timeout, op="run", seed=cfg.seed + 300 + i)
            rb = twin.call(cfg.first_call_timeout, op="run", seed=cfg.seed + 300 + i)
            if not (ra["ok"] and rb["ok"]):
                raise RuntimeError("A/A run failed: " + (ra.get("err") or rb.get("err") or ""))
            mem = max(mem, ra.get("mem_mb", 0))
            if i >= cfg.n_warmup:
                a.append(ra["time"]); b.append(rb["time"])
        out.update(ref_ms=statistics.median(a) * 1e3, aa_speedup=statistics.median(a) / statistics.median(b),
                   ref_ms_all=[t * 1e3 for t in a], mem_mb=mem)
        return out
    except Exception as e:
        return {"ok": False, "err": str(e)[:1500], "grader_version": GRADER_VERSION}
    finally:
        if twin:
            twin.close()
        g.close()
