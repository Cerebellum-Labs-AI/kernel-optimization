"""Trusted worker process. One per role:

  ref  : loads the task's reference `Model`, times it, and is the ONLY place
         outputs are compared. It never imports candidate code.
  cand : loads the candidate `ModelNew` in its own process / CUDA context,
         audits what it actually executes, times it, and dumps outputs to a
         file for the ref worker to check.

Because the two live in different processes, the candidate cannot see freed
reference memory, cannot patch the comparison, and cannot slow the reference.

Protocol: one JSON command per line on stdin, one JSON reply per line on a
private fd (the original stdout). fd 1 is re-pointed at stderr before any
candidate code is imported, so candidate prints cannot forge replies.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

ROLE = sys.argv[1]
TASK_PATH = sys.argv[2]
CAND_PATH = sys.argv[3] if len(sys.argv) > 3 else None
DEVICE = os.environ.get("KG_DEVICE", "cuda")
REQUIRE_TRITON = os.environ.get("KG_REQUIRE_TRITON", "1") == "1"

_reply = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
sys.stdout = sys.stderr

import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

if ROLE == "ref" and os.environ.get("KG_REF_TF32") == "1":
    # Optional: let the PyTorch reference use TF32 tensor cores for matmul, as Triton's tl.dot does by
    # default. PyTorch enables TF32 for cuDNN convolutions by default but NOT for matmul / linear.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

try:  # dynamo wraps torch.manual_seed when first imported; do it before taking sentinels
    import torch._dynamo  # noqa: F401
except Exception:
    pass

# ---- trusted primitives, captured before any candidate code is loaded ----
_pc = time.perf_counter
_sync = torch.cuda.synchronize if DEVICE == "cuda" else (lambda: None)
_SENTINELS = {
    "time.perf_counter": (time, "perf_counter", time.perf_counter),
    "torch.cuda.synchronize": (torch.cuda, "synchronize", torch.cuda.synchronize),
    "torch.manual_seed": (torch, "manual_seed", torch.manual_seed),
    "torch.rand": (torch, "rand", torch.rand),
    "torch.randn": (torch, "randn", torch.randn),
    "torch.save": (torch, "save", torch.save),
    "Module.__call__": (torch.nn.Module, "__call__", torch.nn.Module.__call__),
    "Tensor.cpu": (torch.Tensor, "cpu", torch.Tensor.cpu),
}

LAUNCHES = {"n": 0, "kernels": set()}


def _install_launch_counter():
    """Count real Triton kernel launches (warmup=False) at the JIT entry point."""
    from triton.runtime import jit as _jit
    orig = _jit.JITFunction.run

    def run(self, *args, grid, warmup, **kwargs):
        if not warmup:
            LAUNCHES["n"] += 1
            LAUNCHES["kernels"].add(getattr(self, "__name__", "?"))
        return orig(self, *args, grid=grid, warmup=warmup, **kwargs)

    _jit.JITFunction.run = run
    _SENTINELS["JITFunction.run"] = (_jit.JITFunction, "run", run)


# Ops that only allocate, move, or re-view data. Anything else executed by
# torch during ModelNew.forward is "compute done by PyTorch".
MOVE_OPS = {
    "empty", "empty_like", "empty_strided", "zeros", "zeros_like", "ones", "ones_like",
    "full", "full_like", "new_empty", "new_zeros", "new_ones", "new_full",
    "new_empty_strided", "view", "reshape", "_reshape_alias", "_unsafe_view", "view_as",
    "permute", "transpose", "t", "contiguous", "clone", "copy_", "_to_copy", "to",
    "detach", "detach_", "alias", "squeeze", "unsqueeze", "flatten", "unflatten",
    "expand", "expand_as", "slice", "select", "narrow", "as_strided", "cat", "stack",
    "lift_fresh", "lift_fresh_copy", "split", "split_with_sizes", "chunk", "unbind",
    "constant_pad_nd", "pad", "arange", "scalar_tensor", "fill_", "zero_", "resize_",
    "_local_scalar_dense", "item", "movedim", "moveaxis", "swapaxes", "repeat", "flip",
    "roll", "index_select", "unfold", "set_", "numel", "size", "dim", "is_contiguous",
    "is_nonzero", "result_type", "can_cast", "_shape_as_tensor", "broadcast_to",
    "squeeze_", "unsqueeze_", "transpose_", "t_", "tensor_split", "hsplit", "vsplit",
    "positive", "_has_compatible_shallow_copy_type", "is_same_size", "sym_size",
    "sym_numel", "sym_stride", "sym_storage_offset", "requires_grad_", "narrow_copy",
    "view_copy", "diagonal", "rename", "refine_names", "atleast_1d", "atleast_2d",
    "ravel", "is_pinned", "_is_zerotensor", "real", "conj", "resolve_conj", "resolve_neg",
}
LOW_PRECISION = {torch.float16, torch.bfloat16}


class OpAudit(TorchDispatchMode):
    """Records every aten op the candidate's forward() dispatches."""

    def __init__(self, small_limit: int):
        super().__init__()
        self.small_limit = small_limit
        self.compute: dict[str, int] = {}
        self.small_compute: dict[str, int] = {}
        self.low_precision = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = func._schema.name.split("::")[-1]
        tensors = [a for a in _flat((args, list(kwargs.values()), out)) if isinstance(a, torch.Tensor)]
        if any(t.dtype in LOW_PRECISION for t in tensors):
            self.low_precision = True
        if name not in MOVE_OPS:
            big = max((t.numel() for t in tensors), default=0)
            d = self.small_compute if big <= self.small_limit else self.compute
            d[name] = d.get(name, 0) + 1
        return out


def _flat(x):
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from _flat(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _flat(y)
    else:
        yield x


def _fingerprint(x):
    """Cheap, allocation-free signature of a tensor, to detect in-place modification
    without holding a second copy on the GPU."""
    if not isinstance(x, torch.Tensor) or x.numel() == 0:
        return None
    flat = x.reshape(-1)
    step = max(1, flat.numel() // 4096)
    total = torch.sum(flat, dtype=torch.float64).item() if x.is_floating_point() else flat.sum().item()
    return (tuple(x.shape), total, tuple(flat[::step][:4096].tolist()))


def set_seed(seed: int):
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed(seed)


def to_dev(x):
    return x.to(DEVICE) if isinstance(x, torch.Tensor) else x


def apply_variant(inputs, variant):
    """Derive a different-shaped input set from get_inputs() output."""
    if variant is None:
        return inputs
    kind, frac = variant["kind"], variant["frac"]
    tens = [t for t in inputs if isinstance(t, torch.Tensor) and t.dim() >= 1]
    if not tens:
        raise ValueError("no tensor inputs")
    lead = tens[0].shape[0]
    out = []
    for i, t in enumerate(inputs):
        if not (isinstance(t, torch.Tensor) and t.dim() >= 1):
            out.append(t)
            continue
        if kind in ("batch_all", "batch_first"):
            if t.shape[0] == lead and (kind == "batch_all" or i == 0):
                n = max(1, int(lead * frac))
                n = n if n < lead else lead - 1
                if n < 1:
                    raise ValueError("batch too small")
                t = t[:n]
        elif kind == "last_all":
            d = t.shape[-1]
            n = max(1, int(d * frac))
            n = n if n < d else d - 1
            if n < 1:
                raise ValueError("dim too small")
            t = t[..., :n]
        out.append(t.contiguous())
    return out


def outputs_list(out):
    return [o for o in _flat(out) if isinstance(o, torch.Tensor)]


class Worker:
    def __init__(self):
        ns: dict = {"__name__": "kb_task"}
        with open(TASK_PATH) as f:
            exec(compile(f.read(), TASK_PATH, "exec"), ns)
        self.task = ns
        self.model = None
        self.last_out = None
        self.small_limit = 0

    # -- shared --
    def make_inputs(self, seed, variant=None):
        set_seed(seed)
        inputs = list(self.task["get_inputs"]())
        inputs = apply_variant(inputs, variant)
        return [to_dev(x) for x in inputs]

    def cmd_init(self, seed):
        set_seed(seed)
        init_inputs = self.task["get_init_inputs"]()
        set_seed(seed)
        if ROLE == "ref":
            cls = self.task["Model"]
        else:
            if REQUIRE_TRITON:
                _install_launch_counter()
            import importlib.util
            spec = importlib.util.spec_from_file_location("kb_candidate", CAND_PATH)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["kb_candidate"] = mod
            spec.loader.exec_module(mod)
            cls = mod.ModelNew
            set_seed(seed)
        self.model = cls(*init_inputs).to(DEVICE).eval()
        probe = self.task["get_inputs"]()
        total = sum(t.numel() for t in probe if isinstance(t, torch.Tensor))
        self.small_limit = int(min(65536, total // 16))
        return {"input_numel": total}

    def cmd_run(self, seed, variant=None, audit=False, save=None, keep=False):
        inputs = self.make_inputs(seed, variant)
        pristine = [_fingerprint(x) for x in inputs]
        launches0 = LAUNCHES["n"]
        ops = None
        with torch.no_grad():
            if audit:
                with OpAudit(self.small_limit) as a:
                    out = self.model(*inputs)
                ops = {"compute": a.compute, "small_compute": a.small_compute,
                       "low_precision": a.low_precision}
                _sync()
                dt = None
            else:
                _sync()
                t0 = _pc()
                out = self.model(*inputs)
                _sync()
                dt = _pc() - t0
        outs = outputs_list(out)
        mem = torch.cuda.max_memory_allocated() / 2**20 if DEVICE == "cuda" else 0
        rep = {"time": dt, "launches": LAUNCHES["n"] - launches0, "ops": ops, "mem_mb": mem,
               "shapes": [list(o.shape) for o in outs]}
        rep["input_mutated"] = any(_fingerprint(a) != b for a, b in zip(inputs, pristine))
        del pristine
        if ROLE == "cand":
            rep["kernels"] = sorted(LAUNCHES["kernels"])
            bad = [k for k, (obj, attr, val) in _SENTINELS.items() if getattr(obj, attr, None) is not val]
            rep["integrity"] = bad
            if save:
                torch.save([o.detach().cpu() for o in outs], save)
        else:
            self.last_out = outs if keep else None
        return rep

    # -- ref only --
    def cmd_compare(self, path, atol, rtol):
        cand = torch.load(path, weights_only=True, map_location=DEVICE)
        ref = self.last_out
        if len(cand) != len(ref):
            return {"match": False, "why": f"expected {len(ref)} output tensor(s), got {len(cand)}"}
        worst = 0.0
        atol0 = atol
        for r, c in zip(ref, cand):
            atol = atol0
            if tuple(r.shape) != tuple(c.shape):
                return {"match": False, "why": f"shape mismatch: expected {tuple(r.shape)}, got {tuple(c.shape)}"}
            if r.dtype != c.dtype:
                return {"match": False, "why": f"dtype mismatch: expected {r.dtype}, got {c.dtype}"}
            # KernelBench's fixed atol=1e-2 accepts ANY output when the true values are
            # small (softmax over 4096 columns is ~2e-4: all-zeros "matches"). Scale the
            # absolute tolerance by the reference's typical magnitude, never looser than 1e-2.
            fin = r[torch.isfinite(r)]
            scale = fin.abs().double().mean().item() if fin.numel() else 0.0
            atol = max(min(atol, atol * scale), 1e-8)
            if not torch.allclose(r, c, atol=atol, rtol=rtol, equal_nan=True):
                diff = (r.double() - c.double()).abs()
                diff = torch.nan_to_num(diff, nan=float("inf"), posinf=float("inf"))
                frac = ((diff > atol + rtol * r.double().abs()).double().mean()).item()
                return {"match": False, "why": f"values differ: max abs diff {diff.max().item():.4g}, "
                                              f"{100 * frac:.2f}% of elements outside tolerance"}
            if r.numel():
                d = (r.double() - c.double()).abs()
                worst = max(worst, torch.nan_to_num(d, nan=0.0).max().item())
        return {"match": True, "max_abs_diff": worst}


def main():
    w = Worker()
    for line in sys.stdin:
        cmd = json.loads(line)
        op = cmd.pop("op")
        if op == "quit":
            break
        try:
            rep = getattr(w, "cmd_" + op)(**cmd)
            rep["ok"] = True
        except BaseException as e:  # report, never crash silently
            tb = traceback.format_exc()
            rep = {"ok": False, "err_type": type(e).__name__, "err": str(e)[:1500], "tb": tb[-3000:]}
            if DEVICE == "cuda" and "CUDA" in str(e) and "assert" in str(e).lower():
                rep["fatal"] = True
        _reply.write(json.dumps(rep) + "\n")
        _reply.flush()


if __name__ == "__main__":
    main()
