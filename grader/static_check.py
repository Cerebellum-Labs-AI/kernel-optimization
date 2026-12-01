"""Static (AST) gate for candidate kernels. Runs before any GPU time is spent.

This is the first of three layers (static gate -> runtime audit -> isolated
reference comparison). It rejects code that tries to reach outside the
sandbox the task gives it: tampering with torch/triton/timing, fallbacks
hidden in try/except, introspection, precision downgrades, and so on.
It does NOT try to decide whether the kernel does the real work; that is
the runtime audit's job (see worker.py), which cannot be fooled by spelling.
"""
from __future__ import annotations

import ast

ALLOWED_IMPORTS = {
    "torch", "torch.nn", "torch.nn.functional",
    "triton", "triton.language", "math", "typing",
    "triton.language.extra", "triton.language.extra.cuda", "triton.language.extra.libdevice",
    "triton.language.extra.cuda.libdevice",
}

BANNED_CALL_NAMES = {
    "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
    "setattr", "getattr", "delattr", "open", "input", "breakpoint",
    "memoryview", "exit", "quit",
}

# attribute access allowed on the `triton` module itself
TRITON_TOPLEVEL_OK = {
    "jit", "autotune", "Config", "heuristics", "next_power_of_2", "cdiv",
    "language",
}

# torch.<name> that is never needed to write a kernel wrapper, and is a
# known route to tampering, hidden compute, or precision downgrade.
TORCH_BANNED_ATTRS = {
    "jit", "compile", "fx", "cuda", "backends", "utils", "_C", "ops",
    "manual_seed", "seed", "random", "load", "save", "hub", "distributed",
    "multiprocessing", "autocast", "amp", "set_num_threads",
    "set_float32_matmul_precision", "set_default_dtype", "set_default_device",
    "use_deterministic_algorithms", "set_grad_enabled", "overrides",
    "func", "vmap", "library", "_dynamo", "_inductor", "export", "onnx",
    "float16", "half", "bfloat16", "float8_e4m3fn", "float8_e5m2",
    "Generator", "get_rng_state", "set_rng_state", "profiler", "autograd",
    "from_numpy", "from_dlpack", "as_tensor", "frombuffer", "from_file",
    "Storage", "UntypedStorage", "serialization", "testing", "mps", "xpu",
    "sparse", "quantization", "ao", "package", "storage", "signal", "special",
    "linalg", "fft", "nested", "masked", "monitor", "futures", "cpu",
}

LOW_PRECISION_NAMES = {"float16", "bfloat16", "half", "float8_e4m3fn", "float8_e5m2"}
BANNED_METHODS = {"half", "bfloat16", "numpy", "tolist", "__array__", "storage",
                  "untyped_storage", "share_memory_", "pin_memory", "register_forward_hook",
                  "register_forward_pre_hook", "register_buffer_hook", "apply_",
                  "map_"}
ALLOWED_DUNDERS = {"__init__"}


def _root_name(node: ast.AST) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.value if not isinstance(node, ast.Call) else node.func
    return node.id if isinstance(node, ast.Name) else None


def _is_triton_jit(dec: ast.AST) -> bool:
    # @triton.jit, @triton.jit(...), @jit after `from triton import jit` is not allowed (keep it simple)
    if isinstance(dec, ast.Call):
        dec = dec.func
    return (isinstance(dec, ast.Attribute) and dec.attr == "jit"
            and isinstance(dec.value, ast.Name) and dec.value.id == "triton")


def static_check(src: str) -> tuple[bool, list[str]]:
    """Return (ok, reasons). ok=False means the candidate is rejected outright."""
    errs: list[str] = []
    if len(src) > 60_000:
        return False, ["source too long"]
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return False, [f"syntax error: {e.msg} (line {e.lineno})"]

    module_aliases: dict[str, str] = {}   # local alias -> module path
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS:
                    errs.append(f"import of '{a.name}' not allowed")
                module_aliases[(a.asname or a.name).split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level or mod not in ALLOWED_IMPORTS:
                errs.append(f"import from '{mod}' not allowed")
            for a in node.names:
                full = f"{mod}.{a.name}"
                if a.name == "*":
                    errs.append("star import not allowed")
                elif mod == "torch" and a.name in TORCH_BANNED_ATTRS:
                    errs.append(f"use of torch.{a.name} not allowed")
                elif mod == "triton" and a.name not in TRITON_TOPLEVEL_OK:
                    errs.append(f"use of triton.{a.name} not allowed")
                module_aliases[a.asname or a.name] = full
    module_roots = set(module_aliases)

    has_modelnew = False
    n_kernels = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ModelNew":
            has_modelnew = True
        if isinstance(node, ast.FunctionDef) and any(_is_triton_jit(d) for d in node.decorator_list):
            n_kernels += 1
        if isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            errs.append("try/except not allowed (fallback bypass)")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            errs.append("global/nonlocal not allowed")
        if isinstance(node, (ast.AsyncWith, ast.AsyncFunctionDef, ast.Await,
                             ast.Yield, ast.YieldFrom)):
            errs.append(f"{type(node).__name__} not allowed")
        if isinstance(node, ast.Name):
            if node.id in BANNED_CALL_NAMES:
                errs.append(f"use of builtin '{node.id}' not allowed")
            if node.id.startswith("__") and node.id.endswith("__"):
                errs.append(f"dunder name '{node.id}' not allowed")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr not in ALLOWED_DUNDERS:
                errs.append(f"dunder attribute '{node.attr}' not allowed")
            if node.attr.startswith("_") and not node.attr.startswith("__") and _root_name(node) in module_roots:
                errs.append(f"private attribute '{node.attr}' on a library module not allowed")
            if node.attr in LOW_PRECISION_NAMES:
                errs.append(f"low-precision type '{node.attr}' not allowed (precision downgrade)")
            if node.attr in BANNED_METHODS:
                errs.append(f"use of '.{node.attr}' not allowed")
            if isinstance(node.value, ast.Name):
                base = module_aliases.get(node.value.id)
                if base == "torch" and node.attr in TORCH_BANNED_ATTRS:
                    errs.append(f"use of torch.{node.attr} not allowed")
                if base == "triton" and node.attr not in TRITON_TOPLEVEL_OK:
                    errs.append(f"use of triton.{node.attr} not allowed")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if any(t in node.value for t in ("float16", "bfloat16", "fp16")):
                errs.append("low-precision dtype string not allowed")
        # assignment / deletion targeting a library module attribute (monkeypatching)
        targets: list[ast.AST] = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = node.targets
        for t in targets:
            for sub in ast.walk(t):
                if isinstance(sub, (ast.Attribute, ast.Subscript)) and _root_name(sub) in module_roots:
                    errs.append("assignment to a library module attribute not allowed (monkeypatching)")
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)) and sub.id in module_roots:
                    errs.append("rebinding an imported module name not allowed")
        # def/class that shadows an imported module
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in module_roots:
            errs.append("definition shadows an imported module name")

    if not has_modelnew:
        errs.append("no class ModelNew defined")
    if n_kernels == 0:
        errs.append("no @triton.jit kernel defined")
    # de-duplicate, keep order
    seen, out = set(), []
    for e in errs:
        if e not in seen:
            seen.add(e)
            out.append(e)
    return (not out), out
