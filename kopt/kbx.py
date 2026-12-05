"""KernelBenchX (second benchmark, evaluation only): prompt, sampling, grading, report.

    python -m kopt.kbx gold   runs/kbx/gold.jsonl                      # golden solutions as candidates (harness check)
    python -m kopt.kbx sample runs/kbx/base.jsonl [--model-path tinker://...] [--k 4] [--max-tokens N]
    python -m kopt.kbx grade  runs/kbx/base.jsonl runs/kbx/graded_base.jsonl
    python -m kopt.kbx report runs/kbx/graded_base.jsonl runs/kbx/graded_rl30.jsonl

The prompt is the benchmark's task description (functional description, wrapper entry, math, notes) plus the
same "all compute in Triton" rule used everywhere else in this project. No worked example and no PyTorch
reference code are shown: the task is a function specified in words, unlike the nn.Module rewrites the
model was trained on.
"""
import argparse
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

META = "data/kbx/data/kernelbenchx_v1.json"
MODEL = "thinkingmachines/Inkling-2-Mini"
SEP = "#" * 146
SYSTEM = "You are an expert GPU kernel engineer who writes fast, correct Triton kernels."

RULES = """\
Implement the function described below with custom Triton kernels so that it runs fast on an NVIDIA GPU.

Functional Description: {description}
Wrapper Entry Information: {func_inputs}
Math: {math}
Other: {other}

Rules:
- Define a top-level Python function named exactly `{name}` (a plain `def {name}(...)`, not an attribute of `torch`) with the arguments given above. It will be called with CUDA tensors.
- All computation on tensor data must happen inside `@triton.jit` kernels. In the wrapper, PyTorch may only allocate, reshape/view/permute, and copy tensors. Do not call torch math or `torch.nn.functional` on the data.
- Support every argument, default, dtype and shape the description allows; return the same shape and dtype PyTorch would.
- Do not modify the inputs in place (unless the description says to). No try/except, no imports other than torch, triton, math.

Output the complete code (imports, kernels, the function) in a single ```python block and nothing after it."""

_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


# Tasks whose own golden solution fails the ported harness on our stack (torch 2.15, L4); excluded everywhere.
#   Optimizer/{SGD,AdamW,Lion,RMSProp}: entry check wants a callable named after the file, the test calls *_step
#   Fusion/fused_cholesky_solve: golden uses torch.cholesky (removed);  Index/scatter: golden does not match itself
BROKEN = {"Optimizer/SGD.py", "Optimizer/AdamW.py", "Optimizer/Lion.py", "Optimizer/RMSProp.py",
          "Fusion/fused_cholesky_solve.py", "Index/scatter.py"}
FAST = 1.10   # golden-vs-golden timing: 95th percentile 1.00, 2 of 170 above 1.10


def tasks(all_=False):
    return [t for t in json.load(open(META)) if all_ or t["file"] not in BROKEN]


def stem(t):
    """The callable the benchmark's harness and tests look for: the task file's stem (metadata `name` is often `torch.xxx`)."""
    return os.path.splitext(os.path.basename(t["file"]))[0]


def messages(t):
    user = RULES.format(description=t["description"], func_inputs=t["func_inputs"], math=t.get("math") or "n/a",
                        other=t.get("other") or "n/a", name=stem(t))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def extract(text, name):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    blocks = [b for b in _BLOCK.findall(text) if f"def {name}" in b or "kernel_function" in b]
    return blocks[-1] if blocks else None


def cmd_gold(a):
    with open(a.out, "w") as f:
        for t in tasks(all_=True):
            code = open("data/kbx/data/kernelbenchx/" + t["file"]).read().split(SEP)[0]
            f.write(json.dumps({"task": t["file"], "i": 0, "model": "gold", "code": code, "in_tok": 0, "out_tok": 0}) + "\n")


def cmd_sample(a):
    import tinker
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok = get_tokenizer(MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), tok, model_name=MODEL)
    sc = tinker.ServiceClient().create_sampling_client(base_model=None if a.model_path else MODEL, model_path=a.model_path)
    params = tinker.SamplingParams(max_tokens=a.max_tokens, temperature=0.7, stop=renderer.get_stop_sequences())
    have = {(r["task"], r["i"]) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()

    def one(t):
        need = [i for i in range(a.k) if (t["file"], i) not in have]
        if not need:
            return []
        prompt = renderer.build_generation_prompt(messages(t), effort=0.3)
        for attempt in range(5):
            try:
                resp = sc.sample(prompt=prompt, num_samples=len(need), sampling_params=params).result()
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        rows = []
        for i, seq in zip(need, resp.sequences):
            msg, _ = renderer.parse_response(seq.tokens)
            text = renderers.get_text_content(msg)
            rows.append({"task": t["file"], "i": i, "model": a.model_path or MODEL, "text": text,
                         "code": extract(text, stem(t)), "in_tok": prompt.length, "out_tok": len(seq.tokens),
                         "stop": str(seq.stop_reason)})
        return rows

    with open(a.out, "a") as f, ThreadPoolExecutor(32) as ex:
        for rows in ex.map(one, tasks()):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()


def cmd_grade(a):
    import modal
    fn = modal.Function.from_name("kernel-grader-kbx", "grade")
    done = {(r["task"], r["i"]) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
    out = open(a.out, "a")
    todo = []
    for r in map(json.loads, open(a.src)):
        if (r["task"], r["i"]) in done:
            continue
        base = {k: r.get(k) for k in ("task", "i", "model", "in_tok", "out_tok")}
        if not r.get("code"):
            out.write(json.dumps({**base, "status": "no_code",
                                  "detail": "truncated" if "length" in str(r.get("stop")) else "no code block"}) + "\n")
            continue
        todo.append((base, r["code"]))
    out.flush()
    chunks = [todo[j:j + 4] for j in range(0, len(todo), 4)]

    def run(chunk):
        jobs = [{"file": b["task"], "code": c} for b, c in chunk]
        for attempt in range(3):
            try:
                return chunk, fn.remote(jobs)
            except Exception as e:
                err = repr(e)[:300]
        return chunk, [{"status": "infra_error", "detail": err}] * len(chunk)

    with ThreadPoolExecutor(16) as ex:
        for chunk, results in ex.map(run, chunks):
            for (b, _), res in zip(chunk, results):
                out.write(json.dumps({**b, **res}) + "\n")
            out.flush()
    print("graded", len(todo), flush=True)


def summarize(path):
    cat = {t["file"]: t["file"].split("/")[0] for t in tasks()}
    by = defaultdict(list)
    for r in map(json.loads, open(path)):
        if r["task"] not in BROKEN:
            by[r["task"]].append(r)
    ok = lambda r: r["status"] == "ok"
    tri = lambda r: ok(r) and r.get("triton_only")
    fast = lambda r: tri(r) and (r.get("speedup") or 0) > FAST
    call = lambda r: r["status"] in ("ok", "exe_fail")
    m = {}
    for name, f in (("call", call), ("exe", ok), ("exe_uses_triton", lambda r: ok(r) and r.get("uses_triton")),
                    ("exe_triton_only", tri), ("triton_only_fast", fast)):
        per = {t: sum(map(f, rs)) / len(rs) for t, rs in by.items()}
        m[name] = per
    return by, m, cat


def cmd_report(a):
    res = {p: summarize(p) for p in a.files}
    for p, (by, m, cat) in res.items():
        n = sum(len(v) for v in by.values())
        print(f"\n== {p}: {len(by)} tasks, {n} attempts")
        print("  status:", dict(Counter(r["status"] for v in by.values() for r in v)))
        for name, per in m.items():
            any_ = sum(v > 0 for v in per.values()) / len(per)
            print(f"  {name:18s} per-attempt {sum(per.values()) / len(per):.3f}   any-of-k {any_:.3f}")
        cats = sorted(set(cat.values()))
        print("  by category (exe / exe_triton_only):",
              {c: (round(sum(v for t, v in m["exe"].items() if cat[t] == c) / sum(cat[t] == c for t in by), 2),
                   round(sum(v for t, v in m["exe_triton_only"].items() if cat[t] == c) / sum(cat[t] == c for t in by), 2))
               for c in cats})
    if len(a.files) == 2:
        (_, ma, _), (_, mb, _) = res[a.files[0]], res[a.files[1]]
        print("\n== paired difference B - A (bootstrap over tasks)")
        for name in ma:
            ts = sorted(set(ma[name]) & set(mb[name]))
            d = [mb[name][t] - ma[name][t] for t in ts]
            rng = random.Random(0)
            bs = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(5000))
            print(f"  {name:18s} {sum(d) / len(d):+.3f} [{bs[125]:+.3f}, {bs[4875]:+.3f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("gold"); s.add_argument("out")
    s = sub.add_parser("sample"); s.add_argument("out"); s.add_argument("--model-path", default=None)
    s.add_argument("--k", type=int, default=4); s.add_argument("--max-tokens", type=int, default=16384)
    s = sub.add_parser("grade"); s.add_argument("src"); s.add_argument("out")
    s = sub.add_parser("report"); s.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"gold": cmd_gold, "sample": cmd_sample, "grade": cmd_grade, "report": cmd_report}[a.cmd](a)
