"""Test-time refinement: the model sees the grader's verdict on its own attempt and revises.

    python -m kopt.refine --tasks tasks/hard/val.jsonl --dir runs/exp3/val_base --turns 3 \
        [--model-path tinker://...] [--chains 4]

`--dir` must already hold turn 1 as samples_t1.jsonl / graded_t1.jsonl (ordinary first attempts).
Each chain (task, i) is revised only while its latest attempt is not yet "correct and faster
than PyTorch". Turn t writes samples_t{t}.jsonl and graded_t{t}.jsonl. Resumable.

The feedback is only what a developer would see from running their code: the error text, how
far off the output was, or the measured speed against PyTorch. Nothing about the reference's
values is revealed.
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from kopt import grade as grade_mod
from kopt.prompt import build_messages, extract_code
from kopt.tasks import load_tasks

MODEL = "thinkingmachines/Inkling-2-Mini"
MARGIN = 1.02
ASK = "Output the complete corrected code for `ModelNew` in a single ```python block."


def solved(g):
    return g["status"] == "ok" and g["speedup"] > MARGIN


def feedback(g):
    st, d = g["status"], (g.get("detail") or "")[:1500]
    if st == "ok":
        return (f"Your kernel is correct, but it is not faster than PyTorch: it took {g['cand_ms']:.2f} ms against "
                f"{g['ref_ms']:.2f} ms for the reference ({g['speedup']:.2f}x). Make it faster, for example by fusing "
                f"more of the work into one kernel, avoiding intermediate tensors, or choosing better block sizes. " + ASK)
    if st == "no_code":
        return "Your reply did not contain a complete ```python block defining `ModelNew`. Keep the reasoning short. " + ASK
    if st == "static_reject":
        return f"Your code was rejected before running: {d}. " + ASK
    if st in ("load_error", "runtime_error", "crash"):
        return f"Your code failed when it was run:\n{d}\n" + ASK
    if st in ("wrong_output", "shape_variant_fail"):
        return (f"Your code ran but its output does not match the PyTorch reference: {d}. "
                f"(Checks marked 'input shape variant' use a different batch size or last dimension than the example.) " + ASK)
    if st == "timeout":
        return "Your code exceeded the time limit: it is far slower than the PyTorch reference or it hangs. " + ASK
    if st == "torch_compute":
        return f"Your code is correct but breaks a rule: {d}. All computation in forward() must be inside Triton kernels. " + ASK
    return f"Your code was rejected: {st}: {d}. " + ASK


def load(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            out[(r["task"], r["i"])] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--chains", type=int, default=None, help="use only chains with index < this")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--n-trials", default=None)
    ap.add_argument("--max-tokens", type=int, default=16384)
    a = ap.parse_args()

    import tinker
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tasks = {t["id"]: t for t in load_tasks(a.tasks)}
    tok = get_tokenizer(MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), tok, model_name=MODEL)
    sc = tinker.ServiceClient().create_sampling_client(base_model=None if a.model_path else MODEL,
                                                       model_path=a.model_path)
    params = tinker.SamplingParams(max_tokens=a.max_tokens, temperature=0.7, stop=renderer.get_stop_sequences())

    S = {1: load(f"{a.dir}/samples_t1.jsonl")}
    G = {1: load(f"{a.dir}/graded_t1.jsonl")}
    for t in range(2, a.turns + 1):
        s_path, g_path = f"{a.dir}/samples_t{t}.jsonl", f"{a.dir}/graded_t{t}.jsonl"
        have = load(s_path)
        todo = []
        for key in G[1]:
            if a.chains is not None and key[1] >= a.chains:
                continue
            hist = [(S[u][key], G[u][key]) for u in range(1, t) if key in G[u]]
            if len(hist) < t - 1 or any(solved(g) for _, g in hist) or key in have:
                continue          # chain already solved, or an earlier turn is missing, or done
            msgs = build_messages(tasks[key[0]]["src"])
            for s, g in hist:
                code = s.get("code")
                msgs.append({"role": "assistant", "content": f"```python\n{code}\n```" if code
                             else "(no complete code was produced)"})
                msgs.append({"role": "user", "content": feedback(g)})
            todo.append((key, msgs))
        print(f"turn {t}: {len(todo)} chains to revise", flush=True)

        def one(item):
            key, msgs = item
            prompt = renderer.build_generation_prompt(msgs, effort=0.3)
            for attempt in range(5):
                try:
                    seq = sc.sample(prompt=prompt, num_samples=1, sampling_params=params).result().sequences[0]
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(5 * (attempt + 1))
            msg, _ = renderer.parse_response(seq.tokens)
            text = renderers.get_text_content(msg)
            content = msg.get("content")
            thinking = "".join(p.get("thinking", "") for p in content if isinstance(p, dict)
                               and p.get("type") == "thinking") if isinstance(content, list) else ""
            return {"task": key[0], "i": key[1], "turn": t, "model": a.model_path or MODEL, "text": text,
                    "thinking": thinking, "code": extract_code(text), "in_tok": prompt.length,
                    "out_tok": len(seq.tokens), "stop": str(seq.stop_reason),
                    "feedback": msgs[-1]["content"]}

        with open(s_path, "a") as f, ThreadPoolExecutor(32) as ex:
            for row in ex.map(one, todo):
                f.write(json.dumps(row) + "\n")
                f.flush()
        grade_mod.main(s_path, g_path, None if a.tasks.startswith("kb:") else a.tasks, a.n_trials)
        S[t], G[t] = load(s_path), load(g_path)
    # summary: P(chain solved within t turns), and per-task best over chains
    ntask = len(tasks)
    keys = [k for k in G[1] if a.chains is None or k[1] < a.chains]
    for t in range(1, a.turns + 1):
        ok = {k: any(k in G[u] and solved(G[u][k]) for u in range(1, t + 1)) for k in keys}
        by = {}
        for (task, i), v in ok.items():
            by.setdefault(task, []).append(v)
        attempts = sum(1 for u in range(1, t + 1) for k in keys if k in G[u])
        print(json.dumps({"turns": t, "chain_fast1": round(sum(sum(v) / len(v) for v in by.values()) / ntask, 4),
                          "any_chain_fast1": round(sum(any(v) for v in by.values()) / ntask, 4),
                          "attempts_per_chain": round(attempts / len(keys), 3)}), flush=True)


if __name__ == "__main__":
    main()
