"""Sample candidate kernels from a Tinker model or from Claude.

    python -m kopt.sample --model thinkingmachines/Inkling-2-Mini --levels 2 --k 8 --out runs/x.jsonl
    python -m kopt.sample --model claude-opus-5-5 --levels 2 --k 2 --out runs/y.jsonl

One JSON line per sample: task id, sample index, raw text, extracted code, token counts.
Resumable: (task, index) pairs already in --out are skipped.
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from kopt.tasks import load_tasks
from kopt.prompt import build_messages, extract_code


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            keys.add((r["task"], r["i"]))
    return keys


def sample_tinker(model, tasks, k, out, max_tokens, temperature, model_path=None, workers=32, think=None):
    import tinker
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok = get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tok, model_name=model)
    sc = tinker.ServiceClient().create_sampling_client(base_model=None if model_path else model, model_path=model_path)
    params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature,
                                   stop=renderer.get_stop_sequences())
    have = done_keys(out)

    def one(t):
        need = [i for i in range(k) if (t["id"], i) not in have]
        if not need:
            return []
        kw = {"effort": think} if think is not None else {}   # Inkling thinking effort in [0, 1)
        prompt = renderer.build_generation_prompt(build_messages(t["src"]), **kw)
        for attempt in range(5):
            try:
                resp = sc.sample(prompt=prompt, num_samples=len(need), sampling_params=params).result()
                break
            except Exception as e:  # transient API errors
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        rows = []
        for i, seq in zip(need, resp.sequences):
            msg, _ = renderer.parse_response(seq.tokens)
            text = renderers.get_text_content(msg)
            content = msg.get("content")
            thinking = "".join(p.get("thinking", "") for p in content if isinstance(p, dict)
                               and p.get("type") == "thinking") if isinstance(content, list) else ""
            rows.append({"task": t["id"], "i": i, "model": model_path or model, "text": text, "thinking": thinking,
                         "code": extract_code(text), "in_tok": prompt.length, "out_tok": len(seq.tokens),
                         "stop": str(seq.stop_reason)})
        return rows

    with open(out, "a") as f, ThreadPoolExecutor(workers) as ex:
        for rows in ex.map(one, tasks):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()


def sample_claude(model, tasks, k, out, max_tokens, effort):
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["CLAUDE_API_KEY"])
    have = done_keys(out)
    reqs, by_id = [], {}
    for t in tasks:
        msgs = build_messages(t["src"])
        for i in range(k):
            if (t["id"], i) in have:
                continue
            cid = f"{t['id']}-{i}"
            by_id[cid] = (t["id"], i)
            reqs.append({"custom_id": cid, "params": {
                "model": model, "max_tokens": max_tokens, "system": msgs[0]["content"],
                "messages": [msgs[1]], "thinking": {"type": "adaptive"},
                "output_config": {"effort": effort}}})
    if not reqs:
        return
    batch = client.messages.batches.create(requests=reqs)
    print("batch", batch.id, len(reqs), "requests", flush=True)
    while client.messages.batches.retrieve(batch.id).processing_status != "ended":
        time.sleep(30)
    with open(out, "a") as f:
        for res in client.messages.batches.results(batch.id):
            tid, i = by_id[res.custom_id]
            row = {"task": tid, "i": i, "model": model, "text": "", "code": None, "in_tok": 0, "out_tok": 0,
                   "stop": res.result.type}
            if res.result.type == "succeeded":
                m = res.result.message
                row["text"] = "".join(b.text for b in m.content if b.type == "text")
                row["code"] = extract_code(row["text"])
                row.update(in_tok=m.usage.input_tokens, out_tok=m.usage.output_tokens, stop=m.stop_reason)
            f.write(json.dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default=None, help="tinker:// checkpoint to sample instead of the base")
    ap.add_argument("--levels", default=None, help="KernelBench levels, e.g. 2,1 (evaluation only)")
    ap.add_argument("--tasks", default=None, help="jsonl of {id, src} (training / validation tasks)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--k-l1", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--effort", default="high", help="Claude effort")
    ap.add_argument("--think", type=float, default=None, help="Inkling thinking effort in [0,1); default 0.9")
    a = ap.parse_args()
    sets = [(load_tasks(a.tasks), a.k)] if a.tasks else [
        (load_tasks(f"kb:{lv}"), a.k_l1 if (int(lv) == 1 and a.k_l1) else a.k) for lv in a.levels.split(",")]
    for tasks, k in sets:
        tasks = tasks[: a.limit]
        if a.model.startswith("claude"):
            sample_claude(a.model, tasks, k, a.out, max(a.max_tokens, 32000), a.effort)
        else:
            sample_tinker(a.model, tasks, k, a.out, a.max_tokens, a.temperature, a.model_path, think=a.think)


if __name__ == "__main__":
    main()
