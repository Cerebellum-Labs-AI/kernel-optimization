"""Supervised fine-tuning of a Tinker model on verified kernels.

    python -m kopt.sft build  tasks/synth/train.jsonl runs/exp2/sft.jsonl  graded_a.jsonl:samples_a.jsonl ...
    python -m kopt.sft train  runs/exp2/sft.jsonl --name exp2 --epochs 3

`build` keeps, per task, the fastest solution that the grader marked strict-correct.
The training target is the code alone (no reasoning), in the same prompt used at eval time.
"""
import argparse
import json
import os
import random
import time

from kopt.prompt import build_messages

MODEL = "thinkingmachines/Inkling-2-Mini"
THINK = 0.3


def build(tasks_path, out, pairs, min_speedup=0.0, per_task=1, require_thinking=False):
    tasks = {t["id"]: t for t in map(json.loads, open(tasks_path))}
    best = {}
    for pair in pairs:
        g_path, s_path = pair.split(":")
        code, think = {}, {}
        for r in map(json.loads, open(s_path)):
            code[(r["task"], r["i"])] = r["code"]
            think[(r["task"], r["i"])] = r.get("thinking", "")
        for g in map(json.loads, open(g_path)):
            if g["status"] != "ok" or g["speedup"] < min_speedup or g["task"] not in tasks:
                continue
            if require_thinking and not think[(g["task"], g["i"])].strip():
                continue
            best.setdefault(g["task"], []).append((g["speedup"], g["model"], code[(g["task"], g["i"])],
                                                   think[(g["task"], g["i"])]))
    n = 0
    with open(out, "w") as f:
        for tid, cands in best.items():
            seen = set()
            for sp, model, c, th in sorted(cands, key=lambda x: -x[0]):
                if c in seen or len(seen) >= per_task:
                    continue
                seen.add(c)
                f.write(json.dumps({"task": tid, "speedup": sp, "source": model,
                                    "src": tasks[tid]["src"], "code": c.strip(), "thinking": th}) + "\n")
                n += 1
    print(f"{n} examples over {len(best)} tasks -> {out}")


def train(data, name, epochs, batch, lr, rank, max_len, seed=0, val=None):
    import tinker
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    rows = [json.loads(l) for l in open(data)]
    tok = get_tokenizer(MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), tok, model_name=MODEL)
    def to_datums(rows):
      datums, ntok = [], 0
      for r in rows:
          answer = f"```python\n{r['code']}\n```"
          content = ([{"type": "thinking", "thinking": r["thinking"]}, {"type": "text", "text": answer}]
                     if r.get("thinking") else answer)   # keep the model's own reasoning when we have it
          msgs = build_messages(r["src"]) + r.get("history", []) + [{"role": "assistant", "content": content}]
          mi, w = renderer.build_supervised_example(msgs, effort=THINK)
          if r.get("history"):
              # The renderer puts loss on every assistant turn. Earlier turns here are the failed attempts
              # (code only), so train on the final answer alone.
              w = w.clone()
              w[:renderer.build_generation_prompt(msgs[:-1], effort=THINK).length] = 0
          if mi.length > max_len:
              continue
          datums.append(datum_from_model_input_weights(mi, w, max_len))
          ntok += mi.length
      return datums, ntok

    datums, ntok = to_datums(rows)
    vdatums = to_datums([json.loads(l) for l in open(val)])[0] if val else []
    print(f"{len(datums)} examples, {ntok / 1e6:.2f}M tokens per epoch", flush=True)
    sc = tinker.ServiceClient()
    # Resumable at epoch granularity: a restarted run reloads weights + optimizer from the last saved state.
    prog_path = f"runs/{name}_progress.json"
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"epochs_done": 0, "state": None, "ckpts": []}
    if prog["state"]:
        tc = sc.create_training_client_from_state_with_optimizer(prog["state"]).result()
    else:
        tc = sc.create_lora_training_client(base_model=MODEL, rank=rank, seed=seed,
                                            user_metadata={"exp": name}).result()
    per_epoch = len(datums) // batch
    steps_total = epochs * per_epoch
    log = open(f"runs/{name}_train.jsonl", "a")
    ckpts = prog["ckpts"]

    def val_nll():
        tot = wt = 0.0
        for i in range(0, len(vdatums), batch):
            chunk = vdatums[i:i + batch]
            out = tc.forward(chunk, "cross_entropy").result()
            tot += sum(sum(o["elementwise_loss"].data) for o in out.loss_fn_outputs)
            wt += sum(float(sum(d.loss_fn_inputs["weights"].data)) for d in chunk)
        return tot / max(wt, 1)

    if vdatums and prog["epochs_done"] == 0:
        v = val_nll()
        log.write(json.dumps({"step": 0, "val_nll": v, "t": time.time()}) + "\n"); log.flush()
        print(f"val nll before training {v:.4f}", flush=True)
    for ep in range(prog["epochs_done"], epochs):
        order = list(range(len(datums)))
        random.Random(seed * 1000 + ep).shuffle(order)
        step = ep * per_epoch
        for i in range(0, len(order) - batch + 1, batch):
            chunk = [datums[j] for j in order[i:i + batch]]
            cur_lr = lr * max(0.05, 1 - step / steps_total)
            fb = tc.forward_backward(chunk, "cross_entropy")
            opt = tc.optim_step(adam_params=tinker.AdamParams(learning_rate=cur_lr))
            out = fb.result()
            opt.result()
            w = sum(float(sum(d.loss_fn_inputs["weights"].data)) for d in chunk)
            nll = sum(sum(o["elementwise_loss"].data) for o in out.loss_fn_outputs) / max(w, 1)
            step += 1
            log.write(json.dumps({"step": step, "epoch": ep, "lr": cur_lr, "nll": nll, "t": time.time()}) + "\n")
            log.flush()
            if step % 10 == 0:
                print(f"step {step}/{steps_total} nll {nll:.4f}", flush=True)
        ckpts.append(tc.save_weights_for_sampler(name=f"{name}-ep{ep + 1}").result().path)
        state = tc.save_state(name=f"{name}-state-ep{ep + 1}").result().path
        prog = {"epochs_done": ep + 1, "state": state, "ckpts": ckpts}
        json.dump(prog, open(prog_path, "w"))
        print("checkpoint", ckpts[-1], flush=True)
        if vdatums:
            v = val_nll()
            log.write(json.dumps({"step": step, "epoch": ep, "val_nll": v, "t": time.time()}) + "\n"); log.flush()
            print(f"val nll after epoch {ep + 1}: {v:.4f}", flush=True)
    json.dump({"checkpoints": ckpts, "examples": len(datums), "tokens_per_epoch": ntok, "epochs": epochs,
               "lr": lr, "rank": rank, "batch": batch}, open(f"runs/{name}_ckpts.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build")
    b.add_argument("tasks"); b.add_argument("out"); b.add_argument("pairs", nargs="+")
    b.add_argument("--min-speedup", type=float, default=0.0); b.add_argument("--per-task", type=int, default=1)
    b.add_argument("--require-thinking", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("data"); t.add_argument("--name", required=True); t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch", type=int, default=16); t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--rank", type=int, default=32); t.add_argument("--max-len", type=int, default=12000)
    t.add_argument("--val", default=None, help="held-out SFT jsonl; its loss is logged before training and after each epoch")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.tasks, a.out, a.pairs, a.min_speedup, a.per_task, a.require_thinking)
    else:
        train(a.data, a.name, a.epochs, a.batch, a.lr, a.rank, a.max_len, val=a.val)
