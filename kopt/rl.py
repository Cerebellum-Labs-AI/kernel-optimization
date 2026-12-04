"""RL against the grader: first attempts only, group-centred reward, importance-sampling policy gradient.

    KG_REF_TF32=1 python -m kopt.rl --name rl1 --rounds 6 [--init-state tinker://...]

Each round: sample G attempts on each of T training tasks from the current weights (temperature 1,
so the sampled log-probs are the policy's), grade them, reward each attempt, subtract the task's mean
reward, and take a few optimizer steps on the tokens the model sampled. Tasks whose attempts all got
the same reward carry no gradient and are not sent to training.

Reward (frozen before the first run):
    not strict-correct                    0
    correct, speedup s <= 1.02            0.3 + 0.2 * min(s, 1)
    correct, s > 1.02                     0.8 + 0.2 * min(log2(s), 2) / 2

Resumable at every stage: rollouts and grades are files per round, weights + optimizer are saved after
each round. Never touches KernelBench; tasks come from --tasks (the hard training set).
"""
import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

from kopt import grade as grade_mod
from kopt.prompt import build_messages, extract_code
from kopt.tasks import load_tasks

MODEL = "thinkingmachines/Inkling-2-Mini"
THINK = 0.3


def reward(g):
    if g["status"] != "ok":
        return 0.0
    s = g["speedup"]
    if s <= 1.02:
        return 0.3 + 0.2 * min(s, 1.0)
    return 0.8 + 0.2 * min(math.log2(s), 2.0) / 2.0


def read(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", default="tasks/hard/train.jsonl")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--tasks-per-round", type=int, default=128)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--init-state", default=None, help="tinker:// weights state to start from")
    ap.add_argument("--n-trials", default="5")
    a = ap.parse_args()

    import tinker
    import torch
    from tinker import TensorData
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    d = f"runs/rl/{a.name}"
    os.makedirs(d, exist_ok=True)
    prog_path = f"{d}/progress.json"
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"rounds_done": 0, "state": None, "ckpts": []}
    tasks = load_tasks(a.tasks)
    order = list(range(len(tasks)))
    random.Random(1234).shuffle(order)
    tok = get_tokenizer(MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), tok, model_name=MODEL)
    svc = tinker.ServiceClient()
    if prog["state"]:
        tc = svc.create_training_client_from_state_with_optimizer(prog["state"]).result()
    elif a.init_state:
        tc = svc.create_training_client_from_state(a.init_state).result()
    else:
        tc = svc.create_lora_training_client(base_model=MODEL, rank=32, user_metadata={"exp": a.name}).result()
    params = tinker.SamplingParams(max_tokens=a.max_tokens, temperature=1.0, stop=renderer.get_stop_sequences())
    log = open(f"{d}/log.jsonl", "a")

    for r in range(prog["rounds_done"], a.rounds):
        t0 = time.time()
        ids = [order[(r * a.tasks_per_round + j) % len(order)] for j in range(a.tasks_per_round)]
        batch_tasks = [tasks[i] for i in ids]
        roll_path, s_path, g_path = f"{d}/rollouts_r{r}.jsonl", f"{d}/samples_r{r}.jsonl", f"{d}/graded_r{r}.jsonl"

        # 1. rollouts from the current weights (skipped for tasks already on disk)
        have = {x["task"] for x in read(roll_path)}
        todo = [t for t in batch_tasks if t["id"] not in have]
        if todo:
            sc = tc.save_weights_and_get_sampling_client(name=f"{a.name}-r{r}")

            def one(t):
                prompt = renderer.build_generation_prompt(build_messages(t["src"]), effort=THINK)
                for attempt in range(5):
                    try:
                        resp = sc.sample(prompt=prompt, num_samples=a.group, sampling_params=params).result()
                        break
                    except Exception:
                        if attempt == 4:
                            raise
                        time.sleep(5 * (attempt + 1))
                rows = []
                for i, seq in enumerate(resp.sequences):
                    msg, _ = renderer.parse_response(seq.tokens)
                    text = renderers.get_text_content(msg)
                    rows.append({"task": t["id"], "i": i, "prompt": prompt.to_ints(), "tokens": list(seq.tokens),
                                 "logprobs": list(seq.logprobs), "code": extract_code(text),
                                 "stop": str(seq.stop_reason)})
                return rows

            with open(roll_path, "a") as f, ThreadPoolExecutor(32) as ex:
                for rows in ex.map(one, todo):
                    for row in rows:
                        f.write(json.dumps(row) + "\n")
                    f.flush()
        rolls = read(roll_path)

        # 2. grade (kopt.grade is resumable and journals its Modal calls)
        if len(read(s_path)) < len(rolls):
            with open(s_path, "w") as f:
                for x in rolls:
                    f.write(json.dumps({"task": x["task"], "i": x["i"], "model": f"{a.name}-r{r}", "code": x["code"],
                                        "in_tok": len(x["prompt"]), "out_tok": len(x["tokens"]), "stop": x["stop"]}) + "\n")
        grade_mod.main(s_path, g_path, a.tasks, a.n_trials)
        G = {(g["task"], g["i"]): g for g in read(g_path)}

        # 3. rewards, centred per task
        by = {}
        for x in rolls:
            by.setdefault(x["task"], []).append((x, reward(G[(x["task"], x["i"])])))
        data, n_flat = [], 0
        for grp in by.values():
            mean = sum(rw for _, rw in grp) / len(grp)
            if max(rw for _, rw in grp) - min(rw for _, rw in grp) < 1e-9:
                n_flat += 1
                continue
            for x, rw in grp:
                allt = x["prompt"] + x["tokens"]
                P = len(x["prompt"])
                data.append(tinker.Datum(
                    model_input=tinker.ModelInput.from_ints(allt[:-1]),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(torch.tensor(allt[1:])),
                        "logprobs": TensorData.from_torch(torch.tensor([0.0] * (P - 1) + x["logprobs"])),
                        "advantages": TensorData.from_torch(torch.tensor([0.0] * (P - 1) + [rw - mean] * len(x["tokens"]))),
                    }))
        random.Random(r).shuffle(data)

        # 4. update
        futs = []
        for i in range(0, len(data), a.batch):
            fb = tc.forward_backward(data[i:i + a.batch], "importance_sampling")
            op = tc.optim_step(adam_params=tinker.AdamParams(learning_rate=a.lr, beta1=0.9, beta2=0.95, eps=1e-8))
            futs.append((fb, op))
        for fb, op in futs:
            fb.result()
            op.result()
        ckpt = tc.save_weights_for_sampler(name=f"{a.name}-after-r{r}").result().path
        state = tc.save_state(name=f"{a.name}-state-r{r}").result().path
        prog = {"rounds_done": r + 1, "state": state, "ckpts": prog["ckpts"] + [ckpt]}
        json.dump(prog, open(prog_path, "w"))

        rws = [reward(g) for g in G.values()]
        n = len(rws)
        row = {"round": r, "n": n, "mean_reward": round(sum(rws) / n, 4),
               "correct": round(sum(g["status"] == "ok" for g in G.values()) / n, 4),
               "fast": round(sum(g["status"] == "ok" and g["speedup"] > 1.02 for g in G.values()) / n, 4),
               "no_code": round(sum(g["status"] == "no_code" for g in G.values()) / n, 4),
               "mean_out_tok": round(sum(len(x["tokens"]) for x in rolls) / len(rolls)),
               "trained_on": len(data), "flat_groups": n_flat, "steps": len(futs),
               "train_tokens": sum(dd.model_input.length for dd in data),
               "sample_out_tokens": sum(len(x["tokens"]) for x in rolls),
               "minutes": round((time.time() - t0) / 60, 1), "ckpt": ckpt}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)
    print("RL DONE", flush=True)


if __name__ == "__main__":
    main()
