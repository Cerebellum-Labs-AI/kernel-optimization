"""Flag KernelBench tasks whose reference output does not depend on the input (CPU check).

    python -m kopt.degenerate 2 results/degenerate_L2.json
"""
import json
import multiprocessing as mp
import sys

from kopt import kernelbench


def check(src, q):
    import torch
    torch.set_num_threads(2)
    ns = {}
    exec(src, ns)
    for name in ("batch_size",):          # shrink the batch so CPU runs are quick
        if isinstance(ns.get(name), int) and ns[name] > 4:
            ns[name] = 4
    torch.manual_seed(0)
    m = ns["Model"](*ns["get_init_inputs"]()).eval()
    outs = []
    with torch.no_grad():
        for seed in (1, 2):
            torch.manual_seed(seed)
            o = m(*ns["get_inputs"]())
            outs.append(o if isinstance(o, torch.Tensor) else o[0])
    a, b = outs
    scale = a.abs().mean().item()
    q.put({"constant": bool(torch.allclose(a, b, atol=1e-6 * max(scale, 1e-30), rtol=1e-5)),
           "mean_abs": scale, "shape": list(a.shape)})


if __name__ == "__main__":
    level, out = int(sys.argv[1]), sys.argv[2]
    res = {}
    for t in kernelbench.load(level):
        q = mp.Queue()
        p = mp.Process(target=check, args=(t["src"], q))
        p.start()
        p.join(240)
        if p.is_alive():
            p.kill()
            res[t["id"]] = {"error": "timeout"}
        else:
            res[t["id"]] = q.get() if not q.empty() else {"error": "crash"}
        print(t["id"], t["name"], res[t["id"]], flush=True)
    json.dump(res, open(out, "w"), indent=1)
    print("constant-output tasks:", [k for k, v in res.items() if v.get("constant")])
