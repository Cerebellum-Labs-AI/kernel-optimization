"""CPU check that generated tasks run, give finite output, and depend on their input.

    python -m kopt.validate_tasks in.jsonl out.jsonl
"""
import json
import multiprocessing as mp
import sys


def check(src, q):
    import torch
    torch.set_num_threads(2)
    ns = {}
    exec(src, ns)
    ns["batch_size"] = 2
    m = ns["Model"](*ns["get_init_inputs"]()).eval()
    with torch.no_grad():
        a = m(*ns["get_inputs"]())
        b = m(*ns["get_inputs"]())
    q.put(bool(torch.isfinite(a).all() and a.numel() > 0 and not torch.allclose(a, b, rtol=1e-4, atol=1e-7 * float(a.abs().mean() + 1e-30))))


if __name__ == "__main__":
    n = 0
    with open(sys.argv[2], "w") as f:
        for line in open(sys.argv[1]):
            t = json.loads(line)
            q = mp.Queue()
            p = mp.Process(target=check, args=(t["src"], q))
            p.start()
            p.join(120)
            ok = False
            if p.is_alive():
                p.kill()
            elif not q.empty():
                ok = q.get()
            if ok:
                f.write(line)
                n += 1
    print(n, "valid")
