"""CPU check that generated tasks run, give finite output, and depend on their input.

    python -m kopt.validate_tasks in.jsonl out.jsonl
"""
import json
import multiprocessing as mp
import sys


def check(line):
    import torch
    torch.set_num_threads(1)
    try:
        ns = {}
        exec(json.loads(line)["src"], ns)
        ns["batch_size"] = 2
        m = ns["Model"](*ns["get_init_inputs"]()).eval()
        with torch.no_grad():
            a = m(*ns["get_inputs"]())
            b = m(*ns["get_inputs"]())
        ok = bool(torch.isfinite(a).all() and a.numel() > 0
                  and not torch.allclose(a, b, rtol=1e-4, atol=1e-7 * float(a.abs().mean() + 1e-30)))
    except Exception:
        ok = False
    return line if ok else None


if __name__ == "__main__":
    lines = open(sys.argv[1]).readlines()
    n = 0
    with mp.Pool(4) as pool, open(sys.argv[2], "w") as f:
        for out in pool.imap(check, lines, chunksize=8):
            if out:
                f.write(out)
                n += 1
    print(n, "valid of", len(lines))
