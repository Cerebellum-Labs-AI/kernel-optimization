"""Paired comparison of refinement chains: python -m kopt.chain_report <tasks> <dirA> <dirB> [chains]"""
import collections, json, random, sys
from kopt.refine import load, solved
from kopt.tasks import load_tasks


def chains(d, nchain=None):
    G = {t: load(f"{d}/graded_t{t}.jsonl") for t in (1, 2, 3)}
    by = {t: collections.defaultdict(list) for t in (1, 2, 3)}
    keys = [k for k in G[1] if nchain is None or k[1] < nchain]
    for k in keys:
        for t in (1, 2, 3):
            by[t][k[0]].append(any(k in G[u] and solved(G[u][k]) for u in range(1, t + 1)))
    att = {t: sum(1 for u in range(1, t + 1) for k in keys if k in G[u]) / len(keys) for t in (1, 2, 3)}
    return by, att


def main(spec, a, b, nchain=None):
    ids = [t["id"] for t in load_tasks(spec)]
    A, aa = chains(a, nchain); B, ab = chains(b, nchain)
    rng = random.Random(0)
    for t in (1, 2, 3):
        x = [sum(A[t][i]) / max(len(A[t][i]), 1) for i in ids]; y = [sum(B[t][i]) / max(len(B[t][i]), 1) for i in ids]
        d = [q - p for p, q in zip(x, y)]; n = len(d)
        bs = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(4000))
        print(json.dumps({"turns": t, "A": round(sum(x) / n, 3), "B": round(sum(y) / n, 3), "diff": round(sum(d) / n, 3),
                          "ci95": [round(bs[100], 3), round(bs[3900], 3)], "attempts": [round(aa[t], 2), round(ab[t], 2)],
                          "any_chain": [round(sum(any(A[t][i]) for i in ids) / n, 3), round(sum(any(B[t][i]) for i in ids) / n, 3)]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None)
