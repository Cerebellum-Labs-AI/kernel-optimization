"""Task sets. 'kb:1' / 'kb:2' = KernelBench levels (EVAL ONLY); anything else is a jsonl of {id, src}."""
import json

from kopt import kernelbench


def load_tasks(spec: str) -> list[dict]:
    if spec.startswith("kb:"):
        return kernelbench.load(int(spec[3:]))
    return [json.loads(l) for l in open(spec)]
