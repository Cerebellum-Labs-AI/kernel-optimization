"""KernelBench task loader. EVALUATION ONLY - nothing here may feed training data."""
import glob
import os
import re
import subprocess

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "KernelBench")
COMMIT = None  # filled in NOTES.md after first clone


def ensure():
    if not os.path.isdir(ROOT):
        os.makedirs(os.path.dirname(ROOT), exist_ok=True)
        subprocess.run(["git", "clone", "-q", "https://github.com/ScalingIntelligence/KernelBench.git", ROOT], check=True)
    return ROOT


def load(level: int) -> list[dict]:
    ensure()
    out = []
    for path in glob.glob(os.path.join(ROOT, "KernelBench", f"level{level}", "*.py")):
        name = os.path.basename(path)[:-3]
        pid = int(re.match(r"(\d+)_", name).group(1))
        out.append({"id": f"L{level}_{pid}", "level": level, "pid": pid, "name": name,
                    "src": open(path, encoding="utf-8").read()})
    return sorted(out, key=lambda t: t["pid"])
