"""Modal deployment of the KernelBenchX grader (second-benchmark check). Same GPU type and image as the main grader.

    ./kopt/kbx_fetch.sh && modal deploy -m grader.kbx_modal
    fn = modal.Function.from_name("kernel-grader-kbx", "grade")
    fn.remote([{"file": "Fusion/attention.py", "code": "..."}, ...]) -> [result, ...]
"""
import os

import modal

GPU = os.environ.get("KG_GPU", "L4")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .pip_install("torch==2.15.0", "triton==3.9.0", "numpy", "tqdm")
    .add_local_python_source("grader")
    .add_local_dir("data/kbx", "/kbx")
)

app = modal.App("kernel-grader-kbx", image=image)


@app.function(gpu=GPU, timeout=3600, max_containers=int(os.environ.get("KG_MAX_CONTAINERS", "10")),
              scaledown_window=30, retries=1, cpu=2.0, memory=24576)
def grade(jobs: list[dict], timeout: float = 300.0) -> list[dict]:
    import json
    import subprocess
    import sys
    import tempfile
    import time

    out = []
    for job in jobs:
        d = tempfile.mkdtemp()
        jp, op = os.path.join(d, "job.json"), os.path.join(d, "out.json")
        json.dump(job, open(jp, "w"))
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, "-m", "grader.kbx_worker", jp, op], capture_output=True, text=True,
                               timeout=timeout, cwd="/root")
            if os.path.exists(op):
                r = json.load(open(op))
            else:
                r = {"status": "crash", "detail": (p.stderr or "")[-1500:]}
        except subprocess.TimeoutExpired:
            r = {"status": "timeout", "detail": f"> {timeout}s"}
        r["grade_seconds"] = round(time.time() - t0, 2)
        out.append(r)
    return out
