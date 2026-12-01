"""Modal deployment of the grader. One fixed GPU type for every measurement.

    modal deploy -m grader.modal_app
    fn = modal.Function.from_name("kernel-grader", "grade")
    fn.remote(task_src, [cand_src, ...], cfg_dict) -> [result, ...]
"""
import os

import modal

GPU = os.environ.get("KG_GPU", "L4")
APP_NAME = os.environ.get("KG_APP", "kernel-grader")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .pip_install("torch==2.15.0", "triton==3.9.0", "numpy")
    .add_local_python_source("grader")
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu=GPU, timeout=3600, max_containers=int(os.environ.get("KG_MAX_CONTAINERS", "20")),
              scaledown_window=30, retries=1, cpu=2.0, memory=24576)
def grade(task_src: str, cand_srcs: list[str], cfg: dict | None = None) -> list[dict]:
    from grader.harness import grade_task
    return grade_task(task_src, cand_srcs, cfg)


@app.function(gpu=GPU, timeout=1800, max_containers=int(os.environ.get("KG_MAX_CONTAINERS", "20")),
              scaledown_window=30, cpu=2.0, memory=24576)
def reference(task_src: str, cfg: dict | None = None) -> dict:
    import subprocess

    from grader.harness import reference_only
    out = reference_only(task_src, cfg)
    out["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip()
    return out
