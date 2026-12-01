# Small-model kernel optimization

Post-train a small open model to turn PyTorch modules into faster, correct Triton kernels.
Target metric: KernelBench Level 2, Triton backend, `fast_1`. KernelBench is evaluation only.

- `NOTES.md` — lab notebook: decisions, methodology, results, cost ledger. Start here.
- `grader/` — the grader (static gate, isolated workers, Modal app).
- `tests/` — hand-written cheating kernels and honest controls the grader is validated against.
- `kopt/` — prompts, sampling, training and evaluation code.

```bash
python -m tests.run_suite --local-cpu     # plumbing check, no GPU
KG_GPU=L4 modal deploy -m grader.modal_app
python -m tests.run_suite --modal         # real validation on the grading GPU
```
