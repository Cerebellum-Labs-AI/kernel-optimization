# Small-model kernel optimization

Post-train a small open model to turn PyTorch modules into faster, correct Triton kernels.
Target metric: KernelBench Level 2, Triton backend, `fast_1`. KernelBench is evaluation only.

- `NOTES.md` — lab notebook: decisions, methodology, results, cost ledger. Start with its last section, "HANDOFF FOR THE WRITE-UP": consolidated results, definitions, file map, caveats, open items.
- `results/` — graded files behind every number. `artifacts/` — gzipped model outputs. `tasks/` — synthetic task sets.
- `grader/` — the grader (static gate, isolated workers, Modal app).
- `tests/` — hand-written cheating kernels and honest controls the grader is validated against.
- `kopt/` — prompts, sampling, training and evaluation code.

```bash
python -m tests.run_suite --local-cpu     # plumbing check, no GPU
KG_GPU=L4 modal deploy -m grader.modal_app
python -m tests.run_suite --modal         # real validation on the grading GPU
```

## Status (2026-12-05)

Experiments are finished; the next step is the write-up. Headline: RL against the grader took Inkling 2 Mini's first-attempt strict fast_1 on KernelBench Level 2 from 26.5% to 59.8% (TF32 reference; Claude Opus 5.5 zero-shot 68-69%), 79% with two revisions. The gain did not transfer to a second benchmark with a different task format (KernelBenchX). Details and caveats: `NOTES.md`.
