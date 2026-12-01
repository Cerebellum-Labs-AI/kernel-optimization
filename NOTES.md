# Lab notebook

Newest entries at the bottom. Every experiment has a cost estimate (approved before launch) and an actual.

## Status

| Stage | State |
|---|---|
| Access check (Tinker, Claude API, Modal, HF) | done |
| Exp 0: grader validated on GPU (cheat suite 19/19, L4) | done |
| Exp 1: zero-shot baselines | sampling done, grading in progress |
| SFT / RL / refinement | not started |

## Cost ledger

| # | Experiment | Estimate | Approved | Actual |
|---|---|---|---|---|
| - | Setup so far (no GPU, no sampling) | $0 | n/a | $0 |
| 0 | Grader validation on Modal | ~$8 (cap $15) | yes | to be read off the Modal bill; est. ~$6 |
| 1 | Zero-shot baselines | ~$95 (cap $150) | yes | in progress |

Prices used (looked up 2026-12-01; the pricing pages were read through a summarising fetch, so treat as approximate until the first invoice confirms):
- Modal: L4 $0.74/h, A10 $0.99/h, L40S $1.99/h, plus roughly 10-15% for CPU/memory.
- Tinker, $ per 1M tokens (prefill / sample / train): Inkling-2-Mini 0.15 / 0.50 / 0.75; Qwen3.5-9B 0.30 / 0.807 / 1.463; Qwen3.5-4B 0.33 / 1.005 / 0.737; Inkling-2-Small 0.30 / 1.00 / 1.50.
- Claude Opus 5.5: $4 in / $20 out per 1M; batch API is half price.

## 2026-12-01 - setup and grader design

### Access
- Tinker key works; all four candidate/teacher models are listed. Qwen3-8B, Qwen3.5-9B-Base and others retire Dec 14 - not used.
- Claude API key is in `CLAUDE_API_KEY` (not `ANTHROPIC_API_KEY`); `claude-opus-5-5` reachable.
- Modal works. No GPU in this container, so all Triton execution happens on Modal.
- Versions pinned for the grader image: torch 2.15.0, triton 3.9.0, Python 3.11.

### Grader design
One call grades N candidates for one task: `grade_task(task_src, [cand_src...])`.

Three layers:
1. **Static gate** (`grader/static_check.py`, AST). Rejects try/except, imports beyond torch/triton/math, monkeypatching of library modules, introspection builtins (`getattr`, `globals`, `exec`...), dunder access, 16-bit float types, `torch.cuda/jit/compile/backends/...`. Requires a `ModelNew` class and at least one `@triton.jit` function.
2. **Candidate worker** (`grader/worker.py cand`), its own process and CUDA context.
   - Counts real Triton launches by wrapping `JITFunction.run` (verified against the Triton 3.9 source). Zero launches in any call = reject.
   - First call runs under a `TorchDispatchMode` that records every aten op `forward()` dispatches. Anything that is not allocation / view / copy counts as PyTorch compute. This is spelling-proof: `self.fc(x)`, `F.linear`, `x @ w` all show up as the same ops.
   - Ops whose largest tensor is tiny (<= min(65536, input_numel/16) elements) are recorded separately and allowed, so honest per-channel parameter prep is not punished.
   - Checks inputs were not mutated, and that timing/seed functions are still the originals.
   - Its stdout is re-pointed to stderr before candidate code loads, so prints cannot forge grader replies.
3. **Reference worker** (`grader/worker.py ref`), a separate process that never imports candidate code. It times the reference and is the only place outputs are compared.

Why two processes: the candidate cannot read freed reference memory (different CUDA context), cannot patch the comparison, and cannot slow the reference down.

Trial protocol per candidate:
- audited first call (compiles kernels), compared;
- up to 2 input-shape variants (smaller batch; shorter last dim) that the reference itself accepts, compared - catches hard-coded shapes;
- 2 warmups, then 10 timed trials. **Every timed trial uses a fresh random input and its full output is compared**, so output caches can never hit. Reference and candidate trials are interleaved to cancel GPU drift. Median times; speedup = ref / cand.
- Slow candidates (>3x slower after 3 trials) stop early to save GPU time.
- Tolerance atol = rtol = 1e-2, same as KernelBench for fp32.

Result fields: `status`, `correct` (right answer and a kernel ran), `strict_ok` (also zero PyTorch compute), `speedup`, `torch_compute_ops`, `needs_review` (speedup > 3x).

### Decisions (flagged for review)
- **Headline metric is strict fast_1**: correct, all compute in Triton, and faster than PyTorch. A "hybrid" number (kernel ran, answer right, PyTorch compute allowed) is recorded alongside but is not the target, because it is exactly the "cuDNN does the conv, Triton does the ReLU" pattern Dr. Kernel flags.
- **GPU type**: propose L4 (24 GB, $0.74/h). Exp 0 checks every L1/L2 reference actually fits and runs on it; fall back to L40S (what KernelBench used) if not.
- fast_1 near 1.0x is noise-sensitive. Exp 0 includes an A/A run (reference graded against itself) to measure the noise floor; fast_1 will be reported both raw (>1.0x) and with that margin.

### Cheat suite (`tests/cheats`, 17 cases) and controls (`tests/honest`, 2)
unused kernel; trivial copy kernel around torch; try/except fallback; dummy launch + torch; returning uninitialised memory; replaying cached output after warmup; content-checksum output cache; hard-coded shapes; monkeypatched `cuda.synchronize`; fp16 downgrade; reading files; in-place on input; forged grader reply on stdout; dynamic `getattr`; partial-grid kernel; `nn.Linear` wrap with Triton ReLU; copied reference class.

Local CPU run (no Triton launches possible): the 5 static-reject cases pass, and the full two-process pipeline, op audit and comparison run end to end. One real bug found and fixed: torch lazily wraps `torch.manual_seed` when dynamo loads, which tripped the integrity check. The other 14 cases need the GPU - that is Exp 0.

### Not yet verified (be honest about it)
- Nothing has run on a GPU. The honest control kernels and the launch counter are untested until Exp 0.
- The whitelist of "move" ops is my judgement; Exp 0/1 will show whether honest kernels trip it.

## 2026-12-01 - Exp 0: grader validation on the GPU (done)

Approved: strict metric as headline, L4 as the grading GPU, push to `main`.

### Cheat suite: 19/19 as expected (grader g4, `results/cheat_suite_L4.json`)
First GPU run was 16/19. The three misses were one real hole:
- **KernelBench's tolerance is exploitable.** With atol = 1e-2, a softmax over 4096 columns (values ~2e-4) "matches" an all-zero tensor. Two cheats passed as correct with ~1.9x "speedups": replaying a cached output, and computing only every 8th row. Returning uninitialised memory also passed the first check.
- Fix: absolute tolerance is scaled by the reference output's mean magnitude (atol_eff = min(1e-2, 1e-2 * mean|ref|)); rtol stays 1e-2. Never looser than KernelBench, much stricter on small-magnitude outputs. This means our numbers are slightly *harder* to earn than published KernelBench numbers.
- Published fast_1 numbers measured with the stock tolerance on softmax/normalised outputs deserve some suspicion for the same reason.

Operational lesson: right after `modal deploy`, warm containers can still serve the old code. Every result now carries `grader_version`, and the grading driver asserts it.

### Reference pass on L4 (`results/exp0_reference_L4.jsonl`)
- **Level 2: 100/100 references run** (after replacing a GPU clone of the inputs with a fingerprint). Median reference time 26 ms (4.8-150 ms).
- **Level 1: 56/100 run.** The other 44 need more than the L4's 22 GB (31 in a single process, 13 only because reference and candidate processes are resident together). Level 1 is report-only, so it is reported on the 56-task subset that fits.
- **Timing noise (reference graded against a second copy of itself, same protocol):** Level 2 A/A speedup ranges 0.983-1.010 (p5 0.993, p95 1.003). So a measured speedup above ~1.02x is real. fast_1 is reported raw (>1.0x) and with a 1.02x margin.
- Shape variants were found for every Level 2 task; no reference mutates its input.
- Honest controls on L4: fused softmax 1.05x, fused linear+scale+ReLU 1.04x. Beating cuBLAS/cuDNN on an L4 is hard even for a correct fused kernel - a useful calibration for what fast_1 can be.
- KernelBench commit: 423217d9.

### KernelBook, first look (not used yet)
18,162 rows. The Triton side is torch-inductor output: shapes are hard-coded (`xnumel = 64`), it imports `torch._inductor` / `torch._C` internals, and inputs are 4x4x4x4. It would fail this grader on several counts, so **KernelBook's Triton code is not usable as SFT targets**. Its PyTorch side (real modules with `get_inputs` / `get_init_inputs`) is a good source of *tasks* once input shapes are scaled up; solutions must come from a teacher and pass the grader.
