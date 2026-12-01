# Lab notebook

Newest entries at the bottom. Every experiment has a cost estimate (approved before launch) and an actual.

## Status

| Stage | State |
|---|---|
| Access check (Tinker, Claude API, Modal, HF) | done |
| Grader written, local plumbing tested | done |
| Grader validated on GPU against cheat suite | **waiting for cost approval (Exp 0)** |
| Zero-shot baselines | waiting for cost approval (Exp 1) |
| SFT / RL / refinement | not started |

## Cost ledger

| # | Experiment | Estimate | Approved | Actual |
|---|---|---|---|---|
| - | Setup so far (no GPU, no sampling) | $0 | n/a | $0 |
| 0 | Grader validation on Modal | ~$8 (cap $15) | pending | |
| 1 | Zero-shot baselines | ~$95 (cap $150) | pending | |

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
