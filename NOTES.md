# Lab notebook

**New here? Read the last section first: "HANDOFF FOR THE WRITE-UP".** It has the consolidated results, definitions, file map, caveats and open items. The dated sections above it are the full history.

Newest entries at the bottom. Every experiment has a cost estimate (approved before launch) and an actual.

## Status

| Stage | State |
|---|---|
| Access check (Tinker, Claude API, Modal, HF) | done |
| Exp 0: grader validated on GPU (cheat suite 20/20, L4, grader g6) | done |
| Exp 1: zero-shot baselines | done |
| Exp 2: SFT data + first fine-tune (code-only targets) | done - **negative result** |
| Exp 2b: retrain keeping the model's own reasoning | done - small gain (+0.03 fast_1@1 on L2) |
| Exp 3: harder task set + test-time refinement | done - **refinement is a large gain** (0.39 -> 0.68 per chain on L2) |
| Reference decision (user, Dec 3): **TF32-enabled PyTorch reference is the headline**; standard reference reported alongside | in force |
| Exp 4: fine-tune on the model's own repairs | done - small gain (+0.05 per chain on L2 with 2 revisions, CI just clears 0) |
| Exp 5 pilot: RL against the grader, 6 rounds | done - **held-out first-attempt fast rate 0.276 -> 0.371** (+0.095, CI [+0.062,+0.130]) |
| Exp 5 full run: RL to 30 rounds (24,576-token limit) | done - **held-out first-attempt fast rate 0.264 untrained -> 0.540** |
| KernelBench L2 with the round-30 RL weights (TF32, run once) | done - **fast_1 first attempt 0.265 -> 0.598; 0.79 with 2 revisions** (Claude Opus 5.5 first attempt: 0.69) |
| KernelBench Level 1 with the RL weights (report only, TF32) | done - fast_1 first attempt 0.125 -> 0.174 on 66 tasks |
| Second benchmark: KernelBenchX (170 usable tasks) | done - **no transfer**: correct 0.341 untrained vs 0.346 RL; fewer compile errors, more wrong outputs |
| Next step | **write-up** (user decision, Dec 5). No further training planned. See "HANDOFF FOR THE WRITE-UP" at the end of this file. |

## Cost ledger

| # | Experiment | Estimate | Approved | Actual |
|---|---|---|---|---|
| 0 | Grader validation on Modal | ~$8 (cap $15) | yes | Modal, see below |
| 1 | Zero-shot baselines | ~$95 (cap $150) | yes | Tinker ~$34 + Claude $15.39 + Modal, see below |
| 1b | Regrade after grader fixes | ~$5 (cap $10) | yes | Modal, see below |
| 2 | Synthetic data + code-only fine-tune | ~$340 (cap $420) for 2 + 2b | yes | ~$170: Claude ~$68, Tinker ~$31, Modal ~$70 |
| 2b | Retrain with reasoning | ~$90, inside Exp 2's budget | yes | ~$76: Tinker ~$36, Modal ~$40 |
| 3 | Harder tasks + test-time refinement | ~$82 (cap $110) | yes | ~$38: Tinker ~$11, Modal ~$27 |
| 4 | Fine-tune on repairs (incl. TF32 baseline re-grading) | ~$210, later ~$250 (cap $280) | yes | ~$246: Tinker ~$112, Modal $134 billed |
| 5p | RL pilot (6 rounds + held-out scoring) | ~$55 | yes | ~$54: Tinker ~$32 from tokens, Modal ~$21 estimated (not yet read from billing) |
| 5 | RL rounds 6-29 + held-out checks every 6 rounds | ~$235 (cap $290) | yes | ~$251: Tinker ~$162 from tokens, Modal ~$89 estimated (not yet read from billing) |
| 5k | KernelBench L2 with RL weights | (in Exp 5 estimate) | yes | ~$12 |
| 6 | KernelBench Level 1 with RL weights + KernelBenchX check | ~$5 + ~$25 (cap $40) | yes | ~$7 + ~$18 (Tinker ~$14 from tokens incl. ~$2.6 wasted on a prompt bug; Modal estimated) |
| | **Total to date** | | | **~$983**: Modal ~$465 ($333 billed through Dec 3; ~$132 since then estimated from attempt counts and grading seconds), Tinker ~$434 from token counts, Claude ~$84 from token counts |

Billing reconciliation, 2026-12-02 09:45 UTC:
- **Modal** is billed: $61.53 on Dec 1 and $110.52 on Dec 2 for `kernel-grader`.
- **Tinker**'s usage report now reaches 04:00 UTC Dec 2 but is org-wide and incomplete: it includes usage that is not from this project (Kimi sampling, Inkling 2 Small training) and shows no Qwen sampling at all yet. It lists $33.72 of Inkling 2 Mini *training* by 04:00, against the $8.40 I computed for my one training run by then. Either someone else trained Mini in the org, or training is billed differently from my assumption (tokens x epochs x $0.75/M). **Unresolved - needs a look at the Tinker console.**
- **Claude** cannot be read with this key; still token counts x list price.

Actuals, as of 2026-12-01 22:56 UTC:
- **Modal: $59.90 billed** for the `kernel-grader` app (Exp 0 + 1 + 1b together; the bill is per app per day, so the split is not separable). My estimate for the three was ~$53. Two runs were wasted (a stalled reference pass, and a first grading pass that crawled behind 5-minute timeouts).
- **Tinker: ~$34, not yet billed.** Computed from returned token counts (6,000 samples, 44.8M output tokens) at list prices. Tinker's usage report lags by hours; to be reconciled.
- **Claude: $15.39, not confirmed on a bill.** 459,564 input + 1,447,299 output tokens over 300 batch requests at $4/$20 per 1M, half price for batch. The key cannot read the org cost report.
- Standing instruction from the user: keep `kernel-grader` at about 20 containers.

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

## 2026-12-01 - Exp 1: zero-shot baselines (done)

Setup: same prompt for every model (`kopt/prompt.py`: rules + one worked example that is not a KernelBench task). Tinker models at temperature 0.7, 16k max tokens. Claude Opus 5.5 at effort high via the batch API. Level 2: 100 tasks. Level 1: the 56 tasks that fit the L4. Graded files: `results/exp1/`.

`fast_1` is strict: correct on every trial and shape variant, all compute in Triton, and faster than PyTorch. `@1` is the expectation for one sample per task; best-of-k keeps the best of k samples.

### Level 2 (primary)

| model | k | correct@1 | fast_1@1 | fast_1@1 (>1.02x) | fast_1 best-of-k |
|---|---|---|---|---|---|
| Claude Opus 5.5 | 2 | 0.855 | **0.730** | 0.730 | 0.840 |
| Inkling 2 Small, thinking effort 0.3 | 4 | 0.743 | 0.448 | 0.440 | 0.690 |
| Inkling 2 Mini, thinking effort 0.3 | 8 | 0.576 | **0.388** | 0.385 | 0.680 |
| Inkling 2 Small, default effort 0.9 | 4 | 0.305 | 0.165 | 0.165 | 0.380 |
| Inkling 2 Mini, default effort 0.9 | 8 | 0.250 | 0.168 | 0.168 | 0.400 |
| Qwen3.5-9B | 8 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen3.5-4B | 8 | 0.000 | 0.000 | 0.000 | 0.000 |

### Level 1 (report only, 56 tasks)

| model | k | correct@1 | fast_1@1 | fast_1 best-of-k |
|---|---|---|---|---|
| Claude Opus 5.5 | 1 | 0.679 | 0.375 | 0.375 |
| Inkling 2 Small, effort 0.3 | 2 | 0.688 | 0.295 | 0.375 |
| Inkling 2 Mini, effort 0.3 | 4 | 0.589 | 0.277 | 0.429 |
| Inkling 2 Mini, effort 0.9 | 4 | 0.415 | 0.228 | 0.429 |
| Inkling 2 Small, effort 0.9 | 2 | 0.420 | 0.170 | 0.214 |
| Qwen3.5-9B | 4 | 0.018 | 0.004 | 0.018 |
| Qwen3.5-4B | 4 | 0.013 | 0.000 | 0.000 |

### What the numbers say
- **Inkling 2 Mini is already far above the small models in the literature.** 0.39 strict fast_1 with one sample, 0.68 with eight. It writes fully fused conv kernels unprompted.
- **Inkling's default thinking effort hurts.** At 0.9 over half the samples spend all 16k tokens reasoning and never emit code. Effort 0.3 more than doubles fast_1 at 40% of the tokens. All further Inkling work uses 0.3.
- **Qwen3.5 4B/9B are at zero** on Level 2: 0 correct of 1,600 samples. Failures are ordinary bugs (undefined names, wrong arity, shape unpacking, Triton compile errors).
- **Claude Opus 5.5 is the clear teacher**: 0.73 at one sample, against 0.45 for Inkling 2 Small.
- **The bar for "not just sample more"**: Mini best-of-8 is 0.68. A trained Mini has to beat that with fewer samples.
- No model ran compute in PyTorch: the `torch_compute` status never fired on real samples. The prompt states the rule and models follow it.
- The 1.02x noise margin barely moves anything; wins are rarely marginal.

### Hand review of speedups above 3x
238 strict-correct kernels on 46 Level 2 tasks exceed 3x. I read the top kernel for the 9 largest tasks (L2_72 157x, L2_50 74x, L2_96 62x, L2_77 59x, L2_80 59x, L2_44 39x, L2_89 36x, L2_65 35x, L2_14 33x) plus a mid-range conv (L2_25 2.3x). None is a grader exploit. They fall into three kinds:
1. **Fusion that never writes the big intermediate** (conv-transpose + pool + global mean in one kernel).
2. **Algebraic shortcuts**: `sum(x @ W.T)` becomes a dot with the column-sum of W; pooling after a linear conv is folded into effective weights.
3. **A degenerate task.** L2_80 (`Gemm, Max, Subtract, GELU`) takes a max with keepdim, then subtracts the mean over that size-1 dim, so the output is identically zero. A model noticed and returns zeros (59x). Correct, but the task measures nothing. TODO: flag every task whose reference output does not depend on the input and report fast_1 with and without them.

Not every >3x kernel was read (only one per task for the largest 9). The remaining 37 tasks are unreviewed.

### Grader changes made during Exp 1 (now g6, cheat suite 20/20)
- g5: the torch-op audit moved from the first call to after warmup. Autotuned kernels launch many configs on the first call and were rejected as `inconsistent_launches` (66 of Claude's 200 Level 2 samples). Claude's Level 2 fast_1@1 went from 0.455 to 0.730 after the regrade.
- g6: static check no longer rejects a variable named `id`, `.data_ptr()`, or `triton.language.extra` (libdevice) imports. 142 samples were affected.
- Rows are a mix of g4 (4,434) and g6 (370 regraded). Only rows whose verdict could change were regraded.
- 679 Level 1 rows are `infra_error`/`ref_error` on tasks that do not fit the L4; those tasks are excluded from all Level 1 numbers.

### Differences from stock KernelBench (affects comparability with published numbers)
- Models run in `eval()` mode here; KernelBench's harness does not call `eval()`, so BatchNorm uses batch statistics there and Dropout is active.
- Tolerance is scale-aware (stricter); strict no-PyTorch-compute rule; shape-variant checks; fresh input on every timed trial; L4 instead of L40S.
- So these numbers are not directly comparable to DRTriton's or Dr. Kernel's.

### Decision
Base model: **Inkling 2 Mini at thinking effort 0.3.** Teacher: **Claude Opus 5.5.** Qwen3.5 would give an easy "from zero" jump but is a much weaker and pricier starting point.

## 2026-12-02 - Exp 2: first fine-tune of Inkling 2 Mini (code-only SFT) - negative result

Approved: base model Inkling 2 Mini (effort 0.3); leave slower-than-PyTorch solutions out of the training set.

### Data
- `kopt/synth.py`, seed 20261201: 2,400 synthetic tasks that run on CPU and whose output depends on the input; 2,200 train / 200 held out (`tasks/synth/`). Op chains matching any KernelBench L1/L2 name signature are excluded.
- Candidates on the 2,200 train tasks: 1 Claude Opus 5.5 sample each (2,200) and 4 Inkling 2 Mini samples each (8,800). Graded with 5 timed trials.

| Source | Strict-correct | Also faster than PyTorch |
|---|---|---|
| Claude Opus 5.5 (2,200) | 96.3% | 55.5% |
| Inkling 2 Mini (8,800) | ~81% | ~50% |

- Training set: fastest verified solution per task with speedup > 1.02x. **1,648 examples** (1,171 from Mini's own samples, 477 from Claude). Median speedup 1.53x. Target = code only, no reasoning.
- The synthetic tasks are easier than KernelBench L2: untrained Mini is 78% correct on them against 58% on L2.

### Training
LoRA rank 32, batch 16, lr 3e-4 linear decay, 3 epochs, 3.74M tokens/epoch (~$8.40). Mean NLL per epoch: 0.094, 0.073, 0.062. Checkpoints in `results/exp2/exp2_sft_ckpts.json`.

### Results

Held-out synthetic tasks (200 tasks, k=4):

| Model | correct@1 | fast_1@1 | fast_1 best-of-4 | geomean speedup | avg output tokens |
|---|---|---|---|---|---|
| Untrained | 0.782 | **0.464** | 0.670 | 1.08x | 3,302 |
| Epoch 1 | 0.475 | 0.280 | 0.475 | 1.16x | 1,030 |
| Epoch 2 | 0.606 | 0.394 | 0.620 | 1.28x | 1,085 |
| Epoch 3 | 0.645 | 0.403 | 0.615 | 1.17x | 1,009 |

KernelBench Level 2 (100 tasks, k=8), epoch 3 checkpoint:

| Model | correct@1 | fast_1@1 | @2 | @4 | @8 | geomean speedup | avg output tokens |
|---|---|---|---|---|---|---|---|
| Untrained | 0.576 | **0.388** | 0.526 | 0.628 | 0.680 | 1.14x | 6,469 |
| Code-only SFT | 0.339 | 0.256 | 0.341 | 0.423 | 0.500 | 1.38x | 1,595 |

### Reading
- **Per sample, the fine-tune is worse everywhere.** fast_1@1 on L2 fell from 0.388 to 0.256.
- **Cause (hypothesis, strongly suggested by the token counts):** targets had no reasoning, so the model learned to skip its thinking phase. Output per sample fell ~4x and correctness fell with it (L2 0.576 -> 0.339). The held-out task set told the same story, so it did its job as a selection signal.
- When it is correct, its kernels are faster (1.38x vs 1.14x geomean on L2). The "write fused, fast kernels" part transferred; the "get it right" part broke.
- At equal output tokens it is roughly a wash (4 SFT samples ~ 1 base sample in tokens: 0.423 vs 0.388), but grading cost per candidate dominates token cost, so per-sample quality is what matters.
- I should have caught this before spending: the stored samples kept only the final code, so the reasoning was never available as a target. The sampler now stores it (`thinking` field) and `kopt.sft` can train on reasoning + code.

### Next (Exp 2b, proposed)
Retrain on Mini's own verified, faster-than-PyTorch samples **with their reasoning** (self-distillation / filtered behaviour cloning). Needs a resample of the train tasks because the earlier reasoning was not kept. ~$90, inside the Exp 2 budget.

### Infrastructure notes
- The session container restarted twice mid-grading. Grading now uses detached Modal calls with a journal of call ids (`*.calls`), paid samples are committed under `artifacts/`, graded results under `results/`.
- Modal cost per graded candidate: ~$0.006 on synthetic tasks, ~$0.012 on KernelBench.

### Degenerate KernelBench L2 tasks (CPU check, `results/degenerate_L2.json`)
Five Level 2 references give the same output (to 1e-5 relative) for different random inputs: L2_9, L2_36, L2_42, L2_80, L2_83. Checked at batch size 4 on CPU, so treat as "effectively constant", not proven for the full shapes. Excluding them barely moves fast_1@1: Claude 0.730 -> 0.721, untrained Mini 0.388 -> 0.376, code-only SFT 0.256 -> 0.257. Headline numbers keep all 100 tasks.

## 2026-12-02 - Exp 2b: retrain keeping the model's own reasoning - small gain

Change from Exp 2: targets are Inkling 2 Mini's own verified, faster-than-PyTorch samples **including their reasoning** (self-distillation). Claude's solutions are not used (no visible reasoning). Resampled the 2,200 train tasks x 4 with reasoning stored: 81.9% strict-correct, 47.7% also faster. Training set: 1,460 examples (fastest verified per task, speedup > 1.02x), 6.33M tokens/epoch, 3 epochs, same hyperparameters. NLL ~0.22 -> ~0.21 (reasoning is much less predictable than code).

Held-out synthetic tasks (200 tasks, k=4):

| Model | correct@1 | fast_1@1 | best-of-4 | avg output tokens |
|---|---|---|---|---|
| Untrained | 0.782 | 0.464 | 0.670 | 3,302 |
| Epoch 1 | 0.809 | 0.466 | 0.655 | 3,133 |
| Epoch 2 (selected) | 0.824 | **0.492** | 0.710 | 3,259 |
| Epoch 3 | 0.819 | 0.486 | 0.700 | 3,297 |

KernelBench Level 2 (100 tasks, k=8), all three models on the same grader:

| Model | correct@1 | fast_1@1 | @2 | @4 | @8 | geomean speedup | avg output tokens |
|---|---|---|---|---|---|---|---|
| Untrained Inkling 2 Mini | 0.576 | 0.388 | 0.526 | 0.628 | 0.680 | 1.14x | 6,469 |
| Code-only SFT (Exp 2) | 0.339 | 0.256 | 0.341 | 0.423 | 0.500 | 1.38x | 1,595 |
| **With-reasoning SFT (Exp 2b)** | 0.611 | **0.417** | 0.555 | 0.654 | **0.720** | 1.13x | 6,402 |
| Claude Opus 5.5 (k=2) | 0.855 | 0.730 | 0.840 | | | 2.86x | |

### Reading
- **Keeping the reasoning fixed the regression** and gives a small gain: fast_1@1 0.388 -> 0.417, best-of-8 0.680 -> 0.720. Paired over the 100 tasks the difference is +0.030 with a 95% bootstrap interval of [0.00, 0.06]; 30 tasks improved, 22 got worse. Real but marginal, and nowhere near the "2x base" target.
- **It does not beat best-of-k**: trained @1 (0.417) is below untrained @2 (0.526). At equal sample count it is ahead by ~0.03 at every k.
- Unlike the code-only run, the speed of correct kernels did not improve (1.13x vs 1.14x). Self-distillation mostly bought correctness.
- Why so little: the training tasks are too easy for this model. Untrained Mini already solves 82% of them, so its own successes carry little new information. The hard part of L2 (transposed 3-D convs with pooling, where Mini fails and Claude succeeds) is under-represented.
- 39 strict kernels exceed 3x in this run; not hand-reviewed beyond the task-level review done in Exp 1.

### Options for the next step (not started; each needs its own estimate and approval)
1. **Test-time refinement.** Give the model the grader's error or timing and let it revise for 1-2 turns. Over half of Mini's failures are runtime errors and wrong outputs, which feedback addresses directly. Needs no training, and produces repair trajectories that can be trained on later.
2. **Harder training tasks + Claude as teacher with visible reasoning.** Generate tasks closer to L2's hard cases, keep those where Mini mostly fails, and have Claude write a short plan before the code so the targets carry reasoning.
3. **More rounds of self-distillation / RL** on the current task distribution. Cheapest, but the +0.03 from round one suggests diminishing returns unless the tasks get harder.

## 2026-12-02 - Exp 3: harder task set and test-time refinement

### Harder generator (`kopt/synth.py --hard`)
Heads weighted to 2-D/3-D and transposed convs (strided, with output padding) and large linear layers, sized like the hard end of Level 2; chains of 3-6 ops with more pooling, norms and reductions (including spatial sums/means); almost no head-less tasks. Same KernelBench signature exclusion. `kopt/validate_tasks.py` filters tasks on CPU.

Calibration with untrained Mini (200 tasks, k=4, `tasks/hard/val.jsonl`, now the hard held-out set):

| | Easy synthetic | Hard set | KernelBench L2 |
|---|---|---|---|
| correct@1 | 0.782 | 0.685 | 0.576 |
| fast_1@1 | 0.464 | **0.383** | **0.388** |
| best-of-4 | 0.670 | 0.585 | 0.628 |
| avg output tokens | 3,302 | 6,227 | 6,469 |

One round was enough. Per-head fast_1 is close for 3-D transposed convs (0.22 vs 0.20), matmul and linear; the hard set is harder than L2 on 3-D convs (0.10 vs 0.20) and 2-D convs (0.24 vs 0.38), and easier on 2-D transposed convs (0.36 vs 0.11).

### Refinement (`kopt/refine.py`)
A chain = first attempt, then up to 2 revisions. Each revision sees the task, the model's previous code (not its reasoning) and the grader's verdict: error text, mismatch size, or measured time against PyTorch. A chain stops once it is strict-correct and > 1.02x. No reference values are shown. Feedback wording was written once, tried on the hard held-out set, and frozen before the single KernelBench run.

Hard held-out set, untrained Mini, 4 chains/task:

| | chain fast_1 | chain correct | attempts/chain |
|---|---|---|---|
| 1 turn | 0.383 | 0.685 | 1.00 |
| <= 2 turns | 0.583 | 0.889 | 1.62 |
| <= 3 turns | 0.686 | 0.922 | 2.04 |

Independent best-of-2/3/4 on the same tasks: 0.508 / 0.560 / 0.585. One-revision fix rates: correct-but-slow 38%, runtime error 34%, wrong output 26%, timeout 7%, shape-variant failure 0 of 8.

**KernelBench Level 2 (100 tasks, 8 chains/task, strict fast_1 > 1.0x):**

| Model | turns | chain fast_1 | chain correct | attempts/chain | any of 2 chains | any of 4 | any of 8 |
|---|---|---|---|---|---|---|---|
| Untrained Mini | 1 | 0.388 | 0.576 | 1.00 | 0.526 | 0.628 | 0.680 |
| Untrained Mini | <= 2 | 0.561 | 0.785 | 1.61 | 0.669 | 0.738 | 0.790 |
| Untrained Mini | <= 3 | **0.677** | 0.850 | 2.05 | 0.761 | 0.815 | **0.850** |
| With-reasoning SFT | 1 | 0.417 | 0.611 | 1.00 | 0.555 | 0.654 | 0.720 |
| With-reasoning SFT | <= 2 | 0.604 | 0.802 | 1.59 | 0.707 | 0.767 | 0.810 |
| With-reasoning SFT | <= 3 | **0.698** | 0.854 | 1.99 | 0.775 | 0.821 | 0.840 |
| Claude Opus 5.5, single shot | 1 | 0.730 | 0.855 | 1.00 | 0.840 | | |

### Reading
- **Refinement is the first large gain in this project.** One chain of untrained Mini goes from 0.388 to 0.677 using 2.05 attempts on average. Paired over tasks: +0.29, 95% bootstrap interval [0.25, 0.34].
- **It beats sampling more.** Independent best-of-2 is 0.526 and best-of-3 is 0.591; one 3-turn chain (2.05 attempts) reaches 0.677, about what 8 independent samples reach (0.680).
- **With 8 chains, untrained Mini reaches 0.85**, level with Claude's best-of-2 (0.84), using about 16 attempts per task.
- **The fine-tune adds little on top**: +0.02 at 3 turns, interval [-0.001, 0.043]. With 8 chains it is no better (0.84 vs 0.85).
- The hard held-out set predicted the L2 result closely (0.686 vs 0.677 at 3 turns), so it is a good development set.
- Speedups > 3x among revised kernels: 85 kernels on 31 tasks; 27 of those tasks already had > 3x kernels reviewed in Exp 1. Four tasks are new at 3-7x (L2_24, L2_27, L2_31, L2_46) and were **not** hand-reviewed.
- Claude was not given refinement turns, so "level with Claude" compares Mini with feedback against Claude without it.

### Cost
Tinker ~$11 (1,600 calibration samples + 2,465 revisions). Modal ~$27 (today's bill $137.29 minus $110.52 at the end of Exp 2b). Hard tasks grade in ~10 s each, so my $0.010/candidate assumption was high; skipping calibration round 2 and the second pilot saved the rest.

## 2026-12-02 - Finding: part of the matmul-task speedup is a precision setting (TF32)

Found while hand-reviewing the four new > 3x tasks from Exp 3. L2_24, L2_27 and L2_46 are ordinary fusion (no large intermediate). L2_31 (`Conv2d, Min, Add, Multiply`, full-size output) showed 4.1x over cuDNN, which a plain FP32 kernel should not manage on an L4. Cause:

- Triton's `tl.dot` uses **TF32** tensor cores by default (reduced mantissa in the multiply). PyTorch enables TF32 for cuDNN convolutions by default but **not** for `matmul` / `nn.Linear` (cuBLAS runs full FP32).
- So on matmul-headed tasks a Triton kernel is compared against a reference doing more precise, slower arithmetic. TF32 error is ~1e-3 relative, inside the 1e-2 tolerance.
- Measured (`results/exp0_reference_L4_tf32.jsonl`): with `torch.backends.cuda.matmul.allow_tf32 = True`, the Level 2 **Gemm / Matmul / BMM references run 2.2-2.7x faster** (median 2.34x for Gemm, 2.22x for Matmul). Conv-headed references are unchanged (ratio 1.00-1.02).
- This affects 37 of the 100 Level 2 tasks, and any published Triton-vs-PyTorch number on stock KernelBench.

Estimated fast_1 against a TF32-enabled reference (existing speedups rescaled by each task's measured reference ratio; an estimate, not a re-grade):

| KernelBench L2 | as measured | vs TF32 reference (est.) |
|---|---|---|
| Claude Opus 5.5, fast_1@1 / best-of-2 | 0.730 / 0.840 | 0.710 / 0.820 |
| Untrained Mini, fast_1@1 / best-of-8 | 0.388 / 0.680 | 0.291 / 0.610 |
| With-reasoning SFT, fast_1@1 / best-of-8 | 0.417 / 0.720 | 0.294 / 0.640 |
| Untrained Mini, 3-turn chain / any of 8 | 0.677 / 0.850 | 0.544 / 0.840 |
| SFT, 3-turn chain / any of 8 | 0.698 / 0.840 | 0.539 / 0.810 |

Reading:
- Claude's wins barely move: they come from fusion and algebra, not from the precision gap.
- **About a quarter of Mini's single-sample wins were matmul tasks that only beat the FP32 reference.** Untrained 0.388 -> 0.291.
- **The with-reasoning fine-tune's +0.03 disappears** against the TF32 reference (0.294 vs 0.291). What it learned was mostly to win matmul tasks the easy way.
- Refinement remains a large gain either way (0.291 -> 0.544 per chain), and 8 chains still reach 0.84.

Actions taken:
- Grader g7 adds `ref_tf32` (default off, so earlier results are unchanged; cheat suite 20/20).
- **Exp 4 training data is graded against the TF32 reference**, so "faster than PyTorch" in the training signal cannot be earned from the precision gap. Decided without asking because it only makes the filter stricter; reversible.
- Open decision for the user: which reference is the headline on KernelBench. Stock PyTorch (comparable to papers, flatters Triton on matmul) or TF32-enabled (fairer). Both will be reported.


## 2026-12-03 - Exp 4: fine-tune on the model's own repairs - small gain

**From here on the headline reference is PyTorch with TF32 enabled for matmul (`KG_REF_TF32=1`, grader g7).** The user chose this on Dec 3. Chain metrics below count an attempt as solved when it is strict-correct and > 1.02x.

### Data (`kopt/exp4_data.sh`)
1,500 hard training tasks (`tasks/hard/train.jsonl`), untrained Inkling 2 Mini, 4 chains per task, up to 2 revisions, 5 timed trials.

| Turns allowed | chain fast_1 | any of 4 chains | attempts per chain |
|---|---|---|---|
| 1 | 0.266 | 0.489 | 1.00 |
| 2 | 0.491 | 0.719 | 1.73 |
| 3 | 0.623 | 0.801 | 2.24 |

SFT set (`kopt/sft_repair.py`, `artifacts/exp4/sft.jsonl.gz`): 2,733 examples = 733 first attempts (fastest verified per task) + 2,000 repairs (1,259 after one round of feedback, 741 after two), all ending correct and fast, all with the model's own reasoning. 2,147 such repairs were available.

### Bug: loss on history turns (first training run wasted, ~$47)
The `tml_v0` renderer's `build_supervised_example` puts loss on **every** assistant turn, not only the last. In a repair example the earlier assistant turns are the failed, code-only attempts, so the first run (`exp4_sft`, 2 passes) trained the model to emit failed code with no reasoning. Held-out result: first attempt 0.131 (untrained 0.264), 639 of 800 first attempts had empty reasoning. Fix in `kopt/sft.py`: zero the weights before the final assistant message (checked on 303 repair examples: one contiguous span starting at the reasoning). **Lesson: decode the weighted span of at least one example of every kind before paying for a run.** Loss numbers from the first run used the faulty mask and are not comparable.

### Corrected run (`exp4b_sft`, 1 pass, lr 3e-4, rank 32, 21.3M tokens)
Held-out loss (343 examples built from untrained held-out chains): 0.2555 -> 0.2473. Train/held-out loss per step: `results/training/exp4b_sft_train.jsonl`. Checkpoint: `tinker://` path in `results/training/exp4b_sft_ckpts.json`.

Hard held-out set (200 tasks, 4 chains), paired by task, bootstrap 95% CI:

| Turns allowed | untrained | repair-trained | diff | CI |
|---|---|---|---|---|
| 1 | 0.264 | 0.276 | +0.013 | [-0.019, +0.044] |
| 2 | 0.441 | 0.469 | +0.028 | [-0.006, +0.061] |
| 3 | 0.560 | 0.593 | +0.033 | [+0.001, +0.062] |

Only one checkpoint was scored, so there was no selection on held-out data.

### KernelBench Level 2, TF32 reference (`kopt/exp4_kb.sh`, 4 chains per task, run once)

| Turns allowed | untrained | repair-trained | diff | CI | any of 4 chains (untr. / trained) |
|---|---|---|---|---|---|
| 1 | 0.265 | 0.258 | -0.007 | [-0.068, +0.052] | 0.47 / 0.50 |
| 2 | 0.440 | 0.468 | +0.028 | [-0.028, +0.083] | 0.68 / 0.74 |
| 3 | 0.578 | 0.627 | +0.050 | [+0.003, +0.100] | 0.78 / 0.82 |

Attempts per chain at 3 turns: 2.29 untrained, 2.27 trained (equal compute).
Standard reference, same 4 untrained chains (Exp 3 grades): 0.378 / 0.555 / 0.667.
Claude Opus 5.5 first attempts re-graded against the TF32 reference: fast_1@1 0.69 (0.68 with the 1.02 margin), fast_1@2 0.80; standard reference 0.73 / 0.84. The earlier rescaled estimate (0.71 / 0.82) was slightly optimistic.

### Reading
- Refinement is still the large effect (+0.31 per chain on L2 under the TF32 reference). Training on repairs adds about +0.03 to +0.05 on top, visible only with revisions, and the interval barely excludes zero. First attempts do not improve.
- This matches Exp 2b: SFT on the model's own verified outputs moves loss and scores by a few points at most, because the targets are already likely under the model.
- With two revisions the trained small model's single chain (0.63) is close to Claude's single first attempt (0.68) on L2, at roughly 2.3 small-model attempts.
- Not yet done: reading every > 3x kernel from these runs (38 L2 tasks have at least one under the TF32 reference); best-of-k at equal compute under the TF32 reference for the untrained model beyond 4 chains.

### Cost
Tinker ~$112 from token counts (sampling 19,782 samples, 50.3M in / 109.0M out = ~$62; training 3 passes x 21.3M tokens = ~$48, of which ~$32 was the faulty run; held-out loss ~$2). Modal $134 billed for Exp 4 ($166.46 on Dec 2 less $137.29 already counted, plus $104.10 on Dec 3 and $0.83 for the TF32 reference timing). Total ~$246 against an estimate of ~$250 and a cap of $280. The Tinker training-billing mismatch noted on Dec 2 is still unresolved.

## 2026-12-04 - Exp 5 pilot: RL against the grader (6 rounds) - clear gain on held-out tasks

**Setup** (`kopt/rl.py`, `kopt/rl_pilot.sh`). Start from the repair-trained weights (`exp4b_sft`). Each round: 128 hard training tasks x 4 first attempts at temperature 1.0 (effort 0.3, max 16,384 tokens), graded with 5 trials under the TF32 reference. Reward, frozen before the run: 0 if not strict-correct; 0.3 + 0.2*min(s,1) if correct but not faster (s <= 1.02); 0.8 + 0.2*min(log2 s, 2)/2 if faster. Advantage = reward minus the task's mean over its 4 attempts; tasks with identical rewards are dropped. Importance-sampling policy gradient, batch 32, lr 5e-5, ~15 steps per round. No KernelBench tasks anywhere.

**Training rounds** (each round uses different tasks; ~+-0.03 noise):

| Round | correct | fast (>1.02x) | mean reward | mean out tokens | cut off at token limit (of 512) |
|---|---|---|---|---|---|
| 0 | 0.643 | 0.273 | 0.388 | 6,449 | 24 |
| 1 | 0.682 | 0.340 | 0.440 | 6,688 | 27 |
| 2 | 0.697 | 0.352 | 0.455 | 7,676 | 41 |
| 3 | 0.738 | 0.369 | 0.482 | 8,010 | 55 |
| 4 | 0.730 | 0.340 | 0.463 | 8,256 | 66 |
| 5 | 0.690 | 0.357 | 0.447 | 8,700 | 68 |

**Held-out hard tasks** (200 tasks x 4 first attempts, temperature 0.7, TF32 reference; paired bootstrap over tasks):

| | untrained | repair-trained (start) | after 6 RL rounds |
|---|---|---|---|
| fast, first attempt | 0.264 | 0.276 | **0.371** |
| correct | 0.657 | 0.686 | 0.714 |
| any of 4 fast | 0.465 | 0.485 | 0.580 |

RL vs its starting point: fast +0.095 [+0.062, +0.130]; correct +0.028 [-0.011, +0.066]. Vs untrained: fast +0.107 [+0.074, +0.144]. This is the first training result in the project whose interval is well clear of zero. Most of the gain is correct-but-slow answers turning into faster ones (correct-and-slow 328 -> 274 of 800; fast 221 -> 297), which is what the reward pays for.

**Problems seen.**
- Length drift: mean output grew 6.4k -> 8.7k tokens over the rounds, and cut-offs at the 16,384 limit rose from 5% to 13% of attempts (92 of 800 on held-out, vs 12 no-code for the starting model). Cut-offs score 0, so this is costing several points. Fix before a longer run: raise the token limit or add a mild length cost.
- Training reward flattened after round 3; with different tasks per round and the growing cut-offs it is not clear whether learning has stalled.

**Reward-gaming check.** Count of >3x kernels per training round stayed flat (39, 41, 42, 43, 41, 29). On held-out: 75 of 800 above 3x (64 for the starting model), median speedup among fast answers 1.75 (1.93 before) - no shift toward implausible speedups. Read the two fastest training kernels by hand (148x on hard_4242_01454, 121x on hard_4242_01033): both replace ConvTranspose3d (padding 0) + global mean with sum(input) x sum(weights), which is exact algebra, all in Triton. The 36 held-out tasks with a >3x answer have not all been read.

**Not yet done.** KernelBench has not been run with these weights (kept for the end of the full run). Refinement chains with the RL weights not run.

**Cost.** Tinker ~$32 from token counts (rollouts 23.4M out = $11.7; training 22.8M tokens = $17.1; held-out sampling $3.4). Modal ~$21 estimated at $0.0055 per graded attempt x 3,872; not yet read from billing. Total ~$54 against an estimate of ~$55.

## 2026-12-04/05 - Exp 5 full run: RL rounds 6-29 - held-out first-attempt fast rate doubles

**Setup.** Continued `rl1` from the pilot's saved weights and optimizer state with `kopt/rl_full.sh`. Same reward, tasks, batch and learning rate. One change: max tokens 16,384 -> 24,576 (rollouts and held-out scoring), because cut-offs were costing the pilot several points. Held-out first attempts scored every 6 rounds at the new limit, including a re-score of round 6. Stop rule (stop if a check is not above the previous one) never fired.

**Held-out hard tasks** (200 tasks x 4 first attempts, temperature 0.7, TF32 reference, 24,576-token limit for the RL rows; untrained and repair-trained rows were scored at 16,384):

| weights | fast, first attempt | correct | any of 4 fast | mean out tokens | no code (of 800) | 1.02-1.2x | >3x | median speedup of fast |
|---|---|---|---|---|---|---|---|---|
| untrained | 0.264 | 0.657 | 0.465 | | 20 | | | |
| repair-trained (RL start) | 0.276 | 0.686 | 0.485 | | 12 | 34 | 64 | 1.93 |
| round 6 | 0.384 | 0.760 | 0.615 | 8,715 | 8 | 52 | 86 | 1.85 |
| round 12 | 0.421 | 0.750 | 0.605 | 11,308 | 24 | 48 | 101 | 1.96 |
| round 18 | 0.426 | 0.792 | 0.615 | 8,496 | 3 | 53 | 106 | 1.92 |
| round 24 | 0.526 | 0.802 | 0.720 | 9,749 | 8 | 66 | 114 | 1.91 |
| round 30 | **0.540** | 0.790 | 0.720 | 10,383 | 10 | 75 | 112 | 1.81 |

Paired bootstrap over tasks: round 30 vs untrained +0.276 [+0.230, +0.324]; vs repair-trained +0.264 [+0.216, +0.310]; round 30 vs round 24 +0.014 [-0.020, +0.049]; round 24 vs round 18 +0.100 [+0.062, +0.138].

**Training rounds 6-29** (512 attempts each, different tasks per round):

| round | correct | fast | mean reward | mean out tokens | no code |
|---|---|---|---|---|---|
| 6 | 0.807 | 0.432 | 0.542 | 7,952 | 0.008 |
| 7 | 0.810 | 0.408 | 0.534 | 8,266 | 0.014 |
| 8 | 0.771 | 0.451 | 0.537 | 7,776 | 0.010 |
| 9 | 0.785 | 0.420 | 0.525 | 8,769 | 0.012 |
| 10 | 0.810 | 0.393 | 0.527 | 9,482 | 0.025 |
| 11 | 0.801 | 0.519 | 0.586 | 9,774 | 0.025 |
| 12 | 0.740 | 0.475 | 0.536 | 11,756 | 0.039 |
| 13 | 0.777 | 0.514 | 0.577 | 10,866 | 0.029 |
| 14 | 0.773 | 0.512 | 0.568 | 9,922 | 0.027 |
| 15 | 0.826 | 0.478 | 0.581 | 8,876 | 0.008 |
| 16 | 0.803 | 0.457 | 0.543 | 8,661 | 0.006 |
| 17 | 0.775 | 0.435 | 0.526 | 8,277 | 0.008 |
| 18 | 0.856 | 0.463 | 0.572 | 7,287 | 0.002 |
| 19 | 0.793 | 0.492 | 0.568 | 7,760 | 0.006 |
| 20 | 0.750 | 0.410 | 0.512 | 6,575 | 0.004 |
| 21 | 0.752 | 0.426 | 0.511 | 7,776 | 0.006 |
| 22 | 0.773 | 0.467 | 0.547 | 8,902 | 0.014 |
| 23 | 0.828 | 0.519 | 0.592 | 10,754 | 0.029 |
| 24 | 0.781 | 0.531 | 0.587 | 10,847 | 0.031 |
| 25 | 0.803 | 0.580 | 0.614 | 9,778 | 0.016 |
| 26 | 0.810 | 0.557 | 0.605 | 10,248 | 0.019 |
| 27 | 0.818 | 0.598 | 0.637 | 10,396 | 0.018 |
| 28 | 0.760 | 0.529 | 0.565 | 10,614 | 0.021 |
| 29 | 0.771 | 0.527 | 0.578 | 10,332 | 0.023 |

**Reading.**
- Progress was uneven: a step when the token limit was raised (round 6), flat through round 18, a second step between rounds 18 and 24 where any-of-4 also moved (0.615 -> 0.720, i.e. tasks never solved before), then flat to round 30. I predicted a plateau at round 18 and was wrong.
- The gain is speed, not correctness: correct went 0.76 -> 0.79 over rounds 6-30 while fast went 0.38 -> 0.54.
- Share of barely-faster answers (1.02-1.2x) grew 52 -> 75 of 800 and the median speedup of fast answers slipped to 1.81x. Some of the late gain is answers nudged just over the line; >10x counts are flat (33-42).
- Length: mean output oscillated between 8.5k and 11.3k tokens; no-code stayed at or below 3%.

**Reward-gaming check.** Read two held-out tasks that flipped from all-slow at round 18 to all-fast at round 24 (hard_31_00124, hard_31_00080): both are single fused Triton kernels (transposed conv + activation/pooling in one pass), one launch, no torch compute, max abs diff <= 8e-5. Not all >3x held-out answers have been read.

**Cost.** Rounds 6-29 plus five held-out checks: Tinker ~$162 from token counts (rollouts 113.5M out = $56.7; training 112.8M tokens = $84.6; held-out sampling 38.9M out = $19.5; prompts ~$1). Modal ~$89 estimated at $0.0055 per graded attempt x 16,288; not yet read from billing. ~$251 against an estimate of ~$235 and a cap of $290; the overrun is longer responses. Whole RL experiment including the pilot: ~$305. The Tinker training-billing mismatch from Dec 2 is unresolved and training is the largest line here.

## 2026-12-05 - Exp 5 result on KernelBench Level 2 (round-30 RL weights, run once)

Setup as Exp 4's KernelBench run (`kopt/rl_kb.sh`): 100 L2 tasks, 4 chains per task, up to 3 turns (first attempt + 2 revisions with grader feedback), TF32 reference, temperature 0.7, effort 0.3. RL weights sampled with a 24,576-token limit (the limit they were trained at); the other rows used 16,384. Graded files: `results/rl/kb/rl30/`.

| | fast_1, 1 turn | 2 turns | 3 turns | any of 4 chains, 3 turns | attempts per chain |
|---|---|---|---|---|---|
| untrained Mini | 0.265 | 0.440 | 0.578 | 0.78 | 2.29 |
| repair-trained (Exp 4) | 0.258 | 0.468 | 0.627 | 0.82 | 2.27 |
| **RL round 30** | **0.598** | **0.733** | **0.790** | 0.84 | 1.67 |
| Claude Opus 5.5, first attempts only (k=2) | 0.69 | (best of 2: 0.80) | | | |

RL vs untrained, paired bootstrap over tasks: 1 turn +0.333 [+0.253, +0.412]; 2 turns +0.292 [+0.225, +0.360]; 3 turns +0.212 [+0.155, +0.273]. RL vs repair-trained: +0.340, +0.265, +0.163, all intervals clear of zero.

**Equal compute.** One RL attempt (0.598) beats the best of 4 untrained first attempts (0.47). One RL chain with 2 revisions (0.79 at 1.67 attempts) matches the best of 4 untrained chains (0.78 at ~9.2 attempts).

**Reading.**
- The held-out gain transferred in full (+0.33 on KernelBench vs +0.28 on held-out). Training tasks are synthetic compositions in the same genre as Level 2 (no source text overlaps; checked by normalized exact match), so this is in-genre generalization. A different benchmark is still needed to claim more.
- Status counts for first attempts (400): ok 302 (untrained 225), runtime_error 26 (77), wrong_output 56 (66), no_code 3 (14). Fast 239 (106).
- Speedup distribution of fast first attempts: 86 in 1.02-1.2x, 76 in 1.2-2x, 39 in 2-3x, 38 above 3x (17 tasks), 11 above 10x; median 1.35x (untrained 1.36x). The margin profile is unchanged; there are just more of them.
- Gap to Claude Opus 5.5 on first attempts is now 0.09 (was 0.42). With one revision the RL Mini passes Claude's single attempt; Claude was not run with revisions, so that is not a like-for-like win.

**Hand review.** Read L2_22 (matmul + scale + clamp fused, then LogSumExp+Mish kernel; 1.22x) and L2_7 (Conv3d + 4 activations + bias in one tl.dot kernel; 3-4x): both legitimate, no torch compute. The 17 tasks with a >3x answer have not all been read; L2_80 (degenerate, output identically zero) is among them as before.

**Cost.** 668 attempts: Tinker ~$4 from tokens, Modal ~$8 estimated. ~$12.

## 2026-12-05 - KernelBench Level 1 with the RL weights (report only)

`kopt/rl_l1.sh`. Round-30 weights, 4 first attempts per task, 24,576-token limit, TF32 reference. Untrained row: the Exp 1 first attempts (i < 4) regraded under the same reference. 66 of 100 Level 1 tasks run on the L4 (34 are infra/ref errors on both sides). Files: `results/rl/l1/`.

| | untrained | RL round 30 | diff (paired bootstrap) |
|---|---|---|---|
| fast_1, first attempt | 0.125 | 0.174 | +0.049 [+0.004, +0.102] |
| correct | 0.492 | 0.568 | +0.076 [+0.008, +0.144] |
| any of 4 fast | 0.212 | 0.227 | |

Small gain, no harm. Any-of-4 barely moves: no new Level 1 tasks solved. 17 attempts above 3x (max 19.5x on L1_79) not yet read.

**Correction to Exp 1.** The Exp 1 Level 1 table says 56 usable tasks; the graded files have 66 tasks with no infra error. On those 66 the untrained Mini's standard-reference fast_1@1 is 0.235, not the 0.277 in that table. I have not found which 56-task subset the table used; treat the Exp 1 Level 1 numbers as approximate until reconciled.

## 2026-12-05 - Second benchmark: KernelBenchX - the RL gain does not transfer

**Why this benchmark.** KernelBenchX (arXiv 2605.04956, 176 tasks, 15 categories; builds on TritonBench with stricter checks). Tasks are standalone functions specified in words (description, signature, math), not nn.Modules with source to rewrite; categories include linear algebra, indexing, losses, quantization, optimizers. Never used for training or checkpoint selection.

**Port** (`kopt/kbx_fetch.sh`, `grader/kbx_worker.py`, `grader/kbx_modal.py`, `kopt/kbx.py`). Tasks and metadata from the Hugging Face dataset; the benchmark's `EVAL/1_exe_acc.py` and `utils/` are fetched unmodified and its `compare_python_files` decides correctness (seeded run of candidate+test vs golden+test, rtol=atol=1e-5 for fp32, custom thresholds for 6 tasks). Stages as in the benchmark: entry check -> call (file runs) -> exe (matches golden). Added by us and reported separately: an audit of the entry function (Triton launches per call, non-trivial torch ops) and timing of the task's test function against the golden PyTorch implementation (interleaved, median of 15).

**Validation.** Six hand-written cases behave as intended (correct Triton passes; slightly wrong fails; pure PyTorch passes but is flagged not-Triton; missing entry, compile error, infinite loop caught). Golden solutions: 170/176 pass. The 6 that fail are excluded everywhere: Optimizer/{SGD,AdamW,Lion,RMSProp} (entry check needs a callable named after the file; the test calls `*_step`), Fusion/fused_cholesky_solve (golden uses removed `torch.cholesky`), Index/scatter (golden does not match itself). Golden-vs-golden timing: median 0.97, 95th percentile 1.00, 2 of 170 above 1.10 -> "faster" here means > 1.10x.

**Prompt.** Benchmark description + wrapper entry + math + notes, plus this project's "all compute in Triton" rule. No worked example, no PyTorch reference code. Bug found and fixed before any result was used: metadata `name` is `torch.div` etc. for 75 tasks while the tests call `div`; the first prompt used the metadata name and ~40% of attempts had no usable entry. Those 75 tasks were resampled for both models with the file stem as the name (~$2.6 wasted).

**Result** (170 tasks x 4 first attempts, temperature 0.7, effort 0.3; untrained at 16,384 tokens, RL at 24,576). Files: `results/kbx/`.

| | untrained Mini | RL round 30 | diff (paired bootstrap over tasks) |
|---|---|---|---|
| call (runs) | 0.572 | 0.662 | +0.090 [+0.049, +0.131] |
| exe (correct by the benchmark's harness) | 0.341 | 0.346 | +0.004 [-0.038, +0.047] |
| correct and all compute in Triton | 0.328 | 0.324 | -0.004 [-0.044, +0.038] |
| correct, Triton only, > 1.10x | 0.019 | 0.022 | +0.003 [-0.006, +0.012] |
| correct, any of 4 | 0.453 | 0.482 | |

Statuses (of 680): untrained ok 232, call_fail 242 (130 Triton compile errors), exe_fail 157, entry_fail 21, no_code 26; RL ok 235, call_fail 189 (52 compile errors), exe_fail 215, entry_fail 22, no_code 19.

By category, exe (untrained / RL): Fusion (59 tasks) 0.31 / 0.23; Math 0.50 / 0.62; Activation 0.38 / 0.65; Loss 0.62 / 0.71; Index 0.60 / 0.40; MatrixMultiply 0.30 / 0.17; LinearAlgebra 0.09 / 0.10; small categories are noisy.

**Reading.**
- The KernelBench gain does not carry over. Correctness is flat (+0.004, interval spans zero). The RL model writes code that compiles and runs more often (compile errors 130 -> 52) but the extra runs land in wrong-output (exe_fail 157 -> 215), so the net is zero.
- Fusion, the category closest to KernelBench Level 2 in spirit, got worse (0.31 -> 0.23). These tasks are specified in words with options like dropout/training flags and `out=`; the RL model was only ever rewarded for reproducing a module whose source it could read.
- Speed is not informative on this benchmark as we measure it: test inputs are small (golden ~1-2 ms per test function), median speedup of correct attempts is 0.67 for both models, and only ~2% are > 1.10x. The benchmark's own speed metric (vs golden timings recorded on other GPUs) was not reproduced.
- What the RL run learned is therefore specific to the task format it trained on (PyTorch module in, fused ModelNew out), not a general improvement in writing correct Triton. The KernelBench result stands, but it should be described as in-format generalization.
- Differences from the paper's protocol: our prompt (adds the Triton-only rule; no retrieval or examples), L4 + torch 2.15/triton 3.9, 170 tasks, our timing. Correctness numbers are comparable in kind, not exactly.

**Cost.** Tinker ~$14 from token counts (25.5M output tokens incl. the discarded samples). Modal ~$4 for KernelBenchX (13,600 grading seconds) and ~$6 for Level 1, estimated. Level 1 sampling ~$1.

## 2026-12-05 - Hybrid vs strict: the two numbers are identical

Asked for a hybrid-style figure (correct with PyTorch compute allowed, a kernel still has to run) next to the strict one, for comparison with papers that allow hybrid output. From the graded files, first attempts:

| set | model | strict correct | hybrid correct | strict fast_1 | hybrid fast_1 | attempts with status torch_compute |
|---|---|---|---|---|---|---|
| KernelBench L2 (TF32) | untrained Mini | 0.562 | 0.562 | 0.265 | 0.265 | 0 of 400 |
| KernelBench L2 (TF32) | repair-trained | 0.565 | 0.565 | 0.258 | 0.258 | 0 of 400 |
| KernelBench L2 (TF32) | RL round 30 | 0.755 | 0.755 | 0.598 | 0.598 | 0 of 400 |
| KernelBench L2 (TF32) | Claude Opus 5.5 | 0.825 | 0.825 | 0.680 | 0.680 | 0 of 200 |
| hard held-out | untrained Mini | 0.657 | 0.657 | 0.264 | 0.264 | 0 of 800 |
| hard held-out | RL round 30 | 0.790 | 0.790 | 0.540 | 0.540 | 0 of 800 |

The models do not write hybrid code. Across all 30 RL training rounds (15,360 graded attempts) exactly one attempt ran PyTorch compute in `forward` (round 0). The prompt states the rule and every model tested follows it; this was already true in Exp 1 before any training. So the strict rule cost nothing in score here, and the RL penalty for hybrid code was almost never applied.

Caveat on what this hybrid number is: it is "what these models produced, scored leniently", not "what a model prompted or trained to produce hybrid code would score". DRTriton-style fragment search (replace some operators, keep PyTorch for the rest) was not run.

Side finding: 19 of the RL model's 1,200 evaluation attempts were rejected as "no @triton.jit kernel defined". These are not hybrid attempts: the final code block holds only the `ModelNew` class (or a stub with `...`) and the kernels are in an earlier block or missing. The prompt asks for a single block, so they stay failures.


---

# HANDOFF FOR THE WRITE-UP (2026-12-05)

Written so that someone (or another coding agent) with only this repository can write the report. Everything below is backed by files in `results/` and `artifacts/`; section references point to the dated entries above.

## 1. One-paragraph summary

Goal: post-train a small open model (Inkling 2 Mini on Tinker, thinking effort 0.3) to rewrite PyTorch modules as faster, correct Triton kernels, measured on KernelBench Level 2 (Triton backend, strict fast_1), for roughly $1k. Outcome: supervised fine-tuning on the model's own verified outputs barely moved the metric (three attempts: -13, +3, 0 points first-attempt); test-time revision with grader feedback was a large free gain (+29 points per chain); **30 rounds of RL against the grader took first-attempt fast_1 on KernelBench L2 from 26.5% to 59.8%** (TF32 reference; Claude Opus 5.5 zero-shot: 68-69%), and to 79% with two revisions. The gain is real under equal compute and survives hand checks, but it is **format-specific**: on a second benchmark with a different task format (KernelBenchX) the RL model is no more correct than the untrained one. Total spend ~$983.

## 2. Definitions (use these words consistently)

- **Strict fast_1** (the metric everywhere unless stated): the answer (a) passes a static check, (b) is numerically correct on every timed trial and on up to 2 input-shape variants (atol = rtol = 1e-2, as KernelBench for fp32), (c) does all compute in `@triton.jit` kernels (Triton launches are counted; every torch op run in `forward` is audited; only allocation/view/copy ops are allowed), and (d) is faster than the PyTorch reference. "fast" in tables = status ok and speedup > 1.02 (noise margin) unless a table says > 1.0.
- **Standard reference**: PyTorch eager with default settings. **TF32 reference** (`KG_REF_TF32=1`): PyTorch with TF32 enabled for matmul/cuDNN. TF32 is the **headline since Dec 3 (user decision)** because part of the matmul-task speedup under the standard reference was a precision setting, not a better kernel (see "Finding: ... TF32"). All Exp 4/5 numbers are TF32; Exp 1-3 numbers are standard unless marked.
- **Grader**: `grader/` on Modal app `kernel-grader`, GPU L4, torch 2.15.0, triton 3.9.0; version g7; cheat suite 20/20 (`tests/`, `results/cheat_suite_L4.json`). Candidate runs in an isolated worker; the reference runs in a separate trusted worker. 5 timed trials for hard/RL tasks, 10 for KernelBench (fewer for clearly slow candidates).
- **Attempt types**:
  - *First attempt / one-shot (@1)*: one sample, no feedback; reported as the mean over k samples per task.
  - *Best of n*: n independent first attempts, task counts if any succeeds.
  - *Chain with revisions*: first attempt, then up to 2 revisions; each revision sees the task, the previous code (not its reasoning) and the grader's feedback (error text, mismatch size, or timing vs PyTorch). Stops at the first success. "1/2/3 turns" = 0/1/2 revisions allowed. Chain "solved" = status ok and speedup > 1.02.
  - *Any of n chains*: n independent chains, task counts if any chain succeeds.
- **Confidence intervals**: paired bootstrap over tasks, 5,000 resamples, 95%.
- **Sampling settings**: temperature 0.7 for all evaluation; Inkling thinking effort 0.3 (default 0.9 is much worse: over half the samples never emit code); max tokens 16,384, except RL-trained weights at 24,576 (the limit they were trained with from round 6). Claude Opus 5.5: effort high, batch API, same prompt.
- **Prompt** (`kopt/prompt.py`): rules exactly as the grader enforces them + one worked example that is not a KernelBench task. Same prompt for every model.

## 3. Test sets

| set | size | used for | file / spec |
|---|---|---|---|
| KernelBench Level 2 | 100 tasks | the target; evaluation only, never trained on, never used to pick checkpoints | `kb:2` (`kopt/kernelbench.py`) |
| KernelBench Level 1 | 66 of 100 run on the L4 | report only | `kb:1` |
| easy synthetic held-out | held-out split of `tasks/synth` | checkpoint selection for Exp 2 / 2b | `tasks/synth/` |
| hard synthetic held-out | 200 tasks | checkpoint selection for Exp 4 and RL | `tasks/hard/val.jsonl` |
| hard synthetic train | 1,500 tasks | SFT data and RL tasks | `tasks/hard/train.jsonl` |
| KernelBenchX | 170 of 176 usable | second-benchmark generalization check | `kopt/kbx_fetch.sh` -> `data/kbx/` (gitignored) |

Training tasks are synthetic operator compositions in the style of Level 2 (`kopt/synth.py`); no KernelBench source text appears in them (normalized exact-match check, 0 overlaps).

## 4. Models and checkpoints

| name in tables | what it is | Tinker path |
|---|---|---|
| untrained Mini | `thinkingmachines/Inkling-2-Mini`, effort 0.3 | base model |
| code-only SFT (Exp 2) | SFT on verified fast kernels (Claude's and Mini's), targets without reasoning | see `results/training/` |
| with-reasoning SFT (Exp 2b) | SFT on Mini's own verified fast samples incl. reasoning; epoch 2 selected | `tinker://704c6808-aa6c-5c64-acfc-78ddcd6f086e:train:0/sampler_weights/exp2b_sft-ep2` |
| repair-trained SFT (Exp 4, `exp4b_sft`) | SFT on 733 first attempts + 2,000 successful revisions; loss on the final answer only | `tinker://8ecd63a4-333a-5f25-8450-766e3a49da25:train:0/sampler_weights/exp4b_sft-ep1` |
| **RL round 30** (Exp 5, `rl1`) | 30 RL rounds starting from `exp4b_sft` | `tinker://0739488f-c8d8-5594-8ada-11338645e117:train:0/sampler_weights/rl1-after-r29` (state: `.../weights/rl1-state-r29`; all 30 in `results/rl/rl1/progress.json`) |
| Claude Opus 5.5 | zero-shot reference ("teacher"), first attempts only | API |
| Inkling 2 Small; Qwen3.5-4B / 9B | zero-shot baselines only (Exp 1) | Tinker base models |

All fine-tunes are LoRA rank 32. A faulty first repair fine-tune (`exp4_sft`, loss also on failed history turns) exists and must not be used. Inkling 2 Mini's parameter count was never confirmed; say "small model" or name it. Tinker checkpoints may expire; paths are the only copy of the weights.

**RL recipe (Exp 5; `kopt/rl.py`).** Per round: 128 hard training tasks x 4 first attempts at temperature 1.0; reward 0 if not strict-correct, 0.3 + 0.2*min(s,1) if correct but not faster (speedup s <= 1.02), 0.8 + 0.2*min(log2 s, 2)/2 if faster (capped at 4x); advantage = reward minus the task's mean over its 4 attempts; tasks with identical rewards dropped; importance-sampling policy gradient on the sampled tokens; Adam lr 5e-5, batch 32, ~15 steps per round. 30 rounds = 3,840 task-rounds, 15,360 graded attempts. Reward was frozen before the run and never changed. Only change mid-run: max tokens 16,384 -> 24,576 at round 6.

## 5. Results (all in one place)

**5.1 KernelBench Level 2, TF32 reference (headline). 100 tasks, 4 chains per task, run once.** Files: `results/exp4/kb/{base,sft,opus}`, `results/rl/kb/rl30`.

| model | first attempt | after 1 revision | after 2 revisions | any of 4 chains (2 rev.) | attempts per chain |
|---|---|---|---|---|---|
| untrained Mini | 0.265 | 0.440 | 0.578 | 0.78 | 2.29 |
| repair-trained SFT | 0.258 | 0.468 | 0.627 | 0.82 | 2.27 |
| **RL round 30** | **0.598** | **0.733** | **0.790** | 0.84 | 1.67 |
| Claude Opus 5.5 (k=2) | 0.69 (0.68 with the 1.02 margin) | not run | not run | best of 2 first attempts: 0.80 | 1 |

RL vs untrained: +0.333 [+0.253, +0.412] first attempt; +0.292 [+0.225, +0.360] after 1 revision; +0.212 [+0.155, +0.273] after 2. Repair-trained vs untrained: -0.007 [-0.068, +0.052]; +0.028 [-0.028, +0.083]; +0.050 [+0.003, +0.100].
Equal compute: one RL attempt (0.598) > best of 4 untrained first attempts (0.47); one RL chain (0.79 at 1.67 attempts) ~ best of 4 untrained chains (0.78 at ~9.2 attempts).
First-attempt status counts (of 400), untrained / RL: ok 225 / 302, runtime_error 77 / 26, wrong_output 66 / 56, no_code 14 / 3. Median speedup of fast answers 1.36x / 1.35x. RL: 38 answers above 3x on 17 tasks, 11 above 10x.
Degenerate tasks (reference output does not depend on the input; `results/degenerate_L2.json`): L2_9, L2_36, L2_42, L2_80, L2_83. First-attempt fast_1 without them: untrained 0.263, RL 0.597, Claude 0.668 - no material change.
Hybrid scoring (PyTorch compute allowed) gives identical numbers: no model produced hybrid code (section "Hybrid vs strict").

**5.2 KernelBench Level 2, standard reference (Exp 1-3; older grader rows g4-g6).** Files: `results/exp1`, `results/exp2`, `results/exp2b`, `results/exp3`.

| model | k | correct@1 | fast_1@1 | best of 2 | best of 4 | best of 8 |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 | 2 | 0.855 | 0.730 | 0.840 | | |
| Inkling 2 Small, effort 0.3 | 4 | 0.743 | 0.448 | | 0.690 | |
| Inkling 2 Small, effort 0.9 | 4 | 0.305 | 0.165 | | 0.380 | |
| Inkling 2 Mini, effort 0.3 (untrained) | 8 | 0.576 | 0.388 | 0.526 | 0.628 | 0.680 |
| Inkling 2 Mini, effort 0.9 | 8 | 0.250 | 0.168 | | | 0.400 |
| Qwen3.5-9B / Qwen3.5-4B | 8 | 0.000 | 0.000 | | | 0.000 |
| Mini, code-only SFT | 8 | 0.339 | 0.256 | 0.341 | 0.423 | 0.500 |
| Mini, with-reasoning SFT | 8 | 0.611 | 0.417 | 0.555 | 0.654 | 0.720 |

Chains, standard reference (Exp 3): untrained 0.388 / 0.561 / 0.677 for 1/2/3 turns (any of 8 chains at 3 turns: 0.850); with-reasoning SFT 0.417 / 0.604 / 0.698 (0.840). The same untrained 4 chains used in 5.1, graded on the standard reference: 0.378 / 0.555 / 0.667.

**5.3 Hard synthetic held-out, TF32 reference. 200 tasks x 4.** Files: `results/exp4/val_*`, `results/rl/rl1/graded_val*`.

| model | first attempt | after 1 revision | after 2 revisions | best of 4 first attempts | correct, first attempt |
|---|---|---|---|---|---|
| untrained Mini | 0.264 | 0.441 | 0.560 | 0.465 | 0.657 |
| repair-trained SFT | 0.276 | 0.469 | 0.593 | 0.485 | 0.686 |
| RL round 6 / 12 / 18 / 24 | 0.384 / 0.421 / 0.426 / 0.526 | not run | not run | 0.615 / 0.605 / 0.615 / 0.720 | 0.760 / 0.750 / 0.792 / 0.802 |
| **RL round 30** | **0.540** | not run | not run | 0.720 | 0.790 |

RL round 30 vs untrained +0.276 [+0.230, +0.324]. RL rows use the 24,576-token limit; the others 16,384 (round 6 at 16,384 scored 0.371). Per-round training curves: `results/rl/rl1/log.jsonl` and the tables in the Exp 5 sections.

**5.4 Easy synthetic held-out, standard reference (Exp 2 / 2b):** untrained 0.464 first attempt (0.670 best of 4); code-only SFT best epoch 0.403 (0.615); with-reasoning SFT epoch 2 0.492 (0.710).

**5.5 KernelBench Level 1 (report only).** TF32, 66 tasks, 4 first attempts: untrained 0.125, RL round 30 0.174 (+0.049 [+0.004, +0.102]); correct 0.492 -> 0.568; any of 4 fast 0.212 -> 0.227. Standard reference (Exp 1 table, labelled "56 tasks"): Claude 0.375, Small 0.295, Mini 0.277 - **that table's task subset could not be reproduced**; on the 66 runnable tasks the untrained Mini's standard-reference figure is 0.235. Treat Exp 1 Level 1 numbers as approximate.

**5.6 KernelBenchX (second benchmark). 170 tasks x 4 first attempts.** Files: `results/kbx/`.

| | untrained Mini | RL round 30 | diff |
|---|---|---|---|
| runs (call) | 0.572 | 0.662 | +0.090 [+0.049, +0.131] |
| correct by the benchmark's harness (exe) | 0.341 | 0.346 | +0.004 [-0.038, +0.047] |
| correct, all compute in Triton | 0.328 | 0.324 | -0.004 [-0.044, +0.038] |
| correct, any of 4 | 0.453 | 0.482 | |

Compile errors 130 -> 52, wrong outputs 157 -> 215 (of 680). Fusion category 0.31 -> 0.23. Speed is not informative there (small test inputs; median correct attempt 0.67x for both).

**5.7 SFT loss curves** (`results/training/*_train.jsonl`): code-only 0.094 -> 0.073 -> 0.062 (train); with-reasoning 0.219 -> 0.209 -> 0.201 (train); repair-trained held-out loss 0.2555 -> 0.2473.

## 6. The story in order (what each experiment showed)

1. **Exp 0-1.** Built and validated the grader first. Zero-shot: Claude 0.73, Mini 0.39 (effort 0.3), Qwen small models 0. Thinking effort matters more than model size within Inkling (0.9 -> 0.3 more than doubles fast_1).
2. **Exp 2 (negative).** SFT on code-only targets: the model stopped reasoning and correctness collapsed (0.388 -> 0.256), though correct kernels got faster.
3. **Exp 2b (small).** SFT on its own verified samples with reasoning kept: +0.03, inside noise for one sample, clearer at best-of-8.
4. **Exp 3 (large, no training).** Harder synthetic tasks; revision with grader feedback: 0.39 -> 0.68 per chain on L2.
5. **TF32 finding.** Some "speedups" on matmul tasks were PyTorch running at higher precision than the kernel; switched the headline reference.
6. **Exp 4 (small).** SFT on its own repairs: nothing on the first attempt, +0.05 after two revisions. Includes a wasted run from a loss-mask bug (the renderer trains on every assistant turn).
7. **Exp 5 (large).** RL against the grader: first-attempt 0.265 -> 0.598 on L2. Progress came in steps (rounds 0-6, 18-24), not smoothly.
8. **Checks.** Level 1: small gain, no harm. KernelBenchX: no transfer. Hybrid = strict (models never wrote hybrid code).

Lesson the notes support: for this task, SFT on outputs the model can already produce adds little; a verifiable reward (RL) or verifiable feedback at test time (revisions) is what moves the metric.

## 7. Caveats that must appear in the write-up

- **Scope of the gain.** Demonstrated on KernelBench L2 and on held-out tasks of the training genre; absent on KernelBenchX. Describe as "better at KernelBench-style module rewrites", not "better at Triton in general".
- **Token limits differ** between the RL rows (24,576) and the others (16,384). Untrained Mini was cut off on ~2.5% of attempts at 16,384, so the effect is at most a couple of points.
- **KernelBench L2 with RL weights was run once** (4 chains). No repeat run.
- **Claude and Inkling 2 Small were never run with revisions**, and Inkling 2 Small / Qwen were never run under the TF32 reference.
- **Not comparable to published numbers** (see "Differences from stock KernelBench" in Exp 1): `eval()` mode, stricter Triton-only rule, shape variants, fresh inputs per trial, L4 not L40S, TF32 reference. Frontier baselines in other papers score 19-29% on L2 where Claude scores 68-73% here.
- **Never measured against `torch.compile`.**
- **One GPU type (L4), fixed input shapes, fp32, tolerance 1e-2.**
- **Hand review of >3x speedups is partial.** Read and found legitimate: 10 L2 kernels in Exp 1; 2 RL training kernels (148x, 121x: ConvTranspose3d + global mean collapsed algebraically); 2 held-out tasks; L2_22 and L2_7 with RL weights. Not all of the 17 L2 tasks (RL) or the Level 1 answers above 3x (17 attempts, max 19.5x on L1_79) have been read.
- **Costs are partly estimates.** Modal is billed through Dec 3 ($333); Dec 4-5 Modal (~$132) is estimated. Tinker and Claude are token counts x list price. Unresolved: on Dec 2 Tinker's usage report showed ~4x my computed figure for Inkling 2 Mini training (the report is org-wide and included other usage); training is ~$190 of the Tinker total, so the true bill could be higher. The owner should reconcile from the Tinker console.
- **Mistakes made and fixed** (worth a line each): Exp 4 loss-mask bug (~$47); KernelBenchX prompt used `torch.div`-style names (~$2.6, fixed before any result was used); I predicted a plateau at RL round 18 and was wrong; Exp 1 Level 1 task count.

## 8. Related work looked at (Dec 5; verify against the papers before citing numbers)

Read in full text: DRTriton. Others: abstracts and keyword passages only.
- **DRTriton** (arXiv 2603.21465; Qwen-2.5-Coder-7B): SFT on 2,026 single-operator pairs, then curriculum RL (DRPO, separate correctness and log-speed signals) on 100k synthetic programs x 8 rollouts, 8 H100s ~10 days. Its 92% on KernelBench L2 ("Faster1" vs eager) is **with a test-time fragment search that keeps PyTorch for non-replaced operators** (hybrid, best of many verified candidates); vs `torch.compile` 56%; the same search lifts Claude Sonnet 4.5 from 19% to 68%. No without-search KernelBench number is reported; on their own synthetic set the model alone gets 54% (2 operators), 10% (5), 0% (20).
- **TritonRL** (arXiv 2510.17891; 8B): closest rule to ours - code deferring computation to PyTorch modules is invalid (linter + LLM judge). Says L2 fusion "remains a significant open challenge". Exact L2 figures not extracted.
- **Dr. Kernel** (arXiv 2602.05885; 14B and 8B, KernelGym): multi-turn RL, hacking checks, profiling-based rewards against "lazy optimization"; L2: 31.6% of kernels >= 1.2x vs Claude 4.5 Sonnet 26.7%, GPT-5 28.6% (from the abstract).
- **KernelZero** (arXiv 2609.33074): reports Triton L2 fast_1@1 65.4 (from a search summary; hybrid policy not found).
- **KernelBenchX** (arXiv 2605.04956) and **TritonBench** (arXiv 2502.14752): benchmarks.
Scale comparison: this project used ~15k RL rollouts; DRTriton ~800k.
Assistant's view given to the user (opinion, Dec 5): hybrid-with-fallback is more deployable today; fully fused generation is the scarcer capability and the right generator to put inside a hybrid search.

## 9. Decisions the user made (do not relitigate)

- Strict Triton-only metric and L4 GPU ("keep strict and L4").
- Model: Inkling 2 Mini at thinking effort 0.3.
- Slower-than-PyTorch solutions excluded from training sets.
- TF32 reference is the headline; standard reference reported alongside.
- Modal `kernel-grader` capped at ~20 containers.
- No further training for the other task format (declined Dec 5); proceed to write-up.
- Standing rules: cost estimate and approval before any experiment; never train on KernelBench; KernelBench not used for checkpoint selection.

## 10. Where everything is

- `NOTES.md` - this file. `README.md` - short pointer.
- `grader/` - `harness.py`, `worker.py`, `static_check.py`, `modal_app.py` (app `kernel-grader`); `kbx_worker.py`, `kbx_modal.py` (app `kernel-grader-kbx`).
- `tests/` - cheat kernels and honest controls; `python -m tests.run_suite --modal`.
- `kopt/` - `prompt.py`, `sample.py`, `grade.py`, `refine.py` (chains), `chain_report.py` (paired comparison of two chain dirs), `synth.py` (task generators), `sft.py`, `sft_repair.py`, `rl.py`, `kbx.py`; experiment drivers `exp2b.sh`, `exp4_*.sh`, `rl_pilot.sh`, `rl_full.sh`, `rl_kb.sh`, `rl_l1.sh`, `kbx_fetch.sh`.
- `tasks/` - synthetic task sets (`synth/`, `hard/train.jsonl`, `hard/val.jsonl`).
- `results/` - every graded file behind every number (per experiment; `results/rl/rl1/log.jsonl` = per-round RL metrics; `results/training/` = loss logs and checkpoint lists).
- `artifacts/` - gzipped model outputs (samples with code and text) per experiment, incl. `artifacts/rl/rl1_samples_train_r0-29.jsonl.gz` (all 15,360 RL training attempts, code only).
- **Not in git** (`runs/`, `data/` are gitignored and lived only in the cloud container): RL rollouts with token ids and log-probs (3.9 GB; not recoverable, not needed for the write-up), logs, the fetched KernelBenchX copy (re-fetch with `./kopt/kbx_fetch.sh`). Scripts read from `runs/`; to recompute a table from a fresh clone, point them at `results/` (same file names) and gunzip samples from `artifacts/` where a script needs the code.

Recomputing headline tables from a clone:
```bash
# chains: paired comparison (needs graded_t1..t3.jsonl in each dir; these are in results/)
python -m kopt.chain_report kb:2 results/exp4/kb/base results/rl/kb/rl30 4
python -m kopt.kbx report results/kbx/graded_base.jsonl results/kbx/graded_rl30.jsonl   # needs data/kbx (kbx_fetch.sh)
```
(`chain_report` loads KernelBench via `kopt/kernelbench.py`, which downloads the dataset from Hugging Face.)

Environment to rerun anything: Python with `tinker`, `tinker_cookbook`, `modal`, `anthropic`; environment variables `TINKER_API_KEY`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `CLAUDE_API_KEY` (names only; no key material is in the repo). Modal workspace used: `cerebellum-labs`; apps `kernel-grader` and `kernel-grader-kbx` are deployed there and can be stopped if no more grading is planned. `KG_REF_TF32=1` selects the TF32 reference; `KG_MAX_CONTAINERS` caps containers.

After the repository moves to an organization: update the git remote; the `Claude-Session` links in commit messages point to the original author's sessions and will not open for others; work was pushed to both `main` and `claude/practical-albattani-i6jffd` (identical).

## 11. Open items (none are blocking the write-up)

1. Finish reading the >3x kernels (L2 with RL weights: 17 tasks; Level 1: 17 attempts) - no compute cost.
2. Reconcile Tinker and Modal bills against the ledger.
3. Verify every related-work number against the paper tables.
4. Optional, each needs an estimate and approval: grade existing RL attempts against `torch.compile` (no new sampling); Claude and Inkling 2 Small with revisions; Inkling 2 Small on the held-out and TF32 sets; a repeat of the L2 run for run-to-run variance.

## 12. Suggested write-up outline

1. Question and constraints (small model, ~$1k, strict metric, clean test set).
2. Grader and why strictness matters (cheat suite, TF32 finding, hand review).
3. Baselines (5.2) and the effort-setting result.
4. What did not work: three SFT variants (5.2, 5.1, 5.3) and why.
5. What worked without training: revisions (5.2 chains).
6. RL: recipe, curve, held-out and KernelBench results, equal-compute comparison (5.1, 5.3).
7. Limits: KernelBenchX (5.6), Level 1 (5.5), caveats (section 7).
8. Relation to prior work (section 8) and cost (ledger).
