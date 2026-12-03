#!/bin/bash
# Exp 4 data: first attempts + refinement chains on hard training tasks. Resumable; re-run after any interruption.
set -u
# Training data is graded against the stricter TF32-enabled reference (see NOTES.md, 2026-12-02).
export KG_REF_TF32=1
cd "$(dirname "$0")/.."
R=runs/exp4/train; A=artifacts/exp4; O=results/exp4; M=thinkingmachines/Inkling-2-Mini
mkdir -p $R $A $O
save() { cp $R/graded_t*.jsonl $O/ 2>/dev/null; for f in $R/samples_t*.jsonl; do gzip -nc $f > $A/train_$(basename $f).gz; done; git add -A; git commit -qm "Exp 4: $1

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01VR3tb9e6jubZtpkjZJ6cTJ"; git push -q origin HEAD:main HEAD:claude/practical-albattani-i6jffd 2>/dev/null; }
echo "[1] first attempts"; python -m kopt.sample --model $M --think 0.3 --tasks tasks/hard/train.jsonl --k 4 --max-tokens 16384 --out $R/samples_t1.jsonl || exit 1
save "first attempts sampled"
echo "[2] grade first attempts"; python -m kopt.grade $R/samples_t1.jsonl $R/graded_t1.jsonl tasks/hard/train.jsonl 5 > $R/g_t1.log 2>&1 || exit 1
save "first attempts graded"
echo "[3] refinement chains"; python -m kopt.refine --tasks tasks/hard/train.jsonl --dir $R --turns 3 --n-trials 5 > $R/refine.log 2>&1 || exit 1
grep -E "^turn|^\{" $R/refine.log
save "refinement chains on training tasks"
echo "EXP4 DATA DONE"
