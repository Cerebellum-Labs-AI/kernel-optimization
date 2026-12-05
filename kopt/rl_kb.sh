#!/bin/bash
# RL final: KernelBench L2 against the TF32 reference with the round-30 RL weights. 4 chains per task, up to 3 turns.
# Run once. Compared against results/exp4/kb/{base,sft,opus}.
export KG_REF_TF32=1
M=thinkingmachines/Inkling-2-Mini; MT=24576
CK=$(python -c "import json; print(json.load(open('runs/rl/rl1/progress.json'))['ckpts'][29])")
R=runs/rl/kb/rl30; O=results/rl/kb/rl30; mkdir -p $R $O artifacts/rl
save() { cp $R/graded_*.jsonl $R/summary.txt $O/ 2>/dev/null; for f in $R/samples_t[123].jsonl; do [ -f $f ] && gzip -nc $f > artifacts/rl/kb_rl30_$(basename $f).gz; done; git add -A; git commit -qm "RL: $1

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01VR3tb9e6jubZtpkjZJ6cTJ"; git push -q origin HEAD:claude/practical-albattani-i6jffd; git push -q origin HEAD:main; }
python -m kopt.sample --model $M --model-path "$CK" --think 0.3 --levels 2 --k 4 --max-tokens $MT --out $R/samples_t1.jsonl > $R/s_t1.log 2>&1 || { echo "SAMPLE ERROR"; exit 1; }
python -m kopt.grade $R/samples_t1.jsonl $R/graded_t1.jsonl kb:2 > $R/g_t1.log 2>&1 || { echo "GRADE ERROR"; exit 1; }
save "KernelBench L2 first attempts, round-30 weights, TF32 reference"
python -m kopt.refine --tasks kb:2 --dir $R --turns 3 --model-path "$CK" --max-tokens $MT > $R/refine.log 2>&1 || { echo "REFINE ERROR"; exit 1; }
grep -E "^\{" $R/refine.log > $R/summary.txt; save "KernelBench L2 chains, round-30 weights"
echo "RL KB DONE"
