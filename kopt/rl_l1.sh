#!/bin/bash
# Level 1 (report only), TF32 reference: round-30 RL weights (4 first attempts) and the untrained Mini's
# Exp 1 first attempts regraded under the same reference. Run once.
export KG_REF_TF32=1
M=thinkingmachines/Inkling-2-Mini
CK=$(python -c "import json; print(json.load(open('runs/rl/rl1/progress.json'))['ckpts'][29])")
R=runs/rl/l1; O=results/rl/l1; mkdir -p $R $O artifacts/rl
[ -f $R/samples_base.jsonl ] || zcat artifacts/exp1/samples_inkling2mini_t03.jsonl.gz | python -c "
import json,sys
for l in sys.stdin:
    r=json.loads(l)
    if r['task'].startswith('L1_') and r['i']<4: print(l,end='')" > $R/samples_base.jsonl
python -m kopt.sample --model $M --model-path "$CK" --think 0.3 --levels 1 --k 4 --max-tokens 24576 --out $R/samples_rl30.jsonl > $R/s.log 2>&1 || { echo "SAMPLE ERROR"; exit 1; }
for d in rl30 base; do python -m kopt.grade $R/samples_$d.jsonl $R/graded_$d.jsonl kb:1 > $R/g_$d.log 2>&1 || { echo "GRADE ERROR $d"; exit 1; }; done
cp $R/graded_*.jsonl $O/; gzip -nc $R/samples_rl30.jsonl > artifacts/rl/l1_samples_rl30.jsonl.gz
git add -A; git commit -qm "RL: KernelBench Level 1 (report only), TF32 reference

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01VR3tb9e6jubZtpkjZJ6cTJ"; git push -q origin HEAD:claude/practical-albattani-i6jffd; git push -q origin HEAD:main
echo "RL L1 DONE"
