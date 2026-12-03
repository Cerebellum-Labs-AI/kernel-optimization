#!/bin/bash
# Exp 4 final: KernelBench L2 against the TF32 reference. 4 chains per task, up to 3 turns.
#   base = untrained Inkling 2 Mini (first attempts reused from Exp 3), sft = repair-trained checkpoint, opus = Claude first attempts.
export KG_REF_TF32=1
M=thinkingmachines/Inkling-2-Mini
CK=$(python -c "import json; print(json.load(open('runs/exp4b_sft_ckpts.json'))['checkpoints'][0])")
R=runs/exp4/kb; O=results/exp4/kb; mkdir -p $R/base $R/sft $R/opus $O/base $O/sft $O/opus
save() { for d in base sft opus; do cp $R/$d/graded_*.jsonl $O/$d/ 2>/dev/null; for f in $R/$d/samples_t[23].jsonl $R/sft/samples_t1.jsonl; do [ -f $f ] && gzip -nc $f > artifacts/exp4/kb_$(basename $(dirname $f))_$(basename $f).gz; done; done; cp $R/*.txt $O/ 2>/dev/null; git add -A; git commit -qm "Exp 4: $1

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01VR3tb9e6jubZtpkjZJ6cTJ"; git push -q origin HEAD:claude/practical-albattani-i6jffd; git push -q origin HEAD:main; }
filt() { python -c "
import json,sys
for l in open(sys.argv[1]):
    r=json.loads(l)
    if r['task'].startswith('L2_') and r['i']<int(sys.argv[2]): print(l,end='')" $1 $2; }
[ -f $R/base/samples_t1.jsonl ] || filt runs/exp3/kb_base/samples_t1.jsonl 4 > $R/base/samples_t1.jsonl
[ -f $R/opus/samples_t1.jsonl ] || { zcat artifacts/exp1/samples_opus55.jsonl.gz > $R/opus/all.jsonl; filt $R/opus/all.jsonl 99 > $R/opus/samples_t1.jsonl; }
python -m kopt.sample --model $M --model-path "$CK" --think 0.3 --levels 2 --k 4 --max-tokens 16384 --out $R/sft/samples_t1.jsonl > $R/sft/s_t1.log 2>&1 || exit 1
for d in opus base sft; do python -m kopt.grade $R/$d/samples_t1.jsonl $R/$d/graded_t1.jsonl kb:2 > $R/$d/g_t1.log 2>&1 || exit 1; save "KernelBench L2 first attempts ($d), TF32 reference"; done
python -m kopt.refine --tasks kb:2 --dir $R/base --turns 3 > $R/base/refine.log 2>&1 || exit 1
grep -E "^\{" $R/base/refine.log > $R/base_summary.txt; save "KernelBench L2 chains, untrained"
python -m kopt.refine --tasks kb:2 --dir $R/sft --turns 3 --model-path "$CK" > $R/sft/refine.log 2>&1 || exit 1
grep -E "^\{" $R/sft/refine.log > $R/sft_summary.txt; save "KernelBench L2 chains, repair-trained"
echo "EXP4 KB DONE"
