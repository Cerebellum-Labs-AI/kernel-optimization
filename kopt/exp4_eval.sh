#!/bin/bash
# Exp 4: score a repair-trained checkpoint on the hard held-out set, first attempts + refinement, TF32 reference.
#   ./kopt/exp4_eval.sh <epoch>
export KG_REF_TF32=1
EP=$1; NAME=${2:-exp4_sft}; M=thinkingmachines/Inkling-2-Mini
CK=$(python -c "import json; print(json.load(open('runs/${NAME}_ckpts.json'))['checkpoints'][$EP-1])")
R=runs/exp4/val_${NAME}_ep$EP; O=results/exp4/val_${NAME}_ep$EP; mkdir -p $R $O artifacts/exp4
save() { cp $R/graded_t*.jsonl $O/ 2>/dev/null; for f in $R/samples_t*.jsonl; do gzip -nc $f > artifacts/exp4/val_${NAME}_ep${EP}_$(basename $f).gz; done; git add -A; git commit -qm "Exp 4: $1

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01VR3tb9e6jubZtpkjZJ6cTJ"; git push -q origin HEAD:claude/practical-albattani-i6jffd; git push -q origin HEAD:main; }
python -m kopt.sample --model $M --model-path "$CK" --think 0.3 --tasks tasks/hard/val.jsonl --k 4 --max-tokens 16384 --out $R/samples_t1.jsonl > $R/s_t1.log 2>&1 || exit 1
python -m kopt.grade $R/samples_t1.jsonl $R/graded_t1.jsonl tasks/hard/val.jsonl 5 > $R/g_t1.log 2>&1 || exit 1
save "ep$EP held-out first attempts"
python -m kopt.refine --tasks tasks/hard/val.jsonl --dir $R --turns 3 --n-trials 5 --model-path "$CK" > $R/refine.log 2>&1 || exit 1
grep -E "^\{" $R/refine.log | tee $O/summary.jsonl
save "ep$EP held-out refinement chains"
echo "EXP4 EVAL ep$EP DONE"
