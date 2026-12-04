#!/bin/bash
# RL pilot / continuation: ./kopt/rl_pilot.sh <rounds>   (resumable; rounds already done are skipped)
export KG_REF_TF32=1
N=${1:-6}; NAME=rl1; M=thinkingmachines/Inkling-2-Mini
INIT=$(python -c "import json; print(json.load(open('runs/exp4b_sft_progress.json'))['state'])")
D=runs/rl/$NAME; O=results/rl/$NAME; mkdir -p $D $O artifacts/rl
save() { cp $D/log.jsonl $D/progress.json $D/graded_r*.jsonl $D/graded_val_*.jsonl $O/ 2>/dev/null; for f in $D/samples_val_*.jsonl; do [ -f $f ] && gzip -nc $f > artifacts/rl/${NAME}_$(basename $f).gz; done; git add -A; git commit -qm "RL: $1

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01VR3tb9e6jubZtpkjZJ6cTJ"; git push -q origin HEAD:claude/practical-albattani-i6jffd; git push -q origin HEAD:main; }
python -m kopt.rl --name $NAME --rounds $N --batch 32 --lr 5e-5 --init-state "$INIT" >> $D/rl.log 2>&1 || { save "run stopped with an error after $(wc -l < $D/log.jsonl) rounds"; exit 1; }
save "$N rounds done"
CK=$(python -c "import json; print(json.load(open('$D/progress.json'))['ckpts'][$N-1])")
python -m kopt.sample --model $M --model-path "$CK" --think 0.3 --tasks tasks/hard/val.jsonl --k 4 --max-tokens 16384 --out $D/samples_val_r$N.jsonl > $D/s_val_r$N.log 2>&1 || exit 1
python -m kopt.grade $D/samples_val_r$N.jsonl $D/graded_val_r$N.jsonl tasks/hard/val.jsonl 5 > $D/g_val_r$N.log 2>&1 || exit 1
save "held-out first attempts after round $N"
echo "RL EVAL r$N DONE"
