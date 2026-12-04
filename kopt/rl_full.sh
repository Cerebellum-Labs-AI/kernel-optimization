#!/bin/bash
# Full RL run: ./kopt/rl_full.sh   (resumable). Continues rl1 to 30 rounds with a 24,576-token limit,
# scoring held-out first attempts every 6 rounds (also re-scores round 6 at the new limit).
# Stop rule: stop if the held-out fast rate at a check is not above the previous check.
export KG_REF_TF32=1
NAME=rl1; M=thinkingmachines/Inkling-2-Mini; MT=24576
INIT=$(python -c "import json; print(json.load(open('runs/exp4b_sft_progress.json'))['state'])")
D=runs/rl/$NAME; O=results/rl/$NAME; mkdir -p $D $O artifacts/rl
save() { cp $D/log.jsonl $D/progress.json $D/graded_r*.jsonl $D/graded_val*.jsonl $O/ 2>/dev/null; for f in $D/samples_val*.jsonl; do [ -f $f ] && gzip -nc $f > artifacts/rl/${NAME}_$(basename $f).gz; done; git add -A; git commit -qm "RL: $1

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01VR3tb9e6jubZtpkjZJ6cTJ"; git push -q origin HEAD:claude/practical-albattani-i6jffd; git push -q origin HEAD:main; }
fast() { python -c "
import json,sys
G=[json.loads(l) for l in open('$D/graded_val24_r$1.jsonl')]
print(round(sum(g['status']=='ok' and g['speedup']>1.02 for g in G)/len(G),4))"; }
PREV=0
for N in 6 12 18 24 30; do
  python -m kopt.rl --name $NAME --rounds $N --batch 32 --lr 5e-5 --max-tokens $MT --init-state "$INIT" >> $D/rl.log 2>&1 || { save "run stopped with an error after $(wc -l < $D/log.jsonl) rounds"; echo "RL ERROR"; exit 1; }
  CK=$(python -c "import json; print(json.load(open('$D/progress.json'))['ckpts'][$N-1])")
  python -m kopt.sample --model $M --model-path "$CK" --think 0.3 --tasks tasks/hard/val.jsonl --k 4 --max-tokens $MT --out $D/samples_val24_r$N.jsonl > $D/s_val24_r$N.log 2>&1 || { echo "SAMPLE ERROR"; exit 1; }
  python -m kopt.grade $D/samples_val24_r$N.jsonl $D/graded_val24_r$N.jsonl tasks/hard/val.jsonl 5 > $D/g_val24_r$N.log 2>&1 || { echo "GRADE ERROR"; exit 1; }
  F=$(fast $N); echo "CHECK r$N held-out fast $F (previous $PREV)"
  save "held-out check after round $N: fast $F"
  if python -c "import sys; sys.exit(0 if $F <= $PREV else 1)"; then echo "RL STOP RULE at r$N"; exit 0; fi
  PREV=$F
done
echo "RL FULL DONE"
