#!/bin/bash
# Exp 2b end to end. Every step is resumable, so this script can simply be re-run after a restart.
set -u
cd "$(dirname "$0")/.."
R=runs/exp2b; A=artifacts/exp2b; O=results/exp2b; M=thinkingmachines/Inkling-2-Mini
mkdir -p $R $A $O
save() { cp $R/graded_*.jsonl $R/*.calls runs/exp2b_sft_*.json* $O/ 2>/dev/null; git add -A; git commit -qm "Exp 2b: $1

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01VR3tb9e6jubZtpkjZJ6cTJ"; git push -q origin HEAD:main HEAD:claude/practical-albattani-i6jffd 2>/dev/null; }
while pgrep -f "kopt.(sample|grade).*exp2b/samples_mini_train" >/dev/null; do sleep 20; done

echo "[1] sample train"; python -m kopt.sample --model $M --think 0.3 --tasks tasks/synth/train.jsonl --k 4 --max-tokens 16384 --out $R/samples_mini_train.jsonl || exit 1
gzip -c $R/samples_mini_train.jsonl > $A/samples_mini_train.jsonl.gz; save "self-samples with reasoning"
echo "[2] grade train"; python -m kopt.grade $R/samples_mini_train.jsonl $R/graded_mini_train.jsonl tasks/synth/train.jsonl 5 > $R/g_mini.log 2>&1 || exit 1
save "graded self-samples"
echo "[3] build"; python -m kopt.sft build tasks/synth/train.jsonl $R/sft.jsonl $R/graded_mini_train.jsonl:$R/samples_mini_train.jsonl --min-speedup 1.02 --per-task 1 --require-thinking
gzip -c $R/sft.jsonl > $A/sft.jsonl.gz
echo "[4] train"; [ -f runs/exp2b_sft_ckpts.json ] || python -m kopt.sft train $R/sft.jsonl --name exp2b_sft --epochs 3 >> $R/train.log 2>&1 || exit 1
save "SFT with reasoning: training done"
echo "[5] validate checkpoints"
for e in 1 2 3; do
  CK=$(python -c "import json; print(json.load(open('runs/exp2b_sft_ckpts.json'))['checkpoints'][$e-1])")
  ( python -m kopt.sample --model $M --model-path "$CK" --think 0.3 --tasks tasks/synth/val.jsonl --k 4 --max-tokens 16384 --out $R/samples_val_ep$e.jsonl > $R/s_val_ep$e.log 2>&1 \
    && gzip -c $R/samples_val_ep$e.jsonl > $A/samples_val_ep$e.jsonl.gz \
    && python -m kopt.grade $R/samples_val_ep$e.jsonl $R/graded_val_ep$e.jsonl tasks/synth/val.jsonl 5 > $R/g_val_ep$e.log 2>&1 ) &
done; wait
python -m kopt.valreport tasks/synth/val.jsonl runs/exp2/graded_val_base.jsonl $R/graded_val_ep*.jsonl | tee $O/val_report.txt
save "checkpoint scores on held-out tasks"
echo "[6] KernelBench L2 with the best held-out checkpoint"
BEST=$(python - <<'PY'
import json
from kopt.valreport import metrics
n=sum(1 for _ in open('tasks/synth/val.jsonl'))
sc={e: metrics([json.loads(l) for l in open(f'runs/exp2b/graded_val_ep{e}.jsonl')], n)['fast1@1'] for e in (1,2,3)}
print(max(sc, key=sc.get))
PY
)
echo "best epoch: $BEST" | tee $O/best_epoch.txt
CK=$(python -c "import json; print(json.load(open('runs/exp2b_sft_ckpts.json'))['checkpoints'][$BEST-1])")
python -m kopt.sample --model $M --model-path "$CK" --think 0.3 --levels 2 --k 8 --max-tokens 16384 --out $R/samples_kb_best.jsonl > $R/s_kb.log 2>&1 || exit 1
gzip -c $R/samples_kb_best.jsonl > $A/samples_kb_best.jsonl.gz
python -m kopt.grade $R/samples_kb_best.jsonl $R/graded_kb_best.jsonl > $R/g_kb.log 2>&1 || exit 1
python -m kopt.report $R/graded_kb_best.jsonl > $O/kb_report.txt
save "KernelBench L2 result"
echo "EXP2B DONE"
