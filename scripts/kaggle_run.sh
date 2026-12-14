#!/usr/bin/env bash
# Run on Kaggle (GPU T4 x2, Internet on), from the repo root:
#   bash scripts/kaggle_run.sh smoke   # 2-minute check
#   bash scripts/kaggle_run.sh main    # baseline on GPU 0 and our method on GPU 1, in parallel
# Outputs (checkpoints, dev scores, logs) stay under runs/ and logs/ in /kaggle/working.
set -euo pipefail
MODE=${1:-main}
EPOCHS=${EPOCHS:-2}

pip install -q -r requirements.txt
[ -f data/train.json ] || bash scripts/download_data.sh
[ -f data/splits/train.jsonl ] || python src/data.py
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ "$MODE" = smoke ]; then
  python src/train.py --limit 400 --max-len 128 --max-steps 10 --log-every 2 --grad-accum 1 \
    --ordinal --adv 1.0 --out runs/smoke
  exit 0
fi

NGPU=$(nvidia-smi -L | wc -l)
if [ "$NGPU" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES=0 python src/train.py --epochs "$EPOCHS" --grad-ckpt \
    --out runs/xlmr-base > logs/xlmr-base.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python src/train.py --epochs "$EPOCHS" --grad-ckpt --ordinal --adv 1.0 \
    --out runs/xlmr-ord-adv > logs/xlmr-ord-adv.log 2>&1 &
  # print progress every 5 minutes so an interactive notebook cell shows it
  while [ -n "$(jobs -r)" ]; do
    sleep 300
    date
    for f in logs/xlmr-base.log logs/xlmr-ord-adv.log; do
      echo "  $f: $(grep -E '^step|Macro-F1|saved new best' "$f" | tail -n 1)"
    done
  done
  wait
else
  python src/train.py --epochs "$EPOCHS" --grad-ckpt --out runs/xlmr-base > logs/xlmr-base.log 2>&1
  python src/train.py --epochs "$EPOCHS" --grad-ckpt --ordinal --adv 1.0 \
    --out runs/xlmr-ord-adv > logs/xlmr-ord-adv.log 2>&1
fi
grep -h "best dev" logs/*.log
for r in runs/xlmr-base runs/xlmr-ord-adv; do echo "== $r"; cat "$r/dev_scores.json"; done
