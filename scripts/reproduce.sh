#!/bin/bash
# Reproduce the Phase 2 submission from scratch (one 8 GB GPU; every step is skipped if done).
# Override M4 / M9 to use local model folders.
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 PYTHONUNBUFFERED=1
M4=${M4:-Qwen/Qwen3.5-4B}            # revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
M9=${M9:-Qwen/Qwen3.5-9B-Base}       # revision 68c46c4b3498877f3ef123c856ecfde50c39f404
T=data/testp2.json
mkdir -p logs preds submissions
[ -f data/splits/train.jsonl ] || bash scripts/download_data.sh
[ -f $T ] || curl -L -o $T https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json

# 1. train: A and B see disjoint groups; the 9B model sees A's groups
[ -d runs/qwen35-4b/best ] || python src/train_llm.py --model "$M4" --out runs/qwen35-4b --load-4bit \
  --groups 8000 --max-len 512 --batch-size 4 --grad-accum 4 --lr 1e-4 --eval-every 300 --dev-limit 1200 --seed 42
[ -d runs/qwen35-4b-b/best ] || python src/train_llm.py --model "$M4" --out runs/qwen35-4b-b --load-4bit \
  --groups 9282 --group-offset 8000 --max-len 512 --batch-size 4 --grad-accum 4 --lr 1e-4 --eval-every 400 --dev-limit 1200 --seed 13
[ -d runs/qwen35-9b/best ] || python src/train_llm.py --model "$M9" --out runs/qwen35-9b --load-4bit --optim8bit --lora-r 8 \
  --groups 8000 --max-len 512 --batch-size 1 --grad-accum 16 --lr 1e-4 --eval-every 500 --dev-limit 600 --seed 42

# 2. predict: 1 and up to 3 windows per text
run() { [ -f "preds/p2_$1.probs.npy" ] || python src/train_llm.py --predict $T --model "$2" --adapter "$3" --load-4bit \
  --max-len 512 --windows "$4" --batch-size "$5" --out-pred "preds/p2_$1.json"; }
for w in 1 3; do
  run A_w$w "$M4" runs/qwen35-4b/best $w 4
  run B_w$w "$M4" runs/qwen35-4b-b/best $w 4
  run 9b_w$w "$M9" runs/qwen35-9b/best $w 1
done

# 3. average and build the ZIP
python src/build_submission.py --test $T --prefix preds/p2_ --out submissions/p2-9b4b.zip
