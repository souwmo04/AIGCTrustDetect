#!/usr/bin/env bash
# Run on Kaggle (GPU T4 x2, Internet on), from the repo root.
#   bash scripts/kaggle_run.sh smoke        # 2-minute check
#   bash scripts/kaggle_run.sh main         # XLM-R baseline vs ordinal+adversarial (round 1)
#   bash scripts/kaggle_run.sh full         # full model vs group-contrastive only (ablation)
#   bash scripts/kaggle_run.sh lolo pt      # leave pt out: baseline vs full model
#   bash scripts/kaggle_run.sh ablate-pt    # leave pt out: ord+adv only vs full with supcon 0.1
#   bash scripts/kaggle_run.sh supcon-pt    # leave pt out: supcon only vs full (seed 7)
# Two runs go in parallel, one per GPU. Outputs: runs/<name>/ and logs/<name>.log
set -euo pipefail
MODE=${1:-main}
EPOCHS=${EPOCHS:-2}
FULL="--ordinal --adv 1.0 --supcon 0.1 --batch-size 9"  # supcon 0.1 won the pt ablation

pip install -q -r requirements.txt
[ -f data/train.json ] || bash scripts/download_data.sh
[ -f data/splits/train.jsonl ] || python src/data.py
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total --format=csv

# run_pair NAME1 "ARGS1" NAME2 "ARGS2": one run per GPU, progress every 5 minutes
run_pair() {
  CUDA_VISIBLE_DEVICES=0 python src/train.py --epochs "$EPOCHS" --grad-ckpt $2 \
    --out "runs/$1" > "logs/$1.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python src/train.py --epochs "$EPOCHS" --grad-ckpt $4 \
    --out "runs/$3" > "logs/$3.log" 2>&1 &
  while [ -n "$(jobs -r)" ]; do
    sleep 300
    date
    for n in "$1" "$3"; do
      echo "  $n: $(grep -E '^step|Macro-F1|saved new best' "logs/$n.log" | tail -n 1)"
    done
  done
  wait
  for n in "$1" "$3"; do
    echo "#### $n"
    grep -B16 "saved new best" "logs/$n.log" | tail -n 17 || tail -n 5 "logs/$n.log"
  done
}

case "$MODE" in
  smoke)
    python src/train.py --limit 400 --max-len 128 --max-steps 10 --log-every 2 --grad-accum 1 \
      $FULL --out runs/smoke ;;
  main)
    run_pair xlmr-base "" xlmr-ord-adv "--ordinal --adv 1.0" ;;
  full)  # all languages: full model vs contrastive loss alone
    run_pair xlmr-full "$FULL" xlmr-supcon "--supcon 0.1 --batch-size 9" ;;
  supcon-pt)  # Portuguese out: contrastive loss alone, and the full model with a second seed
    run_pair lolo-supcon-pt "--supcon 0.1 --batch-size 9 --exclude-langs pt" \
             lolo-full01-pt-s2 "$FULL --exclude-langs pt --seed 7" ;;
  lolo)
    L=${2:?usage: kaggle_run.sh lolo <lang>}
    run_pair "lolo-base-$L" "--exclude-langs $L" "lolo-full-$L" "$FULL --exclude-langs $L" ;;
  ablate-pt)  # isolate the contrastive loss on the leave-pt-out setting
    run_pair lolo-ordadv-pt "--ordinal --adv 1.0 --exclude-langs pt" \
             lolo-full01-pt "--ordinal --adv 1.0 --supcon 0.1 --batch-size 9 --exclude-langs pt" ;;
  pair)  # any two runs: pair NAME1 "ARGS1" NAME2 "ARGS2"
    run_pair "$2" "$3" "$4" "$5" ;;
  *)
    echo "unknown mode $MODE"; exit 1 ;;
esac
