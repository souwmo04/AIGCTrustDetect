#!/usr/bin/env bash
# Leave-one-language-out for the encoder: baseline vs our method (ordinal + adversarial).
# Each run takes hours on an 8 GB GPU; run overnight. Results: runs/lolo-*/dev_scores.json
set -euo pipefail
MODEL=${MODEL:-FacebookAI/xlm-roberta-base}
EPOCHS=${EPOCHS:-1}
for L in ar de en fr pt zh; do
  python src/train.py --model "$MODEL" --epochs "$EPOCHS" --grad-ckpt --exclude-langs "$L" \
    --out "runs/lolo-base-$L" | tee "logs/lolo-base-$L.log"
  python src/train.py --model "$MODEL" --epochs "$EPOCHS" --grad-ckpt --exclude-langs "$L" \
    --ordinal --adv 1.0 --out "runs/lolo-ordadv-$L" | tee "logs/lolo-ordadv-$L.log"
done
