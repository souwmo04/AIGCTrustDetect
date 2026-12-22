#!/bin/bash
# Wait for Gemma A training, then: test predictions (1 and 3 windows), then Gemma B on the unseen half + its test predictions.
cd /e/project/AIGCTrustDetect
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="D:/langcode model"
G=$(ls -d "/d/langcode model/hub/models--google--gemma-3-4b-it/snapshots/"*/ | head -1)
while [ ! -f runs/gemma3-4b/dev_scores.json ]; do sleep 60; done
sleep 30
pred(){ python src/train_llm.py --predict data/testp1.json --adapter "$1" --model "$G" --load-4bit --max-len 512 --windows "$2" --out-pred "$3" 2>&1 | grep -E "wrote|Error|Traceback"; }
pred runs/gemma3-4b/best 1 preds/testG_w1.json
pred runs/gemma3-4b/best 3 preds/testG_w3.json
echo "GEMMA_A_PREDS_DONE $(date)"
python src/train_llm.py --model "$G" --out runs/gemma3-4b-b --load-4bit --groups 9282 --group-offset 8000 --seed 13 --max-len 512 --batch-size 4 --grad-accum 4 --lr 1e-4 --eval-every 400 --dev-limit 1200 > logs/gemma3-4b-b.log 2>&1
grep -E "eval step|^Macro|Error" logs/gemma3-4b-b.log | tail -6
pred runs/gemma3-4b-b/best 1 preds/testGB_w1.json
pred runs/gemma3-4b-b/best 3 preds/testGB_w3.json
echo "ALLDONE $(date)"
