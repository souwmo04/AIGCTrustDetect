#!/bin/bash
# Qwen3.5-9B-Base QLoRA (r=8, 8-bit optimizer, batch 1 x 16) on the same 8k groups as model A,
# then Phase 1 test predictions with 1 and 3 windows.
cd /e/project/AIGCTrustDetect
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="F:/hf"
M9="F:/hf/hub/models--Qwen--Qwen3.5-9B-Base/snapshots/68c46c4b3498877f3ef123c856ecfde50c39f404"
python src/train_llm.py --model "$M9" --out runs/qwen35-9b --load-4bit --optim8bit --lora-r 8 \
  --groups 8000 --max-len 512 --batch-size 1 --grad-accum 16 --lr 1e-4 --eval-every 500 --dev-limit 600 \
  > logs/qwen35-9b.log 2>&1
grep -E "eval step|^Macro|Error|Traceback" logs/qwen35-9b.log | tail -6
for w in 1 3; do
  python src/train_llm.py --predict data/testp1.json --adapter runs/qwen35-9b/best --model "$M9" --load-4bit \
    --max-len 512 --batch-size 1 --windows $w --out-pred preds/test9b_w$w.json 2>&1 | grep -E "wrote|Error|Traceback"
done
echo "ALLDONE $(date)"
