#!/bin/bash
# Leave-one-language-out with Qwen3.5-4B: 6 held-out runs + 1 all-language control,
# each 2,700 groups (~500 steps, ~2.2 h on an RTX 4060). Run only when the GPU is free.
cd /e/project/AIGCTrustDetect
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="D:/langcode model"
M4="D:/langcode model/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
COMMON="--load-4bit --groups 2700 --max-len 512 --batch-size 4 --grad-accum 4 --lr 1e-4 --eval-every 250 --dev-limit 600"
for L in all ar de en fr pt zh; do
  [ -f runs/lolo-$L/dev_scores.json ] && continue   # resume-safe
  EX=""; [ "$L" != all ] && EX="--exclude-langs $L"
  python src/train_llm.py --model "$M4" $COMMON --out runs/lolo-$L $EX > logs/lolo-$L.log 2>&1
done
[ -f runs/lolo-all/dev_scores.json ] && python src/lolo_report.py
echo LOLO_DONE
