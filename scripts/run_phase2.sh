#!/bin/bash
# Phase 2 predictions with the system locked after Phase 1 (p1-9b4b):
# 4B models A and B plus the 9B model, each with 1 and 3 windows of 512 tokens. Resume-safe.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
T=data/testp2.json
M4="D:/langcode model/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
M9="F:/hf/hub/models--Qwen--Qwen3.5-9B-Base/snapshots/68c46c4b3498877f3ef123c856ecfde50c39f404"
run() {  # name model adapter windows batch
  [ -f "preds/p2_$1.probs.npy" ] && return
  python src/train_llm.py --predict $T --model "$2" --adapter "$3" --load-4bit --max-len 512 \
    --windows "$4" --batch-size "$5" --out-pred "preds/p2_$1.json" > "logs/p2_$1.log" 2>&1
  grep -aE "^wrote|Error|Traceback" "logs/p2_$1.log"
}
export HF_HOME="D:/langcode model"
run A_w1 "$M4" runs/qwen35-4b/best 1 4
run B_w1 "$M4" runs/qwen35-4b-b/best 1 4
run A_w3 "$M4" runs/qwen35-4b/best 3 4
run B_w3 "$M4" runs/qwen35-4b-b/best 3 4
export HF_HOME="F:/hf"
run 9b_w1 "$M9" runs/qwen35-9b/best 1 1
run 9b_w3 "$M9" runs/qwen35-9b/best 3 1
echo "P2_DONE $(date)"
