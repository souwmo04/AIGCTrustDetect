#!/bin/bash
# HWT-vs-HLT boundary specialist: continue model A on unseen groups (B's half), human texts and
# their own refined versions only. Main run uses minimal-pair batches; the ablation does not.
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="D:/langcode model"
M4="D:/langcode model/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
COMMON="--load-4bit --init-adapter runs/qwen35-4b/best --groups 3000 --group-offset 8000 --only-labels 0,2 --max-len 512 --batch-size 4 --grad-accum 4 --lr 5e-5 --eval-every 125 --dev-limit 600"
[ -f runs/spec-pair/dev_scores.json ] || python src/train_llm.py --model "$M4" $COMMON --pair-batches --out runs/spec-pair > logs/spec-pair.log 2>&1
[ -f preds/devSpec_w3.probs.npy ] || python src/train_llm.py --model "$M4" --load-4bit --predict data/splits/dev.jsonl --adapter runs/spec-pair/best --windows 3 --out-pred preds/devSpec_w3.json > logs/devSpec_w3.log 2>&1
[ -f runs/spec-nopair/dev_scores.json ] || python src/train_llm.py --model "$M4" $COMMON --out runs/spec-nopair > logs/spec-nopair.log 2>&1
echo SPEC_DONE
