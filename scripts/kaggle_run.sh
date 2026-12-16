#!/usr/bin/env bash
# Run on Kaggle (GPU T4 x2, Internet on), from the repo root.
#   bash scripts/kaggle_run.sh smoke        # 2-minute check
#   bash scripts/kaggle_run.sh main         # XLM-R baseline vs ordinal+adversarial (round 1)
#   bash scripts/kaggle_run.sh full         # full model vs group-contrastive only (ablation)
#   bash scripts/kaggle_run.sh lolo pt      # leave pt out: baseline vs full model
#   bash scripts/kaggle_run.sh ablate-pt    # leave pt out: ord+adv only vs full with supcon 0.1
#   bash scripts/kaggle_run.sh supcon-pt    # leave pt out: supcon only vs full (seed 7)
#   bash scripts/kaggle_run.sh lolo-base-all  # plain XLM-R, each of the 6 languages held out
#                                             # (SEED=13 -> runs/lolo-base-<L>-s13)
#   bash scripts/kaggle_run.sh lik [OBS PERF TAG]  # likelihood features (dev) + LOLO fusion eval
#                                                  # (LIK_BS=1 for 3B+ models; SFX=-s13 fuses
#                                                  #  with the seed-13 runs; features reused if present)
#   bash scripts/kaggle_run.sh final        # submission system (2 seeds + recalibration) -> final/
#   bash scripts/kaggle_run.sh predict TEST.json OUT.json [final dir]   # test-day prediction
#   bash scripts/kaggle_run.sh pair N1 "A1" N2 "A2"   # any two training runs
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
  lolo-base-all)  # plain XLM-R with each seen language held out (6 runs, 3 pairs)
    S=${SEED:+-s$SEED}; A=${SEED:+--seed $SEED}
    run_pair lolo-base-pt$S "--exclude-langs pt $A" lolo-base-zh$S "--exclude-langs zh $A"
    run_pair lolo-base-ar$S "--exclude-langs ar $A" lolo-base-de$S "--exclude-langs de $A"
    run_pair lolo-base-en$S "--exclude-langs en $A" lolo-base-fr$S "--exclude-langs fr $A" ;;
  ablate-pt)  # isolate the contrastive loss on the leave-pt-out setting
    run_pair lolo-ordadv-pt "--ordinal --adv 1.0 --exclude-langs pt" \
             lolo-full01-pt "--ordinal --adv 1.0 --supcon 0.1 --batch-size 9 --exclude-langs pt" ;;
  lik)  # likelihood features for the dev split on both GPUs, then LOLO fusion eval
    OBS=${2:-Qwen/Qwen2.5-1.5B}; PERF=${3:-Qwen/Qwen2.5-1.5B-Instruct}; TAG=${4:-qwen15}
    if [ ! -f "feats/dev_$TAG.npy" ]; then
    for i in 0 1; do
      CUDA_VISIBLE_DEVICES=$i python src/likelihood.py --observer "$OBS" --performer "$PERF" \
        --split dev --shard $i/2 --batch-size "${LIK_BS:-2}" --out "feats/dev_$TAG.$i.npy" > "logs/lik-$TAG.$i.log" 2>&1 &
    done
    while [ -n "$(jobs -r)" ]; do sleep 120; date; tail -qn 1 logs/lik-$TAG.*.log; done
    wait
    tail -qn 2 logs/lik-$TAG.*.log
    python - "$TAG" <<'PY'
import json, sys, numpy as np
t = sys.argv[1]
parts = [np.load(f"feats/dev_{t}.{i}.npy") for i in (0, 1)]
ids = [json.load(open(f"feats/dev_{t}.{i}.ids.json")) for i in (0, 1)]
n = len(ids[0]) + len(ids[1])
F = np.zeros((n, parts[0].shape[1]), np.float32); I = [None] * n
F[0::2], F[1::2] = parts; I[0::2], I[1::2] = ids
np.save(f"feats/dev_{t}.npy", F); json.dump(I, open(f"feats/dev_{t}.ids.json", "w"))
print("merged", F.shape)
PY
    fi
    P=""
    for L in ar de en fr pt zh; do
      if [ -n "${SFX:-}" ]; then C="runs/lolo-base-$L$SFX"; else C="runs/lolo-base-$L runs/lolo-base-$L-s7"; fi
      for r in $C; do
        [ -f "$r/dev_probs.npy" ] && { P="$P $L=$r/dev_probs.npy"; break; }
      done
    done
    python src/fuse.py --feats "feats/dev_$TAG.npy" --probs $P --out "results/fuse_$TAG${SFX:-}.json" ;;
  final)  # submission system: XLM-R on all 6 languages, 2 seeds, recalibration fit on dev
    run_pair final-s42 "--seed 42" final-s13 "--seed 13"
    python src/recal.py --runs runs/final-s42 runs/final-s13 --out runs/recal.joblib
    # everything test day needs, in one folder that a saved notebook version keeps.
    # Saved BEFORE the dry runs, so a failing dry run can never lose the trained models.
    mkdir -p final
    for s in s42 s13; do rm -rf "final/$s"; cp -r "runs/final-$s/best" "final/$s"
      cp "runs/final-$s/dev_probs.npy" "runs/final-$s/dev_scores.json" "final/$s/"; done
    cp runs/recal.joblib final/
    du -sh final
    # dry runs: dev (recalibrator is in-sample here, so this checks format, not accuracy) and mock test
    python src/predict.py --model final/s42 final/s13 --recal final/recal.joblib \
      --test data/splits/dev.jsonl --out submissions/dryrun/dev.json
    if [ -f data/mock_test.json ]; then  # gitignored: present locally, not on Kaggle
      python src/predict.py --model final/s42 final/s13 --recal final/recal.joblib \
        --test data/mock_test.json --out submissions/dryrun/mock/prediction.json
    else echo "data/mock_test.json not found, skipping mock dry run"; fi ;;
  predict)  # test day: predict TEST_JSON OUT_JSON [FINAL_DIR]
    T=${2:?usage: kaggle_run.sh predict <test.json> <out.json> [final dir]}; O=${3:?}; D=${4:-final}
    python src/predict.py --model "$D/s42" "$D/s13" --recal "$D/recal.joblib" --test "$T" --out "$O" ;;
  pair)  # any two runs: pair NAME1 "ARGS1" NAME2 "ARGS2"
    run_pair "$2" "$3" "$4" "$5" ;;
  *)
    echo "unknown mode $MODE"; exit 1 ;;
esac
