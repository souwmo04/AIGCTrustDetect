# AIGCTrustDetect @ COLING 2027 — Task 1 pipeline

3-way detection of human-written (0, HWT), LLM-generated (1, LGT) and LLM-refined (2, HLT) text.
Task page: https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1

## Key facts about the data
- `data/train.json`: 19,200 groups × 3 texts = 57,600 texts, no `lang` field.
- Training languages (guessed): **ar, de, en, fr, pt, zh** (~3,200 groups each).
  **Spanish and Russian have no training data**, so expect them to be zero-shot at test time.
- Generated texts often open with an invented headline; refined texts keep the human opening and reword it.
- Main difficulty: HWT vs HLT confusion.

See [PLAN.md](PLAN.md) for the method, timeline and step list.

## Steps
```
bash scripts/download_data.sh           # downloads train.json and builds data/splits/
python src/baseline_tfidf.py            # CPU baseline (~6 min)
python src/lolo.py                      # leave-one-language-out with TF-IDF (CPU)
python src/train.py --out runs/xlmr-base --grad-ckpt                         # baseline
python src/train.py --ordinal --adv 1.0 --out runs/xlmr-ord-adv --grad-ckpt  # our method
python src/predict.py --model runs/xlmr-ord-adv/best --test data/testp1.json --out submissions/p1/prediction.json
```
Useful `train.py` options: `--ordinal` (ordinal loss over HWT < HLT < LGT), `--adv W`
(language-adversarial strength), `--exclude-langs zh` (simulate an unseen language),
`--limit N` (debug), `--max-len`, `--batch-size`, `--grad-accum`, `--grad-ckpt` (8 GB GPU).

## Code
- `src/data.py`: loading, language guessing, group-level split
- `src/model.py`: ProcessDetector (encoder + 3-way head + ordinal head + gradient-reversal language head)
- `src/train.py`, `src/predict.py`: training and `prediction.json` writer
- `src/baseline_tfidf.py`, `src/lolo.py`: CPU baseline and leave-one-language-out evaluation
- `src/metrics.py`: Macro-F1, per-language scores, confusion matrix

## Results (dev split, 5,754 texts)
| System | Macro-F1 | HWT | LGT | HLT |
|---|---|---|---|---|
| char 1–4-gram TF-IDF + LogReg | 0.930 | 0.923 | 0.970 | 0.898 |
| XLM-R-base, 2k-text debug run (not a real result) | 0.509 | | | |

## Rules to respect (see task page)
Only official training data (+ augmentations derived from it). No test-set training, pseudo-labels, or
cross-example comparison. Log every LLM API call if one is used for prediction.
