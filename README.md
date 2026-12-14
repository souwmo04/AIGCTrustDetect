# AIGCTrustDetect @ COLING 2027 — Task 1 pipeline

3-way detection of human-written (0, HWT), LLM-generated (1, LGT) and LLM-refined (2, HLT) text.
Task page: https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1

## Key facts about the data
- `data/train.json`: 19,200 groups × 3 texts = 57,600 texts, no `lang` field.
- Training languages (guessed): **ar, de, en, fr, pt, zh** (~3,200 groups each).
  **Spanish and Russian have no training data**, so expect them to be zero-shot at test time.
- Generated texts often open with an invented headline; refined texts keep the human opening and reword it.
- Main difficulty: HWT vs HLT confusion.

## Steps
```
python src/data.py                      # group-level, language-stratified 90/10 split -> data/splits/
python src/baseline_tfidf.py            # CPU baseline (~6 min)
python src/train.py --model FacebookAI/xlm-roberta-base --out runs/xlmr-base --grad-ckpt
python src/predict.py --model runs/xlmr-base/best --test data/testp1.json --out submissions/p1/prediction.json
```
Useful `train.py` options: `--exclude-langs zh` (simulate an unseen language), `--limit N` (debug),
`--max-len`, `--batch-size`, `--grad-accum`, `--grad-ckpt` (needed on an 8 GB GPU).

## Results (dev split, 5,754 texts)
| System | Macro-F1 | HWT | LGT | HLT |
|---|---|---|---|---|
| char 1–4-gram TF-IDF + LogReg | 0.930 | 0.923 | 0.970 | 0.898 |
| XLM-R-base, 2k-text debug run (not a real result) | 0.509 | | | |

## Rules to respect (see task page)
Only official training data (+ augmentations derived from it). No test-set training, pseudo-labels, or
cross-example comparison. Log every LLM API call if one is used for prediction.
