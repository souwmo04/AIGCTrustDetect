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
python src/train.py --ordinal --adv 1.0 --supcon 0.5 --batch-size 9 --out runs/full --grad-ckpt  # full model
bash scripts/kaggle_run.sh lolo pt      # on Kaggle: baseline vs full model with pt held out
python src/predict.py --model runs/xlmr-ord-adv/best --test data/testp1.json --out submissions/p1/prediction.json
```
Useful `train.py` options: `--ordinal` (ordinal loss over HWT < HLT < LGT), `--supcon W`
(group-contrastive loss; batches become whole groups), `--adv W`
(language-adversarial strength), `--exclude-langs zh` (simulate an unseen language),
`--limit N` (debug), `--max-len`, `--batch-size`, `--grad-accum`, `--grad-ckpt` (8 GB GPU).

## Code
- `src/data.py`: loading, language guessing, group-level split
- `src/model.py`: ProcessDetector (encoder + 3-way head + ordinal head + gradient-reversal language head)
- `src/train.py`, `src/predict.py`: training and `prediction.json` writer
- `src/baseline_tfidf.py`, `src/lolo.py`: CPU baseline and leave-one-language-out evaluation
- `src/metrics.py`: Macro-F1, per-language scores, confusion matrix

## Results (dev split, 5,754 texts; Kaggle T4, 2 epochs)
| System | Macro-F1 | ar | de | en | fr | pt | zh |
|---|---|---|---|---|---|---|---|
| char 1–4-gram TF-IDF + LogReg | 0.930 | 0.940 | 0.925 | 0.928 | 0.928 | 0.924 | 0.938 |
| XLM-R-base (cross-entropy) | 0.942 | 0.945 | 0.926 | 0.967 | 0.937 | 0.941 | 0.935 |
| XLM-R-base + ordinal + lang-adversarial | **0.943** | 0.949 | 0.922 | 0.958 | 0.935 | 0.940 | 0.952 |

Confusions (rows = gold, cols = predicted HWT / LGT / HLT):

| Model | HWT row | LGT row | HLT row |
|---|---|---|---|
| TF-IDF | 1793 / 12 / 113 | 3 / 1876 / 39 | 171 / 62 / 1685 |
| XLM-R base | 1675 / 17 / 226 | 0 / 1918 / 0 | 35 / 54 / 1829 |
| + ordinal + adversarial | 1675 / 7 / 236 | 0 / 1915 / 3 | 41 / 42 / 1835 |

- The ordinal loss cuts gross human→generated errors (17 → 7) and refined→generated errors (54 → 42).
- Encoders over-predict "refined" for human text; TF-IDF errs the other way, so they are complementary.

### Leave-one-language-out (train on 5 languages, test on the 6th, zero-shot)
| System | ar | de | en | fr | pt | zh | mean |
|---|---|---|---|---|---|---|---|
| TF-IDF | 0.357 | 0.551 | 0.561 | 0.720 | 0.272 | 0.305 | 0.461 |
| XLM-R base | | | | | 0.890 | | **0.759** |
| Full model (ord + adv + supcon 0.1) | | | | | **0.906** | | 0.580 |

Ablation, Portuguese held out (single seed):

| Model | Seen-language dev | Unseen pt (zero-shot) |
|---|---|---|
| XLM-R base | **0.948** | 0.890 |
| + ordinal + adversarial | 0.929 | 0.844 |
| + ordinal + adversarial + supcon 0.5 | 0.938 | 0.897 |
| + ordinal + adversarial + supcon 0.1 | 0.940 | 0.906 |
| + supcon 0.1 only | 0.944 | **0.914** |

- The group-contrastive loss is the component that improves transfer: +6.2 points over
  ordinal + adversarial alone and +1.6 over the baseline on unseen Portuguese.
- Ordinal + adversarial without it hurts transfer here; the baseline stays best on seen languages.
- Multilingual encoders transfer far better than char n-grams (pt: 0.27 → 0.91).
- **Chinese held out reverses the picture.**

| Model (zh held out) | Seen-language dev | Unseen zh |
|---|---|---|
| XLM-R base | **0.952** | **0.759** |
| + ordinal + adversarial + supcon 0.1 | 0.935 | 0.580 |
| + supcon 0.1 only | 0.945 | 0.606 |

  (Note: confusion counts printed by train.py are over the whole dev set; held-out-only counts
  are in the likelihood section below.) The contrastive loss helps a closely related language (pt, from
  fr/de/en) but not a distant script. Ordinal + adversarial heads hurt in both settings.

- **Arabic held out agrees with Chinese:** base **0.924** vs supcon-only 0.875 (seen 0.944 vs 0.941).

Summary of zero-shot transfer (seed 42):

| Held-out language | XLM-R base | + supcon 0.1 only | Δ |
|---|---|---|---|
| pt (Latin, related to fr/de/en) | 0.890 | **0.914** | +2.4 |
| zh (distant script) | **0.759** | 0.606 | −15.3 |
| ar (distant script) | **0.924** | 0.875 | −4.9 |
| mean | **0.858** | 0.798 | −6.0 |

**Seed check (pt held out, seed 7):** base 0.902, supcon-only 0.880. Over two seeds the pt means
are 0.896 (base) vs 0.897 (supcon-only): the +2.4 above was seed noise (seed spread ≈ ±1.5
points). With the current evidence, none of the added losses beats plain XLM-R fine-tuning on
zero-shot transfer, and every model shares one failure mode on unseen languages: human text
predicted as LLM-refined.

**Backbone probe, zh held out:** XLM-R-large (1 epoch, lr 1e-5) reaches the best seen-language
score so far (0.957) but 0.704 on unseen zh, below XLM-R-base (0.759, 2 epochs). (Its HWT → HLT
count over the whole dev set is 309.) mDeBERTa-v3-base crashed
(fp16 checkpoint weights; fixed, not yet rerun).

## Likelihood features and fusion (leave-one-language-out)

`src/likelihood.py` scores each text alone with an observer/performer pair of causal LMs
(Qwen2.5-1.5B base / Instruct, first 384 tokens): mean log-prob under each, their difference,
entropy, cross-perplexity, Binoculars ratio, burstiness, top-1 share, log-rank and length.
`src/fuse.py` fits small classifiers on dev rows of the *seen* languages and scores the dev rows
of the held-out one. XLM-R probabilities come from the base model trained without that language
(pt: seed 7).

| Held out | Likelihood only (LR) | XLM-R | XLM-R recalibrated | XLM-R + likelihood |
|---|---|---|---|---|
| pt | 0.657 | 0.902 | **0.937** | 0.933 |
| zh | 0.534 | 0.759 | 0.788 | **0.792** |
| ar | 0.571 | **0.924** | 0.888 | 0.905 |
| mean | 0.587 | 0.862 | 0.871 | **0.877** |

Held-out human texts predicted as LLM-refined (of ~320 HWT per language):

| Held out | XLM-R | recalibrated | + likelihood |
|---|---|---|---|
| pt | 63 | 43 | 45 |
| zh | **158** | 142 | 149 |
| ar | 38 | 21 | 19 |

- Unseen Chinese: half of all human texts (158/319) are called LLM-refined.
- Likelihood features alone are weak (0.53–0.66 vs 0.33 chance) at this LM size, and add only
  +0.6 points on average over recalibration, with ar going down. Single seed, n≈960 each:
  not yet a reliable gain.
- Recalibrating XLM-R on seen-language dev data is a strong, simple control (+0.9 mean) that
  any fusion result has to beat.

For the official test, es is close to pt/fr (the pt case) and ru uses a script not seen in
training (the zh/ar case), so these results bear directly on the hidden test languages.

## Rules to respect (see task page)
Only official training data (+ augmentations derived from it). No test-set training, pseudo-labels, or
cross-example comparison. Log every LLM API call if one is used for prediction.
