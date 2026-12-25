# FENRIX at AIGCTrustDetect @ COLING 2027, Task 1

Three-way detection of human-written (0, HWT), LLM-generated (1, LGT) and human-written then LLM-refined
(2, HLT) text in eight languages. Task page:
https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1

**Technical report:** [report/technical_report.pdf](report/technical_report.pdf)

## Submitted system (Phase 2)
An equal-weight average of three QLoRA sequence classifiers, trained only on the official training data:

| Model | Base | Training groups | LoRA rank | Seed |
|---|---|---|---|---|
| A | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 8,000 | 16 | 42 |
| B | Qwen/Qwen3.5-4B | the other 9,282 | 16 | 13 |
| C | [Qwen/Qwen3.5-9B-Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base) | the same 8,000 as A | 8 | 42 |

Each model scores a text on its first 512 tokens (w1) and as the mean over up to three 512-token windows (w3).
`P = 1/2 mean(A_w1, B_w1, A_w3, B_w3) + 1/2 mean(C_w1, C_w3)`, then argmax. Each text is scored on its own.

| System | Dev Macro-F1 | Phase 1 test Macro-F1 |
|---|---|---|
| A, w1 | 0.9793 | 0.9611 |
| A + B, w1 and w3 | 0.9817 | 0.9641 |
| C, w1 and w3 | 0.9793 (w1 only) | 0.9697 |
| **A + B + C (submitted)** | 0.9811 (C with w1 only) | **0.9734** |

## Setup
Python 3.12 and an NVIDIA GPU with 8 GB or more (we used an RTX 4060 laptop GPU).
```
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Reproduce the submission
```
bash scripts/reproduce.sh
```
This downloads the [official data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases)
(not redistributed here), builds the group-level split, trains A, B and C, predicts the Phase 2 test set and writes
`submissions/p2-9b4b.zip`. Finished steps are skipped on a rerun. To use local copies of the base models, set
`M4=/path/to/Qwen3.5-4B M9=/path/to/Qwen3.5-9B-Base`. Training C alone took 13.5 hours on our GPU.
GPU training is not bit-for-bit deterministic, so a retrained system may differ slightly.

Main files:
- `src/data.py`: official data to train/dev split (by group)
- `src/train_llm.py`: QLoRA training and prediction
- `src/build_submission.py`: averaging, ZIP building and format checks
- `scripts/run_phase2.sh`: the exact prediction commands we ran
- `src/analysis_errors.py`, `scripts/run_lolo_llm.sh`, `scripts/run_specialist.sh`, `src/cascade.py`: analyses in the report

---

# Earlier work: encoder system (Phase 1, first submission)
The sections below document the XLM-R system and experiments that came before the LLM classifiers.
They are not part of the Phase 2 submission.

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
bash scripts/kaggle_run.sh final       # on Kaggle: submission system (2 seeds + recalibration) -> final/
bash scripts/kaggle_run.sh predict data/testp1.json submissions/p1/prediction.json final  # test day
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
| XLM-R base (run of Dec 15) | 0.905 | 0.904 | 0.812 | 0.878 | 0.878 | 0.788 | 0.861 |
| XLM-R base, recalibrated on seen-language dev | 0.883 | 0.915 | 0.914 | 0.924 | 0.925 | 0.844 | **0.901** |
| Full model (ord + adv + supcon 0.1), earlier runs | | | | | 0.906 | 0.580 | |

Run-to-run spread is large: earlier XLM-R base runs gave pt 0.890 / 0.902, zh 0.759, ar 0.924
against 0.878, 0.788 and 0.905 here, so differences under ~2 points are not reliable.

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

## Likelihood features and fusion (leave-one-language-out, all 6 languages)

`src/likelihood.py` scores each text alone with an observer/performer pair of causal LMs
(Qwen2.5 base / Instruct, first 384 tokens): mean log-prob under each, their difference,
entropy, cross-perplexity, Binoculars ratio, burstiness, top-1 share, log-rank and length.
`src/fuse.py` fits logistic regression on dev rows of the five *seen* languages and scores the
dev rows of the held-out one. XLM-R probabilities come from the base model trained without that
language. "Recalibrated" = the same LR on XLM-R log-probs only (no likelihood features).

| Held out | Lik. 1.5B | Lik. 3B | XLM-R | XLM-R recalibrated | + lik. 1.5B | + lik. 3B |
|---|---|---|---|---|---|---|
| ar | 0.571 | 0.580 | **0.905** | 0.883 | 0.897 | 0.879 |
| de | 0.451 | 0.486 | 0.904 | **0.915** | 0.912 | 0.907 |
| en | 0.594 | 0.577 | 0.812 | **0.914** | 0.885 | 0.890 |
| fr | 0.603 | 0.582 | 0.878 | 0.924 | **0.927** | 0.926 |
| pt | 0.657 | 0.622 | 0.878 | 0.925 | 0.928 | **0.933** |
| zh | 0.534 | 0.460 | 0.788 | 0.844 | **0.858** | 0.851 |
| mean | 0.568 | 0.551 | 0.861 | 0.901 | **0.901** | 0.898 |

Held-out human texts predicted as LLM-refined (of ~320 HWT per language):

| Held out | XLM-R | recalibrated | + lik. 1.5B | + lik. 3B |
|---|---|---|---|---|
| ar | 64 | 27 | 26 | 27 |
| de | 49 | 51 | 52 | 54 |
| en | **122** | 69 | 95 | 89 |
| fr | 92 | 52 | 49 | 52 |
| pt | 62 | 54 | 50 | 46 |
| zh | **124** | 80 | 80 | 80 |

Per likelihood feature, mean held-out F1 (1.5B / 3B): the feature alone, and the fused system
with that feature removed (full fused system: 0.901 / 0.898).

| Feature | alone | fused without it |
|---|---|---|
| obs_lp | 0.443 / 0.451 | 0.902 / 0.897 |
| perf_lp | 0.460 / 0.462 | 0.901 / 0.898 |
| delta_lp | **0.565 / 0.551** | 0.899 / 0.897 |
| obs_ent | 0.431 / 0.451 | 0.901 / 0.898 |
| xent | 0.442 / 0.429 | 0.901 / 0.897 |
| bino | 0.309 / 0.327 | 0.900 / 0.898 |
| lp_std | 0.445 / 0.457 | 0.900 / 0.898 |
| top1 | 0.401 / 0.406 | 0.900 / 0.898 |
| log_rank | 0.447 / 0.453 | 0.899 / 0.895 |
| n_tok | 0.200 / 0.200 | **0.906 / 0.902** |

- **Recalibration is the real gain: +4.0 points mean (0.861 → 0.901)**, almost all of it by
  fixing the shared failure mode (unseen human text called LLM-refined): en 122 → 69,
  fr 92 → 52, zh 124 → 80, ar 64 → 27. It costs nothing at test time and uses only official dev
  data. It hurts ar slightly (0.905 → 0.883).
- **Likelihood features add nothing on average** (1.5B: +0.0, 3B: −0.3). A 2× larger LM pair
  does not help. They help zh and pt by about 1 point but hurt en by about 3.
- The observer−performer log-prob gap (`delta_lp`) is the only feature well above chance on its
  own; Binoculars is weak here (0.31–0.33, near chance for 3 classes).
- Text length (`n_tok`) hurts transfer: removing it gives the best fused mean (0.906). This was
  chosen after seeing held-out scores, so it needs confirming on another seed before use.
- Single XLM-R seed per held-out language, n ≈ 960 each.

**Second seed (seed 13, all 6 LOLO models retrained, 1.5B likelihood features).**
Numbers are taken from the Kaggle run log. The session has no persistence, so the result
JSON was not kept.

| Held out | XLM-R | recalibrated | + lik. 1.5B | HWT→HLT (XLM-R / recal / fused) |
|---|---|---|---|---|
| ar | 0.927 | 0.905 | 0.924 | 37 / 29 / 26 |
| de | 0.846 | 0.882 | 0.884 | 116 / 86 / 87 |
| en | 0.888 | **0.940** | 0.903 | 89 / 52 / 87 |
| fr | 0.918 | 0.936 | 0.935 | 49 / 33 / 33 |
| pt | 0.914 | 0.933 | 0.932 | 54 / 36 / 36 |
| zh | 0.586 | 0.706 | 0.718 | 229 / 210 / 213 |
| mean | 0.846 | **0.884** | 0.883 | |

Fused without `n_tok`: 0.888 (seed 13). Every other feature, when removed, gives 0.880–0.884.

Two-seed means (seeds 42 and 13):

| System | seed 42 | seed 13 | mean |
|---|---|---|---|
| XLM-R zero-shot | 0.861 | 0.846 | 0.854 |
| + LR recalibration | 0.901 | 0.884 | **0.892** |
| + recalibration + lik. 1.5B | 0.901 | 0.883 | 0.892 |
| + recalibration + lik. 1.5B without `n_tok` | 0.906 | 0.888 | **0.897** |

- Recalibration again gives about +4 points (+3.8 on seed 13). It is the robust part of the system.
- Likelihood features with all 10 inputs add nothing on either seed (+0.0 / −0.1).
- Removing `n_tok` gives +0.5 over recalibration on both seeds (+0.5 / +0.4). The direction holds,
  but the gain is small next to the seed spread.
- **zh is unstable:** XLM-R zero-shot zh was 0.788 (seed 42) and 0.586 (seed 13); two other seed-13
  runs gave 0.60 and 0.59. When zh fails, unseen Chinese human text is called LLM-refined
  (229 of 319). Recalibration only partly fixes this (0.706).
- Training is not bit-for-bit reproducible on Kaggle T4s. The same seed gave pt 0.883 in one run
  and 0.914 in another, so single-run differences under about 2 points should not be read as real.

For the official test, es is close to pt/fr (the pt case) and ru uses a script not seen in
training (the zh/ar case), so these results bear directly on the hidden test languages.

## Submission system (Phase 1)
XLM-R base trained on all six languages with seeds 42 and 13, probabilities averaged, then a logistic
regression on log-probabilities fit on the dev set to correct the HWT->HLT bias.

| dev (5754 rows) | ar | de | en | fr | pt | zh | all |
|---|---|---|---|---|---|---|---|
| seed average, raw | 0.952 | 0.923 | 0.967 | 0.936 | 0.950 | 0.951 | 0.946 |
| + recal (fit on the other 5 languages) | 0.968 | 0.946 | 0.975 | 0.951 | 0.969 | 0.961 | |

Dev was also used for checkpoint selection, so these are optimistic; the LOLO numbers above are the
honest estimate for unseen languages (es, ru). Recalibration cuts HWT->HLT errors from 209 to about 100.

## Rules to respect (see task page)
Only official training data (+ augmentations derived from it). No test-set training, pseudo-labels, or
cross-example comparison. Log every LLM API call if one is used for prediction.
