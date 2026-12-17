# Plan: AIGCTrustDetect @ COLING 2027, Task 1

## Time left (as of Dec 14, 2026)
| Milestone | Date | Days left |
|---|---|---|
| Phase 1 evaluation (scores shown) | Dec 18–23 | 4 |
| Phase 2 evaluation (final ranking) | Dec 23–25 | 9 |
| Leaderboard + call for system papers | Dec 30 | 16 |
| **System paper deadline (OpenReview, AoE)** | **Jan 10, 2027** | **27** |
| Notification | Feb 10, 2027 | |

All shared-task dates are tentative; check the task page.

## What the data tells us (our findings so far)
1. **Two of eight languages are unseen.** Training covers ar, de, en, fr, pt, zh only;
   Spanish and Russian have no training data, so the test set checks them zero-shot.
2. **Surface models do not transfer.** Char TF-IDF: 0.930 Macro-F1 in-language, but
   **0.461 mean** when the test language is left out of training (pt 0.27, zh 0.31: near chance).
3. **The hard pair is HWT vs HLT.** LGT is easy (F1 0.97); most errors are human vs refined.
4. **Each training group shares one source text.** HWT and HLT in a group have the same content and
   differ only in the writing process. A model can therefore win on content/topic cues in training
   without learning the process. We can exploit this structure as a controlled experiment.

## Method: PROCESS-detector (our own pipeline)
Working title: *Process, Not Content, Not Language: Disentangled Learning for Multilingual
Detection of LLM-Generated and LLM-Refined Text*

Idea: the label is a property of the **writing process**, so the representation should keep process
information and drop two confounds: **content** (topic of the source text) and **language**.
One mechanism per confound, plus structure on the label itself:

| Component | Removes / adds | How |
|---|---|---|
| **Group-contrastive loss** (new) | removes content | Batches hold whole groups. Supervised contrastive loss: same-label texts from *different* groups are positives; same-group texts with *different* labels (same content!) are hard negatives. The only way to separate them is the process. |
| **Language-adversarial head** | removes language | Language classifier through gradient reversal (DANN). Target: zero-shot es/ru. |
| **Ordinal head** | adds label structure | HWT < HLT < LGT = increasing LLM involvement; CORAL cumulative logits next to cross-entropy. |
| **Likelihood features** | language-agnostic signal | Per-text token log-prob / entropy / rank statistics from a small multilingual LM, fused in the ensemble. |
| **Stacked ensemble** | accuracy | Encoder(s) + TF-IDF + likelihood features, combined by logistic regression fit on dev. |

Paper contributions:
1. A disentangled training recipe (content-contrastive + language-adversarial + ordinal) that is
   new for this task and cheap (no extra data, one encoder).
2. A **leave-one-language-out (LOLO)** study showing which signals transfer to unseen languages.
3. Analysis of the HWT/HLT boundary: confusions vs. how much the LLM edited (edit distance between
   HWT and HLT in each group, available in training data).

## Experiments (tables for the paper)
| Table | Content | Status |
|---|---|---|
| T1 main dev results | TF-IDF, XLM-R, + each component, full model, ensemble | TF-IDF 0.930, XLM-R 0.942, +ord+adv 0.943 |
| T2 ablation | full model minus one component at a time | to do |
| T3 LOLO | TF-IDF vs XLM-R vs ours, 6 held-out languages | TF-IDF 0.461, XLM-R 0.861, recal 0.901, + lik 0.901 |
| T4 official | Phase 1 / Phase 2 scores, rank | Dec 18–25 |
| F1 figure | per-class F1 vs edit distance of HLT from HWT | to do |

## Steps (one by one)
- [x] 1. Data split by group, language-stratified; language guesser
- [x] 2. TF-IDF baseline: **0.930** dev Macro-F1
- [x] 3. XLM-R fine-tuning + prediction pipeline
- [x] 4. Ordinal + language-adversarial heads (`--ordinal --adv`)
- [x] 5. LOLO scripts; TF-IDF LOLO = **0.461** mean
- [x] 6. Kaggle setup (T4 x2, fp16), both XLM-R runs launched
- [x] 7. Group-contrastive loss + group batch sampler (`--supcon`)
- [x] 8. Kaggle results: XLM-R base **0.942**, + ordinal + adversarial **0.943** (gross errors 17 → 7)
- [x] 8b. LOLO pt: XLM-R base **0.890** vs full model **0.897** zero-shot (seen: 0.948 vs 0.938)
- [x] 8c. Ablation on LOLO pt: ord+adv alone 0.844; + supcon 0.5 0.897; + supcon 0.1 **0.906** (base 0.890)
- [x] 8d. LOLO zh: base **0.759** vs full 0.580: the full model does NOT transfer to Chinese
- [x] 8d2. supcon-only: pt **0.914** (best), zh 0.606 (base 0.759 still best). Ord/adv heads hurt both.
- [x] 8f. LOLO ar: base **0.924** vs supcon-only 0.875. Base wins on both distant scripts.
- [x] 8g. Seed 7, pt held out: base 0.902 vs supcon-only 0.880 → 2-seed means 0.896 vs 0.897. No real gain.
- [x] 8i. Backbone probe, LOLO zh: XLM-R-large 1 ep: seen 0.957, zh 0.704 (base 0.759). mDeBERTa crashed (fp16 weights; fixed).
- [x] 9a. Likelihood features (Qwen2.5-1.5B pair) + LOLO fusion: mean 0.877 vs recal 0.871 vs xlmr 0.862; ar down.
- [x] 9b. All 6 languages held out (XLM-R base): mean **0.861**; recalibrated on seen-language dev **0.901**;
      + likelihood 1.5B 0.901, + likelihood 3B 0.898. Recalibration is the gain (HWT→HLT en 122→69, zh 124→80);
      likelihood features add nothing; bigger LM no better; only delta_lp is informative; n_tok hurts.
- [x] 9c. Seed 13, all 6 LOLO models: xlmr 0.846, recal **0.884**, + lik 0.883, + lik without n_tok 0.888.
      2-seed means: xlmr 0.854, recal 0.892, lik without n_tok **0.897** (+0.5 on both seeds; small).
      zh zero-shot unstable (0.79 vs 0.59); same-seed runs differ by up to 3 points (pt).
- [x] 9d. Final system = XLM-R (all 6 languages, seeds 42 + 13) + LR recalibration fit on dev.
      Trained on Kaggle (notebook aigctrustdetect-final, Version 2, 78 min): dev F1 s42 0.942,
      s13 0.947, seed average 0.946; recal fit on other 5 languages 0.946-0.975 per language.
      Output final/ (2.2 GB): s42, s13, recal.joblib. Local RTX 4060 pipeline check passed (7 min).
      Likelihood features left out for Phase 1 (optional, +0.5 within noise).
- [ ] 8h. Rethink the method for distant scripts (every variant turns unseen HWT into HLT):
      likelihood / perplexity features from a multilingual LM, script-agnostic signals
- [ ] 8e. supcon-only (no ord/adv) on LOLO pt, and 2 more seeds for the key comparisons
- [ ] 9. Ablation runs on Kaggle: +supcon, full model; then XLM-R-large for accuracy
- [ ] 10. LOLO for XLM-R base vs full model (3 hardest languages first: pt, zh, ar)
- [ ] 11. Likelihood features + stacked ensemble
- [ ] 12. Phase 1 (Dec 18–23): submit 2–3 best systems, compare with dev
- [ ] 13. Phase 2 (Dec 23–25): final submission with the best Phase 1 system
- [ ] 14. Paper (Dec 26 – Jan 9): ACL template, 8 pages, Limitations, checklist; submit by Jan 10
- [ ] 15. Reproducibility package for top teams

## Compute budget
- Kaggle account fahimfsouwmik: 30 GPU h/week (T4 x2), interactive sessions only (account too new
  for background "Save Version" runs), keep browser and PC awake. One XLM-R-base run (2 epochs)
  ≈ 70 min per T4; two runs in parallel.
- Phase 1 test arrives Dec 18: retrain the chosen config and predict in the same session
  (interactive session files are lost when it ends).
- Local RTX 4060 8 GB is busy with another project; use it only for CPU work and smoke tests.

## Rules we must respect
Only the official training set and augmentations derived from it; no external data.
No training, pseudo-labelling or statistics on test data; each test text classified alone.
Group structure is used only in training (test files have no groups). Likelihood features use a
public pretrained LM applied to one text at a time (no external data, no retrieval).
If an LLM API is used for prediction, keep requests, responses and model versions.
