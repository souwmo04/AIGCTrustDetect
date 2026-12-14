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

## The problem we target
The training data covers only **ar, de, en, fr, pt, zh**, but the task lists 8 languages.
**Spanish and Russian have no training data**, so the test set likely checks them zero-shot.
Most errors are **human-written vs LLM-refined** (HWT vs HLT); LLM-generated text is easy (F1 ≈ 0.97).

## Novelty: "Detect the process, not the language"
Working title: *Process, Not Language: Ordinal and Language-Invariant Learning for
Multilingual Detection of LLM-Generated and LLM-Refined Text*

1. **Ordinal formulation of writing process.** The three labels are not unordered:
   HWT → HLT → LGT is increasing LLM involvement. Add an ordinal loss (CORAL-style cumulative
   logits) next to cross-entropy. Hypothesis: fewer gross HWT↔LGT errors and a better-calibrated
   HWT/HLT boundary.
2. **Language-adversarial training.** A language classifier on the encoder output, trained through
   a gradient-reversal layer, pushes the representation to drop language-specific cues and keep
   process cues. Hypothesis: better transfer to unseen languages (es, ru).
3. **Leave-one-language-out (LOLO) protocol.** Train on 5 languages, test on the 6th, for each
   language. This simulates the es/ru situation with labels we have, and is the main analysis table.
4. **Ensemble with complementary signals.** Character n-gram TF-IDF (surface/formatting cues) +
   fine-tuned encoder (semantics) + likelihood features from a small LM (Binoculars-style).
   Measure which signal transfers across languages.

Contributions for the paper: (a) the ordinal + adversarial model, (b) the LOLO analysis of what
transfers across languages, (c) an error analysis of HWT vs HLT (how much editing is detectable).

## Steps (do one by one)
- [x] 1. Data split by group, language-stratified; language guesser (train file has no `lang`)
- [x] 2. TF-IDF baseline: **0.930** Macro-F1 on dev
- [x] 3. XLM-R fine-tuning + prediction pipeline (tested end to end)
- [x] 4. Ordinal loss + language-adversarial head (`src/model.py`, flags `--ordinal --adv`)
- [x] 5. LOLO experiment scripts (`src/lolo.py` for TF-IDF, `scripts/run_lolo_encoder.sh`)
- [ ] 6. Full XLM-R baseline run (needs the GPU free; ~8 GB card)
- [ ] 7. XLM-R + ordinal, + adversarial, + both: ablation table on dev and LOLO
- [ ] 8. Likelihood features (small multilingual LM) and ensemble
- [ ] 9. Phase 1: submit best 2–3 systems, read feedback (Dec 18–23)
- [ ] 10. Phase 2: final submission (Dec 23–25)
- [ ] 11. Error analysis + paper writing (Dec 26 – Jan 9), submit by Jan 10
- [ ] 12. Reproducibility package (code, environment, exact commands) for top teams

## Rules we must respect
Only the official training set and augmentations derived from it; no external data.
No training, pseudo-labelling or statistics on test data; each test text classified alone.
If an LLM API is used for prediction, keep requests, responses and model versions.
Hand-made rules need a script that verifies them on the training set.

## Risk notes
- GPU: one 8 GB laptop GPU, currently shared with another training job. Keep encoder runs at
  base size with gradient checkpointing; run long jobs overnight.
- Translating training texts into es/ru is allowed as augmentation, but a translated human text
  is no longer purely human-written, so it would add label noise. Treat as optional experiment.
