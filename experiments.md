# Experiment log

All scores on the **dev** split (3,176 tweets, 19.3% OFF) unless noted. Main metric: macro-F1.
The official test set is used once, at the end (week 4).

| Date | Model | Setting | Macro-F1 | Acc | OFF P / R | Notes |
|------|-------|---------|----------|-----|-----------|-------|
| 2026-12-10 | majority | always NOT | 0.4466 | 0.807 | 0.000 / 0.000 | floor: high accuracy, useless model |
| 2026-12-10 | tfidf_word | word 1-2gram, LogReg | 0.6363 | 0.846 | 0.902 / 0.225 | very precise, misses 3/4 of OFF |
| 2026-12-10 | tfidf_word_bal | + class_weight=balanced | 0.7223 | 0.812 | 0.510 / 0.633 | recall ×2.8, precision drops |
| 2026-12-10 | tfidf_char | char_wb 2-5gram, LogReg | 0.6989 | 0.861 | 0.860 / 0.331 | char n-grams beat words |
| 2026-12-10 | **tfidf_char_bal** | + class_weight=balanced | **0.7498** | 0.828 | 0.542 / 0.698 | **best baseline** → target for BERTurk |

## Takeaways (week 1)
- Accuracy is misleading here: the majority model has 80.7% accuracy but 0.45 macro-F1.
- `class_weight="balanced"` trades OFF precision for recall and gains ~+0.05–0.09 macro-F1 for both feature types.
- Character n-grams beat word n-grams (+0.03–0.06). Likely reasons: Turkish agglutination
  (*orospu / orospuluk / orospunun* share sub-strings) and creative spelling of profanity (*aq, amk, awq, siktimin*).
- Remaining errors: ~360 false positives and ~185 false negatives on dev → to be inspected in week 3.


## Week 2: BERTurk fine-tuning (Kaggle GPU)

Base model `dbmdz/bert-base-turkish-cased`, HF `Trainer`, code in `src/turkish_offensive_clf/finetune.py`,
run via `notebooks/02_kaggle_finetune.ipynb`. Default: lr 2e-5, 3 epochs, batch 32, max_length 128,
warm-up 10%, weight decay 0.01, fp16. Score = model after the last epoch (no best-epoch picking on dev).
Mean ± std over seeds from `uv run python -m turkish_offensive_clf.summarize`.
Hardware: Kaggle GPU T4 x2, interactive session (~14.5 min per run).

| Date | Setting | Seeds | Macro-F1 | Acc | OFF P / R | Notes |
|------|---------|-------|----------|-----|-----------|-------|
| 2026-12-13 | **lr 2e-5, no class weight** | 42, 43, 44 | **0.8344 ± 0.0032** | 0.902 ± 0.003 | 0.779 / 0.685 | **main setting**, +0.085 over best baseline |
| 2026-12-13 | lr 3e-5 | 42 | 0.8332 | 0.902 | 0.789 / 0.672 | screening, within seed noise |
| 2026-12-13 | lr 5e-5 | 42 | 0.8353 | 0.903 | 0.793 / 0.675 | screening, within seed noise |
| 2026-12-13 | lr 2e-5, class_weight=balanced | 42 | 0.8345 | 0.896 | 0.724 / 0.744 | same F1, recall ↑ precision ↓ |
| 2026-12-10 | tfidf_char_bal (week 1) | – | 0.7498 | 0.828 | 0.542 / 0.698 | reference |

Per-seed macro-F1 (main setting): 0.8373 / 0.8310 / 0.8349.

## Takeaways (week 2)
- BERTurk beats the best TF-IDF baseline by **+0.085 macro-F1** (0.834 vs 0.750). The gain comes almost
  entirely from OFF **precision** (0.54 → 0.78); OFF recall stays about the same (0.70 → 0.69).
- Seed std is 0.003, so a single run can move by ~±0.006. lr 3e-5 and 5e-5 differ from 2e-5 by ≤0.001,
  well inside that noise → keep lr 2e-5.
- `class_weight="balanced"` gives the same macro-F1 but moves the operating point: OFF recall 0.685 → 0.744,
  precision 0.779 → 0.724. Which one is better depends on whether missing offensive tweets or
  false alarms cost more; a decision threshold on `prob_off` could tune this without retraining.
- Cost: ~14.5 GPU-minutes per run vs ~0.1 CPU-minutes for TF-IDF.
- Dev scores are close to the published best (~0.82), but that number is on the official **test** set,
  so the real comparison waits for week 4.