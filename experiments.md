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

| Date | Setting | Seeds | Macro-F1 | Acc | OFF P / R | Notes |
|------|---------|-------|----------|-----|-----------|-------|
| | | | | | | |
