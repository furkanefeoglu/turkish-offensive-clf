# Turkish Offensive Language Detection: BERTurk vs TF-IDF

Binary classification of Turkish tweets as **offensive (OFF)** or **not offensive (NOT)** on the
[OffensEval 2020 Turkish dataset](https://huggingface.co/datasets/coltekin/offenseval2020_tr)
(SemEval-2020 Task 12, subtask A). I compare a fine-tuned Turkish BERT (BERTurk) with TF-IDF baselines,
report results on the official test set with seed variance and bootstrap intervals, and analyse where
the model still fails.

## Results (official test set, 3,528 tweets, 20.3% OFF)

| Model | Test macro-F1 | OFF precision / recall | Dev macro-F1 |
|-------|---------------|------------------------|--------------|
| Majority class | 0.444 | 0.000 / 0.000 | 0.447 |
| TF-IDF char 2-5 gram + LogReg (balanced) | 0.759 | 0.568 / 0.700 | 0.750 |
| **BERTurk, fine-tuned (mean ± std, 3 seeds)** | **0.811 ± 0.007** | 0.728 / 0.666 | 0.834 ± 0.003 |
| Best system in OffensEval 2020 (Galileo) | 0.826 | – | – |

- BERTurk beats the strongest TF-IDF baseline by **+0.052 macro-F1** on test. Its weakest seed is above
  the TF-IDF 95% bootstrap interval.
- A single base-size BERTurk with default hyperparameters is **0.015 below the shared-task winner**; the
  winner's score lies inside the 95% interval of two of the three seeds.
- The test set was used **once**, with a protocol fixed before looking at it (see
  [experiments.md](experiments.md#week-4-official-test-set-run-once)).

## What the model gets wrong (dev error analysis)

- **Explicit vs implicit offense.** Every OFF tweet containing a profanity word is caught, but **39% of
  OFF tweets without profanity are missed**. Most confident misses are sarcasm, mockery or insinuation.
- **False alarms** are mostly angry but non-insulting tweets (politics, football) and friendly slang
  (*lan, moruk*). The model reads tone and strong words more than who is being attacked.
- **Label noise.** About 20 of the 100 most confident errors look mislabelled (for example untargeted
  *amk* labelled NOT), which limits how much small dev differences mean.
- **Threshold tuning and seed ensembling** each change dev macro-F1 by ≤ 0.001, so the final model uses
  threshold 0.5 and single runs.
- Against TF-IDF, BERTurk mainly **fixes false alarms** (291 NOT tweets corrected); on OFF tweets it fixes
  69 and breaks 82.

Full tables, slices and manually labelled error categories: [experiments.md](experiments.md) and
[results/error_analysis/report.md](results/error_analysis/report.md).

![Dev macro-F1 vs decision threshold](results/error_analysis/threshold_curve.png)

## Method

- **Data.** `coltekin/offenseval2020_tr`; the official train file is split 90/10 (stratified, seed 42)
  into train (28,580) and dev (3,176). The official test set (3,528) is the final hold-out.
- **Metric.** Macro-F1 (the shared-task metric). Accuracy is misleading here: always predicting NOT gives
  80% accuracy.
- **Baselines.** Majority class; TF-IDF word 1-2 grams and char_wb 2-5 grams with logistic regression,
  with and without `class_weight="balanced"`.
- **BERTurk.** `dbmdz/bert-base-turkish-cased`, Hugging Face `Trainer`, lr 2e-5, 3 epochs, batch 32,
  max length 128, warm-up 10%, fp16, model after the last epoch (no early stopping on dev). Trained on
  Kaggle (2× T4, about 14 minutes per run), seeds 42, 43, 44. Learning rates 3e-5 / 5e-5 and class
  weighting were screened on dev and fell within seed noise.
- **Uncertainty.** Mean ± std over 3 seeds; 95% bootstrap intervals (20,000 resamples) per run.

## Repository layout

```
src/turkish_offensive_clf/
  data.py            download + train/dev split -> data/processed/*.parquet
  evaluate.py        one shared evaluate() used by every model -> results/<name>_<split>.json
  baselines.py       majority + TF-IDF baselines (--split dev|test)
  finetune.py        BERTurk fine-tuning (HF Trainer), runs on Kaggle/Colab GPU
  summarize.py       mean ± std over seeds as a markdown table
  error_analysis.py  seeds overlap, threshold curve, slices, FP/FN lists
  test_report.py     test-set report from saved predictions
notebooks/           01 EDA, 02 Kaggle fine-tuning, 04 Kaggle test run
results/             metrics JSON, dev predictions, error analysis outputs
experiments.md       full experiment log with decisions and takeaways
```

## Reproduce

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m turkish_offensive_clf.data                    # download + split
uv run python -m turkish_offensive_clf.baselines               # TF-IDF baselines on dev
uv run python -m turkish_offensive_clf.baselines --split test  # ... and on test
uv run python -m turkish_offensive_clf.summarize               # BERTurk mean ± std from results/
uv run python -m turkish_offensive_clf.error_analysis          # writes results/error_analysis/
uv run pytest                                                  # unit tests
```

BERTurk fine-tuning needs a GPU: upload `data/processed/*.parquet` as a Kaggle dataset and run
`notebooks/02_kaggle_finetune.ipynb` (dev) or `notebooks/04_kaggle_test.ipynb` (final test run).

## Limitations

- Per-tweet **test** predictions were lost when the Kaggle session restarted, so test numbers come from
  the run logs (confusion matrices) and there is no test-set slice analysis. The runs were not repeated,
  to keep the test set single-use.
- Dev scores were optimistic for BERTurk (0.834 dev vs 0.811 test) but not for TF-IDF.
- Only one base-size model with default settings; no domain-adaptive pre-training or larger models.

## Citation

Çöltekin, Ç. (2020). *A Corpus of Turkish Offensive Language on Social Media.* LREC 2020.
Zampieri et al. (2020). *SemEval-2020 Task 12: Multilingual Offensive Language Identification in Social
Media (OffensEval 2020).*
