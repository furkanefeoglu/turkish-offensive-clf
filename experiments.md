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

## Week 3: Error analysis (dev)

Script: `uv run python -m turkish_offensive_clf.error_analysis`, which reads `results/preds/` and writes
`results/error_analysis/` (report.md, summary.json, CSVs, two figures). Main setting = BERTurk lr 2e-5,
seeds 42/43/44, threshold 0.5 unless noted.

| Question | Result | Decision |
|----------|--------|----------|
| Are errors seed noise? | 401 dev tweets are wrong in ≥1 seed, **229 (57%) in all 3 seeds** | most errors are systematic |
| Average the 3 seeds? | ensemble macro-F1 0.8354 vs 0.8344 mean of single runs | +0.001 for 3× cost → no |
| Tune the threshold? | best on dev t=0.39 (0.8354); per seed 0.21–0.38; **5-fold CV on dev: −0.004 vs t=0.5** | keep **0.5** |
| FP or FN? | seed 42: 105 FP vs 198 FN; FP rate 4.1% of NOT, **FN rate 32.3% of OFF** | recall is the weak side |
| Fewer epochs? | dev macro-F1 after epoch 1: 0.8305 (mean of seeds) vs 0.8344 after epoch 3 | note for later, cost ÷3 |

![threshold curve](results/error_analysis/threshold_curve.png)

**Slices** (seed 42; rough regex lexicons after Turkish lowercasing, see `error_analysis.py`):

| Slice | n | OFF % | FP rate (of NOT) | FN rate (of OFF) |
|-------|---|-------|------------------|------------------|
| all | 3176 | 19.3 | 4.1% | 32.3% |
| has profanity (amk, aq, sik-, orospu, …) | 119 | 93.3 | 3 of 8 | **0%** |
| no profanity | 3057 | 16.4 | 4.0% | **39.4%** |
| has insult word (salak, aptal, şerefsiz, …) | 107 | 74.8 | 25.9% | 12.5% |
| has emoji | 452 | 12.8 | 2.5% | **44.8%** |
| no emoji | 2724 | 20.4 | 4.4% | 31.0% |

`@USER` mentions, hashtags and tweet length change the error rates by only a few points.

**Manual reading** of the 50 most confident false positives and false negatives (mean prob of 3 seeds;
first-pass labels in `results/error_analysis/top_false_*_annotated.csv`):

| Error type | Category | Count / 50 | Example |
|------------|----------|-----------:|---------|
| FP | harsh criticism without insult (politics, football) | 27 | "Kesinlikle Galatasaray'a seviyesinde değil…" |
| FP | banter / slang (lan, ulen, moruk, self-mocking 😂) | 9 | "…acı çekiyor lan. Kulağımı kanattınız insafsızlar 😂" |
| FP | likely label noise (profanity, gold NOT) | 7 | "Dünya kupası bi başla amk artık ya…" |
| FP | insult word used about nobody / oneself | 4 | "…bunun adi aptallik oluyo…" |
| FP | other | 3 | |
| FN | implicit offense: sarcasm, mockery, insinuation, wishing harm | 31 | "Ne bileyim sen hastayım deyince bende veteriner okumaya karar verdim" |
| FN | likely label noise (nothing offensive visible) | 13 | "kampüse bayılıyorum çok az yaşlı var çünkü" |
| FN | slang / English code-mixing (keko, loser, fucking) | 6 | "…gerçek loserlar böyle bir kahvaltı yapar…" |

**TF-IDF (`tfidf_char_bal`) vs BERTurk seed 42**, same 3,176 dev tweets (TF-IDF retrained, macro-F1 0.7498 as in week 1):

| | true NOT | true OFF | total |
|---|---:|---:|---:|
| TF-IDF wrong, BERTurk right (fixed) | 291 | 69 | 360 |
| TF-IDF right, BERTurk wrong (broken) | 34 | 82 | 116 |
| both wrong | | | 187 |

BERTurk makes 303 errors vs 547 for TF-IDF; 187 of its 303 errors (62%) are also TF-IDF errors.

## Takeaways (week 3)
- The model has learned explicit cues well: every OFF tweet with a profanity word is caught (FN 0%),
  but **39% of OFF tweets without profanity are missed**. Most confident misses are sarcasm, mockery
  or insinuation, which need context or world knowledge.
- False positives are mostly **angry but non-insulting** tweets (politics, football) and friendly
  slang (lan, moruk). The model reads tone and strong words, not who is being attacked.
- About 1 in 5 of the most confident errors (20/100) look like **annotation noise**; e.g. untargeted
  profanity like "amk" labelled NOT, although the OffensEval guidelines count profanity as offensive.
  This caps the reachable score and makes small dev differences (±0.005) unreliable.
- Probabilities are very confident (most tweets < 0.05 or > 0.95), so moving the threshold only shifts a
  few borderline tweets: the dev curve is flat between ~0.25 and ~0.7 and CV-tuned thresholds do not
  beat 0.5. 66 true-OFF tweets sit below 0.025 and no threshold can rescue them.
- Against TF-IDF, the gain is almost all **fixed false alarms**: BERTurk corrects 291 NOT tweets that TF-IDF
  flagged, but on OFF tweets it fixes 69 and breaks 82, so it catches slightly fewer OFF tweets overall.
  Better context helps BERTurk avoid flagging harmless tweets; it does not yet help find hidden offense.
- Seed averaging and threshold tuning both give ≤0.001 → **week 4 uses the plain setting**
  (lr 2e-5, 3 epochs, threshold 0.5, 3 seeds) on the official test set, run once.

## Week 4: Official test set (run once)

**Protocol, fixed before looking at test:** the week-2 main setting, unchanged by week 3
(lr 2e-5, 3 epochs, batch 32, max_length 128, no class weight, threshold 0.5, last-epoch model),
retrained on `train` with seeds 42, 43, 44 and scored once on the official OffensEval-2020 Turkish
test set (3,528 tweets, 716 OFF = 20.3%). Week-2 models were not saved, so they are retrained; the
`final` tag keeps these files apart and their dev scores double as a reproducibility check.
TF-IDF `tfidf_char_bal` (trained on `train` only, as in week 1) is scored on the same test set.
No setting is changed after seeing these numbers.

Runs: `notebooks/04_kaggle_test.ipynb` (Kaggle, `finetune.py --tag final --eval-test --seeds 42 43 44`),
then locally `baselines.py --split test` and `test_report.py` (writes `results/test_report/`).

| Model | Seeds | Test macro-F1 | Acc | OFF P / R | Dev macro-F1 (same runs) |
|-------|-------|---------------|-----|-----------|--------------------------|
| majority | – | 0.4435 | 0.797 | 0.000 / 0.000 | 0.4466 |
| tfidf_char_bal | – | 0.7589 | 0.831 | 0.568 / 0.700 | 0.7498 |
| **BERTurk, main setting** | 42, 43, 44 | **0.8110 ± 0.0072** | 0.882 ± 0.005 | 0.728 / 0.666 | 0.8344 ± 0.0032 |
| Galileo (published best, OffensEval 2020) | – | 0.8258 | – | – | – |

Per seed (test confusion matrices from the notebook log; 95% interval = bootstrap over the 4 confusion-matrix
cells, 20,000 samples, i.e. resampling test tweets for that one run):

| Seed | Test macro-F1 | 95% interval | TN / FP / FN / TP | Dev macro-F1 |
|------|---------------|--------------|-------------------|--------------|
| 42 | 0.8114 | 0.795–0.828 | 2649 / 163 / 248 / 468 | 0.8373 |
| 43 | 0.8036 | 0.787–0.820 | 2620 / 192 / 244 / 472 | 0.8310 |
| 44 | 0.8179 | 0.801–0.834 | 2631 / 181 / 225 / 491 | 0.8349 |
| tfidf_char_bal | 0.7589 | 0.742–0.776 | 2431 / 381 / 215 / 501 | 0.7498 |

The retrained runs reproduce week 2 exactly on dev (0.8373 / 0.8310 / 0.8349). ~14.0 min per run on Kaggle T4 x2.

**Missing:** the per-tweet test predictions were lost (the Kaggle session apparently restarted after the run
and cleared `/kaggle/working` before `results.zip` was downloaded). The numbers above come from the notebook's
log. So `test_report.py` was not run: no interval for the seed mean, no test slices and no paired
BERTurk vs TF-IDF comparison. The runs were **not** repeated, to keep the test set single-use.

## Takeaways (week 4)
- On the official test set BERTurk scores **0.811 ± 0.007** macro-F1, **0.023 below its dev score** (0.834).
  The drop is mainly in false alarms: FP rate on NOT tweets goes from 4.6% (dev) to 6.4% (test), OFF precision
  0.779 → 0.728. The FN rate barely moves (31.5% → 33.4%). Without per-tweet predictions we cannot check
  whether the new false alarms are the same kind as on dev (harsh but non-insulting tweets, week 3).
- TF-IDF does **not** drop on test (0.750 dev → 0.759 test), so the test set is not simply harder for every
  model. BERTurk's lead shrinks from +0.085 on dev to **+0.052** on test; its weakest seed is still far above
  TF-IDF's 95% interval.
- Seed spread is larger on test (std 0.007 vs 0.003 on dev; 0.804–0.818), so a single-run test score can move
  by about ±0.014, and each run's own sampling interval is about ±0.016.
- The best OffensEval 2020 system (Galileo, 0.8258) is **0.015 above** our mean and above every seed, but it
  lies inside the 95% interval of seeds 42 and 44. So a single base-size BERTurk with default settings is
  close to the top of the shared task; we cannot claim it is clearly worse or equal.
- Dev was optimistic even though no epoch or threshold was picked on it, and only for BERTurk. The week-2
  setting was chosen on dev, and dev is a random 10% of the training file. The test number is the one to quote.

## Week 5: Gemini zero/few-shot and release model

**Protocol, fixed before running:** `llm_compare.py` sends Gemini (`gemini-3.7-flash`, temperature 0)
the OffensEval subtask-A definition and asks for OFF/NOT per tweet, 25 tweets per request, JSON output
with a schema. Few-shot adds 8 fixed train tweets (4 OFF, 4 NOT, seed 0). Both modes run on the full dev
set; the better one on dev macro-F1 runs **once** on test. The prompt is not edited after that.
Tweets with no valid answer count as NOT and are reported.

| Model | Split | Macro-F1 | Acc | OFF P / R | Missing answers | Notes |
|-------|-------|----------|-----|-----------|-----------------|-------|
| gemini zero-shot | dev | 0.8375 | 0.910 | 0.874 / 0.625 | 0 | 337 s, already ≈ BERTurk dev (0.834) |
| **gemini few-shot** | dev | **0.8417** | 0.912 | 0.871 / 0.638 | 0 | 370 s (225 tweets from an interrupted first run were cached) → **goes to test** |
| **gemini few-shot** | test | **0.8501** (95% CI 0.834–0.865) | 0.912 | 0.879 / 0.659 | 1 (id 3307, counted as NOT) | run once; TN/FP/FN/TP 2747 / 65 / 244 / 472 |
| BERTurk (week 4) | test | 0.8110 ± 0.0072 | 0.882 | 0.728 / 0.666 | – | reference |

**Release model:** `notebooks/05_kaggle_release.ipynb` retrains the main setting with seed 42
(`--tag release --save-model --eval-test`) and uploads it to the Hugging Face Hub. Training is
deterministic (week 4 reproduced week 2 on dev to 4 decimals), so this is the week-4 seed-42 model again;
`--eval-test` only re-creates its lost per-tweet test predictions and confirms the published model's
score. No setting is chosen from it.

| Run | Dev macro-F1 | Test macro-F1 | Same as week 4? |
|-----|--------------|---------------|-----------------|
| berturk_release seed 42 | 0.8373 | 0.8114 | **yes, identical** (test TN/FP/FN/TP 2649 / 163 / 248 / 468; 882 s on 2× T4) |

## Takeaways (week 5)
- **Gemini 3.7 Flash with 8 examples and no training beats fine-tuned BERTurk on the official test set:
  0.850 vs 0.811 ± 0.007 macro-F1** (+0.039). Its 95% interval (0.834–0.865) lies above BERTurk's mean and
  above the best OffensEval 2020 system (Galileo, 0.826). Zero-shot was already level with BERTurk on dev
  (0.8375 vs 0.8344); the 8 examples added +0.004 on dev.
- The gain comes from **precision**, not recall: OFF precision 0.879 vs 0.728 (BERTurk), recall 0.659 vs
  0.666. FP on test: 65 (Gemini) vs 163–192 (BERTurk seeds). Gemini is much better at not flagging harsh but
  non-insulting tweets, the main BERTurk error type from week 3; it misses implicit offense about as often.
- Unlike BERTurk, Gemini did **not** drop from dev to test (0.842 → 0.850), like TF-IDF.
- **Caveat: possible data contamination.** The dataset has been public since 2020, so Gemini may have seen
  these tweets (and maybe labels) during pre-training. We cannot check this. BERTurk and TF-IDF only saw the
  training split. The result shows what an off-the-shelf LLM gives on this benchmark, not proof that it
  generalises better to new Turkish tweets.
- Trade-offs: Gemini needs no GPU or labelled training set, but is paid per token (about 6.5 min per 3.5k tweets here), needs network access, and the model can change or be retired; BERTurk runs
  offline on CPU in milliseconds per tweet for free.
