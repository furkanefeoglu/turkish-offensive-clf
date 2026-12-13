# Error analysis (dev, BERTurk lr 2e-5, seeds 42/43/44)

## Seeds
```json
{
  "per_seed_macro_f1": {
    "42": 0.8373,
    "43": 0.831,
    "44": 0.8349
  },
  "ensemble_macro_f1": 0.8354,
  "seeds_wrong_distribution": {
    "0": 2775,
    "1": 94,
    "2": 78,
    "3": 229
  },
  "errors_in_any_seed": 401,
  "errors_in_all_seeds": 229,
  "share_stable": 0.571
}
```

## Threshold on prob_off
```json
{
  "macro_f1_at_0.5_mean": 0.8344,
  "best_threshold_mean_curve": 0.39,
  "macro_f1_at_best_mean": 0.8354,
  "best_threshold_per_seed": {
    "42": 0.38,
    "43": 0.21,
    "44": 0.36
  },
  "cv_gain_over_0.5_per_seed": {
    "42": 0.0002,
    "43": -0.0062,
    "44": -0.0056
  },
  "cv_gain_over_0.5_mean": -0.0038
}
```
![](threshold_curve.png)
![](prob_histogram.png)

## Slices (seed 42, threshold 0.5)
| slice | n | OFF % | FP rate (of NOT) % | FN rate (of OFF) % | macro-F1 |
|---|---|---|---|---|---|
| all | 3176 | 19.3 | 4.1 | 32.3 | 0.837 |
| has_profanity | 119 | 93.3 | 37.5 | 0.0 | 0.878 |
| no_profanity | 3057 | 16.4 | 4.0 | 39.4 | 0.806 |
| has_insult | 107 | 74.8 | 25.9 | 12.5 | 0.797 |
| no_insult | 3069 | 17.4 | 3.9 | 35.3 | 0.826 |
| has_user | 1491 | 22.1 | 4.7 | 33.4 | 0.829 |
| no_user | 1685 | 16.9 | 3.6 | 31.0 | 0.846 |
| has_hashtag | 304 | 16.4 | 4.3 | 34.0 | 0.824 |
| no_hashtag | 2872 | 19.6 | 4.1 | 32.1 | 0.838 |
| has_emoji | 452 | 12.8 | 2.5 | 44.8 | 0.798 |
| no_emoji | 2724 | 20.4 | 4.4 | 31.0 | 0.841 |
| words ≤8 | 836 | 12.9 | 2.6 | 31.5 | 0.85 |
| words 9-15 | 1200 | 16.2 | 3.6 | 35.6 | 0.826 |
| words 16-25 | 659 | 24.7 | 6.0 | 29.4 | 0.835 |
| words >25 | 481 | 30.8 | 6.0 | 31.8 | 0.827 |

## Categories in top_false_positives_annotated.csv
| category | count |
|---|---|
| harsh_criticism | 27 |
| banter_slang | 9 |
| likely_label_noise | 7 |
| insult_word_not_offensive | 4 |
| other | 3 |

## Categories in top_false_negatives_annotated.csv
| category | count |
|---|---|
| implicit_or_sarcastic | 31 |
| likely_label_noise | 13 |
| slang_or_codemix | 6 |

## TF-IDF (tfidf_char_bal) vs BERTurk seed 42
```json
{
  "tfidf_macro_f1_check": 0.7498,
  "both_wrong": 187,
  "only_tfidf_wrong (BERTurk fixes)": 360,
  "only_berturk_wrong (BERTurk breaks)": 116,
  "fixed_true_NOT": 291,
  "broken_true_NOT": 34,
  "fixed_true_OFF": 69,
  "broken_true_OFF": 82
}
```