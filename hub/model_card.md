---
language: tr
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: dbmdz/bert-base-turkish-cased
datasets:
  - coltekin/offenseval2020_tr
metrics:
  - f1
tags:
  - offensive-language
  - hate-speech
  - turkish
  - bert
model-index:
  - name: berturk-offensive-tr
    results:
      - task:
          type: text-classification
          name: Offensive language identification (OffensEval 2020 subtask A)
        dataset:
          name: OffensEval 2020 Turkish
          type: coltekin/offenseval2020_tr
          split: test
        metrics:
          - type: f1
            name: Macro-F1
            value: 0.8114
---

# BERTurk fine-tuned for Turkish offensive language detection

Labels a Turkish tweet as **OFF** (offensive) or **NOT** (not offensive). Fine-tuned from
[`dbmdz/bert-base-turkish-cased`](https://huggingface.co/dbmdz/bert-base-turkish-cased) on the
[OffensEval 2020 Turkish](https://huggingface.co/datasets/coltekin/offenseval2020_tr) training data.

Code, experiment log and error analysis: [github.com/furkanefeoglu/turkish-offensive-clf](https://github.com/furkanefeoglu/turkish-offensive-clf)

## Use

```python
from transformers import pipeline

clf = pipeline("text-classification", model="HF_USER/berturk-offensive-tr")
clf("@USER bu konuda sana katılmıyorum ama saygı duyuyorum")
# [{'label': 'NOT', 'score': 0.99...}]
```

## Results (official OffensEval 2020 Turkish test set, 3,528 tweets)

| Model | Test macro-F1 |
|-------|---------------|
| TF-IDF char n-grams + logistic regression | 0.759 |
| **This model (seed 42)** | **0.811** (95% bootstrap interval 0.795–0.828) |
| Same setting, mean of 3 seeds | 0.811 ± 0.007 |
| Best OffensEval 2020 system (Galileo) | 0.826 |

## Training

lr 2e-5, 3 epochs, batch 32, max length 128, warm-up 10%, weight decay 0.01, fp16, seed 42, Hugging Face
`Trainer` on 2× T4 (Kaggle), about 14 minutes. Trained on 28,580 tweets (90% of the official training
file); the other 10% was the dev set. Decision threshold 0.5 on P(OFF).

## Limitations

- Catches explicit profanity well, but misses about 4 in 10 offensive tweets that contain no profanity
  (sarcasm, mockery, insinuation).
- Flags angry but non-insulting tweets (politics, football) and friendly slang (*lan, moruk*) too often.
- Trained on 2019-era Turkish tweets; the labels contain noise. Not suitable for automated moderation
  decisions without human review.

## Citation

Çöltekin, Ç. (2020). A Corpus of Turkish Offensive Language on Social Media. LREC 2020.
