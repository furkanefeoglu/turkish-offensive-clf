"""Week-1 baselines on the dev split: majority class and TF-IDF + LogisticRegression.

Run:  uv run python -m turkish_offensive_clf.baselines
Week 4 (official test set, run once; models are still trained on train only):
      uv run python -m turkish_offensive_clf.baselines --split test
"""
import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from turkish_offensive_clf.evaluate import evaluate

DATA = Path("data/processed")
PREDS_DIR = Path("results/preds")
KEEP_PREDS = "tfidf_char_bal"  # best baseline: keep its per-tweet probabilities on test (week 4)
SEED = 42


def turkish_lower(text: str) -> str:
    """Python's .lower() breaks Turkish I/İ, so map them first."""
    return text.replace("I", "ı").replace("İ", "i").lower()


# name -> (vectorizer kwargs, class_weight)
TFIDF_CONFIGS = {
    "tfidf_word": (dict(analyzer="word", ngram_range=(1, 2), min_df=2), None),
    "tfidf_word_bal": (dict(analyzer="word", ngram_range=(1, 2), min_df=2), "balanced"),
    "tfidf_char": (dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2), None),
    "tfidf_char_bal": (dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2), "balanced"),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    split = p.parse_args().split

    train = pd.read_parquet(DATA / "train.parquet")
    eval_df = pd.read_parquet(DATA / f"{split}.parquet")  # dev (default) or test

    # 1) Majority class: the floor every real model must beat.
    dummy = DummyClassifier(strategy="most_frequent").fit(train["text"], train["label"])
    evaluate(eval_df["label"], dummy.predict(eval_df["text"]), "majority", split)

    # 2) TF-IDF + LogisticRegression variants.
    for name, (vec_kwargs, class_weight) in TFIDF_CONFIGS.items():
        model = make_pipeline(
            TfidfVectorizer(preprocessor=turkish_lower, sublinear_tf=True, **vec_kwargs),
            LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=SEED),
        )
        start = time.perf_counter()
        model.fit(train["text"], train["label"])
        train_sec = time.perf_counter() - start
        evaluate(
            eval_df["label"],
            model.predict(eval_df["text"]),
            name,
            split,
            extra={"vectorizer": {k: str(v) for k, v in vec_kwargs.items()},
                   "class_weight": class_weight,
                   "train_seconds": round(train_sec, 1)},
        )
        if split == "test" and name == KEEP_PREDS:
            PREDS_DIR.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({
                "text": eval_df["text"], "label": eval_df["label"],
                "prob_off": model.predict_proba(eval_df["text"])[:, 1].round(4),
                "pred": model.predict(eval_df["text"]),
            }).to_parquet(PREDS_DIR / f"{name}_test.parquet", index=False)


if __name__ == "__main__":
    main()
