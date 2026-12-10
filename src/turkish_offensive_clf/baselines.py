"""Week-1 baselines on the dev split: majority class and TF-IDF + LogisticRegression.

Run:  uv run python -m turkish_offensive_clf.baselines
"""
import time
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from turkish_offensive_clf.evaluate import evaluate

DATA = Path("data/processed")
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
    train = pd.read_parquet(DATA / "train.parquet")
    dev = pd.read_parquet(DATA / "dev.parquet")

    # 1) Majority class: the floor every real model must beat.
    dummy = DummyClassifier(strategy="most_frequent").fit(train["text"], train["label"])
    evaluate(dev["label"], dummy.predict(dev["text"]), "majority")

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
            dev["label"],
            model.predict(dev["text"]),
            name,
            extra={"vectorizer": {k: str(v) for k, v in vec_kwargs.items()},
                   "class_weight": class_weight,
                   "train_seconds": round(train_sec, 1)},
        )


if __name__ == "__main__":
    main()
