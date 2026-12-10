"""Download OffensEval-TR 2020, split train into train/dev, save as parquet."""
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

DATASET_ID = "coltekin/offenseval2020_tr"
REVISION = "refs/convert/parquet"  # script-free parquet copy on the Hub
TEXT_COL = "tweet"
LABEL_COL = "subtask_a"   # ClassLabel(names=['NOT', 'OFF'])
DEV_SIZE = 0.10
SEED = 42
OUT_DIR = Path("data/processed")


def to_frame(split) -> pd.DataFrame:
    """Turn a HF split into a DataFrame with columns: text, label (0/1)."""
    names = split.features[LABEL_COL].names  # ['NOT', 'OFF']
    off_id = names.index("OFF")
    df = split.to_pandas()
    return pd.DataFrame({
        "text": df[TEXT_COL],
        "label": (df[LABEL_COL] == off_id).astype(int),  # 1 = offensive
    })


def main() -> None:
    ds = load_dataset(DATASET_ID, revision=REVISION)
    full_train = to_frame(ds["train"])
    test = to_frame(ds["test"])

    train, dev = train_test_split(
        full_train,
        test_size=DEV_SIZE,
        stratify=full_train["label"],  # keep the OFF ratio the same in both
        random_state=SEED,             # same split every run
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in [("train", train), ("dev", dev), ("test", test)]:
        df.reset_index(drop=True).to_parquet(OUT_DIR / f"{name}.parquet")
        print(f"{name:5s} n={len(df):6d}  OFF ratio={df['label'].mean():.3f}")


if __name__ == "__main__":
    main()
