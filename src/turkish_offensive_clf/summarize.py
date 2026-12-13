"""Group fine-tuning runs by setting and report mean ± std over seeds (dev split).

Why: one fine-tuning run can be lucky or unlucky (random init of the classifier head,
data order, dropout). Reporting mean ± std over seeds shows whether a difference
between two settings is bigger than the seed noise.

Run:  uv run python -m turkish_offensive_clf.summarize
Week 4 (test split):  uv run python -m turkish_offensive_clf.summarize --split test
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path("results")
BASELINE = "tfidf_char_bal"  # best week-1 model, shown as the reference row


def load_runs(split: str = "dev") -> pd.DataFrame:
    rows = []
    for f in sorted(RESULTS_DIR.glob(f"*_{split}.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        name = r["model"]
        if name.startswith("smoke_"):
            continue  # smoke tests are not real results
        if not (name.startswith("berturk") or name == BASELINE):
            continue
        rows.append({
            "setting": re.sub(r"_s\d+$", "", name),  # drop the seed -> group key
            "seed": r.get("seed"),
            "macro_f1": r["macro_f1"],
            "accuracy": r["accuracy"],
            "off_precision": r["off_precision"],
            "off_recall": r["off_recall"],
            "minutes": round(r.get("train_seconds", 0) / 60, 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    runs = load_runs(p.parse_args().split)
    if runs.empty:
        print("no runs found in results/")
        return

    def fmt(s: pd.Series, digits: int = 4) -> str:
        # std needs >= 2 seeds; with 1 seed show the single value
        return f"{s.mean():.{digits}f} ± {s.std():.{digits}f}" if len(s) > 1 else f"{s.iloc[0]:.{digits}f}"

    table = (
        runs.groupby("setting")
        .apply(lambda g: pd.Series({
            "seeds": len(g),
            "macro_f1": fmt(g["macro_f1"]),
            "accuracy": fmt(g["accuracy"], 3),
            "off_P": fmt(g["off_precision"], 3),
            "off_R": fmt(g["off_recall"], 3),
            "min/run": g["minutes"].mean().round(1),
            "_sort": g["macro_f1"].mean(),
        }), include_groups=False)
        .sort_values("_sort", ascending=False)
        .drop(columns="_sort")
    )
    # Markdown table, ready to paste into experiments.md (no extra dependency needed)
    cols = ["setting", *table.columns]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for setting, row in table.iterrows():
        print("| " + " | ".join([setting, *map(str, row.tolist())]) + " |")
    print("\nAll runs:")
    print(runs.sort_values(["setting", "seed"]).to_string(index=False))


if __name__ == "__main__":
    main()
