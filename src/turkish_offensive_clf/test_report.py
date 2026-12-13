"""Week-4 report on the official OffensEval-2020 Turkish test set (3,528 tweets).

Reads the test predictions written by
    finetune.py --tag final --eval-test --seeds 42 43 44     (BERTurk, main setting)
    baselines.py --split test                                 (TF-IDF, tfidf_char_bal)
and answers:
  1. What is the test macro-F1 (mean ± std over seeds), and how far is it from dev?
  2. How sure are we? 95% bootstrap interval over test tweets, and where the published
     best system (Galileo, 0.8258) falls relative to it.
  3. Is BERTurk's gain over TF-IDF real on test? (paired bootstrap on the same tweets)
  4. Do the week-3 failure patterns (no profanity, emoji) hold on test?

Nothing here is used to change the model: the test set is scored once and only reported.

Run:  uv run python -m turkish_offensive_clf.test_report
Output: results/test_report/ (report.md, summary.json, test_slices.csv)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from turkish_offensive_clf.error_analysis import add_slices, slice_table, to_markdown

RESULTS_DIR = Path("results")
PREDS_DIR = RESULTS_DIR / "preds"
OUT_DIR = RESULTS_DIR / "test_report"

FINAL = "berturk_final_lr2e-05_cwnone_ep3"   # week-4 runs (same setting as week 2, retrained)
WEEK2 = "berturk_lr2e-05_cwnone_ep3"         # week-2 runs, for the reproducibility check
BASELINE = "tfidf_char_bal"
SEEDS = [42, 43, 44]
PUBLISHED_BEST = 0.8258  # Galileo, OffensEval 2020 Turkish sub-task A (Zampieri et al., 2020, Table 11)
N_BOOT = 2000


def fast_macro_f1(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Macro-F1 for binary labels; works row-wise on 2-D arrays (one row per bootstrap sample)."""
    tp = ((pred == 1) & (y == 1)).sum(-1)
    fp = ((pred == 1) & (y == 0)).sum(-1)
    fn = ((pred == 0) & (y == 1)).sum(-1)
    tn = ((pred == 0) & (y == 0)).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_off = np.nan_to_num(2 * tp / (2 * tp + fp + fn))
        f_not = np.nan_to_num(2 * tn / (2 * tn + fn + fp))
    return (f_off + f_not) / 2


def load_test() -> pd.DataFrame:
    frames = {}
    for s in SEEDS:
        f = PREDS_DIR / f"{FINAL}_s{s}_test.parquet"
        if not f.exists():
            raise FileNotFoundError(f"{f} not found: unzip the Kaggle results.zip into the repo first")
        frames[s] = pd.read_parquet(f)
    base = frames[SEEDS[0]]
    for s, f in frames.items():
        assert (f["text"].values == base["text"].values).all(), f"row order differs for seed {s}"
    df = base[["text", "label"]].copy()
    for s, f in frames.items():
        df[f"prob_s{s}"] = f["prob_off"].values
    df["prob_mean"] = df[[f"prob_s{s}" for s in SEEDS]].mean(axis=1)
    tf = PREDS_DIR / f"{BASELINE}_test.parquet"
    if tf.exists():
        t = pd.read_parquet(tf)
        assert (t["text"].values == df["text"].values).all(), "TF-IDF test rows differ from BERTurk's"
        df["tfidf_pred"] = t["pred"].values
    return df


def read_json(name: str) -> dict | None:
    f = RESULTS_DIR / f"{name}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def headline(df: pd.DataFrame) -> dict:
    y = df["label"].values
    rows = []
    for s in SEEDS:
        test = read_json(f"{FINAL}_s{s}_test")
        dev = read_json(f"{FINAL}_s{s}_dev")
        week2 = read_json(f"{WEEK2}_s{s}_dev")
        pred = (df[f"prob_s{s}"].values >= 0.5).astype(int)
        rows.append({
            "seed": s,
            "test_macro_f1": round(float(fast_macro_f1(y, pred)), 4),
            "test_acc": test["accuracy"] if test else None,
            "test_off_p": test["off_precision"] if test else None,
            "test_off_r": test["off_recall"] if test else None,
            "dev_macro_f1": dev["macro_f1"] if dev else None,
            "week2_dev_macro_f1": week2["macro_f1"] if week2 else None,
        })
    t = pd.DataFrame(rows)
    out = {"per_seed": rows}
    for col in ["test_macro_f1", "test_acc", "test_off_p", "test_off_r", "dev_macro_f1", "week2_dev_macro_f1"]:
        vals = t[col].dropna()
        if len(vals):
            out[f"{col}_mean"] = round(float(vals.mean()), 4)
            out[f"{col}_std"] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0
    if "dev_macro_f1_mean" in out:
        out["dev_minus_test"] = round(out["dev_macro_f1_mean"] - out["test_macro_f1_mean"], 4)
    ens = (df["prob_mean"].values >= 0.5).astype(int)
    out["ensemble_test_macro_f1"] = round(float(fast_macro_f1(y, ens)), 4)
    out["n_test"] = int(len(df))
    out["test_off_share"] = round(float(y.mean()), 3)
    return out


def bootstrap(df: pd.DataFrame) -> dict:
    """Resample test tweets with replacement; every model is scored on the same samples (paired)."""
    rng = np.random.default_rng(0)
    y = df["label"].values
    idx = rng.integers(0, len(df), size=(N_BOOT, len(df)))
    yb = y[idx]
    per_seed = [fast_macro_f1(yb, (df[f"prob_s{s}"].values >= 0.5).astype(int)[idx]) for s in SEEDS]
    bert = np.mean(per_seed, axis=0)  # mean of the 3 seeds on each bootstrap sample
    out = {
        "berturk_mean_of_seeds_ci95": [round(float(np.percentile(bert, q)), 4) for q in (2.5, 97.5)],
        "published_best": PUBLISHED_BEST,
        "share_of_samples_above_published": round(float((bert > PUBLISHED_BEST).mean()), 3),
    }
    if "tfidf_pred" in df:
        tf = fast_macro_f1(yb, df["tfidf_pred"].values[idx])
        diff = bert - tf
        out["tfidf_test_macro_f1"] = round(float(fast_macro_f1(y, df["tfidf_pred"].values)), 4)
        out["berturk_minus_tfidf_ci95"] = [round(float(np.percentile(diff, q)), 4) for q in (2.5, 97.5)]
        out["share_of_samples_berturk_better"] = round(float((diff > 0).mean()), 3)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = add_slices(load_test())
    summary = {"headline": headline(df), "bootstrap": bootstrap(df)}
    slices = slice_table(df, "prob_s42")
    slices.to_csv(OUT_DIR / "test_slices.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    h, b = summary["headline"], summary["bootstrap"]
    lines = [
        "# Week 4: official test set",
        "",
        f"BERTurk main setting, retrained with seeds {SEEDS}; test n={h['n_test']} "
        f"({100 * h['test_off_share']:.1f}% OFF). Threshold 0.5.",
        "",
        to_markdown(pd.DataFrame(h["per_seed"])),
        "",
        f"- Test macro-F1: **{h['test_macro_f1_mean']:.4f} ± {h['test_macro_f1_std']:.4f}** "
        f"(95% bootstrap CI of the seed mean: {b['berturk_mean_of_seeds_ci95'][0]:.4f}–"
        f"{b['berturk_mean_of_seeds_ci95'][1]:.4f})",
        f"- Published best (Galileo): {PUBLISHED_BEST}; share of bootstrap samples above it: "
        f"{b['share_of_samples_above_published']:.3f}",
    ]
    if "dev_minus_test" in h:
        lines.append(f"- Dev − test gap (same runs): {h['dev_minus_test']:+.4f}")
    if "tfidf_test_macro_f1" in b:
        lines.append(f"- TF-IDF ({BASELINE}) test macro-F1: {b['tfidf_test_macro_f1']:.4f}; "
                     f"BERTurk − TF-IDF 95% CI: {b['berturk_minus_tfidf_ci95'][0]:+.4f} to "
                     f"{b['berturk_minus_tfidf_ci95'][1]:+.4f}")
    lines += ["", "## Slices (seed 42, test)", "", to_markdown(slices)]
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(slices.to_string(index=False))
    print(f"\nWrote {OUT_DIR}/report.md, summary.json, test_slices.csv")


if __name__ == "__main__":
    main()
