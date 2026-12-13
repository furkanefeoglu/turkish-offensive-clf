"""Week-3 error analysis of the BERTurk dev predictions.

Reads the per-tweet predictions that finetune.py saved in results/preds/ and answers:
  1. Which errors are stable across seeds, and does averaging the 3 seeds help?
  2. Is 0.5 the right decision threshold on prob_off? (honest estimate via cross-validation)
  3. Where does the model fail? (slices: profanity, insults, @USER, hashtags, emoji, length)
  4. Which tweets does BERTurk fix / break compared with the TF-IDF baseline?
     (only if data/processed/train.parquet exists, because the baseline is retrained)
  5. The most confident false positives / false negatives, saved as CSV for manual reading.
     Hand-labelled copies (*_annotated.csv, column "category") are counted in the report.

Run:  uv run python -m turkish_offensive_clf.error_analysis
Output: results/error_analysis/ (report.md, CSV files, PNG figures)
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

PREDS_DIR = Path("results/preds")
OUT_DIR = Path("results/error_analysis")
DATA = Path("data/processed")

MAIN = "berturk_lr2e-05_cwnone_ep3"            # main setting, 3 seeds
BALANCED = "berturk_lr2e-05_cwbalanced_ep3_s42"  # class_weight=balanced, 1 seed
SEEDS = [42, 43, 44]
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)
TOP_K = 50  # how many confident errors to export per type

# Rough lexicons for slicing, as regexes on Turkish-lowercased text (each must start a word).
# They are deliberately simple and a bit noisy (e.g. "mal" can mean "goods"); they are only
# used to group tweets, never as features.
PROFANITY = [r"a[mw]+[kq]", r"aq\b", r"am[iı]na", r"amc[iı]k", r"sik(?!ayet)", r"s[iı]kt[iı]r",
             r"oro[sş][pb]u", r"o\.?ç\b", r"piç", r"yarr?a[kğ]", r"göt(?:\b|ü|ün|veren|lek|oş)",
             r"ibne", r"pezeven[kg]", r"kahpe", r"sürtük", r"kaltak", r"anan[ıi]z?[ıi]?\b", r"anas[ıi]n[ıi]"]
INSULT = [r"salak", r"aptal", r"ger[iı] ?zeka?l", r"mal(?:\b|sın|lar\b)", r"ahmak", r"dangalak",
          r"şerefsiz", r"haysiyetsiz", r"namussuz", r"ezik", r"beyinsiz", r"embesil", r"puşt",
          r"yavşak", r"lavuk", r"soysuz", r"alçak", r"terbiyesiz", r"rezil", r"it\b", r"köpek",
          r"hayvan(?:\b|lar)", r"hain", r"kansız", r"cahil"]
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def turkish_lower(text: str) -> str:
    """Same as baselines.py: Python's .lower() breaks Turkish I/İ."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def lexicon_regex(patterns: list[str]) -> re.Pattern:
    # (?<!\w) = start of a word, so "sik" matches "sikeyim" but not "klasik"
    return re.compile(r"(?<!\w)(?:" + "|".join(patterns) + ")")


PROF_RE, INSULT_RE = lexicon_regex(PROFANITY), lexicon_regex(INSULT)


def macro_f1(y, prob, thr=0.5) -> float:
    return f1_score(y, (prob >= thr).astype(int), average="macro")


# ---------------------------------------------------------------- loading
def load_preds() -> pd.DataFrame:
    """One row per dev tweet: text, label, prob of each seed, mean prob, #seeds wrong."""
    frames = {s: pd.read_parquet(PREDS_DIR / f"{MAIN}_s{s}_dev.parquet") for s in SEEDS}
    base = frames[SEEDS[0]]
    for s, f in frames.items():  # all runs must use the same dev rows in the same order
        assert (f["text"].values == base["text"].values).all(), f"row order differs for seed {s}"
    df = base[["text", "label"]].copy()
    for s, f in frames.items():
        df[f"prob_s{s}"] = f["prob_off"].values
    df["prob_mean"] = df[[f"prob_s{s}" for s in SEEDS]].mean(axis=1)
    wrong = [((df[f"prob_s{s}"] >= 0.5).astype(int) != df["label"]) for s in SEEDS]
    df["seeds_wrong"] = np.sum(wrong, axis=0)
    bal = PREDS_DIR / f"{BALANCED}_dev.parquet"
    if bal.exists():
        df["prob_balanced"] = pd.read_parquet(bal)["prob_off"].values
    return df


def add_slices(df: pd.DataFrame) -> pd.DataFrame:
    low = df["text"].map(turkish_lower)
    n_words = df["text"].str.split().str.len()
    df["has_profanity"] = low.str.contains(PROF_RE)
    df["has_insult"] = low.str.contains(INSULT_RE)
    df["has_user"] = df["text"].str.contains("@USER")
    df["has_hashtag"] = df["text"].str.contains("#")
    df["has_emoji"] = df["text"].str.contains(EMOJI_RE)
    df["length"] = pd.cut(n_words, [0, 8, 15, 25, 1000], labels=["≤8", "9-15", "16-25", ">25"])
    return df


# ---------------------------------------------------------------- 1. seeds
def seed_section(df: pd.DataFrame) -> dict:
    y = df["label"].values
    per_seed = {s: round(macro_f1(y, df[f"prob_s{s}"].values), 4) for s in SEEDS}
    dist = df["seeds_wrong"].value_counts().sort_index().to_dict()
    any_wrong = int((df["seeds_wrong"] > 0).sum())
    return {
        "per_seed_macro_f1": per_seed,
        "ensemble_macro_f1": round(macro_f1(y, df["prob_mean"].values), 4),
        "seeds_wrong_distribution": {int(k): int(v) for k, v in dist.items()},
        "errors_in_any_seed": any_wrong,
        "errors_in_all_seeds": int(dist.get(3, 0)),
        "share_stable": round(dist.get(3, 0) / any_wrong, 3) if any_wrong else 0.0,
    }


# ---------------------------------------------------------------- 2. threshold
def threshold_section(df: pd.DataFrame) -> dict:
    """Sweep the threshold. Picking it on dev and scoring on dev is optimistic, so we also
    run 5-fold CV on dev: choose the threshold on 4 folds, score the 5th."""
    y = df["label"].values
    curves = {s: [macro_f1(y, df[f"prob_s{s}"].values, t) for t in THRESHOLDS] for s in SEEDS}
    mean_curve = np.mean(list(curves.values()), axis=0)
    best_t = float(THRESHOLDS[int(np.argmax(mean_curve))])

    cv_gain = []
    for s in SEEDS:
        prob = df[f"prob_s{s}"].values
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        f_tuned, f_default = [], []
        for fit_idx, test_idx in skf.split(prob, y):
            scores = [macro_f1(y[fit_idx], prob[fit_idx], t) for t in THRESHOLDS]
            t = THRESHOLDS[int(np.argmax(scores))]
            f_tuned.append(macro_f1(y[test_idx], prob[test_idx], t))
            f_default.append(macro_f1(y[test_idx], prob[test_idx], 0.5))
        cv_gain.append(np.mean(f_tuned) - np.mean(f_default))

    # figure: macro-F1 vs threshold
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for s, c in curves.items():
        ax.plot(THRESHOLDS, c, lw=1, alpha=0.5, label=f"seed {s}")
    ax.plot(THRESHOLDS, mean_curve, lw=2, color="black", label="mean of seeds")
    ax.axvline(0.5, ls="--", color="grey", lw=1)
    ax.axvline(best_t, ls=":", color="red", lw=1, label=f"best mean t={best_t:.2f}")
    ax.set_xlabel("threshold on prob_off")
    ax.set_ylabel("dev macro-F1")
    ax.set_ylim(0.75, 0.86)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "threshold_curve.png", dpi=150)
    plt.close(fig)

    return {
        "macro_f1_at_0.5_mean": round(float(mean_curve[list(THRESHOLDS).index(0.5)]), 4),
        "best_threshold_mean_curve": best_t,
        "macro_f1_at_best_mean": round(float(mean_curve.max()), 4),
        "best_threshold_per_seed": {s: float(THRESHOLDS[int(np.argmax(c))]) for s, c in curves.items()},
        "cv_gain_over_0.5_per_seed": {s: round(float(g), 4) for s, g in zip(SEEDS, cv_gain)},
        "cv_gain_over_0.5_mean": round(float(np.mean(cv_gain)), 4),
    }


def prob_histogram(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.linspace(0, 1, 41)
    for lab, name in [(0, "NOT"), (1, "OFF")]:
        ax.hist(df.loc[df["label"] == lab, "prob_mean"], bins=bins, alpha=0.6, label=f"true {name}")
    ax.set_yscale("log")
    ax.axvline(0.5, ls="--", color="grey", lw=1)
    ax.set_xlabel("prob_off (mean of 3 seeds)")
    ax.set_ylabel("tweets (log scale)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "prob_histogram.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 3. slices
def slice_table(df: pd.DataFrame, prob_col: str = "prob_s42") -> pd.DataFrame:
    """Error rates inside each slice for one run (default: seed 42)."""
    pred = (df[prob_col] >= 0.5).astype(int)
    rows = []
    slices = {"all": pd.Series(True, index=df.index)}
    for col in ["has_profanity", "has_insult", "has_user", "has_hashtag", "has_emoji"]:
        slices[col] = df[col]
        slices[f"no_{col[4:]}"] = ~df[col]
    for b in df["length"].cat.categories:
        slices[f"words {b}"] = df["length"] == b
    for name, m in slices.items():
        y, p = df.loc[m, "label"], pred[m]
        n_not, n_off = int((y == 0).sum()), int((y == 1).sum())
        rows.append({
            "slice": name,
            "n": int(m.sum()),
            "OFF %": round(100 * y.mean(), 1),
            "FP rate (of NOT) %": round(100 * ((p == 1) & (y == 0)).sum() / n_not, 1) if n_not else np.nan,
            "FN rate (of OFF) %": round(100 * ((p == 0) & (y == 1)).sum() / n_off, 1) if n_off else np.nan,
            "macro-F1": round(f1_score(y, p, average="macro"), 3) if n_not and n_off else np.nan,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. baseline
def baseline_section(df: pd.DataFrame) -> dict | None:
    """Retrain tfidf_char_bal (same settings as baselines.py) to get per-tweet predictions."""
    if not (DATA / "train.parquet").exists():
        print("data/processed/train.parquet not found -> skipping the TF-IDF comparison "
              "(run: uv run python -m turkish_offensive_clf.data)")
        return None
    from turkish_offensive_clf.baselines import SEED, TFIDF_CONFIGS
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    train = pd.read_parquet(DATA / "train.parquet")
    dev = pd.read_parquet(DATA / "dev.parquet")
    assert (dev["text"].values == df["text"].values).all(), "dev split differs from the preds files"
    vec_kwargs, cw = TFIDF_CONFIGS["tfidf_char_bal"]
    model = make_pipeline(
        TfidfVectorizer(preprocessor=turkish_lower, sublinear_tf=True, **vec_kwargs),
        LogisticRegression(max_iter=2000, class_weight=cw, random_state=SEED),
    ).fit(train["text"], train["label"])
    df["tfidf_prob"] = model.predict_proba(dev["text"])[:, 1]
    y = df["label"].values
    tf_wrong = (df["tfidf_prob"] >= 0.5).astype(int) != y
    bt_wrong = (df["prob_s42"] >= 0.5).astype(int) != y
    out = {
        "tfidf_macro_f1_check": round(macro_f1(y, df["tfidf_prob"].values), 4),  # should be 0.7498
        "both_wrong": int((tf_wrong & bt_wrong).sum()),
        "only_tfidf_wrong (BERTurk fixes)": int((tf_wrong & ~bt_wrong).sum()),
        "only_berturk_wrong (BERTurk breaks)": int((~tf_wrong & bt_wrong).sum()),
    }
    for lab, name in [(0, "NOT"), (1, "OFF")]:
        m = y == lab
        out[f"fixed_true_{name}"] = int((tf_wrong & ~bt_wrong & m).sum())
        out[f"broken_true_{name}"] = int((~tf_wrong & bt_wrong & m).sum())
    return out


# ---------------------------------------------------------------- 5. examples
def export_errors(df: pd.DataFrame) -> None:
    cols = ["text", "label", "prob_mean", "seeds_wrong", "has_profanity", "has_insult"]
    if "tfidf_prob" in df:
        cols.append("tfidf_prob")
    pred = (df["prob_mean"] >= 0.5).astype(int)
    fp = df[(pred == 1) & (df["label"] == 0)].sort_values("prob_mean", ascending=False)
    fn = df[(pred == 0) & (df["label"] == 1)].sort_values("prob_mean")
    for d in (fp, fn):
        d["category"] = ""  # fill in by hand while reading
    fp[cols + ["category"]].head(TOP_K).to_csv(OUT_DIR / "top_false_positives.csv", index=False, encoding="utf-8-sig")
    fn[cols + ["category"]].head(TOP_K).to_csv(OUT_DIR / "top_false_negatives.csv", index=False, encoding="utf-8-sig")
    df[pred != df["label"]][cols].to_csv(OUT_DIR / "all_errors_ensemble.csv", index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------- report
def to_markdown(table: pd.DataFrame) -> str:
    """Markdown table without the extra `tabulate` dependency."""
    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in table.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = add_slices(load_preds())

    seeds = seed_section(df)
    thr = threshold_section(df)
    prob_histogram(df)
    slices = slice_table(df)
    base = baseline_section(df)
    export_errors(df)

    summary = {"seeds": seeds, "threshold": thr, "tfidf_vs_berturk_s42": base}
    if "prob_balanced" in df:
        y = df["label"].values
        summary["balanced_best_threshold"] = float(THRESHOLDS[int(np.argmax(
            [macro_f1(y, df["prob_balanced"].values, t) for t in THRESHOLDS]))])
    md = ["# Error analysis (dev, BERTurk lr 2e-5, seeds 42/43/44)", "",
          "## Seeds", "```json", json.dumps(seeds, indent=2), "```", "",
          "## Threshold on prob_off", "```json", json.dumps(thr, indent=2), "```",
          "![](threshold_curve.png)", "![](prob_histogram.png)", "",
          "## Slices (seed 42, threshold 0.5)", to_markdown(slices), ""]
    for name in ["top_false_positives", "top_false_negatives"]:
        ann = OUT_DIR / f"{name}_annotated.csv"  # hand-labelled copy, never overwritten here
        if ann.exists():
            counts = pd.read_csv(ann)["category"].value_counts()
            summary[f"{name}_categories"] = counts.to_dict()
            md += [f"## Categories in {ann.name}", to_markdown(counts.reset_index()), ""]
    if base:
        md += ["## TF-IDF (tfidf_char_bal) vs BERTurk seed 42", "```json", json.dumps(base, indent=2), "```"]
    (OUT_DIR / "report.md").write_text("\n".join(md), encoding="utf-8")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(slices.to_string(index=False))
    print(f"\nWrote {OUT_DIR}/report.md, CSVs and figures.")


if __name__ == "__main__":
    main()
