"""Shared evaluation: every model's predictions go through this one function."""
import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

RESULTS_DIR = Path("results")
LABELS = ["NOT", "OFF"]  # 0, 1


def evaluate(y_true, y_pred, name: str, split: str = "dev", extra: dict | None = None) -> dict:
    """Compute metrics, print a short summary and save results/<name>_<split>.json."""
    report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=LABELS, output_dict=True, zero_division=0
    )
    result = {
        "model": name,
        "split": split,
        "n": len(y_true),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "off_precision": round(report["OFF"]["precision"], 4),
        "off_recall": round(report["OFF"]["recall"], 4),
        "off_f1": round(report["OFF"]["f1-score"], 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),  # rows=true, cols=pred
        **(extra or {}),  # e.g. hyperparameters, seed, latency
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{name}_{split}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    (tn, fp), (fn, tp) = result["confusion_matrix"]
    print(f"[{name} | {split}] macro-F1={result['macro_f1']:.4f}  acc={result['accuracy']:.4f}  "
          f"OFF P/R={result['off_precision']:.3f}/{result['off_recall']:.3f}  TN={tn} FP={fp} FN={fn} TP={tp}")
    return result
