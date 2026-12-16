"""Unit tests for the shared evaluate() function (no data or GPU needed)."""
import json

from turkish_offensive_clf import evaluate as ev


def test_perfect_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    y = [0, 0, 1, 1]
    r = ev.evaluate(y, y, name="perfect")
    assert r["macro_f1"] == 1.0
    assert r["accuracy"] == 1.0
    assert r["confusion_matrix"] == [[2, 0], [0, 2]]


def test_majority_baseline_scores_low_macro_f1(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    y_true = [0] * 8 + [1] * 2
    y_pred = [0] * 10  # always NOT: high accuracy, useless model
    r = ev.evaluate(y_true, y_pred, name="majority")
    assert r["accuracy"] == 0.8
    assert r["off_recall"] == 0.0
    assert r["macro_f1"] < 0.5


def test_writes_json_with_extra_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    ev.evaluate([0, 1], [0, 1], name="m", split="test", extra={"seed": 42})
    saved = json.loads((tmp_path / "m_test.json").read_text(encoding="utf-8"))
    assert saved["split"] == "test"
    assert saved["seed"] == 42
    assert saved["n"] == 2
