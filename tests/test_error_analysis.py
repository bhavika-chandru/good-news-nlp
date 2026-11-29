"""Unit tests for the error-analysis sampler and summary."""

import pandas as pd

import src.error_analysis as ea


def make_files(tmp_path):
    n = 40
    pairs = pd.DataFrame({
        "test_id": [f"t{i}" for i in range(n)], "headline_a": [f"a{i}" for i in range(n)],
        "headline_b": [f"b{i}" for i in range(n)], "ctr_a": [0.02] * n, "ctr_b": [0.01] * n,
        "impressions_a": [5000] * n, "impressions_b": [5000] * n, "lede": ["story"] * n,
    })
    preds = pairs[["test_id", "headline_a", "headline_b"]].assign(
        label=1, prob_a_wins=[i / n for i in range(n)])
    preds["correct"] = (preds["prob_a_wins"] > 0.5) == (preds["label"] == 1)
    pairs_path, pred_path = tmp_path / "pairs.csv", tmp_path / "pred.csv"
    pairs.to_csv(pairs_path, index=False)
    preds.to_csv(pred_path, index=False)
    return pairs_path, pred_path


def test_sample_contains_only_errors_with_winner_first(tmp_path, monkeypatch):
    pairs_path, pred_path = make_files(tmp_path)
    monkeypatch.setattr(ea, "PAIRS_CV", str(pairs_path))
    sheet = ea.sample_errors(str(pred_path), n_confident=5, n_random=5)
    assert len(sheet) == 10
    assert sheet["winner_headline"].str.startswith("a").all()   # label 1 means A won
    assert (sheet["winner_ctr_%"] > sheet["loser_ctr_%"]).all()
    # Most confident errors are those with prob_a_wins near 0 (model sure B wins).
    assert set(sheet.loc[sheet["sample"] == "confident", "model_confidence_in_loser"]) >= {1.0}


def test_summarise_counts(tmp_path):
    f = tmp_path / "labels.csv"
    pd.DataFrame({"category": ["near_tie", "near_tie", "curiosity_gap", ""],
                  "sample": ["random", "confident", "random", "random"]}).to_csv(f, index=False)
    table = ea.summarise(str(f))
    assert table.loc["near_tie", "total"] == 2
    assert table.loc["total", "total"] == 3
