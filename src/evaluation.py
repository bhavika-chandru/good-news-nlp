"""Evaluation metrics and reports for headline-pair predictions.

Every prediction file in this project has one row per pair with at least the
columns `story_group`, `label` (1 = headline A won), `prob_a_wins` and `correct`.

Metrics:
* accuracy: share of pairs where the predicted winner is the real winner. Chance
  is 0.5 because every model is order-consistent.
* log loss and Brier score: how good the probabilities are, not only the decisions.
* story-level bootstrap CI: pairs from the same story are correlated, so whole
  stories are resampled (a pair-level CI would be too narrow).
* McNemar test and paired story bootstrap between two models (`src.significance`).

Usage:
    python -m src.evaluation data/processed/final_predictions_deberta_confirmatory.csv
    python -m src.evaluation model_a.csv model_b.csv      # adds the significance tests
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.significance import align, bootstrap_difference, mcnemar


def accuracy(labels: np.ndarray, probs: np.ndarray) -> float:
    """Share of pairs where P(A wins) > 0.5 matches the label (1 = A won)."""
    labels, probs = np.asarray(labels), np.asarray(probs)
    if len(labels) == 0:
        raise ValueError("No pairs to evaluate")
    return float(((probs > 0.5).astype(int) == labels).mean())


def log_loss(labels: np.ndarray, probs: np.ndarray, eps: float = 1e-7) -> float:
    """Binary cross-entropy of the predicted probabilities (lower is better, 0.693 = always 0.5)."""
    p = np.clip(np.asarray(probs, dtype=float), eps, 1 - eps)
    y = np.asarray(labels, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_score(labels: np.ndarray, probs: np.ndarray) -> float:
    """Mean squared error of the probabilities (lower is better, 0.25 = always 0.5)."""
    return float(np.mean((np.asarray(probs, dtype=float) - np.asarray(labels, dtype=float)) ** 2))


def story_bootstrap_ci(df: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Accuracy and its 95% CI from resampling whole stories with replacement."""
    g = df.groupby("story_group")["correct"].agg(["sum", "count"]).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot)
    for i in range(n_boot):
        s = g[rng.integers(0, len(g), len(g))].sum(axis=0)
        samples[i] = s[0] / s[1]
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(df["correct"].mean()), float(low), float(high)


def summarise(df: pd.DataFrame, n_boot: int = 5000) -> dict[str, float]:
    """All single-model metrics for one prediction file."""
    if "correct" not in df:
        df = df.assign(correct=(df["prob_a_wins"] > 0.5).astype(int) == df["label"])
    acc, low, high = story_bootstrap_ci(df, n_boot)
    return {"pairs": len(df), "stories": df["story_group"].nunique(), "accuracy": acc,
            "ci_low": low, "ci_high": high,
            "log_loss": log_loss(df["label"], df["prob_a_wins"]),
            "brier": brier_score(df["label"], df["prob_a_wins"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", nargs="+", help="One or two prediction CSVs")
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args()

    for path in args.predictions:
        m = summarise(pd.read_csv(path), args.n_boot)
        print(f"{path}\n  {m['pairs']} pairs, {m['stories']} stories\n"
              f"  accuracy {m['accuracy']:.3f}  95% CI [{m['ci_low']:.3f}, {m['ci_high']:.3f}]\n"
              f"  log loss {m['log_loss']:.3f}   Brier {m['brier']:.3f}")

    if len(args.predictions) == 2:
        df = align(*args.predictions)
        mc = mcnemar(df["correct_a"].to_numpy(bool), df["correct_b"].to_numpy(bool))
        bs = bootstrap_difference(df, args.n_boot)
        print(f"\nFirst minus second: {bs['difference'] * 100:+.1f} points, "
              f"95% CI [{bs['ci_low'] * 100:+.1f}, {bs['ci_high'] * 100:+.1f}] (story bootstrap)")
        print(f"McNemar: {mc['only_a_right']} vs {mc['only_b_right']} discordant pairs, p = {mc['p_value']:.4f}")


if __name__ == "__main__":
    main()
