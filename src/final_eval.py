"""Final, one-time evaluation on data never used for development.

Step 1 (laptop): train the three laptop models on ALL of train+val and predict
the held-out test split and, if present, the confirmatory pairs.
    python -m src.final_eval predict

Step 2: run notebooks/08_final_evaluation.ipynb on Kaggle (DeBERTa, LLM LoRA,
ensemble) and put its final_predictions_*.csv files in data/processed.

Step 3 (laptop): accuracy with 95% confidence intervals (bootstrap over
stories) for every model on every set.
    python -m src.final_eval report

Settings are the ones fixed earlier (TF-IDF C = 1, embeddings C = 0.01);
nothing is tuned here.
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from models import baseline, baseline_tfidf

PAIRS = "data/processed/pairs_significant.csv"
CONFIRMATORY = "data/processed/pairs_confirmatory.csv"
OUT = "data/processed/final_predictions_{model}_{eval_set}.csv"
MODEL_ORDER = ["negativity", "tfidf", "embedding", "deberta", "llm_lora", "ensemble"]


def eval_sets() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Held-out evaluation sets (test split, confirmatory if built) and the train+val pairs."""
    pairs = pd.read_csv(PAIRS)
    sets = {"test": pairs[pairs["split"] == "test"].reset_index(drop=True)}
    if os.path.exists(CONFIRMATORY):
        sets["confirmatory"] = pd.read_csv(CONFIRMATORY)
    return sets, pairs[pairs["split"] != "test"].reset_index(drop=True)


def save(df: pd.DataFrame, probs: np.ndarray, model: str, eval_set: str) -> float:
    """Write one prediction file in the shared format and return its accuracy."""
    out = df[["test_id", "story_group", "headline_a", "headline_b", "label"]].copy()
    out["prob_a_wins"] = probs
    out["prediction"] = (out["prob_a_wins"] > 0.5).astype(int)
    out["correct"] = out["prediction"] == out["label"]
    out.to_csv(OUT.format(model=model, eval_set=eval_set), index=False)
    return out["correct"].mean()


def predict() -> None:
    """Train the three CPU models on train+val and predict every held-out set."""
    from models import embedding_model   # needs sentence-transformers
    sets, train = eval_sets()
    print(f"Training on {len(train)} train+val pairs; evaluating on: "
          + ", ".join(f"{k} ({len(v)} pairs)" for k, v in sets.items()))

    vec = baseline_tfidf.fit_vectorizer(train)
    tfidf = baseline_tfidf.train_model(baseline_tfidf.pair_features(train, vec), train["label"], C=1.0)

    all_pairs = pd.concat([train] + list(sets.values()), ignore_index=True)
    lookup = embedding_model.load_or_compute_embeddings(all_pairs)
    emb = LogisticRegression(C=0.01, fit_intercept=False, max_iter=5000, random_state=42)
    emb.fit(embedding_model.pair_features(train, lookup), train["label"])

    for name, df in sets.items():
        rng = np.random.default_rng(42)
        neg = [baseline.predict_pair(a, b, rng) for a, b in zip(df["headline_a"], df["headline_b"])]
        results = {
            "negativity": save(df, np.array(neg, float), "negativity", name),
            "tfidf": save(df, tfidf.predict_proba(baseline_tfidf.pair_features(df, vec))[:, 1], "tfidf", name),
            "embedding": save(df, emb.predict_proba(embedding_model.pair_features(df, lookup))[:, 1],
                              "embedding", name),
        }
        print(f"\n{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in results.items()))


def story_ci(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Accuracy with a 95% CI from resampling whole stories."""
    g = df.groupby("story_group")["correct"].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    accs = [g[i].sum(axis=0) for i in (rng.integers(0, len(g), len(g)) for _ in range(n_boot))]
    accs = [s[0] / s[1] for s in accs]
    return df["correct"].mean(), np.percentile(accs, 2.5), np.percentile(accs, 97.5)


def report() -> None:
    """Accuracy with story-bootstrap CIs for every final prediction file; writes reports/final_results.csv."""
    rows = []
    for path in sorted(glob.glob("data/processed/final_predictions_*.csv")):
        stem = os.path.basename(path)[len("final_predictions_"):-4]
        model, eval_set = stem.rsplit("_", 1)
        df = pd.read_csv(path)
        acc, lo, hi = story_ci(df)
        rows.append({"eval_set": eval_set, "model": model, "pairs": len(df),
                     "stories": df["story_group"].nunique(), "accuracy": acc, "ci_low": lo, "ci_high": hi})
    if not rows:
        raise SystemExit("No final_predictions_*.csv files found. Run `predict` first.")
    table = pd.DataFrame(rows)
    table["model"] = pd.Categorical(table["model"], MODEL_ORDER + sorted(set(table["model"]) - set(MODEL_ORDER)))
    table = table.sort_values(["eval_set", "model"]).round(3)
    table.to_csv("reports/final_results.csv", index=False)
    print(table.to_string(index=False))
    print("\nSaved reports/final_results.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["predict", "report"])
    args = parser.parse_args()
    predict() if args.command == "predict" else report()
