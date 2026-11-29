"""Error analysis: sample the model's mistakes for manual labelling, then count the labels.

Step 1, sample (writes a spreadsheet to fill in):
    python -m src.error_analysis sample --predictions data/processed/cv_predictions_ensemble.csv

The sheet mixes two kinds of errors, so the analysis covers both:
  * confident errors: the model was most sure and still wrong (what it misunderstands)
  * random errors: a fair sample of all mistakes (what typical errors look like)
Rows are shuffled so you do not label them in confidence order.

Step 2, after filling in the `category` column (and `notes` if useful):
    python -m src.error_analysis summarise --labels reports/error_sample_labelled.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS_CV = "data/processed/pairs_cv.csv"
KEY = ["test_id", "headline_a", "headline_b"]

CATEGORIES = {
    "near_tie": "Winner's CTR only slightly higher; hard even for a person to call",
    "curiosity_gap": "Winner holds back the key detail ('you won't believe...', 'this is what happened')",
    "more_specific": "Winner is more concrete: names, numbers, a specific person or event",
    "negative_won": "Winner is the more negative / alarming headline",
    "positive_won": "Winner is the more positive / hopeful headline",
    "emotional_framing": "Winner uses stronger emotion words (shock, heartbreak, outrage, joy)",
    "tiny_wording_change": "Headlines are almost identical; difference is a word or punctuation",
    "length_or_style": "Winner differs mainly in length, a question vs statement, or tone",
    "reader_address": "Winner speaks directly to the reader (you/your, a question or challenge about them)",
    "topic_knowledge": "Needs knowledge of the story or of 2013-2015 context to judge",
    "looks_mislabelled": "Loser seems clearly better; the A/B result looks like noise",
    "other": "None of the above (describe in notes)",
}


def sample_errors(predictions: str, n_confident: int = 60, n_random: int = 60, seed: int = 42) -> pd.DataFrame:
    """Return a shuffled sheet of n_confident + n_random errors with context columns."""
    pred = pd.read_csv(predictions)
    context = pd.read_csv(PAIRS_CV)[KEY + ["ctr_a", "ctr_b", "impressions_a", "impressions_b", "lede"]]
    df = pred.merge(context, on=KEY, how="left", validate="one_to_one")
    errors = df[~df["correct"]].copy()
    errors["confidence"] = (errors["prob_a_wins"] - 0.5).abs() * 2   # 0 = unsure, 1 = certain

    confident = errors.nlargest(n_confident, "confidence").assign(sample="confident")
    rest = errors.drop(confident.index)
    random_part = rest.sample(n=min(n_random, len(rest)), random_state=seed).assign(sample="random")
    sheet = pd.concat([confident, random_part]).sample(frac=1, random_state=seed)

    # Present each row as winner vs loser, which is easier to read than A/B + label.
    a_won = sheet["label"] == 1
    out = pd.DataFrame({
        "row": range(1, len(sheet) + 1),
        "winner_headline": np.where(a_won, sheet["headline_a"], sheet["headline_b"]),
        "loser_headline": np.where(a_won, sheet["headline_b"], sheet["headline_a"]),
        "winner_ctr_%": (np.where(a_won, sheet["ctr_a"], sheet["ctr_b"]) * 100).round(2),
        "loser_ctr_%": (np.where(a_won, sheet["ctr_b"], sheet["ctr_a"]) * 100).round(2),
        "model_confidence_in_loser": sheet["confidence"].round(2).to_numpy(),
        "story_text": sheet["lede"].fillna("").str.slice(0, 300).to_numpy(),
        "sample": sheet["sample"].to_numpy(),
        "test_id": sheet["test_id"].to_numpy(),
        "category": "",
        "notes": "",
    })
    return out


def summarise(labels: str) -> pd.DataFrame:
    """Count categories overall and per sample type; warn about unknown or missing labels."""
    df = pd.read_csv(labels)
    df["category"] = df["category"].fillna("").astype(str).str.strip().str.lower()
    missing = (df["category"] == "").sum()
    unknown = sorted(set(df["category"]) - set(CATEGORIES) - {""})
    if missing:
        print(f"Warning: {missing} rows have no category yet")
    if unknown:
        print(f"Warning: unknown categories (check spelling): {unknown}")
    labelled = df[df["category"] != ""]
    if labelled.empty:
        raise SystemExit("No rows are labelled yet: fill in the `category` column first.")
    table = pd.crosstab(labelled["category"], labelled["sample"], margins=True, margins_name="total")
    table["share_%"] = (table["total"] / len(labelled) * 100).round(1)
    body = table.drop(index="total").sort_values("total", ascending=False)
    return pd.concat([body, table.loc[["total"]]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--predictions", required=True)
    s.add_argument("--out", default="reports/error_sample.csv")
    s.add_argument("--n-confident", type=int, default=60)
    s.add_argument("--n-random", type=int, default=60)
    m = sub.add_parser("summarise")
    m.add_argument("--labels", required=True)
    args = parser.parse_args()

    if args.command == "sample":
        sheet = sample_errors(args.predictions, args.n_confident, args.n_random)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        sheet.to_csv(args.out, index=False, encoding="utf-8-sig")   # utf-8-sig so Excel shows accents
        guide = Path(args.out).with_name("error_categories.md")
        guide.write_text("# Error categories\n\nUse exactly one code per row in the `category` column.\n\n"
                         + "\n".join(f"- `{k}`: {v}" for k, v in CATEGORIES.items()) + "\n", encoding="utf-8")
        print(f"Saved {len(sheet)} errors to {args.out}")
        print(f"Category guide: {guide}")
    else:
        print(summarise(args.labels).to_string())


if __name__ == "__main__":
    main()
