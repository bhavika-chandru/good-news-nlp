"""Build headline pairs from the confirmatory file, for the final out-of-sample test.

Same cleaning and significance filter as the exploratory data. On top of that,
any confirmatory test that shares a headline or story text with ANY exploratory
package is dropped: Upworthy sometimes re-tested stories, and those would leak.

Usage:
    python -m src.make_confirmatory
"""

import pandas as pd

from src.preprocessing import (build_pairs, clean_packages, keep_same_image_tests, load_config,
                               load_packages, story_groups, strip_html)

OUT_FILE = "data/processed/pairs_confirmatory.csv"


def norm(text: object) -> str:
    """Lower-case, single-spaced text for matching."""
    return " ".join(str(text).lower().split())


def drop_overlap(conf: pd.DataFrame, explo: pd.DataFrame) -> pd.DataFrame:
    """Remove confirmatory tests that share a headline or a story text with the exploratory file."""
    seen_heads = set(explo["headline"].map(norm))
    seen_ledes = {norm(strip_html(x)) for x in explo.get("lede", pd.Series(dtype=str)) if isinstance(x, str)}
    seen_ledes = {x for x in seen_ledes if len(x) > 30}
    conf = conf.copy()
    conf["_h"] = conf["headline"].map(norm)
    conf["_l"] = conf["lede"].map(norm) if "lede" in conf else ""
    bad = conf["_h"].isin(seen_heads) | conf["_l"].isin(seen_ledes)
    bad_tests = set(conf.loc[bad, "clickability_test_id"])
    return conf[~conf["clickability_test_id"].isin(bad_tests)].drop(columns=["_h", "_l"])


def main() -> None:
    cfg = load_config("configs/config.yaml")
    f = cfg["filtering"]
    explo = load_packages(cfg["data"]["raw_exploratory"])
    conf_raw = load_packages(cfg["data"]["raw_confirmatory"])
    conf = clean_packages(conf_raw, f["min_impressions"], f["drop_problem_tests"])
    conf = keep_same_image_tests(conf) if f["same_image_only"] else conf
    n_tests = conf["clickability_test_id"].nunique()
    conf = drop_overlap(conf, explo)
    print(f"Confirmatory tests after cleaning: {n_tests:,}; after removing stories seen in "
          f"the exploratory file: {conf['clickability_test_id'].nunique():,}")
    pairs = build_pairs(conf, f["alpha"])
    pairs = pairs[pairs["significant"]].copy()
    groups = story_groups(pairs)
    pairs["story_group"] = pairs["test_id"].map(groups)
    pairs["split"] = "confirmatory"
    pairs.to_csv(OUT_FILE, index=False)
    print(f"Saved {OUT_FILE}: {len(pairs):,} significant pairs in {pairs['story_group'].nunique():,} stories")


if __name__ == "__main__":
    main()
