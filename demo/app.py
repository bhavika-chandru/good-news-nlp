"""Making Good News Win: Streamlit demo.

Run from the project folder:
    streamlit run demo/app.py
"""

import os
import sys
import time

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import demo_models as dm                       # noqa: E402
from src.informative import informative, is_template, overlap, you_count   # noqa: E402

st.set_page_config(page_title="Making Good News Win", layout="wide")
st.title("Making Good News Win")
st.caption("Predict which headline gets more clicks, and rewrite headlines to be engaging, "
           "non-negative and faithful. Click model: DeBERTa-v3 trained on real Upworthy A/B tests.")

try:
    _, _, n_params, size_mb = dm.load_judge()
    dm.compare("warm-up", "warm-up")   # first call is slow; keep it out of the timings shown
    st.sidebar.success("Click judge loaded")
    st.sidebar.write(f"**Model:** DeBERTa-v3-base cross-encoder")
    st.sidebar.write(f"**Parameters:** {n_params / 1e6:.0f}M")
    st.sidebar.write(f"**Size on disk:** {size_mb:.0f} MB")
    st.sidebar.write("**Accuracy on unseen data:** 0.753 (11,761 confirmatory pairs)")
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

tab_compare, tab_rewrite, tab_results = st.tabs(["Compare two headlines", "Rewrite a headline", "Results"])

with tab_compare:
    st.subheader("Which headline gets more clicks?")
    c1, c2 = st.columns(2)
    a = c1.text_area("Headline A", "A School In Switzerland Tried An Experiment. They Might Be The World's Luckiest Children.")
    b = c2.text_area("Headline B", "A School In Switzerland Tried An Experiment With Some Kids, And I Just Can't Stop Smiling")
    if st.button("Compare", type="primary") and a.strip() and b.strip():
        r = dm.compare(a, b)
        winner = "A" if r["prob_a"] >= 0.5 else "B"
        conf = max(r["prob_a"], 1 - r["prob_a"])
        st.metric("Predicted winner", f"Headline {winner}", f"{conf:.0%} confident")
        st.progress(r["prob_a"], text=f"P(A wins) = {r['prob_a']:.2f}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Negativity A", f"{r['neg_a']:.2f}")
        m2.metric("Negativity B", f"{r['neg_b']:.2f}")
        m3.metric("Inference time", f"{r['ms']:.0f} ms")
        st.caption("Negativity = VADER negative share (0 to 1). The model was trained on 2013-2015 Upworthy "
                   "tests, so it reflects what worked for that audience at that time.")

with tab_rewrite:
    st.subheader("Rewrite a headline")
    st.caption(f"A small LLM ({dm.GENERATOR}) writes candidates on your CPU; each is checked for negativity, "
               "clickbait and faithfulness, then ranked by the click judge. The project's full experiment used "
               "a 3B generator and 20 candidates on a GPU.")
    original = st.text_input("Original headline", "Meet A Guy Who Makes A Living Making America Look Bad")
    story = st.text_area("Story text (what the article is about)",
                         "This is like a seminar in how not to fix our broken immigration system.")
    n = st.slider("Number of candidates", 3, 10, 6)
    check_faith = st.checkbox("Check faithfulness with an NLI model (slower; downloads ~700 MB the first time)")
    if st.button("Rewrite", type="primary") and original.strip():
        start = time.perf_counter()
        with st.spinner("Writing candidates..."):
            cands = dm.generate_candidates(original, story, n=n)
        if not cands:
            st.warning("The generator returned nothing usable. Try again.")
            st.stop()
        df = pd.DataFrame({"headline": cands})
        df["P(beats original)"] = dm.win_probability(cands, [original] * len(cands))
        df["negativity"] = df["headline"].map(dm.negativity)
        df["clickbait template"] = df["headline"].map(is_template)
        df["you count"] = df["headline"].map(you_count)
        df["words from story"] = [overlap(h, story, original)[0] for h in cands]
        df["informative"] = [informative(h, story, original) for h in cands]
        orig_neg = dm.negativity(original)
        df["non-negative"] = (df["negativity"] <= orig_neg) & (df["headline"].map(dm.compound) >= 0)
        df["passes all checks"] = df["non-negative"] & df["informative"]
        if check_faith:
            with st.spinner("Checking faithfulness..."):
                df["contradiction"] = dm.contradiction(f"{original}. {story}", cands)
            df["faithful"] = df["contradiction"] < 0.3
            df["passes all checks"] = df["passes all checks"] & df["faithful"]
        df = df.sort_values(["passes all checks", "P(beats original)"], ascending=[False, False]).reset_index(drop=True)
        elapsed = time.perf_counter() - start

        best = df.iloc[0]
        if best["passes all checks"]:
            st.success(f"**Best rewrite:** {best['headline']}  \nP(beats original) = {best['P(beats original)']:.2f}")
        else:
            st.warning(f"No candidate passed every check. Highest-scoring: {best['headline']}")
        st.dataframe(df.style.format({"P(beats original)": "{:.2f}", "negativity": "{:.2f}",
                                      **({"contradiction": "{:.2f}"} if check_faith else {})}),
                     width="stretch")
        st.caption(f"Original negativity: {orig_neg:.2f}. Total time: {elapsed:.1f} s. "
                   "Caution: the click judge tends to reward vague clickbait, which is why the clickbait and "
                   "informativeness checks run first.")

with tab_results:
    st.subheader("Final results on unseen data")
    path = "reports/final_results.csv"
    if os.path.exists(path):
        st.dataframe(pd.read_csv(path), width="stretch", hide_index=True, height=460)
    st.markdown(
        "- Confirmatory set: 11,761 headline pairs from 2,488 stories never used in development.\n"
        "- Best single model: Qwen2.5-1.5B + LoRA (0.772). DeBERTa (0.753) is used here because it is 8x smaller and fast on a CPU.\n"
        "- Negativity alone predicts the winner only slightly better than chance (0.519).")
