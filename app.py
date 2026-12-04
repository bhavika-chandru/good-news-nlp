"""Making Good News Win: Streamlit demo.

Run from the project folder:
    streamlit run app.py

Tabs:
* Compare: predicted winner of two headlines, confidence, negativity, inference time,
  and (optional) word importance highlighted in both headlines.
* Rewrite: candidate rewrites of a headline with every check (judge score, negativity,
  clickbait, informativeness, optional NLI faithfulness).
* Results: the final evaluation on data never used during development.

All examples are held-out test pairs: the model never saw them in training.
"""

from __future__ import annotations

import html
import os
import time

import pandas as pd
import streamlit as st

from src import inference as inf

st.set_page_config(page_title="Making Good News Win", layout="wide")

# Held-out test pairs (CTRs from the real A/B tests). The winner is not always A.
COMPARE_EXAMPLES = {
    "Humour vs guilt (orangutans)": (
        "Real Talk: Maybe This Orangutan Wouldn't Look So Sad If We Would Just Stop Wrecking Her Home",
        "A Hilarious Note About Orangutans That Might Just Hit Too Close To Home",
        "B won: 1.62% vs 0.17% click-through"),
    "Sweet vs sad (Great Barrier Reef)": (
        "Watch The Most Crushingly Sweet Video About A Real Problem That's Going On Down Under. Adorbs.",
        "These Adorable Kids Get A Little Sad When They Hear About A Serious Threat To The Great Barrier Reef",
        "A won: 0.44% vs 0.05%"),
    "Curiosity gap vs plain fact (NFL taxes)": (
        "The NFL Has Avoided Paying Taxes For The Past 40 Years. Yowza.",
        "When You Find Out What The NFL Has Been Doing For 40 Years, You'll Want To Spike Whoever Is Liable",
        "B won: 0.86% vs 0.29%"),
    "Question to the reader vs fill-in-the-blank": (
        "Do Mentally Ill People Scare You? Well, These Famous People Certainly Aren't Scary.",
        "Finish The Sentence: \"Mentally Ill People Are...\"",
        "A won: 2.57% vs 0.89%"),
    "One word changed (prisons vs justice)": (
        "The Secret About Prisons That Very Few People Are Talking About",
        "The Secret About 'Justice' That Very Few People Are Talking About",
        "A won: 0.73% vs 0.27%. A hard case: only one word differs"),
    "Write your own": ("", "", ""),
}

REWRITE_EXAMPLES = {
    "Immigration documentary": ("Meet A Guy Who Makes A Living Making America Look Bad",
                                "This is like a seminar in how not to fix our broken immigration system."),
    "Climate comedy sketch": ("Here's Why 'Whatever Happen To Global Warming?' Is An Awful, Awful Question",
                              "Other than the regrettable joke at 0:40, this is some solid climate info "
                              "disguised as a comedy sketch."),
    "Orangutans": ("Real Talk: Maybe This Orangutan Wouldn't Look So Sad If We Would Just Stop Wrecking Her Home",
                   "It's pretty widely known that orangutans and humans scientifically have a lot in common. "
                   "But there are some key differences."),
    "Write your own": ("", ""),
}


def highlight(words: pd.DataFrame) -> str:
    """HTML for a headline with each word shaded by its importance (green helps, red hurts)."""
    scale = max(words["importance"].abs().max(), 1e-6)
    spans = []
    for w, imp in zip(words["word"], words["importance"]):
        alpha = min(abs(imp) / scale, 1.0) * 0.6
        colour = f"rgba(34,139,34,{alpha:.2f})" if imp > 0 else f"rgba(200,40,40,{alpha:.2f})"
        spans.append(f"<span title='{imp:+.3f}' style='background:{colour};padding:2px 3px;"
                     f"border-radius:4px;margin-right:2px'>{html.escape(w)}</span>")
    return "<div style='line-height:2.2;font-size:1.05rem'>" + " ".join(spans) + "</div>"


st.title("Making Good News Win")
st.caption("Predict which headline gets more clicks, and rewrite headlines to be engaging, "
           "non-negative and faithful. Click model: DeBERTa-v3 cross-encoder trained on real Upworthy A/B tests.")


@st.cache_resource
def warm_up() -> float:
    """Run one prediction at startup (the first call is slow) and return how long it took."""
    start = time.perf_counter()
    inf.compare("warm-up headline", "another warm-up headline")
    return time.perf_counter() - start


# ---- Sidebar: model card and performance numbers -------------------------------------------


try:
    _, n_params, size_mb = inf.load_judge()
    st.sidebar.success(f"Click judge loaded ({warm_up():.1f} s warm-up)")
    st.sidebar.markdown(f"**Model:** DeBERTa-v3-base cross-encoder  \n"
                        f"**Parameters:** {n_params / 1e6:.0f}M  \n"
                        f"**Size on disk:** {size_mb:.0f} MB  \n"
                        f"**Accuracy on unseen data:** 0.753 (11,761 confirmatory pairs)  \n"
                        f"**Chance level:** 0.500")
    judge_ok = True
except FileNotFoundError as e:
    st.sidebar.error(str(e))
    judge_ok = False
except Exception as e:   # corrupted folder, missing tokenizer files, out of memory ...
    st.sidebar.error(f"Could not load the click judge: {e}")
    judge_ok = False

st.sidebar.markdown("---")
st.sidebar.caption("Trained on Upworthy readers in 2013 to 2015: it reflects what worked for that "
                   "audience then, not a universal rule. Predictions are for pairs of headlines about the same story.")

tab_compare, tab_rewrite, tab_results = st.tabs(["Compare two headlines", "Rewrite a headline", "Results"])

# ---- Compare ----------------------------------------------------------------------------------
with tab_compare:
    st.subheader("Which headline gets more clicks?")
    choice = st.selectbox("Example (held-out test pairs) or write your own", list(COMPARE_EXAMPLES))
    ex_a, ex_b, truth = COMPARE_EXAMPLES[choice]
    c1, c2 = st.columns(2)
    a = c1.text_area("Headline A", ex_a, key=f"a_{choice}", max_chars=inf.MAX_CHARS)
    b = c2.text_area("Headline B", ex_b, key=f"b_{choice}", max_chars=inf.MAX_CHARS)
    show_words = st.checkbox("Explain: highlight the words that drive the prediction (slower)")

    if st.button("Compare", type="primary", disabled=not judge_ok):
        try:
            r = inf.compare(a, b)
        except inf.InputError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Prediction failed: {e}")
        else:
            if r["identical"]:
                st.warning("The two headlines are identical, so the prediction is a coin flip by design.")
            p_a = r["prob_a"]
            winner, conf = ("A", p_a) if p_a >= 0.5 else ("B", 1 - p_a)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted winner", f"Headline {winner}")
            m2.metric("Confidence", f"{conf:.0%}")
            m3.metric("Inference time", f"{r['ms']:.0f} ms")
            m4.metric("Negativity A / B", f"{r['neg_a']:.2f} / {r['neg_b']:.2f}")
            st.progress(p_a, text=f"P(A wins) = {p_a:.2f}   |   P(B wins) = {1 - p_a:.2f}")
            if conf < 0.6:
                st.info("Low confidence: the model sees little difference between these headlines.")
            if truth:
                st.caption(f"Real A/B test result: {truth}")
            if show_words:
                with st.spinner("Removing one word at a time and re-scoring..."):
                    start = time.perf_counter()
                    imp_a, imp_b = inf.explain(a, b)
                    secs = time.perf_counter() - start
                st.markdown("**Headline A** (green words help A win, red words hurt it)")
                st.markdown(highlight(imp_a), unsafe_allow_html=True)
                st.markdown("**Headline B** (green words help B win, red words hurt it)")
                st.markdown(highlight(imp_b), unsafe_allow_html=True)
                st.caption(f"Occlusion importance: change in win probability when the word is removed. "
                           f"{len(imp_a) + len(imp_b)} variants scored in {secs:.1f} s.")
    st.caption("Negativity = VADER share of negative words (0 to 1).")

# ---- Rewrite ----------------------------------------------------------------------------------
with tab_rewrite:
    st.subheader("Rewrite a headline")
    st.caption(f"A small LLM ({inf.GENERATOR}) writes candidates on your CPU; each is checked for negativity, "
               "clickbait and informativeness (and optionally faithfulness), then ranked by the click judge. "
               "The project's full experiment used a 3B generator and 20 candidates on a GPU.")
    rchoice = st.selectbox("Example story or write your own", list(REWRITE_EXAMPLES))
    ex_orig, ex_story = REWRITE_EXAMPLES[rchoice]
    original = st.text_input("Original headline", ex_orig, key=f"orig_{rchoice}", max_chars=inf.MAX_CHARS)
    story = st.text_area("Story text (what the article is about)", ex_story, key=f"story_{rchoice}",
                         max_chars=2000)
    n = st.slider("Number of candidates", 3, 10, 6)
    check_faith = st.checkbox("Check faithfulness with an NLI model (slower; downloads ~700 MB the first time)")

    if st.button("Rewrite", type="primary", disabled=not judge_ok):
        try:
            original = inf.validate_headline(original, "Original headline")
            if len(story.split()) < 5:
                raise inf.InputError("Please add a sentence or two of story text: the checks compare "
                                     "each rewrite with the story.")
            start = time.perf_counter()
            with st.spinner("Writing candidates..."):
                cands = inf.generate_candidates(original, story, n=n)
            with st.spinner("Scoring candidates..."):
                df = inf.score_candidates(original, story, cands, check_faith)
            elapsed = time.perf_counter() - start
        except inf.InputError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Rewriting failed: {e}")
        else:
            best = df.iloc[0]
            if best["passes all checks"]:
                st.success(f"**Best rewrite:** {best['headline']}  \n"
                           f"P(beats original) = {best['P(beats original)']:.2f}")
            else:
                st.warning(f"No candidate passed every check. Highest-scoring: {best['headline']}")
            fmt = {"P(beats original)": "{:.2f}", "negativity": "{:.2f}"}
            if check_faith:
                fmt["contradiction"] = "{:.2f}"
            st.dataframe(df.style.format(fmt), width="stretch", hide_index=True)
            st.caption(f"Original negativity: {inf.negativity(original):.2f}. Total time: {elapsed:.1f} s. "
                       "Caution: the click judge tends to reward vague clickbait, which is why candidates that "
                       "pass the checks are ranked first.")

# ---- Results ----------------------------------------------------------------------------------
with tab_results:
    st.subheader("Final results on unseen data")
    path = "reports/final_results.csv"
    if os.path.exists(path):
        st.dataframe(pd.read_csv(path), width="stretch", hide_index=True, height=460)
    else:
        st.info("reports/final_results.csv not found. Run `python -m src.final_eval report`.")
    st.markdown(
        "- Confirmatory set: 11,761 headline pairs from 2,488 stories never used in development.\n"
        "- Best single model: Qwen2.5-1.5B + LoRA (0.772). DeBERTa (0.753) is used here because it is "
        "8x smaller and fast on a CPU.\n"
        "- Negativity alone predicts the winner only slightly better than chance (0.519).")
