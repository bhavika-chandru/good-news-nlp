# Making Good News Win

Predicting which headline wins a real A/B test, and rewriting headlines to be engaging, non-negative and faithful to the story.

NLP final project, AIDAMS Year 3 (ESSEC / CentraleSupélec), Prof. Benjamin Dallard. Author: Bhavika Chandru.

## Overview

News outlets learn from A/B tests that negative, alarming headlines get clicks. This project asks two questions using 32,000+ real headline experiments from Upworthy:

- **Part A (prediction):** given two headlines for the same story, which one got more clicks? I compare simple baselines (a negativity rule, TF-IDF) with three architectures: sentence embeddings + logistic regression, a fine-tuned DeBERTa-v3 cross-encoder, and a LoRA-tuned Qwen2.5-1.5B LLM.
- **Part B (generation):** can we rewrite a headline so it is predicted to win, without being more negative, without clickbait templates, and without contradicting the story?

## Main results

Accuracy at predicting the winning headline on data never used during development (95% CIs from a story-level bootstrap).

| Model | Confirmatory set (11,761 pairs, 2,488 stories) | Held-out test split (728 pairs) |
|---|---|---|
| Negativity rule (VADER) | 0.519 [0.508, 0.531] | 0.536 |
| TF-IDF + logistic regression | 0.644 [0.632, 0.656] | 0.646 |
| bge-small embeddings + LR | 0.709 [0.698, 0.720] | 0.724 |
| DeBERTa-v3-base cross-encoder | 0.753 [0.743, 0.764] | 0.751 |
| Qwen2.5-1.5B + LoRA | 0.772 [0.761, 0.782] | 0.755 |
| Ensemble (DeBERTa + LoRA) | 0.774 [0.764, 0.785] | 0.760 |

Key findings:
- Negativity alone barely beats chance at choosing between two versions of the same story (0.519).
- DeBERTa beats embeddings by 4.4 points [3.3, 5.6]; the LoRA LLM beats DeBERTa by 1.8 [0.8, 2.8]; the ensemble and the LLM are not significantly different.
- Most errors involve curiosity gaps (27%), the other headline being more specific (24%), length or style (18%) and addressing the reader directly (12%).
- Part B: picking the best of 20 rewrites with the click model beats the original in 34% of stories with 0.6% contradictions, but the click model rewards clickbait. Filtering for informative headlines cut template clickbait from 31% to 6% at a cost of 13 points in predicted win rate.

Full numbers: `reports/final_results.csv`. Decisions and intermediate results: `NOTES.md`.

## Dataset

[Upworthy Research Archive](https://osf.io/jd64p/) (Matias et al., 2021, CC BY 4.0). Download the two package files from OSF and put them in `data/raw/`:

```
data/raw/upworthy-archive-exploratory-packages-03.12.2020.csv
data/raw/upworthy-archive-confirmatory-packages-03.12.2020.csv
```

The exploratory file is used for all development. The confirmatory file is used once, at the end, for the final evaluation.

Filtering (`src/preprocessing.py`, settings in `configs/config.yaml`):
- drop tests in the documented problem window (25 Jun 2013 to 10 Jan 2014)
- keep tests where headlines share the same image, so only the text differs
- at least 1,000 impressions per headline, and a significant difference in click rate (two-proportion z-test, p < 0.05)
- build headline pairs labelled by which one won
- split by **story**, not by test (headlines and ledes reused across tests are grouped with union-find), so the same story never appears in both training and evaluation

Result: 4,588 significant pairs (train 3,212 / val 648 / test 728).

## Installation

Python 3.11. On Windows PowerShell:

```bash
git clone https://github.com/bhavika-chandru/good-news-nlp.git
cd good-news-nlp
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

CPU steps (laptop):

```bash
python -m src.preprocessing --config configs/config.yaml   # filter and split
python -m models.baseline                                   # negativity rule
python -m models.baseline_tfidf                             # TF-IDF + LR
python -m models.embedding_model                            # embeddings + LR
python -m src.make_folds                                    # 5 folds by story
python -m src.cross_validate                                # CV for the 3 CPU models
python -m src.significance <predictions_A.csv> <predictions_B.csv>
python -m src.ensemble <pred1.csv> <pred2.csv> --out <out.csv>
```

GPU steps (Kaggle, T4), in `notebooks/`:

| Notebook | What it does |
|---|---|
| `02_deberta_cross_encoder` | Fine-tune DeBERTa-v3-base on pairs (both orders, symmetric prediction) |
| `03_deberta_multi_seed` | Same model over several seeds |
| `04_deberta_cross_validation` | 5-fold CV for DeBERTa |
| `05_llm_zeroshot_lora` | Qwen2.5-1.5B zero-shot and LoRA fine-tuning |
| `06_headline_rewriter`, `07_headline_rewriter_v2` | Part B: generate, filter and rank rewrites |
| `08_final_evaluation` | GPU models on the test split and confirmatory set |
| `09_train_demo_model` | Train the DeBERTa judge used by the demo |

Final evaluation (run once):

```bash
python -m src.make_confirmatory      # confirmatory pairs, overlapping stories removed
python -m src.final_eval predict     # CPU models
python -m src.final_eval report      # all models, with bootstrap CIs
```

Error analysis:

```bash
python -m src.error_analysis sample --predictions <cv_predictions.csv>
python -m src.error_analysis summarise --labels reports/error_sample_labelled.csv
```

## Demo

A Streamlit app with three tabs: compare two headlines (shows the predicted winner, confidence, negativity and inference time), rewrite a headline (candidates with every check shown), and the final results. The sidebar shows model size and parameter count.

The trained judge (`models/deberta_judge/`, about 750 MB) is not in the repo. Create it with `notebooks/09_train_demo_model.ipynb` and unzip it into `models/deberta_judge/`.

```bash
streamlit run demo/app.py
```

On a laptop CPU: about 1 to 1.6 s per comparison; about 50 s to write and check 6 rewrites with Qwen2.5-0.5B (the experiments used Qwen2.5-3B and 20 candidates on a GPU).

## Docker

CPU-only image of the demo. The judge is mounted, not copied into the image.

```bash
docker build -t good-news-demo .
docker run -p 8501:8501 -v "${PWD}/models/deberta_judge:/app/models/deberta_judge" good-news-demo
```

Then open http://localhost:8501.

## Tests

```bash
pytest
```

18 tests covering preprocessing (filters, pairing, story split and its reproducibility), significance tests, fold creation, ensembling, error-analysis sampling and the informativeness checks.

## Project structure

```
good-news-nlp/
├── configs/config.yaml        # paths, seed, filtering and split settings
├── data/raw/, data/processed/ # not committed
├── demo/app.py                # Streamlit demo
├── models/                    # baselines and embedding model
├── notebooks/                 # GPU training and evaluation (Kaggle)
├── reports/                   # final results, error analysis
├── src/                       # preprocessing, CV, significance, evaluation, demo helpers
├── tests/
├── Dockerfile, requirements-demo.txt
├── requirements.txt
├── NOTES.md                   # decision log
└── README.md
```

## Limitations

- The data are Upworthy readers in 2013 to 2015. What won then may not win now or elsewhere.
- Prediction is pairwise: the models say which of two headlines wins, not how many clicks a headline gets.
- The click model rewards curiosity-gap clickbait, so Part B needs explicit filters against it.
- The faithfulness check catches contradictions but not invented details that the story does not mention.
- Part B is evaluated with models, not human readers.

## Use of AI tools

I used Claude (Anthropic) as a coding and writing assistant throughout: planning, writing and debugging code, and drafting text. Error-analysis labels were drafted with an LLM and reviewed by me (5 of 120 changed). All design decisions, runs and results were checked by me.

## References

- Matias, J. N., Munger, K., Aubin Le Quere, M., & Ebersole, C. (2021). The Upworthy Research Archive, a time series of 32,487 experiments in U.S. media. *Scientific Data*, 8, 195.
- Robertson, C. E., Pröllochs, N., Schwarzenegger, K., Pärnamets, P., Van Bavel, J. J., & Feuerriegel, S. (2023). Negativity drives online news consumption. *Nature Human Behaviour*, 7, 812–822.
- He, P., Gao, J., & Chen, W. (2023). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. *ICLR*.
- Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
- Hutto, C., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *ICWSM*.