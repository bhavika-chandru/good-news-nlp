# Making Good News Win

Predicting which headline wins a real A/B test, and rewriting headlines to be engaging, non-negative and faithful to the story.

NLP final project, AIDAMS Year 3 (ESSEC / CentraleSupélec), Prof. Benjamin Dallard. Author: Bhavika Chandru. Full write-up: [`report.pdf`](report.pdf).

## Overview

Hans Rosling's *Factfulness* argues that most people see the world as worse than it is, partly because news media push dramatic, negative stories. Online, part of that selection is automated: outlets A/B test several headlines for each story and keep the one with the most clicks. Robertson et al. (2023) showed on the Upworthy archive that negative words raise click-through rates. If optimising for clicks rewards negativity, newsrooms are trained to publish more of it.

**Part A (prediction).** Given two headlines written for the same story and tested against each other, predict which got more clicks. Using 4,588 statistically significant headline pairs from the Upworthy Research Archive, split by story to prevent leakage, I compare two baselines (a negativity rule and TF-IDF + logistic regression) with three architectures: frozen sentence embeddings + logistic regression, a fine-tuned DeBERTa-v3 cross-encoder, and Qwen2.5-1.5B-Instruct with LoRA adapters.

**Part B (generation).** Rewrite a headline so it is predicted to beat the original while being no more negative, faithful to the story and not empty clickbait. A generate, filter and rerank pipeline samples 20 candidates with Qwen2.5-3B, filters them for negativity (VADER), contradiction (NLI) and clickbait, and ranks the rest with the click model; an independent model scores the final pick.

**Findings.** Negativity alone barely beats chance within a story (0.519 accuracy), while models that read both headlines reach 0.753 (DeBERTa) and 0.772 (LoRA) on 11,761 pairs never used in development. Rewrites beat the human A/B winner in a third of stories while being far less negative, but the click model rewards curiosity-gap clickbait; an informativeness filter cuts clickbait from 31% to 6% at a cost of 13 points of predicted win rate. An analysis of 120 errors shows that curiosity gaps and specificity, not negativity, are what the models misjudge.

## Main results

Accuracy at predicting the winning headline (95% CIs from a story-level bootstrap; chance = 0.5).

| Model | 5-fold CV (dev) | Test split (728 pairs) | Confirmatory (11,761 pairs) |
|---|---|---|---|
| Negativity rule (VADER) | 0.531 | 0.536 | 0.519 [0.508, 0.531] |
| TF-IDF + logistic regression | 0.641 | 0.646 | 0.644 [0.632, 0.656] |
| bge-small embeddings + LR | 0.699 | 0.724 | 0.709 [0.698, 0.720] |
| DeBERTa-v3-base cross-encoder | 0.752 | 0.751 | 0.753 [0.743, 0.764] |
| Qwen2.5-1.5B + LoRA | 0.753 | 0.755 | 0.772 [0.761, 0.782] |
| Ensemble (DeBERTa + LoRA) | 0.774 | 0.760 | 0.774 [0.764, 0.785] |

## Installation

**Prerequisites**
- Python 3.10+ (developed on 3.11; tested up to 3.13)
- About 4 GB of free disk space for models
- CUDA GPU only for training DeBERTa / the LLM (a free Kaggle or Colab T4 is enough); everything else, including the demo, runs on CPU
- Docker (optional, for the containerised demo)

**Setup**

```bash
git clone https://github.com/bhavika-chandru/good-news-nlp.git
cd good-news-nlp
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest                             # 34 tests, about 10 seconds
```

## Dataset

[Upworthy Research Archive](https://osf.io/jd64p/) (Matias et al., 2021, CC BY 4.0): 32,487 headline A/B tests run by Upworthy in 2013 to 2015, released as an exploratory file (development) and a confirmatory file (held back for confirming findings).

**Download**

```bash
python data/scripts/download_data.py                 # exploratory file
python data/scripts/download_data.py --confirmatory  # confirmatory file, for the final evaluation only
```

If OSF blocks the script, download the two `*-packages-03.12.2020.csv` files by hand into `data/raw/` (see `data/scripts/README.md`).

**Preprocessing** (`src/preprocessing.py`, settings in `configs/config.yaml`)

| Step | Rows | Tests |
|---|---|---|
| Raw exploratory packages | 22,666 | 4,873 |
| Problem window dropped (25 Jun 2013 to 10 Jan 2014), at least 1,000 impressions, duplicates removed | 10,788 | 3,820 |
| Same image in every package (only the text differs) | 10,181 | 3,615 |
| All headline pairs within a test | 16,481 | 1,855 |
| Significant pairs (two-proportion z-test, p < 0.05) | 4,588 | 1,289 |

**Splits.** Pairs are split by **story group**: tests that share a headline or lede are linked with union-find, so a re-tested story never appears in two splits. Sorting is stable, so the split is identical across pandas versions (a unit test checks this).

| Split | Pairs | Stories | Headline A won | Used for |
|---|---|---|---|---|
| Train | 3,212 | 826 | 50.6% | Training |
| Validation | 648 | 174 | 50.9% | Hyperparameter choice |
| Test | 728 | 176 | 48.5% | Final evaluation, Part B |
| Confirmatory | 11,761 | 2,488 | | Final evaluation, once |

Classes are balanced (A won in 50.3% of all pairs). The confirmatory set excludes 8,121 tests whose story also appears in the exploratory file.

```bash
python -m src.preprocessing --config configs/config.yaml   # pairs_all.csv, pairs_significant.csv
python -m src.make_folds                                    # 5 folds by story (train + val)
python -m src.make_confirmatory                             # confirmatory pairs
```

`notebooks/exploration.ipynb` shows the data distributions and the filtering funnel.

## Model Architecture

Every model outputs P(headline A beats headline B) and gives the same answer whichever headline is shown first.

| Model | Code | Description |
|---|---|---|
| Negativity rule | `models/baseline.py` | The more VADER-negative headline wins; ties broken by a seeded coin flip. No training. |
| TF-IDF + LR | `models/baseline_tfidf.py` | Unigram + bigram TF-IDF; features = TF-IDF(A) minus TF-IDF(B); logistic regression without intercept, so swapping A and B flips the prediction. |
| Embeddings + LR (Model A) | `models/embedding_model.py` | bge-small-en-v1.5 (33M) embeds each headline alone; same difference features. |
| DeBERTa cross-encoder (Model B) | `models/advanced.py` (`CrossEncoderJudge`) | DeBERTa-v3-base (184M) reads "[CLS] A [SEP] B [SEP]" so attention compares the two headlines word by word. |
| LLM judge (Model C) | `models/advanced.py` (`LLMJudge`) | Qwen2.5-1.5B-Instruct asked "Which headline got more clicks? A or B"; prediction read from the scores of the tokens "A" and "B"; LoRA adapters trained on the outcomes. |
| Ensemble | `src/ensemble.py` | Equal-weight average of DeBERTa and LoRA. |

The pair models score both orders and average them: P(A wins) = ½ [f(A, B) + 1 − f(B, A)].

**Hyperparameters and how they were chosen**

| Model | Setting | Choice |
|---|---|---|
| TF-IDF + LR | C = 1 | Grid 0.01 to 10 on validation |
| Embeddings + LR | C = 0.01 | Grid 0.0003 to 1 on validation (peak inside the range) |
| DeBERTa | lr 1e-5, 3 epochs (last kept), batch 16, max length 64, AdamW (weight decay 0.01), 10% warmup, swap augmentation, float32 | 2 learning rates × 3 seeds on validation: 1e-5 gave the same accuracy as 2e-5 (0.751 vs 0.747) with less overfitting |
| Qwen + LoRA | rank 16, alpha 32, dropout 0.05 on q/k/v/o, lr 1e-4, 1 epoch, batch 8 × 2 accumulation, max length 160 | Standard LoRA settings, not tuned (GPU budget) |

All settings are in `configs/config.yaml`; seed 42 everywhere.

## Training

```bash
# CPU models (laptop): fit on train, choose C on validation
python -m models.baseline
python -m models.baseline_tfidf
python -m models.embedding_model

# DeBERTa cross-encoder (GPU): train on train, validation accuracy after each epoch
python -m src.training --config configs/config.yaml --model deberta

# Final demo judge on train + validation, saved to models/deberta_judge
python -m src.training --config configs/config.yaml --model deberta --final

# Qwen2.5-1.5B + LoRA (GPU)
python -m src.training --config configs/config.yaml --model lora

# Quick CPU smoke test
python -m src.training --model deberta --max-pairs 64 --epochs 1
```

The GPU runs reported in the paper were run as Kaggle notebooks with the same procedure (`notebooks/02` to `05`, `08`, `09`); they save each run as it finishes and resume after a disconnect.

## Evaluation

**Metrics and why**
- **Accuracy** at choosing the winner: the question a newsroom asks. Classes are balanced and every model is order-consistent, so chance is exactly 0.5.
- **Log loss and Brier score** (`src/evaluation.py`): how good the probabilities are, used for the demo's confidence.
- **Story-level bootstrap CIs**: pairs from the same story are correlated, so whole stories are resampled; a pair-level CI would be too narrow.
- **McNemar test and paired story bootstrap** between models (`src/significance.py`). On validation McNemar called DeBERTa significantly better than embeddings while the story bootstrap did not, which is why model comparisons use 5-fold CV by story.
- **Part B:** judge score P(rewrite beats original) from an independent evaluator, share beating the original, VADER negativity, NLI contradiction rate, clickbait-template rate.

**Protocol.** 5-fold cross-validation by story on train + validation for model comparison; then each model retrained on train + validation and scored **once** on the test split and the confirmatory set.

```bash
python -m src.cross_validate                       # CV for the CPU models
python -m src.significance a.csv b.csv             # McNemar + story bootstrap
python -m src.final_eval predict                   # CPU models on test + confirmatory
python -m src.final_eval report                    # all models, writes reports/final_results.csv
python -m src.evaluation predictions.csv           # accuracy, CI, log loss, Brier for one file
python -m src.error_analysis sample --predictions data/processed/cv_predictions_ensemble.csv
python -m src.error_analysis summarise --labels reports/error_sample_labelled.csv
```

**Analysis of results** (details in `report.pdf` and `notebooks/analysis.ipynb`)
- Confirmatory accuracies match CV within 2 points for every model: no leakage or overfitting to the development data.
- Reading both headlines together beats frozen embeddings by 4.4 points [3.3, 5.6]. LoRA fine-tuning adds 18 points over the zero-shot LLM. The LoRA model beats DeBERTa by 1.8 points [0.8, 2.8] on the confirmatory set; the ensemble adds nothing significant over it.
- When two headlines differ in negativity, the more negative one wins only 54.9% of the time.
- Error analysis of 120 ensemble errors: curiosity gap 27%, more specific 24%, length or style 18%, reader address 12%; negativity explains fewer than one in ten.
- Part B: best-of-20 reranking beats the original in 34% of stories with 0.6% contradictions; the click judge rewards clickbait (template headlines score 0.57 vs 0.29).

## Demo

```bash
streamlit run app.py
```

Needs the trained judge in `models/deberta_judge/` (train it with `--final` above or notebook 09). The app has:
- **Compare:** two text boxes, example pairs from the held-out test split (with the real result), predicted winner, confidence bar, negativity, inference time, and optional word-importance highlighting (occlusion).
- **Rewrite:** candidate rewrites from Qwen2.5-0.5B on CPU with every check (judge score, negativity, clickbait, informativeness, optional NLI faithfulness).
- **Results:** the final evaluation table.
- Sidebar: model size (746 MB), parameters (184M), accuracy on unseen data. Invalid inputs (empty, no letters, over 300 characters, identical headlines) get a clear message.

Command line: `python -m src.inference "Headline A" "Headline B" --explain`

On a laptop CPU, one comparison takes about 1 to 1.6 s and six checked rewrites about 50 s.

## Docker

```bash
docker build -t good-news-demo .
docker run -p 8501:8501 -v "${PWD}/models/deberta_judge:/app/models/deberta_judge" good-news-demo
```

Then open http://localhost:8501. The image is CPU-only; the 746 MB judge is mounted at run time instead of being copied into the image.

## Project Structure

```
good-news-nlp/
├── app.py                      # Streamlit demo
├── configs/config.yaml         # paths, seed, filtering, split, training and rewriting settings
├── data/
│   ├── raw/                    # archive CSVs (not committed)
│   ├── processed/              # pairs, folds, predictions (not committed)
│   └── scripts/                # download_data.py + instructions
├── models/
│   ├── baseline.py             # negativity rule
│   ├── baseline_tfidf.py       # TF-IDF + logistic regression
│   ├── embedding_model.py      # bge-small embeddings + logistic regression
│   ├── advanced.py             # DeBERTa cross-encoder and LLM + LoRA judges
│   └── utils.py                # seeding, config, symmetry, swap augmentation
├── src/
│   ├── preprocessing.py        # filtering, pairs, story-group split
│   ├── training.py             # train DeBERTa / LoRA from the config
│   ├── evaluation.py           # metrics, bootstrap CIs
│   ├── inference.py            # compare, explain, rewrite (used by the demo)
│   ├── significance.py         # McNemar + paired story bootstrap
│   ├── cross_validate.py, make_folds.py, ensemble.py
│   ├── final_eval.py, make_confirmatory.py
│   ├── error_analysis.py       # error sampling and category summary
│   └── informative.py          # clickbait and informativeness checks
├── notebooks/
│   ├── exploration.ipynb       # data exploration
│   ├── analysis.ipynb          # results and error analysis figures
│   └── 02-09_*.ipynb           # GPU training and Part B (Kaggle)
├── reports/                    # final results, error labels, Part B summaries
├── tests/                      # 34 unit tests (pytest)
├── Dockerfile, .dockerignore, requirements-demo.txt
├── requirements.txt
├── NOTES.md                    # decision log
├── report.pdf
└── README.md
```

## Future Work

- **Human evaluation** of the rewrites: the click judge rewards clickbait, so only readers can tell whether informative rewrites are worse or only score worse.
- **A selector that cannot be gamed**: add the informativeness checks to the selector's training objective, and require entailment for named entities so invented details are caught.
- **Story context**: give the click model the lede, to tackle the largest failure mode (when readers want a tease versus the facts).
- **Other outlets and years**, larger models and more LLM seeds on the university GPU servers.

## Use of AI tools

I used Claude (Anthropic) as an assistant for planning, writing and debugging code, and drafting text. Error-analysis labels were drafted with an LLM and reviewed by me (5 of 120 changed). I made the design decisions, ran every experiment and checked every result.

## References

- Matias, J. N., Munger, K., Aubin Le Quere, M., & Ebersole, C. (2021). The Upworthy Research Archive, a time series of 32,487 experiments in U.S. media. *Scientific Data*, 8, 195.
- Robertson, C. E., et al. (2023). Negativity drives online news consumption. *Nature Human Behaviour*, 7, 812–822.
- Rosling, H., Rosling, O., & Rosling Rönnlund, A. (2018). *Factfulness*. Flatiron Books.
- He, P., Gao, J., & Chen, W. (2023). DeBERTaV3. *ICLR*.
- Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
- Qwen Team (2024). Qwen2.5 technical report. *arXiv:2412.15115*.
- Xiao, S., et al. (2023). C-Pack: Packaged resources to advance general Chinese embedding. *arXiv:2309.07597*.
- Hutto, C., & Gilbert, E. (2014). VADER. *ICWSM*.
- Laban, P., et al. (2022). SummaC: Re-visiting NLI-based models for inconsistency detection. *TACL*, 10.
- Gao, L., Schulman, J., & Hilton, J. (2023). Scaling laws for reward model overoptimization. *ICML*.

The full list of 16 references is in `report.pdf`.
