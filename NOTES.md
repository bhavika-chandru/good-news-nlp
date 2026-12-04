# Project notes and decision log

## Data
- Upworthy Research Archive, exploratory file only. Confirmatory file kept untouched for the final evaluation.
- The 03.12.2020 release has no `problem` column, so tests created between 25 Jun 2013 and 10 Jan 2014 (possibly broken randomisation) are dropped by date: 4,278 packages, 1,050 tests.
- Kept only tests where every package used the same image, so CTR differences come from the headline.
- Dropped repeated headlines within a test (image-only variants): 7,586 rows.
- `excerpt` is mostly a site-wide tagline, so not used. `lede` (HTML stripped) is kept as the story text for the faithfulness check. It was not shown to readers during the tests.
- Pairs kept only if the two-proportion z-test gives p < 0.05: 4,588 pairs in 1,289 tests.

## Leakage and reproducibility
- Leak found: Upworthy re-tested some stories in new tests, so splitting by test let 67 validation pairs share a story with training. Fixed by linking tests that share a headline or story text and splitting by story group. Now zero overlap.
- Non-determinism found: tied values were ordered differently in pandas 3.0.5 and 3.1.1, which changed the split. Fixed with stable sorts and tie-breaks. A unit test checks that shuffling the input rows gives the same split.
- Final split (significant pairs): train 3,212, val 648, test 728.
- Data files (CSV, embedding cache) are kept out of git: `.gitignore` excludes everything under `data/raw` and `data/processed`.

## Baselines
- Negativity rule (VADER): ties (equal negativity) in about 37% of pairs, broken by a seeded coin flip. Val accuracy 0.511, non-tied 0.524. On train+val (3,860 pairs, 2,556 non-tied), non-tied accuracy 0.549, 95% CI [0.522, 0.578] (bootstrap over story groups): a small but real negativity effect.
- TF-IDF + logistic regression on the difference vector, no intercept (swapping A and B flips the prediction). Best C = 1, val accuracy 0.634.
- Words linked to winning: she, her, response, seen, tell, did. Linked to losing: your, help, save, rights, we, family, love. Hypothesis: advocacy and appeal language loses, narrative and curiosity language wins.

## Model A: frozen embeddings
- bge-small embeddings + logistic regression on the difference vector: best C = 0.01 (peak inside the tested range), val accuracy 0.713.

## Model B: DeBERTa-v3-base cross-encoder
- Reads both headlines together. Swap augmentation in training, symmetric prediction (both orders averaged).
- First single run: val accuracy 0.736 at epoch 2, overfits afterwards (train loss 0.02 by epoch 4).
- Bug: transformers 5 loaded DeBERTa in float16 by default, giving NaN loss and constant predictions. Fixed by loading with dtype=torch.float32.
- Colab disconnected several times (free GPU limits). Notebooks now save each run as it finishes and skip finished runs on restart; long runs moved to Kaggle (Save & Run All runs in the background).

### Multi-seed runs (6 runs, 3 epochs each, best epoch kept)

| Learning rate | Seed 42 | Seed 43 | Seed 44 | Mean ± std |
|---|---|---|---|---|
| 2e-5 | 0.755 (ep 3) | 0.744 (ep 2) | 0.742 (ep 2) | 0.747 ± 0.007 |
| 1e-5 | 0.756 (ep 3) | 0.755 (ep 3) | 0.741 (ep 3) | 0.751 ± 0.008 |

- Chose lr 1e-5: same accuracy as 2e-5 but overfits less (train loss 0.26 to 0.31 at epoch 3, against 0.06 to 0.11), and the best epoch is always the last.
- The first single run (0.736) was at the low end, which is why multiple seeds were needed.

### Significance on validation: DeBERTa (lr 1e-5) vs Model A (0.713)

| Seed | Accuracy | Gap | McNemar p | Bootstrap 95% CI (by story) |
|---|---|---|---|---|
| 42 | 0.756 | +4.3 | 0.036 | [-1.2, +9.5] |
| 43 | 0.755 | +4.2 | 0.036 | [-1.1, +9.2] |
| 44 | 0.741 | +2.8 | 0.187 | [-2.5, +8.1] |

- McNemar assumes pairs are independent, but pairs from the same story are correlated. The story-level bootstrap accounts for this, and its CI includes zero for every seed.
- Conclusion: DeBERTa is consistently 3 to 4 points better, but validation has too few stories to show this is significant. This led to cross-validation.

## Model C: Qwen2.5-1.5B-Instruct
- Prompt: two headlines, "which got more clicks? Answer A or B". Prediction read from the scores of the tokens "A" and "B"; both orders averaged to remove position bias.
- Zero-shot (no training): 0.574 on all 3,860 pairs.
- LoRA (r 16, attention layers, 1 epoch, lr 1e-4, float32), same 5 folds as below: 0.753.
- Kaggle fix: removed the preinstalled torchao (version 0.10), which crashed peft.

## 5-fold cross-validation by story (train+val, 3,860 pairs, 1,000 stories)
- Folds assigned by story group, balanced by number of pairs; test split never touched.
- Hyperparameters fixed in advance (chosen on the validation split); DeBERTa and LoRA use the last epoch, so nothing is tuned on the scored folds.

| Model | CV accuracy |
|---|---|
| Negativity rule | 0.531 |
| LLM zero-shot (Qwen2.5-1.5B) | 0.574 |
| TF-IDF + LR | 0.641 |
| Embeddings + LR (Model A) | 0.699 |
| DeBERTa cross-encoder (Model B) | 0.752 |
| LLM + LoRA (Model C) | 0.753 |
| Ensemble B + C (average of probabilities) | 0.774 |

- DeBERTa per fold: 0.765, 0.754, 0.733, 0.760, 0.747.
- DeBERTa vs Model A: +5.2 points, CI [+3.2, +7.3], McNemar 597 vs 395, p < 0.0001. Significant.
- LLM LoRA vs zero-shot: +18.0 points, CI [+15.6, +20.4]. Significant. Fine-tuning on A/B data matters far more than LLM size.
- LLM LoRA vs DeBERTa: -0.1 points, CI [-1.9, +1.6]. Equivalent within about 2 points; DeBERTa is 8x smaller and much faster at prediction time.
- The two disagree on 800 of 3,860 pairs (21%).
- Ensemble (equal-weight average, nothing tuned) vs DeBERTa: +2.3 points, CI [+1.3, +3.2], McNemar 177 vs 90. Significant.

## Error analysis (120 ensemble errors: 60 most confident, 60 random)
- Labels drafted with an LLM and reviewed by me (5 of 120 changed).
- Main categories: curiosity_gap 27%, more_specific 24%, length_or_style 18%, reader_address 12%.
- Curiosity gaps cut both ways: a vague tease often beat a headline with hard numbers, but not always. The model can't tell which will happen.
- Negativity was rarely the reason: 5 negative winners vs 7 positive. Positive headlines can win.
- Headlines about the writer's own feelings ("can't stop smiling", "in tears") lost repeatedly.
- Only 5 errors were near-identical wording, so most errors are real misjudgements, not noise.

## Part B: headline rewriter (176 held-out test stories)
- Generator Qwen2.5-3B-Instruct. Selector = DeBERTa (train+val); evaluator = Qwen 1.5B LoRA (train+val), never used for picking.
- Original = the best human headline of each story (the A/B winner). Judge score = P(rewrite beats original), 0.5 = as good.

| Method | Judge | Beats orig. | Negativity | Non-negative | Contradicted |
|---|---|---|---|---|---|
| Original human | 0.50 | - | 0.114 | 53% | - |
| Simple prompt | 0.19 | 9% | 0.051 | 90% | 28% |
| Guided prompt | 0.21 | 17% | 0.074 | 78% | 7% |
| Best of 5 | 0.28 | 23% | 0.017 | 98% | 0.6% |
| Best of 10 | 0.36 | 31% | 0.015 | 99% | 0.6% |
| Best of 20 | 0.38 | 34% | 0.014 | 99% | 0.6% |

- Best-of-20 vs simple prompt: +19 points, CI [+14, +24]. Reranking works; prompting alone barely helps.
- The simple "make it positive" prompt contradicts the story 28% of the time.
- Cost of the negativity filter: 3.5 points, CI [+1.1, +6.3]. Cost of the faithfulness filter: 1.8 points, CI [+0.6, +3.5].
- N 10 to 20: +2 points, not significant (diminishing returns).
- Clickbait creep: 21% of best-of-20 picks contain "won't believe" (1% of human headlines), 44% start with "You". The judges, trained on 2013-2015 Upworthy, reward curiosity-gap templates; NLI does not catch vague headlines.
- Guided prompt took "speak to the reader" too literally ("You Reader", "Directly You").

## Part B v2: informativeness constraint
- Filter: at least 2 content words shared with story/original, no template phrases, "you" at most once. Candidates reused from v1.
- Template rate (wider phrase list than the "won't believe" count above) 31% -> 6%; shared words 1.8 -> 2.4; "you" per headline 1.02 -> 0.74; negativity and contradiction unchanged.
- Cost: -13 points of judge score, CI [-17, -9] (-23 on the 98 stories where the pick changed).
- Within v1 picks, template headlines scored 0.57 vs 0.29 for non-template: the judge rewards clickbait, so its score is not a pure quality measure. Motivates human evaluation.
- Limitations: some templates still slip through ("You'll never guess", "Discover"); 26 stories fell back (no candidate passed every filter).

## Final evaluation (trained on all train+val; evaluated once)
- Confirmatory file: 16,862 clean tests; 8,121 dropped because the story also appears in the exploratory file (re-tests). 11,761 significant pairs in 2,488 stories.

| Model | CV (dev) | Test split (728) | Confirmatory (11,761) |
|---|---|---|---|
| Negativity | 0.531 | 0.536 | 0.519 [0.508, 0.531] |
| TF-IDF | 0.641 | 0.646 | 0.644 [0.632, 0.656] |
| Embeddings | 0.699 | 0.724 | 0.709 [0.698, 0.720] |
| DeBERTa | 0.752 | 0.751 | 0.753 [0.743, 0.764] |
| LLM LoRA | 0.753 | 0.755 | 0.772 [0.761, 0.782] |
| Ensemble | 0.774 | 0.760 | 0.774 [0.764, 0.785] |

- Confirmatory accuracies match cross-validation within about 2 points for every model: no leakage or overfitting to development data.
- DeBERTa vs embeddings: +4.4, CI [+3.3, +5.6]. Ensemble vs DeBERTa: +2.1, CI [+1.6, +2.6].
- LLM LoRA vs DeBERTa: +1.8, CI [+0.8, +2.8], significant on confirmatory (tied in CV). Final models had ~25% more training data than CV folds; possible reason, not tested.
- Ensemble vs LLM LoRA: +0.3, CI [-0.6, +1.1], not significant. On new data the ensemble adds nothing over the LLM alone; best single model = LLM LoRA. DeBERTa chosen for the demo (8x smaller, faster, 1.8 points lower).
- Test split agrees but is imprecise (about ±4 points, 176 stories).

## Demo
- Streamlit app (`demo/app.py`): compare two headlines, rewrite a headline, final results. Judge = DeBERTa trained on train+val (`notebooks/09_train_demo_model.ipynb`), 184M parameters, 746 MB.
- Default example is a held-out test pair (orangutan headlines; the humorous one won 1.62% vs 0.17%). The first default was a training pair, which the model had memorised (98% confident), so it was replaced.
- Speed on a laptop CPU: about 1.6 s per comparison; about 50 s to generate and check 6 rewrites with Qwen2.5-0.5B.
- Bug fixed: with the NLI check off, every candidate was marked "faithful". Now the column only appears when the check runs.
- Demo check (Qwen 0.5B, "Meet A Guy Who Makes A Living Making America Look Bad"): NLI flagged 5 of 6 candidates as contradictions (≥0.99), including "Fixes Our Broken Immigration System". The sixth ("Meet a Diplomat Who Sells His Nation's Image") passed with 0.01 although the diplomat is invented. The contradiction check misses unsupported additions (neutral); requiring entailment would catch them but is too strict for short headlines. Limitation for the report.

## Docker
- CPU-only image (python:3.11-slim, CPU PyTorch, demo-only requirements in `requirements-demo.txt`). Judge mounted as a volume, not baked into the image.
- First build failed at runtime: scikit-learn was missing from the demo requirements (used for stop words). Fixed.
- About 1 s per comparison inside the container.

## Repository restructure for the brief (4 Dec)
- Layout now follows the required structure: `app.py` at the root (was `demo/app.py`), `models/advanced.py` (DeBERTa and LLM judges as classes), `models/utils.py`, `src/training.py` (train either model from the config: `python -m src.training --model deberta`), `src/evaluation.py` (accuracy, log loss, Brier, story bootstrap), `src/inference.py` (was `src/demo_models.py`), `notebooks/exploration.ipynb`, `notebooks/analysis.ipynb`, `data/scripts/download_data.py`, `tests/test_model.py`.
- Training settings moved into `configs/config.yaml` (`training:` section). `src/training.py` was smoke-tested on CPU with a tiny local model; the paper's GPU numbers come from the Kaggle notebooks, which use the same procedure.
- Demo: example inputs from held-out test pairs (with the real result), input validation (empty, no letters, over 300 characters, identical headlines), word importance by occlusion (remove one word, re-score), all variants scored in one batch.
- Tests: 34 (was 18). `tests/test_model.py` builds tiny random DeBERTa and Qwen2 models offline to test forward pass, order symmetry, a training step and save/reload.
- Type hints and docstrings on every public function; PEP 8 checked with pycodestyle (max line 120, `setup.cfg`).
- Exploration notebook confirms the split: train 826 stories, val 174, test 176; A won in 50.3% of pairs.
- Report: `report.pdf` (10 pages + references), LaTeX source in `reports/report_source/`.

## To do
- Final check and submit (no video needed).
