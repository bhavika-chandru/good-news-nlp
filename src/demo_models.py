"""Model loading and scoring used by the Streamlit demo (CPU-friendly)."""

import os
import re
import time
from functools import lru_cache

import numpy as np
import torch
from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer)
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

JUDGE_DIR = os.environ.get("JUDGE_DIR", "models/deberta_judge")
GENERATOR = os.environ.get("GENERATOR", "Qwen/Qwen2.5-0.5B-Instruct")
NLI_MODEL = os.environ.get("NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")

_vader = SentimentIntensityAnalyzer()

GUIDED = ("You write headlines for a news website. Write ONE new headline for the story below.\n\n"
          "Story: {story}\nCurrent headline: {original}\n\n"
          "Rules:\n"
          "- Stay faithful to the story: no facts it does not support.\n"
          "- Keep it hopeful or neutral, never alarming or negative.\n"
          "- Be concrete: a person, a place, a number, if the story has one.\n"
          "- No clickbait phrases like \"you won't believe\".\n"
          "- Under 20 words.\n\n"
          "Reply with the headline only.")


def negativity(text: str) -> float:
    return _vader.polarity_scores(text)["neg"]


def compound(text: str) -> float:
    return _vader.polarity_scores(text)["compound"]


def folder_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return total / 1e6


@lru_cache(maxsize=1)
def load_judge():
    """The trained DeBERTa click judge (cross-encoder), on CPU, in eval mode."""
    if not os.path.isdir(JUDGE_DIR):
        raise FileNotFoundError(f"No trained judge in '{JUDGE_DIR}'. Download it from the "
                                "09_train_demo_model notebook and unzip it there.")
    tok = AutoTokenizer.from_pretrained(JUDGE_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(JUDGE_DIR, dtype=torch.float32).eval()
    n_params = sum(p.numel() for p in model.parameters())
    return tok, model, n_params, folder_size_mb(JUDGE_DIR)


@torch.no_grad()
def win_probability(a_list, b_list):
    """P(headline a gets more clicks than headline b), averaged over both orders."""
    tok, model, _, _ = load_judge()

    def run(x, y):
        enc = tok(list(x), list(y), truncation=True, max_length=64, padding=True, return_tensors="pt")
        return torch.softmax(model(**enc).logits.float(), -1)[:, 1].numpy()

    return (run(a_list, b_list) + 1 - run(b_list, a_list)) / 2


def compare(a: str, b: str) -> dict:
    start = time.perf_counter()
    p = float(win_probability([a], [b])[0])
    ms = (time.perf_counter() - start) * 1000
    return {"prob_a": p, "ms": ms, "neg_a": negativity(a), "neg_b": negativity(b)}


@lru_cache(maxsize=1)
def load_generator():
    tok = AutoTokenizer.from_pretrained(GENERATOR)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(GENERATOR, dtype=torch.float32).eval()
    return tok, model


def clean_headline(text: str) -> str:
    line = next((l for l in text.strip().splitlines() if l.strip()), "")
    line = re.sub(r'^(new )?headline\s*:\s*', "", line.strip(), flags=re.I)
    return line.strip().strip('"“”\'*').strip()


@torch.no_grad()
def generate_candidates(original: str, story: str, n: int = 6, seed: int = 42) -> list[str]:
    tok, model = load_generator()
    torch.manual_seed(seed)
    prompt = GUIDED.format(story=story[:600], original=original)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tok([text], return_tensors="pt")
    out = model.generate(**enc, do_sample=True, temperature=0.9, top_p=0.95, max_new_tokens=40,
                         num_return_sequences=n, pad_token_id=tok.pad_token_id)
    heads = [clean_headline(t) for t in tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return list(dict.fromkeys(h for h in heads if h))   # drop empties and duplicates, keep order


@lru_cache(maxsize=1)
def load_nli():
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL, dtype=torch.float32).eval()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    return tok, model, labels


@torch.no_grad()
def contradiction(premise: str, hypotheses: list[str]) -> np.ndarray:
    tok, model, labels = load_nli()
    enc = tok([premise] * len(hypotheses), hypotheses, truncation=True, max_length=320,
              padding=True, return_tensors="pt")
    return torch.softmax(model(**enc).logits.float(), -1)[:, labels["contradiction"]].numpy()
