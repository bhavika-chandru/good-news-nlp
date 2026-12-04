"""Tests for the advanced models, the evaluation metrics and input validation.

The models are tiny, randomly initialised DeBERTa / Qwen2 networks built from a
config with a word-level tokenizer, so the tests run offline in a few seconds and
check the code paths (forward pass, symmetry, training step, save/load), not accuracy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (DebertaV2Config, DebertaV2ForSequenceClassification, PreTrainedTokenizerFast,
                          Qwen2Config, Qwen2ForCausalLM)

from models.advanced import CrossEncoderJudge, LLMJudge
from models.utils import set_seed, swap_augment, symmetric_probability
from src.evaluation import accuracy, brier_score, log_loss, story_bootstrap_ci, summarise
from src.inference import InputError, validate_headline

WORDS = ("a b this dog cat saved the world you won't believe what happened next "
         "scientists found new cure for cancer A B : ? . which headline").split()


def word_tokenizer(pair_template: bool) -> PreTrainedTokenizerFast:
    """Word-level tokenizer over a small vocabulary, built without any download."""
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
    vocab = {w: i for i, w in enumerate(specials + sorted(set(WORDS)))}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    if pair_template:
        tok.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]")


@pytest.fixture
def judge() -> CrossEncoderJudge:
    set_seed(0)
    tok = word_tokenizer(pair_template=True)
    config = DebertaV2Config(vocab_size=len(tok), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                             intermediate_size=32, max_position_embeddings=64, num_labels=2,
                             pad_token_id=tok.pad_token_id)
    return CrossEncoderJudge(DebertaV2ForSequenceClassification(config), tok, max_length=32)


A = ["this dog saved the world", "scientists found new cure for cancer", "you won't believe what happened next"]
B = ["the cat saved the world", "this cure for cancer", "a dog found a cat"]


def test_forward_pass_shape(judge: CrossEncoderJudge) -> None:
    logits = judge.first_wins_logits(A, B)
    assert logits.shape == (3, 2)
    assert torch.isfinite(logits).all()


def test_predictions_are_probabilities_and_order_independent(judge: CrossEncoderJudge) -> None:
    p_ab = judge.predict_proba(A, B)
    p_ba = judge.predict_proba(B, A)
    assert ((p_ab >= 0) & (p_ab <= 1)).all()
    np.testing.assert_allclose(p_ab + p_ba, 1.0, atol=1e-6)


def test_identical_headlines_give_exactly_one_half(judge: CrossEncoderJudge) -> None:
    np.testing.assert_allclose(judge.predict_proba(A, A), 0.5, atol=1e-6)


def test_training_steps_reduce_loss(judge: CrossEncoderJudge) -> None:
    a, b, y = swap_augment(A, B, [1, 1, 0])
    optimizer = torch.optim.AdamW(judge.model.parameters(), lr=1e-2)
    judge.model.train()
    first = judge.training_loss(a, b, y).item()
    for _ in range(20):
        loss = judge.training_loss(a, b, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert loss.item() < first


def test_save_and_reload_gives_same_predictions(judge: CrossEncoderJudge, tmp_path) -> None:
    before = judge.predict_proba(A, B)
    judge.save(tmp_path)
    reloaded = CrossEncoderJudge(DebertaV2ForSequenceClassification.from_pretrained(tmp_path),
                                 PreTrainedTokenizerFast.from_pretrained(tmp_path), max_length=32)
    np.testing.assert_allclose(reloaded.predict_proba(A, B), before, atol=1e-5)


def test_llm_judge_reads_answer_tokens_and_is_symmetric() -> None:
    set_seed(0)
    tok = word_tokenizer(pair_template=False)
    tok.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    config = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
                         pad_token_id=tok.pad_token_id)
    llm = LLMJudge(Qwen2ForCausalLM(config), tok, max_length=96)
    assert llm.id_a != llm.id_b
    assert llm.ab_logits(A, B).shape == (3, 2)
    p_ab, p_ba = llm.predict_proba(A, B), llm.predict_proba(B, A)
    np.testing.assert_allclose(p_ab + p_ba, 1.0, atol=1e-5)
    assert torch.isfinite(llm.training_loss(A, B, [1, 0, 1]))


def test_swap_augment_flips_labels() -> None:
    a, b, y = swap_augment(["x", "y"], ["p", "q"], [1, 0])
    assert a == ["x", "y", "p", "q"] and b == ["p", "q", "x", "y"] and y == [1, 0, 0, 1]


def test_symmetric_probability() -> None:
    np.testing.assert_allclose(symmetric_probability([0.9, 0.5], [0.3, 0.5]), [0.8, 0.5])


def test_metrics_on_known_values() -> None:
    labels, probs = np.array([1, 0, 1, 0]), np.array([0.9, 0.2, 0.4, 0.6])
    assert accuracy(labels, probs) == 0.5
    assert log_loss([1, 0], [0.5, 0.5]) == pytest.approx(np.log(2))
    assert brier_score([1, 0], [0.5, 0.5]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        accuracy(np.array([]), np.array([]))


def test_story_bootstrap_ci_contains_accuracy() -> None:
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"story_group": np.repeat(np.arange(50), 4), "correct": rng.random(200) < 0.7})
    acc, low, high = story_bootstrap_ci(df, n_boot=500)
    assert low <= acc <= high
    assert 0.55 < acc < 0.85


def test_summarise_computes_correct_column() -> None:
    df = pd.DataFrame({"story_group": [1, 1, 2, 3], "label": [1, 0, 1, 0], "prob_a_wins": [0.8, 0.3, 0.2, 0.4]})
    out = summarise(df, n_boot=200)
    assert out["accuracy"] == 0.75 and out["pairs"] == 4 and out["stories"] == 3


@pytest.mark.parametrize("bad", ["", "   ", "1234 !!!", "x" * 400])
def test_validate_headline_rejects_bad_input(bad: str) -> None:
    with pytest.raises(InputError):
        validate_headline(bad)


def test_validate_headline_cleans_whitespace() -> None:
    assert validate_headline("  A   Dog\nSaved  Me ") == "A Dog Saved Me"
