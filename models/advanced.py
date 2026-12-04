"""The two advanced click models: a DeBERTa cross-encoder and an LLM judge with LoRA.

Both answer the same question as the baselines: given two headlines for one story,
what is the probability that headline A got more clicks than headline B?

* `CrossEncoderJudge` reads both headlines as one input ("[CLS] A [SEP] B [SEP]"),
  so attention can compare them word by word. A classification head outputs
  P(first headline won). (Model B in the report.)
* `LLMJudge` asks an instruction-tuned LLM (Qwen2.5-1.5B-Instruct) which headline
  got more clicks and reads its scores for the answer tokens "A" and "B". LoRA
  adapters are trained on the A/B outcomes. (Model C in the report.)

Neither model is symmetric by construction, so `predict_proba` scores both orders
and averages them (see `models.utils.symmetric_probability`).

Training loops live in `src/training.py`; these classes only hold the models and
know how to score, train one step, save and load.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from models.utils import count_parameters, symmetric_probability


class CrossEncoderJudge:
    """DeBERTa-v3 cross-encoder that predicts which of two headlines won its A/B test."""

    def __init__(self, model: Any, tokenizer: Any, max_length: int = 64, device: str = "cpu") -> None:
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = device

    @classmethod
    def from_pretrained(cls, name_or_path: str | Path, max_length: int = 64,
                        device: str = "cpu") -> "CrossEncoderJudge":
        """Load a base checkpoint (to fine-tune) or a trained judge folder.

        Weights are loaded in float32: transformers 5 loads DeBERTa in float16 by
        default, which overflowed to NaN losses during training.
        """
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=2,
                                                                   dtype=torch.float32)
        return cls(model, tokenizer, max_length, device)

    @property
    def n_parameters(self) -> int:
        """Number of parameters (184M for DeBERTa-v3-base)."""
        return count_parameters(self.model)

    def encode(self, first: Sequence[str], second: Sequence[str]) -> dict[str, torch.Tensor]:
        """Tokenise headline pairs as one input each, padded into a batch on the model's device."""
        enc = self.tokenizer(list(first), list(second), truncation=True, max_length=self.max_length,
                             padding=True, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def first_wins_logits(self, first: Sequence[str], second: Sequence[str]) -> torch.Tensor:
        """Raw two-class logits; class 1 = the first headline won. Shape (batch, 2)."""
        return self.model(**self.encode(first, second)).logits.float()

    @torch.no_grad()
    def _first_wins(self, first: Sequence[str], second: Sequence[str], batch_size: int) -> np.ndarray:
        """P(first headline won) for each pair, in one fixed order."""
        self.model.eval()
        out = []
        for i in range(0, len(first), batch_size):
            logits = self.first_wins_logits(first[i:i + batch_size], second[i:i + batch_size])
            out.append(torch.softmax(logits, dim=-1)[:, 1].cpu())
        return torch.cat(out).numpy() if out else np.empty(0)

    def predict_proba(self, a: Sequence[str], b: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """P(headline a beat headline b), averaged over both orders so position cannot bias it."""
        a, b = list(a), list(b)
        return symmetric_probability(self._first_wins(a, b, batch_size), self._first_wins(b, a, batch_size))

    def training_loss(self, first: Sequence[str], second: Sequence[str], labels: Sequence[int]) -> torch.Tensor:
        """Cross-entropy loss for one batch (label 1 = first headline won)."""
        enc = self.encode(first, second)
        target = torch.tensor(list(labels), device=self.device)
        return self.model(**enc, labels=target).loss

    def save(self, path: str | Path) -> None:
        """Save weights and tokenizer so `from_pretrained(path)` restores the judge."""
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


class LLMJudge:
    """Instruction-tuned LLM asked "which headline got more clicks?", optionally with LoRA adapters."""

    SYSTEM = "You are an expert in online news and audience behaviour."
    QUESTION = ("Two headlines for the same story were A/B tested on a news website. "
                "Which headline got more clicks?\n\nA: {a}\nB: {b}\n\n"
                "Answer with a single letter: A or B.")

    def __init__(self, model: Any, tokenizer: Any, max_length: int = 160, device: str = "cpu") -> None:
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "left"   # the last position is then always the answer position
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_length = max_length
        self.device = device
        # The answer is read from the scores the model gives to the tokens "A" and "B".
        self.id_a = self.tokenizer.encode("A", add_special_tokens=False)[0]
        self.id_b = self.tokenizer.encode("B", add_special_tokens=False)[0]

    @classmethod
    def from_pretrained(cls, name: str, max_length: int = 160, device: str = "cpu") -> "LLMJudge":
        """Load the base LLM in float32 (half precision gave NaN losses in this project)."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        return cls(model, tokenizer, max_length, device)

    def add_lora(self, r: int = 16, alpha: int = 32, dropout: float = 0.05,
                 target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj")) -> None:
        """Freeze the LLM and add trainable low-rank adapters to the attention projections."""
        from peft import LoraConfig, get_peft_model
        config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, task_type="CAUSAL_LM",
                            target_modules=list(target_modules))
        self.model = get_peft_model(self.model, config)

    def build_prompt(self, a: str, b: str) -> str:
        """Chat-formatted prompt that ends exactly where the model writes its one-letter answer."""
        messages = [{"role": "system", "content": self.SYSTEM},
                    {"role": "user", "content": self.QUESTION.format(a=a, b=b)}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def ab_logits(self, first: Sequence[str], second: Sequence[str]) -> torch.Tensor:
        """Scores for ["A", "B"] at the answer position, one row per pair. Shape (batch, 2)."""
        prompts = [self.build_prompt(x, y) for x, y in zip(first, second)]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                             max_length=self.max_length).to(self.device)
        last = self.model(**enc).logits[:, -1, :]
        return last[:, [self.id_a, self.id_b]].float()

    @torch.no_grad()
    def _first_wins(self, first: Sequence[str], second: Sequence[str], batch_size: int) -> np.ndarray:
        """P(the headline shown as "A" won) for each pair, in one fixed order."""
        self.model.eval()
        out = []
        for i in range(0, len(first), batch_size):
            out.append(torch.softmax(self.ab_logits(first[i:i + batch_size], second[i:i + batch_size]),
                                     dim=-1)[:, 0].cpu())
        return torch.cat(out).numpy() if out else np.empty(0)

    def predict_proba(self, a: Sequence[str], b: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """P(headline a beat headline b), averaged over both orders to remove position bias."""
        a, b = list(a), list(b)
        return symmetric_probability(self._first_wins(a, b, batch_size), self._first_wins(b, a, batch_size))

    def training_loss(self, first: Sequence[str], second: Sequence[str], labels: Sequence[int]) -> torch.Tensor:
        """Cross-entropy over the two answer tokens (label 1 = first headline won, i.e. answer "A")."""
        target = torch.tensor([0 if int(y) == 1 else 1 for y in labels], device=self.device)
        return torch.nn.functional.cross_entropy(self.ab_logits(first, second), target)

    def save(self, path: str | Path) -> None:
        """Save the LoRA adapters (or the full model if no adapters were added) and the tokenizer."""
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
