"""Shared helpers for the models: seeding, devices, config loading and symmetry.

Every model in this project predicts P(headline A beats headline B). Models that
read the pair as one input (the cross-encoder, the LLM) are not symmetric by
construction, so they score both orders and average them with
`symmetric_probability`.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def set_seed(seed: int) -> None:
    """Fix every source of randomness (Python, NumPy, PyTorch) so a rerun gives the same result."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # the CPU baselines do not need torch
        pass


def get_device() -> str:
    """'cuda' when a GPU is available, otherwise 'cpu'."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Read the YAML config that every script uses."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def symmetric_probability(p_ab: np.ndarray, p_ba: np.ndarray) -> np.ndarray:
    """Combine both orders into one order-independent probability that A wins.

    p_ab is the model's probability that the first headline wins when shown (A, B),
    p_ba the same when shown (B, A). The result satisfies P(A, B) + P(B, A) = 1.
    """
    p_ab, p_ba = np.asarray(p_ab, dtype=float), np.asarray(p_ba, dtype=float)
    return (p_ab + (1.0 - p_ba)) / 2.0


def swap_augment(a: list[str], b: list[str], y: list[int]) -> tuple[list[str], list[str], list[int]]:
    """Add every pair the other way round with the label flipped (label 1 = first headline won).

    This stops a pair model from learning a preference for the first or second position.
    """
    return a + b, b + a, list(y) + [1 - int(v) for v in y]


def folder_size_mb(path: str | Path) -> float:
    """Total size of all files under a folder, in megabytes."""
    total = 0
    for root, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return total / 1e6


def count_parameters(model: Any) -> int:
    """Number of parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters())
