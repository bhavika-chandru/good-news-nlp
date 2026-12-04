"""Train the advanced click models from the command line.

The GPU runs reported in the paper were done in the Kaggle notebooks
(`notebooks/02`, `03`, `04`, `05`, `09`); this script runs the same training
procedure as a reproducible command, with every setting read from the config.

Examples:
    # DeBERTa cross-encoder on the train split, validation accuracy after each epoch
    python -m src.training --config configs/config.yaml --model deberta

    # Final demo judge: train + validation, saved to models/deberta_judge
    python -m src.training --config configs/config.yaml --model deberta --final

    # Qwen2.5-1.5B with LoRA adapters
    python -m src.training --config configs/config.yaml --model lora

    # Quick CPU smoke test on 64 pairs
    python -m src.training --model deberta --max-pairs 64 --epochs 1

Procedure (both models): swap augmentation (every pair also shown reversed with the
label flipped), AdamW, linear schedule with warmup, gradient clipping at 1.0, float32
weights, fixed seed, and the LAST epoch is kept (chosen in advance on validation,
so nothing is tuned on the scores reported later).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import get_linear_schedule_with_warmup

from models.advanced import CrossEncoderJudge, LLMJudge
from models.utils import get_device, load_config, set_seed, swap_augment


def load_splits(config: dict[str, Any], final: bool, max_pairs: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, validation) pairs. With final=True, train on train + validation.

    The test split is never loaded here: it is only used once, in `src.final_eval`.
    """
    pairs = pd.read_csv(Path(config["data"]["processed_dir"]) / "pairs_significant.csv")
    train_splits = ["train", "val"] if final else ["train"]
    train = pairs[pairs["split"].isin(train_splits)].reset_index(drop=True)
    val = pairs[pairs["split"] == "val"].reset_index(drop=True)
    if max_pairs:
        train, val = train.head(max_pairs), val.head(max_pairs)
    return train, val


def build_model(kind: str, settings: dict[str, Any], device: str) -> CrossEncoderJudge | LLMJudge:
    """Create the untrained judge for `kind` ('deberta' or 'lora')."""
    if kind == "deberta":
        return CrossEncoderJudge.from_pretrained(settings["model_name"], settings["max_length"], device)
    judge = LLMJudge.from_pretrained(settings["model_name"], settings["max_length"], device)
    judge.add_lora(settings["lora_r"], settings["lora_alpha"], settings["lora_dropout"],
                   settings["target_modules"])
    return judge


def train(judge: CrossEncoderJudge | LLMJudge, train_df: pd.DataFrame, val_df: pd.DataFrame | None,
          settings: dict[str, Any], seed: int) -> list[dict[str, float]]:
    """Fine-tune `judge` in place and return the per-epoch history."""
    a, b, y = swap_augment(list(train_df["headline_a"]), list(train_df["headline_b"]),
                           list(train_df["label"]))
    bs, accum = settings["batch_size"], settings.get("grad_accumulation", 1)
    steps_per_epoch = int(np.ceil(len(y) / bs / accum))
    total_steps = steps_per_epoch * settings["epochs"]

    params = [p for p in judge.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=settings["learning_rate"],
                                  weight_decay=settings.get("weight_decay", 0.0))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(settings["warmup_ratio"] * total_steps),
                                                total_steps)
    rng = np.random.default_rng(seed)
    history, start = [], time.time()

    for epoch in range(1, settings["epochs"] + 1):
        judge.model.train()
        order = rng.permutation(len(y))
        running, n_batches = 0.0, 0
        for step, i in enumerate(range(0, len(y), bs), 1):
            idx = order[i:i + bs]
            loss = judge.training_loss([a[j] for j in idx], [b[j] for j in idx], [y[j] for j in idx])
            (loss / accum).backward()
            if step % accum == 0 or i + bs >= len(y):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            running += loss.item()
            n_batches += 1

        record = {"epoch": epoch, "train_loss": running / n_batches,
                  "minutes": (time.time() - start) / 60}
        if val_df is not None and len(val_df):
            probs = judge.predict_proba(val_df["headline_a"], val_df["headline_b"])
            record["val_accuracy"] = float(((probs > 0.5).astype(int) == val_df["label"].to_numpy()).mean())
        history.append(record)
        print(" ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in record.items()))
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", choices=["deberta", "lora"], default="deberta")
    parser.add_argument("--final", action="store_true", help="Train on train + validation (no validation score)")
    parser.add_argument("--output", default=None, help="Where to save the trained model")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override the configured number of epochs")
    parser.add_argument("--max-pairs", type=int, default=None, help="Use only the first N pairs (smoke test)")
    args = parser.parse_args()

    config = load_config(args.config)
    settings = dict(config["training"][args.model])
    if args.epochs:
        settings["epochs"] = args.epochs
    seed = args.seed if args.seed is not None else config["seed"]
    set_seed(seed)
    device = get_device()

    train_df, val_df = load_splits(config, args.final, args.max_pairs)
    print(f"Model: {args.model} ({settings['model_name']}) on {device}; "
          f"{len(train_df)} training pairs{' (train + val)' if args.final else ''}, seed {seed}")

    judge = build_model(args.model, settings, device)
    history = train(judge, train_df, None if args.final else val_df, settings, seed)

    output = Path(args.output or settings["output_dir"])
    judge.save(output)
    (output / "training_history.json").write_text(json.dumps(
        {"model": args.model, "seed": seed, "final": args.final, "settings": settings, "history": history},
        indent=2))
    print(f"Saved model and training history to {output}")


if __name__ == "__main__":
    main()
