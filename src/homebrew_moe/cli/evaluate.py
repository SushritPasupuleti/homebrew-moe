from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as functional

from homebrew_moe.config import load_config
from homebrew_moe.model import CausalLanguageModel


@torch.inference_mode()
def evaluate(arguments: argparse.Namespace) -> dict[str, float | int]:
    config = load_config(arguments.config)
    device = torch.device(arguments.device)
    model = CausalLanguageModel(config).to(device)
    checkpoint = torch.load(arguments.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokens = np.memmap(arguments.data, mode="r", dtype="<u2")
    width = config.context_length + 1
    examples = tokens.size // width
    batch_losses: list[float] = []
    token_total = 0
    for start in range(0, min(examples, arguments.max_examples), arguments.batch_size):
        end = min(start + arguments.batch_size, examples, arguments.max_examples)
        batch = (
            torch.from_numpy(tokens.reshape(examples, width)[start:end].copy()).long().to(device)
        )
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            enabled=device.type == "cuda",
        ):
            logits, _, _ = model(batch[:, :-1])
            loss = functional.cross_entropy(
                logits.reshape(-1, config.vocab_size),
                batch[:, 1:].reshape(-1),
                reduction="sum",
            )
        batch_losses.append(float(loss))
        token_total += (end - start) * config.context_length
    negative_log_likelihood = sum(batch_losses)
    mean_loss = negative_log_likelihood / token_total
    return {
        "examples": min(examples, arguments.max_examples),
        "tokens": token_total,
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure perplexity on packed token data.")
    parser.add_argument("--config", type=Path, default=Path("configs/model-4b.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    arguments = parser.parse_args()
    print(json.dumps(evaluate(arguments), indent=2))


if __name__ == "__main__":
    main()
