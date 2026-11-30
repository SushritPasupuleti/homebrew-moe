from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as functional

from homebrew_moe.config import load_config
from homebrew_moe.model import CausalLanguageModel


def sample(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    scores = logits / max(temperature, 1e-6)
    if top_k > 0:
        values, _ = scores.topk(min(top_k, scores.numel()))
        scores = scores.masked_fill(scores < values[-1], -torch.inf)
    probabilities = functional.softmax(scores, dim=-1)
    return int(torch.multinomial(probabilities, 1).item())


@torch.inference_mode()
def generate(
    model: CausalLanguageModel,
    prompt: torch.Tensor,
    maximum_tokens: int,
    temperature: float,
    top_k: int,
) -> torch.Tensor:
    tokens = prompt.clone()
    for _ in range(maximum_tokens):
        window = tokens[:, -model.config.context_length :]
        logits, _, _ = model(window)
        next_token = sample(logits[0, -1], temperature, top_k)
        tokens = torch.cat((tokens, torch.tensor([[next_token]], device=tokens.device)), dim=1)
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a full checkpoint.")
    parser.add_argument("--config", type=Path, default=Path("configs/model-4b.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("data/processed/tokenizer.json"))
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", default="cuda")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    tokenizer = Tokenizer.from_file(str(arguments.tokenizer))
    device = torch.device(arguments.device)
    model = CausalLanguageModel(config).to(device)
    checkpoint = torch.load(arguments.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    prompt = torch.tensor([tokenizer.encode(arguments.prompt).ids], device=device, dtype=torch.long)
    output = generate(
        model, prompt, arguments.max_new_tokens, arguments.temperature, arguments.top_k
    )
    print(tokenizer.decode(output[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
