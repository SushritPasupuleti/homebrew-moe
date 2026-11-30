from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm


def documents(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            text = row.get("text")
            if isinstance(text, str):
                yield text


def train_tokenizer(source: Path, output: Path, vocab_size: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<unk>", "<s>", "</s>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(documents(source), trainer=trainer)
    tokenizer.save(str(output))
    return tokenizer


def pack(source: Path, tokenizer: Tokenizer, output: Path, sequence_length: int) -> int:
    pending: list[int] = []
    token_count = 0
    example_count = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        for text in tqdm(documents(source), desc="packing", unit="doc"):
            encoded = tokenizer.encode(text).ids
            pending.extend(encoded)
            pending.append(tokenizer.token_to_id("</s>") or 0)
            while len(pending) >= sequence_length + 1:
                block = pending[: sequence_length + 1]
                del pending[: sequence_length + 1]
                np.asarray(block, dtype="<u2").tofile(stream)
                token_count += sequence_length + 1
                example_count += 1
    return example_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tokenizer and pack fixed-length blocks.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Existing tokenizer.json; skip training.")
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--sequence-length", type=int, default=4_096)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = arguments.tokenizer or arguments.output_dir / "tokenizer.json"
    tokenizer = (
        Tokenizer.from_file(str(tokenizer_path))
        if arguments.tokenizer
        else train_tokenizer(arguments.source, tokenizer_path, arguments.vocab_size)
    )
    if tokenizer.get_vocab_size() > 65_535:
        raise ValueError("packed token IDs use uint16; vocab size must be <= 65,535")
    example_count = pack(
        arguments.source,
        tokenizer,
        arguments.output_dir / "train.tokens",
        arguments.sequence_length,
    )
    metadata = {
        "format": "uint16-little-endian",
        "tokenizer": tokenizer_path.as_posix(),
        "sequence_length": arguments.sequence_length,
        "examples": example_count,
        "tokens": example_count * (arguments.sequence_length + 1),
    }
    (arguments.output_dir / "train.tokens.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
