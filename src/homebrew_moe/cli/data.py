from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml
from datasets import load_dataset
from tqdm import tqdm


def load_recipe(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        recipe = yaml.safe_load(handle)
    if not isinstance(recipe, dict):
        raise ValueError("dataset recipe must be a YAML mapping")
    required = {"dataset", "split", "text_column"}
    missing = required - recipe.keys()
    if missing:
        raise ValueError(f"dataset recipe is missing: {', '.join(sorted(missing))}")
    return recipe


def fetch(recipe_path: Path, output_path: Path, max_documents: int, min_characters: int) -> None:
    if max_documents <= 0:
        raise ValueError("max_documents must be positive")
    recipe = load_recipe(recipe_path)
    dataset = load_dataset(
        recipe["dataset"],
        recipe.get("config"),
        split=recipe["split"],
        streaming=bool(recipe.get("streaming", True)),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_suffix(".tmp")
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    temporary_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    written = 0
    skipped = 0
    iterator = iter(dataset)
    try:
        with temporary_output.open("w", encoding="utf-8") as output:
            with tqdm(
                iterator,
                total=max_documents,
                desc="documents",
                unit="doc",
                dynamic_ncols=True,
            ) as progress:
                for row in progress:
                    text = row.get(recipe["text_column"])
                    if not isinstance(text, str) or len(text) < min_characters:
                        skipped += 1
                        continue
                    output.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                    written += 1
                    progress.set_postfix(skipped=skipped)
                    if written >= max_documents:
                        break
        manifest = {
            "created_at_unix": int(time.time()),
            "recipe": recipe_path.as_posix(),
            "dataset": recipe,
            "documents_written": written,
            "documents_skipped": skipped,
            "min_characters": min_characters,
            "output": output_path.as_posix(),
        }
        temporary_manifest.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        temporary_output.replace(output_path)
        temporary_manifest.replace(manifest_path)
    except BaseException:
        temporary_output.unlink(missing_ok=True)
        temporary_manifest.unlink(missing_ok=True)
        raise
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture a text dataset with provenance.")
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-documents", type=int, default=10_000)
    parser.add_argument("--min-characters", type=int, default=200)
    arguments = parser.parse_args()
    fetch(arguments.recipe, arguments.output, arguments.max_documents, arguments.min_characters)


if __name__ == "__main__":
    main()
