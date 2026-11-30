import json
from pathlib import Path

import pytest

from homebrew_moe.cli import data as data_cli


class ClosingRows:
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.rows = iter(rows)
        self.closed = False
        self.requested = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.requested += 1
        return next(self.rows)

    def close(self) -> None:
        self.closed = True


def write_recipe(path: Path) -> None:
    path.write_text(
        "dataset: example\nsplit: train\ntext_column: text\nstreaming: true\n",
        encoding="utf-8",
    )


def test_fetch_closes_stream_and_publishes_complete_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe_path = tmp_path / "recipe.yaml"
    output_path = tmp_path / "output.jsonl"
    write_recipe(recipe_path)
    rows = ClosingRows([{"text": "a" * 300} for _ in range(4)])
    monkeypatch.setattr(data_cli, "load_dataset", lambda *args, **kwargs: rows)

    data_cli.fetch(recipe_path, output_path, max_documents=2, min_characters=200)

    assert rows.closed
    assert rows.requested == 2
    assert len(output_path.read_text(encoding="utf-8").splitlines()) == 2
    manifest = json.loads(
        output_path.with_suffix(output_path.suffix + ".manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["documents_written"] == 2


def test_fetch_replaces_incomplete_output_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe_path = tmp_path / "recipe.yaml"
    output_path = tmp_path / "output.jsonl"
    output_path.write_text("old partial data\n", encoding="utf-8")
    write_recipe(recipe_path)
    monkeypatch.setattr(
        data_cli,
        "load_dataset",
        lambda *args, **kwargs: ClosingRows([{"text": "new" * 100}]),
    )

    data_cli.fetch(recipe_path, output_path, max_documents=1, min_characters=200)

    assert "old partial data" not in output_path.read_text(encoding="utf-8")
    assert not output_path.with_suffix(".tmp").exists()
