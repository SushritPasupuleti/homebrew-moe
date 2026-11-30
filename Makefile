.PHONY: bootstrap lock inspect configure data tokenize preflight train generate evaluate lint test check clean

UV := uv
PYTHON := $(UV) run
MODEL_CONFIG ?= configs/model-4b.yaml
GENERATED_CONFIG ?= configs/model-16gb.yaml
VRAM_GB ?= 16
DATA_RECIPE ?= configs/data-fineweb-edu.yaml
RAW_DATA ?= data/raw/fineweb-edu.jsonl
PROCESSED_DIR ?= data/processed
MAX_DOCUMENTS ?= 10000
PROMPT ?= The most important fact is
CHECKPOINT ?= artifacts/checkpoints/step-100.pt

bootstrap:
	$(UV) sync --extra dev

lock:
	$(UV) lock

inspect:
	$(PYTHON) homebrew-inspect --config $(MODEL_CONFIG)

configure:
	$(PYTHON) homebrew-configure --source $(MODEL_CONFIG) --output $(GENERATED_CONFIG) --vram-gb $(VRAM_GB)

data:
	$(PYTHON) homebrew-data --recipe $(DATA_RECIPE) --output $(RAW_DATA) --max-documents $(MAX_DOCUMENTS)

tokenize:
	$(PYTHON) homebrew-tokenize --source $(RAW_DATA) --output-dir $(PROCESSED_DIR) --vocab-size 32000 --sequence-length 4096

preflight:
	$(PYTHON) homebrew-train --config $(MODEL_CONFIG) --data $(PROCESSED_DIR)/train.tokens --dry-run

train:
	@if [ -z "$${NPROC_PER_NODE:-}" ] || [ "$${NPROC_PER_NODE}" -le 1 ]; then \
		$(PYTHON) homebrew-train --config $(MODEL_CONFIG) --data $(PROCESSED_DIR)/train.tokens; \
	else \
		$(PYTHON) homebrew-train --config $(MODEL_CONFIG) --data $(PROCESSED_DIR)/train.tokens --hardware-check && \
		$(PYTHON) torchrun --standalone --nproc-per-node=$${NPROC_PER_NODE} -m homebrew_moe.cli.train --config $(MODEL_CONFIG) --data $(PROCESSED_DIR)/train.tokens; \
	fi

generate:
	$(PYTHON) homebrew-generate --config $(MODEL_CONFIG) --checkpoint $(CHECKPOINT) --tokenizer $(PROCESSED_DIR)/tokenizer.json --prompt "$(PROMPT)"

evaluate:
	$(PYTHON) homebrew-evaluate --config $(MODEL_CONFIG) --checkpoint $(CHECKPOINT) --data $(PROCESSED_DIR)/train.tokens

lint:
	$(PYTHON) ruff check src tests

test:
	$(PYTHON) pytest

check: inspect lint test preflight

clean:
	rm -rf .pytest_cache .ruff_cache src/homebrew_moe.egg-info build dist
