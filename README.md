# homebrew-moe

A research scaffold for designing a custom text-only mixture-of-experts language model from scratch. The default is 3.847B stored parameters, with 226.5M-parameter experts, grouped-query attention, RoPE, top-2 routing, and an end-to-end PyTorch data/training loop.

This became easier to implement thanks to AI assistance, and helped me focus on the research aspects rather than boilerplate engineering. The repository is intended as a learning and experimentation scaffold to try and explore different mixture-of-experts designs and training strategies.

The project does not include a corpus or weights. It is a transparent starting point: model shapes, parameter estimates, data provenance, tokenizer packing, distributed training, evaluation, and generation are all source code in this repository.

## Quick Start

```bash
make bootstrap
make inspect
make lint
make test
```

`make inspect` is CPU-safe and reports the full budget without allocating the model. `make bootstrap` uses the locked Python 3.14+ environment.

To exercise the corpus pipeline with a small FineWeb-Edu sample:

```bash
make data MAX_DOCUMENTS=10000
make tokenize
make preflight
```

Review the source terms before replacing or enlarging the starter recipe. See [Data Sourcing and Preparation](docs/DATA.md).

## Fit a Model to Available VRAM

Turns out a 4B model would take close to ~70GB of VRAM for training with typical settings, so a more modest 16 GB profile is provided for practical experimentation, which fits within the constraints of common hardware setups (and my own).

A conservative 16 GB training profile is checked in as [configs/model-16gb.yaml](configs/model-16gb.yaml). It is a 360.6M-parameter MoE with 20.6M-parameter experts, 4,096-token context, and an estimated 6.05 GiB for model/gradient/AdamW state. The generator reserves the rest for activations and runtime overhead.

Generate a separate YAML from any valid source architecture:

```bash
make configure MODEL_CONFIG=configs/model-4b.yaml VRAM_GB=16 GENERATED_CONFIG=configs/model-16gb.yaml
make inspect MODEL_CONFIG=configs/model-16gb.yaml
make preflight MODEL_CONFIG=configs/model-16gb.yaml
make train MODEL_CONFIG=configs/model-16gb.yaml
```

The estimate uses 18 bytes per parameter and reserves 45% of reported VRAM by default. The generated YAML stores its own parameter-validation ranges, so it remains independently loadable. This is a planning estimate, not a measured allocation guarantee; batch size, sequence length, gradient checkpointing, optimizer implementation, and PyTorch allocator behavior can change peak memory. Start with batch size 1, then reduce context or reserve more VRAM when needed.

Use `MODEL_CONFIG` on every model-specific command. For example, `make inspect MODEL_CONFIG=configs/model-16gb.yaml`, `make preflight MODEL_CONFIG=configs/model-16gb.yaml`, and `make train MODEL_CONFIG=configs/model-16gb.yaml` all resolve the same profile. `make configure` always writes a new file and does not rewrite its `MODEL_CONFIG` source.

## Train and Evaluate

The 4B run requires a serious accelerator budget. Device selection defaults to `auto`: CUDA first, then MPS. Override the model YAML with `device: auto`, `device: cuda`, or `device: mps`; a one-run CLI override is available as `--device mps`.

CUDA supports single-device training and multi-process FSDP/NCCL. MPS is single-process and limited by the Mac's unified memory, so the full 4B default is expected to exceed typical laptop memory. A practical prototype target for the full model is 4-8 datacenter GPUs with 80 GB memory each.

```bash
NPROC_PER_NODE=8 make train
make evaluate CHECKPOINT=artifacts/checkpoints/step-100.pt
make generate CHECKPOINT=artifacts/checkpoints/step-100.pt PROMPT="The future of language models"
```

`make train` preflights the resolved backend, then uses `torchrun` plus PyTorch FSDP for distributed CUDA runs. MPS uses the ordinary single-device model path. `--cpu-offload` remains CUDA-only and is not a production substitute for aggregate GPU memory; MPS cannot train a 4B model that does not fit unified memory.

All supported commands are defined in the [Makefile](Makefile):

- `bootstrap`, `lock`: install and refresh the `uv` environment.
- `inspect`: show model, expert, and training-state parameter accounting.
- `configure`: derive a separate VRAM-sized YAML from a source YAML.
- `data`, `tokenize`: capture JSONL and create packed `uint16` blocks.
- `preflight`, `train`: check data/model dimensions and select direct CUDA/MPS or distributed CUDA/FSDP training.
- `evaluate`, `generate`: perplexity and autoregressive sampling.
- `lint`, `test`, `check`: local quality checks.

## Architecture

Five experts exist on each of three MoE blocks, and two are active per token. The remaining five decoder blocks are dense. This placement is what fits 200M-class experts inside an approximately 4B total model; putting such large experts in every layer would be much larger.

Change the reference architecture in [configs/model-4b.yaml](configs/model-4b.yaml), or generate hardware profiles with `make configure`. Parameter guards are stored per YAML: the reference profile expects 200-250M experts and 3.8-4.2B total, while generated profiles contain narrow ranges around their own calculated sizes. Read [Architecture](docs/ARCHITECTURE.md) before changing dimensions.

## Documentation

- [Architecture](docs/ARCHITECTURE.md): parameter math, sparse compute, and tradeoffs.
- [Data Sourcing and Preparation](docs/DATA.md): recipes, provenance, corpus candidates, and licensing cautions.
- [Training Runbook](docs/TRAINING.md): hardware estimates, launch flow, and milestones.
- [Learning Path](docs/LEARNING.md): primary papers, PyTorch references, and a staged curriculum for building LLMs from scratch.

## Repository Layout

```text
configs/              Model and dataset recipes
src/homebrew_moe/     Model, data tooling, and CLIs
tests/                Fast parameter and forward-pass checks
docs/                 Design, data, training, and learning guides
artifacts/            Local checkpoints (ignored)
data/                 Local raw and packed corpora (ignored)
```

This code prioritizes legibility and auditability. Before a large run, add sharded checkpoint resume, activation checkpointing, routing telemetry, deterministic deduplication, held-out evaluation, and cluster-specific kernels.
