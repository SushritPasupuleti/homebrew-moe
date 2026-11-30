# homebrew-moe

A research scaffold for designing a custom text-only mixture-of-experts language model from scratch. The default is 3.847B stored parameters, with 226.5M-parameter experts, grouped-query attention, RoPE, top-2 routing, and an end-to-end PyTorch data/training loop.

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
- `inspect`: show model and expert parameter accounting.
- `data`, `tokenize`: capture JSONL and create packed `uint16` blocks.
- `preflight`, `train`: check data/model dimensions and launch FSDP training.
- `evaluate`, `generate`: perplexity and autoregressive sampling.
- `lint`, `test`, `check`: local quality checks.

## Architecture

Five experts exist on each of three MoE blocks, and two are active per token. The remaining five decoder blocks are dense. This placement is what fits 200M-class experts inside an approximately 4B total model; putting such large experts in every layer would be much larger.

Change the architecture in [configs/model-4b.yaml](configs/model-4b.yaml). The config guards reject experts outside 200-250M or a total outside 3.8-4.2B. Read [Architecture](docs/ARCHITECTURE.md) before changing dimensions.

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
