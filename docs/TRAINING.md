# Training Runbook

## Environment

Python is pinned to 3.14 or newer in `.python-version` and `pyproject.toml`. The resolved dependency graph is committed in `uv.lock`.

```bash
make bootstrap
make inspect
make test
```

This is a PyTorch implementation. Device selection is controlled by `device` in the model YAML (`auto`, `cuda`, or `mps`) and can be overridden once with `--device`. `auto` prefers CUDA and falls back to MPS. CUDA supports FSDP/NCCL for `WORLD_SIZE > 1`; MPS is deliberately single-process and uses the ordinary model path.

The full 4B configuration needs a serious accelerator budget. MPS provides a useful local backend for small derived configurations and code-path validation, but model plus optimizer state will exceed the unified memory of typical Macs. Production-scale training still needs cluster-specific kernels, checkpointing, observability, and recovery.

For a 16 GB card, do not attempt the 4B config. The checked-in [model-16gb.yaml](../configs/model-16gb.yaml) is a 360.6M-parameter MoE. It has 512 hidden dimensions, 7 layers, 5 experts in 3 MoE blocks, 2 active experts per token, and a 4,096-token context. Its model, gradients, and mixed-precision AdamW state estimate is 6.05 GiB at 18 bytes per parameter. The remaining budget is intentionally left for activations and runtime allocation.

Generate another hardware-specific YAML with:

```bash
make configure \
  MODEL_CONFIG=configs/model-4b.yaml \
  VRAM_GB=16 \
  GENERATED_CONFIG=configs/model-my-gpu.yaml
```

Override the same command to produce files for 8 GB, 24 GB, or 40 GB cards. Always run `make inspect` and `make preflight` with the generated `MODEL_CONFIG` before training. The generator is heuristic: confirm actual peak VRAM with a short run at batch size 1 and profile the target card.

## Pipeline

```bash
make configure VRAM_GB=16
make data MAX_DOCUMENTS=10000
make tokenize
make preflight MODEL_CONFIG=configs/model-16gb.yaml
make train MODEL_CONFIG=configs/model-16gb.yaml
# For the original 4B model on 8 CUDA processes:
NPROC_PER_NODE=8 make train MODEL_CONFIG=configs/model-4b.yaml
make evaluate CHECKPOINT=artifacts/checkpoints/step-100.pt
make generate CHECKPOINT=artifacts/checkpoints/step-100.pt PROMPT="Once upon a time"
```

Every Python entry point can be run directly with `uv run`, but `make` is the supported interface. Environment variables and Make overrides keep long command lines consistent.

## Capacity Planning

Stored bf16 model weights are approximately:

$$
3.847B \times 2\text{ bytes} \approx 7.7\text{ GB}
$$

A useful rough upper bound for AdamW mixed-precision training state is $18$ bytes per parameter, excluding activations and collectives:

$$
3.847B \times 18\text{ bytes} \approx 69\text{ GB}
$$

That estimate is not a memory guarantee. Activations at a 4K context, temporary expert tensors, gradients, FSDP communication, and PyTorch allocator fragmentation add to it. A practical initial target is 4-8 datacenter-class 80 GB GPUs on a fast interconnect. Start with batch size 1 and sequence length 4,096; accumulate gradients. `--cpu-offload` exists for experiments, but offload is slow and should not be the production design.

The Makefile uses direct Python execution for a single process, which avoids distributed rendezvous for CUDA single-device and MPS runs. Set `NPROC_PER_NODE` above 1 to invoke `torchrun` with CUDA FSDP/NCCL. The hardware preflight rejects a multi-process MPS request before distributed launch. For multi-node runs, add rendezvous and node-rank flags to the command; this repository intentionally does not guess a cluster scheduler.

## First Technical Milestones

1. **Budget:** `make inspect` reports 3.847B parameters and 226.5M per expert.
2. **Overfit:** train the generated 16 GB configuration or a smaller generated profile on a single shard. Give each profile its own YAML and verify it with `make inspect` before training.
3. **Stability:** run 1,000-10,000 optimizer steps with loss and router metrics.
4. **Evaluation:** compare perplexity on fixed held-out and public task slices.
5. **Scaling:** profile throughput, memory, and expert load before increasing nodes or sequence length.
6. **Long run:** only then train a 40B-80B-token experiment with checkpoint and failure-recovery rehearsals.

## Training Hyperparameters

The scaffold defaults to learning rate $3\times10^{-4}$, beta values $(0.9, 0.95)$, weight decay $0.1$, AdamW, gradient clipping $1.0$, and bf16. These are starting points, not tuned recommendations. A real run should add warmup and cosine or warmup-stable-decay schedules, global batch-size scaling, and resume state.

Watch for:

- loss spikes followed by persistent increase;
- unused experts and router collapse;
- one expert becoming disproportionately slow;
- token-level NaNs in logits or router z;
- model quality improving on train text while held-out perplexity stalls;
- benchmark contamination or duplicated train/evaluation examples.

## Checkpoint and Resume Notes

The current writer emits full-state checkpoints from rank zero for portability. It is straightforward to inspect but costly for frequent multi-GPU saves. Before a large run, switch to distributed/sharded checkpoints, atomic rename after write completion, and periodic restore drills.

The current loader is intended for complete checkpoints generated by this implementation. Do not rename a checkpoint from another architecture without confirming tensor names, shapes, tokenizer IDs, and config semantics.
