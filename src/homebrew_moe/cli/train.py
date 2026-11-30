from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as distributed
from torch.distributed.fsdp import CPUOffload, FullStateDictConfig, MixedPrecision, StateDictType
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.nn import functional as functional

from homebrew_moe.config import ModelConfig, load_config
from homebrew_moe.model import CausalLanguageModel, DecoderBlock


def rank() -> int:
    return distributed.get_rank() if distributed.is_initialized() else 0


def resolve_training_device(requested: str = "auto") -> torch.device:
    cuda_available = torch.cuda.is_available()
    mps_available = torch.backends.mps.is_available()
    if requested == "auto":
        requested = "cuda" if cuda_available else "mps" if mps_available else ""
    if requested == "cuda" and cuda_available:
        return torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    if requested == "mps" and mps_available:
        return torch.device("mps")
    available = {"cuda": cuda_available, "mps": mps_available}
    if requested not in available:
        raise RuntimeError(f"no supported training accelerator is available: {available}")
    raise RuntimeError(f"{requested} was requested but is not available: {available}")


def check_training_hardware(requested: str = "auto") -> dict[str, bool | int | str]:
    device = resolve_training_device(requested)
    requested_processes = int(
        os.environ.get("NPROC_PER_NODE", os.environ.get("WORLD_SIZE", "1"))
    )
    if device.type == "mps" and requested_processes > 1:
        raise RuntimeError(
            "MPS training supports one process; unset NPROC_PER_NODE or set it to 1"
        )
    return {
        "backend": device.type,
        "requested": requested,
        "processes": requested_processes,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "device_count": torch.cuda.device_count() if device.type == "cuda" else 1,
    }


def setup_device(requested: str = "auto") -> torch.device:
    device = resolve_training_device(requested)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if world_size > 1 and not distributed.is_initialized():
            distributed.init_process_group("nccl")
    elif world_size > 1:
        raise RuntimeError("MPS training supports one process; unset NPROC_PER_NODE or set it to 1")
    return device


def load_batch(
    tokens: np.memmap, sequence_length: int, batch_size: int, step: int, seed: int
) -> torch.Tensor:
    examples = tokens.size // (sequence_length + 1)
    generator = np.random.default_rng(seed + step)
    indices = generator.integers(0, examples, size=batch_size)
    width = sequence_length + 1
    return torch.from_numpy(tokens.reshape(examples, width)[indices].copy()).long()


def save_checkpoint(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, step: int, path: Path
) -> None:
    if isinstance(model, FSDP):
        offload = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, offload):
            state = model.state_dict()
    else:
        state = model.state_dict()
    if rank() == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"step": step, "model": state, "optimizer": optimizer.state_dict()}, path)
    distributed.barrier() if distributed.is_initialized() else None


def preflight(config: ModelConfig, tokens_path: Path, sequence_length: int) -> dict[str, object]:
    token_count = tokens_path.stat().st_size // 2
    examples = token_count // (sequence_length + 1)
    if examples == 0:
        raise ValueError("packed corpus has no complete examples")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    estimated_model_bytes = config.total_parameter_count * 2
    return {
        "model": config.name,
        "parameters": config.total_parameter_count,
        "bf16_model_bytes": estimated_model_bytes,
        "approx_parameter_state_bytes": config.total_parameter_count * 18,
        "world_size": world_size,
        "packed_examples": examples,
        "packed_tokens": token_count,
    }


def train(arguments: argparse.Namespace) -> None:
    config = load_config(arguments.config)
    requested_device = arguments.device or config.device
    plan = preflight(config, arguments.data, config.context_length)
    plan["requested_device"] = requested_device
    if rank() == 0:
        print(json.dumps(plan, indent=2))
    if arguments.hardware_check:
        if rank() == 0:
            print(json.dumps(check_training_hardware(requested_device), indent=2))
        return
    if arguments.dry_run:
        return
    device = setup_device(requested_device)
    torch.manual_seed(arguments.seed)
    np.random.seed(arguments.seed)
    random.seed(arguments.seed)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    model: torch.nn.Module = CausalLanguageModel(config)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    if device.type == "cuda" and world_size > 1:
        model = FSDP(
            model,
            auto_wrap_policy=ModuleWrapPolicy({DecoderBlock}),
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
            ),
            cpu_offload=CPUOffload(offload_params=arguments.cpu_offload),
            use_orig_params=True,
            device_id=device,
        )
    else:
        model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=arguments.learning_rate, betas=(0.9, 0.95), weight_decay=0.1
    )
    tokens = np.memmap(arguments.data, mode="r", dtype="<u2")
    model.train()
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    for step in range(arguments.steps):
        batch = load_batch(
            tokens, config.context_length, arguments.batch_size, step, arguments.seed
        )
        batch = batch.to(device, non_blocking=True)
        precision = torch.bfloat16 if device.type == "cuda" else torch.float16
        with torch.autocast(device_type=device.type, dtype=precision):
            logits, auxiliary_loss, router_z_loss = model(batch[:, :-1])
            language_loss = functional.cross_entropy(
                logits.reshape(-1, config.vocab_size), batch[:, 1:].reshape(-1)
            )
            loss = language_loss + auxiliary_loss + router_z_loss
        (loss / arguments.gradient_accumulation).backward()
        if (step + 1) % arguments.gradient_accumulation == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if rank() == 0 and step % arguments.log_every == 0:
            elapsed = time.monotonic() - started
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": float(loss),
                        "language_loss": float(language_loss),
                        "router_aux_loss": float(auxiliary_loss),
                        "router_z_loss": float(router_z_loss),
                        "seconds": round(elapsed, 2),
                    }
                ),
                flush=True,
            )
        if rank() == 0 and step and step % arguments.save_every == 0:
            save_checkpoint(model, optimizer, step, arguments.checkpoint_dir / f"step-{step}.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MoE language model with FSDP.")
    parser.add_argument("--config", type=Path, default=Path("configs/model-4b.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/train.tokens"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--device", choices=("auto", "cuda", "mps"))
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--hardware-check", action="store_true")
    arguments = parser.parse_args()
    try:
        train(arguments)
    except RuntimeError as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
