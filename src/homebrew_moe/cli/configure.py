from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from homebrew_moe.config import ModelConfig, load_config

GIB = 1024**3


def round_to(value: float, quantum: int) -> int:
    return max(quantum, round(value / quantum) * quantum)


def nearest_grouped_heads(requested: int, kv_ratio: float) -> tuple[int, int]:
    choices = [heads for heads in range(4, 33, 4) if heads >= max(4, round(requested * 0.6))]
    num_heads = min(choices, key=lambda heads: abs(heads - requested)) if choices else 4
    desired_kv = max(1, round(num_heads * kv_ratio))
    num_kv_heads = max(
        (heads for heads in range(1, num_heads + 1) if num_heads % heads == 0),
        key=lambda heads: (-abs(heads - desired_kv), heads),
    )
    return num_heads, num_kv_heads


def scaled_config(source: ModelConfig, scale: float) -> ModelConfig:
    num_heads, num_kv_heads = nearest_grouped_heads(
        source.num_heads * scale, source.num_kv_heads / source.num_heads
    )
    head_size = 64 if scale < 0.75 else source.head_size
    hidden_size = num_heads * head_size
    layer_count = max(4, round(source.num_layers * min(1.0, max(0.7, scale + 0.45))))
    moe_layer_count = min(layer_count, max(1, round(len(source.moe_layers) * scale / 0.4)))
    if moe_layer_count == 1:
        moe_layers = (layer_count // 2,)
    else:
        denominator = moe_layer_count + 1
        moe_layers = tuple(
            round(layer_count * index / denominator) for index in range(1, denominator)
        )
    config = replace(
        source,
        name=f"{source.name}-scaled",
        hidden_size=hidden_size,
        num_layers=layer_count,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        dense_intermediate_size=round_to(source.dense_intermediate_size * scale, 128),
        expert_intermediate_size=round_to(source.expert_intermediate_size * scale, 128),
        moe_layers=moe_layers,
    )
    tolerance = max(1_000_000, config.total_parameter_count // 20)
    expert_tolerance = max(100_000, config.expert_parameter_count // 20)
    return replace(
        config,
        expected_expert_parameters_min=config.expert_parameter_count - expert_tolerance,
        expected_expert_parameters_max=config.expert_parameter_count + expert_tolerance,
        expected_total_parameters_min=config.total_parameter_count - tolerance,
        expected_total_parameters_max=config.total_parameter_count + tolerance,
    )


def generate_config(
    source: ModelConfig,
    vram_gb: float,
    reserve_fraction: float,
    bytes_per_parameter: int,
    name: str | None,
) -> tuple[ModelConfig, dict[str, Any]]:
    if vram_gb <= 0:
        raise ValueError("vram_gb must be positive")
    if not 0 <= reserve_fraction < 0.9:
        raise ValueError("reserve_fraction must be in [0, 0.9)")
    usable_bytes = int(vram_gb * GIB * (1.0 - reserve_fraction))
    candidates = [scaled_config(source, scale / 100) for scale in range(10, 101)]
    fitting = [
        config
        for config in candidates
        if config.total_parameter_count * bytes_per_parameter <= usable_bytes
    ]
    if not fitting:
        raise ValueError("VRAM budget is too small for the configured architecture")
    selected = max(fitting, key=lambda config: config.total_parameter_count)
    if name:
        selected = replace(selected, name=name)
    selected.validate()
    report = {
        "source_model": source.name,
        "name": selected.name,
        "vram_gb": vram_gb,
        "reserve_fraction": reserve_fraction,
        "optimizer_and_model_budget_bytes": usable_bytes,
        "bytes_per_parameter": bytes_per_parameter,
        "estimated_training_state_bytes": selected.total_parameter_count * bytes_per_parameter,
        "remaining_budget_bytes": usable_bytes
        - selected.total_parameter_count * bytes_per_parameter,
        "total_parameters": selected.total_parameter_count,
        "parameters_millions": round(selected.total_parameter_count / 1e6, 3),
        "parameters_per_expert": selected.expert_parameter_count,
    }
    return selected, report


def write_config(config: ModelConfig, output: Path) -> None:
    values = config.to_dict()
    values["moe_layers"] = list(config.moe_layers)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a VRAM-sized model YAML from an existing architecture."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vram-gb", type=float, required=True)
    parser.add_argument("--reserve-fraction", type=float, default=0.45)
    parser.add_argument("--bytes-per-parameter", type=int, default=18)
    parser.add_argument("--name")
    arguments = parser.parse_args()
    config, report = generate_config(
        load_config(arguments.source),
        arguments.vram_gb,
        arguments.reserve_fraction,
        arguments.bytes_per_parameter,
        arguments.name,
    )
    write_config(config, arguments.output)
    report["output"] = arguments.output.as_posix()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
