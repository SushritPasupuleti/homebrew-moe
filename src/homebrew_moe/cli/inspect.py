from __future__ import annotations

import argparse
import json

from homebrew_moe.config import DEFAULT_CONFIG, ModelConfig, load_config


def describe(config: ModelConfig) -> dict[str, object]:
    return {
        "name": config.name,
        "total_parameters": config.total_parameter_count,
        "total_parameters_billions": round(config.total_parameter_count / 1e9, 3),
        "parameters_per_expert": config.expert_parameter_count,
        "expert_parameters_millions": round(config.expert_parameter_count / 1e6, 3),
        "active_expert_layers": len(config.moe_layers),
        "experts_per_token": config.experts_per_token,
        "active_expert_parameter_classes": len(config.moe_layers) * config.experts_per_token,
        "context_length": config.context_length,
        "estimated_training_state_gib_at_18_bytes": round(
            config.total_parameter_count * 18 / (1024**3), 3
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the model parameter budget.")
    parser.add_argument("--config", type=str)
    arguments = parser.parse_args()
    config = load_config(arguments.config) if arguments.config else DEFAULT_CONFIG
    print(json.dumps(describe(config), indent=2))


if __name__ == "__main__":
    main()
