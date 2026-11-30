from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str = "homebrew-moe-4b"
    device: str = "auto"
    vocab_size: int = 32_000
    context_length: int = 4_096
    hidden_size: int = 2_304
    num_layers: int = 8
    num_heads: int = 24
    num_kv_heads: int = 8
    dense_intermediate_size: int = 8_192
    expert_intermediate_size: int = 49_152
    num_experts: int = 5
    experts_per_token: int = 2
    moe_layers: tuple[int, ...] = (1, 3, 5)
    tie_embeddings: bool = False
    rope_theta: float = 500_000.0
    rms_norm_epsilon: float = 1e-6
    router_z_loss: float = 1e-3
    router_aux_loss: float = 1e-2
    dropout: float = 0.0
    expected_expert_parameters_min: int = 200_000_000
    expected_expert_parameters_max: int = 250_000_000
    expected_total_parameters_min: int = 3_800_000_000
    expected_total_parameters_max: int = 4_200_000_000

    def validate(self) -> None:
        if self.device not in {"auto", "cuda", "mps"}:
            raise ValueError("device must be one of: auto, cuda, mps")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if not 1 <= self.experts_per_token <= self.num_experts:
            raise ValueError("experts_per_token must be in [1, num_experts]")
        if not all(0 <= layer < self.num_layers for layer in self.moe_layers):
            raise ValueError("moe_layers contains an invalid layer index")
        expert_parameters = self.expert_parameter_count
        if not (
            self.expected_expert_parameters_min
            <= expert_parameters
            <= self.expected_expert_parameters_max
        ):
            raise ValueError(
                f"each expert is {expert_parameters:,}; expected "
                f"{self.expected_expert_parameters_min:,}-"
                f"{self.expected_expert_parameters_max:,}"
            )
        if not (
            self.expected_total_parameters_min
            <= self.total_parameter_count
            <= self.expected_total_parameters_max
        ):
            raise ValueError(
                f"model estimate is {self.total_parameter_count:,}; expected "
                f"{self.expected_total_parameters_min:,}-"
                f"{self.expected_total_parameters_max:,}"
            )

    @property
    def head_size(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def expert_parameter_count(self) -> int:
        return 2 * self.hidden_size * self.expert_intermediate_size

    @property
    def total_parameter_count(self) -> int:
        embedding = self.vocab_size * self.hidden_size
        embeddings = embedding * (1 if self.tie_embeddings else 2)
        per_layer_norms = 2 * self.hidden_size
        attention_weights = (
            self.hidden_size * self.hidden_size
            + 2 * self.hidden_size * self.head_size * self.num_kv_heads
            + self.hidden_size * self.hidden_size
        )
        dense_feed_forward = 2 * self.hidden_size * self.dense_intermediate_size
        moe_feed_forward = (
            self.num_experts * self.expert_parameter_count + self.num_experts * self.hidden_size
        )
        total = embeddings + self.hidden_size
        for layer in range(self.num_layers):
            feed_forward = moe_feed_forward if layer in self.moe_layers else dense_feed_forward
            total += attention_weights + feed_forward + per_layer_norms
        return total

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = ModelConfig()
DEFAULT_CONFIG.validate()


def load_config(path: str | Path) -> ModelConfig:
    with Path(path).open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ValueError("model config must be a YAML mapping")
    values["moe_layers"] = tuple(values.get("moe_layers", DEFAULT_CONFIG.moe_layers))
    config = ModelConfig(**values)
    config.validate()
    return config
