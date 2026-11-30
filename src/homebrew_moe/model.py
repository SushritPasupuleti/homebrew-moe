from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from homebrew_moe.config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, epsilon: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.epsilon = epsilon

    def forward(self, hidden_states: Tensor) -> Tensor:
        variance = hidden_states.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        normalized = hidden_states * torch.rsqrt(variance + self.epsilon)
        return normalized.to(hidden_states.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_size: int, base: float) -> None:
        super().__init__()
        inverse_frequency = 1.0 / (
            base ** (torch.arange(0, head_size, 2, dtype=torch.float32) / head_size)
        )
        self.register_buffer("inverse_frequency", inverse_frequency, persistent=False)

    def forward(self, sequence_length: int, device: torch.device) -> tuple[Tensor, Tensor]:
        positions = torch.arange(sequence_length, device=device, dtype=torch.float32)
        frequencies = torch.outer(positions, self.inverse_frequency.to(device))
        return frequencies.cos()[None, None, :, :], frequencies.sin()[None, None, :, :]


def apply_rotary(values: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    even = values[..., 0::2]
    odd = values[..., 1::2]
    return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.head_size = config.head_size
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.groups = config.num_heads // config.num_kv_heads
        self.q_proj = nn.Linear(config.hidden_size, config.num_heads * self.head_size, bias=False)
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_kv_heads * self.head_size, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_kv_heads * self.head_size, bias=False
        )
        self.out_proj = nn.Linear(config.num_heads * self.head_size, config.hidden_size, bias=False)
        self.rotary = RotaryEmbedding(self.head_size, config.rope_theta)

    def forward(self, hidden_states: Tensor) -> Tensor:
        batch_size, sequence_length, _ = hidden_states.shape
        query = (
            self.q_proj(hidden_states)
            .view(batch_size, sequence_length, self.num_heads, self.head_size)
            .transpose(1, 2)
        )
        key = (
            self.k_proj(hidden_states)
            .view(batch_size, sequence_length, self.num_kv_heads, self.head_size)
            .transpose(1, 2)
        )
        value = (
            self.v_proj(hidden_states)
            .view(batch_size, sequence_length, self.num_kv_heads, self.head_size)
            .transpose(1, 2)
        )
        cosine, sine = self.rotary(sequence_length, hidden_states.device)
        query = apply_rotary(query, cosine, sine)
        key = apply_rotary(key, cosine, sine)
        key = key.repeat_interleave(self.groups, dim=1)
        value = value.repeat_interleave(self.groups, dim=1)
        attended = functional.scaled_dot_product_attention(query, key, value, is_causal=True)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, sequence_length, -1)
        return self.out_proj(attended)


class FeedForward(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.down(functional.gelu(self.up(hidden_states), approximate="tanh"))


@dataclass(slots=True)
class MoEOutput:
    hidden_states: Tensor
    auxiliary_loss: Tensor
    router_z_loss: Tensor


class SparseMoE(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.experts_per_token = config.experts_per_token
        self.router = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            FeedForward(config.hidden_size, config.expert_intermediate_size)
            for _ in range(self.num_experts)
        )
        self.router_aux_loss = config.router_aux_loss
        self.router_z_loss = config.router_z_loss

    def forward(self, hidden_states: Tensor) -> MoEOutput:
        batch_size, sequence_length, hidden_size = hidden_states.shape
        flattened = hidden_states.reshape(-1, hidden_size)
        logits = self.router(flattened.to(self.router.weight.dtype))
        probabilities = functional.softmax(logits, dim=-1)
        weights, indices = probabilities.topk(self.experts_per_token, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        output = torch.zeros_like(flattened)
        for expert_index, expert in enumerate(self.experts):
            selected = (indices == expert_index).nonzero(as_tuple=False)
            if selected.numel() == 0:
                continue
            token_indices = selected[:, 0]
            rank_indices = selected[:, 1]
            expert_input = flattened.index_select(0, token_indices)
            expert_output = expert(expert_input)
            output.index_add_(
                0, token_indices, expert_output * weights[token_indices, rank_indices, None]
            )
        assignment = functional.one_hot(indices, self.num_experts).float().mean(dim=(0, 1))
        mean_probability = probabilities.mean(dim=0)
        auxiliary_loss = (
            self.router_aux_loss * self.num_experts * (assignment * mean_probability).sum()
        )
        router_z_loss = self.router_z_loss * logits.logsumexp(dim=-1).pow(2).mean()
        return MoEOutput(
            output.view(batch_size, sequence_length, hidden_size), auxiliary_loss, router_z_loss
        )


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig, use_moe: bool) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_epsilon)
        self.attention = GroupedQueryAttention(config)
        self.feed_forward_norm = RMSNorm(config.hidden_size, config.rms_norm_epsilon)
        self.feed_forward: SparseMoE | FeedForward
        self.feed_forward = (
            SparseMoE(config)
            if use_moe
            else FeedForward(config.hidden_size, config.dense_intermediate_size)
        )

    def forward(self, hidden_states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        hidden_states = hidden_states + self.attention(self.attention_norm(hidden_states))
        feed_forward_input = self.feed_forward_norm(hidden_states)
        if isinstance(self.feed_forward, SparseMoE):
            result = self.feed_forward(feed_forward_input)
            hidden_states = hidden_states + result.hidden_states
            return hidden_states, result.auxiliary_loss, result.router_z_loss
        return (
            hidden_states + self.feed_forward(feed_forward_input),
            hidden_states.new_zeros(()),
            hidden_states.new_zeros(()),
        )


class CausalLanguageModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(
            DecoderBlock(config, layer in config.moe_layers) for layer in range(config.num_layers)
        )
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_epsilon)
        self.language_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.language_head.weight = self.token_embedding.weight

    def forward(self, token_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if token_ids.size(1) > self.config.context_length:
            raise ValueError("input exceeds configured context length")
        hidden_states = self.token_embedding(token_ids)
        auxiliary_loss = token_ids.new_zeros((), dtype=hidden_states.dtype)
        router_z_loss = token_ids.new_zeros((), dtype=hidden_states.dtype)
        for block in self.blocks:
            hidden_states, block_auxiliary, block_z_loss = block(hidden_states)
            auxiliary_loss = auxiliary_loss + block_auxiliary
            router_z_loss = router_z_loss + block_z_loss
        logits = self.language_head(self.final_norm(hidden_states)).float()
        return logits, auxiliary_loss, router_z_loss

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
