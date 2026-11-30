# Architecture

## Goal

The default configuration is a decoder-only, text-only causal language model targeting approximately 4B stored parameters. It is sparse: all weights are stored, but each token visits only two experts in each MoE block.

| Property | Default |
| --- | ---: |
| Vocabulary | 32,000 |
| Context | 4,096 tokens |
| Hidden size | 2,304 |
| Decoder layers | 8 |
| Attention heads / KV heads | 24 / 8 |
| Dense blocks | 5 |
| MoE blocks | 3 |
| Experts per MoE block | 5 |
| Active experts per token | 2 |
| Expert MLP width | 49,152 |

A layer contains pre-norm grouped-query self-attention, residual connections, and either a dense MLP or top-k MoE. The attention uses rotary position embeddings and causal scaled dot-product attention. Experts are GELU MLPs with two matrices. The router uses top-2 softmax weights, a load-balancing auxiliary loss, and a router z-loss.

## Parameter Accounting

Expert parameters are counted as:

$$
P_{expert}=2 d_{model} d_{expert}
$$

With $d_{model}=2304$ and $d_{expert}=49152$:

$$
P_{expert}=226,492,416
$$

Each of the three MoE blocks contains five experts. The full repository estimate is 3,846,905,856 parameters (3.847B), including token and output embeddings, attention, routers, dense MLPs, and normalization. Run `make inspect` before changing shapes.

The configuration validates that every expert is between 200M and 250M parameters and that the whole estimate remains between 3.8B and 4.2B. A tiny test configuration verifies that the estimator equals the real PyTorch module count.

## Active Compute

A token traverses all attention and dense layers, but only two of five experts in each MoE layer. Roughly 6 expert instances are therefore active per token, giving about 2B parameter-class computation per token. This is not equivalent to a 2B dense model: routing, communication, and expert imbalance are material costs.

The unusually large individual experts and only three MoE layers are deliberate constraints from the request. A conventional 8-layer MoE model with 200M experts in every layer would greatly exceed 4B total parameters. If training quality is poor, consider more but smaller experts, more layers, and shared experts rather than merely increasing the router's `top_k`.

## Important Tradeoffs

- **Memory:** model weights need about 7.7 GB in bf16, but AdamW states, master weights, gradients, activations, and communication buffers make the realistic training footprint much larger.
- **Routing:** top-k assignment is discontinuous and must be monitored. Track per-expert token fractions and overflow; a low average loss can still hide dead experts.
- **Capacity:** the educational implementation does not drop tokens or impose expert capacity. This preserves all examples but can create severe compute imbalance.
- **Communication:** FSDP shards parameters. Expert layers still create load and collective communication different from a dense transformer; test the actual cluster before a long run.
- **Context:** the implementation is training-oriented and recomputes the full input. Add KV caching before treating generation as serving infrastructure.

## Deliberate Next Steps

1. Add held-out perplexity and task evaluations.
2. Add per-expert routing metrics and tensorboard/W&B logging.
3. Add expert capacity, token dropping policy, or expert-parallel dispatch only after measuring imbalance.
4. Add activation checkpointing and then profile memory by layer.
5. Add a tiny overfit configuration to prove the training loop can drive loss to zero.
