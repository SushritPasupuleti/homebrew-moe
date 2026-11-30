# Architecture

## Goal

Each model profile is a separate YAML document consumed by the same decoder-only, text-only architecture implementation. The default reference profile, `configs/model-4b.yaml`, targets approximately 4B stored parameters. Generated profiles such as `configs/model-16gb.yaml` preserve the architectural style while scaling dimensions to a hardware budget.

The model is sparse: all weights are stored, but each token visits only the configured top-$k$ experts in each MoE block. In the reference and generated 16 GB profiles, $k=2$ and five experts are available per MoE block.

## 4B Architecture Diagram

```mermaid
flowchart LR
    T["Token IDs<br/>32,000 vocabulary"] --> TE["Token Embedding<br/>32,000 x 2,304"]
    TE --> D0

    subgraph Stack["8 Decoder Blocks"]
        D0["Block 0<br/>Dense MLP"]
        D1["Block 1<br/>Sparse MoE"]
        D2["Block 2<br/>Dense MLP"]
        D3["Block 3<br/>Sparse MoE"]
        D4["Block 4<br/>Dense MLP"]
        D5["Block 5<br/>Sparse MoE"]
        D6["Block 6<br/>Dense MLP"]
        D7["Block 7<br/>Dense MLP"]
        D0 --> D1 --> D2 --> D3 --> D4 --> D5 --> D6 --> D7
    end

    D7 --> N["Final RMSNorm"]
    N --> LH["LM Head<br/>Tied? No in 4B profile"]
    LH --> P["Next-Token Logits<br/>32,000 per position"]

    subgraph Block["One Decoder Block"]
        X["Hidden states"] --> ATTN_N["RMSNorm"]
        ATTN_N --> GQA["Grouped-Query Self-Attention<br/>24 Q heads / 8 KV heads<br/>RoPE + causal mask"]
        X --> ATT_RES["Residual add"]
        GQA --> ATT_RES
        ATT_RES --> FFN_N["RMSNorm"]
        FFN_N --> FFN["Dense MLP or Sparse MoE"]
        ATT_RES --> FF_RES["Residual add"]
        FFN --> FF_RES
    end

    subgraph Dense["Dense MLP"]
        DU["Up projection<br/>2,304 -> 8,192"] --> DG["GELU"]
        DG --> DD["Down projection<br/>8,192 -> 2,304"]
    end

    subgraph MoE["Sparse MoE"]
        R["Router logits<br/>2,304 -> 5"]
        R --> T2["Top-2 softmax"]
        T2 --> E1["Expert 1"]
        T2 --> E2["Expert 2"]
        T2 --> E3["Expert 3"]
        T2 --> E4["Expert 4"]
        T2 --> E5["Expert 5"]
        E1 --> W["Renormalized weighted sum"]
        E2 --> W
        E3 -.-> W
        E4 -.-> W
        E5 -.-> W
    end

    FFN -.-> Dense
    FFN -.-> MoE
```

An expert is a two-matrix GELU MLP:

$$
\operatorname{Expert}(x)=W_\text{down}\,\operatorname{GELU}(W_\text{up}x)
$$

For token $x$, the router produces logits $r=xW_\text{router}^\top$, then probabilities
$p=\operatorname{softmax}(r)$. The implementation selects the top two experts and renormalizes
their two weights:

$$
e_i=\operatorname{top2}(p),\qquad
y=\sum_{i\in e_i}\frac{p_i}{p_1+p_2}\operatorname{Expert}_i(x)
$$

This is a decoder-only language model: context flows left to right, every self-attention mask is causal, and the LM head predicts the next token.

| Property | 4B Reference |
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

Every YAML records its own expected expert and total parameter ranges. For the reference profile these are 200M-250M per expert and 3.8B-4.2B total. The generated 16 GB profile records narrow bounds around 20.6M per expert and 360.6M total. A tiny test configuration verifies that the estimator equals the real PyTorch module count. This makes generated profiles independently valid rather than forcing all YAML files to look like the 4B design.

Each YAML also selects a device policy: `auto`, `cuda`, or `mps`. `auto` prefers CUDA and falls back to MPS. This is a training/runtime policy and does not change parameter accounting.

## Active Compute

For the 4B reference, a token traverses all attention and dense layers, but only two of five experts in each MoE layer. Roughly 6 expert instances are therefore active per token, giving about 2B parameter-class computation per token. This is not equivalent to a 2B dense model: routing, communication, and expert imbalance are material costs. Generated profiles retain the same sparse structure but have different active parameter counts.

The reference profile's unusually large individual experts and only three MoE layers are deliberate constraints from the original 4B request. A conventional 8-layer MoE model with 200M experts in every layer would greatly exceed 4B total parameters. The configuration generator scales width, intermediate sizes, layer count, and MoE layer count together; it is meant for practical hardware profiles, not exact architectural equivalence. If training quality is poor, consider more but smaller experts, more layers, and shared experts rather than merely increasing the router's `top_k`.

## Generating Hardware Profiles

`homebrew-configure` derives a new YAML without modifying its source. It searches candidate scales, computes the repository's exact analytical parameter estimate, and selects the largest candidate whose parameter-state estimate fits the requested VRAM budget.

```bash
make configure \
  MODEL_CONFIG=configs/model-4b.yaml \
  VRAM_GB=16 \
  GENERATED_CONFIG=configs/model-16gb.yaml
```

The default estimate uses 18 bytes per parameter for mixed-precision model, gradients, and AdamW state, and reserves 45% of VRAM for activations, allocator overhead, and runtime buffers. Increase the reserve or use a lower bytes-per-parameter assumption explicitly with the CLI:

```bash
uv run homebrew-configure \
  --source configs/model-4b.yaml \
  --output configs/model-16gb-safe.yaml \
  --vram-gb 16 \
  --reserve-fraction 0.55
```

These are planning defaults, not a measured peak. The resulting file owns its full shape and its validation ranges, so it can be passed consistently to `inspect`, `preflight`, `train`, `evaluate`, and `generate`.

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
