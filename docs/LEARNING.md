# Learning Path

## 1. Python and PyTorch Mechanics

- [PyTorch tutorials](https://pytorch.org/tutorials/): start with tensors, autograd, `nn.Module`, data loaders, and mixed precision.
- [PyTorch FSDP tutorial](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html): understand parameter sharding, wrapping, state dicts, and communication.
- [Tokenizers documentation](https://huggingface.co/docs/tokenizers/): learn byte-level BPE, normalization, pre-tokenization, special tokens, and vocabulary tradeoffs.

Write and test these first in a 1M-20M parameter model: a forward pass, manual cross entropy, a one-batch backward pass, and a text-generating inference loop. Do not debug distributed 4B training before those pieces are obvious.

## 2. Build a Dense Transformer

Read code and papers together, then reproduce each mechanism:

- [Andrej Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT): compact PyTorch pretraining implementation.
- [minGPT](https://github.com/karpathy/minGPT): small, readable transformer components.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): original transformer architecture.
- [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf): autoregressive language modeling and scaling context.
- [Rotary Position Embedding](https://arxiv.org/abs/2104.09864): relative position encoding used here.
- [Llama paper](https://arxiv.org/abs/2302.13971): RMSNorm, SwiGLU, RoPE, and grouped-query-adjacent design context.
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): visual introduction to embeddings, attention, residual paths, and decoding.
- [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/): a line-by-line implementation of the original architecture.
- [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/): intuitive coverage of autoregressive transformer inference.

Study causal masking, attention scaling, residual paths, normalization placement, token embeddings, weight tying, optimizer state, and gradient checkpointing. The code in this repository uses a two-matrix GELU MLP to make the requested parameter budget direct; a production iteration may prefer a gated MLP and recalculate expert sizes.

For this repository's attention math, first derive
$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_h})V$,
then repeat or map KV heads for grouped-query attention. The [LLM Visualization](https://bbycroft.net/llm) project is useful for seeing tensor shapes and attention flow interactively.

## 3. Learn Mixture of Experts

- [GShard](https://arxiv.org/abs/2006.16668): conditional computation for scaling transformers.
- [Switch Transformers](https://arxiv.org/abs/2101.03961): top-1 routing and auxiliary load balancing.
- [ST-MoE](https://arxiv.org/abs/2202.08906): stability and design lessons from large sparse language models.
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088): a practical open sparse mixture architecture with top-2 routing.
- [DeepSeekMoE](https://arxiv.org/abs/2401.06066): fine-grained experts and shared experts.
- [Hugging Face MoE overview](https://huggingface.co/blog/moe): a practical explanation of router choices, load balancing, and sparse versus dense parameters.
- [Fast.ai: The Blanchard Equation for MoE](https://www.fast.ai/posts/2024-08-15-moe.html): intuition for parameter, active, and compute scaling.

Implement routing in stages: select experts for a tiny input by hand, verify top-k weights sum to one, inspect token counts per expert, then profile communication. The router should be treated as a trainable and failure-prone component, not a black box wrapper.

Useful MoE equations are:

$$
P_\text{expert}=d_\text{model}\times d_\text{expert}
             +d_\text{expert}\times d_\text{model}
             =2d_\text{model}d_\text{expert}
$$

$$
L_\text{aux}
=N_\text{experts}\sum_{i=1}^{N_\text{experts}}
\left(\text{fraction assigned to }i\right)
\left(\text{mean probability of }i\right)
$$

The assignment fraction and mean probability both concern a balanced batch. Their product is large for an overloaded expert and approaches $1/N$ for an ideal uniform routing distribution.

## 4. Data, Tokenization, and Scaling

- [FineWeb](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1): web-corpus filtering and ablations.
- [Dolma](https://allenai.github.io/dolma/): transparent curation and multi-source mixture.
- [Llama 3 report](https://arxiv.org/abs/2407.21783): tokenizer, filtering, quality, and large-scale LLM engineering practices.
- [Chinchilla](https://arxiv.org/abs/2203.15556): compute-optimal token/parameter tradeoff.
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361): loss behavior as model, data, and compute scale.

Treat scaling laws as planning estimates, not promises. MoE active/total parameter ambiguity, corpus quality, and architecture can materially change the optimum.

## 5. Evaluation and Safety

- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness): standard task suites; pin revisions for reproducibility.
- [HELM](https://crfm.stanford.edu/helm/): evaluation dimensions beyond one benchmark average.
- [OWASP GenAI Security Project](https://genai.owasp.org/): deployment threats that model-only testing does not cover.

Start with held-out perplexity, duplicate/contamination tests, and a small frozen task suite. Expand to robustness, bias, factuality, instruction behavior, and refusal testing after pretraining.

## Suggested Build Sequence

1. Rebuild and unit-test attention from scalar equations.
2. Implement the dense decoder and overfit a few examples.
3. Add RoPE, grouped-query attention, and RMSNorm.
4. Replace one MLP with a two-expert top-1 router and inspect assignments.
5. Add top-k routing, balancing loss, and z-loss.
6. Run a tiny distributed job and intentionally resume from a checkpoint.
7. Scale width/depth until the measured memory and throughput are understood.
8. Change this repository's default architecture only after profiling.
