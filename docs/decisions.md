# Architecture Decision Records (ADR) Registry

This registry documents key architectural decisions made during the design, implementation, and benchmarking of **NanoLLM-Eval-Lab**.

---

## ADR Index

| ADR | Title | Status |
| :--- | :--- | :---: |
| [ADR-001](#adr-001-rotary-positional-embeddings-rope-vs-absolute-sinusoidal-embeddings) | Rotary Positional Embeddings (RoPE) vs. Absolute Sinusoidal Embeddings | **Accepted** |
| [ADR-002](#adr-002-pre-norm-root-mean-square-layer-normalization-rmsnorm-vs-layernorm) | Pre-Norm Root Mean Square Layer Normalization (RMSNorm) vs. LayerNorm | **Accepted** |
| [ADR-003](#adr-003-gated-swiglu-feed-forward-networks-vs-standard-gelu-mlp) | Gated SwiGLU Feed-Forward Networks vs. Standard GELU MLP | **Accepted** |
| [ADR-004](#adr-004-modular-key-value-cache-interface-for-linear-autoregressive-complexity) | Modular Key-Value Cache Interface for Linear Autoregressive Complexity | **Accepted** |
| [ADR-005](#adr-005-model-selection-for-grounded-cited-answering-qwen25-15b) | Model Selection for Grounded Cited Answering (Qwen2.5-1.5B) | **Accepted** |
| [ADR-006](#adr-006-4-bit-normalfloat-nf4-qlora-parameter-efficient-fine-tuning) | 4-bit NormalFloat (NF4) QLoRA Parameter-Efficient Fine-Tuning | **Accepted** |
| [ADR-007](#adr-007-exact-id--textual-span-matching-for-citation-verification) | Exact ID & Textual Span Matching for Citation Verification | **Accepted** |
| [ADR-008](#adr-008-sentence-level-cpu-nli-groundedness-using-deberta-v3-small) | Sentence-Level CPU NLI Groundedness using DeBERTa-v3-small | **Accepted** |
| [ADR-009](#adr-009-deterministic-50-query-stratified-benchmark-oracle) | Deterministic 50-Query Stratified Benchmark Oracle | **Accepted** |

---

## ADR-001: Rotary Positional Embeddings (RoPE) vs. Absolute Sinusoidal Embeddings
- **Context:** Absolute positional embeddings (additive sinusoidal or learned vectors) degrade when extrapolating beyond training sequence lengths and inject positional information directly into token residual representations.
- **Decision:** Implement Rotary Positional Embeddings (`RotaryPositionalEmbedding`) applied directly to query and key vectors in each attention head via complex coordinate rotation.
- **Consequences:** Relative token distances $(m - n)$ are incorporated directly into the attention inner product $\mathbf{q}_m^T \mathbf{k}_n$, enabling precomputed cosine and sine caching and preserving residual state purity.

---

## ADR-002: Pre-Norm Root Mean Square Layer Normalization (RMSNorm) vs. LayerNorm
- **Context:** Standard Layer Normalization computes both mean and variance, requiring two reduction passes over hidden dimensions and storing scale/bias parameters.
- **Decision:** Use Pre-Norm `RMSNorm` across transformer layers with trainable scaling weights and epsilon regularizer ($\epsilon = 10^{-6}$).
- **Consequences:** Eliminates mean centering computations, reducing CPU memory bandwidth pressure while preserving scale invariance and matching modern open-weight architectures (e.g., Llama, Qwen2.5).

---

## ADR-003: Gated SwiGLU Feed-Forward Networks vs. Standard GELU MLP
- **Context:** Standard two-layer perceptrons with ReLU or GELU exhibit limited parameter efficiency when scaling down to compact decoder architectures.
- **Decision:** Implement SwiGLU activation $\text{SwiGLU}(\mathbf{x}) = (\text{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}}) \odot (\mathbf{x}\mathbf{W}_{\text{up}}))\mathbf{W}_{\text{down}}$ with intermediate dimension set to $\lceil\frac{8}{3}d_{\text{model}} / 64\rceil \times 64$.
- **Consequences:** Multiplicative gating delivers superior representational capacity and downstream language modeling perplexity at equivalent FLOP budgets.

---

## ADR-004: Modular Key-Value Cache Interface for Linear Autoregressive Complexity
- **Context:** Generating $T$ tokens naively recomputes attention over all $t \in [1, T]$ historical tokens at each step, yielding cubic $\mathcal{O}(T^3)$ total generation FLOPs and quadratic $\mathcal{O}(T^2)$ per-token step latency.
- **Decision:** Expose a standardized interface `forward(x, past_kv=None) -> (output, new_past_kv)` on `CausalSelfAttentionWithKVCache` and support layer-wise modular injection in `NanoDecoderLM`.
- **Consequences:**
  - Reduces per-token step complexity to linear $\mathcal{O}(T)$ and total sequence complexity to quadratic $\mathcal{O}(T^2)$.
  - Verified numerical parity against full sequence recomputation at $\|\text{logits}_{\text{no\_cache}} - \text{logits}_{\text{kv\_cache}}\|_{\infty} < 10^{-5}$.
  - Demonstrates up to 13.06x empirical generation speedup at $L=1024$ on CPU.

---

## ADR-005: Model Selection for Grounded Cited Answering (Qwen2.5-1.5B)
- **Context:** Low-resource instruction tuning for cited retrieval-augmented generation requires strong base adherence to structured JSON schemas and low VRAM footprint for single-GPU training.
- **Decision:** Adopt `Qwen/Qwen2.5-1.5B` as the primary base model for cited question-answering adaptation.
- **Consequences:** High pre-trained instruction-following capability, native support for JSON generation constraints, and memory footprint under 3.5 GB VRAM in 4-bit precision, enabling fast training runs on free-tier T4 GPUs.

---

## ADR-006: 4-bit NormalFloat (NF4) QLoRA Parameter-Efficient Fine-Tuning
- **Context:** Full parameter fine-tuning of 1.5B parameter models exceeds consumer GPU memory limits and risks catastrophic forgetting of pre-trained capabilities.
- **Decision:** Employ QLoRA with 4-bit NormalFloat (`bitsandbytes` NF4), double quantization, and rank $r=16, \alpha=32$ low-rank adapters applied to all linear projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Consequences:** Restricts trainable parameters to under 1.5% of total model weights while maintaining 16-bit computational fidelity and enabling rapid convergence in under 25 minutes on T4 hardware.

---

## ADR-007: Exact ID & Textual Span Matching for Citation Verification
- **Context:** RAG pipelines frequently emit hallucinated citations (referencing non-existent documents or attributing fabricated statements to valid document IDs).
- **Decision:** Implement zero-tolerance deterministic verification (`evaluate_citations`):
  1. Any citation ID not present in retrieved context passages is rejected as hallucinated.
  2. If an exact textual span is claimed, it must exist verbatim as a substring within the retrieved passage.
- **Consequences:** Yields strict, un-gameable precision, recall, and F1 metrics for attribution auditing without subjective LLM-as-a-judge biases.

---

## ADR-008: Sentence-Level CPU NLI Groundedness using DeBERTa-v3-small
- **Context:** Evaluating factual entailment of generated answers against retrieved context must run reliably in automated CI without requiring heavy GPU clusters.
- **Decision:** Deploy `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` (~400 MB) on CPU, evaluating each generated sentence as a hypothesis against concatenated retrieved passages as the premise with an entailment threshold $P(\text{entailment}) > 0.5$.
- **Consequences:** Evaluates 50 benchmark queries in under 2 minutes on standard CPU, providing granular counts of entailed, contradicted, and neutral claims with verified contrastive discrimination.

---

## ADR-009: Deterministic 50-Query Stratified Benchmark Oracle
- **Context:** Evaluating factuality regressions requires a version-controlled, stratified benchmark with known ground truth across varied difficulty levels.
- **Decision:** Version `benchmarks/factuality_test_set_50.json` with three balanced strata:
  - 20 Answerable technical queries with valid evidence.
  - 15 Unanswerable queries with empty context (requiring explicit abstention).
  - 15 Tricky distractor queries containing plausible semantic distractors.
- **Consequences:** Provides a reproducible testbed for measuring citation precision/recall, NLI groundedness, and legitimate abstention accuracy across baseline and fine-tuned model variants.
