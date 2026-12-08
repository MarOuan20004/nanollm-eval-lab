# Architecture Decision Records (ADR) Registry

This registry documents key architectural decisions, empirical ablations, and known limitations in **NanoLLM-Eval-Lab**.

---

## ADR Index

| ADR | Title | Date | Status |
| :--- | :--- | :---: | :---: |
| [ADR-001](#adr-001-rotary-positional-embeddings-rope-vs-sinusoidal-and-no-pe) | Rotary Positional Embeddings (RoPE) vs. Sinusoidal & No-PE | 2026-11-15 / 2026-12-07 | **Accepted (Confirmed)** |
| [ADR-002](#adr-002-pre-norm-rmsnorm-vs-layernorm) | Pre-Norm RMSNorm vs. LayerNorm | 2026-11-15 / 2026-12-07 | **Accepted (Parity at 2M)** |
| [ADR-003](#adr-003-gated-swiglu-vs-parameter-matched-gelu-mlp) | Gated SwiGLU vs. Parameter-Matched GELU MLP | 2026-11-15 / 2026-12-07 | **Accepted (Parity at 2M)** |
| [ADR-004](#adr-004-modular-key-value-cache-interface) | Modular Key-Value Cache Interface (`forward(x, past_kv)`) | 2026-11-15 | **Accepted** |
| [ADR-005](#adr-005-base-model-split-qwen25-15b-cuda-vs-pythia-70m-cpu) | Base Model Split: Qwen2.5-1.5B (CUDA) vs. Pythia-70M (CPU) | 2026-11-15 / 2026-12-07 | **Revised** |
| [ADR-006](#adr-006-lora--4-bit-nf4-qlora-fine-tuning-and-negative-result-analysis) | LoRA / 4-bit NF4 QLoRA & Empirical Capacity Limits | 2026-11-15 / 2026-12-07 | **Revised (Honest Findings)** |
| [ADR-007](#adr-007-exact-id--textual-span-matching-for-citation-verification) | Exact ID & Textual Span Matching for Citation Verification | 2026-11-15 | **Accepted** |
| [ADR-008](#adr-008-sentence-level-cpu-nli-groundedness-using-deberta-v3-small) | Sentence-Level CPU NLI Groundedness (`DeBERTa-v3-small`) | 2026-11-15 / 2026-12-07 | **Accepted (With 512-Tok Caveat)** |
| [ADR-009](#adr-009-three-tier-evaluation-suites-live-mock-regression-and-external-held-out) | Three-Tier Evaluation Suites (Live, Regression, External) | 2026-11-15 / 2026-12-07 | **Revised** |
| [ADR-010](#adr-010-roofline-interpretation-of-kv-cache-flops-vs-cpu-speedup) | Roofline Interpretation of KV-Cache FLOPs vs. CPU Speedup | 2026-12-07 | **Accepted** |

---

## Controlled Ablation Results Backing ADR-001, ADR-002, and ADR-003

All five variants were trained on identical TinyStories splits (`1,041,028` train / `99,313` held-out val tokens, ByteLevel BPE `vocab_size=1024`, `d_model=192`, `n_heads=6`, `n_layers=4`, `seq_len=128`, `batch_size=16`, `steps=250`, `seed=42`) on 12-core x86_64 CPU (`scripts/run_ablation.py`, stored in [`benchmarks/results/ablation_latest.md`](../benchmarks/results/ablation_latest.md)):

| Variant | Params | Train Loss | Val Loss | Val Perplexity | Delta PPL vs Baseline | ms / step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RoPE + RMSNorm + SwiGLU (Baseline)** | 1,967,808 | 3.7738 | 3.6913 | **40.10** | 0.00 (ref) | 378.7 |
| **Sinusoidal + RMSNorm + SwiGLU (ADR-001)** | 1,967,808 | 4.1491 | 4.0612 | **58.05** | +17.95 | 408.7 |
| **No-PE + RMSNorm + SwiGLU (ADR-001)** | 1,967,808 | 3.9368 | 3.8838 | **48.61** | +8.51 | 397.5 |
| **RoPE + LayerNorm + SwiGLU (ADR-002)** | 1,969,536 | 3.7693 | 3.6860 | **39.88** | -0.21 | 303.5 |
| **RoPE + RMSNorm + GELU (ADR-003)** | 1,967,808 | 3.7621 | 3.6740 | **39.41** | -0.68 | 320.5 |

---

## ADR-001: Rotary Positional Embeddings (RoPE) vs. Sinusoidal and No-PE
- **Date:** 2026-11-15 (Empirical ablation added 2026-12-07)
- **Context:** Additive positional encodings modify token residual representations, whereas RoPE injects relative token distance $(m - n)$ directly into the attention inner product $\mathbf{q}_m^T \mathbf{k}_n$.
- **Decision:** Default to `RotaryPositionalEmbedding` (`pos_encoding="rope"`), while retaining `SinusoidalPositionalEncoding` (with Vaswani $\sqrt{d_{\text{model}}}$ embedding scaling) and `"none"` as configurable toggles.
- **Empirical Outcome:** **Strongly confirmed.** Under identical 250-step training budgets on TinyStories, `RoPE` reached **40.10** validation perplexity vs. **48.61** (`+8.51` PPL) without positional encoding and **58.05** (`+17.95` PPL) with additive Sinusoidal PE.

---

## ADR-002: Pre-Norm RMSNorm vs. LayerNorm
- **Date:** 2026-11-15 (Empirical ablation added 2026-12-07)
- **Context:** `RMSNorm` removes mean centering and bias parameters relative to `nn.LayerNorm`, matching modern open-weight decoder architectures (Llama, Qwen2.5).
- **Decision:** Default to `RMSNorm` (`norm_type="rmsnorm"`) and expose `norm_type="layernorm"` for controlled comparison.
- **Empirical Outcome (Honest Scope):** At 1.97M parameters and 250 steps on CPU, `LayerNorm` (`39.88` PPL, `303.5 ms/step`) and `RMSNorm` (`40.10` PPL, `378.7 ms/step`) are within **0.21 PPL** of one another, and PyTorch's fused C++ `nn.LayerNorm` runs ~20% faster per step in eager CPU mode than an unfused Python `RMSNorm`. `RMSNorm` is retained as the default for architectural parity with Llama/Qwen rather than a CPU speed claim at tiny scale.

---

## ADR-003: Gated SwiGLU vs. Parameter-Matched GELU MLP
- **Date:** 2026-11-15 (Empirical ablation added 2026-12-07)
- **Context:** `SwiGLU` splits the up-projection into gating and value branches with $d_{\text{ff}} = \lceil \frac{8}{3}d_{\text{model}} / 64 \rceil \times 64$, matching the parameter budget of a $4 d_{\text{model}}$ 2-layer `GELU` MLP ($8 d_{\text{model}}^2$).
- **Decision:** Default to `SwiGLUMLP` (`mlp_type="swiglu"`) and expose parameter-matched `GELUMLP` (`mlp_type="gelu"`).
- **Empirical Outcome (Honest Scope):** At 1.97M parameters and 250 steps, parameter-matched `GELU` (`39.41` PPL, `320.5 ms/step`) performed slightly ahead (`-0.68` PPL, faster eager `F.gelu` kernel) of `SwiGLU` (`40.10` PPL, `378.7 ms/step`). SwiGLU advantages reported in the literature typically emerge at larger parameter and token scales; both options remain supported.

---

## ADR-004: Modular Key-Value Cache Interface
- **Date:** 2026-11-15
- **Context:** Naive autoregressive generation recomputes full-sequence attention at every step ($\mathcal{O}(T^3)$ total FLOPs).
- **Decision:** Expose `forward(x, past_kv=None) -> (output, new_past_kv)` on `CausalSelfAttentionWithKVCache` across all PE/Norm/MLP variants.
- **Consequences:**
  - Verified numerical parity against full-sequence recomputation at $\|\text{logits}_{\text{no\_cache}} - \text{logits}_{\text{kv\_cache}}\|_{\infty} < 10^{-5}$ across all 5 ablation variants (`tests/test_ablation_variants.py`).
  - Measured up to **19.71x** wall-clock CPU speedup at `L=1024` (`66226.55 ms -> 3360.72 ms`) with exact FP32 cache footprint `8192.0 KB`.

---

## ADR-005: Base Model Split: Qwen2.5-1.5B (CUDA) vs. Pythia-70M (CPU)
- **Date:** 2026-11-15 (Revised 2026-12-07)
- **Context:** 4-bit NormalFloat (`bitsandbytes` NF4) quantization requires CUDA kernels and is packaged under the optional `.[gpu]` extra, whereas CI and CPU-only machines install `.[dev]`.
- **Decision:** Explicitly separate two supported execution targets in `src/nanollm/qlora_finetune.py`:
  1. **CUDA GPU target (`pip install -e ".[dev,gpu]"`):** `Qwen/Qwen2.5-1.5B` with 4-bit NF4 double quantization (`quantization: nf4_4bit_cuda`).
  2. **CPU target (`pip install -e ".[dev]"`):** `EleutherAI/pythia-70m` in FP32 (`quantization: fp32_cpu`) for fast reproducible adapter training and CI dry-runs.

---

## ADR-006: LoRA / 4-bit NF4 QLoRA & Empirical Capacity Limits
- **Date:** 2026-11-15 (Revised 2026-12-07, Updated 2026-12-10)
- **Context:** Initial `v0.1.0` benchmarks evaluated an unconverged 3-step dry-run adapter without prompt loss masking or actual gradient accumulation, causing severe factuality regression without explanation.
- **Decision:** Fixed prompt-token `-100` loss masking (`build_supervised_batch`), implemented multi-step gradient accumulation, expanded `build_grounded_citation_dataset()` to 24 distinct examples, and ran both an 80-step CPU LoRA experiment (`EleutherAI/pythia-70m`, FP32, loss `4.1169 -> 0.7333`) and an 80-step Colab T4 4-bit NF4 QLoRA experiment (`Qwen/Qwen2.5-1.5B`, `nf4_4bit_cuda`, `1.182%` trainable params, loss `1.93095 -> 0.06326`, `213.26 s`).
- **Consequences (Candid Trade-off):**
  - Training loss converges cleanly and `Pythia-70M` learns valid JSON schema output compared to degenerate unformatted base output (`benchmarks/results/lora_before_after_latest.md`).
  - On the 25-query external suite (`factuality_colab_external_latest.json`), scaling `70M CPU LoRA -> 1.5B GPU QLoRA` raises **Grounded Citation Rate** from `0.6800` to `0.9600` (`+0.2800`), **Citation F1** from `0.6400` to `0.7200` (`+0.0800`), and **Abstention Accuracy** from `0.4800` to `0.6400` (`+0.1600`, achieving `1.0000` on `unanswerable_empty_context`).
  - However, QLoRA `Qwen2.5-1.5B` still scores only `0.1429` (`1/7`) abstention accuracy on `tricky_plausible_distractor`, confirming that `24` SFT examples induce format memorization rather than adversarial premise checking. In addition, the Colab T4 evaluation ran under `lexical_fallback` (`nli_neural_active: false`) due to Colab's `protobuf` conflict (`pyproject.toml` now pins `protobuf>=4.25.0,<7.0.0`). Expanding distractor SFT data, decode-time schema/abstention guards, and DPO preference pairs are targeted next.

---

## ADR-007: Exact ID & Textual Span Matching for Citation Verification
- **Date:** 2026-11-15
- **Context:** Generative models frequently emit fabricated citation IDs or attach valid IDs to unsupported paraphrases.
- **Decision:** Enforce zero-tolerance deterministic checks in `evaluate_citations`:
  1. Any citation ID absent from `retrieved_passages` is flagged as hallucinated.
  2. When a `span` is supplied, its normalized text must occur verbatim inside `passage.excerpt`.

---

## ADR-008: Sentence-Level CPU NLI Groundedness (`DeBERTa-v3-small`)
- **Date:** 2026-11-15 (Updated 2026-12-07)
- **Context:** Evaluating entailment in CI requires deterministic CPU execution without paid LLM-as-a-judge APIs.
- **Decision:** Run `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` on CPU via local snapshot resolution (`snapshot_download(..., local_files_only=True)` before network lookup so cached models work offline without falling back to lexical heuristics) with $P(\text{entailment}) > 0.5$.
- **Caveat Observed in Live Evaluation:** Concatenating 3 long multi-sentence passages into a single premise hit DeBERTa's `max_length=512` truncation during live TensorRAG-Engine auditing (`factuality_live_latest.json`), lowering answered groundedness (`0.4495`) even when `grounded_citation_rate` was `1.0000`. Evaluating sentence-vs-individual-passage pairs (max pooling across passages) is a direct improvement for future work.

---

## ADR-009: Three-Tier Evaluation Suites (Live, Regression, External)
- **Date:** 2026-11-15 (Revised 2026-12-07)
- **Context:** Relying solely on synthetic project-domain mock fixtures is circular and hides real retrieval/reranking behavior.
- **Decision:** Separate evaluation into three distinct benchmark artifacts:
  1. `benchmarks/factuality_live_tensorrag_25.json` (`--client-mode live`): 15 real queries from `../tensor-rag-engine/data/queries.jsonl` + 10 out-of-domain abstention queries streamed live over SSE from `POST /v1/query/stream`.
  2. `benchmarks/factuality_test_set_50.json` (`--client-mode mock`): 50 deterministic project-domain regression queries (20 answerable / 15 empty / 15 distractor) for offline CI/harness verification.
  3. `benchmarks/factuality_external_25.json` (`--client-mode mock`): 25 domain-independent CS/ML/systems queries (10 answerable / 8 empty / 7 distractor) containing zero references to TensorRAG/NanoLLM/SupplyChain.

---

## ADR-010: Roofline Interpretation of KV-Cache FLOPs vs. CPU Speedup
- **Date:** 2026-12-07
- **Context:** Analytical FLOPs ratios (`30.26x` at `L=64` up to `549.21x` at `L=1024`) are far larger than measured CPU wall-clock speedups (`2.09x` to `19.71x`).
- **Decision:** Report achieved CPU throughput (`no_cache_gflops_s` vs. `kv_cache_gflops_s`) alongside FLOPs and latency in `scripts/benchmark_kv_cache.py`, removing misleading `tracemalloc` process-RAM figures.
- **Rationale:** Without caching, `seq_len = t` forward passes execute dense matrix-matrix multiplications (`SGEMM`, `81.18–148.70 GFLOP/s`, compute-bound). Incremental KV-caching executes `seq_len = 1` matrix-vector operations (`GEMV`, `2.91–8.51 GFLOP/s`), which are memory-bandwidth bound and incur per-token Python/ATen dispatch and `torch.cat` allocation overhead.
