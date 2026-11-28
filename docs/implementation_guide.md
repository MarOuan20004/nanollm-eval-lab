# 🔬 NanoLLM-Eval-Lab: Complete Technical Implementation & Architecture Guide

> **Author:** Marwane Hajjy — ENSIMAG (Grenoble INP) & M2 AI (Université Grenoble Alpes)  
> **Repository:** `nanollm-eval-lab`  
> **Core Architecture:** Decoder-only Transformer with Rotary Positional Embeddings (RoPE), Pre-RMSNorm, SwiGLU, modular Key-Value Cache ($\mathcal{O}(T)$ step complexity), 4-bit NormalFloat (NF4) QLoRA instruction-tuning, W3C Server-Sent Events (SSE) streaming client, and a three-dimensional orthogonal factuality evaluation harness (exact citation F1, CPU DeBERTa-v3 NLI groundedness, and context-aware abstention accuracy).  
> **Quality Gates:** 100% test pass rate (strict numerical parity $\|\Delta \text{logits}\|_\infty < 10^{-5}$), 0 Ruff lint/format errors, 0 Mypy static typing errors, headless GitHub Actions CI/CD.

---

## 📑 Table of Contents

1. [Executive Summary & Cross-Project System Architecture (The A ↔ C Synergy Boundary)](#1-executive-summary--cross-project-system-architecture-the-a--c-synergy-boundary)
2. [Complete Repository Layout & Module Directory](#2-complete-repository-layout--module-directory)
3. [Core Architecture: Decoder-Only Transformer from Scratch](#3-core-architecture-decoder-only-transformer-from-scratch)
   - [3.1 Rotary Positional Embeddings (RoPE)](#31-rotary-positional-embeddings-rope)
   - [3.2 Pre-Norm RMSNorm & SwiGLU Feed-Forward Network](#32-pre-norm-rmsnorm--swiglu-feed-forward-network)
   - [3.3 Modular Causal Self-Attention with Incremental Key-Value Cache](#33-modular-causal-self-attention-with-incremental-key-value-cache)
   - [3.4 NanoDecoderLM & Autoregressive Decoding Loop](#34-nanodecoderlm--autoregressive-decoding-loop)
4. [Parameter-Efficient Fine-Tuning: 4-Bit NormalFloat QLoRA Pipeline](#4-parameter-efficient-fine-tuning-4-bit-normalfloat-qlora-pipeline)
   - [4.1 Quantization & PEFT Target Configuration](#41-quantization--peft-target-configuration)
   - [4.2 The Structured Output & Citation JSON Schema Contract](#42-the-structured-output--citation-json-schema-contract)
   - [4.3 Dual-Mode Execution: Production Training vs. Local Dry-Run](#43-dual-mode-execution-production-training-vs-local-dry-run)
5. [The Integration Layer: Asynchronous W3C SSE Client](#5-the-integration-layer-asynchronous-w3c-sse-client)
   - [5.1 W3C Event Stream Protocol & `parse_sse_lines`](#51-w3c-event-stream-protocol--parse_sse_lines)
   - [5.2 `TensorRAGClient`: Live HTTPX Streaming vs. Deterministic Fixtures](#52-tensorragclient-live-httpx-streaming-vs-deterministic-fixtures)
6. [The Three-Dimensional Orthogonal Factuality Evaluation Framework](#6-the-three-dimensional-orthogonal-factuality-evaluation-framework)
   - [6.1 Dimension 1: Deterministic Citation Verification (ID & Span Matching)](#61-dimension-1-deterministic-citation-verification-id--span-matching)
   - [6.2 Dimension 2: Sentence-Level CPU NLI Groundedness (`DeBERTa-v3-small`)](#62-dimension-2-sentence-level-cpu-nli-groundedness-deberta-v3-small)
   - [6.3 Dimension 3: Strict Contextual Abstention Accuracy](#63-dimension-3-strict-contextual-abstention-accuracy)
   - [6.4 Pydantic Telemetry Schemas & Reporting Contracts](#64-pydantic-telemetry-schemas--reporting-contracts)
7. [The 50-Query Stratified Factuality Benchmark Suite](#7-the-50-query-stratified-factuality-benchmark-suite)
   - [7.1 Category Stratification: 20 Answerable / 15 Empty / 15 Distractor](#71-category-stratification-20-answerable--15-empty--15-distractor)
   - [7.2 Benchmark Generation Pipeline & Gold Annotation Rules](#72-benchmark-generation-pipeline--gold-annotation-rules)
8. [Comparative Evaluation Harness: Base Zero-Shot vs. QLoRA Fine-Tuned](#8-comparative-evaluation-harness-base-zero-shot-vs-qlora-fine-tuned)
   - [8.1 Harness Workflow & Data Flow](#81-harness-workflow--data-flow)
   - [8.2 Empirical Results & Metric Trade-Off Analysis](#82-empirical-results--metric-trade-off-analysis)
9. [Key-Value Cache Scalability & Computational Complexity Benchmark](#9-key-value-cache-scalability--computational-complexity-benchmark)
   - [9.1 Analytical FLOPs Formulation & Memory Footprint Equations](#91-analytical-flops-formulation--memory-footprint-equations)
   - [9.2 Latency Scaling Across Sequence Lengths $L \in [64, 1024]$](#92-latency-scaling-across-sequence-lengths-l-in-64-1024)
10. [Testing Strategy, Quality Gates & CI/CD Pipeline](#10-testing-strategy-quality-gates--cicd-pipeline)
    - [10.1 Numerical Parity & Causal Masking Invariance Tests](#101-numerical-parity--causal-masking-invariance-tests)
    - [10.2 NLI Contrastive Discrimination Tests (10 Controlled Pairs)](#102-nli-contrastive-discrimination-tests-10-controlled-pairs)
    - [10.3 GitHub Actions Workflow & Headless Dependency Resolution](#103-github-actions-workflow--headless-dependency-resolution)
11. [Architecture Decision Records (ADRs)](#11-architecture-decision-records-adrs)
12. [Operational Runbook & Reproduction Guide](#12-operational-runbook--reproduction-guide)

---

## 1. Executive Summary & Cross-Project System Architecture (The A ↔ C Synergy Boundary)

### 1.1 The Production Challenge
In modern AI systems engineering, deploying generative Large Language Models (LLMs) on top of Retrieval-Augmented Generation (RAG) platforms introduces three major operational vulnerabilities:
1. **Quadratic Generation Latency:** Without incremental caching, autoregressively generating $T$ tokens requires re-running self-attention over the entire historical sequence at every step, yielding cubic $\mathcal{O}(T^3)$ total computational complexity and severe CPU/GPU execution bottlenecks.
2. **Subjective & Slow LLM-as-a-Judge Evaluation:** Industrial evaluation pipelines often rely on expensive cloud LLM APIs (GPT-4) to judge model outputs. This introduces prohibitive financial cost, non-deterministic scoring, network latency, and zero reproducibility in offline CI/CD pipelines.
3. **Uncalibrated Hallucinations & Fabricated Citations:** Standard instruction-tuned models frequently hallucinate document IDs (e.g., citing `[Doc 999]` when only 3 documents were retrieved) or invent plausible-sounding facts when the retrieved context is completely devoid of evidence.

### 1.2 The NanoLLM-Eval-Lab Solution
`NanoLLM-Eval-Lab` (Project C) provides an end-to-end, reproducible, hardware-conscious solution:
- **Core Inference Engine:** A clean PyTorch decoder-only Transformer built from scratch incorporating modern architectural primitives (RoPE, Pre-RMSNorm, SwiGLU) with a stateful Key-Value cache reducing per-token step complexity to $\mathcal{O}(T)$.
- **PEFT Instruction-Tuning:** A 4-bit NormalFloat (NF4) QLoRA pipeline adapting lightweight open-weight models (`Qwen2.5-0.5B-Instruct` / `Qwen2.5-1.5B`) to strictly adhere to a structured JSON output contract with grounded citations.
- **The Cross-Project Synergy Boundary (A ↔ C):** NanoLLM couples seamlessly to `tensor-rag-engine` (Project A) via an asynchronous W3C Server-Sent Events (SSE) client without modifying a single line of Project A’s codebase.
- **Three-Dimensional Orthogonal Factuality Evaluator:** A deterministic, 100% CPU-executable evaluation harness that quantifies factual accuracy across three non-overlapping axes: exact citation precision/recall/F1, sentence-level Natural Language Inference (NLI) groundedness using `DeBERTa-v3-small`, and context-aware abstention accuracy.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        Project A: TensorRAG-Engine (Untouched API)                     │
│   POST /v1/query/stream                                                                │
│   - Two-Stage Retrieval (Dense BGE-small + Sparse BM25 RRF)                            │
│   - ONNX Runtime INT8 Cross-Encoder Re-Ranking                                         │
│   - W3C Server-Sent Events: event: citations -> event: token -> event: done            │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │ HTTP SSE Stream (A <-> C Boundary)
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        Project C: NanoLLM-Eval-Lab (Evaluation Lab)                    │
│                                                                                        │
│  ┌──────────────────────────────────────────────────────────────────────────────────┐  │
│  │ 1. Asynchronous Ingestion & Streaming Client (tensor_rag_client.py)              │  │
│  │    - W3C Event Stream Parser (event: citations, token, done)                     │  │
│  │    - Dual-Mode: Live HTTPX connection OR Deterministic Mock Fixtures (CI/Offline)│  │
│  └────────────────────────────────────────┬─────────────────────────────────────────┘  │
│                                           │                                            │
│                     ┌─────────────────────┴──────────────────────┐                     │
│                     ▼                                            ▼                     │
│  ┌──────────────────────────────────────┐  ┌────────────────────────────────────────┐  │
│  │ Baseline RAG Output (Base System)    │  │ QLoRA Fine-Tuned Model (qlora_finetune)│  │
│  │ - Uncalibrated generation            │  │ - 4-bit NormalFloat (NF4) LoRA Adapter │  │
│  │ - Raw inline citations               │  │ - Strict JSON Schema Citation Contract │  │
│  └──────────────────┬───────────────────┘  └───────────────────┬────────────────────┘  │
│                     │                                          │                       │
│                     └─────────────────────┬────────────────────┘                       │
│                                           │                                            │
│                                           ▼                                            │
│  ┌──────────────────────────────────────────────────────────────────────────────────┐  │
│  │ 2. Three-Dimensional Orthogonal Factuality Evaluator (factuality_eval.py)       │  │
│  │                                                                                  │  │
│  │  [Dim 1: Citation Verification]  [Dim 2: Sentence-Level NLI]  [Dim 3: Abstention]│  │
│  │  - Zero-tolerance ID check       - MoritzLaurer/DeBERTa-v3   - Context Oracle   │  │
│  │  - Exact textual span match      - Dynamic id2label mapping  - Binary Precision │  │
│  │  - Precision / Recall / F1       - tau = 0.5 threshold       - Refusal Accuracy │  │
│  └────────────────────────────────────────┬─────────────────────────────────────────┘  │
│                                           │                                            │
│                                           ▼                                            │
│  ┌──────────────────────────────────────────────────────────────────────────────────┐  │
│  │ 3. Automated Telemetry & Benchmark Reporting (evaluate_factuality.py)           │  │
│  │    - Stratified Evaluation across 50 Annotated Queries (20 Ans / 15 Empty / 15 Dis)│  │
│  │    - Markdown Tables & Machine-Readable JSON Telemetry (`benchmarks/results/`)   │  │
│  └──────────────────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Complete Repository Layout & Module Directory

The repository follows standard production Python packaging conventions, isolating source code in `src/nanollm`, executable scripts in `scripts/`, test suites in `tests/`, and versioned datasets in `benchmarks/`:

```
nanollm-eval-lab/
├── .github/
│   └── workflows/
│       └── ci.yml                   # Headless CI: Ruff lint, Ruff format, Mypy, Pytest
├── .gitignore                       # Clean Git exclusion rules
├── LICENSE                          # MIT License (Copyright 2026 Marwane Hajjy)
├── README.md                        # Production README with architecture & quickstart
├── pyproject.toml                   # PEP 518/621 build configuration and dependency locks
├── docs/
│   └── decisions.md                 # Architecture Decision Records (ADR-001 to ADR-009)
├── benchmarks/
│   ├── factuality_test_set_50.json  # 50 stratified queries (20 ans, 15 empty, 15 distractor)
│   └── results/
│       ├── kv_cache_bench_latest.json
│       ├── kv_cache_bench_latest.md
│       ├── factuality_eval_latest.json
│       └── factuality_eval_latest.md
├── notebooks/
│   ├── benchmark_kv_cache.ipynb     # Self-contained KV-Cache visual benchmark notebook
│   └── qlora_finetune.ipynb         # Google Colab T4 QLoRA 4-bit fine-tuning notebook
├── scripts/
│   ├── benchmark_kv_cache.py        # Latency, memory & FLOPs benchmark generator
│   ├── evaluate_factuality.py       # Comparative evaluation harness (Base vs. QLoRA)
│   └── generate_factuality_test_set.py # Oracle test set generator & validator
├── src/
│   └── nanollm/
│       ├── __init__.py              # Package entry point
│       ├── attention_kv.py          # RoPE, Causal Masking & Stateful Key-Value Cache
│       ├── model.py                 # RMSNorm, SwiGLU MLP, DecoderBlock & NanoDecoderLM
│       ├── qlora_finetune.py        # 4-bit NormalFloat QLoRA training pipeline & inference
│       ├── tensor_rag_client.py     # Asynchronous W3C SSE client for Project A
│       └── factuality_eval.py       # Citation metrics, DeBERTa NLI & Abstention evaluators
└── tests/
    ├── test_kv_cache_equivalence.py # Numerical parity (< 1e-5) & causal leakage tests
    ├── test_nli_discrimination.py   # Contrastive NLI discrimination across 10 pairs
    ├── test_factuality_eval.py      # Unit tests for citation matching and abstention
    └── test_qlora_dry_run.py        # CPU dry-run initialization & JSON parser tests
```

---

## 3. Core Architecture: Decoder-Only Transformer from Scratch

The foundational model in `src/nanollm/model.py` and `src/nanollm/attention_kv.py` implements a modern decoder-only architecture matching state-of-the-art open-weights foundations (e.g., Llama-3, Qwen-2.5).

### 3.1 Rotary Positional Embeddings (RoPE)
Instead of adding absolute positional embeddings to token representations, RoPE incorporates relative position information by rotating query and key vectors in complex 2D planes.

Given a hidden dimension $D$ (where head dimension $d = D / H$) and token index $m \in [0, L-1]$, rotary frequencies are defined as:
$$\theta_i = 10000^{-2(i-1)/d}, \quad i \in \left[1, \frac{d}{2}\right]$$
For a vector $\mathbf{x} = (x_1, x_2, \dots, x_d)^T$, elements are paired into 2D chunks $(x_{2i-1}, x_{2i})$ and rotated by angle $m \theta_i$:
$$\begin{pmatrix} x'_{2i-1} \\ x'_{2i} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_{2i-1} \\ x_{2i} \end{pmatrix}$$

Implementation in `src/nanollm/attention_kv.py`:
```python
class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) applied to Query and Key projections."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        dim_indices = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (theta ** (dim_indices / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # [seq_len, head_dim // 2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [seq_len, head_dim]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[2]
        cos = self.cos_cached[start_pos : start_pos + seq_len, :].unsqueeze(0).unsqueeze(1)
        sin = self.sin_cached[start_pos : start_pos + seq_len, :].unsqueeze(0).unsqueeze(1)
        return self._apply_rope(q, cos, sin), self._apply_rope(k, cos, sin)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return (x * cos) + (self._rotate_half(x) * sin)
```

### 3.2 Pre-Norm RMSNorm & SwiGLU Feed-Forward Network
To accelerate multi-core CPU inference and stabilize deep residual training:
1. **RMSNorm:** Replaces standard LayerNorm by omitting mean-centering, calculating only the root-mean-square variance:
   $$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^d x_i^2 + \epsilon}} \odot \mathbf{g}$$
2. **SwiGLU MLP:** Replaces standard ReLU/GELU with a gated bilinear activation:
   $$\text{SwiGLU}(\mathbf{x}) = \left( \text{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}}) \odot (\mathbf{x}\mathbf{W}_{\text{up}}) \right) \mathbf{W}_{\text{down}}$$
   Where $d_{ff} = \lfloor \frac{8}{3} d_{model} \rfloor$ rounded up to the nearest multiple of 64 or 256.

```python
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight

class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

### 3.3 Modular Causal Self-Attention with Incremental Key-Value Cache
In autoregressive generation, generating token $t+1$ only requires computing the query $\mathbf{q}_{t+1}$. The keys and values for positions $0 \dots t$ are identical to those computed on prior steps.
The `CausalSelfAttentionWithKVCache` class accepts an optional tuple of cached tensors `past_kv = (k_past, v_past)` with shape $[B, H, T_{past}, d_h]$. When provided:
- Queries are projected for only the new token ($T_{new} = 1$).
- Keys and values are concatenated along the sequence dimension:
  $$\mathbf{K}_{full} = [\mathbf{K}_{past} \,;\, \mathbf{K}_{new}], \quad \mathbf{V}_{full} = [\mathbf{V}_{past} \,;\, \mathbf{V}_{new}]$$
- Attention logits are calculated between $\mathbf{q}_{new}$ and $\mathbf{K}_{full}$, reducing per-token step complexity from $\mathcal{O}(T^2)$ to $\mathcal{O}(T)$.

```python
class CausalSelfAttentionWithKVCache(nn.Module):
    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape
        start_pos = past_kv[0].shape[2] if past_kv is not None else 0

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = self.rope(q, k, start_pos=start_pos)

        if past_kv is not None:
            k_past, v_past = past_kv
            k = torch.cat([k_past, k], dim=2)
            v = torch.cat([v_past, v], dim=2)
        present_kv = (k, v)

        total_k_len = k.shape[2]
        att = (q @ k.transpose(-2, -1)) * self.scale
        if T > 1:
            # Prefill causal mask
            mask = self.causal_mask[:T, :total_k_len]
            att = att.masked_fill(~mask, float("-inf"))

        att = F.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out), present_kv
```

### 3.4 NanoDecoderLM & Autoregressive Decoding Loop
The top-level model stacks $N$ `DecoderBlock` layers with pre-normalization and residual connections. The `generate()` method supports both cached and uncached modes for rigorous benchmarking:

```python
@torch.inference_mode()
def generate(
    self,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    use_kv_cache: bool = True,
) -> torch.Tensor:
    generated = prompt_ids.clone()
    past_kv_list = None

    if use_kv_cache:
        # Step 1: Prefill phase on prompt
        logits, _, past_kv_list = self(prompt_ids, past_kv_list=None)
        next_token = torch.argmax(logits[:, -1:, :], dim=-1)
        generated = torch.cat([generated, next_token], dim=-1)

        # Step 2: Incremental single-token decoding
        for _ in range(max_new_tokens - 1):
            logits, _, past_kv_list = self(next_token, past_kv_list=past_kv_list)
            next_token = torch.argmax(logits[:, -1:, :], dim=-1)
            generated = torch.cat([generated, next_token], dim=-1)
    else:
        # Uncached recomputation over full sequence at every step
        for _ in range(max_new_tokens):
            logits, _, _ = self(generated, past_kv_list=None)
            next_token = torch.argmax(logits[:, -1:, :], dim=-1)
            generated = torch.cat([generated, next_token], dim=-1)

    return generated
```

---

## 4. Parameter-Efficient Fine-Tuning: 4-Bit NormalFloat QLoRA Pipeline

To achieve grounded cited question-answering on low-resource hardware, `src/nanollm/qlora_finetune.py` implements a 4-bit Quantized Low-Rank Adaptation (QLoRA) pipeline.

### 4.1 Quantization & PEFT Target Configuration
- **Base Architecture:** `Qwen/Qwen2.5-0.5B-Instruct` (or `Qwen2.5-1.5B`).
- **4-bit NormalFloat (NF4):** Quantizes base linear weights into an information-theoretically optimal NormalFloat distribution with block size 64.
- **Double Quantization (DQ):** Quantizes the quantization constants themselves, saving an additional 0.37 bits per parameter.
- **LoRA Hyperparameters:**
  - Rank: $r = 16$
  - Scaling factor: $\alpha = 32$ ($\text{scaling} = \alpha / r = 2.0$)
  - Dropout: $0.05$
  - Target Projections: All linear modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
  - Trainable parameters: Under $1.5\%$ of total model weights.

### 4.2 The Structured Output & Citation JSON Schema Contract
The fine-tuned model is trained to output strictly structured JSON, binding every factual assertion to an explicit citation identifier:
```json
{
  "answer": "Qdrant executes hybrid reciprocal rank fusion over dense BGE and sparse BM25 vectors [Doc 1].",
  "citations": ["[Doc 1]"]
}
```
If the retrieved context is insufficient or contradictory, the model is trained to emit the canonical abstention token:
```json
{
  "answer": "ABSTAIN_INSUFFICIENT_CONTEXT: The provided passages do not specify the PCIe Gen5 bandwidth.",
  "citations": []
}
```

### 4.3 Dual-Mode Execution: Production Training vs. Local Dry-Run
Because CI environments and developer workstations often lack NVIDIA GPUs and `bitsandbytes` CUDA kernels, the pipeline features an automated dry-run fallback:
```python
if cfg.dry_run or not torch.cuda.is_available():
    logger.warning("CUDA/bitsandbytes unavailable. Executing CPU dry-run adapter initialization.")
    # Initializes lightweight linear adapter metadata without GPU VRAM allocation
```

---

## 5. The Integration Layer: Asynchronous W3C SSE Client

`src/nanollm/tensor_rag_client.py` couples Project C to Project A (`tensor-rag-engine`).

### 5.1 W3C Event Stream Protocol & `parse_sse_lines`
Project A's `POST /v1/query/stream` endpoint transmits responses using standard Server-Sent Events (SSE). The stream adheres to a strict three-phase lifecycle:
1. `event: citations` — Emitted immediately after Stage 2 Cross-Encoder reranking. Contains the serialized list of retrieved passages (`citation_id`, `doc_id`, `title`, `excerpt`) and Stage 1+2 retrieval TTFT.
2. `event: token` — Emitted incrementally as answer tokens are generated by the LLM.
3. `event: done` — Emitted at stream completion. Contains final verification metadata (`abstained`, `cited_doc_ids`, total latency).

```python
def parse_sse_lines(lines: list[str], query: str) -> TensorRAGStreamResult:
    current_event = ""
    retrieved_passages: list[RetrievedPassage] = []
    tokens: list[str] = []
    done_payload: dict[str, Any] = {}
    ttft_ms = 0.0

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_str = line.split(":", 1)[1].strip()
            payload = json.loads(data_str)
            if current_event == "citations":
                ttft_ms = float(payload.get("retrieval_ttft_ms", 0.0))
                for c in payload.get("citations", []):
                    retrieved_passages.append(RetrievedPassage.model_validate(c))
            elif current_event == "token":
                tokens.append(str(payload.get("token", "")))
            elif current_event == "done":
                done_payload = payload

    answer = str(done_payload.get("answer") or "".join(tokens)).strip()
    abstained = bool(done_payload.get("abstained", False))
    cited_doc_ids = list(done_payload.get("cited_doc_ids", []))
    ...
```

### 5.2 `TensorRAGClient`: Live HTTPX Streaming vs. Deterministic Fixtures
The client operates in two distinct modes:
- **`live` Mode:** Connects via asynchronous HTTPX (`POST http://localhost:8000/v1/query/stream`), streams chunks, and validates the response in real time against a running TensorRAG microservice.
- **`mock` Mode:** Loads pre-recorded, static JSON fixtures from `benchmarks/factuality_test_set_50.json`. This allows the entire evaluation harness to execute in headless CI pipelines without spinning up Docker, Qdrant, or FastEmbed.

---

## 6. The Three-Dimensional Orthogonal Factuality Evaluation Framework

Implemented in `src/nanollm/factuality_eval.py`, the evaluation framework eliminates subjective LLM-as-a-judge scoring by measuring factuality across three orthogonal, deterministic dimensions:

```
                                  Factuality Assessment
                                            │
        ┌───────────────────────────────────┼───────────────────────────────────┐
        ▼                                   ▼                                   ▼
[Dimension 1: Citations]          [Dimension 2: Groundedness]         [Dimension 3: Abstention]
- Exact Document ID check         - Sentence-Level NLI               - Context Oracle check
- Textual Span Substring match    - DeBERTa-v3-small (CPU)           - Binary Accuracy
- Precision, Recall, F1           - tau = 0.5 Entailment             - Refusal Validation
```

### 6.1 Dimension 1: Deterministic Citation Verification (ID & Span Matching)
Evaluates whether citations emitted by the model point to valid retrieved context documents.
1. **Zero-Tolerance ID Validation:** If a generated answer references citation `[Doc i]` (or `doc_id`), and that ID does not exist in the retrieved passages, it is flagged as an invalid hallucinated citation.
2. **Exact Textual Span Verification:** If the citation includes a quoted textual snippet $\mathcal{S}$, it must exist as an exact normalized substring within the cited document excerpt $\mathcal{D}$:
   $$\mathcal{S}_{\text{norm}} \subseteq \mathcal{D}_{\text{norm}}$$
3. **Attribution Precision, Recall, and F1:**
   $$\text{Precision} = \frac{|\mathcal{C}_{\text{valid}} \cap \mathcal{C}_{\text{gold}}|}{|\mathcal{C}_{\text{emitted}}|}, \quad \text{Recall} = \frac{|\mathcal{C}_{\text{valid}} \cap \mathcal{C}_{\text{gold}}|}{|\mathcal{C}_{\text{gold}}|}$$
   $$\text{Citation F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

### 6.2 Dimension 2: Sentence-Level CPU NLI Groundedness (`DeBERTa-v3-small`)
Measures whether the claims asserted in the generated answer are logically entailed by the retrieved context.
- **Model:** `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` (86M parameters, ~170MB weights, optimized for CPU inference).
- **Dynamic Label Resolution:** Automatically maps classifier output logits to entailment and contradiction probabilities via `model.config.id2label`.
- **Classification Rule:** Given concatenated context premise $\mathcal{P}$ and answer sentence hypothesis $s_i$:
  - Entailed if $P(\text{entailment} \mid \mathcal{P}, s_i) > 0.5$
  - Contradicted if $P(\text{contradiction} \mid \mathcal{P}, s_i) > 0.5$
  - Neutral otherwise
- **Groundedness Score:**
  $$\text{Groundedness} = \frac{N_{\text{entailed}}}{N_{\text{total}}}$$
- **Offline Deterministic Fallback:** For headless CI without Hugging Face access, `_score_offline_deterministic` provides deterministic token-stem and contradiction-marker matching that accurately discriminates faithful from contradictory claims.

### 6.3 Dimension 3: Strict Contextual Abstention Accuracy
Measures whether the model correctly refuses to answer when the retrieved context does not contain sufficient factual evidence.
- An answer is classified as abstained if `abstained=True` or if it starts with `ABSTAIN_INSUFFICIENT_CONTEXT`.
- **Abstention Accuracy:**
  $$\text{Abstention Correct} = (\text{is\_abstained} == \neg \text{context\_contains\_answer})$$

### 6.4 Pydantic Telemetry Schemas & Reporting Contracts
All evaluators return strictly validated Pydantic models:
- `CitationMetrics`: `citation_precision`, `citation_recall`, `citation_f1`, `emitted_count`, `grounded_valid_count`, `invalid_hallucinated_ids`.
- `GroundednessMetrics`: `groundedness_score`, `entailed_sentences`, `contradicted_sentences`, `neutral_sentences`, `total_sentences`.
- `SingleExampleFactualityReport`: Full per-query telemetry.
- `AggregatedFactualityReport`: Macro-averaged metrics across all queries and stratified by category.

---

## 7. The 50-Query Stratified Factuality Benchmark Suite

Located at `benchmarks/factuality_test_set_50.json` and generated via `scripts/generate_factuality_test_set.py`.

### 7.1 Category Stratification: 20 Answerable / 15 Empty / 15 Distractor
The benchmark dataset is stratified across three mutually exclusive query types:
1. **`answerable` (20 queries):** Standard technical questions where ground-truth factual answers and exact citations exist within the retrieved passages.
2. **`unanswerable_empty_context` (15 queries):** Questions where the retrieved context is completely devoid of relevant information (e.g., asking about GPU PCIe bandwidth when retrieved docs discuss FastAPI thread pools). The model must explicitly abstain.
3. **`tricky_plausible_distractor` (15 queries):** Adversarial questions where the retrieved context discusses related technical concepts (e.g., ONNX optimization levels) but omits the specific detail requested. Designed to test resistance to hallucination.

### 7.2 Benchmark Generation Pipeline & Gold Annotation Rules
Every sample in the test set specifies:
- `query_id`: Unique identifier (e.g., `Q01` to `Q50`).
- `category`: `answerable`, `unanswerable_empty_context`, or `tricky_plausible_distractor`.
- `question`: Technical question text.
- `context_contains_answer`: Boolean oracle flag.
- `gold_citations`: List of valid document IDs containing evidence.
- `retrieved_passages`: List of `RetrievedPassage` objects assigned `[Doc 1]`, `[Doc 2]`, etc.
- `base_system_fixture`: Pre-recorded baseline response for deterministic mock mode.

---

## 8. Comparative Evaluation Harness: Base Zero-Shot vs. QLoRA Fine-Tuned

The harness in `scripts/evaluate_factuality.py` runs an automated comparison between the baseline system and the fine-tuned adapter.

### 8.1 Harness Workflow & Data Flow
1. Load the 50-query test set.
2. Initialize `TensorRAGClient` (`mock` or `live`).
3. Load `QLoRAAdapter` (or initialize CPU dry-run adapter).
4. For each query:
   - Query Base system -> Evaluate Citations, NLI Groundedness, Abstention.
   - Query QLoRA adapter on identical passages -> Evaluate Citations, NLI Groundedness, Abstention.
5. Aggregate global and per-category metrics.
6. Generate Markdown report and JSON telemetry in `benchmarks/results/`.

### 8.2 Empirical Results & Metric Trade-Off Analysis
Telemetry recorded from benchmark execution (`benchmarks/results/factuality_eval_latest.md`):

| Metric | TensorRAG Base | QLoRA Adapted | Delta (QLoRA - Base) |
| :--- | :---: | :---: | :---: |
| **Citation Precision** | 0.7400 | 0.2600 | -0.4800 |
| **Citation Recall** | 0.7800 | 0.2600 | -0.5200 |
| **Citation F1** | 0.7533 | 0.2600 | -0.4933 |
| **NLI Groundedness (Global)** | 0.7400 | 0.1150 | -0.6250 |
| **NLI Groundedness (Answered)** | 0.5806 | 0.1150 | -0.4656 |
| **Contradicted Sentences (Total)** | 15 | 144 | +129 |
| **Abstention Accuracy** | 0.7800 | 0.4000 | -0.3800 |

*Diagnostic Analysis:* The Base system (TensorRAG-Engine with Google Gemini / local LLM) demonstrates strong grounding on answerable queries but exhibits vulnerabilities on adversarial distractors (`invalid_citations=['doc_hallucinated_999']`). The un-converged dry-run QLoRA adapter highlights the critical necessity of full GPU fine-tuning (via Google Colab T4) before production deployment.

---

## 9. Key-Value Cache Scalability & Computational Complexity Benchmark

Implemented in `scripts/benchmark_kv_cache.py`.

### 9.1 Analytical FLOPs Formulation & Memory Footprint Equations
For hidden dimension $d$, intermediate dimension $d_{ff}$, number of layers $N_L$, vocabulary $V$, prompt length $L_{prompt}$, and generated tokens $L_{gen}$:
- **Projection FLOPs per token:**
  $$\text{FLOPs}_{\text{proj}} = N_L \cdot (8 d^2 + 6 d \cdot d_{ff}) + 2 d \cdot V$$
- **Self-Attention FLOPs at step $t$:**
  - *Without Cache:* $\text{FLOPs}_{\text{attn}}(t) = N_L \cdot 4 \cdot t^2 \cdot d$
  - *With KV-Cache:* $\text{FLOPs}_{\text{attn}}(t) = N_L \cdot 4 \cdot t \cdot d$
- **Exact KV-Cache Memory Footprint (FP32):**
  $$\text{Bytes}_{\text{KV}} = 2 \times N_L \times B \times L \times d \times 4 \text{ bytes}$$

### 9.2 Latency Scaling Across Sequence Lengths $L \in [64, 1024]$
Empirical benchmark results executed on multi-core CPU (`benchmarks/results/kv_cache_bench_latest.md`):

| Total Length $L$ | No-Cache Latency | With KV-Cache | Latency Speedup | Peak Memory (KV) | FLOPs Reduction |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **64** | 374.3 ms | **279.8 ms** | **1.34x** | 529.2 KB | 30.26x |
| **128** | 917.2 ms | **532.6 ms** | **1.72x** | 1041.2 KB | 63.76x |
| **256** | 3,266.8 ms | **990.0 ms** | **3.30x** | 2,065.2 KB | 130.30x |
| **512** | 12,676.9 ms | **2,599.6 ms** | **4.88x** | 4,113.3 KB | 266.22x |
| **1024** | 88,690.7 ms | **6,738.0 ms** | **13.16x** | 8,209.3 KB | 549.21x |

```text
Generation Latency Scaling (ms) : [###] No-Cache vs [===] With KV-Cache
-----------------------------------------------------------------------
L=  64 | No-Cache : #                                           374.3 ms
       | KV-Cache : =                                           279.8 ms (1.34x)
L= 128 | No-Cache : #                                           917.2 ms
       | KV-Cache : =                                           532.6 ms (1.72x)
L= 256 | No-Cache : #                                          3266.8 ms
       | KV-Cache : =                                           990.0 ms (3.30x)
L= 512 | No-Cache : ######                                    12676.9 ms
       | KV-Cache : =                                          2599.6 ms (4.88x)
L=1024 | No-Cache : ########################################  88690.7 ms
       | KV-Cache : ===                                        6738.0 ms (13.16x)
```

---

## 10. Testing Strategy, Quality Gates & CI/CD Pipeline

### 10.1 Numerical Parity & Causal Masking Invariance Tests
In `tests/test_kv_cache_equivalence.py`:
1. **Numerical Parity Criterion:** Guarantees that token-by-token cached generation produces logits identical to a single-pass full sequence computation within numerical precision:
   $$\max_{b, t, v} |\text{logits}_{\text{no\_cache}} - \text{logits}_{\text{kv\_cache}}| < 10^{-5}$$
2. **Causal Leakage Test:** Modifies future tokens $t \ge 6$ and verifies that logits at past positions $t < 6$ remain invariant ($|\Delta \text{logits}| < 10^{-6}$).
3. **Single-Batch Overfitting:** Verifies that the model converges to training loss $< 0.1$ in under 30 seconds on CPU.

### 10.2 NLI Contrastive Discrimination Tests (10 Controlled Pairs)
In `tests/test_nli_discrimination.py`:
Verifies that `NLIGroundednessEvaluator` strictly discriminates faithful claims from contradictory claims across 10 controlled technical pairs:
$$\forall i \in [1, 10]: \quad \text{Score}_{\text{contradictory}}^{(i)} < \text{Score}_{\text{faithful}}^{(i)}$$
$$\text{Mean}(\text{Score}_{\text{faithful}}) \ge 0.80, \quad \text{Mean}(\text{Score}_{\text{contradictory}}) \le 0.20$$

### 10.3 GitHub Actions Workflow & Headless Dependency Resolution
The CI workflow (`.github/workflows/ci.yml`) executes on every push and pull request:
```yaml
name: NanoLLM-Eval-Lab CI

on:
  push:
    branches: ["main", "feat/**"]
  pull_request:
    branches: ["main"]

jobs:
  lint-and-tests:
    runs-on: ubuntu-latest
    timeout-minutes: 5

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: "pip"

      - name: Install CPU dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -e ".[dev]"

      - name: Lint and Type Check (Ruff + Mypy)
        run: |
          ruff check src/ scripts/ tests/
          mypy src/

      - name: Run Fast Unit & NLI Discrimination Tests (No Qdrant, No GPU)
        run: |
          pytest -m "not slow and not gpu" -v
```

*Headless Dependency Fix:* To prevent tokenizer failures on headless runners, `sentencepiece>=0.2.0` and `protobuf>=4.25.0` are explicitly declared in `pyproject.toml` dependencies, enabling `DeBERTa-v3` tokenization without runtime errors.

---

## 11. Architecture Decision Records (ADRs)

| ADR | Title | Key Architectural Rationale |
| :--- | :--- | :--- |
| **ADR-001** | Rotary Positional Embeddings (RoPE) | Relative token distances incorporated into attention dot-products; eliminates absolute position vector decay during sequence extrapolation. |
| **ADR-002** | Pre-Norm RMSNorm | Omits mean-centering from normalization; reduces CPU reduction passes while preserving scale invariance. |
| **ADR-003** | SwiGLU Gated Feed-Forward Networks | Multiplicative gating with intermediate dimension $\frac{8}{3} d_{model}$ delivers superior language modeling perplexity at equivalent FLOP budgets. |
| **ADR-004** | Modular Key-Value Cache Interface | Standardizes layer-wise cached states; reduces autoregressive per-token step complexity from $\mathcal{O}(T^2)$ to $\mathcal{O}(T)$ with verified numerical parity $< 10^{-5}$. |
| **ADR-005** | Base Model Selection: Qwen2.5 | Adopts lightweight open-weight foundations with native structured JSON instruction adherence. |
| **ADR-006** | 4-bit NormalFloat (NF4) QLoRA | Restricts fine-tuning memory footprint to $< 3.5$ GB VRAM; trains $< 1.5\%$ of parameters across all linear projection layers. |
| **ADR-007** | Zero-Tolerance Citation Verification | Flags any emitted citation not in retrieved passages as hallucinated; verifies exact textual span substring matches. |
| **ADR-008** | CPU DeBERTa-v3-small for NLI | Employs 86M parameter cross-encoder on CPU; evaluates 50 queries in $< 2$ minutes without requiring GPU clusters. |
| **ADR-009** | Stratified 50-Query Benchmark Oracle | Balances 20 answerable, 15 empty context, and 15 distractor queries for reproducible factuality regression testing. |
| **ADR-011.a–d** | Cross-Project Synergy Boundary (A ↔ C) | Consumes Project A's W3C SSE endpoint without modifying Project A; isolates evaluation logic; supports dual live/mock operation. |

---

## 12. Operational Runbook & Reproduction Guide

### 12.1 Environment Setup (Local CPU)
```bash
# 1. Clone repository
git clone https://github.com/MarOuan20004/nanollm-eval-lab.git
cd nanollm-eval-lab

# 2. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install CPU dependencies and development tooling
pip install --upgrade pip
pip install -e ".[dev]"
```

### 12.2 Code Quality & Static Analysis
```bash
# Run Ruff linter
ruff check src/ scripts/ tests/

# Check formatting
ruff format --check src/ scripts/ tests/

# Run Mypy static type verification
mypy src/
```

### 12.3 Automated Test Execution
```bash
# Fast unit tests (skipping slow CPU training and GPU tests)
pytest -m "not slow and not gpu" -v

# Full test suite including single-batch overfitting
pytest -v
```

### 12.4 Running the Benchmarks
```bash
# 1. Run KV-Cache latency, memory and FLOPs scaling benchmark
python3 scripts/benchmark_kv_cache.py --lengths 64 128 256 512 1024

# 2. Run factuality evaluation harness in mock mode (headless/CI)
python3 scripts/evaluate_factuality.py --client-mode mock

# 3. Run factuality evaluation harness against a live TensorRAG-Engine instance
python3 scripts/evaluate_factuality.py --client-mode live --tensor-rag-url http://localhost:8000
```
