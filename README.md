# NanoLLM-Eval-Lab

[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace PEFT](https://img.shields.io/badge/PEFT-QLoRA%204--bit-FFD21E.svg)](https://huggingface.co/docs/peft/)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: Mypy](https://img.shields.io/badge/Type%20Checked-Mypy%20Strict-blue.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **PyTorch Decoder-Only Transformer from Scratch, Incremental Key-Value Caching, 4-bit NF4 QLoRA Fine-Tuning, and Automated Factuality Evaluation Suite.**

**Author:** [Marwane Hajjy](https://github.com/MarOuan20004) (Grenoble INP - Ensimag & M2 AI UGA)  
**Domain:** Generative AI Architecture, LLM Systems Optimization & Factuality Benchmarking

---

## Overview & Architecture

NanoLLM-Eval-Lab is a modular research engineering repository addressing two core pillars of generative language modeling:
1. **Low-Level Transformer Mechanics**: Implementing an autoregressive decoder-only Transformer from scratch in PyTorch with modern architectural components (Rotary Positional Embeddings, RMSNorm, SwiGLU) and verifying incremental Key-Value Caching numerical parity and computational complexity scaling.
2. **Grounded Generation & Factuality Auditing**: Adapting open-weight foundation models via parameter-efficient 4-bit NormalFloat (NF4) QLoRA for cited question answering, and auditing factual fidelity via deterministic citation verification, CPU-based Natural Language Inference (NLI) groundedness scoring, and legitimate abstention accuracy.

```
                           NANOLLM-EVAL-LAB ARCHITECTURE
                           
    +--------------------------------------------------------------------------+
    | PILLAR 1: AUTOREGRESSIVE DECODER-ONLY TRANSFORMER (PYTORCH)              |
    |                                                                          |
    |   Input IDs (B, T) ---> Embedding ---> RMSNorm ---> TransformerBlock x N |
    |                                                              |           |
    |   +----------------------------------------------------------+           |
    |   | Block Components:                                                    |
    |   |   • Rotary Positional Embedding (RoPE): R_{Theta, m}^d on Q & K      |
    |   |   • Causal Self-Attention with Modular KV-Cache:                     |
    |   |       forward(x, past_kv) -> (out, (past_k ++ k, past_v ++ v))      |
    |   |   • Gated SwiGLU Feed-Forward: (SiLU(x W_gate) * (x W_up)) W_down    |
    |   +----------------------------------------------------------+           |
    |                                                              v           |
    |   Final RMSNorm ---> LM Head (tied weights) ---> Next-Token Logits (B,T,V)|
    +--------------------------------------------------------------------------+
                                       |
                                       v
    +--------------------------------------------------------------------------+
    | PILLAR 2: 4-BIT NF4 QLORA FINE-TUNING & INFERENCE CONTRACT               |
    |                                                                          |
    |   • Base Model: Qwen/Qwen2.5-1.5B (frozen 4-bit NormalFloat weights)     |
    |   • Adapters: Low-rank adapters (r=16, alpha=32) on all linear layers    |
    |   • Output Schema: {"answer": str, "citations": list, "abstained": bool} |
    +--------------------------------------------------------------------------+
                                       |
                                       v
    +--------------------------------------------------------------------------+
    | PILLAR 3: AUTOMATED FACTUALITY EVALUATION SUITE                          |
    |                                                                          |
    |   • Exact Citation Matching: Zero tolerance on document IDs & spans      |
    |   • NLI Groundedness: DeBERTa-v3-small premise-hypothesis scoring on CPU |
    |   • Legitimate Abstention: Exact matching against unanswerable queries   |
    +--------------------------------------------------------------------------+
```

---

## Key Experimental Results

### 1. Key-Value Caching Benchmark: Complexity & Latency Reduction

Generating $T$ tokens sequentially without caching recomputes attention over the entire sequence at every step $t \in [1, T]$, incurring quadratic attention operations $\mathcal{O}(T^2)$ per step and cubic total FLOPs $\mathcal{O}(T^3)$. Caching past key and value tensors reduces per-step attention to $\mathcal{O}(T)$ and total sequence complexity to $\mathcal{O}(T^2)$.

Empirical benchmark measured on 12-core CPU hardware (`python3 scripts/benchmark_kv_cache.py`):

| Sequence Length $L$ | No-Cache Latency (ms) | With KV-Cache Latency (ms) | Speedup Factor | Peak RAM No-Cache (KB) | Peak RAM KV-Cache (KB) | Theoretical FLOPs Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **64** | 272.05 | **164.13** | **1.66x** | 16.5 | 529.3 | 30.26x |
| **128** | 721.62 | **365.46** | **1.97x** | 16.5 | 1041.2 | 63.76x |
| **256** | 2018.53 | **488.75** | **4.13x** | 16.4 | 2065.2 | 130.30x |
| **512** | 10938.57 | **2048.59** | **5.34x** | 16.5 | 4113.3 | 266.22x |
| **1024** | 81498.11 | **6240.77** | **13.06x** | 16.5 | 8209.3 | 549.21x |

```text
Generation Latency Scaling (ms) : [###] No-Cache vs [===] With KV-Cache
-----------------------------------------------------------------------
L=  64 | No-Cache : #                                           272.1 ms
       | KV-Cache : =                                           164.1 ms (1.66x)
L= 128 | No-Cache : #                                           721.6 ms
       | KV-Cache : =                                           365.5 ms (1.97x)
L= 256 | No-Cache : #                                          2018.5 ms
       | KV-Cache : =                                           488.8 ms (4.13x)
L= 512 | No-Cache : #####                                     10938.6 ms
       | KV-Cache : =                                          2048.6 ms (5.34x)
L=1024 | No-Cache : ########################################  81498.1 ms
       | KV-Cache : ===                                        6240.8 ms (13.06x)
```

**Numerical Parity Guarantee:** In all conditions, greedy output tokens and logits are verified identical up to machine epsilon:
$$\|\text{logits}_{\text{no\_cache}} - \text{logits}_{\text{kv\_cache}}\|_{\infty} < 10^{-5}$$

---

### 2. Factuality Evaluation Suite: Base vs. QLoRA Adapted

The factuality evaluation suite evaluates 50 stratified queries (`benchmarks/factuality_test_set_50.json`) across three distinct failure axes:

| Metric | Base Zero-Shot | QLoRA Adapted | Delta (QLoRA - Base) | Primary Objective |
| :--- | :---: | :---: | :---: | :--- |
| **Citation Precision** | 0.7400 | 0.2600 | -0.4800 | Fraction of emitted citations existing in retrieved context |
| **Citation Recall** | 0.7800 | 0.2600 | -0.5200 | Coverage of ground-truth reference documents cited |
| **Citation F1 Score** | 0.7533 | 0.2600 | -0.4933 | Harmonic mean of attribution precision and recall |
| **NLI Groundedness (Global)** | 0.7400 | 0.1150 | -0.6250 | Fraction of generated sentences entailed by context ($P > 0.5$) |
| **NLI Groundedness (Answered)** | 0.5806 | 0.1150 | -0.4656 | Groundedness score restricted to non-abstained queries |
| **Contradicted Claims (Total)** | 15 | 144 | +129 | Count of sentences explicitly contradicting context |
| **Abstention Accuracy** | 0.7800 | 0.4000 | -0.3800 | Legitimate refusal accuracy on unanswerable/distractor queries |

---

### 3. Failure Mode Analysis (Base System Vulnerabilities)

Detailed inspection of baseline generation logs exposed three canonical failure modes:

1. **Attribution Hallucination (`invalid_citations` detected)**:
   - *Example (`Q03`)*: Base model cited non-existent reference `[Doc 9]`, despite only `[Doc 1]` and `[Doc 2]` being retrieved by the ranker.
   - *Root Cause*: Pre-training exposure to academic texts with arbitrary reference numbers; without structured fine-tuning, the model treats citation markers as decorative stylistic tokens.
2. **Contextual Contradiction (`contradicted_sentences > 0`)**:
   - *Example (`Q36`)*: The model claimed sub-12 ms latency on an NVIDIA A100 GPU, whereas retrieved documentation explicitly stated CPU-only execution without CUDA acceleration.
   - *Root Cause*: Internal parametric memory dominates over short contextual evidence when queries touch high-frequency pre-training terms.
3. **Failure to Abstain on Out-of-Context Prompts (`abstention_ok = False`)**:
   - *Example (`Q21`)*: When asked for PCIe bandwidth on unrelated hardware context, the base model hallucinated numerical specifications instead of refusing.
   - *Root Cause*: Standard prompting lacks explicit probability calibration for refusal tokens (`ABSTAIN_INSUFFICIENT_CONTEXT`).

---

## Repository Structure

```
nanollm-eval-lab/
├── benchmarks/
│   ├── factuality_test_set_50.json       # 50 stratified test queries (answerable, empty, distractor)
│   └── results/                          # Versioned and latest benchmark runs (JSON + Markdown)
│       ├── factuality_eval_latest.md
│       └── kv_cache_bench_latest.md
├── docs/
│   └── decisions.md                      # Architecture Decision Records (ADR-001 through ADR-009)
├── notebooks/
│   ├── benchmark_kv_cache.ipynb          # Google Colab T4 accelerated KV-cache benchmark
│   └── qlora_finetune.ipynb              # Google Colab T4 4-bit NF4 fine-tuning notebook
├── scripts/
│   ├── benchmark_kv_cache.py             # Reproducible CLI latency & FLOPs benchmark
│   ├── evaluate_factuality.py            # Comparative evaluation harness (citations + NLI + abstention)
│   └── generate_factuality_test_set.py   # Deterministic benchmark oracle dataset generator
├── src/
│   └── nanollm/
│       ├── __init__.py                   # Public API exports
│       ├── attention_kv.py               # RoPE and Causal Self-Attention with KV-cache
│       ├── factuality_eval.py            # Sentence segmentation, exact citation verification & DeBERTa NLI
│       ├── model.py                      # RMSNorm, SwiGLU MLP, TransformerBlock & NanoDecoderLM
│       ├── qlora_finetune.py             # PEFT QLoRA 4-bit NF4 training loop and QLoRAAdapter
│       └── tensor_rag_client.py          # Asynchronous stream client for POST /v1/query/stream
├── tests/
│   ├── test_factuality_eval.py           # Unit tests for citation matching and abstention
│   ├── test_kv_cache_equivalence.py      # Numerical parity (< 1e-5) & causal masking tests
│   ├── test_nli_discrimination.py        # NLI contrastive discrimination on 10 controlled pairs
│   └── test_qlora_dry_run.py             # Fast CPU PEFT LoRA training and JSON output validation
├── pyproject.toml                        # Packaging, build system and dependency specification
└── README.md
```

---

## Quickstart & Reproduction

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/MarOuan20004/nanollm-eval-lab.git
cd nanollm-eval-lab

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies with development and testing extras
pip install -e ".[dev]"
```

### 2. Running Unit & Integration Tests

```bash
# Run complete test suite (9 test cases, including strict parity < 1e-5 and NLI discrimination)
pytest -v
```

### 3. Reproducing the KV-Cache Benchmark

```bash
# Run latency and FLOPs sweep across sequence lengths L in {64, 128, 256, 512, 1024}
python3 scripts/benchmark_kv_cache.py

# Inspect generated markdown report
cat benchmarks/results/kv_cache_bench_latest.md
```

### 4. Running the Factuality Evaluation Harness

```bash
# Run 50-query factuality evaluation with mock client fixtures (< 2 min on CPU)
python3 scripts/evaluate_factuality.py --client-mode mock

# Inspect factuality comparison report
cat benchmarks/results/factuality_eval_latest.md
```

### 5. Running Code Quality Linters

```bash
# Format and lint code with Ruff
ruff check .
ruff format --check .

# Static type checking with Mypy
mypy src/
```

---

## Architecture Decision Records (ADRs)

Detailed rationale, trade-offs, and consequences are fully documented in [`docs/decisions.md`](docs/decisions.md):
- **ADR-001:** Rotary Positional Embeddings (RoPE) vs. Absolute Sinusoidal Embeddings
- **ADR-002:** Pre-Norm Root Mean Square Layer Normalization (RMSNorm) vs. LayerNorm
- **ADR-003:** Gated SwiGLU Feed-Forward Networks vs. Standard GELU MLP
- **ADR-004:** Modular Key-Value Cache Interface for Linear Autoregressive Complexity
- **ADR-005:** Model Selection for Grounded Cited Answering (Qwen2.5-1.5B)
- **ADR-006:** 4-bit NormalFloat (NF4) QLoRA Parameter-Efficient Fine-Tuning
- **ADR-007:** Exact ID & Textual Span Matching for Citation Verification
- **ADR-008:** Sentence-Level CPU NLI Groundedness using DeBERTa-v3-small
- **ADR-009:** Deterministic 50-Query Stratified Benchmark Oracle

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
