# NanoLLM-Eval-Lab

[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PEFT LoRA / QLoRA](https://img.shields.io/badge/PEFT-LoRA%20%2F%20QLoRA-FFD21E.svg)](https://huggingface.co/docs/peft/)
[![CI](https://github.com/MarOuan20004/nanollm-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/MarOuan20004/nanollm-eval-lab/actions/workflows/ci.yml)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: Mypy](https://img.shields.io/badge/Type%20Checked-Mypy-blue.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Research & Evaluation Lab:** PyTorch Decoder-Only Transformer trained from scratch on TinyStories with KV-Cache Roofline benchmarks, architectural ablations, CPU/GPU LoRA/QLoRA fine-tuning, and live/offline RAG factuality auditing.

**Author:** [Marwane Hajjy](https://github.com/MarOuan20004) (Grenoble INP - Ensimag & M2 AI UGA)  
**Scope:** Compact research & evaluation laboratory (`src/nanollm/` contains 5 core modules). Designed for reproducible CPU experimentation and optional CUDA QLoRA runs via `.[gpu]`.

---

## Architecture Overview

1. **Decoder-Only Transformer (`src/nanollm/model.py`, `src/nanollm/attention_kv.py`)**:
   - Configurable positional encodings (`rope`, `sinusoidal`, `none`), normalization (`rmsnorm`, `layernorm`), and feed-forward blocks (`swiglu`, `gelu`).
   - Incremental `forward(x, past_kv) -> (out, new_past_kv)` KV-cache verified against full-sequence passes (`||logits_no_cache - logits_kv_cache||_inf < 1e-5`) plus `temperature` / `top_k` sampling.
   - Trained from scratch on TinyStories (`scripts/train_nano.py`) with a ByteLevel BPE tokenizer and interactive CLI generation (`scripts/generate.py`).
2. **PEFT LoRA / 4-bit NF4 QLoRA Pipeline (`src/nanollm/qlora_finetune.py`)**:
   - Supervised training with prompt-token `-100` loss masking (`build_supervised_batch`) and gradient accumulation targeting `{answer, citations, abstained}` JSON output.
   - **CPU mode (`pip install -e ".[dev]"`)**: FP32 LoRA (`EleutherAI/pythia-70m`).
   - **CUDA GPU mode (`pip install -e ".[dev,gpu]"`)**: 4-bit NormalFloat (`bitsandbytes` NF4 + double quantization) on `Qwen/Qwen2.5-1.5B`.
3. **Factuality Evaluation & Live TensorRAG SSE Client (`src/nanollm/factuality_eval.py`, `src/nanollm/tensor_rag_client.py`)**:
   - **Citation Precision / Recall / F1 + Grounded Citation Rate**: Zero-tolerance verification of document IDs and normalized verbatim spans.
   - **CPU NLI Groundedness**: Sentence-level entailment via `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` ($P(\text{entailment}) > 0.5$) resolved from local cache snapshot when offline.
   - **Abstention Accuracy**: Binary evaluation against context-contains-answer ground truth across three distinct suites (live TensorRAG SSE, synthetic regression mock, and domain-independent external held-out mock).

---

## Experimental Results

All numbers below are copied directly from [`benchmarks/results/`](benchmarks/results/) JSON reports generated on a 12-core x86_64 CPU (`PyTorch 2.15.0+cu132`, CUDA disabled).

### 1. Key-Value Caching Benchmark & Roofline Analysis

Measured via `python3 scripts/benchmark_kv_cache.py --lengths 64 128 256 512 1024` ([`benchmarks/results/kv_cache_bench_latest.json`](benchmarks/results/kv_cache_bench_latest.json)):

| Length $L$ | No-Cache (ms) | KV-Cache (ms) | Speedup | KV-Cache Footprint (KB) | FLOPs No-Cache (M) | FLOPs KV-Cache (M) | FLOPs Ratio | No-Cache (GFLOP/s) | KV-Cache (GFLOP/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **64** | 117.78 | **56.34** | **2.09x** | 512.0 | 14509.70 | 479.43 | 30.26x | 123.19 | 8.51 |
| **128** | 439.19 | **124.34** | **3.53x** | 1024.0 | 62653.37 | 982.61 | 63.76x | 142.66 | 7.90 |
| **256** | 1786.95 | **588.87** | **3.03x** | 2048.0 | 265727.67 | 2039.32 | 130.30x | 148.70 | 3.46 |
| **512** | 9709.20 | **699.50** | **13.88x** | 4096.0 | 1159153.75 | 4354.05 | 266.22x | 119.39 | 6.22 |
| **1024** | 66226.55 | **3360.72** | **19.71x** | 8192.0 | 5376152.08 | 9788.82 | 549.21x | 81.18 | 2.91 |

**Why FLOPs reduction (549.21x) exceeds wall-clock speedup (19.71x):**
- Without caching, full-sequence passes run compute-bound dense matrix-matrix multiplies (`SGEMM`) at **81.18–148.70 GFLOP/s**.
- With KV-caching, incremental `seq_len = 1` decoding executes memory-bandwidth-bound matrix-vector products (`GEMV`) at **2.91–8.51 GFLOP/s**, alongside per-step Python/ATen dispatch and `torch.cat` reallocation overhead.
- Eliminating redundant quadratic recomputation still yields a **19.71x** wall-clock speedup at `L=1024` while maintaining exact logit parity ($\|\text{logits}_{\text{no\_cache}} - \text{logits}_{\text{kv\_cache}}\|_{\infty} < 10^{-5}$).

---

### 2. Trained `NanoDecoderLM` on TinyStories & Text Generation

Trained from scratch on 4,000 TinyStories validation stories (`1,041,028` train tokens, `99,313` strictly held-out val tokens, ByteLevel BPE `vocab_size=1024`, `n_layers=4`, `d_model=192`, `n_heads=6`, `1,967,808` parameters) via `python3 scripts/train_nano.py --steps 600` ([`benchmarks/results/nano_training_latest.json`](benchmarks/results/nano_training_latest.json)):

- **Training time:** `193.17 s` on 12-core CPU (`6311.5 tok/s`)
- **Held-out validation loss:** `6.9743 -> 2.8723` (final train loss `3.0211`)
- **Held-out validation perplexity:** **`1068.81 -> 17.68`**

| Step | Train Loss | Val Loss | Val Perplexity |
| :---: | :---: | :---: | :---: |
| 0 | — | 6.9743 | 1068.81 |
| 100 | 4.7001 | 4.3613 | 78.36 |
| 200 | 3.6791 | 3.5756 | 35.71 |
| 300 | 3.3650 | 3.2631 | 26.13 |
| 400 | 3.1717 | 3.0491 | 21.10 |
| 500 | 2.9732 | 2.9350 | 18.82 |
| 600 | 3.0211 | 2.8723 | 17.68 |

[![NanoDecoderLM Loss and Perplexity Curve](assets/nano_training_curve.svg)](benchmarks/results/nano_training_latest.md)

#### Interactive Playground & Verbatim CLI Generation Demo

Launch the interactive Anthropic-inspired web playground (`http://localhost:8050`) with live KV-Cache vs. No-Cache racing, BPE token inspection, and interactive training charts:

```bash
make demo
```

![NanoDecoderLM Interactive Playground](assets/nano_playground_demo.png)

**Exact CLI reproduction (`make generate`)** on the saved checkpoint (`artifacts/nano_tinystories/checkpoint.pt` — `7.6 MB`, gitignored to keep the repo lightweight; regenerates in ~3 min via `make train`):

![NanoDecoderLM CLI Generation Demo](assets/nano_generate_demo.svg)

```text
$ make generate
.venv/bin/python3 scripts/generate.py --prompt "Once upon a time, a little" --max-new-tokens 80
Prompt   : Once upon a time, a little
Generated: Once upon a time, a little rabbit came to a big tree. She was very excited. Her mom was very excited and decided to play with her mom.

Lily was scared and said, "The little girl was a big tree so marry. This is sad that it was too fast. Itâ€™s have to be a great jog. In the fillow press, but
Stats    : 80 new tokens in 450.4 ms (177.6 tok/s, kv_cache=True)

$ make generate PROMPT="One day, Lily found a"
.venv/bin/python3 scripts/generate.py --prompt "One day, Lily found a" --max-new-tokens 80
Prompt   : One day, Lily found a
Generated: One day, Lily found a big house with a big, but the light was very tight. She was very excited that she was like a little tree with her friends. She couldn't play with her own toy.

The little girl was a very happy boy for him. She saw a big, little bird, in a big silly, and the little girl said, "Hi, mom. But I
Stats    : 80 new tokens in 210.0 ms (381.0 tok/s, kv_cache=True)
```

---

### 3. Architectural Ablation Study (TinyStories, 250 Steps)

Controlled parameter-matched comparison (`seed=42`, `d_model=192`, `n_heads=6`, `n_layers=4`, `seq_len=128`, `batch_size=16`) via `python3 scripts/run_ablation.py --steps 250` ([`benchmarks/results/ablation_latest.json`](benchmarks/results/ablation_latest.json)):

| Variant | Params | Train Loss | Val Loss | Val Perplexity | Delta PPL vs Baseline | ms / step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RoPE + RMSNorm + SwiGLU (Baseline)** | 1,967,808 | 3.7738 | 3.6913 | **40.10** | 0.00 (ref) | 378.7 |
| **Sinusoidal + RMSNorm + SwiGLU (ADR-001)** | 1,967,808 | 4.1491 | 4.0612 | **58.05** | +17.95 | 408.7 |
| **No-PE + RMSNorm + SwiGLU (ADR-001)** | 1,967,808 | 3.9368 | 3.8838 | **48.61** | +8.51 | 397.5 |
| **RoPE + LayerNorm + SwiGLU (ADR-002)** | 1,969,536 | 3.7693 | 3.6860 | **39.88** | -0.21 | 303.5 |
| **RoPE + RMSNorm + GELU (ADR-003)** | 1,967,808 | 3.7621 | 3.6740 | **39.41** | -0.68 | 320.5 |

**Honest takeaway:**
- **ADR-001 (RoPE) is strongly confirmed:** RoPE outperforms No-PE by **-8.51 PPL** and Vaswani additive Sinusoidal PE by **-17.95 PPL** at 250 steps.
- **ADR-002 & ADR-003 at 2M scale:** `LayerNorm` (`39.88` PPL) and parameter-matched `GELU` (`39.41` PPL) match or slightly edge out custom Python `RMSNorm + SwiGLU` (`40.10` PPL) at this tiny parameter/step budget and run faster per step on eager CPU due to PyTorch's fused C++ `nn.LayerNorm` and `F.gelu` kernels.

---

### 4. Factuality Evaluation (Live TensorRAG, Mock Regression, External Held-Out & Colab T4 QLoRA)

All three local CPU suites ran with neural DeBERTa NLI active (`MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c`, `nli_neural_active: true`). The Colab T4 GPU QLoRA evaluation below ran with `nli_neural_active: false` (`lexical_fallback`) due to Colab's preinstalled `protobuf` breaking SentencePiece tokenization (now mitigated in `pyproject.toml` via `protobuf>=4.25.0,<7.0.0`).

#### A. Live TensorRAG-Engine SSE Audit (25 Queries)
Executed live via `bash scripts/run_live_eval.sh` against `POST /v1/query/stream` (`TensorRAG-Engine` in `deterministic_extractive` mode backed by ephemeral in-memory Qdrant + `corpus.jsonl`, `15` corpus queries + `10` out-of-domain abstention queries, [`benchmarks/results/factuality_live_latest.json`](benchmarks/results/factuality_live_latest.json)):

- **Live Retrieval TTFT:** P50 **`1048.31 ms`** | P95 **`1107.10 ms`** (elapsed `78.46 s`)
- **Citation Precision / Recall / F1 (Corpus Gold):** `0.8800` / `0.7333` / **`0.7853`**
- **Grounded Citation Rate (ID + Span Valid):** **`1.0000`**
- **NLI Groundedness (Global / Answered):** `0.6697` / `0.4495` (`57` contradicted sentences)
- **Abstention Accuracy:** **`1.0000`** (`15/15` answered + `10/10` OOD refused)

*Observed limitation:* Even though `Grounded Citation Rate` is `1.0000`, `NLI Groundedness (Answered)` reads `0.4495` because concatenating 3 multi-sentence retrieved passages exceeds DeBERTa's `512`-token premise window and truncates sentences from lower-ranked citations.

#### B. Synthetic Project Regression (50 Queries, Mock) & External Held-Out (25 Queries, Mock)
Note: Both suites below run `TensorRAGClient` in `mode="mock"` (deterministic baseline fixtures, no live Qdrant) to isolate the evaluation harness and benchmark the **80-step CPU FP32 LoRA adapter** (`EleutherAI/pythia-70m`, `294,912 / 70,721,536` = `0.417%` trainable params, loss `4.11693 -> 0.73332` in `21.85 s`, [`benchmarks/results/lora_training_latest.json`](benchmarks/results/lora_training_latest.json)):

| Suite (Mode) | Variant | Citation P | Citation R | Citation F1 | Grounded Cit Rate | NLI Groundedness (Global / Answered) | Contradicted | Abstention Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **50-Query Regression (`mock`)** | Mock Baseline | 0.7400 | 0.7800 | 0.7533 | 0.9600 | 0.7400 / 0.5806 | 15 | 0.7800 |
| [`factuality_eval_latest.json`](benchmarks/results/factuality_eval_latest.json) | CPU LoRA (Pythia-70M) | 0.4400 | 0.4600 | 0.4467 | 0.8000 | 0.6800 / 0.3043 | 17 | 0.6600 |
| **25-Query External (`mock`)** | Oracle Mock Baseline | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 / 1.0000 | 0 | 1.0000 |
| [`factuality_external_latest.json`](benchmarks/results/factuality_external_latest.json) | CPU LoRA (Pythia-70M) | 0.6400 | 0.6400 | 0.6400 | 0.6800 | 0.7200 / 0.4615 | 7 | 0.4800 |

#### C. QLoRA `Qwen/Qwen2.5-1.5B` (4-bit NF4, Colab T4 GPU) vs. LoRA `Pythia-70M` (FP32, CPU)

Executed on a **Google Colab T4 GPU** via [`notebooks/qlora_finetune.ipynb`](notebooks/qlora_finetune.ipynb) (`Qwen/Qwen2.5-1.5B`, `nf4_4bit_cuda`, `r=16`, `alpha=32`, `1.182%` trainable parameters, `80` steps, loss `1.93095 -> 0.06326`) and evaluated on the **25-query external held-out suite** (`213.26 s`, [`benchmarks/results/factuality_colab_external_latest.json`](benchmarks/results/factuality_colab_external_latest.json)):

| Suite / Host | Variant | Citation P / R / F1 | Grounded Cit Rate | NLI Groundedness (Global / Answered) | Contradicted | Abstention Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **25-Query External (`mock`, CPU NLI)** | LoRA Pythia-70M (CPU FP32) | 0.6400 | 0.6800 | 0.7200 / 0.4615 | 7 | 0.4800 |
| **25-Query External (`mock`, Colab T4)** | Oracle Mock Baseline | 1.0000 | 1.0000 | 0.9200\* / 0.8000\* | 2\* | 1.0000 |
| [`factuality_colab_external_latest.json`](benchmarks/results/factuality_colab_external_latest.json) | **QLoRA Qwen2.5-1.5B (GPU NF4)** | **0.7200** | **0.9600** | 1.0000\* / 1.0000\* | 0\* | **0.6400** |

**Per-category breakdown for QLoRA `Qwen/Qwen2.5-1.5B` (Colab T4, 25 external queries):**
- `answerable` (10 queries): Citation F1 **`0.8000`**, Abstention Accuracy **`0.7000`**
- `unanswerable_empty_context` (8 queries): Citation F1 **`1.0000`**, Abstention Accuracy **`1.0000`** (`8/8` clean refusals)
- `tricky_plausible_distractor` (7 queries): Citation F1 **`0.2857`**, Abstention Accuracy **`0.1429`** (`1/7` refused; `6/7` fooled by distractors)

*\*Measurement caveat:* During the Colab run, DeBERTa SentencePiece failed on Colab's preinstalled `protobuf` library, so `nli_eval` fell back to `lexical_fallback` (`nli_neural_active: false`, which caused 2 lexical false-positive contradictions on baseline queries `EXT-03` and `EXT-10` and `1.0000*` on QLoRA). NLI Groundedness numbers marked `*` are therefore **not** comparable to neural DeBERTa scores. `pyproject.toml` now pins `protobuf>=4.25.0,<7.0.0`, `evaluate_factuality.py` supports automatic CUDA `load_in_4bit` detection (`--load-in-4bit`), `QLoRAAdapter.load()` resolves both parent and `/adapter` paths, and `TensorRAGClient.query_stream_sync()` is safe inside active Jupyter/Colab event loops.

#### D. Candid Analysis of LoRA / QLoRA Results & Before/After Examples
In [`benchmarks/results/lora_before_after_latest.md`](benchmarks/results/lora_before_after_latest.md), `EleutherAI/pythia-70m` improves substantially over its unadapted zero-shot baseline (which produces repetitive non-JSON loops):
- **BA-01 (Before):** `"A: You can use the HTTP/2 multiplexing to get the stream from the server. You can use the HTTP/2..."`
- **BA-01 (After 80 LoRA steps):** `{"answer": "HTTP/2 multiplexes concurrent streams over a single TCP connection using binary framing [Doc 1].", "citations": ["[Doc 1]"], "abstained": false}`

Scaling from `70M` CPU LoRA to **`1.5B` 4-bit NF4 QLoRA on Colab T4** yields real, measurable gains on the external held-out suite:
- **Grounded Citation Rate** jumps `+0.2800` (`0.6800 -> 0.9600`), **Citation F1** rises `+0.0800` (`0.6400 -> 0.7200`), and **Abstention Accuracy** improves `+0.1600` (`0.4800 -> 0.6400`), with **`8/8` (`1.0000`)** on `unanswerable_empty_context`.

Yet **both adapters still trail the Oracle / extractive baselines**, exposing the true bottleneck clearly:
1. **Distractor vulnerability (`0.1429` abstention accuracy):** Even at `1.5B`, `Qwen/Qwen2.5-1.5B` solves empty-context refusal (`8/8`) and mostly answers standard questions (`0.8000` F1), but fails `6/7` `tricky_plausible_distractor` queries whose premises subtly contradict the retrieved passage.
2. **Small SFT corpus (24 examples -> loss `1.93095 -> 0.06326`):** `80` steps over `24` distinct examples drives near-memorization of the JSON citation pattern (`[Doc 1]`) without generalizing contradiction detection under adversarial distractors.
3. **Capacity limits at 70M FP32:** On CPU, `Pythia-70M` additionally emits inconsistent `"abstained"` booleans against its own text (e.g., BA-04 emitted `"ABSTAIN_INSUFFICIENT_CONTEXT: ... [Doc 1]"` with `"abstained": false`). Concrete next steps: expand distractor/abstention SFT training data, enforce JSON/abstention post-validation at decode time, add DPO preference pairs, and re-run Colab evaluation with `nli_neural_active: true`.

---

## Repository Structure

```text
nanollm-eval-lab/
├── .github/workflows/
│   ├── ci.yml                            # Fast CPU CI (ruff check/format, mypy, pytest -m "not slow and not gpu")
│   └── weekly_bench.yml                  # Weekly scheduled slow tests & KV-cache benchmark
├── assets/
│   ├── nano_generate_demo.svg            # Verbatim CLI generation terminal capture
│   ├── nano_playground_demo.png          # Live interactive playground screenshot (make demo)
│   └── nano_training_curve.svg           # TinyStories training loss & perplexity chart
├── benchmarks/
│   ├── factuality_test_set_50.json       # 50 synthetic project-domain regression queries
│   ├── factuality_external_25.json       # 25 domain-independent CS/ML/systems held-out queries
│   ├── factuality_live_tensorrag_25.json # 15 TensorRAG corpus queries + 10 OOD abstention queries
│   └── results/                          # JSON & Markdown reports (*_latest.{json,md})
├── demo/
│   └── index.html                        # Anthropic-inspired NanoDecoderLM interactive playground UI
├── docs/
│   └── decisions.md                      # Architecture Decision Records (ADR-001 through ADR-010)
├── notebooks/
│   ├── benchmark_kv_cache.ipynb          # Optional Colab T4 GPU KV-cache notebook
│   └── qlora_finetune.ipynb              # Colab T4 4-bit NF4 QLoRA notebook (Qwen2.5-1.5B)
├── scripts/
│   ├── benchmark_kv_cache.py             # KV-cache latency, footprint & Roofline GFLOP/s benchmark
│   ├── demo_app.py                       # Local HTTP server for interactive NanoDecoderLM Playground
│   ├── eval_lora_before_after.py         # CPU LoRA training & 5-prompt before/after diagnostic
│   ├── evaluate_factuality.py            # Factuality benchmark harness (live | mock)
│   ├── generate.py                       # CLI text generation for trained NanoDecoderLM
│   ├── generate_external_test_set.py     # External 25-query held-out generator
│   ├── generate_factuality_test_set.py   # 50-query synthetic regression generator
│   ├── generate_live_test_set.py         # 25-query live TensorRAG suite generator
│   ├── run_ablation.py                   # 5-variant TinyStories ablation runner
│   ├── run_live_eval.sh                  # Launches TensorRAG-Engine alongside live SSE audit
│   └── train_nano.py                     # NanoDecoderLM ByteLevel BPE training on TinyStories/WikiText-2
├── src/nanollm/
│   ├── __init__.py
│   ├── attention_kv.py                   # RoPE, Sinusoidal PE & CausalSelfAttentionWithKVCache
│   ├── factuality_eval.py                # Exact citation checks, DeBERTa-v3 NLI & abstention
│   ├── model.py                          # RMSNorm, LayerNorm, SwiGLU, GELU & NanoDecoderLM
│   ├── qlora_finetune.py                 # LoRA / 4-bit NF4 QLoRA training & QLoRAAdapter
│   └── tensor_rag_client.py              # Async HTTPX SSE client (live & mock)
├── tests/
│   ├── test_ablation_variants.py         # Causal mask, KV-cache parity & sampling across variants
│   ├── test_demo_app.py                  # Playground engine, metadata loader & KV race parity
│   ├── test_factuality_eval.py           # Exact citation matching, SSE parsing, abstention & external suite
│   ├── test_kv_cache_equivalence.py      # Logit parity (< 1e-5), causal leakage & slow overfit test
│   ├── test_nli_discrimination.py        # 10 contrastive faithful vs. contradictory NLI pairs
│   └── test_qlora_dry_run.py             # Prompt -100 masking, loss decrease & JSON contract
├── .dockerignore
├── .env.example
├── CHANGELOG.md
├── CONTRIBUTING.md
├── Dockerfile
├── Makefile
└── pyproject.toml
```

---

## Quickstart & Reproduction

### 1. Installation

```bash
git clone https://github.com/MarOuan20004/nanollm-eval-lab.git
cd nanollm-eval-lab

python3 -m venv .venv
source .venv/bin/activate

# CPU installation (testing, TinyStories LM, NLI eval, Pythia-70M LoRA)
pip install -e ".[dev]"

# Optional CUDA installation (adds bitsandbytes for 4-bit NF4 QLoRA)
pip install -e ".[dev,gpu]"
```

### 2. Tests, Linting & Type Checking

```bash
make lint      # ruff check, ruff format --check, mypy src/
make test      # pytest -m "not slow and not gpu" with coverage
make test-all  # all tests including @pytest.mark.slow
```

### 3. Reproducing Benchmarks & Training

```bash
make bench-kv       # Regenerate KV-cache latency & Roofline report
make train          # Train NanoDecoderLM on TinyStories (600 steps)
make generate       # Sample text from trained checkpoint
make demo           # Launch interactive web Playground at http://localhost:8050
make ablation       # Run 5-variant architectural ablation (250 steps each)
make eval-mock      # Run 50-query synthetic regression + CPU LoRA
make eval-external  # Run 25-query external held-out + CPU LoRA
make eval-live      # Launch ../tensor-rag-engine & run live SSE audit
```

---

## License

MIT License — see [LICENSE](LICENSE).
