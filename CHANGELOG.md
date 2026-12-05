# Changelog

All notable changes to `nanollm-eval-lab` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-07

### Added
- **Real `NanoDecoderLM` Training & Generation Demo**: Added `scripts/train_nano.py` (ByteLevel BPE + TinyStories training loop with held-out validation perplexity and checkpointing) and `scripts/generate.py` (KV-cache sampling CLI with `temperature` and `top_k`).
- **Architectural Ablation Suite**: Added `SinusoidalPositionalEncoding`, `GELUMLP`, and `LayerNorm` toggles in `src/nanollm/model.py` and `src/nanollm/attention_kv.py`, plus `scripts/run_ablation.py` and `tests/test_ablation_variants.py`.
- **External & Live TensorRAG Evaluation Suites**: Added `scripts/generate_external_test_set.py` (`benchmarks/factuality_external_25.json`), `scripts/generate_live_test_set.py` (`benchmarks/factuality_live_tensorrag_25.json`), and `scripts/run_live_eval.sh` for live SSE auditing against TensorRAG-Engine.
- **CPU LoRA Before/After Diagnostic**: Added `scripts/eval_lora_before_after.py` logging full loss curves and verbatim before/after examples (`benchmarks/results/lora_before_after_latest.md`).
- **Engineering Infrastructure**: Added `Makefile`, CPU `Dockerfile`, `.env.example`, `CONTRIBUTING.md`, `CHANGELOG.md`, and `.github/workflows/weekly_bench.yml`.

### Fixed
- **KV-Cache Benchmark (`scripts/benchmark_kv_cache.py`)**: Removed broken `tracemalloc` peak RAM column (`16.5 KB` artifact), added exact `kv_cache_footprint_kb` and achieved `GFLOP/s` columns, and documented the Roofline explanation of FLOPs ratio vs. empirical CPU speedup.
- **QLoRA/LoRA Training Loop (`src/nanollm/qlora_finetune.py`)**: Added prompt-token `-100` loss masking (`build_supervised_batch`), actual gradient accumulation across `grad_accum_steps`, 24 distinct cited-QA/abstention training examples, and explicit `quantization` logging.
- **Circular Test-Set Claim (`scripts/generate_factuality_test_set.py`)**: Replaced the inaccurate sub-80 ms TTFT claim in Q02 with the measured `720.24 ms` P95 ONNX INT8 benchmark figure.
- **Mypy & Ruff Consistency**: Fixed `SwiGLUMLP.forward` return typing, aligned `README.md` badges (`Type Checked: Mypy`, live CI badge, `MarOuan20004` link), and configured Ruff lint/format in `pyproject.toml`.

## [0.1.0] - 2026-11-15

### Added
- Initial decoder-only PyTorch Transformer (`RMSNorm`, `RoPE`, `SwiGLU`, incremental `KV-Cache`) with numerical parity tests (`< 1e-5`).
- 4-bit NF4 QLoRA training wrapper (`Qwen/Qwen2.5-1.5B` on CUDA / `EleutherAI/pythia-70m` dry-run on CPU).
- Automated factuality evaluation pipeline (`evaluate_citations`, `NLIGroundednessEvaluator`, `evaluate_abstention`) and mocked `TensorRAGClient`.
