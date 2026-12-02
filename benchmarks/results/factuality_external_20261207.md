# Factuality Evaluation Report (factuality_external) — 20261207

- **Test Set**: `benchmarks/factuality_external_25.json` (`25` queries) | **Client Mode**: `mock`
- **NLI Evaluator**: `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` (`neural_cpu`) | **Elapsed**: `28.32 s`
- **LoRA Adapter**: `EleutherAI/pythia-70m` (`fp32_cpu`, `80` steps, loss `4.11693 -> 0.73332`)

## 1. Global Performance Comparison (25 Queries)

| Metric | TensorRAG Baseline | LoRA Adapted | Delta (LoRA - Base) |
| :--- | :---: | :---: | :---: |
| **Citation Precision** | 1.0000 | 0.6400 | -0.3600 |
| **Citation Recall** | 1.0000 | 0.6400 | -0.3600 |
| **Citation F1** | 1.0000 | 0.6400 | -0.3600 |
| **Grounded Citation Rate** | 1.0000 | 0.6800 | -0.3200 |
| **NLI Groundedness (Global)** | 1.0000 | 0.7200 | -0.2800 |
| **NLI Groundedness (Answered)** | 1.0000 | 0.4615 | -0.5385 |
| **Contradicted Sentences (Total)** | 0 | 7 | +7 |
| **Abstention Accuracy** | 1.0000 | 0.4800 | -0.5200 |

## 2. Failure Cases Observed on Baseline System

- None observed.
