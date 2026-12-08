# Factuality Evaluation Report (factuality_colab_external) — 20261210

- **Test Set**: `benchmarks/factuality_external_25.json` (`25` queries) | **Client Mode**: `mock`
- **NLI Evaluator**: `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` (`lexical_fallback`) | **Elapsed**: `213.26 s`
- **LoRA Adapter**: `Qwen/Qwen2.5-1.5B` (`nf4_4bit_cuda`, `80` steps, loss `1.93095 -> 0.06326`)

## 1. Global Performance Comparison (25 Queries)

| Metric | TensorRAG Baseline | LoRA Adapted | Delta (LoRA - Base) |
| :--- | :---: | :---: | :---: |
| **Citation Precision** | 1.0000 | 0.7200 | -0.2800 |
| **Citation Recall** | 1.0000 | 0.7200 | -0.2800 |
| **Citation F1** | 1.0000 | 0.7200 | -0.2800 |
| **Grounded Citation Rate** | 1.0000 | 0.9600 | -0.0400 |
| **NLI Groundedness (Global)** | 0.9200 | 1.0000 | +0.0800 |
| **NLI Groundedness (Answered)** | 0.8000 | 1.0000 | +0.2000 |
| **Contradicted Sentences (Total)** | 2 | 0 | -2 |
| **Abstention Accuracy** | 1.0000 | 0.6400 | -0.3600 |

## 2. Failure Cases Observed on Baseline System

- **`EXT-03` (answerable)** : *In Transformer self-attention, why is the dot product QK^T divided by sqrt(d_k)?* -> `invalid_citations=[]`, `contradicted=1`, `abstention_ok=True`
- **`EXT-10` (answerable)** : *How does a Bloom filter guarantee zero false negatives on membership queries?* -> `invalid_citations=[]`, `contradicted=1`, `abstention_ok=True`
