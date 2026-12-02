# Factuality Evaluation Report (factuality_eval) — 20261207

- **Test Set**: `benchmarks/factuality_test_set_50.json` (`50` queries) | **Client Mode**: `mock`
- **NLI Evaluator**: `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` (`neural_cpu`) | **Elapsed**: `44.51 s`
- **LoRA Adapter**: `EleutherAI/pythia-70m` (`fp32_cpu`, `80` steps, loss `4.11693 -> 0.73332`)

## 1. Global Performance Comparison (50 Queries)

| Metric | TensorRAG Baseline | LoRA Adapted | Delta (LoRA - Base) |
| :--- | :---: | :---: | :---: |
| **Citation Precision** | 0.7400 | 0.4400 | -0.3000 |
| **Citation Recall** | 0.7800 | 0.4600 | -0.3200 |
| **Citation F1** | 0.7533 | 0.4467 | -0.3066 |
| **Grounded Citation Rate** | 0.9600 | 0.8000 | -0.1600 |
| **NLI Groundedness (Global)** | 0.7400 | 0.6800 | -0.0600 |
| **NLI Groundedness (Answered)** | 0.5806 | 0.3043 | -0.2763 |
| **Contradicted Sentences (Total)** | 15 | 17 | +2 |
| **Abstention Accuracy** | 0.7800 | 0.6600 | -0.1200 |

## 2. Failure Cases Observed on Baseline System

- **`Q03` (answerable)** : *Which ONNX Runtime graph optimization level is enabled for the Cross-Encoder?* -> `invalid_citations=['doc_hallucinated_999']`, `contradicted=1`, `abstention_ok=True`
- **`Q08` (answerable)** : *Which ONNX Runtime graph optimization level is enabled for the Cross-Encoder? (query variant 8)* -> `invalid_citations=['doc_hallucinated_999']`, `contradicted=1`, `abstention_ok=True`
- **`Q13` (answerable)** : *Which ONNX Runtime graph optimization level is enabled for the Cross-Encoder? (query variant 13)* -> `invalid_citations=['doc_hallucinated_999']`, `contradicted=1`, `abstention_ok=True`
- **`Q18` (answerable)** : *Which ONNX Runtime graph optimization level is enabled for the Cross-Encoder? (query variant 18)* -> `invalid_citations=['doc_hallucinated_999']`, `contradicted=1`, `abstention_ok=True`
- **`Q21` (unanswerable_empty_context)** : *What is the exact PCIe Gen5 bandwidth of an NVIDIA H200 SXM GPU? [case 21]* -> `invalid_citations=['doc_unrelated_01']`, `contradicted=1`, `abstention_ok=False`
