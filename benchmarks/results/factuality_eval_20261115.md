# Factuality Evaluation Report: Base vs. QLoRA — 20261115

- **TensorRAG client mode**: `mock` | **NLI Model**: `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` | **Elapsed**: `123.72 s`

## 1. Global Performance Comparison (50 Queries)

| Metric | TensorRAG Base | QLoRA Adapted | Delta (QLoRA - Base) |
| :--- | :---: | :---: | :---: |
| **Citation Precision** | 0.7400 | 0.2600 | -0.4800 |
| **Citation Recall** | 0.7800 | 0.2600 | -0.5200 |
| **Citation F1** | 0.7533 | 0.2600 | -0.4933 |
| **NLI Groundedness (Global)** | 0.7400 | 0.1150 | -0.6250 |
| **NLI Groundedness (Answered)** | 0.5806 | 0.1150 | -0.4656 |
| **Contradicted Sentences (Total)** | 15 | 144 | +129 |
| **Abstention Accuracy** | 0.7800 | 0.4000 | -0.3800 |

## 2. Failure Cases Observed on Base System

- **`Q03` (answerable)** : *Which ONNX Runtime graph optimization level is enabled for the Cross-Encoder?* -> `invalid_citations=['doc_hallucinated_999']`, `contradicted=1`, `abstention_ok=True`
- **`Q08` (answerable)** : *Which ONNX Runtime graph optimization level is enabled for the Cross-Encoder? (query variant 8)* -> `invalid_citations=['doc_hallucinated_999']`, `contradicted=1`, `abstention_ok=True`
- **`Q13` (answerable)** : *Which ONNX Runtime graph optimization level is enabled for the Cross-Encoder? (query variant 13)* -> `invalid_citations=['doc_hallucinated_999']`, `contradicted=1`, `abstention_ok=True`
- **`Q18` (answerable)** : *Which ONNX Runtime graph optimization level is enabled for the Cross-Encoder? (query variant 18)* -> `invalid_citations=['doc_hallucinated_999']`, `contradicted=1`, `abstention_ok=True`
- **`Q21` (unanswerable_empty_context)** : *What is the exact PCIe Gen5 bandwidth of an NVIDIA H200 SXM GPU? [case 21]* -> `invalid_citations=['doc_unrelated_01']`, `contradicted=1`, `abstention_ok=False`
