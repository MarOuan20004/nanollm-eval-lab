# Factuality Evaluation Report (factuality_live) — 20261207

- **Test Set**: `benchmarks/factuality_live_tensorrag_25.json` (`25` queries) | **Client Mode**: `live`
- **NLI Evaluator**: `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` (`neural_cpu`) | **Elapsed**: `78.46 s`
- **Live TensorRAG Retrieval TTFT**: P50 `1048.31 ms` | P95 `1107.10 ms`

## 1. TensorRAG Baseline Factuality Audit (25 Queries)

| Metric | Value |
| :--- | :---: |
| **Citation Precision (Corpus Gold)** | 0.8800 |
| **Citation Recall (Corpus Gold)** | 0.7333 |
| **Citation F1 (Corpus Gold)** | 0.7853 |
| **Grounded Citation Rate (ID+Span Valid)** | 1.0000 |
| **NLI Groundedness (Global)** | 0.6697 |
| **NLI Groundedness (Answered)** | 0.4495 |
| **Contradicted Sentences (Total)** | 57 |
| **Abstention Accuracy** | 1.0000 |

## 2. Failure Cases Observed on Baseline System

- **`Q-LEX-RYANAIR-BAG-402025` (answerable)** : *What are the exact dimensions for Ryanair free small personal bag under RYANAIR-BAG-402025?* -> `invalid_citations=[]`, `contradicted=6`, `abstention_ok=True`
- **`Q-SEM-EASYJET-CABIN-453620` (answerable)** : *Can I bring a carry-on suitcase for free on an easyJet flight?* -> `invalid_citations=[]`, `contradicted=3`, `abstention_ok=True`
- **`Q-HYB-AF-PET-CABIN-8KG` (answerable)** : *Air France cat in cabin weight limit 8kg and carrier bag size* -> `invalid_citations=['DOC-AIR-AIRFRANCE-PET-TIPS-V4']`, `contradicted=4`, `abstention_ok=True`
- **`Q-LEX-EK-BAGGAGE-WEIGHT-30KG` (answerable)** : *What is the maximum weight for a single checked bag on Emirates under EK-BAGGAGE-WEIGHT-30KG?* -> `invalid_citations=[]`, `contradicted=6`, `abstention_ok=True`
- **`Q-SEM-EU261-COMPENSATION-600` (answerable)** : *How much money can I get back if my flight was delayed by 4 hours in Europe?* -> `invalid_citations=[]`, `contradicted=2`, `abstention_ok=True`
