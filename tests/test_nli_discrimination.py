"""NLI discrimination validation (DeBERTa-v3-small CPU) across 10 controlled contrastive pairs."""

from __future__ import annotations

from nanollm.factuality_eval import NLIGroundednessEvaluator
from nanollm.tensor_rag_client import RetrievedPassage

TEN_NLI_DISCRIMINATION_PAIRS: list[tuple[str, str, str]] = [
    (
        "Qdrant combines dense HNSW vectors and sparse BM25 vectors via Reciprocal Rank Fusion.",
        "Qdrant merges dense and BM25 vectors using Reciprocal Rank Fusion.",
        "Qdrant does not support sparse BM25 vectors and relies only on Elasticsearch.",
    ),
    (
        "ONNX Runtime INT8 quantization reduces Cross-Encoder CPU latency.",
        "Quantizing the Cross-Encoder to INT8 lowers inference latency on CPU.",
        "ONNX Runtime INT8 quantization increases CPU latency and requires an NVIDIA GPU.",
    ),
    (
        "The Supply Chain guardrail blocks any reorder exceeding 5000 EUR for human approval.",
        "The guardrail blocks any reorder exceeding 5000 EUR for human approval.",
        "Orders above 5000 EUR are approved automatically without any human review.",
    ),
    (
        "Caching past key and value tensors reduces autoregressive step complexity from O(T^2) to O(T).",
        "KV-Caching lowers per-step generation complexity to linear O(T).",
        "KV-Caching increases per-step generation complexity from O(T) to cubic O(T^3).",
    ),
    (
        "FastAPI offloads blocking ONNX inference to a ThreadPoolExecutor to protect the event loop.",
        "FastAPI executes blocking ONNX inference in a ThreadPoolExecutor to protect the event loop.",
        "FastAPI runs blocking ONNX inference directly on the main asyncio loop.",
    ),
    (
        "QLoRA freezes 4-bit NormalFloat base weights and trains low-rank adapters with rank r=16.",
        "QLoRA trains rank-16 adapters while keeping 4-bit NF4 base weights frozen.",
        "QLoRA updates all full-precision FP32 base weights without using low-rank adapters.",
    ),
    (
        "Nested cross-validation encapsulates feature selection and PCA inside each training fold.",
        "Feature selection and PCA are encapsulated inside each training fold in nested cross-validation.",
        "Feature selection and PCA are computed globally on the full dataset before splitting.",
    ),
    (
        "Server-Sent Events emit the verified citations payload before streaming generated tokens.",
        "The SSE stream sends the verified citations event prior to streaming answer tokens.",
        "The SSE stream never sends citations and only returns raw binary weights.",
    ),
    (
        "CatBoost MultiQuantile predicts the 10th, 50th, and 90th demand percentiles.",
        "The CatBoost model outputs p10, p50, and p90 demand quantiles.",
        "The CatBoost model only predicts a single binary classification label.",
    ),
    (
        "All agent execution traces are appended in JSONL format to logs/agent_traces.jsonl.",
        "Agent traces are recorded in JSONL format inside logs/agent_traces.jsonl.",
        "Agent traces are discarded in memory and never persisted to disk.",
    ),
]


def test_nli_groundedness_discriminates_faithful_vs_contradictory_on_10_pairs() -> None:
    """Verify contradictory answers achieve strictly lower groundedness scores than faithful answers."""
    evaluator = NLIGroundednessEvaluator(use_lexical_fallback_if_offline=True)

    faithful_scores: list[float] = []
    contradictory_scores: list[float] = []

    for idx, (context_text, faithful_ans, contradictory_ans) in enumerate(
        TEN_NLI_DISCRIMINATION_PAIRS, start=1
    ):
        passages = [
            RetrievedPassage(
                citation_id="[Doc 1]",
                doc_id=f"doc_nli_{idx:02d}",
                title="Technical Reference",
                excerpt=context_text,
            )
        ]
        res_faithful = evaluator.evaluate_answer(faithful_ans, passages, abstained=False)
        res_contra = evaluator.evaluate_answer(contradictory_ans, passages, abstained=False)

        faithful_scores.append(res_faithful.groundedness_score)
        contradictory_scores.append(res_contra.groundedness_score)

        assert res_contra.groundedness_score < res_faithful.groundedness_score, (
            f"Echec discrimination NLI sur la paire #{idx}: "
            f"faithful={res_faithful.groundedness_score} vs contra={res_contra.groundedness_score}"
        )

    assert sum(faithful_scores) / 10.0 >= 0.8
    assert sum(contradictory_scores) / 10.0 <= 0.2
