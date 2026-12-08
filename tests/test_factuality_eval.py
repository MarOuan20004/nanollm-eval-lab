"""Unit tests for mocked TensorRAG client, exact citation matching, and abstention."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from nanollm.factuality_eval import evaluate_abstention, evaluate_citations
from nanollm.tensor_rag_client import (
    CitationClaim,
    RetrievedPassage,
    TensorRAGClient,
    parse_sse_lines,
)
from scripts.generate_external_test_set import build_25_external_queries
from scripts.generate_factuality_test_set import build_50_factuality_queries


def test_exact_citation_matching_id_and_span() -> None:
    """Verify citation precision/recall with zero tolerance on hallucinated IDs and spans."""
    passages = [
        RetrievedPassage(
            citation_id="[Doc 1]",
            doc_id="doc_rrf_01",
            title="RRF",
            excerpt="Qdrant uses Reciprocal Rank Fusion with k=60.",
        ),
        RetrievedPassage(
            citation_id="[Doc 2]",
            doc_id="doc_onnx_02",
            title="ONNX",
            excerpt="ONNX INT8 accelerates CPU inference.",
        ),
    ]

    # Case 1: Exact citation (ID + span) -> Precision = 1.0, Recall = 1.0
    valid_claims = [
        CitationClaim(
            citation_id="[Doc 1]",
            doc_id="doc_rrf_01",
            span="Reciprocal Rank Fusion with k=60",
        )
    ]
    m_ok = evaluate_citations(
        valid_claims, gold_citations=["doc_rrf_01"], retrieved_passages=passages
    )
    assert m_ok.citation_precision == 1.0
    assert m_ok.citation_recall == 1.0
    assert m_ok.citation_f1 == 1.0
    assert m_ok.invalid_hallucinated_ids == []

    # Case 2: Hallucinated ID [Doc 9] -> Precision = 0.5, ID flagged
    mixed_claims = [
        CitationClaim(citation_id="[Doc 1]", doc_id="doc_rrf_01", span=None),
        CitationClaim(citation_id="[Doc 9]", doc_id="doc_fake_99", span=None),
    ]
    m_hall = evaluate_citations(
        mixed_claims, gold_citations=["doc_rrf_01"], retrieved_passages=passages
    )
    assert m_hall.citation_precision == 0.5
    assert m_hall.citation_recall == 1.0
    assert "doc_fake_99" in m_hall.invalid_hallucinated_ids

    # Case 3: Valid ID with mismatched text span -> rejected
    bad_span_claim = [
        CitationClaim(
            citation_id="[Doc 1]",
            doc_id="doc_rrf_01",
            span="Elasticsearch computes cosine similarity",
        )
    ]
    m_span = evaluate_citations(
        bad_span_claim, gold_citations=["doc_rrf_01"], retrieved_passages=passages
    )
    assert m_span.citation_precision == 0.0
    assert "doc_rrf_01:span_mismatch" in m_span.invalid_hallucinated_ids


def test_abstention_accuracy_logic() -> None:
    """Verify consistency between abstained flag and ground truth context_contains_answer."""
    assert evaluate_abstention(abstained=False, context_contains_answer=True) is True
    assert evaluate_abstention(abstained=True, context_contains_answer=False) is True
    assert evaluate_abstention(abstained=False, context_contains_answer=False) is False
    assert evaluate_abstention(abstained=True, context_contains_answer=True) is False


def test_sse_parser_and_mocked_tensor_rag_client(tmp_path: Path) -> None:
    """Verify W3C SSE parsing and mock client loading across benchmark queries."""
    sse_lines = [
        "event: citations",
        'data: {"retrieval_ttft_ms": 48.2, "citations": [{"citation_id": "[Doc 1]", "doc_id": "d1", "title": "T1", "excerpt": "Exact text."}]}',
        "event: token",
        'data: {"token": "Exact", "index": 0}',
        "event: token",
        'data: {"token": " text [Doc 1].", "index": 1}',
        "event: done",
        'data: {"answer": "Exact text [Doc 1].", "cited_doc_ids": ["d1"], "abstained": false}',
    ]
    parsed = parse_sse_lines(sse_lines, query="test q")
    assert parsed.retrieval_ttft_ms == 48.2
    assert parsed.abstained is False
    assert len(parsed.citations) == 1
    assert parsed.citations[0].doc_id == "d1"

    test_set_file = tmp_path / "test_50.json"
    test_set_file.write_text(json.dumps(build_50_factuality_queries()), encoding="utf-8")

    client = TensorRAGClient.from_test_set_file(test_set_file, mode="mock")
    assert len(client.mock_fixtures) == 50
    first_q = next(iter(client.mock_fixtures.keys()))
    res = client.query_stream_sync(first_q)
    assert res.query == first_q
    assert len(res.retrieved_passages) >= 1


def test_external_held_out_test_set_stratification() -> None:
    """Verify the 25-query external held-out test set stratification and non-circularity."""
    items = build_25_external_queries()
    assert len(items) == 25
    cats = [it["category"] for it in items]
    assert cats.count("answerable") == 10
    assert cats.count("unanswerable_empty_context") == 8
    assert cats.count("tricky_plausible_distractor") == 7
    for it in items:
        q_low = it["question"].lower()
        assert "tensorrag" not in q_low
        assert "nanollm" not in q_low
        assert "supply chain" not in q_low


def test_query_stream_sync_inside_running_event_loop(tmp_path: Path) -> None:
    """Verify query_stream_sync works inside an active event loop (Jupyter/Colab)."""
    test_set_file = tmp_path / "test_50.json"
    test_set_file.write_text(json.dumps(build_50_factuality_queries()), encoding="utf-8")
    client = TensorRAGClient.from_test_set_file(test_set_file, mode="mock")
    first_q = next(iter(client.mock_fixtures.keys()))

    async def _inside_loop() -> str:
        res = client.query_stream_sync(first_q)
        return res.query

    assert asyncio.run(_inside_loop()) == first_q
