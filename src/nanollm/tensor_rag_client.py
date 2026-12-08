"""Lightweight asynchronous client for consuming POST /v1/query/stream from TensorRAG-Engine."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field


class RetrievedPassage(BaseModel):
    """Document passage retrieved by TensorRAG-Engine and assigned a citation ID."""

    model_config = ConfigDict(extra="ignore")

    citation_id: str = Field(..., description="Citation marker, e.g., [Doc 1]")
    doc_id: str = Field(..., description="Unique document ID in Qdrant")
    title: str = Field(default="")
    excerpt: str = Field(..., description="Exact textual excerpt of the retrieved passage")


class CitationClaim(BaseModel):
    """Citation claim emitted by the evaluated model (ID and optional text span)."""

    model_config = ConfigDict(extra="ignore")

    citation_id: str = Field(..., description="Citation marker, e.g., [Doc 1]")
    doc_id: str | None = Field(default=None, description="Target document ID")
    span: str | None = Field(default=None, description="Exact cited textual span")


class TensorRAGStreamResult(BaseModel):
    """Standardized output from TensorRAG-Engine stream endpoint."""

    model_config = ConfigDict(extra="forbid")

    query: str
    answer: str
    citations: list[CitationClaim] = Field(default_factory=list)
    abstained: bool = Field(default=False)
    retrieved_passages: list[RetrievedPassage] = Field(default_factory=list)
    retrieval_ttft_ms: float = Field(default=0.0)


def parse_sse_lines(lines: list[str], query: str) -> TensorRAGStreamResult:
    """Parse a sequence of W3C Server-Sent Events (SSE) lines (citations, token, done)."""
    current_event = ""
    retrieved_passages: list[RetrievedPassage] = []
    tokens: list[str] = []
    done_payload: dict[str, Any] = {}
    ttft_ms = 0.0

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_str = line.split(":", 1)[1].strip()
            payload = json.loads(data_str)
            if current_event == "citations":
                ttft_ms = float(payload.get("retrieval_ttft_ms", 0.0))
                for c in payload.get("citations", []):
                    retrieved_passages.append(
                        RetrievedPassage(
                            citation_id=str(c["citation_id"]),
                            doc_id=str(c["doc_id"]),
                            title=str(c.get("title", "")),
                            excerpt=str(c.get("excerpt", "")),
                        )
                    )
            elif current_event == "token":
                tokens.append(str(payload.get("token", "")))
            elif current_event == "done":
                done_payload = payload

    answer = str(done_payload.get("answer") or "".join(tokens)).strip()
    abstained = bool(done_payload.get("abstained", False))
    cited_doc_ids: list[str] = list(done_payload.get("cited_doc_ids", []))

    # Reconstruct CitationClaim instances from retrieved passages and cited document IDs
    by_doc_id = {p.doc_id: p for p in retrieved_passages}
    claims: list[CitationClaim] = []
    for d_id in cited_doc_ids:
        if d_id in by_doc_id:
            p = by_doc_id[d_id]
            claims.append(CitationClaim(citation_id=p.citation_id, doc_id=p.doc_id, span=p.excerpt))
        else:
            claims.append(CitationClaim(citation_id="[Doc ?]", doc_id=d_id, span=None))

    return TensorRAGStreamResult(
        query=query,
        answer=answer,
        citations=claims,
        abstained=abstained,
        retrieved_passages=retrieved_passages,
        retrieval_ttft_ms=ttft_ms,
    )


class TensorRAGClient:
    """Lightweight client wrapper around POST /v1/query/stream (live HTTPX or mock mode)."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout_sec: float = 15.0,
        mode: Literal["live", "mock"] = "mock",
        mock_fixtures: dict[str, TensorRAGStreamResult] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.mode = mode
        self.mock_fixtures: dict[str, TensorRAGStreamResult] = mock_fixtures or {}

    @classmethod
    def from_test_set_file(
        cls,
        test_set_path: Path | str,
        mode: Literal["live", "mock"] = "mock",
        base_url: str = "http://localhost:8000",
        timeout_sec: float = 15.0,
    ) -> TensorRAGClient:
        """Load static benchmark fixtures from factuality test set JSON."""
        path = Path(test_set_path)
        fixtures: dict[str, TensorRAGStreamResult] = {}
        if path.is_file():
            items = json.loads(path.read_text(encoding="utf-8"))
            for item in items:
                q_text = str(item["question"])
                passages = [
                    RetrievedPassage.model_validate(p) for p in item.get("retrieved_passages", [])
                ]
                base_out = item.get("base_system_fixture", {})
                raw_cites = [CitationClaim.model_validate(c) for c in base_out.get("citations", [])]
                fixtures[q_text] = TensorRAGStreamResult(
                    query=q_text,
                    answer=str(base_out.get("answer", "")),
                    citations=raw_cites,
                    abstained=bool(base_out.get("abstained", False)),
                    retrieved_passages=passages,
                    retrieval_ttft_ms=float(base_out.get("retrieval_ttft_ms", 42.0)),
                )
        return cls(
            base_url=base_url,
            timeout_sec=timeout_sec,
            mode=mode,
            mock_fixtures=fixtures,
        )

    async def query_stream(
        self,
        query: str,
        retrieval_mode: str = "hybrid_rrf",
        candidates_k: int = 30,
        top_k: int = 3,
    ) -> TensorRAGStreamResult:
        """Send query to TensorRAG-Engine stream endpoint (live SSE or mock fixture)."""
        if self.mode == "mock":
            if query in self.mock_fixtures:
                return self.mock_fixtures[query]
            raise KeyError(f"No mock fixture found for query: '{query}'")

        url = f"{self.base_url}/v1/query/stream"
        payload = {
            "query": query,
            "retrieval_mode": retrieval_mode,
            "candidates_k": candidates_k,
            "top_k": top_k,
            "generate_answer": True,
        }
        collected_lines: list[str] = []
        async with (
            httpx.AsyncClient(timeout=self.timeout_sec) as client,
            client.stream("POST", url, json=payload) as response,
        ):
            response.raise_for_status()
            async for line in response.aiter_lines():
                collected_lines.append(line)

        return parse_sse_lines(collected_lines, query=query)

    def query_stream_sync(
        self,
        query: str,
        retrieval_mode: str = "hybrid_rrf",
        candidates_k: int = 30,
        top_k: int = 3,
    ) -> TensorRAGStreamResult:
        """Synchronous helper for evaluation harnesses (safe inside running event loops)."""
        if self.mode == "mock":
            if query in self.mock_fixtures:
                return self.mock_fixtures[query]
            raise KeyError(f"No mock fixture found for query: '{query}'")

        async def _run_live() -> TensorRAGStreamResult:
            return await self.query_stream(
                query=query,
                retrieval_mode=retrieval_mode,
                candidates_k=candidates_k,
                top_k=top_k,
            )

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_run_live())

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(_run_live())).result()
