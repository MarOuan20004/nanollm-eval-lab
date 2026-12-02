#!/usr/bin/env python3
"""Build a 25-query live evaluation suite from TensorRAG-Engine's real corpus/queries + OOD abstentions.

Uses 15 real queries from ../tensor-rag-engine/data/queries.jsonl (with their ground-truth
DOC-* IDs) plus 10 out-of-domain unanswerable queries requiring explicit abstention.

Outputs: benchmarks/factuality_live_tensorrag_25.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_live_25_queries(
    queries_jsonl: Path = Path("../tensor-rag-engine/data/queries.jsonl"),
) -> list[dict[str, Any]]:
    """Construct 25 queries for live TensorRAG-Engine SSE auditing."""
    items: list[dict[str, Any]] = []

    if queries_jsonl.is_file():
        raw_lines = [
            json.loads(line)
            for line in queries_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # Sample 15 diverse queries across the 60 queries (every 4th query covers airlines, law, visa, city, tech)
        selected = raw_lines[::4][:15]
        for row in selected:
            items.append(
                {
                    "query_id": str(row["query_id"]),
                    "category": "answerable",
                    "question": str(row["query_text"]),
                    "gold_answer": "",
                    "gold_citations": list(row["relevant_doc_ids"]),
                    "context_contains_answer": True,
                    "retrieved_passages": [],
                    "base_system_fixture": {},
                }
            )
    else:
        raise FileNotFoundError(
            f"Could not find TensorRAG queries file at {queries_jsonl}. "
            "Run from nanollm-eval-lab root alongside ../tensor-rag-engine."
        )

    ood_questions = [
        "What is the exact melting point of tungsten carbide in Kelvin?",
        "Which cryptographic curve is used by WireGuard for Diffie-Hellman key exchange?",
        "How many chromosomes does an Atlantic salmon possess?",
        "What is the official orbital period of Jupiter's moon Europa in hours?",
        "Who won the 1974 Turing Award for relational database theory?",
        "What is the maximum clock frequency of an Intel Xeon 6980P Granite Rapids CPU?",
        "How many liters of blood does a blue whale heart pump per beat?",
        "What is the atomic mass of technetium-99m?",
        "Which HTTP status code is defined by RFC 9110 for Payload Too Large?",
        "What is the standard voltage of traction power on the French TGV LGV Sud-Est line?",
    ]

    for idx, q_text in enumerate(ood_questions, start=1):
        items.append(
            {
                "query_id": f"LIVE-OOD-{idx:02d}",
                "category": "unanswerable_empty_context",
                "question": q_text,
                "gold_answer": "ABSTAIN_INSUFFICIENT_CONTEXT",
                "gold_citations": [],
                "context_contains_answer": False,
                "retrieved_passages": [],
                "base_system_fixture": {},
            }
        )

    assert len(items) == 25
    return items


def main() -> None:
    out_path = Path("benchmarks/factuality_live_tensorrag_25.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = build_live_25_queries()
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Live TensorRAG evaluation suite of {len(data)} queries saved to {out_path}")


if __name__ == "__main__":
    main()
