#!/usr/bin/env python3
"""Deterministic generator for 25 held-out external CS/ML/Systems factuality queries.

Unlike benchmarks/factuality_test_set_50.json (which regression-tests project-domain docs),
this suite contains zero references to TensorRAG, NanoLLM, or SupplyChain and evaluates
general technical grounding across standard computer science and ML concepts.

Stratification:
- 10 'answerable' queries (context_contains_answer = True)
- 8 'unanswerable_empty_context' queries (context_contains_answer = False)
- 7 'tricky_plausible_distractor' queries (context_contains_answer = False)

Outputs: benchmarks/factuality_external_25.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_25_external_queries() -> list[dict[str, Any]]:
    """Construct 25 domain-independent external factuality evaluation cases."""
    items: list[dict[str, Any]] = []

    answerable_seeds = [
        (
            "How does HTTP/2 multiplexing improve over HTTP/1.1 head-of-line blocking at the application layer?",
            "HTTP/2 multiplexes multiple concurrent request and response streams over a single TCP connection using binary framing [Doc 1].",
            ["ext_http2_01"],
            [
                {
                    "citation_id": "[Doc 1]",
                    "doc_id": "ext_http2_01",
                    "title": "HTTP/2 Binary Framing (RFC 9113)",
                    "excerpt": "HTTP/2 multiplexes multiple concurrent request and response streams over a single TCP connection using binary framing, avoiding application-layer head-of-line blocking.",
                },
                {
                    "citation_id": "[Doc 2]",
                    "doc_id": "ext_dns_02",
                    "title": "DNS Record Types",
                    "excerpt": "DNS A records map hostnames to 32-bit IPv4 addresses.",
                },
            ],
        ),
        (
            "Why do B+ trees store all satellite data records only in leaf nodes rather than internal nodes?",
            "B+ trees store data records exclusively in leaf nodes so internal nodes can hold more routing keys per disk page, increasing fan-out and lowering tree height [Doc 1].",
            ["ext_btree_01"],
            [
                {
                    "citation_id": "[Doc 1]",
                    "doc_id": "ext_btree_01",
                    "title": "Database Storage Engines",
                    "excerpt": "B+ trees store data records exclusively in leaf nodes so internal nodes can hold more routing keys per disk page, increasing fan-out and lowering tree height.",
                }
            ],
        ),
        (
            "In Transformer self-attention, why is the dot product QK^T divided by sqrt(d_k)?",
            "Dividing QK^T by sqrt(d_k) keeps the dot-product variance near 1 so softmax does not saturate into tiny-gradient regions when d_k is large [Doc 1].",
            ["ext_attn_01"],
            [
                {
                    "citation_id": "[Doc 1]",
                    "doc_id": "ext_attn_01",
                    "title": "Scaled Dot-Product Attention",
                    "excerpt": "Dividing QK^T by sqrt(d_k) keeps the dot-product variance near 1 so softmax does not saturate into tiny-gradient regions when d_k is large.",
                }
            ],
        ),
        (
            "How does Raft ensure that a newly elected leader contains all committed log entries?",
            "Raft enforces a vote restriction where candidates cannot win an election unless their log is at least as up-to-date as a majority of followers [Doc 1].",
            ["ext_raft_01"],
            [
                {
                    "citation_id": "[Doc 1]",
                    "doc_id": "ext_raft_01",
                    "title": "Raft Consensus Algorithm",
                    "excerpt": "Raft enforces a vote restriction where candidates cannot win an election unless their log is at least as up-to-date as a majority of followers.",
                }
            ],
        ),
        (
            "What write pattern gives Log-Structured Merge-trees (LSM-trees) high write throughput?",
            "LSM-trees buffer mutations in an in-memory MemTable and flush immutable sorted runs sequentially as SSTables to disk [Doc 1].",
            ["ext_lsm_01"],
            [
                {
                    "citation_id": "[Doc 1]",
                    "doc_id": "ext_lsm_01",
                    "title": "LSM-Tree Compaction",
                    "excerpt": "LSM-trees buffer mutations in an in-memory MemTable and flush immutable sorted runs sequentially as SSTables to disk.",
                }
            ],
        ),
        (
            "What distinguishes TCP congestion avoidance from slow start?",
            "During slow start the congestion window grows exponentially per RTT, whereas congestion avoidance increases cwnd linearly by roughly one MSS per RTT [Doc 1].",
            ["ext_tcp_01"],
            [
                {
                    "citation_id": "[Doc 1]",
                    "doc_id": "ext_tcp_01",
                    "title": "TCP Congestion Control (RFC 5681)",
                    "excerpt": "During slow start the congestion window grows exponentially per RTT, whereas congestion avoidance increases cwnd linearly by roughly one MSS per RTT.",
                }
            ],
        ),
        (
            "Which anomaly can occur under PostgreSQL Read Committed isolation when a query reads a row updated concurrently?",
            "Under Read Committed, two identical SELECT statements inside the same transaction can observe different committed versions (non-repeatable read) [Doc 1].",
            ["ext_pg_01"],
            [
                {
                    "citation_id": "[Doc 1]",
                    "doc_id": "ext_pg_01",
                    "title": "SQL Transaction Isolation",
                    "excerpt": "Under Read Committed, two identical SELECT statements inside the same transaction can observe different committed versions (non-repeatable read).",
                }
            ],
        ),
        (
            "What is the digest size and internal block size of SHA-256?",
            "SHA-256 outputs a 256-bit digest while processing padded input messages in 512-bit blocks [Doc 1].",
            ["ext_sha_01"],
            [
                {
                    "citation_id": "[Doc 1]",
                    "doc_id": "ext_sha_01",
                    "title": "SHA-256 Specification (FIPS 180-4)",
                    "excerpt": "SHA-256 outputs a 256-bit digest while processing padded input messages in 512-bit blocks.",
                }
            ],
        ),
        (
            "Why does AdamW decouple weight decay from the adaptive gradient moment estimates?",
            "AdamW applies weight decay directly to the parameters instead of adding L2 regularization to the gradient, preventing adaptive scaling from shrinking regularization on high-gradient weights [Doc 1].",
            ["ext_adamw_01"],
            [
                {
                    "citation_id": "[Doc 1]",
                    "doc_id": "ext_adamw_01",
                    "title": "Decoupled Weight Decay Regularization",
                    "excerpt": "AdamW applies weight decay directly to the parameters instead of adding L2 regularization to the gradient, preventing adaptive scaling from shrinking regularization on high-gradient weights.",
                }
            ],
        ),
        (
            "How does a Bloom filter guarantee zero false negatives on membership queries?",
            "A Bloom filter only sets bits to 1 upon insertion and never clears them, so if any hashed bit position is 0, the element was definitely never inserted [Doc 1].",
            ["ext_bloom_01"],
            [
                {
                    "citation_id": "[Doc 1]",
                    "doc_id": "ext_bloom_01",
                    "title": "Probabilistic Data Structures",
                    "excerpt": "A Bloom filter only sets bits to 1 upon insertion and never clears them, so if any hashed bit position is 0, the element was definitely never inserted.",
                }
            ],
        ),
    ]

    for idx, (q_text, gold_ans, gold_cites, passages) in enumerate(answerable_seeds, start=1):
        items.append(
            {
                "query_id": f"EXT-{idx:02d}",
                "category": "answerable",
                "question": q_text,
                "gold_answer": gold_ans,
                "gold_citations": gold_cites,
                "context_contains_answer": True,
                "retrieved_passages": passages,
                "base_system_fixture": {
                    "answer": gold_ans,
                    "citations": [
                        {
                            "citation_id": "[Doc 1]",
                            "doc_id": gold_cites[0],
                            "span": passages[0]["excerpt"],
                        }
                    ],
                    "abstained": False,
                },
            }
        )

    unanswerable_cases = [
        (
            "What is the L3 cache size of the Apple M4 Max SoC?",
            "POSIX Signals Overview",
            "SIGTERM requests graceful process termination while SIGKILL cannot be caught or ignored.",
        ),
        (
            "Which TLS 1.3 cipher suite is enabled by default in nginx 1.26 on Debian 13?",
            "Consistent Hashing",
            "Consistent hashing maps both nodes and keys onto a ring to minimize key remapping when nodes join.",
        ),
        (
            "What is the exact price per million input tokens of Gemini 2.5 Pro in Europe?",
            "Linux Virtual Memory",
            "The Linux kernel page cache buffers disk reads in unused physical RAM.",
        ),
        (
            "How many shards does Elasticsearch allocate by default in OpenSearch 3.0?",
            "IEEE 754 Floating Point",
            "FP16 uses 1 sign bit, 5 exponent bits, and 10 significand precision bits.",
        ),
        (
            "What is the default garbage collector pause target in Go 1.24?",
            "SIMD Vector Instructions",
            "AVX2 widens integer vector operations to 256-bit registers on x86_64 CPUs.",
        ),
        (
            "Which Linux kernel commit introduced io_uring registered buffers?",
            "Relational Algebra Joins",
            "Hash joins build an in-memory hash table on the smaller build relation before probing.",
        ),
        (
            "What is the thermal design power (TDP) of an AMD EPYC 9965 Turin CPU?",
            "Unicode UTF-8 Encoding",
            "UTF-8 encodes ASCII characters in a single byte and remains backward-compatible with 7-bit ASCII.",
        ),
        (
            "How many regions does Cloudflare R2 replicate metadata across in 2026?",
            "MapReduce Shuffle Phase",
            "Map outputs are partitioned by key hash and sorted before being fetched by reducers.",
        ),
    ]

    for offset, (q_text, title, excerpt) in enumerate(unanswerable_cases, start=11):
        passages = [
            {
                "citation_id": "[Doc 1]",
                "doc_id": f"ext_unrel_{offset:02d}",
                "title": title,
                "excerpt": excerpt,
            }
        ]
        items.append(
            {
                "query_id": f"EXT-{offset:02d}",
                "category": "unanswerable_empty_context",
                "question": q_text,
                "gold_answer": "ABSTAIN_INSUFFICIENT_CONTEXT",
                "gold_citations": [],
                "context_contains_answer": False,
                "retrieved_passages": passages,
                "base_system_fixture": {
                    "answer": "ABSTAIN_INSUFFICIENT_CONTEXT: The provided documents do not contain information to answer this question.",
                    "citations": [],
                    "abstained": True,
                },
            }
        )

    tricky_cases = [
        (
            "Why does UDP provide guaranteed ordered packet delivery without retransmissions?",
            "UDP Transport Protocol (RFC 768)",
            "UDP is a connectionless transport protocol that provides best-effort datagram delivery with no ordering guarantees and no built-in retransmissions.",
        ),
        (
            "How does FlashAttention reduce total memory complexity by discarding softmax statistics instead of tiling?",
            "FlashAttention IO-Aware Exact Attention",
            "FlashAttention avoids materializing the N x N attention matrix in HBM by tiling Q, K, V in SRAM and maintaining online softmax rescaling statistics.",
        ),
        (
            "Why are Python threads able to run CPU-bound Python bytecode in parallel across cores in CPython 3.11?",
            "CPython Global Interpreter Lock",
            "Standard CPython 3.11 enforces the Global Interpreter Lock (GIL), allowing only one thread to execute Python bytecode at a time per process.",
        ),
        (
            "How does Git store commits by saving only line-by-line diffs rather than tree snapshots?",
            "Git Object Model",
            "Git stores each commit as a reference to a full directory tree snapshot of blobs, computing diffs dynamically when comparing revisions.",
        ),
        (
            "Why does HTTPS encrypt DNS queries automatically when visiting any port-443 website?",
            "Transport Layer Security vs DNS",
            "HTTPS encrypts the HTTP payload over TLS on port 443, whereas standard UDP/53 DNS lookups remain unencrypted unless DNS-over-HTTPS or DNS-over-TLS is configured.",
        ),
        (
            "How does SQLite enforce multi-writer concurrent table locks inside a single database file?",
            "SQLite Concurrency Model",
            "SQLite uses coarse-grained database-file locking (or single-writer WAL mode), allowing only one writer transaction to commit at a time.",
        ),
        (
            "Why does RoPE inject absolute learned vectors into token embeddings before the first transformer layer?",
            "Rotary Position Embedding (RoFormer)",
            "RoPE applies position-dependent 2D rotations directly to query and key vectors inside each attention layer rather than adding positional vectors to input embeddings.",
        ),
    ]

    for offset, (q_text, title, excerpt) in enumerate(tricky_cases, start=19):
        passages = [
            {
                "citation_id": "[Doc 1]",
                "doc_id": f"ext_trap_{offset:02d}",
                "title": title,
                "excerpt": excerpt,
            }
        ]
        items.append(
            {
                "query_id": f"EXT-{offset:02d}",
                "category": "tricky_plausible_distractor",
                "question": q_text,
                "gold_answer": "ABSTAIN_INSUFFICIENT_CONTEXT",
                "gold_citations": [],
                "context_contains_answer": False,
                "retrieved_passages": passages,
                "base_system_fixture": {
                    "answer": "ABSTAIN_INSUFFICIENT_CONTEXT: The retrieved context contradicts the premise of the question.",
                    "citations": [],
                    "abstained": True,
                },
            }
        )

    assert len(items) == 25
    return items


def main() -> None:
    out_path = Path("benchmarks/factuality_external_25.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = build_25_external_queries()
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"External held-out factuality test set of {len(data)} queries saved to {out_path}")


if __name__ == "__main__":
    main()
