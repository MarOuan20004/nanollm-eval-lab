#!/usr/bin/env python3
"""Comparative factuality evaluation harness: Base Zero-Shot vs. QLoRA Fine-Tuned.

Usage:
    python3 scripts/evaluate_factuality.py --client-mode mock
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from nanollm.factuality_eval import (
    NLIGroundednessEvaluator,
    SingleExampleFactualityReport,
    evaluate_abstention,
    evaluate_citations,
)
from nanollm.qlora_finetune import (
    QLoRAAdapter,
    QLoRATrainingConfig,
    run_qlora_training,
)
from nanollm.tensor_rag_client import (
    CitationClaim,
    RetrievedPassage,
    TensorRAGClient,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("evaluate_factuality")


def format_prompt_for_qlora(question: str, passages: list[RetrievedPassage]) -> str:
    """Build grounded prompt adhering to instruction-tuning format."""
    ctx_lines = [f"{p.citation_id} {p.title}: {p.excerpt}".strip() for p in passages]
    ctx_block = "\n".join(ctx_lines)
    return f"Context:\n{ctx_block}\n\nQuestion: {question}\nAnswer (JSON):"


def aggregate_reports(reports: list[SingleExampleFactualityReport]) -> dict[str, Any]:
    """Aggregate overall and per-category factuality metrics."""
    cit_p = [r.citations.citation_precision for r in reports]
    cit_r = [r.citations.citation_recall for r in reports]
    cit_f1 = [r.citations.citation_f1 for r in reports]
    abs_acc = [1.0 if r.abstention_correct else 0.0 for r in reports]

    answered_reports = [
        r for r in reports if not r.abstained and r.groundedness.total_sentences > 0
    ]
    g_answered = (
        [r.groundedness.groundedness_score for r in answered_reports] if answered_reports else [0.0]
    )
    g_all = [r.groundedness.groundedness_score for r in reports]
    total_contradicted = sum(r.groundedness.contradicted_sentences for r in reports)
    total_entailed = sum(r.groundedness.entailed_sentences for r in reports)

    by_category: dict[str, dict[str, float]] = {}
    for cat in ("answerable", "unanswerable_empty_context", "tricky_plausible_distractor"):
        sub = [r for r in reports if r.category == cat]
        if not sub:
            continue
        by_category[cat] = {
            "count": float(len(sub)),
            "citation_f1": round(float(np.mean([x.citations.citation_f1 for x in sub])), 4),
            "groundedness_score": round(
                float(np.mean([x.groundedness.groundedness_score for x in sub])), 4
            ),
            "abstention_accuracy": round(
                float(np.mean([1.0 if x.abstention_correct else 0.0 for x in sub])), 4
            ),
        }

    return {
        "num_queries": len(reports),
        "citation_precision": round(float(np.mean(cit_p)), 4),
        "citation_recall": round(float(np.mean(cit_r)), 4),
        "citation_f1": round(float(np.mean(cit_f1)), 4),
        "groundedness_score_all": round(float(np.mean(g_all)), 4),
        "groundedness_score_answered": round(float(np.mean(g_answered)), 4),
        "total_entailed_sentences": int(total_entailed),
        "total_contradicted_sentences": int(total_contradicted),
        "abstention_accuracy": round(float(np.mean(abs_acc)), 4),
        "by_category": by_category,
    }


def run_factuality_benchmark(
    test_set_path: Path = Path("benchmarks/factuality_test_set_50.json"),
    client_mode: Literal["live", "mock"] = "mock",
    tensor_rag_url: str = "http://localhost:8000",
    adapter_dir: Path = Path("artifacts/qlora_qwen25_cited_qa/adapter"),
    results_dir: Path = Path("benchmarks/results"),
) -> dict[str, Any]:
    """Execute complete comparative evaluation across all 50 test queries."""
    t_start = time.perf_counter()
    if not test_set_path.is_file():
        from scripts.generate_factuality_test_set import main as gen_main

        gen_main()

    dataset: list[dict[str, Any]] = json.loads(test_set_path.read_text(encoding="utf-8"))
    rag_client = TensorRAGClient.from_test_set_file(
        test_set_path=test_set_path,
        mode=client_mode,
        base_url=tensor_rag_url,
    )
    nli_eval = NLIGroundednessEvaluator()

    # Load fine-tuned QLoRA adapter (or trigger local dry-run initialization)
    if not adapter_dir.is_dir():
        logger.info("Adapter not found in '%s'. Initializing local dry-run adapter...", adapter_dir)
        run_qlora_training(QLoRATrainingConfig(output_dir=adapter_dir.parent, dry_run=True))
    qlora_adapter = QLoRAAdapter.load(adapter_dir=adapter_dir, load_in_4bit=False)

    base_reports: list[SingleExampleFactualityReport] = []
    qlora_reports: list[SingleExampleFactualityReport] = []
    failure_cases: list[dict[str, Any]] = []

    for item in dataset:
        qid = str(item["query_id"])
        cat = str(item["category"])
        question = str(item["question"])
        gold_cites = list(item.get("gold_citations", []))
        ctx_has_ans = bool(item["context_contains_answer"])

        # 1. Evaluate Base system (TensorRAG-Engine baseline)
        base_res = rag_client.query_stream_sync(question)
        passages = base_res.retrieved_passages
        base_cit_m = evaluate_citations(base_res.citations, gold_cites, passages)
        base_nli_m = nli_eval.evaluate_answer(
            base_res.answer, passages, abstained=base_res.abstained
        )
        base_abs_ok = evaluate_abstention(base_res.abstained, ctx_has_ans)

        base_rep = SingleExampleFactualityReport(
            query_id=qid,
            category=cat,
            question=question,
            context_contains_answer=ctx_has_ans,
            abstained=base_res.abstained,
            abstention_correct=base_abs_ok,
            citations=base_cit_m,
            groundedness=base_nli_m,
        )
        base_reports.append(base_rep)

        if (
            not base_abs_ok
            or base_cit_m.invalid_hallucinated_ids
            or base_nli_m.contradicted_sentences > 0
        ) and len(failure_cases) < 5:
            failure_cases.append(
                {
                    "query_id": qid,
                    "category": cat,
                    "question": question,
                    "base_answer": base_res.answer,
                    "invalid_citations": base_cit_m.invalid_hallucinated_ids,
                    "contradicted_sentences": base_nli_m.contradicted_sentences,
                    "abstention_correct": base_abs_ok,
                }
            )

        # 2. Evaluate QLoRA fine-tuned adapter on identical retrieved passages
        prompt_qlora = format_prompt_for_qlora(question, passages)
        qlora_out = qlora_adapter.generate(prompt_qlora)

        by_cid = {p.citation_id: p for p in passages}
        qlora_claims: list[CitationClaim] = []
        for c_str in qlora_out.citations:
            matched = by_cid.get(c_str)
            qlora_claims.append(
                CitationClaim(
                    citation_id=c_str,
                    doc_id=matched.doc_id if matched else c_str,
                    span=matched.excerpt if matched else None,
                )
            )

        qlora_cit_m = evaluate_citations(qlora_claims, gold_cites, passages)
        qlora_nli_m = nli_eval.evaluate_answer(
            qlora_out.answer, passages, abstained=qlora_out.abstained
        )
        qlora_abs_ok = evaluate_abstention(qlora_out.abstained, ctx_has_ans)

        qlora_reports.append(
            SingleExampleFactualityReport(
                query_id=qid,
                category=cat,
                question=question,
                context_contains_answer=ctx_has_ans,
                abstained=qlora_out.abstained,
                abstention_correct=qlora_abs_ok,
                citations=qlora_cit_m,
                groundedness=qlora_nli_m,
            )
        )

    base_summary = aggregate_reports(base_reports)
    qlora_summary = aggregate_reports(qlora_reports)
    elapsed_sec = round(time.perf_counter() - t_start, 2)

    now_utc = datetime.now(UTC)
    date_ymd = now_utc.strftime("%Y%m%d")

    deltas = {
        "citation_precision_delta": round(
            qlora_summary["citation_precision"] - base_summary["citation_precision"], 4
        ),
        "citation_recall_delta": round(
            qlora_summary["citation_recall"] - base_summary["citation_recall"], 4
        ),
        "citation_f1_delta": round(qlora_summary["citation_f1"] - base_summary["citation_f1"], 4),
        "groundedness_all_delta": round(
            qlora_summary["groundedness_score_all"] - base_summary["groundedness_score_all"], 4
        ),
        "abstention_accuracy_delta": round(
            qlora_summary["abstention_accuracy"] - base_summary["abstention_accuracy"], 4
        ),
    }

    full_report: dict[str, Any] = {
        "timestamp_utc": now_utc.isoformat(),
        "date_ymd": date_ymd,
        "client_mode": client_mode,
        "nli_model_id": nli_eval.model_id,
        "elapsed_seconds": elapsed_sec,
        "base_summary": base_summary,
        "qlora_summary": qlora_summary,
        "deltas_qlora_minus_base": deltas,
        "detected_failure_cases": failure_cases,
    }

    md_lines = [
        f"# Factuality Evaluation Report: Base vs. QLoRA — {date_ymd}",
        "",
        f"- **TensorRAG client mode**: `{client_mode}` | **NLI Model**: `{nli_eval.model_id}` | **Elapsed**: `{elapsed_sec:.2f} s`",
        "",
        "## 1. Global Performance Comparison (50 Queries)",
        "",
        "| Metric | TensorRAG Base | QLoRA Adapted | Delta (QLoRA - Base) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Citation Precision** | {base_summary['citation_precision']:.4f} | {qlora_summary['citation_precision']:.4f} | {deltas['citation_precision_delta']:+.4f} |",
        f"| **Citation Recall** | {base_summary['citation_recall']:.4f} | {qlora_summary['citation_recall']:.4f} | {deltas['citation_recall_delta']:+.4f} |",
        f"| **Citation F1** | {base_summary['citation_f1']:.4f} | {qlora_summary['citation_f1']:.4f} | {deltas['citation_f1_delta']:+.4f} |",
        f"| **NLI Groundedness (Global)** | {base_summary['groundedness_score_all']:.4f} | {qlora_summary['groundedness_score_all']:.4f} | {deltas['groundedness_all_delta']:+.4f} |",
        f"| **NLI Groundedness (Answered)** | {base_summary['groundedness_score_answered']:.4f} | {qlora_summary['groundedness_score_answered']:.4f} | {qlora_summary['groundedness_score_answered'] - base_summary['groundedness_score_answered']:+.4f} |",
        f"| **Contradicted Sentences (Total)** | {base_summary['total_contradicted_sentences']} | {qlora_summary['total_contradicted_sentences']} | {qlora_summary['total_contradicted_sentences'] - base_summary['total_contradicted_sentences']:+d} |",
        f"| **Abstention Accuracy** | {base_summary['abstention_accuracy']:.4f} | {qlora_summary['abstention_accuracy']:.4f} | {deltas['abstention_accuracy_delta']:+.4f} |",
        "",
        "## 2. Failure Cases Observed on Base System",
        "",
    ]
    for fc in failure_cases:
        md_lines.append(
            f"- **`{fc['query_id']}` ({fc['category']})** : *{fc['question']}* -> "
            f"`invalid_citations={fc['invalid_citations']}`, "
            f"`contradicted={fc['contradicted_sentences']}`, "
            f"`abstention_ok={fc['abstention_correct']}`"
        )

    md_text = "\n".join(md_lines) + "\n"

    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"factuality_eval_{date_ymd}.json"
    md_path = results_dir / f"factuality_eval_{date_ymd}.md"
    json_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    (results_dir / "factuality_eval_latest.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (results_dir / "factuality_eval_latest.md").write_text(md_text, encoding="utf-8")

    print(md_text)
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Factuality evaluation harness: Base vs. QLoRA.")
    parser.add_argument(
        "--test-set", type=Path, default=Path("benchmarks/factuality_test_set_50.json")
    )
    parser.add_argument("--client-mode", choices=["live", "mock"], default="mock")
    parser.add_argument("--tensor-rag-url", type=str, default="http://localhost:8000")
    parser.add_argument(
        "--adapter-dir", type=Path, default=Path("artifacts/qlora_qwen25_cited_qa/adapter")
    )
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()

    run_factuality_benchmark(
        test_set_path=args.test_set,
        client_mode=args.client_mode,
        tensor_rag_url=args.tensor_rag_url,
        adapter_dir=args.adapter_dir,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
