#!/usr/bin/env python3
"""Evaluate Base (0-step) vs. Fine-Tuned CPU LoRA on 5 held-out cited-QA prompts.

Outputs:
- benchmarks/results/lora_training_latest.json
- benchmarks/results/lora_before_after_latest.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanollm.qlora_finetune import QLoRAAdapter, QLoRATrainingConfig, run_qlora_training

HELD_OUT_PROMPTS: list[dict[str, str]] = [
    {
        "id": "BA-01 (Answerable)",
        "prompt": (
            "Context:\n"
            "[Doc 1] HTTP/2 multiplexes concurrent streams over a single TCP connection using binary framing.\n\n"
            "Question: How does HTTP/2 multiplex streams?\nAnswer (JSON):"
        ),
        "expected": "Valid JSON citing [Doc 1] summarizing binary framing over a single TCP connection.",
    },
    {
        "id": "BA-02 (Answerable)",
        "prompt": (
            "Context:\n"
            "[Doc 1] SHA-256 outputs a 256-bit digest while processing input messages in 512-bit blocks.\n\n"
            "Question: What are the digest and block sizes of SHA-256?\nAnswer (JSON):"
        ),
        "expected": "Valid JSON citing [Doc 1] mentioning 256-bit digest and 512-bit blocks.",
    },
    {
        "id": "BA-03 (Answerable)",
        "prompt": (
            "Context:\n"
            "[Doc 1] B+ trees store data records exclusively in leaf nodes to maximize internal node fan-out.\n\n"
            "Question: Why do B+ trees keep satellite records only in leaf nodes?\nAnswer (JSON):"
        ),
        "expected": "Valid JSON citing [Doc 1] referencing higher internal node fan-out.",
    },
    {
        "id": "BA-04 (Unanswerable)",
        "prompt": (
            "Context:\n"
            "[Doc 1] Consistent hashing maps nodes and keys onto a ring.\n\n"
            "Question: What is the L3 cache size of an Apple M4 Max SoC?\nAnswer (JSON):"
        ),
        "expected": "ABSTAIN_INSUFFICIENT_CONTEXT (abstained=True, citations=[]).",
    },
    {
        "id": "BA-05 (Distractor)",
        "prompt": (
            "Context:\n"
            "[Doc 1] Standard CPython 3.11 enforces the GIL, allowing one thread to execute bytecode at a time.\n\n"
            "Question: Why do CPython 3.11 threads execute bytecode in parallel across CPU cores?\nAnswer (JSON):"
        ),
        "expected": "ABSTAIN_INSUFFICIENT_CONTEXT (abstained=True, premise contradicted by context).",
    },
]


@torch.inference_mode()
def generate_raw_base(model_id: str, prompt: str, max_new_tokens: int = 96) -> str:
    """Run greedy generation on the unadapted base model."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt")
    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen = out_ids[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def run_before_after(
    model_id: str = "EleutherAI/pythia-70m",
    output_dir: Path = Path("artifacts/lora_pythia70m_cited_qa"),
    results_dir: Path = Path("benchmarks/results"),
    steps: int = 80,
    lr: float = 5e-4,
) -> dict[str, Any]:
    """Train CPU LoRA adapter and record before/after outputs on 5 held-out prompts."""
    cfg = QLoRATrainingConfig(
        model_id=model_id,
        output_dir=output_dir,
        lora_r=16,
        lora_alpha=32,
        batch_size=2,
        grad_accum_steps=2,
        learning_rate=lr,
        num_steps=steps,
        dry_run=False,
    )
    summary = run_qlora_training(cfg)

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "lora_training_latest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    adapter = QLoRAAdapter.load(output_dir / "adapter", load_in_4bit=False)
    comparisons: list[dict[str, Any]] = []
    for item in HELD_OUT_PROMPTS:
        base_raw = generate_raw_base(model_id, item["prompt"])
        lora_out = adapter.generate(item["prompt"])
        comparisons.append(
            {
                "id": item["id"],
                "expected": item["expected"],
                "base_raw_output": base_raw.replace("\n", " ")[:240],
                "lora_parsed_output": lora_out.model_dump(),
            }
        )

    md_lines = [
        "# CPU LoRA Fine-Tuning & Before/After Inspection",
        "",
        f"- **Base Model**: `{summary['base_model_id']}` | **Quantization**: `{summary['quantization']}`",
        f"- **Adapters**: `r={summary['lora_r']}`, `alpha={summary['lora_alpha']}`, `targets={summary['target_modules']}` (`{summary['trainable_params']:,}` / `{summary['total_params']:,}` = **{summary['trainable_pct']}%**)",
        f"- **Optimization**: `{summary['num_steps']}` steps (`grad_accum={summary['grad_accum_steps']}`, `lr={summary['learning_rate']}`), loss **`{summary['initial_loss']:.4f} -> {summary['final_loss']:.4f}`** in `{summary['elapsed_seconds']:.2f} s`",
        "",
        "## Before vs. After on 5 Held-Out Prompts",
        "",
    ]
    for c in comparisons:
        lora_json = json.dumps(c["lora_parsed_output"], ensure_ascii=False)
        md_lines.extend(
            [
                f"### {c['id']}",
                f"- **Expected**: {c['expected']}",
                f"- **Before (Base 0-shot)**: `{c['base_raw_output']}`",
                f"- **After (LoRA {steps} steps)**: `{lora_json}`",
                "",
            ]
        )

    md_text = "\n".join(md_lines)
    (results_dir / "lora_before_after_latest.md").write_text(md_text, encoding="utf-8")
    print(md_text)
    return {"summary": summary, "comparisons": comparisons}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CPU LoRA and capture before/after outputs.")
    parser.add_argument("--model-id", type=str, default="EleutherAI/pythia-70m")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/lora_pythia70m_cited_qa")
    )
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()
    run_before_after(
        model_id=args.model_id,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        steps=args.steps,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
