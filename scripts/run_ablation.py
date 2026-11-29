#!/usr/bin/env python3
"""Controlled parameter-matched architectural ablation study on TinyStories.

Compares 5 configurations with identical seed, BPE tokenizer, dataset split, and training budget:
1. RoPE + RMSNorm + SwiGLU (baseline modern stack)
2. Sinusoidal + RMSNorm + SwiGLU (ADR-001 ablation)
3. No-PE + RMSNorm + SwiGLU (ADR-001 ablation)
4. RoPE + LayerNorm + SwiGLU (ADR-002 ablation)
5. RoPE + RMSNorm + GELU (parameter-matched d_ff = 4*d_model, ADR-003 ablation)

Outputs: benchmarks/results/ablation_YYYYMMDD.{json,md} & ablation_latest.{json,md}
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from nanollm.model import NanoDecoderLM, NanoLLMConfig  # noqa: E402
from scripts.train_nano import (  # noqa: E402
    encode_file_to_tensor,
    evaluate_validation,
    prepare_text_corpus,
    sample_batch,
    train_or_load_bpe_tokenizer,
)


def run_ablation_suite(
    steps: int = 300,
    d_model: int = 192,
    n_heads: int = 6,
    n_layers: int = 4,
    seq_len: int = 128,
    batch_size: int = 16,
    vocab_size: int = 1024,
    lr: float = 1e-3,
    seed: int = 42,
    data_dir: Path = Path("artifacts/data"),
    tokenizer_path: Path = Path("artifacts/nano_tinystories/tokenizer.json"),
    results_dir: Path = Path("benchmarks/results"),
) -> dict[str, Any]:
    """Train and evaluate 5 parameter-matched architectural variants on held-out TinyStories."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_path, val_path = prepare_text_corpus("tinystories", data_dir=data_dir)
    tokenizer = train_or_load_bpe_tokenizer(train_path, tokenizer_path, vocab_size=vocab_size)
    train_stream = encode_file_to_tensor(train_path, tokenizer)
    val_stream = encode_file_to_tensor(val_path, tokenizer)

    variants: list[
        tuple[
            str,
            Literal["rope", "sinusoidal", "none"],
            Literal["rmsnorm", "layernorm"],
            Literal["swiglu", "gelu"],
        ]
    ] = [
        ("RoPE + RMSNorm + SwiGLU (Baseline)", "rope", "rmsnorm", "swiglu"),
        ("Sinusoidal + RMSNorm + SwiGLU (ADR-001)", "sinusoidal", "rmsnorm", "swiglu"),
        ("No-PE + RMSNorm + SwiGLU (ADR-001)", "none", "rmsnorm", "swiglu"),
        ("RoPE + LayerNorm + SwiGLU (ADR-002)", "rope", "layernorm", "swiglu"),
        ("RoPE + RMSNorm + GELU (ADR-003)", "rope", "rmsnorm", "gelu"),
    ]

    rows: list[dict[str, Any]] = []
    baseline_ppl: float | None = None

    for name, pos_enc, norm_t, mlp_t in variants:
        torch.manual_seed(seed)
        cfg = NanoLLMConfig(
            vocab_size=tokenizer.get_vocab_size(),
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            max_seq_len=max(seq_len * 2, 512),
            dropout=0.05,
            pos_encoding=pos_enc,
            norm_type=norm_t,
            mlp_type=mlp_t,
        )
        model = NanoDecoderLM(cfg).to(device)
        params = model.count_parameters()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        rng = torch.Generator().manual_seed(seed)
        warmup = max(1, min(30, steps // 10))

        t0 = time.perf_counter()
        model.train()
        final_train_loss = 0.0
        for step in range(1, steps + 1):
            if step <= warmup:
                cur_lr = lr * (step / float(warmup))
            else:
                prog = (step - warmup) / float(max(steps - warmup, 1))
                cur_lr = lr * (
                    0.1 + 0.9 * 0.5 * (1.0 + float(torch.cos(torch.tensor(3.14159265 * prog))))
                )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            batch = sample_batch(train_stream, batch_size, seq_len, rng=rng, device=device)
            _, loss, _ = model(batch, targets=batch)
            assert loss is not None
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            final_train_loss = float(loss.item())

        elapsed_s = time.perf_counter() - t0
        ms_per_step = (elapsed_s * 1000.0) / float(steps)
        val_loss, val_ppl = evaluate_validation(
            model, val_stream, batch_size=batch_size, seq_len=seq_len, num_batches=16, device=device
        )

        if baseline_ppl is None:
            baseline_ppl = val_ppl
        delta_ppl = val_ppl - baseline_ppl

        rows.append(
            {
                "variant": name,
                "pos_encoding": pos_enc,
                "norm_type": norm_t,
                "mlp_type": mlp_t,
                "params": params,
                "final_train_loss": round(final_train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_perplexity": round(val_ppl, 2),
                "delta_ppl_vs_baseline": round(delta_ppl, 2),
                "ms_per_step": round(ms_per_step, 1),
                "elapsed_seconds": round(elapsed_s, 2),
            }
        )
        print(
            f"[ablation] {name}: params={params:,} | val_loss={val_loss:.4f} | "
            f"val_ppl={val_ppl:.2f} ({delta_ppl:+.2f}) | {ms_per_step:.1f} ms/step"
        )

    now_utc = datetime.now(UTC)
    date_ymd = now_utc.strftime("%Y%m%d")
    report: dict[str, Any] = {
        "timestamp_utc": now_utc.isoformat(),
        "date_ymd": date_ymd,
        "hardware": {
            "device": str(device),
            "cpu": platform.processor() or platform.machine(),
            "logical_cores": os.cpu_count(),
            "torch_version": torch.__version__,
        },
        "protocol": {
            "dataset": "tinystories (validation split partitioned 4000 train / 400 val)",
            "steps": steps,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "vocab_size": vocab_size,
            "seed": seed,
        },
        "results": rows,
    }

    md_lines = [
        f"# Architectural Ablation Study on TinyStories ({date_ymd})",
        "",
        f"- **Protocol**: `steps={steps}`, `d_model={d_model}`, `n_heads={n_heads}`, `n_layers={n_layers}`, `seq_len={seq_len}`, `batch_size={batch_size}`, `vocab={vocab_size}`, `seed={seed}`",
        f"- **Hardware**: `{report['hardware']['device']}` ({report['hardware']['cpu']}, `{report['hardware']['logical_cores']}` cores)",
        "",
        "| Variant | Params | Train Loss | Val Loss | Val Perplexity | Delta PPL vs Baseline | ms / step |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        delta_str = (
            "0.00 (ref)"
            if r["delta_ppl_vs_baseline"] == 0.0
            else f"{r['delta_ppl_vs_baseline']:+.2f}"
        )
        md_lines.append(
            f"| **{r['variant']}** | {r['params']:,} | {r['final_train_loss']:.4f} | "
            f"{r['val_loss']:.4f} | **{r['val_perplexity']:.2f}** | {delta_str} | {r['ms_per_step']:.1f} |"
        )

    md_text = "\n".join(md_lines) + "\n"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"ablation_{date_ymd}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (results_dir / f"ablation_{date_ymd}.md").write_text(md_text, encoding="utf-8")
    (results_dir / "ablation_latest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (results_dir / "ablation_latest.md").write_text(md_text, encoding="utf-8")
    print(f"Saved ablation report to {results_dir / 'ablation_latest.md'}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run architectural ablations on TinyStories.")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()
    run_ablation_suite(steps=args.steps, results_dir=args.results_dir)


if __name__ == "__main__":
    main()
