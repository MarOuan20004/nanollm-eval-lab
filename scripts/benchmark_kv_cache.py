#!/usr/bin/env python3
"""Comparative latency, memory, and FLOPs benchmark with vs. without incremental KV-cache.

Generates:
- benchmarks/results/kv_cache_bench_YYYYMMDD.json
- benchmarks/results/kv_cache_bench_YYYYMMDD.md (with ASCII latency comparison)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from nanollm.model import NanoDecoderLM, NanoLLMConfig


def estimate_generation_flops(
    cfg: NanoLLMConfig,
    prompt_len: int,
    gen_tokens: int,
    use_kv_cache: bool,
) -> int:
    """Analytically estimate FLOPs (2 * MACs) for linear projections and self-attention."""
    d = cfg.d_model
    d_ff = cfg.resolved_d_ff()
    n_layers = cfg.n_layers
    vocab = cfg.vocab_size

    # Per-token projection FLOPs: Q,K,V,O (4 * 2 * d^2) + SwiGLU (3 * 2 * d * d_ff) + lm_head (2 * d * V)
    per_token_proj_flops = n_layers * (8 * d * d + 6 * d * d_ff) + 2 * d * vocab

    total_flops = 0
    for step in range(gen_tokens):
        cur_t = prompt_len + step
        if use_kv_cache:
            if step == 0:
                # Prefill on prompt_len tokens
                proj = prompt_len * per_token_proj_flops
                attn = n_layers * 4 * (prompt_len**2) * d
            else:
                # Incremental step: single token projected, attention over cur_t keys
                proj = 1 * per_token_proj_flops
                attn = n_layers * 4 * cur_t * d
        else:
            # Without cache: full recomputation over sequence of length cur_t
            proj = cur_t * per_token_proj_flops
            attn = n_layers * 4 * (cur_t**2) * d
        total_flops += proj + attn

    return int(total_flops)


def compute_kv_cache_bytes(cfg: NanoLLMConfig, seq_len: int, batch_size: int = 1) -> int:
    """Compute exact memory footprint (in bytes) of cached K and V tensors (FP32)."""
    # 2 tensors (K, V) * n_layers * batch_size * seq_len * d_model * 4 bytes (float32)
    return 2 * cfg.n_layers * batch_size * seq_len * cfg.d_model * 4


def measure_generation_run(
    model: NanoDecoderLM,
    prompt_ids: torch.Tensor,
    gen_tokens: int,
    use_kv_cache: bool,
) -> tuple[float, float]:
    """Measure generation latency (ms) and peak memory footprint (KB)."""
    gc.collect()
    device = prompt_ids.device

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _ = model.generate(prompt_ids, max_new_tokens=gen_tokens, use_kv_cache=use_kv_cache)
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_kb = torch.cuda.max_memory_allocated(device) / 1024.0
        return elapsed_ms, peak_kb

    tracemalloc.start()
    t0 = time.perf_counter()
    _ = model.generate(prompt_ids, max_new_tokens=gen_tokens, use_kv_cache=use_kv_cache)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, py_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_len = prompt_ids.size(1) + gen_tokens
    kv_bytes = compute_kv_cache_bytes(model.cfg, seq_len=total_len) if use_kv_cache else 0
    peak_kb = (py_peak_bytes + kv_bytes) / 1024.0
    return elapsed_ms, peak_kb


def render_ascii_speedup_chart(rows: list[dict[str, Any]]) -> str:
    """Generate comparative ASCII latency bar chart (No-Cache vs. KV-Cache)."""
    max_ms = max(max(r["no_cache_ms"], r["kv_cache_ms"]) for r in rows) or 1.0
    bar_width = 40
    lines = [
        "```text",
        "Generation Latency Scaling (ms) : [###] No-Cache vs [===] With KV-Cache",
        "-----------------------------------------------------------------------",
    ]
    for r in rows:
        len_lbl = f"L={r['total_length']:4d}"
        w_no = max(1, round((r["no_cache_ms"] / max_ms) * bar_width))
        w_kv = max(1, round((r["kv_cache_ms"] / max_ms) * bar_width))
        lines.append(f"{len_lbl} | No-Cache : {'#' * w_no:<40} {r['no_cache_ms']:8.1f} ms")
        lines.append(
            f"       | KV-Cache : {'=' * w_kv:<40} {r['kv_cache_ms']:8.1f} ms ({r['speedup']:.2f}x)"
        )
    lines.append("```")
    return "\n".join(lines)


def run_kv_benchmark(
    lengths: list[int] | None = None,
    prompt_len: int = 16,
    results_dir: Path = Path("benchmarks/results"),
) -> dict[str, Any]:
    """Execute KV-cache benchmark across requested sequence lengths L."""
    target_lengths = lengths or [64, 128, 256, 512, 1024]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = NanoLLMConfig(
        vocab_size=2048,
        d_model=256,
        n_heads=8,
        n_layers=4,
        max_seq_len=max(target_lengths) + 64,
        dropout=0.0,
    )
    torch.manual_seed(42)
    model = NanoDecoderLM(cfg).to(device)
    model.eval()

    # Short warm-up pass
    warm_prompt = torch.randint(0, cfg.vocab_size, (1, 8), device=device)
    _ = model.generate(warm_prompt, max_new_tokens=8, use_kv_cache=True)
    _ = model.generate(warm_prompt, max_new_tokens=8, use_kv_cache=False)

    rows: list[dict[str, Any]] = []
    for total_len in target_lengths:
        gen_tokens = max(1, total_len - prompt_len)
        prompt = torch.randint(0, cfg.vocab_size, (1, prompt_len), device=device)

        no_cache_ms, no_cache_kb = measure_generation_run(
            model, prompt, gen_tokens=gen_tokens, use_kv_cache=False
        )
        kv_cache_ms, kv_cache_kb = measure_generation_run(
            model, prompt, gen_tokens=gen_tokens, use_kv_cache=True
        )

        flops_no = estimate_generation_flops(cfg, prompt_len, gen_tokens, use_kv_cache=False)
        flops_kv = estimate_generation_flops(cfg, prompt_len, gen_tokens, use_kv_cache=True)
        speedup = no_cache_ms / max(kv_cache_ms, 1e-6)

        rows.append(
            {
                "total_length": total_len,
                "prompt_len": prompt_len,
                "generated_tokens": gen_tokens,
                "no_cache_ms": round(no_cache_ms, 2),
                "kv_cache_ms": round(kv_cache_ms, 2),
                "speedup": round(speedup, 2),
                "no_cache_peak_kb": round(no_cache_kb, 1),
                "kv_cache_peak_kb": round(kv_cache_kb, 1),
                "flops_no_cache_m": round(flops_no / 1e6, 2),
                "flops_kv_cache_m": round(flops_kv / 1e6, 2),
                "flops_reduction_ratio": round(flops_no / max(flops_kv, 1), 2),
            }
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
        "model_config": {
            "vocab_size": cfg.vocab_size,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "n_layers": cfg.n_layers,
        },
        "results": rows,
    }

    md_lines = [
        f"# PyTorch Decoder-Only KV-Cache Benchmark ({date_ymd})",
        "",
        f"- **Hardware**: `{report['hardware']['device']}` ({report['hardware']['cpu']}, `{report['hardware']['logical_cores']}` cores, PyTorch `{torch.__version__}`)",
        f"- **Architecture**: `n_layers={cfg.n_layers}`, `d_model={cfg.d_model}`, `n_heads={cfg.n_heads}` (RoPE + RMSNorm + SwiGLU)",
        "",
        "## 1. Latency, Memory, and Theoretical FLOPs Comparison",
        "",
        "| Length L | No-Cache (ms) | With KV-Cache (ms) | Speedup | Peak RAM No-Cache (KB) | Peak RAM KV-Cache (KB) | FLOPs No-Cache (M) | FLOPs KV-Cache (M) | FLOPs Ratio |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| **{r['total_length']}** | {r['no_cache_ms']:.2f} | **{r['kv_cache_ms']:.2f}** | "
            f"**{r['speedup']:.2f}x** | {r['no_cache_peak_kb']:.1f} | {r['kv_cache_peak_kb']:.1f} | "
            f"{r['flops_no_cache_m']:.2f} | {r['flops_kv_cache_m']:.2f} | {r['flops_reduction_ratio']:.2f}x |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Latency Scaling Curve",
            "",
            render_ascii_speedup_chart(rows),
        ]
    )
    md_text = "\n".join(md_lines) + "\n"

    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"kv_cache_bench_{date_ymd}.json"
    md_path = results_dir / f"kv_cache_bench_{date_ymd}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    (results_dir / "kv_cache_bench_latest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (results_dir / "kv_cache_bench_latest.md").write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Benchmark reports saved: {json_path} and {md_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Decoder-only KV-Cache generation benchmark.")
    parser.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        default=[64, 128, 256, 512, 1024],
    )
    parser.add_argument("--prompt-len", type=int, default=16)
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()
    run_kv_benchmark(
        lengths=args.lengths,
        prompt_len=args.prompt_len,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
