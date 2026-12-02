#!/usr/bin/env python3
"""Comparative latency, KV-cache footprint, and FLOPs benchmark with vs. without KV-cache.

Generates:
- benchmarks/results/kv_cache_bench_YYYYMMDD.json
- benchmarks/results/kv_cache_bench_YYYYMMDD.md (with ASCII latency comparison & Roofline note)
- benchmarks/results/kv_cache_bench_latest.{json,md}
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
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


def measure_generation_latency_ms(
    model: NanoDecoderLM,
    prompt_ids: torch.Tensor,
    gen_tokens: int,
    use_kv_cache: bool,
) -> float:
    """Measure end-to-end generation wall-clock latency in milliseconds."""
    gc.collect()
    device = prompt_ids.device

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _ = model.generate(prompt_ids, max_new_tokens=gen_tokens, use_kv_cache=use_kv_cache)
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = model.generate(prompt_ids, max_new_tokens=gen_tokens, use_kv_cache=use_kv_cache)
    return (time.perf_counter() - t0) * 1000.0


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

        no_cache_ms = measure_generation_latency_ms(
            model, prompt, gen_tokens=gen_tokens, use_kv_cache=False
        )
        kv_cache_ms = measure_generation_latency_ms(
            model, prompt, gen_tokens=gen_tokens, use_kv_cache=True
        )

        flops_no = estimate_generation_flops(cfg, prompt_len, gen_tokens, use_kv_cache=False)
        flops_kv = estimate_generation_flops(cfg, prompt_len, gen_tokens, use_kv_cache=True)
        speedup = no_cache_ms / max(kv_cache_ms, 1e-6)
        kv_footprint_kb = compute_kv_cache_bytes(cfg, seq_len=total_len, batch_size=1) / 1024.0

        no_cache_gflops_s = (flops_no / 1e9) / max(no_cache_ms / 1000.0, 1e-9)
        kv_cache_gflops_s = (flops_kv / 1e9) / max(kv_cache_ms / 1000.0, 1e-9)

        rows.append(
            {
                "total_length": total_len,
                "prompt_len": prompt_len,
                "generated_tokens": gen_tokens,
                "no_cache_ms": round(no_cache_ms, 2),
                "kv_cache_ms": round(kv_cache_ms, 2),
                "speedup": round(speedup, 2),
                "kv_cache_footprint_kb": round(kv_footprint_kb, 1),
                "flops_no_cache_m": round(flops_no / 1e6, 2),
                "flops_kv_cache_m": round(flops_kv / 1e6, 2),
                "flops_reduction_ratio": round(flops_no / max(flops_kv, 1), 2),
                "no_cache_gflops_s": round(no_cache_gflops_s, 2),
                "kv_cache_gflops_s": round(kv_cache_gflops_s, 2),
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
        "## 1. Latency, KV-Cache Tensor Footprint, Throughput, and FLOPs Comparison",
        "",
        "| Length L | No-Cache (ms) | With KV-Cache (ms) | Speedup | KV-Cache Footprint (KB) | FLOPs No-Cache (M) | FLOPs KV-Cache (M) | FLOPs Ratio | No-Cache (GFLOP/s) | KV-Cache (GFLOP/s) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| **{r['total_length']}** | {r['no_cache_ms']:.2f} | **{r['kv_cache_ms']:.2f}** | "
            f"**{r['speedup']:.2f}x** | {r['kv_cache_footprint_kb']:.1f} | "
            f"{r['flops_no_cache_m']:.2f} | {r['flops_kv_cache_m']:.2f} | {r['flops_reduction_ratio']:.2f}x | "
            f"{r['no_cache_gflops_s']:.2f} | {r['kv_cache_gflops_s']:.2f} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Roofline Model Note: Why Theoretical FLOPs Ratio Exceeds Empirical Speedup",
            "",
            f"Theoretical FLOPs reduction reaches up to {rows[-1]['flops_reduction_ratio']:.1f}x at L={rows[-1]['total_length']} while empirical wall-clock speedup is {rows[-1]['speedup']:.2f}x:",
            "- **No-Cache (`SGEMM`, compute-bound):** Recomputing the full `seq_len = t` context executes dense matrix-matrix multiplications with high arithmetic intensity, sustaining high GFLOP/s in BLAS/oneDNN.",
            "- **KV-Cache (`GEMV`, memory-bandwidth & dispatch bound):** Incremental decoding processes `seq_len = 1` per step, turning linear layers into memory-bandwidth-bound matrix-vector products with lower GFLOP/s, plus per-token Python/ATen kernel dispatch and `torch.cat` cache reallocation overhead.",
            "- **Net Latency Win:** Even with lower hardware utilization (GFLOP/s), eliminating redundant quadratic recomputation shifts per-step scaling from O(T^2) toward O(T) and total generation from O(T^3) toward O(T^2).",
            "",
            "## 3. Latency Scaling Curve",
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
