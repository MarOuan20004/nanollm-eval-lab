#!/usr/bin/env python3
"""Text generation CLI for a trained NanoDecoderLM checkpoint."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from nanollm.model import NanoDecoderLM, NanoLLMConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained NanoDecoderLM.")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/nano_tinystories/checkpoint.pt")
    )
    parser.add_argument(
        "--tokenizer", type=Path, default=Path("artifacts/nano_tinystories/tokenizer.json")
    )
    parser.add_argument("--prompt", type=str, default="Once upon a time, a little")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-kv-cache", action="store_true")
    args = parser.parse_args()

    if not args.checkpoint.is_file() or not args.tokenizer.is_file():
        raise FileNotFoundError(
            "Trained checkpoint or tokenizer not found. Run `python3 scripts/train_nano.py` first."
        )

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    cfg = NanoLLMConfig(**ckpt["config"])
    model = NanoDecoderLM(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prompt_ids = tokenizer.encode(args.prompt).ids
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    use_cache = not args.no_kv_cache
    t0 = time.perf_counter()
    out_tensor = model.generate(
        prompt_tensor,
        max_new_tokens=args.max_new_tokens,
        use_kv_cache=use_cache,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    generated_text = tokenizer.decode(out_tensor[0].tolist(), skip_special_tokens=True)
    tok_per_sec = args.max_new_tokens / max(elapsed_ms / 1000.0, 1e-6)
    print(f"Prompt   : {args.prompt}")
    print(f"Generated: {generated_text}")
    print(
        f"Stats    : {args.max_new_tokens} new tokens in {elapsed_ms:.1f} ms "
        f"({tok_per_sec:.1f} tok/s, kv_cache={use_cache})"
    )


if __name__ == "__main__":
    main()
