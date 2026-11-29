#!/usr/bin/env python3
"""Train NanoDecoderLM from scratch on real text (TinyStories / WikiText-2 / local file).

Outputs:
- artifacts/nano_tinystories/checkpoint.pt
- artifacts/nano_tinystories/tokenizer.json
- benchmarks/results/nano_training_YYYYMMDD.{json,md} & nano_training_latest.{json,md}
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from nanollm.model import NanoDecoderLM, NanoLLMConfig


def prepare_text_corpus(
    dataset_name: Literal["tinystories", "wikitext2", "text_file"],
    data_dir: Path,
    text_file: Path | None = None,
) -> tuple[Path, Path]:
    """Ensure train and held-out validation text files exist on disk."""
    data_dir.mkdir(parents=True, exist_ok=True)
    if dataset_name == "text_file":
        if text_file is None or not text_file.is_file():
            raise FileNotFoundError(f"Requested --text-file not found: {text_file}")
        raw = text_file.read_text(encoding="utf-8")
        split_idx = int(len(raw) * 0.9)
        tr_p = data_dir / "custom_train.txt"
        va_p = data_dir / "custom_val.txt"
        tr_p.write_text(raw[:split_idx], encoding="utf-8")
        va_p.write_text(raw[split_idx:], encoding="utf-8")
        return tr_p, va_p

    if dataset_name == "tinystories":
        tr_p = data_dir / "tinystories_train.txt"
        va_p = data_dir / "tinystories_val.txt"
        if tr_p.is_file() and va_p.is_file():
            return tr_p, va_p
        from datasets import load_dataset

        ds = load_dataset(
            "roneneldan/TinyStories",
            data_files={"validation": "data/validation-*.parquet"},
            split="validation",
        )
        stories = [str(row["text"]).strip() for row in ds if str(row["text"]).strip()]
        train_stories = stories[:4000]
        val_stories = stories[4000:4400]
        tr_p.write_text("\n<|endoftext|>\n".join(train_stories) + "\n", encoding="utf-8")
        va_p.write_text("\n<|endoftext|>\n".join(val_stories) + "\n", encoding="utf-8")
        return tr_p, va_p

    # wikitext2
    tr_p = data_dir / "wikitext2_train.txt"
    va_p = data_dir / "wikitext2_val.txt"
    if tr_p.is_file() and va_p.is_file():
        return tr_p, va_p
    from datasets import load_dataset

    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    tr_p.write_text(
        "\n".join(str(r["text"]) for r in ds_tr if str(r["text"]).strip()), encoding="utf-8"
    )
    va_p.write_text(
        "\n".join(str(r["text"]) for r in ds_va if str(r["text"]).strip()), encoding="utf-8"
    )
    return tr_p, va_p


def train_or_load_bpe_tokenizer(
    train_text_path: Path,
    tokenizer_path: Path,
    vocab_size: int,
) -> Tokenizer:
    """Train a compact ByteLevel BPE tokenizer on the training split (or reuse cached)."""
    if tokenizer_path.is_file():
        tok = Tokenizer.from_file(str(tokenizer_path))
        if tok.get_vocab_size() == vocab_size:
            return tok

    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>", "<|unk|>"],
    )
    tok.train([str(train_text_path)], trainer=trainer)
    tok.save(str(tokenizer_path))
    return tok


def encode_file_to_tensor(text_path: Path, tokenizer: Tokenizer) -> torch.Tensor:
    """Encode an entire text file into a 1D int64 token ID tensor."""
    text = text_path.read_text(encoding="utf-8")
    ids = tokenizer.encode(text).ids
    return torch.tensor(np.asarray(ids, dtype=np.int64), dtype=torch.long)


def sample_batch(
    token_stream: torch.Tensor,
    batch_size: int,
    seq_len: int,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Sample random contiguous slices of length seq_len from a 1D token stream."""
    max_start = token_stream.size(0) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Token stream too short ({token_stream.size(0)}) for seq_len={seq_len}.")
    starts = torch.randint(0, max_start, (batch_size,), generator=rng)
    batch = torch.stack([token_stream[int(s) : int(s) + seq_len] for s in starts], dim=0)
    return batch.to(device)


@torch.inference_mode()
def evaluate_validation(
    model: NanoDecoderLM,
    val_stream: torch.Tensor,
    batch_size: int,
    seq_len: int,
    num_batches: int,
    device: torch.device,
) -> tuple[float, float]:
    """Compute held-out validation cross-entropy loss and perplexity."""
    model.eval()
    rng = torch.Generator().manual_seed(1337)
    losses: list[float] = []
    for _ in range(num_batches):
        batch = sample_batch(
            val_stream, batch_size=batch_size, seq_len=seq_len, rng=rng, device=device
        )
        _, loss, _ = model(batch, targets=batch)
        assert loss is not None
        losses.append(float(loss.item()))
    val_loss = sum(losses) / max(len(losses), 1)
    val_ppl = math.exp(min(val_loss, 20.0))
    model.train()
    return val_loss, val_ppl


def run_training(
    dataset: Literal["tinystories", "wikitext2", "text_file"] = "tinystories",
    text_file: Path | None = None,
    data_dir: Path = Path("artifacts/data"),
    output_dir: Path = Path("artifacts/nano_tinystories"),
    results_dir: Path = Path("benchmarks/results"),
    vocab_size: int = 1024,
    d_model: int = 192,
    n_heads: int = 6,
    n_layers: int = 4,
    seq_len: int = 128,
    batch_size: int = 16,
    steps: int = 600,
    lr: float = 1e-3,
    eval_every: int = 100,
    seed: int = 42,
    pos_encoding: Literal["rope", "sinusoidal", "none"] = "rope",
    norm_type: Literal["rmsnorm", "layernorm"] = "rmsnorm",
    mlp_type: Literal["swiglu", "gelu"] = "swiglu",
    save_report: bool = True,
) -> dict[str, Any]:
    """Train NanoDecoderLM on real text, evaluate perplexity, and generate samples."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_path, val_path = prepare_text_corpus(dataset, data_dir=data_dir, text_file=text_file)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer = train_or_load_bpe_tokenizer(train_path, tokenizer_path, vocab_size=vocab_size)

    train_stream = encode_file_to_tensor(train_path, tokenizer)
    val_stream = encode_file_to_tensor(val_path, tokenizer)

    cfg = NanoLLMConfig(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_seq_len=max(seq_len * 2, 512),
        dropout=0.05,
        pos_encoding=pos_encoding,
        norm_type=norm_type,
        mlp_type=mlp_type,
    )
    model = NanoDecoderLM(cfg).to(device)
    param_count = model.count_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup_steps = max(1, min(50, steps // 10))
    rng = torch.Generator().manual_seed(seed)

    # Initial untrained baseline evaluation
    init_val_loss, init_val_ppl = evaluate_validation(
        model, val_stream, batch_size=batch_size, seq_len=seq_len, num_batches=12, device=device
    )

    curve: list[dict[str, Any]] = [
        {
            "step": 0,
            "train_loss": None,
            "val_loss": round(init_val_loss, 4),
            "val_perplexity": round(init_val_ppl, 2),
        }
    ]

    t_start = time.perf_counter()
    model.train()
    last_train_loss = init_val_loss
    tokens_processed = 0

    for step in range(1, steps + 1):
        # Linear warmup + cosine decay schedule
        if step <= warmup_steps:
            cur_lr = lr * (step / float(warmup_steps))
        else:
            progress = (step - warmup_steps) / float(max(steps - warmup_steps, 1))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        batch = sample_batch(
            train_stream, batch_size=batch_size, seq_len=seq_len, rng=rng, device=device
        )
        _, loss, _ = model(batch, targets=batch)
        assert loss is not None
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        last_train_loss = float(loss.item())
        tokens_processed += batch_size * (seq_len - 1)

        if step % eval_every == 0 or step == steps:
            v_loss, v_ppl = evaluate_validation(
                model,
                val_stream,
                batch_size=batch_size,
                seq_len=seq_len,
                num_batches=12,
                device=device,
            )
            curve.append(
                {
                    "step": step,
                    "train_loss": round(last_train_loss, 4),
                    "val_loss": round(v_loss, 4),
                    "val_perplexity": round(v_ppl, 2),
                }
            )
            print(
                f"[step {step:4d}/{steps}] train_loss={last_train_loss:.4f} | "
                f"val_loss={v_loss:.4f} | val_ppl={v_ppl:.2f}"
            )

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    tokens_per_sec = round(tokens_processed / max(elapsed_sec, 1e-6), 1)
    final_val_loss = float(curve[-1]["val_loss"])
    final_val_ppl = float(curve[-1]["val_perplexity"])

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "checkpoint.pt"
    torch.save(
        {
            "config": {
                "vocab_size": cfg.vocab_size,
                "d_model": cfg.d_model,
                "n_heads": cfg.n_heads,
                "n_layers": cfg.n_layers,
                "max_seq_len": cfg.max_seq_len,
                "dropout": cfg.dropout,
                "norm_eps": cfg.norm_eps,
                "rope_base": cfg.rope_base,
                "tie_word_embeddings": cfg.tie_word_embeddings,
                "pos_encoding": cfg.pos_encoding,
                "norm_type": cfg.norm_type,
                "mlp_type": cfg.mlp_type,
            },
            "model_state_dict": model.state_dict(),
            "final_train_loss": round(last_train_loss, 4),
            "final_val_loss": final_val_loss,
            "final_val_perplexity": final_val_ppl,
        },
        ckpt_path,
    )

    # Generate 4 sample continuations using KV-cache
    sample_prompts = [
        "Once upon a time, a little",
        "One day, Lily found a",
        "The small dog wanted to",
        "Tom and his mom went to",
    ]
    samples: list[dict[str, str]] = []
    model.eval()
    torch.manual_seed(seed)
    for prompt_text in sample_prompts:
        p_ids = tokenizer.encode(prompt_text).ids
        prompt_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
        out_tensor = model.generate(
            prompt_tensor,
            max_new_tokens=48,
            use_kv_cache=True,
            temperature=0.8,
            top_k=30,
        )
        full_ids = out_tensor[0].tolist()
        decoded = tokenizer.decode(full_ids, skip_special_tokens=True)
        samples.append({"prompt": prompt_text, "generated": decoded.strip()})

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
        "dataset": dataset,
        "train_tokens": int(train_stream.size(0)),
        "val_tokens": int(val_stream.size(0)),
        "model_config": {
            "vocab_size": cfg.vocab_size,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "n_layers": cfg.n_layers,
            "pos_encoding": cfg.pos_encoding,
            "norm_type": cfg.norm_type,
            "mlp_type": cfg.mlp_type,
            "parameters": param_count,
        },
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "lr": lr,
            "initial_val_loss": round(init_val_loss, 4),
            "initial_val_perplexity": round(init_val_ppl, 2),
            "final_train_loss": round(last_train_loss, 4),
            "final_val_loss": final_val_loss,
            "final_val_perplexity": final_val_ppl,
            "elapsed_seconds": elapsed_sec,
            "tokens_per_sec": tokens_per_sec,
            "curve": curve,
        },
        "samples": samples,
        "checkpoint_path": str(ckpt_path),
        "tokenizer_path": str(tokenizer_path),
    }

    if save_report:
        md_lines = [
            f"# NanoDecoderLM Training Report ({date_ymd})",
            "",
            f"- **Dataset**: `{dataset}` ({train_stream.size(0):,} train tokens / {val_stream.size(0):,} held-out val tokens)",
            f"- **Architecture**: `n_layers={cfg.n_layers}`, `d_model={cfg.d_model}`, `n_heads={cfg.n_heads}`, `vocab_size={cfg.vocab_size}`, `{cfg.pos_encoding} + {cfg.norm_type} + {cfg.mlp_type}` (**{param_count:,} params**)",
            f"- **Hardware**: `{report['hardware']['device']}` ({report['hardware']['cpu']}, `{report['hardware']['logical_cores']}` cores) | **Elapsed**: `{elapsed_sec:.2f} s` (`{tokens_per_sec:.1f} tok/s`)",
            f"- **Result**: Val loss `{init_val_loss:.4f} -> {final_val_loss:.4f}` | Val perplexity **`{init_val_ppl:.2f} -> {final_val_ppl:.2f}`**",
            "",
            "## 1. Training & Held-Out Validation Curve",
            "",
            "| Step | Train Loss | Val Loss | Val Perplexity |",
            "| :---: | :---: | :---: | :---: |",
        ]
        for pt in curve:
            tr_str = f"{pt['train_loss']:.4f}" if pt["train_loss"] is not None else "—"
            md_lines.append(
                f"| {pt['step']} | {tr_str} | {pt['val_loss']:.4f} | {pt['val_perplexity']:.2f} |"
            )

        md_lines.extend(
            [
                "",
                "## 2. Sample Generations (`use_kv_cache=True`, `temperature=0.8`, `top_k=30`)",
                "",
            ]
        )
        for idx, s in enumerate(samples, start=1):
            md_lines.append(f"**Sample {idx}** (prompt: `{s['prompt']}`):")
            md_lines.append(f"> {s['generated']}")
            md_lines.append("")

        md_text = "\n".join(md_lines)
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / f"nano_training_{date_ymd}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (results_dir / f"nano_training_{date_ymd}.md").write_text(md_text, encoding="utf-8")
        (results_dir / "nano_training_latest.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (results_dir / "nano_training_latest.md").write_text(md_text, encoding="utf-8")
        print(f"Saved training report to {results_dir / 'nano_training_latest.md'}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NanoDecoderLM from scratch on real text.")
    parser.add_argument(
        "--dataset", choices=["tinystories", "wikitext2", "text_file"], default="tinystories"
    )
    parser.add_argument("--text-file", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/nano_tinystories"))
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pos-encoding", choices=["rope", "sinusoidal", "none"], default="rope")
    parser.add_argument("--norm-type", choices=["rmsnorm", "layernorm"], default="rmsnorm")
    parser.add_argument("--mlp-type", choices=["swiglu", "gelu"], default="swiglu")
    args = parser.parse_args()

    run_training(
        dataset=args.dataset,
        text_file=args.text_file,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        steps=args.steps,
        lr=args.lr,
        eval_every=args.eval_every,
        seed=args.seed,
        pos_encoding=args.pos_encoding,
        norm_type=args.norm_type,
        mlp_type=args.mlp_type,
    )


if __name__ == "__main__":
    main()
