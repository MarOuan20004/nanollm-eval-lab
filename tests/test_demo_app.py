"""Unit tests for the local NanoDecoderLM interactive Playground engine."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from nanollm.model import NanoDecoderLM, NanoLLMConfig
from scripts.demo_app import NanoPlaygroundEngine, load_benchmark_metadata


def _build_tiny_bpe_tokenizer() -> Tokenizer:
    vocab = {
        "<unk>": 0,
        "Once": 1,
        "upon": 2,
        "a": 3,
        "time": 4,
        "Lily": 5,
        "found": 6,
        "tree": 7,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    return tok


def test_load_benchmark_metadata_returns_real_reports() -> None:
    """Verify benchmark metadata loader picks up training, kv_bench, and ablation JSONs."""
    meta = load_benchmark_metadata()
    assert meta["training"] is not None
    assert meta["kv_bench"] is not None
    assert meta["ablation"] is not None
    assert len(meta["training"]["training"]["curve"]) == 7
    assert len(meta["ablation"]["results"]) == 5


def test_playground_engine_missing_checkpoint_degrades_gracefully(tmp_path: Path) -> None:
    """Verify engine starts cleanly without checkpoint and raises clear RuntimeError on generate."""
    engine = NanoPlaygroundEngine.from_checkpoint(
        checkpoint_path=tmp_path / "missing.pt",
        tokenizer_path=tmp_path / "missing_tok.json",
    )
    assert engine.checkpoint_loaded is False
    meta = engine.meta()
    assert meta["checkpoint_loaded"] is False
    assert meta["model_config"] is None

    with pytest.raises(RuntimeError, match="No trained NanoDecoderLM checkpoint"):
        engine.generate("Once upon a time")


def test_playground_engine_generate_and_kv_race_parity() -> None:
    """Verify NanoPlaygroundEngine returns BPE tokens, telemetry, and exact KV-cache race parity."""
    torch.manual_seed(0)
    tok = _build_tiny_bpe_tokenizer()
    cfg = NanoLLMConfig(
        vocab_size=tok.get_vocab_size(),
        d_model=32,
        n_heads=4,
        n_layers=2,
        max_seq_len=64,
        dropout=0.0,
    )
    model = NanoDecoderLM(cfg)
    engine = NanoPlaygroundEngine(
        model=model,
        tokenizer=tok,
        cfg=cfg,
        device=torch.device("cpu"),
    )
    assert engine.checkpoint_loaded is True

    out = engine.generate(
        prompt="Once upon a time",
        max_new_tokens=12,
        temperature=0.8,
        top_k=5,
        seed=42,
        use_kv_cache=True,
        compare_kv_cache=True,
    )
    assert isinstance(out["completion"], str)
    assert len(out["tokens"]) == 12
    assert out["generated_token_count"] == 12
    assert out["elapsed_ms"] > 0.0
    assert out["tok_per_sec"] > 0.0
    assert out["kv_cache_footprint_kb"] > 0.0
    assert out["kv_cache_ms"] > 0.0
    assert out["no_cache_ms"] > 0.0
    assert out["live_speedup"] > 0.0
    assert out["exact_match"] is True
