"""Strict numerical parity tests for KV-cache (< 1e-5), causal masking, tensor shapes, and overfit."""

from __future__ import annotations

import time

import pytest
import torch

from nanollm.attention_kv import CausalSelfAttentionWithKVCache, RotaryPositionalEmbedding
from nanollm.model import NanoDecoderLM, NanoLLMConfig, RMSNorm, SwiGLUMLP


def test_layer_shapes_and_kv_cache_dimensions() -> None:
    """Verify tensor shapes across all decoder layers and RoPE cache dimensions."""
    torch.manual_seed(0)
    cfg = NanoLLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=2, max_seq_len=128)
    batch_size, seq_len = 2, 10

    norm = RMSNorm(cfg.d_model)
    mlp = SwiGLUMLP(cfg.d_model, cfg.resolved_d_ff())
    attn = CausalSelfAttentionWithKVCache(cfg.d_model, cfg.n_heads, cfg.max_seq_len)
    rope = RotaryPositionalEmbedding(head_dim=cfg.d_model // cfg.n_heads, max_seq_len=128)

    x = torch.randn(batch_size, seq_len, cfg.d_model)
    assert norm(x).shape == (batch_size, seq_len, cfg.d_model)
    assert mlp(x).shape == (batch_size, seq_len, cfg.d_model)

    q_dummy = torch.randn(batch_size, cfg.n_heads, seq_len, cfg.d_model // cfg.n_heads)
    k_dummy = torch.randn_like(q_dummy)
    q_rot, k_rot = rope(q_dummy, k_dummy, start_pos=3)
    assert q_rot.shape == q_dummy.shape
    assert k_rot.shape == k_dummy.shape

    attn_out, (k_cache, v_cache) = attn(x, past_kv=None)
    assert attn_out.shape == (batch_size, seq_len, cfg.d_model)
    assert k_cache.shape == (batch_size, cfg.n_heads, seq_len, cfg.d_model // cfg.n_heads)
    assert v_cache.shape == (batch_size, cfg.n_heads, seq_len, cfg.d_model // cfg.n_heads)

    # Incremental step of length 1
    x_next = torch.randn(batch_size, 1, cfg.d_model)
    attn_next, (k_cache2, v_cache2) = attn(x_next, past_kv=(k_cache, v_cache))
    assert attn_next.shape == (batch_size, 1, cfg.d_model)
    assert k_cache2.shape == (batch_size, cfg.n_heads, seq_len + 1, cfg.d_model // cfg.n_heads)
    assert v_cache2.shape == (batch_size, cfg.n_heads, seq_len + 1, cfg.d_model // cfg.n_heads)


def test_causal_mask_prevents_future_token_leakage() -> None:
    """Modifying future tokens (pos >= 6) must never affect past logits (pos < 6)."""
    torch.manual_seed(7)
    cfg = NanoLLMConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=3, dropout=0.0)
    model = NanoDecoderLM(cfg)
    model.eval()

    seq_a = torch.randint(0, cfg.vocab_size, (2, 16))
    seq_b = seq_a.clone()
    # Fully mutate future tokens at positions 6..15
    seq_b[:, 6:] = (seq_a[:, 6:] + 37) % cfg.vocab_size

    with torch.inference_mode():
        logits_a, _, _ = model(seq_a)
        logits_b, _, _ = model(seq_b)

    past_diff = torch.max(torch.abs(logits_a[:, :6, :] - logits_b[:, :6, :])).item()
    assert past_diff < 1e-6, f"Causal leakage detected on past token positions: {past_diff:.3e}"


def test_kv_cache_numerical_equivalence_strict() -> None:
    """Critical criterion: ||logits_no_cache - logits_kv_cache||_inf < 1e-5."""
    torch.manual_seed(123)
    cfg = NanoLLMConfig(
        vocab_size=512,
        d_model=128,
        n_heads=4,
        n_layers=3,
        max_seq_len=128,
        dropout=0.0,
    )
    model = NanoDecoderLM(cfg)
    model.eval()

    batch_size, seq_len = 2, 20
    input_ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))

    # 1. Full sequence forward pass without KV-cache
    with torch.inference_mode():
        logits_no_cache, _, _ = model(input_ids, past_kv_list=None)

    # 2. Incremental token-by-token pass with KV-cache from t=0
    step_logits_list: list[torch.Tensor] = []
    past_kv = None
    with torch.inference_mode():
        for t in range(seq_len):
            token_t = input_ids[:, t : t + 1]
            step_logits, _, past_kv = model(token_t, past_kv_list=past_kv)
            step_logits_list.append(step_logits)

    logits_kv_cache = torch.cat(step_logits_list, dim=1)
    assert logits_no_cache.shape == logits_kv_cache.shape

    max_abs_diff = torch.max(torch.abs(logits_no_cache - logits_kv_cache)).item()
    assert max_abs_diff < 1e-5, (
        f"Numerical deviation between no-cache and KV-cache too large: {max_abs_diff:.3e} >= 1e-5"
    )

    # 3. Verification of full greedy generation sequence identity
    prompt = input_ids[:, :6]
    gen_no_cache = model.generate(prompt, max_new_tokens=10, use_kv_cache=False)
    gen_with_cache = model.generate(prompt, max_new_tokens=10, use_kv_cache=True)
    assert torch.equal(gen_no_cache, gen_with_cache)


@pytest.mark.slow
def test_single_batch_overfit_cpu_under_30_seconds() -> None:
    """Proof of learning: overfit a fixed batch of 4 short sequences (loss < 0.1)."""
    torch.manual_seed(42)
    cfg = NanoLLMConfig(
        vocab_size=256,
        d_model=128,
        n_heads=4,
        n_layers=2,
        max_seq_len=64,
        dropout=0.0,
    )
    model = NanoDecoderLM(cfg)
    model.train()

    # Fixed batch of 4 sequences of length 16
    fixed_batch = torch.randint(0, cfg.vocab_size, (4, 16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    t0 = time.perf_counter()
    final_loss = float("inf")
    for _ in range(120):
        _, loss, _ = model(fixed_batch, targets=fixed_batch)
        assert loss is not None
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())
        if final_loss < 0.05:
            break

    elapsed = time.perf_counter() - t0
    assert final_loss < 0.1, f"Model failed to converge on single batch: loss={final_loss:.4f}"
    assert elapsed < 30.0, f"Overfit took too long on CPU: {elapsed:.2f}s >= 30s"
