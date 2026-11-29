"""Parametrized tests for architectural ablation variants and temperature/top-k sampling."""

from __future__ import annotations

import pytest
import torch

from nanollm.model import NanoDecoderLM, NanoLLMConfig


@pytest.mark.parametrize(
    ("pos_encoding", "norm_type", "mlp_type"),
    [
        ("rope", "rmsnorm", "swiglu"),
        ("sinusoidal", "rmsnorm", "swiglu"),
        ("none", "rmsnorm", "swiglu"),
        ("rope", "layernorm", "swiglu"),
        ("rope", "rmsnorm", "gelu"),
    ],
)
def test_ablation_variant_parity_and_causal_mask(
    pos_encoding: str,
    norm_type: str,
    mlp_type: str,
) -> None:
    """Verify causal masking and strict KV-cache parity (< 1e-5) for every ablation variant."""
    torch.manual_seed(11)
    cfg = NanoLLMConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=64,
        dropout=0.0,
        pos_encoding=pos_encoding,  # type: ignore[arg-type]
        norm_type=norm_type,  # type: ignore[arg-type]
        mlp_type=mlp_type,  # type: ignore[arg-type]
    )
    model = NanoDecoderLM(cfg)
    model.eval()

    seq_a = torch.randint(0, cfg.vocab_size, (2, 12))
    seq_b = seq_a.clone()
    seq_b[:, 5:] = (seq_a[:, 5:] + 19) % cfg.vocab_size

    with torch.inference_mode():
        logits_a, _, _ = model(seq_a)
        logits_b, _, _ = model(seq_b)
        past_diff = torch.max(torch.abs(logits_a[:, :5, :] - logits_b[:, :5, :])).item()
        assert past_diff < 1e-6

        # KV-cache parity across all 12 steps
        logits_full, _, _ = model(seq_a, past_kv_list=None)
        past_kv = None
        step_logits = []
        for t in range(seq_a.size(1)):
            step_out, _, past_kv = model(seq_a[:, t : t + 1], past_kv_list=past_kv)
            step_logits.append(step_out)
        logits_cached = torch.cat(step_logits, dim=1)
        assert torch.max(torch.abs(logits_full - logits_cached)).item() < 1e-5


def test_swiglu_and_gelu_parameter_matching() -> None:
    """SwiGLU and GELU configs yield closely matched total parameter counts."""
    swiglu_cfg = NanoLLMConfig(
        vocab_size=512, d_model=192, n_heads=6, n_layers=4, mlp_type="swiglu"
    )
    gelu_cfg = NanoLLMConfig(vocab_size=512, d_model=192, n_heads=6, n_layers=4, mlp_type="gelu")
    p_swiglu = NanoDecoderLM(swiglu_cfg).count_parameters()
    p_gelu = NanoDecoderLM(gelu_cfg).count_parameters()
    assert abs(p_swiglu - p_gelu) / max(p_swiglu, 1) < 0.02


def test_top_k_temperature_sampling_output_shape_and_range() -> None:
    """Sampling with temperature > 0 and top_k returns valid token indices."""
    torch.manual_seed(99)
    cfg = NanoLLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=2, max_seq_len=64)
    model = NanoDecoderLM(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (1, 6))
    out = model.generate(prompt, max_new_tokens=10, use_kv_cache=True, temperature=0.8, top_k=10)
    assert out.shape == (1, 16)
    assert int(out.min().item()) >= 0
    assert int(out.max().item()) < cfg.vocab_size
