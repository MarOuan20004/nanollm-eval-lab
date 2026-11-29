"""PyTorch implementation of a Decoder-only autoregressive Transformer with configurable PE, Norm, and MLP."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from nanollm.attention_kv import (
    CausalSelfAttentionWithKVCache,
    KVCacheEntry,
    SinusoidalPositionalEncoding,
)


@dataclass
class NanoLLMConfig:
    """Architectural configuration for the Decoder-only Transformer model."""

    vocab_size: int = 1024
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    max_seq_len: int = 2048
    d_ff: int | None = None
    dropout: float = 0.0
    norm_eps: float = 1e-6
    rope_base: float = 10000.0
    tie_word_embeddings: bool = True
    pos_encoding: Literal["rope", "sinusoidal", "none"] = "rope"
    norm_type: Literal["rmsnorm", "layernorm"] = "rmsnorm"
    mlp_type: Literal["swiglu", "gelu"] = "swiglu"

    def resolved_d_ff(self) -> int:
        if self.d_ff is not None:
            return self.d_ff
        if self.mlp_type == "gelu":
            # Parameter-matched against SwiGLU: 2 * d * (4d) = 8 d^2 vs 3 * d * (8/3)d = 8 d^2
            return 4 * self.d_model
        # Standard SwiGLU dimension: (8/3) * d_model rounded to nearest multiple of 64
        raw = int((8 * self.d_model) / 3)
        return ((raw + 63) // 64) * 64


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm) without mean centering or bias."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(norm_x + self.eps).to(dtype=x.dtype)
        return x_normed * self.weight


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward block: (SiLU(x W_gate) * (x W_up)) W_down."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        out: torch.Tensor = self.dropout(self.w_down(gated))
        return out


class GELUMLP(nn.Module):
    """Standard two-layer GELU feed-forward block for SwiGLU ablation comparison."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_in = nn.Linear(d_model, d_ff, bias=False)
        self.w_out = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.dropout(self.w_out(F.gelu(self.w_in(x))))
        return out


def _build_norm(cfg: NanoLLMConfig) -> nn.Module:
    if cfg.norm_type == "layernorm":
        return nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
    return RMSNorm(cfg.d_model, eps=cfg.norm_eps)


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer Decoder layer with modular attention, norm, and MLP."""

    def __init__(
        self,
        cfg: NanoLLMConfig,
        attn_factory: Callable[[], nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = _build_norm(cfg)
        if attn_factory is not None:
            self.attn = attn_factory()
        else:
            self.attn = CausalSelfAttentionWithKVCache(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                max_seq_len=cfg.max_seq_len,
                dropout=cfg.dropout,
                rope_base=cfg.rope_base,
                use_rope=(cfg.pos_encoding == "rope"),
            )
        self.norm2 = _build_norm(cfg)
        self.mlp: nn.Module = (
            GELUMLP(d_model=cfg.d_model, d_ff=cfg.resolved_d_ff(), dropout=cfg.dropout)
            if cfg.mlp_type == "gelu"
            else SwiGLUMLP(d_model=cfg.d_model, d_ff=cfg.resolved_d_ff(), dropout=cfg.dropout)
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: KVCacheEntry | None = None,
    ) -> tuple[torch.Tensor, KVCacheEntry]:
        attn_out, new_kv = self.attn(self.norm1(x), past_kv=past_kv)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, new_kv


class NanoDecoderLM(nn.Module):
    """Complete Decoder-only autoregressive language model."""

    def __init__(
        self,
        cfg: NanoLLMConfig,
        attn_factory: Callable[[], nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.sinusoidal_pe: SinusoidalPositionalEncoding | None = (
            SinusoidalPositionalEncoding(d_model=cfg.d_model, max_seq_len=cfg.max_seq_len)
            if cfg.pos_encoding == "sinusoidal"
            else None
        )
        self.emb_dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg, attn_factory=attn_factory) for _ in range(cfg.n_layers)]
        )
        self.final_norm = _build_norm(cfg)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        """Return exact unique parameter count (respecting weight tying)."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kv_list: list[KVCacheEntry] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[KVCacheEntry]]:
        """Forward pass of the Decoder-only Transformer."""
        x = self.tok_emb(input_ids)
        if self.sinusoidal_pe is not None:
            past_len = past_kv_list[0][0].size(2) if past_kv_list is not None else 0
            x = self.sinusoidal_pe(x * math.sqrt(float(self.cfg.d_model)), start_pos=past_len)
        x = self.emb_dropout(x)
        new_past_kv_list: list[KVCacheEntry] = []

        for layer_idx, block in enumerate(self.blocks):
            layer_past = past_kv_list[layer_idx] if past_kv_list is not None else None
            x, new_kv = block(x, past_kv=layer_past)
            new_past_kv_list.append(new_kv)

        x = self.final_norm(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss: torch.Tensor | None = None
        if targets is not None:
            # Next-token prediction: logits[:, :-1] predicts targets[:, 1:]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_targets = targets[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_targets.view(-1),
            )

        return logits, loss, new_past_kv_list

    @staticmethod
    def _sample_next_token(
        logits_last: torch.Tensor,
        temperature: float = 0.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        if temperature <= 0.0:
            return torch.argmax(logits_last, dim=-1, keepdim=True)
        scaled = logits_last / temperature
        if top_k is not None and top_k > 0 and top_k < scaled.size(-1):
            top_vals, _ = torch.topk(scaled, top_k, dim=-1)
            cutoff = top_vals[:, -1:].expand_as(scaled)
            scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        use_kv_cache: bool = True,
        temperature: float = 0.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive decoding (greedy when temperature=0.0, top-k sampling when >0.0)."""
        self.eval()
        generated = prompt_ids.clone()
        if max_new_tokens <= 0:
            return generated

        if not use_kv_cache:
            for _ in range(max_new_tokens):
                ctx = generated[:, -self.cfg.max_seq_len :]
                logits, _, _ = self.forward(ctx, past_kv_list=None)
                next_token = self._sample_next_token(
                    logits[:, -1, :], temperature=temperature, top_k=top_k
                )
                generated = torch.cat((generated, next_token), dim=1)
            return generated

        # Phase 1: Prefill prompt sequence
        logits, _, past_kv = self.forward(generated, past_kv_list=None)
        next_token = self._sample_next_token(logits[:, -1, :], temperature=temperature, top_k=top_k)
        generated = torch.cat((generated, next_token), dim=1)

        # Phase 2: Incremental token-by-token decoding with KV-cache
        for _ in range(max_new_tokens - 1):
            logits, _, past_kv = self.forward(next_token, past_kv_list=past_kv)
            next_token = self._sample_next_token(
                logits[:, -1, :], temperature=temperature, top_k=top_k
            )
            generated = torch.cat((generated, next_token), dim=1)

        return generated
