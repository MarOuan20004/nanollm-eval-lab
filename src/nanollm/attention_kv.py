"""Multi-head causal self-attention with RoPE, Sinusoidal PE, and incremental KV-cache."""

from __future__ import annotations

import math
from typing import TypeAlias

import torch
import torch.nn.functional as F
from torch import nn

KVCacheEntry: TypeAlias = tuple[torch.Tensor, torch.Tensor]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dimensions: (-x2, x1)."""
    half_dim = x.shape[-1] // 2
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    return torch.cat((-x2, x1), dim=-1)


class SinusoidalPositionalEncoding(nn.Module):
    """Additive Vaswani sinusoidal positional encoding supporting incremental start_pos offsets."""

    inv_freq: torch.Tensor

    def __init__(self, d_model: int, max_seq_len: int = 2048) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for sinusoidal PE (received: {d_model}).")
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / float(d_model))
        )
        self.register_buffer("inv_freq", div_term, persistent=False)
        self._pe_cached: torch.Tensor | None = None
        self._cached_len: int = 0

    def _update_cache(self, required_len: int, device: torch.device, dtype: torch.dtype) -> None:
        if (
            self._pe_cached is not None
            and self._cached_len >= required_len
            and self._pe_cached.device == device
            and self._pe_cached.dtype == dtype
        ):
            return

        with torch.inference_mode(False), torch.no_grad():
            alloc_len = max(required_len, self.max_seq_len)
            positions = torch.arange(alloc_len, device=device, dtype=torch.float32).unsqueeze(1)
            angles = positions * self.inv_freq.to(device=device).unsqueeze(0)
            pe = torch.zeros(alloc_len, self.d_model, device=device, dtype=torch.float32)
            pe[:, 0::2] = torch.sin(angles)
            pe[:, 1::2] = torch.cos(angles)
            self._pe_cached = pe.to(dtype=dtype)
            self._cached_len = alloc_len

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Add positional encodings for positions [start_pos, start_pos + seq_len)."""
        seq_len = x.size(1)
        total_len = start_pos + seq_len
        self._update_cache(required_len=total_len, device=x.device, dtype=x.dtype)
        assert self._pe_cached is not None
        return x + self._pe_cached[start_pos:total_len].unsqueeze(0)


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE) with precomputed cosine and sine cache."""

    inv_freq: torch.Tensor

    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE (received: {head_dim}).")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base

        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos_cached: torch.Tensor | None = None
        self._sin_cached: torch.Tensor | None = None
        self._cached_len: int = 0

    def _update_cache(self, required_len: int, device: torch.device, dtype: torch.dtype) -> None:
        if (
            self._cos_cached is not None
            and self._sin_cached is not None
            and self._cached_len >= required_len
            and self._cos_cached.device == device
            and self._cos_cached.dtype == dtype
        ):
            return

        with torch.inference_mode(False), torch.no_grad():
            alloc_len = max(required_len, self.max_seq_len)
            positions = torch.arange(alloc_len, device=device, dtype=torch.float32)
            freqs = torch.outer(
                positions, self.inv_freq.to(device=device)
            )  # (alloc_len, head_dim/2)
            emb = torch.cat((freqs, freqs), dim=-1)  # (alloc_len, head_dim)
            self._cos_cached = emb.cos().to(dtype=dtype)
            self._sin_cached = emb.sin().to(dtype=dtype)
            self._cached_len = alloc_len

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to query and key tensors of shape (B, n_heads, seq_len, head_dim)."""
        seq_len = q.size(2)
        total_len = start_pos + seq_len
        self._update_cache(required_len=total_len, device=q.device, dtype=q.dtype)
        assert self._cos_cached is not None and self._sin_cached is not None

        cos = self._cos_cached[start_pos:total_len].unsqueeze(0).unsqueeze(0)
        sin = self._sin_cached[start_pos:total_len].unsqueeze(0).unsqueeze(0)

        q_rot = (q * cos) + (rotate_half(q) * sin)
        k_rot = (k * cos) + (rotate_half(k) * sin)
        return q_rot, k_rot


class CausalSelfAttentionWithKVCache(nn.Module):
    """Multi-head causal self-attention with incremental key-value caching support.

    Interface:
        forward(x, past_kv=None) -> (output, new_past_kv)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int = 2048,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.use_rope = use_rope

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

        self.rope: RotaryPositionalEmbedding | None = (
            RotaryPositionalEmbedding(
                head_dim=self.head_dim,
                max_seq_len=max_seq_len,
                base=rope_base,
            )
            if use_rope
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: KVCacheEntry | None = None,
    ) -> tuple[torch.Tensor, KVCacheEntry]:
        """Compute causal self-attention and update key-value cache.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model).
            past_kv: Optional tuple (past_k, past_v) of shape
                     (batch_size, n_heads, past_len, head_dim).

        Returns:
            Tuple (output, new_past_kv) where output has shape (batch_size, seq_len, d_model)
            and new_past_kv contains (k_total, v_total) with total sequence length past_len + seq_len.
        """
        batch_size, seq_len, _ = x.shape
        past_len = past_kv[0].size(2) if past_kv is not None else 0

        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE relative to past cache offset when enabled
        if self.rope is not None:
            q, k = self.rope(q, k, start_pos=past_len)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        new_past_kv: KVCacheEntry = (k, v)
        total_kv_len = k.size(2)

        # Scaled dot-product attention scores: (B, H, seq_len, total_kv_len)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Strict causal masking: query at position (past_len + i) can only attend
        # to key positions j <= (past_len + i).
        if seq_len > 1:
            query_positions = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(
                1
            )
            key_positions = torch.arange(total_kv_len, device=x.device).unsqueeze(0)
            causal_mask = key_positions <= query_positions  # (seq_len, total_kv_len)
            attn_scores = attn_scores.masked_fill(
                ~causal_mask.unsqueeze(0).unsqueeze(0),
                torch.finfo(attn_scores.dtype).min,
            )

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        context = torch.matmul(attn_probs, v)  # (B, H, seq_len, head_dim)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.o_proj(context)
        return output, new_past_kv
