"""Autoregressive Pre-Norm Transformer Decoder with RMSNorm and SwiGLU FFN."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .attention import scaled_dot_product_attention
from .rmsnorm import rmsnorm


@dataclass(frozen=True)
class TransformerConfig:
    """Hyperparameters for :class:`TransformerDecoder`."""

    vocab_size: int
    d_model: int
    n_heads: int
    n_layers: int
    d_ff: int
    max_seq_len: int
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        dims = (
            self.vocab_size,
            self.d_model,
            self.n_heads,
            self.n_layers,
            self.d_ff,
            self.max_seq_len,
        )
        if min(dims) <= 0:
            raise ValueError("All integer TransformerConfig dimensions must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be positive, got {self.norm_eps}")

    @property
    def head_dim(self) -> int:
        """Return per-head projection width."""
        return self.d_model // self.n_heads


@dataclass(frozen=True)
class LayerWeights:
    """Float32 parameters for one Transformer decoder layer."""

    attn_norm: np.ndarray
    w_q: np.ndarray
    w_k: np.ndarray
    w_v: np.ndarray
    w_o: np.ndarray
    ffn_norm: np.ndarray
    w_gate: np.ndarray
    w_up: np.ndarray
    w_down: np.ndarray


@dataclass(frozen=True)
class DecoderWeights:
    """Complete float32 weight bundle for :class:`TransformerDecoder`."""

    token_embedding: np.ndarray
    pos_embedding: np.ndarray
    layers: tuple[LayerWeights, ...]
    final_norm: np.ndarray
    lm_head: np.ndarray


def init_random_weights(config: TransformerConfig, seed: int = 20261229) -> DecoderWeights:
    """Deterministically initialize well-conditioned float32 decoder weights."""
    rng = np.random.default_rng(seed)
    d = config.d_model
    d_ff = config.d_ff
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    resid_scale = 1.0 / math.sqrt(float(2 * config.n_layers * d))
    ffn_down_scale = 1.0 / math.sqrt(float(2 * config.n_layers * d_ff))

    token_embedding = (rng.standard_normal((config.vocab_size, d)) * 0.25).astype(np.float32)
    pos_embedding = (rng.standard_normal((config.max_seq_len, d)) * 0.08).astype(np.float32)

    layers: list[LayerWeights] = []
    for _ in range(config.n_layers):
        layers.append(
            LayerWeights(
                attn_norm=(1.0 + 0.05 * rng.standard_normal(d)).astype(np.float32),
                w_q=(rng.standard_normal((d, d)) * inv_sqrt_d).astype(np.float32),
                w_k=(rng.standard_normal((d, d)) * inv_sqrt_d).astype(np.float32),
                w_v=(rng.standard_normal((d, d)) * inv_sqrt_d).astype(np.float32),
                w_o=(rng.standard_normal((d, d)) * resid_scale).astype(np.float32),
                ffn_norm=(1.0 + 0.05 * rng.standard_normal(d)).astype(np.float32),
                w_gate=(rng.standard_normal((d, d_ff)) * inv_sqrt_d).astype(np.float32),
                w_up=(rng.standard_normal((d, d_ff)) * inv_sqrt_d).astype(np.float32),
                w_down=(rng.standard_normal((d_ff, d)) * ffn_down_scale).astype(np.float32),
            )
        )

    final_norm = (1.0 + 0.05 * rng.standard_normal(d)).astype(np.float32)
    lm_head = (rng.standard_normal((d, config.vocab_size)) * inv_sqrt_d).astype(np.float32)
    return DecoderWeights(
        token_embedding=token_embedding,
        pos_embedding=pos_embedding,
        layers=tuple(layers),
        final_norm=final_norm,
        lm_head=lm_head,
    )


def _silu(x: np.ndarray) -> np.ndarray:
    """Apply SiLU / Swish activation in float32."""
    x_f32 = np.asarray(x, dtype=np.float32)
    return (x_f32 / (np.float32(1.0) + np.exp(-x_f32))).astype(np.float32)


class KVCache:
    """Key-Value cache state for autoregressive decoding.

    Baseline implementation naively stores only the accumulated token prefix
    plus redundant per-step full-prefix intermediate layer buffers, causing
    ``O(T^3)`` total decode work and excessive memory retention.
    """

    def __init__(self, config: TransformerConfig) -> None:
        self.config = config
        self._prefix_tokens: np.ndarray | None = None
        self._step_buffers: list[list[np.ndarray]] = []

    @property
    def seq_len(self) -> int:
        """Number of tokens currently cached."""
        if self._prefix_tokens is None:
            return 0
        return int(self._prefix_tokens.shape[1])

    @property
    def batch_size(self) -> int:
        """Active batch size, or 0 when empty."""
        if self._prefix_tokens is None:
            return 0
        return int(self._prefix_tokens.shape[0])

    def reset(self) -> None:
        """Clear all cached state so the cache can be reused cleanly."""
        self._prefix_tokens = None
        self._step_buffers.clear()


class TransformerDecoder:
    """Autoregressive Transformer Decoder supporting prefill and token decode."""

    def __init__(self, config: TransformerConfig, weights: DecoderWeights) -> None:
        if len(weights.layers) != config.n_layers:
            raise ValueError(
                f"Expected {config.n_layers} layers in weights, got {len(weights.layers)}"
            )
        self.config = config
        self.weights = weights

    def create_cache(self) -> KVCache:
        """Instantiate an empty :class:`KVCache` bound to this decoder's config."""
        return KVCache(self.config)

    def _run_block(
        self,
        x: np.ndarray,
        layer: LayerWeights,
        step_trace: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Execute one full-prefix decoder block (naive baseline)."""
        bsz, seq_len, d_model = x.shape
        n_heads = self.config.n_heads
        head_dim = self.config.head_dim

        h_attn = rmsnorm(x, layer.attn_norm, eps=self.config.norm_eps)
        q_full = (h_attn @ layer.w_q).astype(np.float32)
        k_full = (h_attn @ layer.w_k).astype(np.float32)
        v_full = (h_attn @ layer.w_v).astype(np.float32)

        q = q_full.reshape(bsz, seq_len, n_heads, head_dim).transpose(0, 2, 1, 3).copy()
        k = k_full.reshape(bsz, seq_len, n_heads, head_dim).transpose(0, 2, 1, 3).copy()
        v = v_full.reshape(bsz, seq_len, n_heads, head_dim).transpose(0, 2, 1, 3).copy()

        if step_trace is not None:
            step_trace.append(k.copy())

        attn = scaled_dot_product_attention(q, k, v, causal=True, offset=0)
        merged = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, d_model)
        x = (x + (merged @ layer.w_o)).astype(np.float32)

        h_ffn = rmsnorm(x, layer.ffn_norm, eps=self.config.norm_eps)
        gate = _silu(h_ffn @ layer.w_gate)
        up = (h_ffn @ layer.w_up).astype(np.float32)
        ffn_out = ((gate * up) @ layer.w_down).astype(np.float32)
        return (x + ffn_out).astype(np.float32)

    def _forward_with_trace(
        self,
        token_ids: np.ndarray,
        step_trace: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Compute full-sequence logits ``(B, T, vocab_size)``."""
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 2:
            raise ValueError(f"Expected 2D token_ids (B, T), got shape {ids.shape}")
        seq_len = ids.shape[1]
        if seq_len == 0:
            raise ValueError("token_ids must have non-zero sequence length")
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )

        x = (
            self.weights.token_embedding[ids]
            + self.weights.pos_embedding[:seq_len][None, :, :]
        ).astype(np.float32)

        for layer in self.weights.layers:
            x = self._run_block(x, layer, step_trace=step_trace)

        h_final = rmsnorm(x, self.weights.final_norm, eps=self.config.norm_eps)
        return (h_final @ self.weights.lm_head).astype(np.float32)

    def forward_full(self, token_ids: np.ndarray) -> np.ndarray:
        """Run a stateless full-sequence causal forward pass."""
        return self._forward_with_trace(token_ids, step_trace=None)

    def prefill(self, prompt_ids: np.ndarray, cache: KVCache) -> np.ndarray:
        """Prefill ``cache`` with ``prompt_ids`` of shape ``(B, T_prompt)``."""
        ids = np.asarray(prompt_ids, dtype=np.int64)
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError(f"Expected non-empty 2D prompt_ids, got shape {ids.shape}")
        if ids.shape[1] > self.config.max_seq_len:
            raise ValueError(
                f"Prompt length {ids.shape[1]} exceeds max_seq_len {self.config.max_seq_len}"
            )
        cache.reset()
        cache._prefix_tokens = ids.copy()
        trace: list[np.ndarray] = []
        logits = self._forward_with_trace(cache._prefix_tokens, step_trace=trace)
        cache._step_buffers.append(trace)
        return logits

    def decode_step(self, next_token_ids: np.ndarray, cache: KVCache) -> np.ndarray:
        """Decode one new token per batch element and return ``(B, vocab_size)`` logits."""
        if cache.seq_len == 0 or cache._prefix_tokens is None:
            raise ValueError("Cannot call decode_step on an empty cache; call prefill first")

        tok = np.asarray(next_token_ids, dtype=np.int64)
        if tok.ndim == 1:
            tok = tok[:, None]
        if tok.ndim != 2 or tok.shape != (cache.batch_size, 1):
            raise ValueError(
                f"Expected next_token_ids of shape ({cache.batch_size},) or ({cache.batch_size}, 1), "
                f"got {tok.shape}"
            )
        if cache.seq_len + 1 > self.config.max_seq_len:
            raise ValueError(
                f"Cache length {cache.seq_len + 1} exceeds max_seq_len {self.config.max_seq_len}"
            )

        # Naive baseline recomputes the entire prefix 0..t on every decode step
        cache._prefix_tokens = np.concatenate([cache._prefix_tokens, tok], axis=1)
        trace: list[np.ndarray] = []
        full_logits = self._forward_with_trace(cache._prefix_tokens, step_trace=trace)
        cache._step_buffers.append(trace)
        return full_logits[:, -1, :].copy()

    def generate(
        self,
        prompt_ids: np.ndarray,
        max_new_tokens: int,
        cache: KVCache | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Autoregressively greedy-decode ``max_new_tokens`` tokens.

        Returns:
            Tuple ``(all_token_ids, final_logits)`` where ``all_token_ids`` has
            shape ``(B, T_prompt + max_new_tokens)`` and ``final_logits`` has
            shape ``(B, vocab_size)``.
        """
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

        ids = np.asarray(prompt_ids, dtype=np.int64)
        active_cache = cache if cache is not None else self.create_cache()
        prefill_logits = self.prefill(ids, active_cache)
        last_logits = prefill_logits[:, -1, :].copy()

        if max_new_tokens == 0:
            return ids.copy(), last_logits

        generated: list[np.ndarray] = [ids.copy()]
        next_tok = np.argmax(last_logits, axis=-1).astype(np.int64)
        generated.append(next_tok[:, None])

        for _ in range(max_new_tokens - 1):
            last_logits = self.decode_step(next_tok, active_cache)
            next_tok = np.argmax(last_logits, axis=-1).astype(np.int64)
            generated.append(next_tok[:, None])

        all_tokens = np.concatenate(generated, axis=1)
        return all_tokens, last_logits
