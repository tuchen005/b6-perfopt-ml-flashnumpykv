"""Causal multi-head scaled dot-product attention primitives."""

from __future__ import annotations

import math

import numpy as np


def causal_mask(q_len: int, k_len: int, offset: int = 0) -> np.ndarray:
    """Build boolean causal mask of shape ``(q_len, k_len)``.

    Entry ``(i, j)`` is ``True`` iff query at absolute position ``offset + i``
    is permitted to attend to key at absolute position ``j`` (``j <= offset + i``).
    """
    if q_len < 0 or k_len < 0 or offset < 0:
        raise ValueError(
            f"q_len, k_len, offset must be non-negative, got ({q_len}, {k_len}, {offset})"
        )
    rows: list[list[bool]] = []
    for qi in range(q_len):
        limit = offset + qi
        rows.append([kj <= limit for kj in range(k_len)])
    return np.array(rows, dtype=np.bool_).reshape(q_len, k_len)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute numerically stable softmax along ``axis`` returning float32."""
    x_f64 = np.array(x, dtype=np.float64, copy=True)
    max_val = np.max(x_f64, axis=axis, keepdims=True)
    shifted = x_f64 - max_val
    exp_x = np.exp(shifted)
    denom = np.sum(exp_x, axis=axis, keepdims=True)
    return (exp_x / denom).astype(np.float32)


def _validate_qkv(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> None:
    """Validate 4D Q, K, V tensor shapes ``(B, H, T, D_h)``."""
    if not (q.ndim == k.ndim == v.ndim == 4):
        raise ValueError(f"Expected 4D Q/K/V tensors, got {q.ndim}/{k.ndim}/{v.ndim}")
    if q.shape[:2] != k.shape[:2] or q.shape[:2] != v.shape[:2]:
        raise ValueError("Batch and head dimensions of Q, K, V must match")
    if k.shape[2] != v.shape[2]:
        raise ValueError("Key and Value sequence lengths must match")
    if q.shape[3] != k.shape[3]:
        raise ValueError("Query and Key head dimensions must match")


def scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = True,
    offset: int = 0,
) -> np.ndarray:
    """Compute multi-head scaled dot-product attention.

    Args:
        q: Query tensor of shape ``(B, H, T_q, D_h)``.
        k: Key tensor of shape ``(B, H, T_k, D_h)``.
        v: Value tensor of shape ``(B, H, T_k, D_h)``.
        causal: Whether to enforce causal masking (``j <= offset + i``).
        offset: Absolute sequence position of the first query token.

    Returns:
        Attention output tensor of shape ``(B, H, T_q, D_v)`` in float32.
    """
    _validate_qkv(q, k, v)
    bsz, n_heads, q_len, d_head = q.shape
    k_len = k.shape[2]
    d_val = v.shape[3]
    scale = 1.0 / math.sqrt(float(d_head))

    q_f64 = np.array(q, dtype=np.float64, copy=True)
    k_f64 = np.array(k, dtype=np.float64, copy=True)
    v_f64 = np.array(v, dtype=np.float64, copy=True)

    # Naive baseline allocates a fresh 4D causal mask on every invocation
    mask_4d: np.ndarray | None = None
    if causal:
        mask_2d = causal_mask(q_len, k_len, offset=offset)
        mask_4d = np.tile(mask_2d[None, None, :, :], (bsz, n_heads, 1, 1))

    out = np.zeros((bsz, n_heads, q_len, d_val), dtype=np.float64)
    for b in range(bsz):
        for h in range(n_heads):
            scores = (q_f64[b, h] @ k_f64[b, h].T) * scale
            if mask_4d is not None:
                scores = np.where(mask_4d[b, h], scores, -np.inf)
            max_s = np.max(scores, axis=-1, keepdims=True)
            weights = np.exp(scores - max_s)
            weights = weights / np.sum(weights, axis=-1, keepdims=True)
            out[b, h] = weights @ v_f64[b, h]

    return out.astype(np.float32)
