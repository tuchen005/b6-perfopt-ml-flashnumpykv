"""Root Mean Square Layer Normalization (RMSNorm) implementation."""

from __future__ import annotations

import math

import numpy as np


def _validate_rmsnorm_args(x: np.ndarray, weight: np.ndarray, eps: float) -> None:
    """Validate input tensor dimensions and epsilon."""
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got {x.ndim}")
    if weight.ndim != 1:
        raise ValueError(f"Expected 1D weight, got shape {weight.shape}")
    if x.shape[-1] != weight.shape[0]:
        raise ValueError(
            f"Last dim of x ({x.shape[-1]}) must match weight length ({weight.shape[0]})"
        )
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Apply RMSNorm over the last axis of ``x`` using scale ``weight``.

    Baseline implementation: materializes float64 copies and normalizes
    one vector row at a time in Python.
    """
    _validate_rmsnorm_args(x, weight, eps)
    orig_shape = x.shape
    dim = orig_shape[-1]

    x_f64 = np.array(x, dtype=np.float64, copy=True)
    w_f64 = np.array(weight, dtype=np.float64, copy=True)
    flat = x_f64.reshape(-1, dim)

    rows: list[np.ndarray] = []
    for row_idx in range(flat.shape[0]):
        row = flat[row_idx].copy()
        mean_sq = float(row.dot(row)) / float(dim)
        inv_rms = 1.0 / math.sqrt(mean_sq + eps)
        rows.append((row * inv_rms) * w_f64)

    stacked = np.stack(rows, axis=0) if rows else np.empty((0, dim), dtype=np.float64)
    return stacked.reshape(orig_shape).astype(np.float32)
