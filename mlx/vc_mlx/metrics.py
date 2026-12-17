"""Evaluation metrics and lightweight NumPy/MLX tensor utilities for VectorCompiler."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np


def time_sin_cos_np(t_arr: np.ndarray, t_dim: int = 16) -> np.ndarray:
    """Sinusoidal flow-matching time embedding `[B, t_dim]` matching `vc-bridge`."""
    half = t_dim // 2
    freqs = (np.arange(half, dtype=np.float32) + 1.0) * math.pi
    ang = t_arr[:, None] * freqs[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)


def l2_norm(x: mx.array, axis: int = -1) -> mx.array:
    """Differentiable L2 normalization with `mx.maximum` inside `mx.sqrt` to prevent NaN grads."""
    return x / mx.sqrt(mx.maximum(mx.sum(x * x, axis=axis, keepdims=True), 1e-12))


def auc_binary(scores: np.ndarray, labels_bool: np.ndarray) -> float:
    """Mann-Whitney U ROC-AUC for binary float labels."""
    pos = scores[labels_bool]
    neg = scores[~labels_bool]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return round(wins / (len(pos) * len(neg)), 4)


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation rounded to 4 decimals."""
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    return round(float(np.sum(ra * rb) / denom), 4) if denom > 1e-9 else 0.0
