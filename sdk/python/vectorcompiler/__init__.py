"""Thin Python SDK for VectorCompiler (`manifold` MCP + constrained logit-mask oracle)."""

from __future__ import annotations

from .client import (
    ManifoldClient,
    ManifoldError,
    encode_slice_memory,
    ensure_manifold_binary,
    ensure_model_asset,
    find_manifold_binary,
)
from .latent import LatentSession, encode_f16_b64
from .mask import MaskOracle, apply_mask_to_logits

__all__ = [
    "LatentSession",
    "ManifoldClient",
    "ManifoldError",
    "MaskOracle",
    "apply_mask_to_logits",
    "encode_f16_b64",
    "encode_slice_memory",
    "ensure_manifold_binary",
    "ensure_model_asset",
    "find_manifold_binary",
]

__version__ = "5.0.0"
