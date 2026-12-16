"""Thin Python SDK for VectorCompiler (`manifold` MCP + constrained logit-mask oracle)."""

from __future__ import annotations

from .client import ManifoldClient, ManifoldError, ensure_manifold_binary, find_manifold_binary
from .mask import MaskOracle, apply_mask_to_logits

__all__ = [
    "ManifoldClient",
    "ManifoldError",
    "MaskOracle",
    "apply_mask_to_logits",
    "ensure_manifold_binary",
    "find_manifold_binary",
]

__version__ = "0.3.0"
