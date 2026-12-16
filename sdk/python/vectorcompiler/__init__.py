"""Thin Python SDK for VectorCompiler (`manifold` MCP + constrained logit-mask oracle)."""

from __future__ import annotations

from .client import ManifoldClient, ManifoldError, find_manifold_binary
from .mask import MaskOracle, apply_mask_to_logits

__all__ = [
    "ManifoldClient",
    "ManifoldError",
    "MaskOracle",
    "apply_mask_to_logits",
    "find_manifold_binary",
]

__version__ = "0.2.0"
