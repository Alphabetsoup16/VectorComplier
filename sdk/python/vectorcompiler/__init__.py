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
from .mlx_runtime import (
    LocalLatentRuntime,
    MlxQwenResidualBackend,
    ResidualExtractor,
    configure_mlx_metal_env,
    load_safetensors_selective,
)
from .server import create_latent_http_server

__all__ = [
    "LatentSession",
    "LocalLatentRuntime",
    "ManifoldClient",
    "ManifoldError",
    "MaskOracle",
    "MlxQwenResidualBackend",
    "ResidualExtractor",
    "apply_mask_to_logits",
    "configure_mlx_metal_env",
    "create_latent_http_server",
    "encode_f16_b64",
    "encode_slice_memory",
    "ensure_manifold_binary",
    "ensure_model_asset",
    "find_manifold_binary",
    "load_safetensors_selective",
]

__version__ = "6.0.0"
