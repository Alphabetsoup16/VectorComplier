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
from .launch import AGENT_PRESETS, AgentPreset, build_agent_launch_env
from .mask import MaskOracle, apply_mask_to_logits
from .mlx_runtime import (
    LocalLatentRuntime,
    MlxQwenResidualBackend,
    ResidualExtractor,
    configure_mlx_metal_env,
    load_safetensors_selective,
)
from .router import (
    RouteDecision,
    UpstreamForwarder,
    build_verdict_assumptions,
    classify_request,
)
from .server import create_latent_http_server, detect_model_profile, resolve_server_assets

__all__ = [
    "AGENT_PRESETS",
    "AgentPreset",
    "LatentSession",
    "LocalLatentRuntime",
    "ManifoldClient",
    "ManifoldError",
    "MaskOracle",
    "MlxQwenResidualBackend",
    "ResidualExtractor",
    "RouteDecision",
    "UpstreamForwarder",
    "apply_mask_to_logits",
    "build_agent_launch_env",
    "build_verdict_assumptions",
    "classify_request",
    "configure_mlx_metal_env",
    "create_latent_http_server",
    "detect_model_profile",
    "encode_f16_b64",
    "encode_slice_memory",
    "ensure_manifold_binary",
    "ensure_model_asset",
    "find_manifold_binary",
    "load_safetensors_selective",
    "resolve_server_assets",
]

__version__ = "6.0.0"
