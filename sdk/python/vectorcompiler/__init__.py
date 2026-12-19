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
from .engine_tap import (
    EngineTapConfig,
    MlxPrefillTap,
    PyTorchLayerTapHook,
    SglangHiddenStateTap,
    TapCapture,
    VllmHiddenStateTap,
    sglang_model_runner_snippet,
    vllm_worker_patch_snippet,
)
from .gpu import run_metal_shader_mlx
from .latent import LatentSession, encode_f16_b64
from .launch import AGENT_PRESETS, AgentPreset, build_agent_launch_env
from .mask import MaskOracle, apply_mask_to_logits
from .mlx_runtime import (
    LocalLatentRuntime,
    MlxQwenResidualBackend,
    ResidualExtractor,
    configure_mlx_metal_env,
    load_native_wasm_head_metadata,
    load_safetensors_selective,
)
from .planner import (
    HierarchicalLatentPlanner,
    ModuleOutline,
    PlannedFuncSpec,
    compute_wavefront_levels,
)
from .prompt_conditioning import (
    PROMPT_CONDITIONING_NONE,
    PROMPT_CONDITIONING_SIG_HEADER_V1,
    format_row_prompt,
    format_sig_header_v1,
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
    "PROMPT_CONDITIONING_NONE",
    "PROMPT_CONDITIONING_SIG_HEADER_V1",
    "AgentPreset",
    "EngineTapConfig",
    "HierarchicalLatentPlanner",
    "LatentSession",
    "LocalLatentRuntime",
    "ManifoldClient",
    "ManifoldError",
    "MaskOracle",
    "MlxPrefillTap",
    "MlxQwenResidualBackend",
    "ModuleOutline",
    "PlannedFuncSpec",
    "PyTorchLayerTapHook",
    "ResidualExtractor",
    "RouteDecision",
    "SglangHiddenStateTap",
    "TapCapture",
    "UpstreamForwarder",
    "VllmHiddenStateTap",
    "apply_mask_to_logits",
    "build_agent_launch_env",
    "build_verdict_assumptions",
    "classify_request",
    "compute_wavefront_levels",
    "configure_mlx_metal_env",
    "create_latent_http_server",
    "detect_model_profile",
    "encode_f16_b64",
    "encode_slice_memory",
    "ensure_manifold_binary",
    "ensure_model_asset",
    "find_manifold_binary",
    "format_row_prompt",
    "format_sig_header_v1",
    "load_native_wasm_head_metadata",
    "load_safetensors_selective",
    "resolve_server_assets",
    "run_metal_shader_mlx",
    "sglang_model_runner_snippet",
    "vllm_worker_patch_snippet",
]

__version__ = "6.0.0"
