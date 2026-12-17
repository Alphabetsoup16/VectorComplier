"""Safetensors save/load helpers supporting both F32 and F16 checkpoints."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Literal

import mlx.core as mx
from model import LatentProgramTransformer, _flatten_params

from .models import (
    VALUE_BINS,
    Z_DIM,
    LatentFlowV1,
    SpecEncoderCaftV1,
    ValueExpertCaftV1,
    ValueExpertV1,
)

DEFAULT_MODEL_ROLES: dict[str, str] = {
    "decoder_v1.safetensors": "legacy",
    "decoder_v2.safetensors": "legacy",
    "decoder_v3.safetensors": "default",
    "decoder_v4.safetensors": "experimental",
    "decoder_v5.safetensors": "experimental",
    "decoder_v6_caft.safetensors": "experimental",
    "exedec_v1.safetensors": "experimental",
    "latent_flow_v1.safetensors": "default",
    "latent_flow_v2.safetensors": "experimental",
    "neural_executor_v1.safetensors": "experimental",
    "spec_encoder_caft_v1.safetensors": "experimental",
    "spec_encoder_caft_v2.safetensors": "experimental",
    "spec_encoder_v1.safetensors": "legacy",
    "spec_encoder_v2.safetensors": "legacy",
    "spec_encoder_v3.safetensors": "default",
    "typed_decoder_v1.safetensors": "experimental",
    "value_expert_caft_v1.safetensors": "experimental",
    "value_expert_v1.safetensors": "legacy",
    "value_expert_v2.safetensors": "default",
}


def update_model_manifest(
    root: Path,
    role_overrides: dict[str, str] | None = None,
) -> Path:
    """Regenerate `models/manifest.json` from all `.safetensors` in `root / 'models'`."""
    roles = {**DEFAULT_MODEL_ROLES, **(role_overrides or {})}
    models_dir = root / "models"
    entries: list[dict[str, object]] = []
    for p in sorted(models_dir.glob("*.safetensors")):
        data = p.read_bytes()
        hdr_len = struct.unpack("<Q", data[:8])[0]
        hdr = json.loads(data[8 : 8 + hdr_len])
        meta = hdr.get("__metadata__", {})
        arch = str(meta.get("arch", "unknown"))
        role = roles.get(p.name, "experimental")
        entries.append(
            {
                "path": f"models/{p.name}",
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "arch": arch,
                "role": role,
            }
        )
    out = models_dir / "manifest.json"
    out.write_text(json.dumps({"schema_version": 1, "models": entries}, indent=2) + "\n")
    return out


def cast_weight_dict(
    flat: dict[str, mx.array], dtype: Literal["f32", "f16"]
) -> dict[str, mx.array]:
    """Cast a flat parameter dictionary to `float32` or `float16` cleanly."""
    if dtype == "f32":
        return {k: v.astype(mx.float32) for k, v in flat.items()}
    if dtype == "f16":
        return {k: v.astype(mx.float16) for k, v in flat.items()}
    raise ValueError(f"unsupported dtype {dtype!r} (expected 'f32' or 'f16')")


def save_safetensors(
    flat: dict[str, mx.array],
    path: Path | str,
    *,
    metadata: dict[str, str] | None = None,
    dtype: Literal["f32", "f16"] = "f32",
) -> None:
    """Evaluate and persist a flat weight map as Safetensors with optional F16 quantization."""
    casted = cast_weight_dict(flat, dtype)
    mx.eval(*casted.values())
    mx.save_safetensors(str(path), casted, metadata=metadata)


def save_value_safetensors(
    model: ValueExpertV1, path: Path, *, dtype: Literal["f32", "f16"] = "f32"
) -> None:
    meta = {
        "arch": "value_expert_v1",
        "z_dim": str(model.z_dim),
        "hidden_dim": str(model.hidden_dim),
        "num_bins": str(model.num_bins),
    }
    save_safetensors(_flatten_params(model.parameters()), path, metadata=meta, dtype=dtype)


def load_value_safetensors(path: Path) -> ValueExpertV1:
    w, meta = mx.load(str(path), return_metadata=True)
    hidden = int(meta.get("hidden_dim", "256"))
    critic = ValueExpertV1(z_dim=Z_DIM, hidden_dim=hidden, num_bins=VALUE_BINS)
    critic.load_weights([(k, v.astype(mx.float32)) for k, v in w.items()])
    mx.eval(critic.parameters())
    return critic


def save_flow_safetensors(
    model: LatentFlowV1, path: Path, *, dtype: Literal["f32", "f16"] = "f32"
) -> None:
    meta = {
        "arch": "latent_flow_v1",
        "z_dim": str(model.z_dim),
        "t_dim": str(model.t_dim),
        "hidden_dim": str(model.hidden_dim),
        "n_steps": str(model.n_steps),
    }
    save_safetensors(_flatten_params(model.parameters()), path, metadata=meta, dtype=dtype)


def load_flow_safetensors(path: Path) -> LatentFlowV1:
    w, meta = mx.load(str(path), return_metadata=True)
    hidden = int(meta.get("hidden_dim", "384"))
    steps = int(meta.get("n_steps", "8"))
    flow = LatentFlowV1(z_dim=Z_DIM, t_dim=16, hidden_dim=hidden, n_steps=steps)
    flow.load_weights([(k, v.astype(mx.float32)) for k, v in w.items()])
    mx.eval(flow.parameters())
    return flow


def save_decoder_v4_safetensors(
    decoder: LatentProgramTransformer,
    adv_embed: mx.array,
    path: Path,
    *,
    dtype: Literal["f32", "f16"] = "f32",
) -> None:
    flat = _flatten_params(decoder.parameters())
    flat["adv_embed.weight"] = adv_embed.astype(mx.float32)
    meta = {k: str(v) for k, v in decoder.cfg.items()}
    save_safetensors(flat, path, metadata=meta, dtype=dtype)


def save_caft_encoder(
    enc: SpecEncoderCaftV1, path: Path, *, dtype: Literal["f32", "f16"] = "f32"
) -> None:
    meta = {"arch": "spec_encoder_caft_v1", "z_dim": str(enc.z_dim)}
    save_safetensors(_flatten_params(enc.parameters()), path, metadata=meta, dtype=dtype)


def save_caft_value(
    model: ValueExpertCaftV1, path: Path, *, dtype: Literal["f32", "f16"] = "f32"
) -> None:
    meta = {
        "arch": "value_expert_caft_v1",
        "z_dim": str(model.z_dim),
        "hidden_dim": str(model.hidden_dim),
        "num_bins": str(model.num_bins),
        "num_prog_slots": str(model.num_prog_slots),
        "part_dim": str(model.part_dim),
    }
    save_safetensors(_flatten_params(model.parameters()), path, metadata=meta, dtype=dtype)
