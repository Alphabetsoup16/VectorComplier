"""Safetensors save/load helpers supporting both F32 and F16 checkpoints."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import numpy as np
from model import LatentProgramTransformer, _flatten_params

from .models import SpecEncoderCaftV1

DEFAULT_MODEL_ROLES: dict[str, str] = {
    "intact_jump_v1.safetensors": "default",
    "nl_latent_bridge_v1.safetensors": "default",
    "typed_decoder_v2.safetensors": "default",
    "typed_decoder_v3.safetensors": "default",
    "typed_spec_encoder_v1.safetensors": "default",
}

RELEASE_MODEL_ROLES: dict[str, str] = {
    "direct_latent_decoder_v1.safetensors": "default",
    "direct_feedback_proj_v1.safetensors": "default",
    "direct_in_llm_feedback_proj_v1.safetensors": "default",
    "qwen25_15b_feedback_lora_v1.safetensors": "default",
}


def update_model_manifest(
    root: Path,
    role_overrides: dict[str, str] | None = None,
    *,
    release_cache_dir: Path | None = None,
    release_repo: str = "Alphabetsoup16/VectorComplier",
    release_tag: str = "models-v6.0.0",
) -> Path:
    """Regenerate `models/manifest.json` (`schema_version: 2`) from local + release `.safetensors`."""
    roles = {**DEFAULT_MODEL_ROLES, **RELEASE_MODEL_ROLES, **(role_overrides or {})}
    models_dir = root / "models"
    cache_dir = release_cache_dir or (Path.home() / ".cache" / "vectorcompiler" / "models")
    entries: list[dict[str, object]] = []
    seen_names: set[str] = set()

    def _entry_for(p: Path, *, storage: str) -> dict[str, object]:
        data = p.read_bytes()
        hdr_len = struct.unpack("<Q", data[:8])[0]
        hdr = json.loads(data[8 : 8 + hdr_len])
        meta = hdr.get("__metadata__", {})
        arch = str(meta.get("arch", "unknown"))
        role = roles.get(p.name, "experimental")
        rec: dict[str, object] = {
            "path": f"models/{p.name}",
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "arch": arch,
            "role": role,
            "storage": storage,
        }
        if storage == "release":
            rec["asset"] = p.name
        return rec

    for p in sorted(models_dir.glob("*.safetensors")):
        seen_names.add(p.name)
        storage = "release" if p.name in RELEASE_MODEL_ROLES else "local"
        entries.append(_entry_for(p, storage=storage))

    for fname in sorted(RELEASE_MODEL_ROLES):
        if fname in seen_names:
            continue
        cached = cache_dir / fname
        if cached.is_file():
            seen_names.add(fname)
            entries.append(_entry_for(cached, storage="release"))

    entries.sort(key=lambda e: str(e["path"]))
    out = models_dir / "manifest.json"
    out.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "release_repo": release_repo,
                "release_tag": release_tag,
                "models": entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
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


def save_packed_sequence_cache(
    path: Path | str,
    seqs_by_name: dict[str, list[Any]],
) -> None:
    """Persist variable-length `[T_i, D]` f16 sequence lists into one packed `.safetensors` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, mx.array] = {}
    for name, seqs in seqs_by_name.items():
        if not seqs:
            tensors[f"{name}_data"] = mx.zeros((0, 1), dtype=mx.float16)
            tensors[f"{name}_offsets"] = mx.zeros((1,), dtype=mx.int32)
            continue
        offsets = np.zeros(len(seqs) + 1, dtype=np.int32)
        parts: list[np.ndarray] = []
        cur = 0
        for idx, seq in enumerate(seqs):
            arr = np.ascontiguousarray(seq, dtype=np.float16)
            cur += int(arr.shape[0])
            offsets[idx + 1] = cur
            parts.append(arr)
        packed = np.concatenate(parts, axis=0)
        tensors[f"{name}_data"] = mx.array(packed)
        tensors[f"{name}_offsets"] = mx.array(offsets)
    if tensors:
        mx.eval(*tensors.values())
    mx.save_safetensors(str(out_path), tensors)


def load_packed_sequence_cache(
    path: Path | str,
    names: tuple[str, ...],
) -> dict[str, list[np.ndarray]]:
    """Load packed `.safetensors` sequence lists as zero-copy NumPy slices per sequence."""
    raw_loaded = mx.load(str(path))
    tensors = raw_loaded[0] if isinstance(raw_loaded, tuple) else raw_loaded
    result: dict[str, list[np.ndarray]] = {}
    for name in names:
        data_mx = tensors[f"{name}_data"]
        offs_mx = tensors[f"{name}_offsets"]
        mx.eval(data_mx, offs_mx)
        data_np = np.array(data_mx, copy=False)
        offs_np = np.array(offs_mx, copy=False)
        n = max(0, int(offs_np.shape[0]) - 1)
        result[name] = [data_np[int(offs_np[i]) : int(offs_np[i + 1])] for i in range(n)]
    return result
