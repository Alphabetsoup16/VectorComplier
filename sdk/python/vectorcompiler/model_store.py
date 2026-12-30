"""Pinned, offline-first MLX model store shared by the SDK and manifold."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ._contracts import MODEL_DIR
from .auto import MODEL_ALIASES
from .mlx_runtime import load_native_wasm_head_metadata

BASE = MODEL_ALIASES["manifold-exec-4b-v5"]
ROOT = MODEL_DIR / "exec-4b"
BACKBONE = "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25"
FILES = {
    "config.json": "b5efdcf3b0035a3638e7228dad4d85f5c4a23f156eb7cdb0b44c8366a5d34d9b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model.safetensors.index.json": "f7825defe5865d179c3b593173d37056be5f202dcb7153985cf74e75ecf1628b",
    "model.safetensors": "e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d",
}
CORE = {
    "typed_decoder_v2.safetensors": "3eba601c1488f4f045f6cadec6bb7c232201f231ef6c2604666a27c90a1fdd8a",
    "typed_spec_encoder_v1.safetensors": "6b9907f806326b9b4403805df5e25ca05a6e4827bba59736d852efdda5597141",
}
DEFAULT = {"revision": BASE["hf_revision"], "sha256": BASE["head_sha256"]}


def _pin(data: dict[str, str]) -> dict[str, str]:
    if not isinstance(data, dict) or set(data) != {"revision", "sha256"}:
        raise ValueError("Invalid model update manifest")
    if not re.fullmatch("[0-9a-f]{40}", data["revision"]) or not re.fullmatch(
        "[0-9a-f]{64}", data["sha256"]
    ):
        raise ValueError("Expected an immutable Hub commit and SHA-256")
    return {"revision": data["revision"], "sha256": data["sha256"]}


def latest() -> dict[str, str] | None:
    """Only the owner-promoted, ABI-specific channel can change the head."""
    url = f"https://huggingface.co/{BASE['hf_repo']}/resolve/main/exec-4b-v1.json"
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            payload = response.read(1025)
            if len(payload) > 1024:
                raise ValueError("Oversized model update manifest")
            return _pin(json.loads(payload))
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        return None


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _fetch(url: str, path: Path, digest: str) -> None:
    if path.is_file() and _digest(path) == digest:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        h = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as response, stage.open("wb") as f:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                if f.tell() + len(block) > (
                    2300000000 if path.name == "model.safetensors" else 134217728
                ):
                    raise ValueError(f"Oversized artifact {path.name}")
                h.update(block)
                f.write(block)
        if h.hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        stage.replace(path)


def active() -> dict[str, str] | None:
    marker = ROOT / "active.json"
    return _pin(json.loads(marker.read_text())) if marker.is_file() else None


def _head(pin: dict[str, str]) -> Path:
    return ROOT / pin["sha256"] / str(BASE["head_file"])


def installed() -> tuple[dict[str, Any], Path, Path]:
    pin = active()
    if pin is None:
        raise ValueError("Run 'manifold models pull exec-4b' first")
    base = ROOT / BACKBONE
    for name, digest in FILES.items():
        if _digest(base / name) != digest:
            raise ValueError(f"Corrupt {name}. Run 'manifold models pull exec-4b' to repair")
    spec = dict(BASE, hf_revision=pin["revision"], head_sha256=pin["sha256"])
    return spec, base, _head(pin)


def install(pin: dict[str, str]) -> None:
    pin = _pin(pin)
    for name, digest in FILES.items():
        _fetch(
            f"https://huggingface.co/mlx-community/Qwen3-4B-4bit/resolve/{BACKBONE}/{name}",
            ROOT / BACKBONE / name,
            digest,
        )
    head = _head(pin)
    _fetch(
        f"https://huggingface.co/{BASE['hf_repo']}/resolve/{pin['revision']}/{head.name}",
        head,
        pin["sha256"],
    )
    meta = load_native_wasm_head_metadata(head)
    if (
        any(
            meta.get(k) != BASE[k]
            for k in ("vocab_size", "ir_vocab_version", "layer_split", "n_layers", "d_model")
        )
        or meta.get("source_model") != BASE["backbone"]
    ):
        raise ValueError("Head is incompatible with the exec-4b v5 interface")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        marker = Path(tmp) / "active.json"
        marker.write_text(json.dumps(pin))
        marker.replace(ROOT / "active.json")


def install_core() -> None:
    for name, digest in CORE.items():
        url = f"https://raw.githubusercontent.com/Alphabetsoup16/VectorComplier/3daf2d0f07f7dc9ca819ac17e9d49de1ee249cfb/models/{name}"
        path = ROOT.parent / name
        if path.exists() and _digest(path) != digest:
            raise ValueError(f"Refusing to replace a custom checkpoint at {path}")
        _fetch(url, path, digest)
