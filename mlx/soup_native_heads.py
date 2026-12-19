#!/usr/bin/env python3
"""Linear model soup blender for compatible native Wasm head checkpoints.

Blends two `qwen25_native_wasm_head_v1` safetensors checkpoints in float32:
    W_soup = (1 - alpha) * W_a + alpha * W_b

Preserves `emb_scale` in float32 and writes all other tensors in float16.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mlx.core as mx

REQUIRED_ARCH = "qwen25_native_wasm_head_v1"
MATCHED_META_KEYS = (
    "arch",
    "d_model",
    "layer_split",
    "num_think_tokens",
    "prompt_conditioning",
)


def blend_safetensors_linear(
    path_a: Path,
    path_b: Path,
    alpha: float,
    out_path: Path,
) -> dict[str, Any]:
    """Linearly interpolate two compatible native Wasm head checkpoints."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")

    weights_a, meta_a = mx.load(str(path_a), return_metadata=True)
    weights_b, meta_b = mx.load(str(path_b), return_metadata=True)

    meta_a = dict(meta_a or {})
    meta_b = dict(meta_b or {})

    if meta_a.get("arch") != REQUIRED_ARCH:
        raise ValueError(f"ckpt-a arch must be {REQUIRED_ARCH!r}, got {meta_a.get('arch')!r}")
    if meta_b.get("arch") != REQUIRED_ARCH:
        raise ValueError(f"ckpt-b arch must be {REQUIRED_ARCH!r}, got {meta_b.get('arch')!r}")

    for key in MATCHED_META_KEYS:
        val_a = meta_a.get(key)
        val_b = meta_b.get(key)
        if val_a != val_b:
            raise ValueError(f"Metadata mismatch on {key!r}: {val_a!r} != {val_b!r}")

    keys_a = set(weights_a.keys())
    keys_b = set(weights_b.keys())
    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)[:5]
        only_b = sorted(keys_b - keys_a)[:5]
        raise ValueError(f"Tensor key mismatch: only_in_a={only_a}, only_in_b={only_b}")

    one_minus_alpha = 1.0 - alpha
    blended: dict[str, mx.array] = {}
    for key in sorted(keys_a):
        ta = weights_a[key]
        tb = weights_b[key]
        if ta.shape != tb.shape:
            raise ValueError(f"Shape mismatch on {key!r}: {ta.shape} != {tb.shape}")
        mixed = ta.astype(mx.float32) * one_minus_alpha + tb.astype(mx.float32) * alpha
        target_dtype = mx.float32 if key == "emb_scale" else mx.float16
        blended[key] = mixed.astype(target_dtype)

    out_meta = dict(meta_a)
    out_meta["soup_parents"] = json.dumps([path_a.name, path_b.name])
    out_meta["soup_alpha"] = f"{alpha:.6f}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_path), blended, metadata=out_meta)
    return {
        "out_path": str(out_path),
        "alpha": alpha,
        "num_keys": len(blended),
        "parents": [path_a.name, path_b.name],
        "metadata": out_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Linearly blend two compatible native Wasm head checkpoints."
    )
    parser.add_argument("--ckpt-a", type=Path, required=True)
    parser.add_argument("--ckpt-b", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    summary = blend_safetensors_linear(
        path_a=args.ckpt_a,
        path_b=args.ckpt_b,
        alpha=args.alpha,
        out_path=args.out,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
