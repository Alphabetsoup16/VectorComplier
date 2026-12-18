"""Quantize active v1.0.0 Safetensors checkpoints to hybrid F16 and prune legacy models."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx
from vc_mlx.checkpoints import update_model_manifest

ROOT = Path(__file__).resolve().parent.parent

ACTIVE_CHECKPOINTS: tuple[str, ...] = (
    "spec_encoder_caft_v2.safetensors",
    "decoder_v6_caft.safetensors",
    "intact_jump_v1.safetensors",
    "latent_feedback_proj_v1.safetensors",
    "latent_resampler_v1.safetensors",
    "nl_latent_bridge_v1.safetensors",
    "qwen25_latent_lora_v1.safetensors",
    "qwen4_latent_adapter_v1.safetensors",
    "llm_contextual_adapter_v1.safetensors",
    "typed_spec_encoder_v1.safetensors",
    "typed_decoder_v2.safetensors",
)


def quantize_file_hybrid_f16(path: Path) -> tuple[int, int, int, int]:
    """Cast 2D+ float32 weight matrices to float16 while keeping 1D norms/biases in float32."""
    before = path.stat().st_size
    loaded = mx.load(str(path), return_metadata=True)
    if isinstance(loaded, tuple):
        tensors, metadata = loaded
    else:
        tensors, metadata = loaded, {}

    out: dict[str, mx.array] = {}
    f16_count = 0
    f32_count = 0
    for name, arr in tensors.items():
        if arr.ndim >= 2 and arr.dtype in (mx.float32, mx.bfloat16):
            out[name] = arr.astype(mx.float16)
            f16_count += 1
        elif arr.dtype == mx.bfloat16:
            out[name] = arr.astype(mx.float32)
            f32_count += 1
        else:
            out[name] = arr
            if arr.dtype == mx.float16:
                f16_count += 1
            else:
                f32_count += 1

    mx.eval(*out.values())
    mx.save_safetensors(str(path), out, metadata=metadata or None)
    after = path.stat().st_size
    return before, after, f16_count, f32_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize active checkpoints to hybrid F16.")
    parser.add_argument(
        "--prune-legacy",
        action="store_true",
        help="Delete non-active legacy .safetensors checkpoints from models/",
    )
    args = parser.parse_args()

    models_dir = ROOT / "models"
    total_before = 0
    total_after = 0
    for name in ACTIVE_CHECKPOINTS:
        p = models_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"missing active checkpoint: {p}")
        before, after, f16_n, f32_n = quantize_file_hybrid_f16(p)
        total_before += before
        total_after += after
        print(
            f"  {name}: {before / (1024 * 1024):.2f} MB -> {after / (1024 * 1024):.2f} MB "
            f"(f16={f16_n}, f32={f32_n})"
        )

    if args.prune_legacy:
        active_set = set(ACTIVE_CHECKPOINTS)
        removed = 0
        for p in sorted(models_dir.glob("*.safetensors")):
            if p.name not in active_set:
                p.unlink()
                removed += 1
                print(f"  deleted legacy: {p.name}")
        print(f"Pruned {removed} legacy checkpoints.")

    manifest = update_model_manifest(ROOT)
    print(
        f"Active F16 total: {total_before / (1024 * 1024):.2f} MB -> "
        f"{total_after / (1024 * 1024):.2f} MB | updated {manifest}"
    )


if __name__ == "__main__":
    main()
