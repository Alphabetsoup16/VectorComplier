#!/usr/bin/env python3
"""Zero-code MLX Metal command-buffer tuning benchmark on 7B `MlxQwenResidualBackend`.

MLX reads `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER` once when initializing the
Metal backend (`import mlx.core`), so each configuration runs in its own isolated Python
subprocess. Measures warm Turn-1 14-layer extraction (`T in {8, 24, 48}`), warm Turn-2
4-layer soft-token refinement (`+4` probes), and verifies exact `0.0` numerical diff
against default MLX settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vc_mlx import write_clean_json  # noqa: E402

CACHE_MODELS_DIR = Path.home() / ".cache" / "vectorcompiler" / "models"
DEFAULT_7B_DIR = Path("/tmp/vc-cache/qwen25-coder-7b")

CONFIGS: list[tuple[str, int | None, int | None]] = [
    ("default", None, None),
    ("ops20_mb64", 20, 64),
    ("ops40_mb64", 40, 64),
    ("ops64_mb64", 64, 64),
    ("ops128_mb128", 128, 128),
    ("ops256_mb128", 256, 128),
]


def _single_worker(
    *,
    model_dir: Path,
    lora_path: Path | None,
    fb_proj_path: Path | None,
    fb_lora_path: Path | None,
    iters: int,
    ref_out: Path,
    out_json: Path,
) -> None:
    import mlx.core as mx
    from vectorcompiler import MlxQwenResidualBackend

    prompts = {
        "T08": "Return bitwise XOR of two integers a and b",
        "T24": (
            "Compute greatest common divisor of two 32-bit integers a and b using repeated "
            "unsigned modulo iteration in a tight loop until zero remainder."
        ),
        "T48": (
            "Given a pointer and length to an i32 array in linear WebAssembly memory, iterate "
            "over every element, add one, clamp negative entries to zero, accumulate the running "
            "weighted sum of squares across pairs of elements, and return the signed 32-bit total "
            "including any edge-case boundary conditions for empty or single-element buffers."
        ),
    }

    backend = MlxQwenResidualBackend(
        model_dir,
        layer_start=10,
        layer_end=14,
        max_enc_len=64,
        lora_weights=lora_path if lora_path and lora_path.is_file() else None,
        feedback_proj_weights=fb_proj_path if fb_proj_path and fb_proj_path.is_file() else None,
        feedback_lora_weights=fb_lora_path if fb_lora_path and fb_lora_path.is_file() else None,
    )
    t_load0 = time.perf_counter()
    backend.warmup()
    # Warm additional token lengths so shapeless Metal kernels settle before timing.
    for p in prompts.values():
        backend.extract_hidden_states(p)
    load_warmup_ms = (time.perf_counter() - t_load0) * 1000.0

    # Ensure token lengths match target buckets closely.
    actual_lens: dict[str, int] = {}
    turn1_stats: dict[str, dict[str, float]] = {}
    all_t1_samples: list[float] = []

    for label, p in prompts.items():
        h_probe = backend.extract_hidden_states(p)
        actual_lens[label] = int(h_probe.shape[0])
        # Un-cached prompt variations force fresh MLX execution on every iteration while
        # preserving exact sequence length (last few tokens change content cleanly).
        times_ms: list[float] = []
        for idx in range(iters):
            text_var = f"{p[:-1]}{chr(ord('a') + (idx % 26))}"
            t0 = time.perf_counter()
            h_res = backend.extract_hidden_states(text_var)
            _ = h_res.shape
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        all_t1_samples.extend(times_ms)
        turn1_stats[label] = {
            "tokens": int(h_probe.shape[0]),
            "median_ms": round(float(np.median(times_ms)), 3),
            "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
            "min_ms": round(float(np.min(times_ms)), 3),
        }

    # Turn-2 soft-token refinement timing when 7B Turn-2 assets exist.
    turn2_stats: dict[str, float] | None = None
    has_fb = fb_proj_path is not None and fb_proj_path.is_file()
    if has_fb:
        rng = np.random.default_rng(77)
        z_obs = rng.normal(0.0, 0.25, size=(256,)).astype(np.float32)
        z_spec = rng.normal(0.0, 0.25, size=(256,)).astype(np.float32)
        soft_warm = backend.project_feedback_tokens(z_obs, z_spec, 0.5)
        backend.refine_turn2_hidden(prompts["T24"], soft_warm)
        t2_ms: list[float] = []
        for idx in range(iters):
            pr_val = float((idx % 5) * 0.25)
            t0 = time.perf_counter()
            soft = backend.project_feedback_tokens(z_obs, z_spec, pr_val)
            h_t2 = backend.refine_turn2_hidden(prompts["T24"], soft)
            _ = h_t2.shape
            t2_ms.append((time.perf_counter() - t0) * 1000.0)
        turn2_stats = {
            "median_ms": round(float(np.median(t2_ms)), 3),
            "p95_ms": round(float(np.percentile(t2_ms, 95)), 3),
            "min_ms": round(float(np.min(t2_ms)), 3),
        }

    # Deterministic parity reference check on identical prompt.
    h_ref_vec = backend.extract_hidden_states(prompts["T24"]).astype(np.float32)
    ref_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(ref_out, h_ref_vec)

    mem_active_mb = round(mx.get_active_memory() / (1024 * 1024), 2)
    mem_peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 2)
    payload = {
        "mlx_version": str(mx.__version__),
        "env_max_ops_per_buffer": os.environ.get("MLX_MAX_OPS_PER_BUFFER"),
        "env_max_mb_per_buffer": os.environ.get("MLX_MAX_MB_PER_BUFFER"),
        "load_and_warmup_ms": round(load_warmup_ms, 2),
        "turn1_overall_median_ms": round(float(np.median(all_t1_samples)), 3),
        "turn1_overall_p95_ms": round(float(np.percentile(all_t1_samples, 95)), 3),
        "turn1_by_length": turn1_stats,
        "turn2_refine": turn2_stats,
        "active_gpu_mb": mem_active_mb,
        "peak_gpu_mb": mem_peak_mb,
        "ref_sha256": hashlib.sha256(h_ref_vec.tobytes()).hexdigest(),
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MLX Metal buffer thresholds on 7B")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_7B_DIR)
    parser.add_argument(
        "--lora-weights", type=Path, default=CACHE_MODELS_DIR / "qwen25_7b_mid_lora_v1.safetensors"
    )
    parser.add_argument(
        "--fb-proj-weights",
        type=Path,
        default=CACHE_MODELS_DIR / "direct_in_llm_feedback_proj_7b_v1.safetensors",
    )
    parser.add_argument(
        "--fb-lora-weights",
        type=Path,
        default=CACHE_MODELS_DIR / "qwen25_7b_feedback_lora_v1.safetensors",
    )
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "mlx_buffer_tuning_v81_results.json",
    )
    # Worker mode flags
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-ref", type=Path, default=None)
    parser.add_argument("--worker-out", type=Path, default=None)
    args = parser.parse_args()

    if args.worker:
        assert args.worker_ref is not None and args.worker_out is not None
        _single_worker(
            model_dir=args.model_dir,
            lora_path=args.lora_weights,
            fb_proj_path=args.fb_proj_weights,
            fb_lora_path=args.fb_lora_weights,
            iters=args.iters,
            ref_out=args.worker_ref,
            out_json=args.worker_out,
        )
        return

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        baseline_arr: np.ndarray | None = None
        baseline_t1_med: float | None = None

        for name, max_ops, max_mb in CONFIGS:
            env = os.environ.copy()
            env.pop("MLX_MAX_OPS_PER_BUFFER", None)
            env.pop("MLX_MAX_MB_PER_BUFFER", None)
            if max_ops is not None:
                env["MLX_MAX_OPS_PER_BUFFER"] = str(max_ops)
            if max_mb is not None:
                env["MLX_MAX_MB_PER_BUFFER"] = str(max_mb)

            ref_file = tmp / f"{name}_ref.npy"
            out_file = tmp / f"{name}_out.json"
            cmd = [
                sys.executable,
                __file__,
                "--worker",
                "--model-dir",
                str(args.model_dir),
                "--lora-weights",
                str(args.lora_weights),
                "--fb-proj-weights",
                str(args.fb_proj_weights),
                "--fb-lora-weights",
                str(args.fb_lora_weights),
                "--iters",
                str(args.iters),
                "--worker-ref",
                str(ref_file),
                "--worker-out",
                str(out_file),
            ]
            subprocess.run(cmd, check=True, env=env)
            data = json.loads(out_file.read_text(encoding="utf-8"))
            arr = np.load(ref_file)
            if baseline_arr is None:
                baseline_arr = arr
                baseline_t1_med = float(data["turn1_overall_median_ms"])
                max_diff = 0.0
                speedup = 1.0
            else:
                max_diff = float(np.max(np.abs(arr - baseline_arr)))
                assert baseline_t1_med is not None
                speedup = round(
                    baseline_t1_med / max(float(data["turn1_overall_median_ms"]), 1e-6), 4
                )

            row = {
                "config": name,
                "max_ops_per_buffer": max_ops,
                "max_mb_per_buffer": max_mb,
                "speedup_vs_default": speedup,
                "max_abs_diff_vs_default": max_diff,
                **data,
            }
            results.append(row)
            t2_str = (
                f"{data['turn2_refine']['median_ms']:.2f}ms"
                if isinstance(data.get("turn2_refine"), dict)
                else "n/a"
            )
            print(
                f"  [{name:12s}] ops={max_ops!s:>4s} mb={max_mb!s:>4s} -> "
                f"T1_med={data['turn1_overall_median_ms']:.2f}ms (p95={data['turn1_overall_p95_ms']:.2f}ms) "
                f"T2_med={t2_str} speedup={speedup:.3f}x diff={max_diff:.1e}"
            )

    best = min(results, key=lambda r: float(r["turn1_overall_median_ms"]))
    best_speedup = float(best["speedup_vs_default"])
    recommend_default = best["config"] != "default" and best_speedup >= 1.05

    summary = {
        "schema_version": 1,
        "bench": "mlx_metal_command_buffer_tuning_7b",
        "source_model": "Qwen2.5-Coder-7B-Instruct-4bit",
        "layers": "0..14 (+Mid-LoRA, +Turn2-4L)",
        "iters_per_length": args.iters,
        "best_config": best["config"],
        "best_max_ops_per_buffer": best["max_ops_per_buffer"],
        "best_max_mb_per_buffer": best["max_mb_per_buffer"],
        "best_speedup_vs_default": best_speedup,
        "recommend_default": recommend_default,
        "configs": results,
    }
    write_clean_json(args.out, summary)
    print(
        f"\nSaved buffer tuning results -> {args.out} (recommend_default={recommend_default}, best={best['config']} {best_speedup:.3f}x)"
    )


if __name__ == "__main__":
    main()
