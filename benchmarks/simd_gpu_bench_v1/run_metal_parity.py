#!/usr/bin/env python3
"""Run live Apple Silicon Metal GPU parity & latency checks for SimdGpuBench_v1 (`v27`)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import ManifoldClient, run_metal_shader_mlx


def _run_kernel(artifact: dict[str, object], kid: str, n: int) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    f32_a = rng.uniform(-4.0, 4.0, size=n).astype(np.float32)
    f32_b = rng.uniform(-4.0, 4.0, size=n).astype(np.float32)
    i32_a = rng.integers(-1000, 1000, size=n, dtype=np.int32)
    i32_b = rng.integers(-1000, 1000, size=n, dtype=np.int32)

    if kid == "f32_vec_add":
        inputs = [mx.array(f32_a), mx.array(f32_b)]
        ref = f32_a + f32_b
    elif kid == "f32_saxpy":
        alpha = np.array([2.5], dtype=np.float32)
        inputs = [mx.array(f32_a), mx.array(f32_b), mx.array(alpha)]
        ref = 2.5 * f32_a + f32_b
    elif kid == "f32_relu":
        inputs = [mx.array(f32_a)]
        ref = np.maximum(f32_a, np.float32(0.0))
    elif kid == "f32_scale_bias":
        scale = np.array([1.5], dtype=np.float32)
        bias = np.array([-0.75], dtype=np.float32)
        inputs = [mx.array(f32_a), mx.array(scale), mx.array(bias)]
        ref = f32_a * np.float32(1.5) + np.float32(-0.75)
    elif kid == "i32_vec_add":
        inputs = [mx.array(i32_a), mx.array(i32_b)]
        ref = (i32_a + i32_b).astype(np.int32)
    elif kid == "i32_xor_mask":
        mask = np.array([0x5A5A1234], dtype=np.int32)
        inputs = [mx.array(i32_a), mx.array(mask)]
        ref = (i32_a ^ np.int32(0x5A5A1234)).astype(np.int32)
    elif kid == "i32_dot_product":
        n_buf = mx.array([n], dtype=mx.uint32)
        inputs = [mx.array(i32_a), mx.array(i32_b), n_buf]
        ref = np.array([np.sum(i32_a.astype(np.int64) * i32_b.astype(np.int64), dtype=np.int32)])
    elif kid == "f32_dot_product":
        n_buf = mx.array([n], dtype=mx.uint32)
        inputs = [mx.array(f32_a), mx.array(f32_b), n_buf]
        ref = np.array([np.dot(f32_a, f32_b)], dtype=np.float32)
    else:
        raise ValueError(f"unexpected kernel {kid}")

    # Warmup compile
    _ = run_metal_shader_mlx(artifact, inputs, length=n)
    t0 = time.perf_counter()
    out = run_metal_shader_mlx(artifact, inputs, length=n)
    gpu_ms = (time.perf_counter() - t0) * 1000.0
    got = np.array(out, copy=False)
    if kid.startswith("i32_"):
        max_diff = float(np.max(np.abs(got.astype(np.int64) - ref.astype(np.int64))))
        assert max_diff == 0.0, f"{kid} N={n} exact i32 mismatch: max_diff={max_diff}"
    else:
        max_diff = float(np.max(np.abs(got - ref)))
        tol = 5e-2 if kid == "f32_dot_product" else 1e-4
        assert max_diff <= tol, f"{kid} N={n} f32 mismatch: max_diff={max_diff} > {tol}"
    return round(gpu_ms, 3), max_diff


def main() -> None:
    suite_path = ROOT / "benchmarks" / "simd_gpu_bench_v1" / "suite.json"
    res_path = ROOT / "benchmarks" / "results" / "simd_gpu_bench_v1_results.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    results = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {}
    by_id = {str(k["id"]): k for k in results.get("kernels", [])}

    metal_passed = 0
    with ManifoldClient() as mc:
        for k in suite["kernels"]:
            kid = str(k["id"])
            art = mc.emit_gpu(ir=k["ir"], gpu_target="metal")
            ms_4k, diff_4k = _run_kernel(art, kid, 4096)
            ms_64k, diff_64k = _run_kernel(art, kid, 65536)
            entry = by_id.setdefault(kid, {"id": kid})
            entry["metal_live_4k_ms"] = ms_4k
            entry["metal_live_64k_ms"] = ms_64k
            entry["metal_max_diff_4k"] = diff_4k
            entry["metal_max_diff_64k"] = diff_64k
            entry["metal_live_passed"] = True
            metal_passed += 1
            print(
                f"  OK {kid:18s} 4K={ms_4k:6.3f}ms (diff={diff_4k:.2e}) "
                f"64K={ms_64k:6.3f}ms (diff={diff_64k:.2e})"
            )

    results["metal_device"] = str(mx.default_device())
    results["metal_live_passed"] = metal_passed
    results["metal_live_total"] = len(suite["kernels"])
    results["kernels"] = list(by_id.values())
    res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Metal GPU parity complete: {metal_passed}/{len(suite['kernels'])} passed -> {res_path}")


if __name__ == "__main__":
    main()
