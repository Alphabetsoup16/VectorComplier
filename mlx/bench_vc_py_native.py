#!/usr/bin/env python3
"""Benchmark in-process PyO3 `vectorcompiler._vc_py` vs stdio MCP `manifold`/`vectorc` subprocess.

Runs `warmup` iterations followed by `iters` timed iterations for:
  1. `mask_step` (typed Wasm stack-automaton mask transition)
  2. `compile_wasm` (Program IR v2 validation + Wasm lowering)
  3. `execute_wasm` (fuel-metered Wasmtime execution, arithmetic + loop kernels)

Asserts 100% output equivalence across both backends and writes:
  `benchmarks/results/vc_py_native_accel_results.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler.native_accel import AccelBackend, has_native_accel  # noqa: E402

ARITH_IR: dict[str, Any] = {
    "program_ir_version": 2,
    "export_name": "run",
    "func": {
        "sig": {"params": ["i32", "i32", "i32"], "results": ["i32"]},
        "locals": [],
        "body": [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_mul"},
            {"op": "local_get", "index": 2},
            {"op": "i32_add"},
            {"op": "return"},
        ],
    },
}

LOOP_IR: dict[str, Any] = {
    "program_ir_version": 2,
    "export_name": "run",
    "func": {
        "sig": {"params": ["i32"], "results": ["i32"]},
        "locals": ["i32", "i32"],
        "body": [
            {
                "op": "loop",
                "body": [
                    {"op": "local_get", "index": 1},
                    {"op": "local_get", "index": 0},
                    {"op": "i32_lt_s"},
                    {
                        "op": "if_else",
                        "then_body": [
                            {"op": "local_get", "index": 2},
                            {"op": "local_get", "index": 1},
                            {"op": "i32_add"},
                            {"op": "local_set", "index": 2},
                            {"op": "local_get", "index": 1},
                            {"op": "i32_const", "value": 1},
                            {"op": "i32_add"},
                            {"op": "local_set", "index": 1},
                            {"op": "br", "depth": 1},
                        ],
                        "else_body": [],
                    },
                ],
            },
            {"op": "local_get", "index": 2},
            {"op": "return"},
        ],
    },
}


def _stats(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def _bench(fn: Any, warmup: int, iters: int) -> tuple[Any, dict[str, float]]:
    last: Any = None
    for _ in range(warmup):
        last = fn()
    times: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        last = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return last, _stats(times)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyO3 _vc_py vs ManifoldClient fallback")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "vc_py_native_accel_results.json",
    )
    args = parser.parse_args()

    if not has_native_accel():
        raise SystemExit(
            "vectorcompiler._vc_py is not installed; run maturin develop --release first"
        )

    results: dict[str, Any] = {
        "schema_version": 1,
        "suite": "vc_py_native_accel_benchmark",
        "warmup": args.warmup,
        "iters": args.iters,
        "benchmarks": {},
        "equivalence_checks": {},
    }

    with (
        AccelBackend(prefer_native=True) as native,
        AccelBackend(prefer_native=False) as subproc,
    ):
        assert native.is_native and not subproc.is_native

        # 1. mask_step
        m_nat, t_m_nat = _bench(
            lambda: native.mask_step(["i32", "i32", "i32"], "i32", [], max_tokens=48),
            args.warmup,
            args.iters,
        )
        m_sub, t_m_sub = _bench(
            lambda: subproc.mask_step(["i32", "i32", "i32"], "i32", [], max_tokens=48),
            args.warmup,
            args.iters,
        )
        mask_eq = (
            m_nat["valid_mask"] == m_sub["valid_mask"]
            and m_nat["vocab_size"] == m_sub["vocab_size"]
        )
        results["equivalence_checks"]["mask_step"] = bool(mask_eq)
        results["benchmarks"]["mask_step"] = {
            "native_pyo3": t_m_nat,
            "manifold_subprocess": t_m_sub,
            "speedup_median_x": round(t_m_sub["median_ms"] / max(1e-9, t_m_nat["median_ms"]), 2),
        }

        # 2. compile_wasm (arithmetic kernel)
        w_nat, t_c_nat = _bench(lambda: native.compile_wasm(ARITH_IR), args.warmup, args.iters)
        w_sub, t_c_sub = _bench(
            lambda: subproc.compile_wasm(ARITH_IR),
            min(args.warmup, 5),
            min(args.iters, 100),
        )
        comp_eq = w_nat == w_sub
        results["equivalence_checks"]["compile_wasm_arith"] = bool(comp_eq)
        results["benchmarks"]["compile_wasm_arith"] = {
            "wasm_bytes": len(w_nat),
            "subproc_iters": min(args.iters, 100),
            "native_pyo3": t_c_nat,
            "manifold_subprocess": t_c_sub,
            "speedup_median_x": round(t_c_sub["median_ms"] / max(1e-9, t_c_nat["median_ms"]), 2),
        }

        # 3. execute_wasm (arithmetic kernel)
        r_nat_a, t_ea_nat = _bench(
            lambda: native.execute_wasm(wasm_bytes=w_nat, args=[317, 241, 19], fuel=50_000),
            args.warmup,
            args.iters,
        )
        r_sub_a, t_ea_sub = _bench(
            lambda: subproc.execute_wasm(wasm_bytes=w_sub, args=[317, 241, 19], fuel=50_000),
            min(args.warmup, 5),
            min(args.iters, 100),
        )
        ea_eq = r_nat_a["result"] == 76416 and r_sub_a["result"] == 76416
        results["equivalence_checks"]["execute_wasm_arith"] = bool(ea_eq)
        results["benchmarks"]["execute_wasm_arith"] = {
            "result": int(r_nat_a["result"]),
            "subproc_iters": min(args.iters, 100),
            "native_pyo3": t_ea_nat,
            "manifold_subprocess": t_ea_sub,
            "speedup_median_x": round(t_ea_sub["median_ms"] / max(1e-9, t_ea_nat["median_ms"]), 2),
        }

        # 4. execute_wasm (loop kernel sum 0..99 == 4950)
        wl_nat = native.compile_wasm(LOOP_IR)
        wl_sub = subproc.compile_wasm(LOOP_IR)
        r_nat_l, t_el_nat = _bench(
            lambda: native.execute_wasm(wasm_bytes=wl_nat, args=[100], fuel=50_000),
            args.warmup,
            args.iters,
        )
        r_sub_l, t_el_sub = _bench(
            lambda: subproc.execute_wasm(wasm_bytes=wl_sub, args=[100], fuel=50_000),
            min(args.warmup, 5),
            min(args.iters, 100),
        )
        el_eq = r_nat_l["result"] == 4950 and r_sub_l["result"] == 4950
        results["equivalence_checks"]["execute_wasm_loop"] = bool(el_eq)
        results["benchmarks"]["execute_wasm_loop"] = {
            "result": int(r_nat_l["result"]),
            "subproc_iters": min(args.iters, 100),
            "native_pyo3": t_el_nat,
            "manifold_subprocess": t_el_sub,
            "speedup_median_x": round(t_el_sub["median_ms"] / max(1e-9, t_el_nat["median_ms"]), 2),
        }

    all_eq = all(results["equivalence_checks"].values())
    results["all_equivalent"] = all_eq
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    if not all_eq:
        raise SystemExit("Equivalence check failed!")


if __name__ == "__main__":
    main()
