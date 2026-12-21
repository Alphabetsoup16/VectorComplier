#!/usr/bin/env python3
"""Benchmark batched PyO3 (`mask_step_batch` / `eval_cases_batch`) vs `manifold` subprocess pool."""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler.native_accel import AccelBackend, _find_vectorc_binary  # noqa: E402


def _make_mask_requests() -> list[dict[str, Any]]:
    base = [
        {"param_types": ["i32", "i32"], "result_type": "i32", "prefix_names": ["local_get_0"]},
        {
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "prefix_names": ["local_get_0", "local_get_1", "i32_add"],
        },
        {
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "prefix_names": ["local_get_0", "local_get_1", "i32_mul", "return"],
            "decode": True,
        },
        {
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "prefix_names": ["local_get_0", "local_set_1"],
        },
    ]
    return [dict(base[i % len(base)]) for i in range(16)]


def _make_eval_requests() -> list[dict[str, Any]]:
    arith_ir = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }
    loop_ir = {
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
    i64_ir = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i64", "i64"], "results": ["i64"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i64_mul"},
                {"op": "return"},
            ],
        },
    }
    mem_ir = {
        "program_ir_version": 2,
        "export_name": "run",
        "memory_pages": 1,
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_store8", "offset": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_load8_u", "offset": 0},
                {"op": "return"},
            ],
        },
    }
    imp_ir = {
        "program_ir_version": 2,
        "export_name": "run",
        "imports": [
            {
                "module": "std.bits",
                "name": "popcnt",
                "sig": {"params": ["i32"], "results": ["i32"]},
            }
        ],
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "call_import", "index": 0},
                {"op": "return"},
            ],
        },
    }
    families = [
        {
            "ir": arith_ir,
            "cases": [{"args": [i, i * 3 + 1], "expect": 4 * i + 1} for i in range(6)],
        },
        {
            "ir": loop_ir,
            "cases": [{"args": [n], "expect": n * (n - 1) // 2} for n in (5, 10, 20, 30, 50, 100)],
        },
        {
            "ir": i64_ir,
            "cases": [
                {
                    "args": [
                        {"type": "i64", "value": 100_000 + i},
                        {"type": "i64", "value": 100_000},
                    ],
                    "expect": {"type": "i64", "value": (100_000 + i) * 100_000},
                }
                for i in range(6)
            ],
        },
        {
            "ir": mem_ir,
            "cases": [
                {
                    "args": [0, 0x10 + i],
                    "memory_hex": "0000000000000000",
                    "expect": 0x10 + i,
                    "expect_memory_hex": f"{0x10 + i:02x}000000",
                }
                for i in range(6)
            ],
        },
        {
            "ir": imp_ir,
            "cases": [
                {"args": [v], "expect": bin(v).count("1")} for v in (0, 1, 7, 15, 0x55, 0xFF)
            ],
        },
    ]
    return [families[i % len(families)] for i in range(16)]


def _time_mask_subproc(manifold_bin: Path, reqs: list[dict[str, Any]]) -> tuple[float, list[Any]]:
    proc = subprocess.Popen(
        [str(manifold_bin), "mask-server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        for _ in range(4):
            proc.stdin.write(
                json.dumps({"mode": "typed_wasm", **reqs[0]}, separators=(",", ":")) + "\n"
            )
            proc.stdin.flush()
            proc.stdout.readline()
        t0 = time.perf_counter()
        out = []
        for req in reqs:
            proc.stdin.write(
                json.dumps({"mode": "typed_wasm", **req}, separators=(",", ":")) + "\n"
            )
            proc.stdin.flush()
            out.append(json.loads(proc.stdout.readline()))
        dt = (time.perf_counter() - t0) * 1000.0
        return dt, out
    finally:
        proc.stdin.close()
        proc.wait(timeout=3)


def main() -> None:
    manifold_bin = Path(_find_vectorc_binary()).with_name("manifold")
    mask_reqs = _make_mask_requests()
    eval_reqs = _make_eval_requests()

    with AccelBackend(prefer_native=True) as nat, AccelBackend(prefer_native=False) as sub:
        assert nat.is_native, "native _vc_py batch extension required"
        # Warmup
        for _ in range(5):
            nat.mask_step_batch(mask_reqs)
            nat.eval_cases_batch(eval_reqs)

        nat_mask_ms = []
        for _ in range(50):
            t0 = time.perf_counter()
            nat_m = nat.mask_step_batch(mask_reqs)
            nat_mask_ms.append((time.perf_counter() - t0) * 1000.0)

        sub_mask_ms = []
        sub_m = []
        for _ in range(20):
            dt, sub_m = _time_mask_subproc(manifold_bin, mask_reqs)
            sub_mask_ms.append(dt)

        # Verify mask parity (valid_token_names match)
        mask_parity = all(
            sorted(nm["valid_token_names"]) == sorted(sm["valid_token_names"])
            for nm, sm in zip(nat_m, sub_m, strict=True)
        )
        assert mask_parity, "mask_step_batch parity mismatch!"

        nat_eval_ms = []
        nat_e = []
        for _ in range(20):
            t0 = time.perf_counter()
            nat_e = nat.eval_cases_batch(eval_reqs)
            nat_eval_ms.append((time.perf_counter() - t0) * 1000.0)

        sub_eval_ms = []
        sub_e = []
        # Warmup subproc client
        sub.eval_cases_batch(eval_reqs[:2])
        for _ in range(5):
            t0 = time.perf_counter()
            sub_e = sub.eval_cases_batch(eval_reqs)
            sub_eval_ms.append((time.perf_counter() - t0) * 1000.0)

        eval_parity = all(
            (ne["all_passed"], ne["passed"], ne["trapped"])
            == (se["all_passed"], se["passed"], se["trapped"])
            for ne, se in zip(nat_e, sub_e, strict=True)
        )
        assert eval_parity, f"eval_cases_batch parity mismatch: {nat_e} vs {sub_e}"
        assert all(r["all_passed"] for r in nat_e)

    report = {
        "schema_version": 1,
        "suite": "vc_py_batch_accel_benchmark",
        "batch_size": 16,
        "cases_per_eval_item": 6,
        "mask_step_batch_16": {
            "native_pyo3_p50_ms": round(statistics.median(nat_mask_ms), 3),
            "subproc_mask_server_p50_ms": round(statistics.median(sub_mask_ms), 3),
            "speedup_x": round(statistics.median(sub_mask_ms) / statistics.median(nat_mask_ms), 2),
            "parity_ok": mask_parity,
        },
        "eval_cases_batch_16x6": {
            "native_pyo3_p50_ms": round(statistics.median(nat_eval_ms), 3),
            "subproc_mcp_p50_ms": round(statistics.median(sub_eval_ms), 3),
            "speedup_x": round(statistics.median(sub_eval_ms) / statistics.median(nat_eval_ms), 2),
            "parity_ok": eval_parity,
            "all_96_cases_passed": all(r["all_passed"] for r in nat_e),
        },
    }
    out_path = ROOT / "benchmarks" / "results" / "vc_py_batch_accel_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
