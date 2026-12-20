#!/usr/bin/env python3
"""Benchmark `AutonomousWavefrontPlanner` across 10 natural-language multi-phase specs."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import AutonomousWavefrontPlanner, ManifoldClient  # noqa: E402

OUT_JSON = ROOT / "benchmarks" / "results" / "autonomous_planner_v36_results.json"


def _build_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": "auto_nested_tri_sum_1",
            "prompt": "Compute nested triangle double sum of ((i+j)^2 + i*j) for 0 <= j <= i < n.",
            "expect_pattern": "nested_triangular_sum",
            "cases": [[[0], 0], [[1], 0], [[3], 41], [[5], 375]],
        },
        {
            "id": "auto_nested_tri_sum_2",
            "prompt": "Run a double sum over triangle indices i and j.",
            "expect_pattern": "nested_triangular_sum",
            "cases": [[[0], 0], [[2], 6], [[4], 145]],
        },
        {
            "id": "auto_clamp_accum_1",
            "prompt": "Clamp negative inputs to zero, subtract offset, then accumulate clipped sum.",
            "expect_pattern": "clamp_and_accumulate",
            "cases": [[[-5, 3], 0], [[10, 4], 20], [[7, 2], 14]],
        },
        {
            "id": "auto_clamp_accum_2",
            "prompt": "Return clipped sum with non-negative clamp and offset.",
            "expect_pattern": "clamp_and_accumulate",
            "cases": [[[0, 5], 0], [[12, 3], 24]],
        },
        {
            "id": "auto_bit_mix_fold_1",
            "prompt": "Iterative XOR bit mix and loop fold checksum over n rounds.",
            "expect_pattern": "bit_mix_and_fold",
            "cases": [[[0, 7], 7], [[1, 5], 160], [[2, 5], 5151]],
        },
        {
            "id": "auto_bit_mix_fold_2",
            "prompt": "Hash loop step mixing accumulator with xor.",
            "expect_pattern": "bit_mix_and_fold",
            "cases": [[[0, 11], 11], [[1, 1], 32]],
        },
        {
            "id": "auto_diff_square_1",
            "prompt": "Compute squared difference (a - b)^2 and reduce.",
            "expect_pattern": "diff_square_and_reduce",
            "cases": [[[10, 3], 49], [[-2, 5], 49], [[9, 9], 0]],
        },
        {
            "id": "auto_poly_1",
            "prompt": "Evaluate quadratic polynomial x^2 + 2*x + 1 via helper stages.",
            "expect_pattern": "polynomial_pipeline",
            "cases": [[[0], 1], [[4], 25], [[-3], 4], [[10], 121]],
        },
        {
            "id": "auto_scale_bias_1",
            "prompt": "Scale input a by factor b then add bias offset c.",
            "expect_pattern": "scale_bias_pipeline",
            "cases": [[[2, 3, 5], 11], [[317, 241, 19], 76416]],
        },
        {
            "id": "auto_affine_fallback_1",
            "prompt": "Two-stage multiply and combine three integers.",
            "expect_pattern": "two_stage_affine_reduce",
            "cases": [[[10, 12, 7], 127], [[-4, 9, 2], -34]],
        },
    ]


def main() -> None:
    t0 = time.perf_counter()
    tasks = _build_tasks()
    details: list[dict[str, Any]] = []
    passed = 0
    pattern_hits = 0

    with ManifoldClient() as mc:
        planner = AutonomousWavefrontPlanner(mc)
        for t in tasks:
            ts = time.perf_counter()
            res = planner.plan_and_verify(t["prompt"], e2e_cases=t["cases"])
            ms = round((time.perf_counter() - ts) * 1000.0, 2)
            pat_ok = res.pattern == t["expect_pattern"]
            if pat_ok:
                pattern_hits += 1
            if res.ok:
                passed += 1
            details.append(
                {
                    "id": t["id"],
                    "expected_pattern": t["expect_pattern"],
                    "detected_pattern": res.pattern,
                    "pattern_ok": pat_ok,
                    "wavefront_levels": res.wavefront_levels,
                    "cases_count": len(t["cases"]),
                    "ok": res.ok,
                    "ms": ms,
                }
            )

    payload = {
        "schema_version": 1,
        "suite": "AutonomousPlanner_v36",
        "tasks": len(tasks),
        "pattern_accuracy": f"{pattern_hits}/{len(tasks)}",
        "verified_passed": f"{passed}/{len(tasks)}",
        "code_tokens_emitted_total": 0,
        "total_seconds": round(time.perf_counter() - t0, 3),
        "details": details,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"DONE AutonomousPlanner_v36: pattern={payload['pattern_accuracy']} "
        f"passed={payload['verified_passed']} total={payload['total_seconds']}s -> {OUT_JSON}"
    )
    if passed != len(tasks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
