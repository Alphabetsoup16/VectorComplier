#!/usr/bin/env python3
"""Export all 6 VectorCompiler benchmark suites (296 tasks) into one JSON bundle for cloud eval.

Exports:
- `plb_40` (40 zero-shot tasks)
- `order_20` (20 order-sensitivity tasks)
- `slice_16` (16 memory slice tasks)
- `comp_20` (20 compositional helper/import tasks)
- `algo_160` (160 algorithmic tasks, 23 with `ref_tokens > 48`)
- `external_transfer_40` (40 sealed external transfer tasks)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))

from benchmark_oracle import _typed_sig_id  # noqa: E402
from benchmark_prompts import (  # noqa: E402
    _comp_bench_prompts,
    _slice_bench_prompts,
    build_order_sensitivity_suite,
)


def normalize_eval_task(task: dict[str, Any], *, kind: str) -> dict[str, Any]:
    """Normalize a benchmark task dict from any of the 6 suites into a uniform cloud schema."""
    if kind == "slice":
        ptypes = list(task.get("param_types") or ["i32", "i32"])
        rtype = str(task.get("result_type") or "i32")
        locs = list(task.get("locals") or [])
        has_mem = bool(task.get("memory_pages") is not None or task.get("has_memory"))
        helps = list(task["helpers"]) if task.get("helpers") else None
        imps = None
        cases = list(task.get("typed_cases") or task.get("hidden_cases") or task.get("cases") or [])
    else:
        ptypes = list(task["param_types"])
        rtype = str(task["result_type"])
        locs = list(task.get("locals") or [])
        has_mem = bool(task.get("memory_pages") is not None or task.get("has_memory"))
        helps = list(task.get("helpers") or []) or None
        imps = list(task.get("imports") or []) or None
        cases = list(task.get("hidden_cases") or task.get("cases") or [])

    sid = int(task.get("sig_id", _typed_sig_id(ptypes, rtype, has_mem, bool(locs))))
    family = str(task.get("family", task.get("category", "all")))
    return {
        "id": str(task.get("id") or ""),
        "family": family,
        "prompt": str(task["prompt"]),
        "param_types": ptypes,
        "result_type": rtype,
        "locals": locs,
        "has_memory": has_mem,
        "helpers": helps,
        "imports": imps,
        "sig_id": sid,
        "cases": cases,
        "is_long_gt_48": len(task.get("ref_tokens") or []) > 48,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 296-task 6-suite eval bundle JSON")
    parser.add_argument("--corpus-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--binary", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--external-suite",
        type=Path,
        default=ROOT / "benchmarks" / "external_transfer_v1" / "suite.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/vc-cache/v19_tmp/eval_bundle_296.json"),
    )
    args = parser.parse_args()

    plb_suite = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    order_tasks = build_order_sensitivity_suite()
    slice_suite = json.loads(
        (ROOT / "benchmarks" / "slice_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    comp_suite = json.loads(
        (ROOT / "benchmarks" / "compositional_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )

    slice_pairs = _slice_bench_prompts(slice_suite)
    comp_pairs = _comp_bench_prompts(comp_suite)
    slice_tasks = list(slice_suite["tasks"])
    for t, (_, p) in zip(slice_tasks, slice_pairs, strict=False):
        t.setdefault("prompt", p)
    comp_tasks = list(comp_suite["tasks"])
    for t, (_, p) in zip(comp_tasks, comp_pairs, strict=False):
        t.setdefault("prompt", p)
    algo_suite = json.loads(
        (ROOT / "benchmarks" / "algo_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    algo_tasks = list(algo_suite["tasks"])
    ext_suite = json.loads(args.external_suite.read_text(encoding="utf-8"))
    ext_tasks = list(ext_suite["tasks"])

    suites: dict[str, list[dict[str, Any]]] = {
        "plb_40": [normalize_eval_task(t, kind="plb") for t in plb_suite["zero_shot_tasks"]],
        "order_20": [normalize_eval_task(t, kind="order") for t in order_tasks],
        "slice_16": [normalize_eval_task(t, kind="slice") for t in slice_tasks],
        "comp_20": [normalize_eval_task(t, kind="comp") for t in comp_tasks],
        "algo_160": [normalize_eval_task(t, kind="algo") for t in algo_tasks],
        "external_transfer_40": [normalize_eval_task(t, kind="external") for t in ext_tasks],
    }

    expected = {
        "plb_40": 40,
        "order_20": 20,
        "slice_16": 16,
        "comp_20": 20,
        "algo_160": 160,
        "external_transfer_40": 40,
    }
    for name, exp_n in expected.items():
        got_n = len(suites[name])
        if got_n != exp_n:
            raise RuntimeError(f"Suite {name} has {got_n} tasks, expected {exp_n}")
        for task in suites[name]:
            if not task["cases"]:
                raise RuntimeError(f"Task {name}/{task['id']} has empty cases")
    long_n = sum(1 for t in suites["algo_160"] if t["is_long_gt_48"])
    if long_n != 23:
        raise RuntimeError(f"Expected 23 long_gt_48 tasks in algo_160, got {long_n}")

    bundle = {
        "schema_version": 1,
        "total_tasks": sum(len(v) for v in suites.values()),
        "suites": suites,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    summary = {
        "out": str(args.out),
        "bytes": args.out.stat().st_size,
        "counts": {k: len(v) for k, v in suites.items()},
        "total_tasks": bundle["total_tasks"],
        "algo_long_gt_48": long_n,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
