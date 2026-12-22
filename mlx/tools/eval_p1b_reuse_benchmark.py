#!/usr/bin/env python3
"""Deterministic live-Wasmtime runner for Issue #23 P1b reuse-over-time benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_PATH = REPO_ROOT / "sdk" / "python"
if str(SDK_PATH) not in sys.path:
    sys.path.insert(0, str(SDK_PATH))

from vectorcompiler.reuse_benchmark import run_reuse_over_time_benchmark  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fee-projects", type=int, default=10)
    parser.add_argument("--telemetry-projects", type=int, default=10)
    parser.add_argument("--max-plan-entries", type=int, default=16)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "p1b_reuse_over_time_benchmark.json",
    )
    args = parser.parse_args(argv)
    rep = run_reuse_over_time_benchmark(
        n_fee_projects=args.fee_projects,
        n_tel_projects=args.telemetry_projects,
        max_plan_entries=args.max_plan_entries,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
