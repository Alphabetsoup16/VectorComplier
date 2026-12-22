#!/usr/bin/env python3
"""Deterministic generator for Issue #23 P2 frozen group splits & decision gate report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_PATH = REPO_ROOT / "sdk" / "python"
if str(SDK_PATH) not in sys.path:
    sys.path.insert(0, str(SDK_PATH))

from vectorcompiler.p2_decision_gate import evaluate_p2_decision_gate  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "benchmarks" / "results")
    parser.add_argument(
        "--algo-suite",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "algo_bench_v1" / "suite.json",
    )
    parser.add_argument(
        "--rw-suite",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "real_world_bench_v2" / "suite.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "p2_decision_gate_report.json",
    )
    args = parser.parse_args(argv)
    rep = evaluate_p2_decision_gate(
        results_dir=args.results_dir,
        algo_suite_path=args.algo_suite,
        rw_suite_path=args.rw_suite if args.rw_suite.exists() else None,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
