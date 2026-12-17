#!/usr/bin/env python3
"""Head-to-head ablation of INTACT latent jump + prior-guided CEM (`arXiv:2607.26056`) on TypedBench v2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))

from eval_typed_v1 import _run_rust_suite_mode  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark INTACT jump + prior-guided CEM on TypedBench v2."
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=ROOT / "benchmarks" / "typed_bench_v2" / "suite.json",
    )
    parser.add_argument(
        "--enc", type=Path, default=ROOT / "models" / "typed_spec_encoder_v1.safetensors"
    )
    parser.add_argument(
        "--dec", type=Path, default=ROOT / "models" / "typed_decoder_v2.safetensors"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "intact_jump_v1_results.json",
    )
    args = parser.parse_args()

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    tasks = list(suite["tasks"])

    configs: list[tuple[str, int, int, int, bool]] = [
        ("fast_intact_off", 16, 8, 0, False),
        ("fast_intact_on", 16, 8, 0, True),
        ("full_intact_off", 24, 32, 10, False),
        ("full_intact_on", 24, 32, 10, True),
    ]

    results: dict[str, dict[str, Any]] = {}
    for name, smc_p, pop_s, max_i, use_intact in configs:
        res = _run_rust_suite_mode(
            tasks,
            binary=args.binary,
            enc_path=args.enc,
            dec_path=args.dec,
            smc_particles=smc_p,
            pop_size=pop_s,
            max_iters=max_i,
            workers=args.workers,
            verify_formal=False,
            seed=args.seed,
            intact_jump=use_intact,
        )
        summary = {k: v for k, v in res.items() if k != "outcomes"}
        results[name] = summary
        print(
            f"[{name:18s}] solved={summary['solved']}/{len(tasks)} ({summary['solve_rate']:.1%}), "
            f"hidden={summary['hidden_pass_count']}/{len(tasks)} ({summary['hidden_pass_rate']:.1%}), "
            f"intact={summary['intact_jump_count']}, root_lts={summary['root_lts_count']}, "
            f"median_evals={summary['median_evals_solved']}, mean_ms={summary['mean_latency_ms']}"
        )

    report = {
        "schema_version": 1,
        "paper_reference": "arXiv:2607.26056",
        "suite": suite["name"],
        "suite_tasks": len(tasks),
        "modes": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved INTACT ablation report -> {args.out}")


if __name__ == "__main__":
    main()
