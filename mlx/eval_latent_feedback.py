#!/usr/bin/env python3
"""Benchmark closed-loop latent execution feedback on `PromptLatentBench_v1` (`v2.2.0`).

Compares four configurations across all 40 `zero_shot_tasks` using saved Qwen2.5 `H_12`
residual sequences (`/tmp/vc-v220-plb-h12.npz`) against held-out execution cases:
  1. `0-shot hidden_states` (0 public cases, evaluated on all 6 hidden cases)
  2. `closed-loop hidden_states + 2 cases` (verified on remaining 4 held-out cases)
  3. `closed-loop hidden_states + 4 cases` (verified on remaining 2 held-out cases)
  4. `io_only_2_cases` control (2 public cases, no latent prior, verified on remaining 4 cases)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from eval_typed_v1 import _check_hidden_cases  # noqa: E402
from vectorcompiler import ManifoldClient  # noqa: E402


def _run_mode(
    mc: ManifoldClient,
    tasks: list[dict[str, Any]],
    seqs: list[list[list[float]]],
    *,
    mode_name: str,
    n_public: int,
    use_hidden_states: bool,
    resampler_path: Path,
) -> dict[str, Any]:
    solved_all = 0
    solved_public = 0
    valid_wasm = 0
    latencies: list[float] = []
    strategies: Counter[str] = Counter()

    for idx, t in enumerate(tasks):
        all_cases = list(t["hidden_cases"])
        pub_cases = all_cases[:n_public]
        hid_cases = all_cases[n_public:] if n_public > 0 else all_cases

        kwargs: dict[str, Any] = {
            "param_types": list(t["param_types"]),
            "result_type": str(t["result_type"]),
            "locals": list(t["locals"]) if t.get("locals") else None,
            "memory_pages": t.get("memory_pages"),
            "effort": "thorough",
            "budget_ms": 2000,
        }
        if pub_cases:
            kwargs["typed_cases"] = pub_cases
        if use_hidden_states:
            kwargs["hidden_states"] = seqs[idx]
            kwargs["adapter_weights"] = str(resampler_path)

        t0 = time.perf_counter()
        try:
            res = mc.synth(**kwargs)
        except Exception:
            res = {}
        latencies.append((time.perf_counter() - t0) * 1000.0)

        mod = res.get("module") if isinstance(res, dict) else None
        if isinstance(mod, dict):
            valid_wasm += 1
            strategies[str(res.get("link_strategy") or "unknown")] += 1
            if bool(res.get("solved_cases", True)):
                solved_public += 1
            if _check_hidden_cases(mc, mod, hid_cases):
                solved_all += 1

    return {
        "mode": mode_name,
        "tasks": len(tasks),
        "public_cases": n_public,
        "heldout_cases": len(tasks[0]["hidden_cases"]) - n_public if n_public > 0 else 6,
        "valid_wasm": valid_wasm,
        "solved_public": solved_public if n_public > 0 else None,
        "solved_heldout": solved_all,
        "heldout_rate": round(solved_all / max(len(tasks), 1), 4),
        "median_ms": round(float(np.median(latencies)) if latencies else 0.0, 2),
        "mean_ms": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        "code_tokens_emitted": 0,
        "strategies": dict(strategies.most_common()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate closed-loop latent feedback (v2.2.0)")
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--resampler",
        type=Path,
        default=ROOT / "models" / "latent_resampler_v1.safetensors",
    )
    parser.add_argument("--npz", type=Path, default=Path("/tmp/vc-v230-plb-h12.npz"))
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "latent_feedback_v2_results.json",
    )
    args = parser.parse_args()

    plb = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    tasks = list(plb["zero_shot_tasks"])
    npz = np.load(args.npz)
    seqs: list[list[list[float]]] = [
        [[round(float(x), 6) for x in row] for row in npz[f"zs_{idx}"].astype(np.float32)]
        for idx in range(len(tasks))
    ]

    with ManifoldClient(binary=args.binary) as mc:
        reports = [
            _run_mode(
                mc,
                tasks,
                seqs,
                mode_name="zero_shot_hidden_states",
                n_public=0,
                use_hidden_states=True,
                resampler_path=args.resampler,
            ),
            _run_mode(
                mc,
                tasks,
                seqs,
                mode_name="closed_loop_hidden_states_plus_2cases",
                n_public=2,
                use_hidden_states=True,
                resampler_path=args.resampler,
            ),
            _run_mode(
                mc,
                tasks,
                seqs,
                mode_name="closed_loop_hidden_states_plus_4cases",
                n_public=4,
                use_hidden_states=True,
                resampler_path=args.resampler,
            ),
            _run_mode(
                mc,
                tasks,
                seqs,
                mode_name="io_only_2cases_control",
                n_public=2,
                use_hidden_states=False,
                resampler_path=args.resampler,
            ),
        ]

    resampler_label = str(
        args.resampler.resolve().relative_to(ROOT.resolve())
        if args.resampler.resolve().is_relative_to(ROOT.resolve())
        else args.resampler.name
    )
    payload = {
        "schema_version": 1,
        "suite": "PromptLatentBench_v1",
        "resampler": resampler_label,
        "results": reports,
    }
    raw = json.dumps(payload, indent=2) + "\n"
    if re.search(r"/(Users|home)/", raw):
        raise ValueError("Refusing to write results containing host path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(raw, encoding="utf-8")
    for r in reports:
        print(
            f"{r['mode']:40s} heldout={r['solved_heldout']}/{r['tasks']} "
            f"({100 * r['heldout_rate']:.1f}%) median={r['median_ms']:.1f}ms "
            f"strategies={r['strategies']}"
        )
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
