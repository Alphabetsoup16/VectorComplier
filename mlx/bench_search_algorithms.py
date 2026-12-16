#!/usr/bin/env python3
"""Benchmark CEM vs separable CMA-ES vs MAP-Elites under equal evaluation budgets."""

from __future__ import annotations

import json
import time
from statistics import median
from typing import Any

from latent_search import (
    cem_latent_search,
    cmaes_latent_search,
    encode_initial_z,
    map_elites_latent_search,
)
from model import load_decoder_safetensors, load_encoder_safetensors
from oracle_client import OracleClient, repo_root


def _load_benchmarks(root) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    suite = json.loads((root / "benchmarks" / "vectorbench_v1" / "suite.json").read_text())
    vb_tasks = []
    for t in suite["tasks"]:
        manifest = json.loads((root / t["manifest"]).read_text())
        cases = manifest["cases"]
        np_ = int(manifest.get("num_params", len(cases[0]["args"]) if cases else 0))
        vb_tasks.append(
            {
                "id": t["task_id"],
                "num_params": np_,
                "cases": cases,
            }
        )

    ds = json.loads((root / "mlx" / "data" / "dataset_v2.json").read_text())
    probes = {int(k): v for k, v in ds["probe_inputs"].items()}
    test_rows = [r for r in ds["rows"] if r["split"] == "test" and 1 <= int(r["num_params"]) <= 2]
    step = max(1, len(test_rows) // 30)
    heldout = []
    for idx, row in enumerate(test_rows[::step][:30]):
        np_ = int(row["num_params"])
        heldout.append(
            {
                "id": f"test_{idx:02d}",
                "num_params": np_,
                "cases": [
                    {"args": a, "expect_i32": int(y)} for a, y in zip(probes[np_], row["outputs"])
                ],
            }
        )
    return vb_tasks, heldout


def main() -> None:
    root = repo_root()
    encoder = load_encoder_safetensors(str(root / "models" / "spec_encoder_v1.safetensors"))
    decoder = load_decoder_safetensors(str(root / "models" / "decoder_v1.safetensors"))
    vb_tasks, heldout = _load_benchmarks(root)

    algos = {
        "cem": lambda dec, orc, np_, cases, z0: cem_latent_search(
            dec, orc, np_, cases, init_z=z0, pop_size=64, max_iters=25, seed=7
        ),
        "cma_es": lambda dec, orc, np_, cases, z0: cmaes_latent_search(
            dec, orc, np_, cases, init_z=z0, pop_size=64, max_iters=25, seed=7
        ),
        "map_elites": lambda dec, orc, np_, cases, z0: map_elites_latent_search(
            dec, orc, np_, cases, init_z=z0, pop_size=64, max_iters=25, seed=7
        ),
    }

    summary: dict[str, Any] = {}
    with OracleClient(root) as oracle:
        for split_name, tasks in (("vectorbench_v1", vb_tasks), ("heldout_30", heldout)):
            split_rep: dict[str, Any] = {}
            for name, fn in algos.items():
                solved = 0
                rates: list[float] = []
                evals: list[int] = []
                lat_ms: list[float] = []
                for t in tasks:
                    z0 = encode_initial_z(encoder, t["num_params"], t["cases"])
                    t0 = time.perf_counter()
                    res = fn(decoder, oracle, t["num_params"], t["cases"], z0)
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    solved += int(res.solved)
                    rates.append(float(res.execute_rate))
                    evals.append(int(res.evaluations))
                split_rep[name] = {
                    "solved": solved,
                    "total": len(tasks),
                    "mean_execute_rate": round(sum(rates) / len(rates), 4),
                    "mean_oracle_evals": round(sum(evals) / len(evals), 1),
                    "median_latency_ms": round(median(lat_ms), 2),
                }
            summary[split_name] = split_rep

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
