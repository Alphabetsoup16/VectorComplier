#!/usr/bin/env python3
"""Measure release-mode Rust throughput after Phase A optimizations."""

from __future__ import annotations

import json
import time
from statistics import median
from typing import Any

from oracle_client import OracleClient, repo_root
from vectorcompiler import ManifoldClient, MaskOracle


def run_rust_perf_bench() -> dict[str, Any]:
    root = repo_root()
    add_ir = json.loads((root / "benchmarks" / "programs" / "add.vcir").read_text())
    mem_loop_ir = {
        "program_ir_version": 2,
        "export_name": "sum_mem",
        "memory_pages": 1,
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": ["i32", "i32"],
            "body": [
                {"op": "i32_const", "value": 0},
                {"op": "local_set", "index": 1},
                {"op": "i32_const", "value": 0},
                {"op": "local_set", "index": 2},
                {
                    "op": "loop",
                    "body": [
                        {"op": "local_get", "index": 2},
                        {"op": "local_get", "index": 1},
                        {"op": "i32_const", "value": 4},
                        {"op": "i32_mul"},
                        {"op": "i32_load", "offset": 0},
                        {"op": "i32_add"},
                        {"op": "local_set", "index": 2},
                        {"op": "local_get", "index": 1},
                        {"op": "i32_const", "value": 1},
                        {"op": "i32_add"},
                        {"op": "local_set", "index": 1},
                        {"op": "local_get", "index": 1},
                        {"op": "local_get", "index": 0},
                        {"op": "i32_lt_s"},
                        {"op": "br_if", "depth": 0},
                    ],
                },
                {"op": "local_get", "index": 2},
                {"op": "return"},
            ],
        },
    }

    report: dict[str, Any] = {}

    # 1. Persistent serve-oracle: Wasm compile + Wasmtime invoke throughput
    cases = [{"args": [i, i + 1], "expect_i32": 2 * i + 1} for i in range(16)]
    batch_items = [
        {"num_params": 2, "tokens": [3, 4, 17, 2], "cases": cases, "fuel": 50_000}
        for _ in range(250)
    ]
    with OracleClient(root) as oracle:
        # Warmup
        oracle.eval_tokens_batch(batch_items[:20])
        t0 = time.perf_counter()
        rounds = 8  # 2,000 compiles, 32,000 invokes
        for _ in range(rounds):
            oracle.eval_tokens_batch(batch_items)
        dt = time.perf_counter() - t0
        total_compiles = rounds * len(batch_items)
        total_invokes = total_compiles * len(cases)
        report["serve_oracle"] = {
            "compiles": total_compiles,
            "invokes": total_invokes,
            "elapsed_sec": round(dt, 3),
            "compiles_per_sec": round(total_compiles / dt, 1),
            "invokes_per_sec": round(total_invokes / dt, 1),
        }

        canon_items = [{"num_params": 2, "tokens": [3, 4, 20, 3, 4, 21, 17, 2]} for _ in range(200)]
        t0 = time.perf_counter()
        oracle.canonicalize_tokens_batch(canon_items)
        dt_e = time.perf_counter() - t0
        report["egraph_batch"] = {
            "programs": len(canon_items),
            "elapsed_sec": round(dt_e, 3),
            "programs_per_sec": round(len(canon_items) / dt_e, 1),
        }

    # 2. Persistent ManifoldClient (cached model weights + shared Wasmtime Engine + cached rules)
    with ManifoldClient() as mc:
        mc.synth("1,2->3; 40,2->42")  # warm OnceLock decoder + encoder
        synth_lat = []
        for _ in range(5):
            t0 = time.perf_counter()
            mc.synth("1,2->3; 40,2->42")
            synth_lat.append((time.perf_counter() - t0) * 1000.0)

        run_lat = []
        for _ in range(50):
            t0 = time.perf_counter()
            mc.run([40, 2], ir=add_ir)
            run_lat.append((time.perf_counter() - t0) * 1000.0)

        # Verify Phase B structured loop superopt + imperative decompile work through MCP too
        loop_sup = mc.superopt(
            ir=mem_loop_ir,
            args=[4],
            prove=False,
        )
        loop_dec = mc.decompile(loop_sup["module"], lang="rust", optimize=False)

        report["manifold_mcp"] = {
            "cached_synth_median_ms": round(median(synth_lat), 2),
            "run_median_ms": round(median(run_lat), 2),
            "loop_superopt_orig_instrs": loop_sup["orig_instrs"],
            "loop_superopt_opt_instrs": loop_sup["opt_instrs"],
            "loop_decompile_has_loop": "loop {" in loop_dec["code"],
        }

    # 3. Persistent MaskOracle NDJSON throughput
    with MaskOracle(mode="typed_wasm", num_params=2, allow_memory=True) as mo:
        mo.query([])
        t0 = time.perf_counter()
        n_q = 400
        for _ in range(n_q):
            mo.query([16, 17])  # any small valid prefix
        dt_m = time.perf_counter() - t0
        report["mask_server"] = {
            "queries": n_q,
            "elapsed_sec": round(dt_m, 3),
            "queries_per_sec": round(n_q / dt_m, 1),
        }

    return report


def main() -> None:
    print(json.dumps(run_rust_perf_bench(), indent=2))


if __name__ == "__main__":
    main()
