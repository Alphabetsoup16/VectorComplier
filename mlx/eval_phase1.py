#!/usr/bin/env python3
"""Comprehensive Phase 1 evaluation:

1. Exact MLX <-> Rust Safetensors parity check.
2. VectorBench v2 (16 tasks) 64-case hidden holdout benchmark generation & scoring.
3. Anti-spec-gaming comparison: Naive CEM vs. Neural CEGIS (Z3/Fuzz + Rust `egg` e-graphs).
4. Rust `egg` Wasm superoptimization benchmark with formal Z3 equivalence proofs.
5. Held-out unseen test-split evaluation on `dataset_v2.json`.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from cegis import neural_cegis
from eval_mlx import evaluate_heldout_test_split, verify_mlx_rust_parity
from latent_search import cem_latent_search, encode_initial_z
from model import load_decoder_safetensors, load_encoder_safetensors
from oracle_client import OracleClient, find_vectorc_binary, repo_root
from vocab import decode_tokens_to_names

EDGE_I32_VALUES = [
    0,
    1,
    -1,
    2,
    -2,
    3,
    4,
    7,
    8,
    15,
    16,
    31,
    32,
    42,
    -42,
    255,
    -256,
    1024,
    -1024,
    (1 << 30),
    -(1 << 30),
    2147483647,
    -2147483648,
]


def build_holdout_inputs(num_params: int, count: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    seen: set[tuple[int, ...]] = set()
    inputs: list[list[int]] = []

    if num_params == 0:
        return [[]]
    if num_params == 1:
        for v in EDGE_I32_VALUES:
            if (v,) not in seen:
                seen.add((v,))
                inputs.append([v])
    elif num_params == 2:
        for a in EDGE_I32_VALUES[:12]:
            for b in EDGE_I32_VALUES[:12]:
                if len(inputs) >= count // 2:
                    break
                if (a, b) not in seen:
                    seen.add((a, b))
                    inputs.append([a, b])

    while len(inputs) < count:
        row = tuple(rng.randint(-100_000, 100_000) for _ in range(num_params))
        if len(inputs) % 4 == 0:
            row = tuple(rng.randint(-(1 << 31), (1 << 31) - 1) for _ in range(num_params))
        if row not in seen:
            seen.add(row)
            inputs.append(list(row))
    return inputs[:count]


def ensure_holdout_suite(root: Path, suite: dict, oracle: OracleClient, *, count: int = 64) -> dict:
    holdout_path = root / "benchmarks" / "vectorbench_v2" / "holdout_cases.json"
    out_tasks: dict[str, list[dict]] = {}
    for idx, task in enumerate(suite["tasks"]):
        spec_mod = json.loads((root / task["program_glob"]).read_text(encoding="utf-8"))
        np_ = len(spec_mod["func"]["sig"]["params"])
        ins = build_holdout_inputs(np_, count, seed=10_000 + idx * 17)
        res = oracle.eval_ir(spec_mod, inputs=ins, fuel=100_000)
        if not res.get("ok"):
            raise RuntimeError(
                f"failed to evaluate canonical reference for {task['task_id']}: {res}"
            )
        out_tasks[task["task_id"]] = [
            {"args": a, "expect_i32": int(y)} for a, y in zip(ins, res["outputs"])
        ]
    payload = {
        "schema_version": 1,
        "suite_id": suite["suite_id"],
        "cases_per_task": count,
        "tasks": out_tasks,
    }
    holdout_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def benchmark_superopt(root: Path, oracle: OracleClient) -> list[dict]:
    vec_bin = find_vectorc_binary(root)
    bloated_cases = [
        (
            "add_bloated",
            2,
            [
                {"op": "i32_const", "value": 42},
                {"op": "drop"},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "i32_add"},
                {"op": "local_get", "index": 1},
                {"op": "local_get", "index": 1},
                {"op": "i32_xor"},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        ),
        (
            "absorb_and_or",
            2,
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_or"},
                {"op": "i32_and"},
                {"op": "return"},
            ],
        ),
        (
            "xor_cancel",
            2,
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_xor"},
                {"op": "local_get", "index": 1},
                {"op": "i32_xor"},
                {"op": "i32_const", "value": 0},
                {"op": "i32_or"},
                {"op": "return"},
            ],
        ),
        (
            "double_neg",
            1,
            [
                {"op": "i32_const", "value": 0},
                {"op": "i32_const", "value": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_sub"},
                {"op": "i32_sub"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
        ),
        (
            "select_eqz_flip",
            2,
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 0},
                {"op": "i32_eq"},
                {"op": "i32_eqz"},
                {"op": "select"},
                {"op": "return"},
            ],
        ),
        (
            "const_fold_chain",
            1,
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 8},
                {"op": "i32_const", "value": 4},
                {"op": "i32_const", "value": 4},
                {"op": "i32_add"},
                {"op": "i32_sub"},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        ),
    ]

    results = []
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        for name, np_, body in bloated_cases:
            mod = {
                "program_ir_version": 2,
                "export_name": "run",
                "func": {
                    "sig": {"params": ["i32"] * np_, "results": ["i32"]},
                    "locals": [],
                    "body": body,
                },
            }
            in_path = Path(td) / f"{name}_in.vcir"
            out_path = Path(td) / f"{name}_opt.vcir"
            in_path.write_text(json.dumps(mod), encoding="utf-8")

            opt_proc = subprocess.run(
                [*vec_bin, "optimize", "-i", str(in_path), "-o", str(out_path), "--json"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
            opt_json = json.loads(opt_proc.stdout)

            eq_proc = subprocess.run(
                [
                    *vec_bin,
                    "equiv",
                    "--spec-ir",
                    str(in_path),
                    "--cand-ir",
                    str(out_path),
                    "--json",
                ],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
            eq_json = json.loads(eq_proc.stdout)
            results.append(
                {
                    "name": name,
                    "orig_instrs": opt_json["orig_instrs"],
                    "opt_instrs": opt_json["opt_instrs"],
                    "orig_wasm_bytes": opt_json["orig_wasm_bytes"],
                    "opt_wasm_bytes": opt_json["opt_wasm_bytes"],
                    "equivalent": eq_json["equivalent"],
                    "proven_formal": eq_json["proven_formal"],
                    "solver": eq_json["solver"],
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path(__file__).resolve().parent / "data" / "dataset_v2.json"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    root = repo_root()
    out_path = args.out or (root / "benchmarks" / "results" / "phase1_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    decoder = load_decoder_safetensors(str(root / "models" / "decoder_v1.safetensors"))
    encoder = load_encoder_safetensors(str(root / "models" / "spec_encoder_v1.safetensors"))

    suite = json.loads(
        (root / "benchmarks" / "vectorbench_v2" / "suite.json").read_text(encoding="utf-8")
    )

    naive_tasks = []
    cegis_tasks = []
    naive_lat = []
    cegis_lat = []

    with OracleClient(root) as oracle:
        print("1/5 Building/refreshing VectorBench v2 64-case hidden holdout cases...")
        holdout_suite = ensure_holdout_suite(root, suite, oracle, count=64)

        print("2/5 Benchmarking Rust `egg` Wasm Superoptimization + Z3 Equivalence...")
        superopt_res = benchmark_superopt(root, oracle)
        for row in superopt_res:
            print(
                f"    {row['name']:18s} | instrs {row['orig_instrs']:2d} -> {row['opt_instrs']:2d} "
                f"| wasm {row['orig_wasm_bytes']:2d}B -> {row['opt_wasm_bytes']:2d}B "
                f"| equiv={row['equivalent']} ({row['solver']})"
            )

        print(
            "3/5 Comparing Naive CEM (public only) vs Neural CEGIS on VectorBench v2 (16 tasks)..."
        )
        fixture_map = {
            "add_i32": "z_add.json",
            "mul_i32": "z_mul.json",
            "const42_i32": "z_const42.json",
            "max_i32": "z_max_i32.json",
            "abs_i32": "z_abs_i32.json",
            "relu_i32": "z_relu_i32.json",
        }
        for idx, task in enumerate(suite["tasks"]):
            tid = task["task_id"]
            man = json.loads((root / task["manifest"]).read_text(encoding="utf-8"))
            spec_mod = json.loads((root / task["program_glob"]).read_text(encoding="utf-8"))
            public_cases = man["cases"]
            holdout_cases = holdout_suite["tasks"][tid]
            np_ = len(spec_mod["func"]["sig"]["params"])

            # Baseline: Naive CEM on public cases only.
            t0 = time.perf_counter()
            z0 = encode_initial_z(encoder, np_, public_cases)
            nsr = cem_latent_search(
                decoder,
                oracle,
                np_,
                public_cases,
                init_z=z0,
                pop_size=80,
                elite_k=10,
                max_iters=30,
                seed=idx + 100,
            )
            naive_lat.append((time.perf_counter() - t0) * 1000.0)
            n_hold = oracle.eval_tokens_batch(
                [{"num_params": np_, "tokens": nsr.tokens, "cases": holdout_cases}]
            )[0]
            n_eq = oracle.check_equiv(np_, nsr.tokens, spec_mod, solver="auto")
            naive_tasks.append(
                {
                    "task_id": tid,
                    "public_pass": bool(nsr.solved),
                    "public_rate": round(float(nsr.execute_rate), 4),
                    "holdout_rate": round(float(n_hold["execute_rate"]), 4),
                    "holdout_pass": bool(n_hold["ok"]),
                    "equivalent": bool(n_eq["equivalent"]),
                    "tokens": decode_tokens_to_names(nsr.tokens),
                }
            )

            # Phase 1: Neural CEGIS + E-Graph.
            t1 = time.perf_counter()
            csr = neural_cegis(
                encoder,
                decoder,
                oracle,
                spec_mod,
                public_cases,
                max_rounds=6,
                pop_size=80,
                elite_k=10,
                max_iters=35,
                solver="auto",
                seed=idx + 100,
            )
            cegis_lat.append((time.perf_counter() - t1) * 1000.0)
            c_hold = oracle.eval_tokens_batch(
                [{"num_params": np_, "tokens": csr.canonical_tokens, "cases": holdout_cases}]
            )[0]
            cegis_tasks.append(
                {
                    "task_id": tid,
                    "public_pass": bool(csr.solved),
                    "holdout_rate": round(float(c_hold["execute_rate"]), 4),
                    "holdout_pass": bool(c_hold["ok"]),
                    "equivalent": bool(csr.equivalent),
                    "proven_formal": bool(csr.proven_formal),
                    "solver": csr.solver,
                    "cegis_rounds": csr.rounds,
                    "counterexamples_used": len(csr.counterexamples),
                    "orig_len": len(csr.tokens),
                    "canonical_len": len(csr.canonical_tokens),
                    "tokens": decode_tokens_to_names(csr.canonical_tokens),
                }
            )

            if csr.equivalent and tid in fixture_map:
                fix_path = root / "benchmarks" / "fixtures" / fixture_map[tid]
                fix_path.write_text(
                    json.dumps(
                        {"num_params": np_, "z": [round(float(x), 6) for x in csr.z]}, indent=2
                    )
                    + "\n",
                    encoding="utf-8",
                )

            print(
                f"    {tid:20s} | Naive(pub={int(nsr.solved)}, hold={float(n_hold['execute_rate']):.2f}, eq={int(n_eq['equivalent'])}) "
                f"| CEGIS(rnd={csr.rounds}, cx={len(csr.counterexamples)}, hold={float(c_hold['execute_rate']):.2f}, eq={int(csr.equivalent)}/{csr.solver})"
            )

        print("4/5 Evaluating held-out unseen test split (150 tasks)...")
        heldout = evaluate_heldout_test_split(args.dataset, encoder, decoder, oracle, limit=150)
        print(f"    Held-out: {heldout}")

    print("5/5 Verifying exact MLX <-> Rust Safetensors parity on updated fixtures...")
    parity = verify_mlx_rust_parity(root, decoder)
    print(f"    Parity OK across {parity['fixtures_checked']} fixtures!")

    n_tasks = len(suite["tasks"])
    report = {
        "suite_id": suite["suite_id"],
        "device": str(mx.default_device()),
        "parity": parity,
        "superopt": superopt_res,
        "vectorbench_v2": {
            "tasks_total": n_tasks,
            "naive_cem_public_only": {
                "public_solved": sum(1 for t in naive_tasks if t["public_pass"]),
                "holdout_solved": sum(1 for t in naive_tasks if t["holdout_pass"]),
                "mean_holdout_rate": round(
                    sum(t["holdout_rate"] for t in naive_tasks) / n_tasks, 4
                ),
                "formal_equivalent": sum(1 for t in naive_tasks if t["equivalent"]),
                "median_latency_ms": round(float(np.median(naive_lat)), 2),
                "tasks": naive_tasks,
            },
            "neural_cegis_egraph": {
                "public_solved": sum(1 for t in cegis_tasks if t["public_pass"]),
                "holdout_solved": sum(1 for t in cegis_tasks if t["holdout_pass"]),
                "mean_holdout_rate": round(
                    sum(t["holdout_rate"] for t in cegis_tasks) / n_tasks, 4
                ),
                "formal_equivalent": sum(1 for t in cegis_tasks if t["equivalent"]),
                "median_latency_ms": round(float(np.median(cegis_lat)), 2),
                "tasks": cegis_tasks,
            },
        },
        "heldout_test_v2": heldout,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Phase 1 report to {out_path}")


if __name__ == "__main__":
    main()
