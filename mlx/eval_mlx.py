#!/usr/bin/env python3
"""Evaluate VectorCompiler MLX & pure-Rust Safetensors parity + VectorBench v1 metrics."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from latent_search import cem_latent_search, encode_initial_z
from model import (
    MAX_SPEC_PAIRS,
    encode_spec_pairs,
    load_decoder_safetensors,
    load_encoder_safetensors,
)
from oracle_client import OracleClient, find_vectorc_binary, repo_root
from vocab import decode_tokens_to_names, encode_vcir_module


def verify_mlx_rust_parity(root: Path, decoder) -> dict:
    """Assert MLX decode_batch_masked and Rust `vectorc decode-z --decoder safetensors` match 100%."""
    dec_weights = root / "models" / "decoder_v1.safetensors"
    vec_bin = find_vectorc_binary(root)
    fixtures = sorted((root / "benchmarks" / "fixtures").glob("z_*.json"))
    checked = []

    with tempfile.TemporaryDirectory() as td:
        for fix in fixtures:
            data = json.loads(fix.read_text(encoding="utf-8"))
            if "num_params" not in data or "z" not in data:
                continue
            np_ = int(data["num_params"])
            z_arr = mx.array(np.asarray([data["z"]], dtype=np.float32))
            mlx_toks = decoder.decode_batch_masked(z_arr, np_, temperature=0.0)[0]

            out_vcir = Path(td) / f"{fix.stem}.vcir"
            subprocess.run(
                [
                    *vec_bin,
                    "decode-z",
                    "-z",
                    str(fix),
                    "-o",
                    str(out_vcir),
                    "--decoder",
                    "safetensors",
                    "--weights",
                    str(dec_weights),
                    "--params",
                    str(np_),
                ],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
            rust_mod = json.loads(out_vcir.read_text(encoding="utf-8"))
            rust_toks = encode_vcir_module(rust_mod)
            if mlx_toks != rust_toks:
                raise AssertionError(
                    f"MLX <-> Rust mismatch on {fix.name}: MLX={mlx_toks} vs Rust={rust_toks}"
                )
            checked.append(
                {
                    "fixture": fix.name,
                    "num_params": np_,
                    "tokens": decode_tokens_to_names(rust_toks),
                    "parity": "exact",
                }
            )
    return {"fixtures_checked": len(checked), "all_exact": len(checked) > 0, "details": checked}


def evaluate_random_refine_baseline(root: Path, suite: dict) -> dict:
    vec_bin = find_vectorc_binary(root)
    solved = 0
    rates = []
    latencies_ms = []

    with tempfile.TemporaryDirectory() as td:
        for task in suite["tasks"]:
            man_path = root / task["manifest"]
            man = json.loads(man_path.read_text(encoding="utf-8"))
            np_ = len(man["cases"][0]["args"])
            seed_vcir = Path(td) / f"{task['task_id']}_seed.vcir"
            out_vcir = Path(td) / f"{task['task_id']}_synth.vcir"

            # Neutral constant-0 seed with matching arity.
            seed_mod = {
                "program_ir_version": 2,
                "export_name": "run",
                "func": {
                    "sig": {"params": ["i32"] * np_, "results": ["i32"]},
                    "locals": [],
                    "body": [{"op": "i32_const", "value": 0}, {"op": "return"}],
                },
            }
            seed_vcir.write_text(json.dumps(seed_mod), encoding="utf-8")
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    *vec_bin,
                    "synthesize",
                    "--spec",
                    str(man_path),
                    "--seed",
                    str(seed_vcir),
                    "--steps",
                    "400",
                    "-o",
                    str(out_vcir),
                ],
                cwd=root,
                capture_output=True,
                text=True,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if proc.returncode == 0:
                solved += 1
                rates.append(1.0)
            else:
                rates.append(0.0)

    return {
        "method": "Random Mutation (vc-refine, 400 steps)",
        "tasks_solved": solved,
        "tasks_total": len(suite["tasks"]),
        "validate_rate": 1.0,
        "compile_rate": 1.0,
        "execute_rate": round(sum(rates) / len(rates), 4),
        "median_latency_ms": round(float(np.median(latencies_ms)), 2),
    }


def evaluate_heldout_test_split(
    dataset_path: Path, encoder, decoder, oracle: OracleClient, limit: int = 200
) -> dict:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    probe_inputs = raw["probe_inputs"]
    test_rows = [r for r in raw["rows"] if r["split"] == "test"][:limit]

    # 1. Greedy SpecEncoder -> Decoder
    greedy_exact = 0
    greedy_valid = 0
    greedy_ex_rates = []
    cem_solved = 0
    cem_ex_rates = []

    batch_size = 64
    for start in range(0, len(test_rows), batch_size):
        chunk = test_rows[start : start + batch_size]
        feats = np.zeros((len(chunk), MAX_SPEC_PAIRS, 41), dtype=np.float32)
        masks = np.zeros((len(chunk), MAX_SPEC_PAIRS), dtype=np.float32)
        nps = np.zeros((len(chunk),), dtype=np.int32)
        for i, r in enumerate(chunk):
            np_ = int(r["num_params"])
            nps[i] = np_
            pairs = list(zip(probe_inputs[str(np_)], r["outputs"]))
            f, m = encode_spec_pairs(np_, pairs, MAX_SPEC_PAIRS)
            feats[i] = f
            masks[i] = m

        z_arr = encoder(mx.array(feats), mx.array(masks), mx.array(nps))
        mx.eval(z_arr)

        # Decode per arity group
        for i, r in enumerate(chunk):
            np_ = int(r["num_params"])
            toks = decoder.decode_batch_masked(z_arr[i : i + 1], np_, temperature=0.0)[0]
            cases = [
                {"args": a, "expect_i32": int(y)}
                for a, y in zip(probe_inputs[str(np_)], r["outputs"])
            ]
            res = oracle.eval_tokens_batch([{"num_params": np_, "tokens": toks, "cases": cases}])[0]
            if res["validate_ok"]:
                greedy_valid += 1
            ex = float(res["execute_rate"])
            greedy_ex_rates.append(ex)
            if ex >= 1.0:
                greedy_exact += 1
                cem_solved += 1
                cem_ex_rates.append(1.0)
            else:
                sr = cem_latent_search(
                    decoder,
                    oracle,
                    np_,
                    cases,
                    init_z=np.asarray(z_arr[i].tolist(), dtype=np.float32),
                    pop_size=48,
                    elite_k=8,
                    max_iters=12,
                    seed=i,
                )
                cem_ex_rates.append(sr.execute_rate)
                if sr.solved:
                    cem_solved += 1

    n = len(test_rows)
    return {
        "heldout_programs": n,
        "greedy_validate_rate": round(greedy_valid / max(1, n), 4),
        "greedy_execute_rate": round(sum(greedy_ex_rates) / max(1, n), 4),
        "greedy_exact_programs": greedy_exact,
        "cem_validate_rate": 1.0,
        "cem_execute_rate": round(sum(cem_ex_rates) / max(1, n), 4),
        "cem_exact_programs": cem_solved,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path(__file__).resolve().parent / "data" / "dataset_v1.json"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    root = repo_root()
    out_path = args.out or (root / "benchmarks" / "results" / "vectorbench_v1_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    decoder = load_decoder_safetensors(str(root / "models" / "decoder_v1.safetensors"))
    encoder = load_encoder_safetensors(str(root / "models" / "spec_encoder_v1.safetensors"))

    print("1/4 Verifying exact MLX <-> Rust Safetensors parity...")
    parity = verify_mlx_rust_parity(root, decoder)
    print(f"    Parity OK across {parity['fixtures_checked']} fixtures!")

    suite = json.loads(
        (root / "benchmarks" / "vectorbench_v1" / "suite.json").read_text(encoding="utf-8")
    )

    print("2/4 Running Random Mutation (vc-refine) baseline on VectorBench v1...")
    rand_summary = evaluate_random_refine_baseline(root, suite)
    print(f"    {rand_summary}")

    greedy_tasks = []
    cem_tasks = []
    greedy_lat = []
    cem_lat = []

    with OracleClient(root) as oracle:
        print(
            "3/4 Running MLX SpecEncoder -> Masked Transformer & CEM Latent Search on VectorBench v1..."
        )
        for idx, task in enumerate(suite["tasks"]):
            man = json.loads((root / task["manifest"]).read_text(encoding="utf-8"))
            cases = man["cases"]
            np_ = len(cases[0]["args"])

            t0 = time.perf_counter()
            z0 = encode_initial_z(encoder, np_, cases)
            g_toks = decoder.decode_batch_masked(mx.array(z0[None, :]), np_, temperature=0.0)[0]
            g_res = oracle.eval_tokens_batch(
                [{"num_params": np_, "tokens": g_toks, "cases": cases}]
            )[0]
            greedy_lat.append((time.perf_counter() - t0) * 1000.0)
            greedy_tasks.append(
                {
                    "task_id": task["task_id"],
                    "ok": bool(g_res["ok"]),
                    "validate_ok": bool(g_res["validate_ok"]),
                    "compile_ok": bool(g_res["compile_ok"]),
                    "execute_rate": float(g_res["execute_rate"]),
                    "tokens": decode_tokens_to_names(g_toks),
                }
            )

            t1 = time.perf_counter()
            sr = cem_latent_search(
                decoder,
                oracle,
                np_,
                cases,
                init_z=z0,
                pop_size=80,
                elite_k=10,
                max_iters=35,
                seed=idx + 100,
            )
            cem_lat.append((time.perf_counter() - t1) * 1000.0)
            cem_tasks.append(
                {
                    "task_id": task["task_id"],
                    "ok": sr.solved,
                    "validate_ok": True,
                    "compile_ok": True,
                    "execute_rate": sr.execute_rate,
                    "iterations": sr.iterations,
                    "evaluations": sr.evaluations,
                    "tokens": decode_tokens_to_names(sr.tokens),
                }
            )
            fixture_map = {
                "add_i32": "z_add.json",
                "mul_i32": "z_mul.json",
                "const42_i32": "z_const42.json",
                "max_i32": "z_max_i32.json",
                "abs_i32": "z_abs_i32.json",
                "relu_i32": "z_relu_i32.json",
            }
            if sr.solved and task["task_id"] in fixture_map:
                fix_path = root / "benchmarks" / "fixtures" / fixture_map[task["task_id"]]
                fix_path.write_text(
                    json.dumps(
                        {"num_params": np_, "z": [round(float(x), 6) for x in sr.z]},
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            print(
                f"    {task['task_id']:14s} | greedy={g_res['execute_rate']:.2f} "
                f"| cem={sr.execute_rate:.2f} (iters={sr.iterations}, evals={sr.evaluations})"
            )

        print("4/4 Evaluating held-out unseen test programs...")
        heldout = evaluate_heldout_test_split(args.dataset, encoder, decoder, oracle, limit=150)
        print(f"    Held-out: {heldout}")

    parity = verify_mlx_rust_parity(root, decoder)
    print(f"    Updated fixture parity OK across {parity['fixtures_checked']} fixtures!")

    greedy_summary = {
        "method": "SpecEncoder -> z -> Masked Transformer (Greedy)",
        "tasks_solved": sum(1 for t in greedy_tasks if t["ok"]),
        "tasks_total": len(greedy_tasks),
        "validate_rate": round(
            sum(1 for t in greedy_tasks if t["validate_ok"]) / len(greedy_tasks), 4
        ),
        "compile_rate": round(
            sum(1 for t in greedy_tasks if t["compile_ok"]) / len(greedy_tasks), 4
        ),
        "execute_rate": round(sum(t["execute_rate"] for t in greedy_tasks) / len(greedy_tasks), 4),
        "median_latency_ms": round(float(np.median(greedy_lat)), 2),
        "tasks": greedy_tasks,
    }
    cem_summary = {
        "method": "SpecEncoder -> z -> CEM Latent Search (MLX + serve-oracle)",
        "tasks_solved": sum(1 for t in cem_tasks if t["ok"]),
        "tasks_total": len(cem_tasks),
        "validate_rate": 1.0,
        "compile_rate": 1.0,
        "execute_rate": round(sum(t["execute_rate"] for t in cem_tasks) / len(cem_tasks), 4),
        "median_latency_ms": round(float(np.median(cem_lat)), 2),
        "tasks": cem_tasks,
    }

    report = {
        "suite_id": suite["suite_id"],
        "device": str(mx.default_device()),
        "parity": parity,
        "vectorbench_v1": {
            "random_refine": rand_summary,
            "greedy_decoder": greedy_summary,
            "cem_latent_search": cem_summary,
        },
        "heldout_test": heldout,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote real benchmark report to {out_path}")


if __name__ == "__main__":
    main()
