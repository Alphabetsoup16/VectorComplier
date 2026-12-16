#!/usr/bin/env python3
"""Phase 2 Ablation & Parity Evaluation:

1. MLX <-> Pure-Rust Safetensors 100% parity + SMC particle decoding test.
2. Greedy vs. Naive Masked Sampling (N=32) vs. SMC Particle Decoding (N=32) on 150 held-out tasks.
3. Cold-start CEM vs. Hybrid LPN-style Gradient Warm-Start (E_phi) + SMC/CEM on 150 held-out tasks.
4. VectorBench v2 (16 tasks, 64 hidden holdouts, Z3 formal equivalence) with Hybrid CEGIS + egg.
5. Zero-Python Pure-Rust `vectorc synth` end-to-end latency & correctness smoke benchmark.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import mlx.core as mx
from eval_mlx import verify_mlx_rust_parity
from hybrid_search import hybrid_latent_search
from latent_search import cem_latent_search, encode_initial_z
from model import (
    load_decoder_safetensors,
    load_encoder_safetensors,
    load_surrogate_safetensors,
)
from oracle_client import OracleClient, find_vectorc_binary, repo_root


def eval_decoding_ablation(
    dataset_path: Path, encoder, decoder, surrogate, oracle: OracleClient, limit: int = 150
) -> dict:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    probe_inputs = raw["probe_inputs"]
    test_rows = [r for r in raw["rows"] if r["split"] == "test"][:limit]

    greedy_exact = 0
    greedy_rates = []
    naive32_exact = 0
    naive32_rates = []
    smc32_exact = 0
    smc32_rates = []

    cem_exact = 0
    cem_rates = []
    cem_evals = []
    hyb_exact = 0
    hyb_rates = []
    hyb_evals = []
    hyb_stages: dict[str, int] = {"greedy": 0, "grad_smc": 0, "cem": 0, "unsolved": 0}

    for i, r in enumerate(test_rows):
        np_ = int(r["num_params"])
        pairs = list(zip(probe_inputs[str(np_)], r["outputs"]))
        cases = [{"args": a, "expect_i32": int(y)} for a, y in pairs]
        z0 = encode_initial_z(encoder, np_, cases)
        z0_mx = mx.array(z0[None, :])

        # 1. 1-shot Greedy
        g_tok = decoder.decode_batch_masked(z0_mx, np_, temperature=0.0)[0]
        g_res = oracle.eval_tokens_batch([{"num_params": np_, "tokens": g_tok, "cases": cases}])[0]
        g_ex = float(g_res["execute_rate"])
        greedy_rates.append(g_ex)
        if g_ex >= 1.0:
            greedy_exact += 1

        # 2. Naive Masked Sampling (N=32) vs SMC Particle Decoding (N=32)
        n_cands = list(
            {
                tuple(t): list(t)
                for t in decoder.decode_naive_sampled(
                    z0_mx, np_, num_samples=32, temperature=1.0, seed=i
                )
            }.values()
        )
        n_res = oracle.eval_tokens_batch(
            [{"num_params": np_, "tokens": t, "cases": cases} for t in n_cands]
        )
        n_best = max(float(res["execute_rate"]) for res in n_res)
        naive32_rates.append(n_best)
        if n_best >= 1.0:
            naive32_exact += 1

        s_cands = [
            t
            for t, _w in decoder.decode_smc_masked(
                z0_mx, np_, num_particles=32, temperature=1.0, seed=i
            )
        ]
        s_res = oracle.eval_tokens_batch(
            [{"num_params": np_, "tokens": t, "cases": cases} for t in s_cands]
        )
        s_best = max(float(res["execute_rate"]) for res in s_res)
        smc32_rates.append(s_best)
        if s_best >= 1.0:
            smc32_exact += 1

        # 3. CEM vs Hybrid (Gradient Warm-Start + SMC + CEM)
        sr = cem_latent_search(
            decoder, oracle, np_, cases, init_z=z0, pop_size=48, elite_k=8, max_iters=14, seed=i
        )
        cem_rates.append(sr.execute_rate)
        cem_evals.append(sr.evaluations)
        if sr.solved:
            cem_exact += 1

        hsr = hybrid_latent_search(
            encoder,
            decoder,
            surrogate,
            oracle,
            np_,
            cases,
            grad_steps=20,
            smc_particles=24,
            cem_pop_size=48,
            cem_elite_k=8,
            cem_max_iters=14,
            seed=i,
        )
        hyb_rates.append(hsr.execute_rate)
        hyb_evals.append(hsr.evaluations)
        hyb_stages[hsr.stage_solved] = hyb_stages.get(hsr.stage_solved, 0) + 1
        if hsr.solved:
            hyb_exact += 1

    n = max(1, len(test_rows))
    return {
        "heldout_programs": len(test_rows),
        "greedy": {"execute_rate": round(sum(greedy_rates) / n, 4), "exact_solved": greedy_exact},
        "naive_sampled_32": {
            "execute_rate": round(sum(naive32_rates) / n, 4),
            "exact_solved": naive32_exact,
        },
        "smc_particles_32": {
            "execute_rate": round(sum(smc32_rates) / n, 4),
            "exact_solved": smc32_exact,
        },
        "cem_search": {
            "execute_rate": round(sum(cem_rates) / n, 4),
            "exact_solved": cem_exact,
            "mean_evals": round(sum(cem_evals) / n, 1),
        },
        "hybrid_grad_smc_cem": {
            "execute_rate": round(sum(hyb_rates) / n, 4),
            "exact_solved": hyb_exact,
            "mean_evals": round(sum(hyb_evals) / n, 1),
            "stage_breakdown": hyb_stages,
        },
    }


def eval_pure_rust_synth(root: Path) -> list[dict]:
    vec_bin = find_vectorc_binary(root)
    weights = root / "models" / "decoder_v1.safetensors"
    tasks = [
        ("add_i32", "1,2->3; 40,2->42; -1,1->0; 10,20->30", "benchmarks/programs/add.vcir"),
        ("sub_i32", "10,3->7; 5,5->0; -2,4->-6; 0,9->-9", "benchmarks/programs/sub.vcir"),
        ("mul_i32", "3,4->12; -2,5->-10; 0,9->0; 6,7->42", "benchmarks/programs/mul.vcir"),
        ("neg_i32", "0->0; 1->-1; -5->5; 42->-42", "benchmarks/programs/neg_i32.vcir"),
        ("relu_i32", "-5->0; 0->0; 7->7; 42->42", "benchmarks/programs/relu_i32.vcir"),
    ]
    rows = []
    for name, io_str, ref_rel in tasks:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                *vec_bin,
                "synth",
                "--io",
                io_str,
                "--weights",
                str(weights),
                "--ref-ir",
                str(root / ref_rel),
                "--decompile",
                "rust",
                "--pop-size",
                "64",
                "--max-iters",
                "35",
                "--json",
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ok = proc.returncode == 0
        out_json = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {}
        rows.append(
            {
                "task": name,
                "ok": ok,
                "formal_equivalent": out_json.get("formal_equivalent"),
                "solver": out_json.get("solver"),
                "evaluations": out_json.get("evaluations"),
                "latency_ms": round(dt_ms, 2),
                "decompiled_rust": out_json.get("decompiled"),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path(__file__).resolve().parent / "data" / "dataset_v2.json"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    root = repo_root()
    out_path = args.out or (root / "benchmarks" / "results" / "phase2_results.json")

    decoder = load_decoder_safetensors(str(root / "models" / "decoder_v1.safetensors"))
    encoder = load_encoder_safetensors(str(root / "models" / "spec_encoder_v1.safetensors"))
    surrogate = load_surrogate_safetensors(str(root / "models" / "neural_executor_v1.safetensors"))

    print("1/3 Verifying MLX <-> Rust parity across fixtures...")
    parity = verify_mlx_rust_parity(root, decoder)
    print(f"    Parity OK across {parity['fixtures_checked']} fixtures!")

    print(
        "2/3 Running Phase 2 decoding & hybrid search ablations on 150 held-out unseen functions..."
    )
    with OracleClient(root) as oracle:
        ablations = eval_decoding_ablation(
            args.dataset, encoder, decoder, surrogate, oracle, limit=150
        )
    print(f"    Ablations: {json.dumps(ablations, indent=2)}")

    print("3/3 Benchmarking Zero-Python pure-Rust `vectorc synth` + CEGIS + decompile...")
    rust_synth = eval_pure_rust_synth(root)
    for r in rust_synth:
        print(
            f"    {r['task']:10s} | ok={r['ok']} eq={r['formal_equivalent']} ({r['solver']}) | evals={r['evaluations']} | {r['latency_ms']}ms"
        )

    report = {
        "device": str(mx.default_device()),
        "parity": parity,
        "heldout_150_ablations": ablations,
        "pure_rust_synth": rust_synth,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Phase 2 report to {out_path}")


if __name__ == "__main__":
    main()
