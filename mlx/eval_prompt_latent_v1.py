#!/usr/bin/env python3
"""Evaluate `nl_latent_bridge_v1` on PromptLatentBench v1 (0-shot + Ambiguous-I/O Disambiguation)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))

from eval_typed_v1 import CATEGORIES, _check_hidden_cases  # noqa: E402
from vectorcompiler import ManifoldClient, ManifoldError  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PromptLatentBench v1.")
    parser.add_argument(
        "--suite", type=Path, default=ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "prompt_latent_bench_v1_results.json",
    )
    args = parser.parse_args()

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    zero_shot_tasks = list(suite["zero_shot_tasks"])
    disambig_tasks = list(suite["disambiguation_tasks"])

    client = ManifoldClient(binary=args.binary)
    try:
        zs_outcomes: list[dict[str, Any]] = []
        for t in zero_shot_tasks:
            t0 = time.perf_counter()
            valid_wasm = False
            hidden_ok = False
            exact_tokens = False
            strategy = ""
            try:
                res = client.synth(
                    prompt=t["prompt"],
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                    locals=t["locals"] or None,
                    memory_pages=t["memory_pages"],
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                valid_wasm = bool(res.get("ok")) and int(res.get("wasm_bytes", 0)) > 0
                strategy = str(res.get("link_strategy", ""))
                mod = res.get("module")
                if valid_wasm and isinstance(mod, dict):
                    hidden_ok = _check_hidden_cases(client, mod, t["hidden_cases"])
                    got_ops = [str(i.get("op", "")) for i in mod.get("func", {}).get("body", [])]
                    ref_ops = [
                        str(i.get("op", "")) for i in t["ref_ir"].get("func", {}).get("body", [])
                    ]
                    gset = set(got_ops)
                    rset = set(ref_ops)
                    op_jaccard = len(gset & rset) / max(len(gset | rset), 1)
                    exact_tokens = mod.get("func", {}).get("body") == t["ref_ir"]["func"]["body"]
                else:
                    op_jaccard = 0.0
            except ManifoldError:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                op_jaccard = 0.0
            zs_outcomes.append(
                {
                    "id": t["id"],
                    "category": t["category"],
                    "valid_wasm": valid_wasm,
                    "hidden_ok": hidden_ok,
                    "exact_ir": exact_tokens,
                    "op_jaccard": round(op_jaccard, 4),
                    "link_strategy": strategy,
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

        disambig_outcomes: list[dict[str, Any]] = []
        for t in disambig_tasks:
            io_hidden_ok = False
            try:
                r_io = client.synth(
                    typed_cases=t["public_cases"],
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                    locals=t["locals"] or None,
                    memory_pages=t["memory_pages"],
                    smc_particles=24,
                    pop_size=32,
                    max_iters=6,
                    seed=42,
                )
                if r_io.get("ok") and isinstance(r_io.get("module"), dict):
                    io_hidden_ok = _check_hidden_cases(client, r_io["module"], t["hidden_cases"])
            except ManifoldError:
                pass

            hybrid_hidden_ok = False
            hybrid_strategy = ""
            try:
                r_hyb = client.synth(
                    typed_cases=t["public_cases"],
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                    locals=t["locals"] or None,
                    memory_pages=t["memory_pages"],
                    prompt=t["prompt"],
                    smc_particles=24,
                    pop_size=32,
                    max_iters=6,
                    seed=42,
                )
                hybrid_strategy = str(r_hyb.get("link_strategy", ""))
                if r_hyb.get("ok") and isinstance(r_hyb.get("module"), dict):
                    hybrid_hidden_ok = _check_hidden_cases(
                        client, r_hyb["module"], t["hidden_cases"]
                    )
            except ManifoldError:
                pass

            disambig_outcomes.append(
                {
                    "id": t["id"],
                    "category": t["category"],
                    "io_only_hidden_ok": io_hidden_ok,
                    "prompt_plus_io_hidden_ok": hybrid_hidden_ok,
                    "hybrid_strategy": hybrid_strategy,
                }
            )
    finally:
        client.close()

    n_zs = max(len(zs_outcomes), 1)
    zs_valid = sum(1 for o in zs_outcomes if o["valid_wasm"])
    zs_hidden = sum(1 for o in zs_outcomes if o["hidden_ok"])
    zs_exact = sum(1 for o in zs_outcomes if o["exact_ir"])
    mean_jaccard = round(sum(o["op_jaccard"] for o in zs_outcomes) / n_zs, 4)
    lats = [o["latency_ms"] for o in zs_outcomes]
    per_cat = {}
    for cat in CATEGORIES:
        sub = [o for o in zs_outcomes if o["category"] == cat]
        if sub:
            per_cat[cat] = {
                "count": len(sub),
                "valid_rate": round(sum(1 for o in sub if o["valid_wasm"]) / len(sub), 4),
                "hidden_pass_rate": round(sum(1 for o in sub if o["hidden_ok"]) / len(sub), 4),
            }

    n_dis = max(len(disambig_outcomes), 1)
    io_only_hits = sum(1 for o in disambig_outcomes if o["io_only_hidden_ok"])
    hyb_hits = sum(1 for o in disambig_outcomes if o["prompt_plus_io_hidden_ok"])

    report = {
        "schema_version": 1,
        "suite": suite["name"],
        "bridge_model": "models/nl_latent_bridge_v1.safetensors",
        "zero_shot": {
            "tasks": len(zs_outcomes),
            "valid_wasm": zs_valid,
            "valid_wasm_rate": round(zs_valid / n_zs, 4),
            "hidden_pass": zs_hidden,
            "hidden_pass_rate": round(zs_hidden / n_zs, 4),
            "exact_ir": zs_exact,
            "mean_op_jaccard": mean_jaccard,
            "median_latency_ms": round(statistics.median(lats), 2) if lats else 0.0,
            "per_category": per_cat,
            "outcomes": zs_outcomes,
        },
        "ambiguous_io_disambiguation": {
            "tasks": len(disambig_outcomes),
            "io_only_hidden_pass": io_only_hits,
            "io_only_hidden_pass_rate": round(io_only_hits / n_dis, 4),
            "prompt_plus_io_hidden_pass": hyb_hits,
            "prompt_plus_io_hidden_pass_rate": round(hyb_hits / n_dis, 4),
            "outcomes": disambig_outcomes,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"PromptLatentBench v1 Zero-Shot (n={len(zs_outcomes)}): "
        f"valid_wasm={zs_valid}/{len(zs_outcomes)} ({zs_valid / n_zs:.1%}), "
        f"hidden_pass={zs_hidden}/{len(zs_outcomes)} ({zs_hidden / n_zs:.1%}), "
        f"op_jaccard={mean_jaccard}, exact_ir={zs_exact}/{len(zs_outcomes)}, "
        f"median_ms={report['zero_shot']['median_latency_ms']}"
    )
    print(f"  per_category={per_cat}")
    print(
        f"Ambiguous-IO Disambiguation (n={len(disambig_outcomes)}): "
        f"IO-only={io_only_hits}/{len(disambig_outcomes)} ({io_only_hits / n_dis:.1%}) -> "
        f"Prompt+IO={hyb_hits}/{len(disambig_outcomes)} ({hyb_hits / n_dis:.1%})"
    )


if __name__ == "__main__":
    main()
