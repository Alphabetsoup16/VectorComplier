#!/usr/bin/env python3
"""Evaluate the distilled H_20 160-token Rust speculative drafter on PLB_40 (Apple Silicon MLX).

Loads one frozen `/tmp/vc-cache/qwen3-14b-4bit` backend (`layer_end=20`), runs the winning
50%-depth `160`-token `QwenNativeWasmHeadMLX` verifier against the standalone Rust
`DirectLatentWasmDecoder` loaded by `target/release/manifold`, verifies bit-identical greedy
parity (`s_ids == g_ids`) across all 40 `PLB_40` tasks, and records acceptance rate,
greedy vs speculative latency, speedup, solve rate, and checkpoint footprint.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "sdk" / "python", ROOT / "mlx"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_native_wasm_head_7b import (  # noqa: E402
    _check_cases,
    _decode_native_wasm_masked,
    _load_native_head_checkpoint,
    _speculative_decode_native_wasm,
)
from vectorcompiler import (  # noqa: E402
    LatentSession,
    ManifoldClient,
    MaskOracle,
    MlxQwenResidualBackend,
    format_sig_header_v1,
)

from benchmarks.research_v1.single_stack_runner import _BackendExtractorShim  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify H_20 160-tok Rust speculative drafter")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/vc-cache/qwen3-14b-4bit"))
    parser.add_argument("--head-ckpt", type=Path, required=True)
    parser.add_argument("--drafter-ckpt", type=Path, required=True)
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument("--layer-split", type=int, default=20)
    parser.add_argument("--drafter-max-enc-len", type=int, default=96)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "speculative_h20_ir160_results.json",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    plb_suite = json.loads(
        (ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    plb_tasks = list(plb_suite["zero_shot_tasks"])

    backend = MlxQwenResidualBackend(
        args.model_dir,
        layer_start=args.layer_split,
        layer_end=args.layer_split,
        max_enc_len=args.drafter_max_enc_len,
        load_upper_tail=True,
    )
    try:
        ext_shim = _BackendExtractorShim(backend, args.model_dir)
        verifier_model, head_meta = _load_native_head_checkpoint(args.head_ckpt, ext_shim)

        print(
            f"Loaded verifier {args.head_ckpt.name} "
            f"(split={head_meta.get('layer_split')}, vocab={head_meta.get('vocab_size')})",
            flush=True,
        )
        plb_items: list[tuple[dict[str, Any], np.ndarray]] = []
        for t in plb_tasks:
            hdr = format_sig_header_v1(
                t["prompt"],
                param_types=list(t["param_types"]),
                result_type=str(t["result_type"]),
                locs=list(t.get("locals") or []),
                has_memory=bool(t.get("has_memory") or t.get("memory_pages") is not None),
            )
            _, h_split = backend.extract_mid_pair(hdr)
            plb_items.append((t, np.asarray(h_split, dtype=np.float16)))

        parity_ok = 0
        solved_greedy = 0
        solved_spec = 0
        acc_num = 0
        acc_den = 0
        greedy_lats: list[float] = []
        spec_lats: list[float] = []
        mismatches: list[dict[str, Any]] = []
        by_family: dict[str, dict[str, int]] = {}

        with (
            MaskOracle(mode="typed_wasm", max_body_tokens=128, max_control_depth=6) as oracle,
            LatentSession() as latent,
            ManifoldClient() as mc,
        ):
            for idx, (task, h_np) in enumerate(plb_items):
                pt = list(task["param_types"])
                rt = str(task["result_type"])
                locs = list(task.get("locals") or [])
                hm = bool(task.get("has_memory") or task.get("memory_pages") is not None)
                sid = int(task.get("sig_id", 0))
                cases = list(
                    task.get("hidden_cases") or task.get("cases") or task.get("io_cases") or []
                )
                fam = str(task.get("category") or task.get("family") or "other")
                by_family.setdefault(fam, {"solved": 0, "valid": 0, "total": 0, "parity": 0})
                by_family[fam]["total"] += 1

                g_ids, g_mod, g_ms = _decode_native_wasm_masked(
                    verifier_model,
                    ext_shim,
                    oracle,
                    h_np,
                    sig_id=sid,
                    param_types=pt,
                    result_type=rt,
                    locs=locs,
                    has_memory=hm,
                    helpers=None,
                    imports=None,
                )
                s_ids, s_mod, s_ms, n_acc, n_tot = _speculative_decode_native_wasm(
                    verifier_model,
                    ext_shim,
                    oracle,
                    latent,
                    args.drafter_ckpt,
                    h_np,
                    sig_id=sid,
                    param_types=pt,
                    result_type=rt,
                    locs=locs,
                    has_memory=hm,
                    helpers=None,
                    imports=None,
                    drafter_max_enc_len=args.drafter_max_enc_len,
                )
                is_parity = s_ids == g_ids
                if is_parity:
                    parity_ok += 1
                    by_family[fam]["parity"] += 1
                else:
                    mismatches.append(
                        {
                            "idx": idx,
                            "name": task.get("name", f"task_{idx}"),
                            "greedy_len": len(g_ids),
                            "spec_len": len(s_ids),
                            "greedy_head": g_ids[:12],
                            "spec_head": s_ids[:12],
                        }
                    )
                g_ok = _check_cases(mc, g_mod, cases)
                s_ok = _check_cases(mc, s_mod, cases)
                solved_greedy += int(g_ok)
                solved_spec += int(s_ok)
                by_family[fam]["solved"] += int(s_ok)
                by_family[fam]["valid"] += int(s_mod is not None)
                acc_num += n_acc
                acc_den += n_tot
                greedy_lats.append(g_ms)
                spec_lats.append(s_ms)

        med_g = float(np.median(greedy_lats))
        med_s = float(np.median(spec_lats))
        cloud_metrics = None
        if args.metrics_json is not None and args.metrics_json.is_file():
            cloud_metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))

        out: dict[str, Any] = {
            "schema_version": 1,
            "suite": "SpeculativeDrafter_H20_IR160_PLB40",
            "backbone": "Qwen3-14B-4bit",
            "layer_split": args.layer_split,
            "vocab_size": int(head_meta.get("vocab_size", 160)),
            "teacher_head": args.head_ckpt.name,
            "drafter_ckpt": args.drafter_ckpt.name,
            "drafter_bytes": args.drafter_ckpt.stat().st_size,
            "drafter_mb": round(args.drafter_ckpt.stat().st_size / 1e6, 2),
            "plb_40": {
                "tasks": len(plb_items),
                "solved_greedy": solved_greedy,
                "solved_speculative": solved_spec,
                "solve_rate": round(solved_spec / max(1, len(plb_items)), 4),
                "speculative_exact_parity": f"{parity_ok}/{len(plb_items)}",
                "speculative_parity_ok": parity_ok == len(plb_items),
                "accept_rate": round(acc_num / max(1, acc_den), 4),
                "accepted_over_total": f"{acc_num}/{acc_den}",
                "median_greedy_ms": round(med_g, 2),
                "median_spec_ms": round(med_s, 2),
                "speedup_x": round(med_g / max(1e-6, med_s), 3),
                "by_family": by_family,
                "mismatches": mismatches,
            },
            "cloud_metrics": cloud_metrics,
            "total_seconds": round(time.perf_counter() - t0, 2),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out["plb_40"], indent=2), flush=True)
        print(f"Saved {args.out}", flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
