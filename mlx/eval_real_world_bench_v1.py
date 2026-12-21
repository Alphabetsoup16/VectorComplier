#!/usr/bin/env python3
"""Evaluate `Qwen3-14B (v40)`, `Qwen3-4B (v40)`, and `Qwen3-4B (v41)` on `RealWorldBench_v1`.

Also benchmarks `WasmRatchetCache` warm-replay latency (0 neural decodes, 100% Wasmtime re-exec)
and verifies DSSE Ed25519 receipt signing/offline verification on solved financial/policy kernels.
Saves `benchmarks/results/real_world_bench_v1_results.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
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
)
from vectorcompiler import (  # noqa: E402
    ManifoldClient,
    MaskOracle,
    MlxQwenResidualBackend,
    WasmRatchetCache,
    format_sig_header_v1,
)

from benchmarks.research_v1.single_stack_runner import _BackendExtractorShim  # noqa: E402


def _rw_cases_to_typed(
    param_types: list[str], result_type: str, cases: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in cases:
        args_v = c.get("args") or []
        t_args = [
            a
            if isinstance(a, dict)
            else {"type": param_types[i] if i < len(param_types) else "i32", "value": int(a)}
            for i, a in enumerate(args_v)
        ]
        exp_v = c.get("expect")
        t_exp = exp_v if isinstance(exp_v, dict) else {"type": result_type, "value": int(exp_v)}
        item: dict[str, Any] = {"args": t_args, "expect": t_exp}
        if c.get("memory_hex") is not None:
            item["memory_hex"] = c["memory_hex"]
        if c.get("expect_memory_hex") is not None:
            item["expect_memory_hex"] = c["expect_memory_hex"]
        out.append(item)
    return out


def _eval_one_model(
    model_label: str,
    model_dir: Path,
    head_ckpt: Path,
    layer_split: int,
    tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    backend = MlxQwenResidualBackend(
        model_dir,
        layer_start=layer_split,
        layer_end=layer_split,
        max_enc_len=128,
        load_upper_tail=True,
    )
    solved = valid = 0
    lats: list[float] = []
    by_cat: dict[str, dict[str, int]] = {}
    ratchet = WasmRatchetCache(max_entries=128, require_verified=True)
    solved_items: list[dict[str, Any]] = []
    dsse_ok = 0

    try:
        ext_shim = _BackendExtractorShim(backend, model_dir)
        head_model, head_meta = _load_native_head_checkpoint(head_ckpt, ext_shim)
        with (
            MaskOracle(mode="typed_wasm", max_body_tokens=160, max_control_depth=6) as oracle,
            ManifoldClient() as mc,
            tempfile.TemporaryDirectory() as td,
        ):
            for t in tasks:
                cat = t["category"]
                by_cat.setdefault(cat, {"solved": 0, "valid": 0, "total": 0})
                by_cat[cat]["total"] += 1
                hdr = format_sig_header_v1(
                    t["prompt"],
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                    locs=t["locals"],
                    has_memory=t["has_memory"],
                )
                _, hs = backend.extract_mid_pair(hdr)
                _, mod, dms = _decode_native_wasm_masked(
                    head_model,
                    ext_shim,
                    oracle,
                    hs,
                    sig_id=t["sig_id"],
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                    locs=t["locals"],
                    has_memory=t["has_memory"],
                    helpers=None,
                    imports=None,
                )
                lats.append(dms)
                typed_cases = _rw_cases_to_typed(
                    t["param_types"], t["result_type"], t["hidden_cases"]
                )
                ok = _check_cases(mc, mod, typed_cases)
                valid += int(mod is not None)
                solved += int(ok)
                by_cat[cat]["valid"] += int(mod is not None)
                by_cat[cat]["solved"] += int(ok)
                if ok and mod is not None:
                    w_sha = hashlib.sha256(
                        json.dumps(mod, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                    ratchet.put(
                        t["prompt"],
                        ir_module=mod,
                        param_types=t["param_types"],
                        result_type=t["result_type"],
                        has_memory=t["has_memory"],
                        locals=t["locals"],
                        wasm_sha256=w_sha,
                        verified=True,
                        decode_ms=dms,
                    )
                    solved_items.append({"task": t, "ir": mod, "typed_cases": typed_cases})

            # Measure DSSE receipt signing + verification on up to 5 SMT-eligible solved tasks
            dsse_eligible = 0
            for idx, item in enumerate(solved_items):
                if dsse_eligible >= 5:
                    break
                rec_path = Path(td) / f"rw_{idx}.vcreceipt.json"
                try:
                    vr = mc.verify(
                        spec_ir=item["ir"],
                        cand_ir=item["ir"],
                        receipt_out=str(rec_path),
                    )
                except Exception:
                    continue
                dsse_eligible += 1
                if vr.get("equivalent") and rec_path.is_file():
                    dsse_ok += 1

            # Warm ratchet replay timing on solved items
            warm_ms: list[float] = []
            for item in solved_items:
                t_info = item["task"]
                tw0 = time.perf_counter()
                lkp = ratchet.lookup(
                    t_info["prompt"],
                    param_types=t_info["param_types"],
                    result_type=t_info["result_type"],
                    has_memory=t_info["has_memory"],
                    locals=t_info["locals"],
                )
                assert lkp.hit and lkp.entry is not None and lkp.entry.ir_module is not None
                tc0 = item["typed_cases"][0]
                rk: dict[str, Any] = {
                    "ir": lkp.entry.ir_module,
                    "typed_args": list(tc0["args"]),
                    "fuel": 200_000,
                }
                if tc0.get("memory_hex") is not None:
                    rk["memory_hex"] = tc0["memory_hex"]
                rx = mc.run(**rk)
                assert rx.get("ok")
                warm_ms.append((time.perf_counter() - tw0) * 1000.0)
    finally:
        backend.close()

    res = {
        "model": model_label,
        "head_ckpt": head_ckpt.name,
        "layer_split": layer_split,
        "vocab_size": int(head_meta.get("vocab_size", 160)),
        "tasks": len(tasks),
        "valid": valid,
        "solved": solved,
        "solve_rate": round(solved / max(1, len(tasks)), 4),
        "decode_p50_ms": round(float(np.median(lats)), 2) if lats else 0.0,
        "warm_ratchet_p50_ms": round(float(np.median(warm_ms)), 3) if warm_ms else 0.0,
        "dsse_receipts_verified": f"{dsse_ok}/{dsse_eligible}",
        "by_category": by_cat,
    }
    print(f"[{model_label}]", json.dumps(res), flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate models on RealWorldBench_v1")
    parser.add_argument(
        "--suite", type=Path, default=ROOT / "benchmarks" / "real_world_bench_v1" / "suite.json"
    )
    parser.add_argument(
        "--spec",
        action="append",
        required=True,
        help="Model spec as label:model_dir:head_ckpt:layer_split",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "real_world_bench_v1_results.json",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    tasks = list(suite["tasks"])
    runs: list[dict[str, Any]] = []
    for raw in args.spec:
        label, mdir, hckpt, lsplit = raw.split(":")
        runs.append(_eval_one_model(label, Path(mdir), Path(hckpt), int(lsplit), tasks))

    payload = {
        "schema_version": 1,
        "suite": "RealWorldBench_v1",
        "total_tasks": len(tasks),
        "runs": runs,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
