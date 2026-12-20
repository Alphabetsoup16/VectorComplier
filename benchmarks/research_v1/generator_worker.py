#!/usr/bin/env python3
"""Process-isolated generator worker for `research_v1`.

Receives ONLY an allowlisted JSONL input file (no hidden cases, no reference IR,
no expected answers, no verifier secrets) and writes an immutable Prediction Manifest
(`predictions.jsonl` + `run_meta.json`) to `--out-dir`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import ManifoldClient  # noqa: E402

from benchmarks.research_v1.protocol import (  # noqa: E402
    canonical_json_sha256,
    load_protocol_manifest,
    sanitize_generator_request,
    write_prediction_manifest,
)


def _empty_timings(total_ms: float = 0.0) -> dict[str, float]:
    return {
        "prefill": 0.0,
        "gate": 0.0,
        "extract": 0.0,
        "decode": 0.0,
        "compile": 0.0,
        "execute": 0.0,
        "readout": 0.0,
        "total": round(total_ms, 3),
    }


def _ir_binary(op: str) -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": op},
                {"op": "return"},
            ],
        },
    }


def _offline_fixture_predict(
    req: Mapping[str, Any],
    *,
    run_id: str,
    seed: int,
    mc: ManifoldClient,
    weights_path: Path | None,
) -> dict[str, Any]:
    """Deterministic offline generator adapter for M0 isolation & failure-mode tests."""
    t0 = time.perf_counter()
    req_id = str(req["request_id"])
    prompt = str(req["prompt"])
    low = prompt.lower()

    base: dict[str, Any] = {
        "run_id": run_id,
        "request_id": req_id,
        "attempt_index": 0,
        "seed": seed,
        "checkpoint_id": "offline_fixture_v1",
        "checkpoint_sha256": hashlib.sha256(b"offline_fixture_v1").hexdigest(),
        "actual_backend": "offline_fixture_wasmtime",
        "route": "latent_wasm",
        "route_reason": "fixture_compute",
        "signature_source": "supplied_track" if "signature" in req else "inferred_from_prompt",
        "args_source": "inferred_from_prompt",
        "program_ir_sha256": "",
        "wasm_sha256": "",
        "validation_status": "skipped",
        "trap_reason": None,
        "fuel_used": 0,
        "selected_candidate_index": 0,
        "result_provenance": "none",
        "raw_wasm_output": None,
        "final_response": "",
        "used_fallback": False,
        "stage_timings_ms": _empty_timings(),
        "failure_reason": None,
        "terminal_outcome": "error",
        "emitted_ir": None,
    }

    if weights_path is not None and not weights_path.is_file():
        base["route"] = "error"
        base["route_reason"] = "missing_weights_fail_closed"
        base["failure_reason"] = f"missing_asset:{weights_path.name}"
        base["terminal_outcome"] = "missing_asset"
        base["stage_timings_ms"] = _empty_timings((time.perf_counter() - t0) * 1000.0)
        return base

    if "[simulate_timeout]" in low:
        base["route"] = "error"
        base["route_reason"] = "timeout_exceeded"
        base["failure_reason"] = "request_timeout"
        base["terminal_outcome"] = "timeout"
        base["stage_timings_ms"] = _empty_timings((time.perf_counter() - t0) * 1000.0)
        return base

    if "[simulate_fallback]" in low:
        base["route"] = "upstream_fallback"
        base["route_reason"] = "unexpected_upstream_rescue"
        base["result_provenance"] = "upstream_rescue"
        base["used_fallback"] = True
        nums = [int(x) for x in re.findall(r"-?\d+", prompt)]
        ans = str(nums[0] + nums[1]) if len(nums) >= 2 else "fallback"
        base["final_response"] = ans
        base["terminal_outcome"] = "upstream_fallback"
        base["stage_timings_ms"] = _empty_timings((time.perf_counter() - t0) * 1000.0)
        return base

    if "explain" in low or "basil" in low or "chat" in low:
        base["route"] = "bypass_prose"
        base["route_reason"] = "gate_declined_chat"
        base["signature_source"] = "none"
        base["args_source"] = "none"
        base["result_provenance"] = "bypass_llm"
        base["final_response"] = "Polyphenol oxidase oxidizes freshly cut basil leaves."
        base["terminal_outcome"] = "bypass_ok"
        base["stage_timings_ms"] = _empty_timings((time.perf_counter() - t0) * 1000.0)
        return base

    nums = [int(x) for x in re.findall(r"-?\d+", prompt)]
    a, b = (nums[0], nums[1]) if len(nums) >= 2 else (0, 0)

    if "[simulate_wrong_valid_ir]" in low:
        ir = _ir_binary("i32_sub")
    elif "[simulate_trap]" in low or "divide" in low:
        ir = _ir_binary("i32_div_s")
    elif "multiply" in low or "*" in prompt:
        ir = _ir_binary("i32_mul")
    elif "xor" in low or "^" in prompt:
        ir = _ir_binary("i32_xor")
    else:
        ir = _ir_binary("i32_add")

    base["emitted_ir"] = ir
    base["program_ir_sha256"] = canonical_json_sha256(ir)
    t_exec = time.perf_counter()
    try:
        run_res = mc.run(
            ir=ir,
            typed_args=[{"type": "i32", "value": a}, {"type": "i32", "value": b}],
            fuel=100_000,
        )
    except Exception as exc:
        exec_ms = (time.perf_counter() - t_exec) * 1000.0
        base["validation_status"] = "valid"
        base["trap_reason"] = str(exc)
        base["failure_reason"] = "wasmtime_trap"
        base["terminal_outcome"] = "trap"
        timings = _empty_timings((time.perf_counter() - t0) * 1000.0)
        timings["execute"] = round(exec_ms, 3)
        base["stage_timings_ms"] = timings
        return base

    exec_ms = (time.perf_counter() - t_exec) * 1000.0
    if not run_res.get("ok") or run_res.get("trapped"):
        base["validation_status"] = "valid"
        base["trap_reason"] = str(run_res.get("error") or run_res.get("trap") or "wasm_trap")
        base["failure_reason"] = "wasmtime_trap"
        base["terminal_outcome"] = "trap"
        timings = _empty_timings((time.perf_counter() - t0) * 1000.0)
        timings["execute"] = round(exec_ms, 3)
        base["stage_timings_ms"] = timings
        return base

    val = (run_res.get("result_scalar") or {}).get("value")
    base["validation_status"] = "valid"
    base["wasm_sha256"] = hashlib.sha256(json.dumps(ir, sort_keys=True).encode("utf-8")).hexdigest()
    base["fuel_used"] = int(run_res.get("fuel_used") or 0)
    base["result_provenance"] = "live_wasmtime"
    base["raw_wasm_output"] = str(val)
    base["final_response"] = str(val)
    base["terminal_outcome"] = "solved"
    timings = _empty_timings((time.perf_counter() - t0) * 1000.0)
    timings["execute"] = round(exec_ms, 3)
    base["stage_timings_ms"] = timings
    return base


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Process-isolated research_v1 generator worker")
    parser.add_argument("--input", type=Path, required=True, help="Allowlisted input JSONL")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--adapter",
        choices=("offline_fixture",),
        default="offline_fixture",
        help="Generator backend adapter",
    )
    parser.add_argument("--run-id", default="dev_run", help="Unique run identifier")
    parser.add_argument("--seed", type=int, default=11, help="Fixed RNG seed")
    parser.add_argument("--weights-path", type=Path, default=None, help="Optional weights check")
    parser.add_argument("--manifold-bin", type=Path, default=None, help="Path to manifold binary")
    args = parser.parse_args(argv)

    manifest = load_protocol_manifest()
    if not args.input.is_file():
        raise SystemExit(f"Generator input file not found: {args.input}")

    sanitized_requests: list[dict[str, Any]] = []
    for lineno, line in enumerate(args.input.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise SystemExit(f"Line {lineno} in {args.input} is not a JSON object")
        sanitized_requests.append(sanitize_generator_request(raw, manifest))

    m_bin = args.manifold_bin
    if m_bin is None and os.environ.get("MANIFOLD_BIN"):
        m_bin = Path(os.environ["MANIFOLD_BIN"])

    predictions: list[dict[str, Any]] = []
    with ManifoldClient(binary=m_bin) as mc:
        for req in sanitized_requests:
            predictions.append(
                _offline_fixture_predict(
                    req,
                    run_id=args.run_id,
                    seed=args.seed,
                    mc=mc,
                    weights_path=args.weights_path,
                )
            )

    write_prediction_manifest(
        args.out_dir,
        predictions,
        run_id=args.run_id,
        seed=args.seed,
        input_path=args.input,
        checkpoint_id="offline_fixture_v1",
        checkpoint_sha256=hashlib.sha256(b"offline_fixture_v1").hexdigest(),
        actual_backend="offline_fixture_wasmtime",
        command=sys.argv if argv is None else ["generator_worker.py", *argv],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
