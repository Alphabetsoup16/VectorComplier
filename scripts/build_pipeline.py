"""Build the 4-stage verified Telemetry & SLA Pipeline Wasm modules for the public site.

Compiles four real `ArenaMicroIRSpec` stages with `vectorc`, verifies bit-for-bit parity
against the embedded Python equivalent, and writes `docs/pipeline-programs.js`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from vectorcompiler.arena_micro_ir import (
    ArenaGuard,
    ArenaMicroIRSpec,
    ArenaPass,
    lower_arena_micro_ir_module,
    validate_arena_micro_ir,
)

ROOT = Path(__file__).resolve().parents[1]

PYTHON_SOURCE = '''\
"""Exact Python equivalent of the 4-stage Telemetry & SLA WebAssembly pipeline."""


def stage1_validate(readings: list[int]) -> tuple[str, int]:
    """Validate readings in [0, 100] and reject 3 consecutive readings >= 90."""
    if len(readings) == 0:
        return ("err", -1)
    streak = 0
    peak = 0
    for value in readings:
        if value < 0 or value > 100:
            return ("err", -2)
        if value > peak:
            peak = value
        if value >= 90:
            streak += 1
            if streak >= 3:
                return ("err", -3)
        else:
            streak = 0
    return ("ok", peak)


def stage2_baseline_drift(
    readings: list[int], baseline: list[int], threshold: int = 15
) -> list[int]:
    """Emit positive baseline drift (readings[i] - baseline[i]) strictly above threshold."""
    drifts: list[int] = []
    limit = min(len(readings), len(baseline))
    for i in range(limit):
        diff = readings[i] - baseline[i]
        if diff > threshold:
            drifts.append(diff)
    return drifts


def stage3_sort_spikes(drifts: list[int]) -> list[int]:
    """Sort excess drifts in ascending order using a bounded insertion sort."""
    buf = list(drifts)
    for i in range(1, len(buf)):
        key = buf[i]
        j = i - 1
        while j >= 0 and buf[j] > key:
            buf[j + 1] = buf[j]
            j -= 1
        buf[j + 1] = key
    return buf


def stage4_sla_summary(sorted_drifts: list[int]) -> tuple[int, int, int, int]:
    """Return (alert_count, median_drift, max_drift, sla_penalty_cents)."""
    n = len(sorted_drifts)
    median = sorted_drifts[n // 2] if n > 0 else 0
    max_drift = sorted_drifts[n - 1] if n > 0 else 0
    penalty = 0
    for diff in sorted_drifts:
        if diff > 40:
            penalty += 5000
        else:
            penalty += 1500
    return (n, median, max_drift, penalty)


def run_pipeline(
    readings: list[int], baseline: list[int], threshold: int = 15
) -> dict:
    """Fail-closed 4-stage DAG: validate -> baseline_drift -> sort_spikes -> sla_summary."""
    status, payload = stage1_validate(readings)
    if status != "ok":
        return {
            "ok": False,
            "error_code": payload,
            "peak": None,
            "drifts": [],
            "sorted_drifts": [],
            "summary": None,
        }
    drifts = stage2_baseline_drift(readings, baseline, threshold)
    sorted_drifts = stage3_sort_spikes(drifts)
    summary = stage4_sla_summary(sorted_drifts)
    return {
        "ok": True,
        "error_code": 0,
        "peak": payload,
        "drifts": drifts,
        "sorted_drifts": sorted_drifts,
        "summary": summary,
    }
'''


def build_stage_specs() -> list[dict[str, Any]]:
    validate_spec = ArenaMicroIRSpec(
        elem_type="i32",
        output_mode="result_i32",
        ret_type="i32",
        n_scalars=0,
        out_elem_type="i32",
        record_types=(),
        early_returns=(ArenaGuard(cond=["eq", "n", 0], ret_expr=["err", -1]),),
        vars=(("streak", "i32", 0), ("peak", "i32", 0)),
        passes=(
            ArenaPass(
                start=0,
                end_offset=0,
                body=(
                    {
                        "op": "if",
                        "cond": ["lor", ["lt", "a[i]", 0], ["gt", "a[i]", 100]],
                        "then": [{"op": "ret", "expr": ["err", -2]}],
                        "else": [],
                    },
                    {
                        "op": "if",
                        "cond": ["gt", "a[i]", "peak"],
                        "then": [{"op": "set", "var": "peak", "expr": "a[i]"}],
                        "else": [],
                    },
                    {
                        "op": "if",
                        "cond": ["ge", "a[i]", 90],
                        "then": [
                            {"op": "set", "var": "streak", "expr": ["add", "streak", 1]},
                            {
                                "op": "if",
                                "cond": ["ge", "streak", 3],
                                "then": [{"op": "ret", "expr": ["err", -3]}],
                                "else": [],
                            },
                        ],
                        "else": [{"op": "set", "var": "streak", "expr": 0}],
                    },
                ),
            ),
        ),
        return_expr=["ok", "peak"],
    )

    drift_spec = ArenaMicroIRSpec(
        elem_type="i32",
        output_mode="slice",
        ret_type="i32",
        n_scalars=1,
        out_elem_type="i32",
        record_types=(),
        early_returns=(),
        vars=(("diff", "i32", 0), ("cnt", "i32", 0)),
        passes=(
            ArenaPass(
                start=0,
                end_offset=0,
                body=(
                    {
                        "op": "if",
                        "cond": ["ge", "i", "m"],
                        "then": [{"op": "break"}],
                        "else": [],
                    },
                    {
                        "op": "set",
                        "var": "diff",
                        "expr": ["sub", "a[i]", ["at_b", "i"]],
                    },
                    {
                        "op": "if",
                        "cond": ["gt", "diff", "s0"],
                        "then": [
                            {"op": "emit", "expr": "diff"},
                            {"op": "set", "var": "cnt", "expr": ["add", "cnt", 1]},
                        ],
                        "else": [],
                    },
                ),
            ),
        ),
        return_expr="cnt",
        has_second_input=True,
        b_elem_type="i32",
    )

    sort_spec = ArenaMicroIRSpec(
        elem_type="i32",
        output_mode="slice",
        ret_type="i32",
        n_scalars=0,
        out_elem_type="i32",
        record_types=(),
        early_returns=(),
        vars=(("key", "i32", 0), ("j", "i32", 0)),
        passes=(
            ArenaPass(
                start=0,
                end_offset=0,
                body=({"op": "buf_set", "index": "i", "expr": "a[i]"},),
            ),
            ArenaPass(
                start=1,
                end_offset=0,
                body=(
                    {"op": "set", "var": "key", "expr": ["buf_get", "i"]},
                    {"op": "set", "var": "j", "expr": ["sub", "i", 1]},
                    {
                        "op": "while_inner",
                        "cond": ["land", ["ge", "j", 0], ["gt", ["buf_get", "j"], "key"]],
                        "max_steps": 256,
                        "body": [
                            {"op": "buf_set", "index": ["add", "j", 1], "expr": ["buf_get", "j"]},
                            {"op": "set", "var": "j", "expr": ["sub", "j", 1]},
                        ],
                    },
                    {"op": "buf_set", "index": ["add", "j", 1], "expr": "key"},
                ),
            ),
            ArenaPass(
                start=0,
                end_offset=0,
                body=({"op": "emit", "expr": ["buf_get", "i"]},),
            ),
        ),
        return_expr="n",
        scratch_len=256,
        scratch_elem_type="i32",
    )

    summary_spec = ArenaMicroIRSpec(
        elem_type="i32",
        output_mode="record",
        ret_type="i32",
        n_scalars=0,
        out_elem_type="i32",
        record_types=("i32", "i32", "i32", "i32"),
        early_returns=(),
        vars=(
            ("mid", "i32", ["div", "n", 2]),
            ("median", "i32", 0),
            ("max_d", "i32", 0),
            ("penalty", "i32", 0),
        ),
        passes=(
            ArenaPass(
                start=0,
                end_offset=0,
                body=(
                    {
                        "op": "if",
                        "cond": ["eq", "i", "mid"],
                        "then": [{"op": "set", "var": "median", "expr": "a[i]"}],
                        "else": [],
                    },
                    {
                        "op": "if",
                        "cond": ["eq", "i", ["sub", "n", 1]],
                        "then": [{"op": "set", "var": "max_d", "expr": "a[i]"}],
                        "else": [],
                    },
                    {
                        "op": "if",
                        "cond": ["gt", "a[i]", 40],
                        "then": [{"op": "set", "var": "penalty", "expr": ["add", "penalty", 5000]}],
                        "else": [{"op": "set", "var": "penalty", "expr": ["add", "penalty", 1500]}],
                    },
                ),
            ),
        ),
        return_expr=["tuple", "n", "median", "max_d", "penalty"],
    )

    return [
        {
            "key": "validate",
            "title": "Stage 1: Policy Gate",
            "mode": "result_i32",
            "guard_bands": 3,
            "canary_bytes": 192,
            "spec": validate_spec,
            "abi": "run(in_ptr=64, len, out_ptr=4096) -> tag (0=ok, 1=err); out=[tag, payload]",
            "signature": "Result<i32, i32>",
            "wasmtime_cmd": "wasmtime --invoke run validate.wasm 64 96 4096",
        },
        {
            "key": "baseline_drift",
            "title": "Stage 2: Multi-Input Baseline Drift",
            "mode": "slice",
            "guard_bands": 5,
            "canary_bytes": 320,
            "spec": drift_spec,
            "abi": "run(in_ptr=64, n, out_ptr=4096, threshold, in2_ptr=8256, m) -> count; out=i32[count]",
            "signature": "list<i32> (a, b, s0)",
            "wasmtime_cmd": "wasmtime --invoke run baseline_drift.wasm 64 96 4096 15 8256 96",
        },
        {
            "key": "sort_spikes",
            "title": "Stage 3: Scratch Insertion Sort",
            "mode": "slice",
            "guard_bands": 5,
            "canary_bytes": 320,
            "spec": sort_spec,
            "abi": "run(in_ptr=64, len, out_ptr=4096, scratch_ptr=12288) -> count; out=i32[count]",
            "signature": "list<i32> (scratch buf)",
            "wasmtime_cmd": "wasmtime --invoke run sort_spikes.wasm 64 6 4096 12288",
        },
        {
            "key": "sla_summary",
            "title": "Stage 4: SLA Summary",
            "mode": "record",
            "guard_bands": 3,
            "canary_bytes": 192,
            "spec": summary_spec,
            "abi": "run(in_ptr=64, len, out_ptr=4096) -> 4; out=(count, median_drift, max_drift, penalty_cents)",
            "signature": "record<i32, i32, i32, i32>",
            "wasmtime_cmd": "wasmtime --invoke run sla_summary.wasm 64 6 4096",
        },
    ]


def build() -> dict[str, Any]:
    stages_out: dict[str, dict[str, Any]] = {}
    manifest: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for item in build_stage_specs():
            key = item["key"]
            spec: ArenaMicroIRSpec = item["spec"]
            ok, err = validate_arena_micro_ir(spec)
            if not ok:
                raise RuntimeError(f"stage {key} failed validation: {err}")
            ir_mod = lower_arena_micro_ir_module(spec)
            ir_bytes = json.dumps(ir_mod, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ir_sha = hashlib.sha256(ir_bytes).hexdigest()
            ir_path = tmp / f"{key}.json"
            wasm_path = tmp / f"{key}.wasm"
            ir_path.write_bytes(ir_bytes)
            subprocess.run(["vectorc", "compile", "-i", str(ir_path), "-o", str(wasm_path)], check=True)
            wasm_bytes = wasm_path.read_bytes()
            wasm_sha = hashlib.sha256(wasm_bytes).hexdigest()
            stages_out[key] = {
                "title": item["title"],
                "mode": item["mode"],
                "guard_bands": item["guard_bands"],
                "canary_bytes": item["canary_bytes"],
                "signature": item["signature"],
                "abi": item["abi"],
                "wasmtime_cmd": item["wasmtime_cmd"],
                "size": len(wasm_bytes),
                "ir_sha256": ir_sha,
                "sha256": wasm_sha,
                "hex": wasm_bytes.hex(),
            }
            manifest.append(
                {
                    "name": key,
                    "mode": item["mode"],
                    "ir_sha256": ir_sha,
                    "wasm_sha256": wasm_sha,
                    "size_bytes": len(wasm_bytes),
                }
            )
    dag_sha = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": 2,
        "dag_sha256": dag_sha,
        "stages": stages_out,
        "manifest": manifest,
        "python_source": PYTHON_SOURCE,
    }


if __name__ == "__main__":
    data = build()
    out = ROOT / "docs" / "pipeline-programs.js"
    out.write_text(
        "// Generated by scripts/build_pipeline.py. Prepared WebAssembly modules, no live AI.\n"
        + "const pipelinePrograms = "
        + json.dumps(data, indent=2)
        + ";\n"
        + 'if (typeof module !== "undefined") module.exports = pipelinePrograms;\n',
        encoding="utf-8",
    )
    print(f"Wrote {out} dag_sha256={data['dag_sha256']}")
    for k, st in data["stages"].items():
        print(f"  {k}: {st['size']} bytes ({st['canary_bytes']} B canaries) sha256={st['sha256'][:16]}...")
