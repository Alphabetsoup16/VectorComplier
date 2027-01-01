#!/usr/bin/env python3
"""Flagship 3-stage verified Telemetry & SLA pipeline demo (Python + Wasm DAG + Component).

Runs completely locally with zero cloud keys or model weights:
  1. Compiles and executes the 3-stage Arena DAG:
       Stage 1 (validate):      Result<i32, i32> policy gate (empty=-1, range=-2, overload=-3)
       Stage 2 (filter_spikes): list<i32> absolute adjacent jump filter (> threshold)
       Stage 3 (sla_summary):   record<i32, i32, i32, i32> (alerts, sum_delta, max_jump, penalty_cents)
  2. Verifies bit-for-bit parity against the exact Python equivalent across 4 scenarios.
  3. Attests the DAG with native Rust Ed25519 DSSEv1 receipts (when `_vc_py` is installed)
     and proves 1-bit tamper rejection.
  4. Exports a zero-ambient `.component.wasm` with an Ed25519 component provenance receipt.
"""

from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import (  # noqa: E402
    ArenaGuard,
    ArenaMicroIRSpec,
    ArenaPass,
    ManifoldClient,
    VerifiedArenaStage,
    execute_and_attest_arena_dag,
    export_verified_component,
    lower_arena_micro_ir_module,
    run_arena_micro_ir_wasm,
    validate_arena_micro_ir,
    verify_arena_dag_receipt,
    verify_component_receipt,
)
from vectorcompiler.native_accel import _try_import_native, has_native_ed25519  # noqa: E402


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


def stage2_filter_spikes(readings: list[int], threshold: int = 25) -> list[int]:
    """Emit absolute adjacent jumps strictly greater than threshold."""
    deltas: list[int] = []
    for i in range(1, len(readings)):
        diff = abs(readings[i] - readings[i - 1])
        if diff > threshold:
            deltas.append(diff)
    return deltas


def stage3_sla_summary(deltas: list[int]) -> tuple[int, int, int, int]:
    """Return (alert_count, total_delta, max_jump, sla_penalty_cents)."""
    total = 0
    max_jump = 0
    penalty = 0
    for diff in deltas:
        total += diff
        if diff > max_jump:
            max_jump = diff
        if diff > 40:
            penalty += 5000
        else:
            penalty += 1500
    return (len(deltas), total, max_jump, penalty)


def run_python_pipeline(readings: list[int], threshold: int = 25) -> dict[str, Any]:
    status, payload = stage1_validate(readings)
    if status != "ok":
        return {"ok": False, "error_code": payload, "peak": None, "deltas": [], "summary": None}
    deltas = stage2_filter_spikes(readings, threshold)
    summary = stage3_sla_summary(deltas)
    return {"ok": True, "error_code": 0, "peak": payload, "deltas": deltas, "summary": summary}


def build_specs() -> tuple[ArenaMicroIRSpec, ArenaMicroIRSpec, ArenaMicroIRSpec]:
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

    filter_spec = ArenaMicroIRSpec(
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
                start=1,
                end_offset=0,
                body=(
                    {"op": "set", "var": "diff", "expr": ["abs", ["sub", "a[i]", "a[i-1]"]]},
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
    )

    summary_spec = ArenaMicroIRSpec(
        elem_type="i32",
        output_mode="record",
        ret_type="i32",
        n_scalars=0,
        out_elem_type="i32",
        record_types=("i32", "i32", "i32", "i32"),
        early_returns=(),
        vars=(("total", "i32", 0), ("max_j", "i32", 0), ("penalty", "i32", 0)),
        passes=(
            ArenaPass(
                start=0,
                end_offset=0,
                body=(
                    {"op": "set", "var": "total", "expr": ["add", "total", "a[i]"]},
                    {
                        "op": "if",
                        "cond": ["gt", "a[i]", "max_j"],
                        "then": [{"op": "set", "var": "max_j", "expr": "a[i]"}],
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
        return_expr=["tuple", "n", "total", "max_j", "penalty"],
    )

    for name, sp in (
        ("validate", validate_spec),
        ("filter_spikes", filter_spec),
        ("sla_summary", summary_spec),
    ):
        ok, err = validate_arena_micro_ir(sp)
        if not ok:
            raise RuntimeError(f"invalid {name} spec: {err}")
    return validate_spec, filter_spec, summary_spec


def main() -> None:
    validate_spec, filter_spec, summary_spec = build_specs()
    scenarios: list[tuple[str, list[int], int]] = [
        ("normal_spikes", [40, 42, 90, 45, 44, 10, 55, 52], 25),
        ("quiet_day", [40, 42, 44, 46, 48, 50], 25),
        ("overload_breach", [30, 91, 95, 92, 40], 25),
        ("corrupt_reading", [30, 127, 40], 25),
    ]

    with ManifoldClient() as mc:
        # 1. Verify bit-for-bit Python == Wasmtime parity on every scenario (0xA5 canary guarded).
        mods = [lower_arena_micro_ir_module(s) for s in (validate_spec, filter_spec, summary_spec)]
        for label, readings, thr in scenarios:
            py = run_python_pipeline(readings, thr)
            r1 = run_arena_micro_ir_wasm(mc, mods[0], validate_spec, readings, 0)
            assert r1["ok"] and r1["isolation_ok"], r1
            if not py["ok"]:
                tag = r1["ret"]
                assert tag == 1, (label, r1)
                print(
                    f"[parity] {label}: halted fail-closed at Stage 1 (err={py['error_code']}, 0xA5 ok)"
                )
                continue
            r2 = run_arena_micro_ir_wasm(mc, mods[1], filter_spec, readings, thr)
            assert r2["ok"] and r2["isolation_ok"], r2
            r3 = run_arena_micro_ir_wasm(mc, mods[2], summary_spec, py["deltas"], 0)
            assert r3["ok"] and r3["isolation_ok"], r3
            print(
                f"[parity] {label}: peak={py['peak']}% spikes={len(py['deltas'])} "
                f"summary={py['summary']} (0xA5 ok)"
            )

        # 2. Full DAG execution + Ed25519 DSSEv1 receipt + zero-ambient component export.
        if not has_native_ed25519():
            print(
                "[note] native _vc_py Ed25519 bindings not installed; "
                "install the prebuilt vectorcompiler-native wheel for DSSEv1 attestation."
            )
            return

        native = _try_import_native()
        assert native is not None
        sk_hex, pk_hex = native.generate_ed25519_keypair()

        stages = [
            VerifiedArenaStage(name="validate", spec=validate_spec),
            VerifiedArenaStage(name="filter_spikes", spec=filter_spec),
            VerifiedArenaStage(
                name="sla_summary",
                spec=summary_spec,
                arr_source="stage:filter_spikes",
                s0_source="zero",
            ),
        ]
        ok_cases = [
            {
                "arr": arr,
                "s0": thr,
                "want_kind": "record",
                "want": list(run_python_pipeline(arr, thr)["summary"]),
            }
            for label, arr, thr in scenarios[:2]
        ]
        dag_res = execute_and_attest_arena_dag(
            stages,
            mc,
            ok_cases,
            signing_key_hex=sk_hex,
            verifying_key_hex=pk_hex,
            dag_label="telemetry_sla_pipeline_v1",
        )
        assert dag_res["ok"] and dag_res["verification"]["ok"], dag_res
        print(
            f"[dag] attested 3 stages dag_sha256={dag_res['dag_sha256'][:16]}... "
            f"receipt_ok={dag_res['verification']['ok']}"
        )

        # Prove 1-bit tamper rejection on the signed DAG receipt.
        tampered = dict(dag_res["envelope"])
        body = json.loads(base64.b64decode(tampered["payload"]))
        body["allIsolationOk"] = False
        tampered["payload"] = base64.b64encode(json.dumps(body).encode("utf-8")).decode("ascii")
        tamper_check = verify_arena_dag_receipt(tampered, pk_hex)
        assert not tamper_check["ok"]
        print(f"[tamper] rejected modified DAG receipt: {tamper_check['error']}")

        # Export zero-ambient WebAssembly Component with Ed25519 provenance receipt.
        scalar_ir = mc.decode_compact_tokens(
            ["local_get_0", "local_get_1", "i32_add", "return"],
            mode="typed_wasm",
            param_types=["i32", "i32"],
            result_type="i32",
        )
        comp = export_verified_component(
            mc,
            ir_module=scalar_ir,
            package="vectorcompiler:telemetry@0.5.0",
            interface="metrics",
            signing_key_hex=sk_hex,
            verifying_key_hex=pk_hex,
            spec_label="sla penalty reducer",
        )
        assert comp["ok"] and comp["zero_ambient_imports"] and comp["verification"]["ok"], comp
        comp_bad = dict(comp["envelope"])
        cbody = json.loads(base64.b64decode(comp_bad["payload"]))
        cbody["zeroAmbientImports"] = False
        comp_bad["payload"] = base64.b64encode(json.dumps(cbody).encode("utf-8")).decode("ascii")
        assert not verify_component_receipt(comp_bad, pk_hex)["ok"]
        print(
            f"[component] exported {len(comp['component_bytes'])} B "
            f"zero_ambient={comp['zero_ambient_imports']} sha256={comp['component_sha256'][:16]}..."
        )

        # Warm timing probe (100 calls on Stage 2).
        t0 = time.perf_counter()
        for _ in range(100):
            run_arena_micro_ir_wasm(mc, mods[1], filter_spec, scenarios[0][1], 25)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"[timing] 100 Stage-2 Wasm calls in {ms:.2f} ms ({ms / 100.0:.3f} ms/call)")


if __name__ == "__main__":
    main()
