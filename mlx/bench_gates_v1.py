#!/usr/bin/env python3
"""Preregistered 4-Gate AgentBench v2 harness (v0.5.0).

Runs all 4 sequential pass/kill gates live against `local/qwen4-nvfp4` (Splash inside
`try/finally: qwen stop`) and `target/release/{manifold,vectorc}`:
- Gate 1: Standalone Kernels (loads/updates 16-task `agent_bench_manifold`)
- Gate 2: Transactional CAS Edits (valid + invalid `IrPatch` transactions, zero outside mutations)
- Gate 3: Trace-Guided Repair (`predict_trace` first-divergence + shrunk Z3 counterexample -> repair)
- Gate 4: Contract-Linked Programs (`RoutineContract` Z3 proofs + signed `.vcreceipt.json`)
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from agent_bench_manifold import (
    _build_tasks,
    _chat,
    _eval_manifold_arm,
    _eval_raw_arm,
    _load_splash_settings,
    _manifold_tool_specs,
    _wait_for_splash,
)
from oracle_client import repo_root
from vectorcompiler import ManifoldClient, ManifoldError


def _run_gate2_cas(
    spec: dict[str, Any],
    mc: ManifoldClient,
    model: str,
    splash_key: str,
) -> dict[str, Any]:
    tools = [
        t
        for t in _manifold_tool_specs()
        if t["function"]["name"] in ("manifold_superopt", "manifold_run")
    ]
    # Add `patch` to manifold_superopt for live Qwen4 Gate 2 edits
    for t in tools:
        if t["function"]["name"] == "manifold_superopt":
            t["function"]["parameters"]["properties"]["patch"] = {"type": "object"}

    passed = 0
    hidden_wrong = 0
    details: list[dict[str, Any]] = []

    for task in spec["gate2_cas_tasks"]:
        t0 = time.perf_counter()
        prompt = (
            "Apply the exact transactional Compare-and-Swap `patch` below using `manifold_superopt` "
            f"(`prove={str(task['prove_against_original']).lower()}`) and report ok:\n"
            f"ir={json.dumps(task['ir'])}\npatch={json.dumps(task['patch'])}"
        )
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": "Call `manifold_superopt` with the provided `ir`, `patch`, and `prove`.",
            },
            {"role": "user", "content": prompt},
        ]
        mod: dict[str, Any] | None = None
        patch_applied = False
        for turn in range(3):
            tool_choice = "required" if turn == 0 else "auto"
            try:
                resp = _chat(
                    model,
                    splash_key,
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    max_tokens=1536,
                    reasoning_effort="low",
                )
            except Exception as exc:
                if tool_choice == "required" and "400" in str(exc):
                    resp = _chat(
                        model,
                        splash_key,
                        messages,
                        tools=tools,
                        tool_choice="auto",
                        max_tokens=1536,
                        reasoning_effort="low",
                    )
                else:
                    raise
            msg = resp["choices"][0]["message"]
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                break
            messages.append(msg)
            for tc in tcalls:
                fn = tc["function"]["name"]
                fargs = json.loads(tc["function"]["arguments"] or "{}")
                try:
                    if fn == "manifold_superopt":
                        fargs.setdefault("ir", task["ir"])
                        fargs.setdefault("patch", task["patch"])
                        fargs["prove"] = bool(task["prove_against_original"])
                    res = mc.call_tool(fn, fargs)
                    if res.get("module"):
                        mod = res["module"]
                    if res.get("patch_applied"):
                        patch_applied = True
                    out_txt = json.dumps(res)
                except Exception as exc:
                    out_txt = json.dumps({"error": str(exc)})
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out_txt})

        task_ok = bool(mod) and patch_applied
        if mod is not None:
            batch = mc.run(
                cases=[{"args": c[0], "expect_i32": c[1]} for c in task["hidden_cases"]],
                ir=mod,
            )
            if not batch.get("ok"):
                task_ok = False
                hidden_wrong += 1
        if task_ok:
            passed += 1
        details.append(
            {"id": task["id"], "ok": task_ok, "latency_sec": round(time.perf_counter() - t0, 2)}
        )

    # Adversarial invalid CAS rejection check (deterministic)
    invalid_rejected = 0
    base_ir = spec["gate2_cas_tasks"][0]["ir"]
    for bad in spec["gate2_invalid_patches"]:
        try:
            mc.superopt(ir=base_ir, prove=False, patch=bad["patch"])
        except ManifoldError:
            invalid_rejected += 1

    return {
        "valid_passed": passed,
        "valid_total": len(spec["gate2_cas_tasks"]),
        "invalid_rejected": invalid_rejected,
        "invalid_total": len(spec["gate2_invalid_patches"]),
        "hidden_wrong": hidden_wrong,
        "details": details,
    }


def _run_gate3_trace_repair(
    spec: dict[str, Any],
    mc: ManifoldClient,
    model: str,
    splash_key: str,
) -> dict[str, Any]:
    tools = [
        t
        for t in _manifold_tool_specs()
        if t["function"]["name"] in ("manifold_synth", "manifold_prove_equiv", "manifold_run")
    ]
    for t in tools:
        if t["function"]["name"] == "manifold_run":
            t["function"]["parameters"]["properties"]["predict_trace"] = {"type": "array"}

    passed = 0
    z3_count = 0
    hidden_wrong = 0
    details: list[dict[str, Any]] = []

    for task in spec["gate3_trace_repair_tasks"]:
        t0 = time.perf_counter()
        div_res = mc.run(
            task["probe_args"], ir=task["buggy_ir"], predict_trace=task["predict_trace"]
        )
        eq_res = mc.prove_equiv(task["ref_ir"], task["buggy_ir"], solver="z3")
        div = div_res.get("first_divergence")
        cx = eq_res.get("counterexample")
        prompt = (
            f"Repair the buggy kernel for `io={task['io']}` by calling `manifold_synth` with "
            "`io`, `candidate_ir`, `ref_ir`, and `solver='z3'` (omit `patch` unless you verify exact 0-based indices in `buggy_ir.func.body`).\n"
            f"First trace divergence: {json.dumps(div)}\n"
            f"Shrunk Z3 counterexample: {json.dumps(cx)}\n"
            f"buggy_ir={json.dumps(task['buggy_ir'])}"
        )
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a compiler repair agent. Call `manifold_synth` immediately on turn 1 "
                    "to repair and formally Z3-prove the buggy kernel."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        mod: dict[str, Any] | None = None
        z3_ok = False
        tool_calls_made: list[str] = []
        for turn in range(3):
            tool_choice = "required" if turn == 0 else "auto"
            try:
                resp = _chat(
                    model,
                    splash_key,
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    max_tokens=1536,
                    reasoning_effort="low",
                )
            except Exception as exc:
                if tool_choice == "required" and "400" in str(exc):
                    resp = _chat(
                        model,
                        splash_key,
                        messages,
                        tools=tools,
                        tool_choice="auto",
                        max_tokens=1536,
                        reasoning_effort="low",
                    )
                else:
                    raise
            msg = resp["choices"][0]["message"]
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                break
            messages.append(msg)
            for tc in tcalls:
                fn = tc["function"]["name"]
                tool_calls_made.append(fn)
                fargs = json.loads(tc["function"]["arguments"] or "{}")
                try:
                    if fn == "manifold_synth":
                        fargs["io"] = task["io"]
                        fargs["ref_ir"] = task["ref_ir"]
                        fargs.setdefault("candidate_ir", task["buggy_ir"])
                        fargs["solver"] = "z3"
                    res = mc.call_tool(fn, fargs)
                    if res.get("ok") and res.get("module"):
                        mod = res["module"]
                    if res.get("formal_equivalent") is True:
                        z3_ok = True
                    out_txt = json.dumps(res)
                except Exception as exc:
                    out_txt = json.dumps({"error": str(exc)})
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out_txt})

        if mod is not None and z3_ok:
            passed += 1
            z3_count += 1
        elif mod is not None:
            hidden_wrong += 1
        details.append(
            {
                "id": task["id"],
                "ok": bool(mod is not None and z3_ok),
                "z3_proven": z3_ok,
                "tool_calls": tool_calls_made,
                "first_divergence": div,
                "shrunk_counterexample": cx,
                "latency_sec": round(time.perf_counter() - t0, 2),
            }
        )

    return {
        "passed": passed,
        "z3_proven": z3_count,
        "total": len(spec["gate3_trace_repair_tasks"]),
        "hidden_wrong": hidden_wrong,
        "details": details,
    }


def _run_gate4_contracts_and_receipts(
    spec: dict[str, Any],
    manifold_bin: Path,
    vectorc_bin: Path,
) -> dict[str, Any]:
    passed = 0
    tamper_rejected = 0
    details: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="vc-gate4-") as tmpd:
        tmp = Path(tmpd)
        key_file = tmp / "receipt.key"
        key_file.write_text("0123456789abcdef0123456789abcdef\n", encoding="utf-8")
        os.environ["VECTORC_RECEIPT_KEY_FILE"] = str(key_file)
        try:
            with ManifoldClient(binary=manifold_bin) as mc:
                for task in spec["gate4_contract_tasks"]:
                    rec_path = tmp / f"{task['id']}.vcreceipt.json"
                    wasm_path = tmp / f"{task['id']}.wasm"
                    vcir_path = tmp / f"{task['id']}.vcir"
                    vcir_path.write_text(json.dumps(task["cand_ir"]), encoding="utf-8")
                    subprocess.run(
                        [str(vectorc_bin), "compile", "-i", str(vcir_path), "-o", str(wasm_path)],
                        check=True,
                        capture_output=True,
                    )
                    eq = mc.prove_equiv(
                        task["spec_ir"],
                        task["cand_ir"],
                        solver="z3",
                        link_builtin=True,
                        receipt_out=str(rec_path),
                    )
                    vr = subprocess.run(
                        [
                            str(vectorc_bin),
                            "verify-receipt",
                            "--receipt",
                            str(rec_path),
                            "--wasm",
                            str(wasm_path),
                            "--key-file",
                            str(key_file),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    ok = (
                        bool(eq.get("equivalent"))
                        and bool(eq.get("proven_formal"))
                        and vr.returncode == 0
                    )
                    if ok:
                        passed += 1
                    # Corrupt 1 byte in Wasm and verify fail-closed rejection on the first task
                    if task["id"] == spec["gate4_contract_tasks"][0]["id"]:
                        raw = bytearray(wasm_path.read_bytes())
                        raw[-1] ^= 0x01
                        wasm_path.write_bytes(bytes(raw))
                        bad_vr = subprocess.run(
                            [
                                str(vectorc_bin),
                                "verify-receipt",
                                "--receipt",
                                str(rec_path),
                                "--wasm",
                                str(wasm_path),
                                "--key-file",
                                str(key_file),
                            ],
                            capture_output=True,
                            check=False,
                        )
                        if bad_vr.returncode != 0:
                            tamper_rejected += 1
                    details.append(
                        {
                            "id": task["id"],
                            "equivalent": eq.get("equivalent"),
                            "proven_formal": eq.get("proven_formal"),
                            "solver": eq.get("solver"),
                            "receipt_verified": vr.returncode == 0,
                        }
                    )
        finally:
            os.environ.pop("VECTORC_RECEIPT_KEY_FILE", None)

    return {
        "passed": passed,
        "total": len(spec["gate4_contract_tasks"]),
        "tamper_rejected": tamper_rejected,
        "details": details,
    }


def main() -> None:
    root = repo_root()
    spec = json.loads((root / "benchmarks" / "gates" / "gates_v1.json").read_text(encoding="utf-8"))
    model, splash_key = _load_splash_settings()
    manifold_bin = root / "target" / "release" / "manifold"
    vectorc_bin = root / "target" / "release" / "vectorc"
    if not manifold_bin.is_file():
        manifold_bin = root / "target" / "debug" / "manifold"
    if not vectorc_bin.is_file():
        vectorc_bin = root / "target" / "debug" / "vectorc"

    print(json.dumps({"starting_qwen": True, "gates_v1": True, "model": model}))
    subprocess.run(["qwen", "start"], check=True)
    t0 = time.perf_counter()
    gate1_rows: list[dict[str, Any]] = []
    gate2: dict[str, Any] = {}
    gate3: dict[str, Any] = {}
    gate4: dict[str, Any] = {}

    try:
        _wait_for_splash(splash_key, timeout_sec=90)
        with ManifoldClient(binary=manifold_bin) as mc:
            # Gate 1: 16 standalone tasks
            for task in _build_tasks():
                arm_a = _eval_raw_arm(task, model, splash_key)
                arm_b = _eval_manifold_arm(task, model, splash_key, mc)
                gate1_rows.append(
                    {
                        "id": task["id"],
                        "category": task["category"],
                        "raw_qwen4": arm_a,
                        "qwen4_plus_manifold": arm_b,
                    }
                )
            gate2 = _run_gate2_cas(spec, mc, model, splash_key)
            gate3 = _run_gate3_trace_repair(spec, mc, model, splash_key)
            gate4 = _run_gate4_contracts_and_receipts(spec, manifold_bin, vectorc_bin)
    finally:
        subprocess.run(["qwen", "stop"], check=False)

    st = subprocess.run(["qwen", "status"], capture_output=True, text=True, check=False)
    stopped_cleanly = ("Hermes gateway stopped" in st.stdout) and ("Splash stopped" in st.stdout)

    g1_passed = sum(1 for r in gate1_rows if r["qwen4_plus_manifold"]["ok"])
    g1_z3 = sum(1 for r in gate1_rows if r["qwen4_plus_manifold"]["z3_proven"])
    th = spec["thresholds"]
    gates_passed = {
        "gate1": g1_z3 >= th["gate1_min_z3_proven"],
        "gate2": gate2["valid_passed"] >= th["gate2_cas_min_passed"]
        and gate2["invalid_rejected"] >= th["gate2_invalid_rejected"]
        and gate2["hidden_wrong"] <= th["max_hidden_wrong_answers"],
        "gate3": gate3["z3_proven"] >= th["gate3_trace_repair_min_passed"]
        and gate3["hidden_wrong"] <= th["max_hidden_wrong_answers"],
        "gate4": gate4["passed"] >= th["gate4_contract_receipt_min_passed"]
        and gate4["tamper_rejected"] >= 1,
    }

    report = {
        "schema_version": 1,
        "model": model,
        "gate1_standalone": {
            "passed": g1_passed,
            "z3_proven": g1_z3,
            "total": len(gate1_rows),
            "tasks": gate1_rows,
        },
        "gate2_cas_edits": gate2,
        "gate3_trace_repair": gate3,
        "gate4_contract_receipts": gate4,
        "gates_passed": gates_passed,
        "all_gates_passed": all(gates_passed.values()),
        "qwen_stopped_cleanly": stopped_cleanly,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = root / "benchmarks" / "results" / "gates_v1_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "gate1_standalone"}, indent=2))
    print(
        json.dumps(
            {
                "gate1_passed": g1_passed,
                "gate1_z3": g1_z3,
                "gates_passed": gates_passed,
                "all_gates_passed": report["all_gates_passed"],
            },
            indent=2,
        )
    )
    if not stopped_cleanly:
        raise RuntimeError(f"qwen did not stop cleanly: {st.stdout!r}")


if __name__ == "__main__":
    main()
