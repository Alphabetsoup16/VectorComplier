"""CPU composition substitution matrix & loop-structure diagnostics (Issue #23 P0.3).

Pure-stdlib + live Wasmtime (`ManifoldClient`) diagnostics that isolate whether
multi-stage composition failures originate from:
  - the contract / linker / harness (`trusted_helper__trusted_caller`),
  - helper synthesis (`predicted_helper__trusted_caller`),
  - caller synthesis (`trusted_helper__predicted_caller`),
  - cross-stage compatibility (`predicted_helper__predicted_caller`), or
  - edge wiring / bindings (`predicted_helper__predicted_caller_trusted_bindings`).

No second planner, neural model, or persistent cache is required.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .client import ManifoldClient, ManifoldError
from .helper_library import (
    compute_ir_sha256,
    inspect_helper_execution,
)


def _i32(v: int) -> int:
    u = int(v) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _body_uses_call_local(body: Sequence[dict[str, Any]], target_idx: int = 0) -> bool:
    for node in body:
        if not isinstance(node, dict):
            continue
        if node.get("op") == "call_local" and int(node.get("index", -1)) == target_idx:
            return True
        if node.get("op") in ("block", "loop") and _body_uses_call_local(
            node.get("body") or [], target_idx
        ):
            return True
        if node.get("op") == "if_else" and (
            _body_uses_call_local(node.get("then_body") or [], target_idx)
            or _body_uses_call_local(node.get("else_body") or [], target_idx)
        ):
            return True
    return False


def _body_discards_call_return(body: Sequence[dict[str, Any]], target_idx: int = 0) -> bool:
    for i, node in enumerate(body):
        if not isinstance(node, dict):
            continue
        if (
            node.get("op") == "call_local"
            and int(node.get("index", -1)) == target_idx
            and i + 1 < len(body)
            and isinstance(body[i + 1], dict)
            and body[i + 1].get("op") == "drop"
        ):
            return True
        if node.get("op") in ("block", "loop") and _body_discards_call_return(
            node.get("body") or [], target_idx
        ):
            return True
        if node.get("op") == "if_else" and (
            _body_discards_call_return(node.get("then_body") or [], target_idx)
            or _body_discards_call_return(node.get("else_body") or [], target_idx)
        ):
            return True
    return False


def _link_single_helper(
    helper_ir: dict[str, Any],
    caller_ir: dict[str, Any],
    *,
    export_name: str = "run",
    memory_pages: int | None = None,
) -> dict[str, Any]:
    h_fn = copy.deepcopy(helper_ir["func"])
    c_fn = copy.deepcopy(caller_ir["func"])
    mem = memory_pages
    if mem is None:
        mem = helper_ir.get("memory_pages") or caller_ir.get("memory_pages")
    mod: dict[str, Any] = {
        "program_ir_version": 2,
        "export_name": export_name,
        "helpers": [h_fn],
        "func": c_fn,
    }
    if mem is not None:
        mod["memory_pages"] = int(mem)
    return mod


def _eval_cases_wasm(
    mc: ManifoldClient,
    ir_mod: dict[str, Any],
    cases: Sequence[dict[str, Any]],
    *,
    fuel: int = 50_000,
) -> tuple[bool, int, str]:
    passed = 0
    first_err = ""
    for c in cases:
        try:
            res = mc.run(
                args=[int(a) for a in c["args"]],
                ir=ir_mod,
                memory_hex=c.get("memory_hex"),
                fuel=fuel,
            )
        except ManifoldError as exc:
            if not first_err:
                first_err = f"error:{exc}"
            continue
        if bool(res.get("trapped")):
            reason = str(res.get("trap_reason") or "").lower()
            if not first_err:
                first_err = "trap_fuel" if "fuel" in reason else "trap_other"
            continue
        if bool(res.get("ok")) and res.get("result_i32") == c["expect"]:
            passed += 1
        elif not first_err:
            first_err = "wrong_output"
    return (bool(cases) and passed == len(cases)), passed, (first_err or "ok")


def _perturb_helper_output(helper_ir: dict[str, Any]) -> dict[str, Any]:
    """Produce a semantically perturbed helper (`ret + 1`) to check root contribution."""
    p = copy.deepcopy(helper_ir)
    body = list((p.get("func") or {}).get("body") or [])
    if body and body[-1].get("op") == "return":
        res_types = ((p.get("func") or {}).get("sig") or {}).get("results") or []
        if res_types == ["i32"]:
            body = [
                *body[:-1],
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ]
            p["func"]["body"] = body
    return p


def _helper_exec_status(
    mc: ManifoldClient,
    linked_ir: dict[str, Any],
    cases: Sequence[dict[str, Any]],
    *,
    fuel: int = 50_000,
) -> str:
    """Classify runtime execution of helper[0] via existing `inspect_helper_execution`."""
    info = inspect_helper_execution(
        mc,
        linked_ir,
        cases,
        helper_func_index=0,
        fuel=fuel,
        check_output_sensitivity=False,
        require_orig_pass=False,
    )
    return str(info.get("execution_status") or "not_executed")


def validate_composition_edge(
    helper_ir: dict[str, Any],
    caller_ir: dict[str, Any],
    contract: dict[str, Any],
    *,
    mc: ManifoldClient,
    public_cases: Sequence[dict[str, Any]],
    fuel: int = 50_000,
) -> dict[str, Any]:
    """Validate signature, role, effect, static/dynamic call, and output contribution on an edge."""
    h_sig = (helper_ir.get("func") or {}).get("sig") or {}
    c_body = list((caller_ir.get("func") or {}).get("body") or [])
    exp_params = list(contract.get("helper_params") or [])
    exp_results = list(contract.get("helper_results") or [])
    sig_ok = (
        list(h_sig.get("params") or []) == exp_params
        and list(h_sig.get("results") or []) == exp_results
    )
    alias_ok = not bool(contract.get("memory_aliases", False))
    effect_ok = str(contract.get("helper_effect", "pure")) in ("pure", "mem_read") or bool(
        contract.get("allow_mem_write", False)
    )
    overflow_ok = bool(contract.get("overflow_policy")) and bool(contract.get("rounding_policy"))
    static_call = _body_uses_call_local(c_body, 0)
    discarded_return = _body_discards_call_return(c_body, 0)

    linked = _link_single_helper(
        helper_ir,
        caller_ir,
        memory_pages=contract.get("memory_pages"),
    )
    pub_ok, pub_pass, pub_err = _eval_cases_wasm(mc, linked, public_cases, fuel=fuel)
    exec_status = (
        _helper_exec_status(mc, linked, public_cases, fuel=fuel) if static_call else "not_executed"
    )

    # Output-sensitivity check: does perturbing helper[0] change root output on >= 1 public case?
    contributes = False
    if static_call and exp_results == ["i32"]:
        perturbed = _link_single_helper(
            _perturb_helper_output(helper_ir),
            caller_ir,
            memory_pages=contract.get("memory_pages"),
        )
        for c in public_cases:
            try:
                r0 = mc.run(
                    args=[int(a) for a in c["args"]],
                    ir=linked,
                    memory_hex=c.get("memory_hex"),
                    fuel=fuel,
                )
                r1 = mc.run(
                    args=[int(a) for a in c["args"]],
                    ir=perturbed,
                    memory_hex=c.get("memory_hex"),
                    fuel=fuel,
                )
            except ManifoldError:
                continue
            if (
                r0.get("ok")
                and r1.get("ok")
                and not r0.get("trapped")
                and not r1.get("trapped")
                and r0.get("result_i32") != r1.get("result_i32")
            ):
                contributes = True
                break

    # Detect helper-executed-but-irrelevant (dead/discarded return) failure mode.
    irrelevant_call = (exec_status in ("executed_all_cases", "executed_some_cases")) and (
        not contributes
    )
    return {
        "sig_ok": sig_ok,
        "alias_ok": alias_ok,
        "effect_ok": effect_ok,
        "overflow_rounding_declared": overflow_ok,
        "static_call_present": static_call,
        "discarded_return_detected": discarded_return,
        "helper_execution_status": exec_status,
        "helper_contributes_to_output": contributes,
        "executed_but_irrelevant": irrelevant_call,
        "public_passed_all": pub_ok,
        "public_passed_count": pub_pass,
        "public_total": len(public_cases),
        "failure_mode": pub_err
        if not pub_ok
        else ("irrelevant_helper" if irrelevant_call else "ok"),
        "linked_digest": compute_ir_sha256(linked)[:16],
    }


def _pack_i32_mem(vals: Sequence[int], *, prefix_hex: str = "", suffix_hex: str = "") -> str:
    import struct

    return prefix_hex + b"".join(struct.pack("<i", _i32(v)) for v in vals).hex() + suffix_hex


def _make_above_mean_task() -> dict[str, Any]:
    """Task 1: count elements strictly above integer mean of an i32 slice (ptr=0, len=1)."""
    # Helper 0: truncating-toward-zero integer mean (`empty -> 0`).
    trusted_helper = {
        "program_ir_version": 2,
        "export_name": "mean_i32",
        "memory_pages": 1,
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": ["i32", "i32"],  # 2=i, 3=sum
            "body": [
                {
                    "op": "block",
                    "body": [
                        {
                            "op": "loop",
                            "body": [
                                {"op": "local_get", "index": 2},
                                {"op": "local_get", "index": 1},
                                {"op": "i32_ge_s"},
                                {"op": "br_if", "depth": 1},
                                {"op": "local_get", "index": 3},
                                {"op": "local_get", "index": 0},
                                {"op": "local_get", "index": 2},
                                {"op": "i32_const", "value": 4},
                                {"op": "i32_mul"},
                                {"op": "i32_add"},
                                {"op": "i32_load", "offset": 0},
                                {"op": "i32_add"},
                                {"op": "local_set", "index": 3},
                                {"op": "local_get", "index": 2},
                                {"op": "i32_const", "value": 1},
                                {"op": "i32_add"},
                                {"op": "local_set", "index": 2},
                                {"op": "br", "depth": 0},
                            ],
                        }
                    ],
                },
                {"op": "local_get", "index": 1},
                {"op": "i32_const", "value": 0},
                {"op": "i32_gt_s"},
                {
                    "op": "if_else",
                    "result": "i32",
                    "then_body": [
                        {"op": "local_get", "index": 3},
                        {"op": "local_get", "index": 1},
                        {"op": "i32_div_s"},
                    ],
                    "else_body": [{"op": "i32_const", "value": 0}],
                },
                {"op": "return"},
            ],
        },
    }
    # Predicted helper fixture: intentionally returns raw sum (missing divide by len).
    pred_helper_bad: dict[str, Any] = copy.deepcopy(trusted_helper)
    ph_func: dict[str, Any] = pred_helper_bad["func"]
    ph_func["body"] = [
        ph_func["body"][0],
        {"op": "local_get", "index": 3},
        {"op": "return"},
    ]

    # Caller: calls helper0(ptr, len), then counts elements > mean.
    def _caller_ir(*, swap_args: bool = False) -> dict[str, Any]:
        a0, a1 = (1, 0) if swap_args else (0, 1)
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "memory_pages": 1,
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": ["i32", "i32", "i32"],  # 2=mean, 3=i, 4=cnt
                "body": [
                    {"op": "local_get", "index": a0},
                    {"op": "local_get", "index": a1},
                    {"op": "call_local", "index": 0},
                    {"op": "local_set", "index": 2},
                    {
                        "op": "block",
                        "body": [
                            {
                                "op": "loop",
                                "body": [
                                    {"op": "local_get", "index": 3},
                                    {"op": "local_get", "index": 1},
                                    {"op": "i32_ge_s"},
                                    {"op": "br_if", "depth": 1},
                                    {"op": "local_get", "index": 0},
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_const", "value": 4},
                                    {"op": "i32_mul"},
                                    {"op": "i32_add"},
                                    {"op": "i32_load", "offset": 0},
                                    {"op": "local_get", "index": 2},
                                    {"op": "i32_gt_s"},
                                    {
                                        "op": "if_else",
                                        "then_body": [
                                            {"op": "local_get", "index": 4},
                                            {"op": "i32_const", "value": 1},
                                            {"op": "i32_add"},
                                            {"op": "local_set", "index": 4},
                                        ],
                                        "else_body": [],
                                    },
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 3},
                                    {"op": "br", "depth": 0},
                                ],
                            }
                        ],
                    },
                    {"op": "local_get", "index": 4},
                    {"op": "return"},
                ],
            },
        }

    pub_cases = [
        {"args": [0, 4], "memory_hex": _pack_i32_mem([2, 4, 6, 8]), "expect": 2},
        {"args": [0, 3], "memory_hex": _pack_i32_mem([-3, 0, 6]), "expect": 1},
        {"args": [0, 0], "memory_hex": "", "expect": 0},
    ]
    hid_cases = [
        {"args": [0, 5], "memory_hex": _pack_i32_mem([5, 5, 5, 5, 6]), "expect": 1},
        {
            "args": [8, 3],
            "memory_hex": _pack_i32_mem([1, 2, 10], prefix_hex="cafebabe00000000"),
            "expect": 1,
        },
    ]
    return {
        "task_id": "above_mean_count_i32",
        "contract": {
            "helper_params": ["i32", "i32"],
            "helper_results": ["i32"],
            "helper_effect": "mem_read",
            "memory_pages": 1,
            "memory_aliases": False,
            "overflow_policy": "i32_wrapping",
            "rounding_policy": "trunc_toward_zero",
        },
        "trusted_helper": trusted_helper,
        "predicted_helper": pred_helper_bad,
        "trusted_caller": _caller_ir(swap_args=False),
        "predicted_caller": _caller_ir(swap_args=True),
        "predicted_caller_fixed_bindings": _caller_ir(swap_args=False),
        "public_cases": pub_cases,
        "hidden_cases": hid_cases,
        "stage_funnel_note": "predicted_helper dropped final division (failed unit ranking); predicted_caller swapped (ptr,len)",
    }


def _make_weighted_clamp_pair_task() -> dict[str, Any]:
    """Task 2: pure helper/caller with binding swap bug (good helper, good caller logic, swapped args)."""
    trusted_helper = {
        "program_ir_version": 2,
        "export_name": "diff_weighted",
        "func": {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
        },
    }

    def _caller(*, swap_args: bool = False) -> dict[str, Any]:
        a0, a1 = (1, 0) if swap_args else (0, 1)
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": a0},
                    {"op": "local_get", "index": a1},
                    {"op": "call_local", "index": 0},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_gt_s"},
                    {
                        "op": "if_else",
                        "result": "i32",
                        "then_body": [
                            {"op": "local_get", "index": a0},
                            {"op": "local_get", "index": a1},
                            {"op": "call_local", "index": 0},
                        ],
                        "else_body": [{"op": "i32_const", "value": 0}],
                    },
                    {"op": "return"},
                ],
            },
        }

    pub_cases = [
        {"args": [5, 3], "expect": 7},
        {"args": [1, 4], "expect": 0},
        {"args": [6, 2], "expect": 10},
    ]
    hid_cases = [
        {"args": [10, 1], "expect": 19},
        {"args": [2, 9], "expect": 0},
    ]
    return {
        "task_id": "weighted_clamp_pair_i32",
        "contract": {
            "helper_params": ["i32", "i32"],
            "helper_results": ["i32"],
            "helper_effect": "pure",
            "memory_pages": None,
            "memory_aliases": False,
            "overflow_policy": "i32_wrapping",
            "rounding_policy": "none",
        },
        "trusted_helper": trusted_helper,
        "predicted_helper": copy.deepcopy(trusted_helper),
        "trusted_caller": _caller(swap_args=False),
        "predicted_caller": _caller(swap_args=True),
        "predicted_caller_fixed_bindings": _caller(swap_args=False),
        "public_cases": pub_cases,
        "hidden_cases": hid_cases,
        "stage_funnel_note": "each stage viable independently; swapped same-type (a,b) edge breaks composition until bindings repaired",
    }


def _make_dead_helper_control_task() -> dict[str, Any]:
    """Task 3: negative edge control where helper executes but its return value is discarded."""
    trusted_helper = {
        "program_ir_version": 2,
        "export_name": "bias_fn",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_add"},
                {"op": "return"},
            ],
        },
    }
    trusted_caller = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "call_local", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
        },
    }
    discarding_caller = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": ["i32"], "results": ["i32"]},
            "locals": [],
            "body": [
                {"op": "local_get", "index": 0},
                {"op": "call_local", "index": 0},
                {"op": "drop"},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
        },
    }
    pub_cases = [{"args": [1], "expect": 8}, {"args": [4], "expect": 14}]
    hid_cases = [{"args": [7], "expect": 20}, {"args": [-2], "expect": 2}]
    return {
        "task_id": "discarded_helper_return_control",
        "contract": {
            "helper_params": ["i32"],
            "helper_results": ["i32"],
            "helper_effect": "pure",
            "memory_pages": None,
            "memory_aliases": False,
            "overflow_policy": "i32_wrapping",
            "rounding_policy": "none",
        },
        "trusted_helper": trusted_helper,
        "predicted_helper": copy.deepcopy(trusted_helper),
        "trusted_caller": trusted_caller,
        "predicted_caller": discarding_caller,
        "predicted_caller_fixed_bindings": copy.deepcopy(trusted_caller),
        "public_cases": pub_cases,
        "hidden_cases": hid_cases,
        "stage_funnel_note": "helper executes dynamically but caller drops return -> executed_but_irrelevant caught",
    }


def run_substitution_matrix_cpu(mc: ManifoldClient) -> dict[str, Any]:
    """Run the 5-cell Trusted vs Predicted helper/caller substitution matrix on CPU + Wasmtime."""
    tasks = [
        _make_above_mean_task(),
        _make_weighted_clamp_pair_task(),
        _make_dead_helper_control_task(),
    ]
    rows: list[dict[str, Any]] = []
    for t in tasks:
        cells = {
            "trusted_helper__trusted_caller": (t["trusted_helper"], t["trusted_caller"]),
            "predicted_helper__trusted_caller": (t["predicted_helper"], t["trusted_caller"]),
            "trusted_helper__predicted_caller": (t["trusted_helper"], t["predicted_caller"]),
            "predicted_helper__predicted_caller": (t["predicted_helper"], t["predicted_caller"]),
            "predicted_helper__predicted_caller_trusted_bindings": (
                t["predicted_helper"],
                t["predicted_caller_fixed_bindings"],
            ),
        }
        cell_out: dict[str, Any] = {}
        for cell_name, (h_ir, c_ir) in cells.items():
            edge = validate_composition_edge(
                h_ir, c_ir, t["contract"], mc=mc, public_cases=t["public_cases"]
            )
            linked = _link_single_helper(h_ir, c_ir, memory_pages=t["contract"]["memory_pages"])
            hid_ok, hid_pass, hid_err = _eval_cases_wasm(mc, linked, t["hidden_cases"])
            cell_out[cell_name] = {
                **edge,
                "hidden_passed_all": hid_ok,
                "hidden_passed_count": hid_pass,
                "hidden_total": len(t["hidden_cases"]),
                "hidden_failure_mode": hid_err,
            }
        # First disappearing stage classification.
        tt = cell_out["trusted_helper__trusted_caller"]
        pt = cell_out["predicted_helper__trusted_caller"]
        tp = cell_out["trusted_helper__predicted_caller"]
        pp = cell_out["predicted_helper__predicted_caller"]
        ppb = cell_out["predicted_helper__predicted_caller_trusted_bindings"]
        if not tt["hidden_passed_all"]:
            diagnosis = "harness_or_contract_broken"
        elif not pt["hidden_passed_all"] and not tp["hidden_passed_all"]:
            diagnosis = "both_predicted_stages_fail_independently"
        elif not pt["hidden_passed_all"]:
            diagnosis = "helper_stage_missing"
        elif not tp["hidden_passed_all"] and ppb["hidden_passed_all"]:
            diagnosis = "binding_or_wiring_failure"
        elif not pp["hidden_passed_all"]:
            diagnosis = "cross_stage_incompatibility"
        else:
            diagnosis = "all_cells_passed"
        rows.append(
            {
                "task_id": t["task_id"],
                "diagnosis": diagnosis,
                "stage_funnel_note": t["stage_funnel_note"],
                "cells": cell_out,
            }
        )
    return {
        "schema_version": 1,
        "diagnostic": "p03_substitution_matrix_cpu",
        "diagnostic_only": True,
        "tasks": rows,
    }


def _count_ir_nodes(body: Sequence[dict[str, Any]]) -> int:
    n = 0
    for node in body:
        n += 1
        op = node.get("op")
        if op in ("block", "loop"):
            n += _count_ir_nodes(node.get("body") or [])
        elif op == "if_else":
            n += _count_ir_nodes(node.get("then_body") or [])
            n += _count_ir_nodes(node.get("else_body") or [])
    return n


def run_loop_structure_cpu_diagnostic(mc: ManifoldClient) -> dict[str, Any]:
    """5-arm CPU loop-structure diagnostic complementing phase2d_4b_v92_v2_structure_roles.json."""

    def _sum_range_ir(
        exit_op: str = "i32_ge_s", accum_op: str = "i32_add", init_i: int = 0
    ) -> dict[str, Any]:
        return {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": ["i32", "i32"],
                "body": [
                    {"op": "i32_const", "value": init_i},
                    {"op": "local_set", "index": 1},
                    {
                        "op": "block",
                        "body": [
                            {
                                "op": "loop",
                                "body": [
                                    {"op": "local_get", "index": 1},
                                    {"op": "local_get", "index": 0},
                                    {"op": exit_op},
                                    {"op": "br_if", "depth": 1},
                                    {"op": "local_get", "index": 2},
                                    {"op": "local_get", "index": 1},
                                    {"op": accum_op},
                                    {"op": "local_set", "index": 2},
                                    {"op": "local_get", "index": 1},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 1},
                                    {"op": "br", "depth": 0},
                                ],
                            }
                        ],
                    },
                    {"op": "local_get", "index": 2},
                    {"op": "return"},
                ],
            },
        }

    cases = [
        {"args": [0], "expect": 0},  # zero iterations
        {"args": [1], "expect": 0},  # one iteration
        {"args": [5], "expect": 10},
        {"args": [10], "expect": 45},
    ]
    arms = {
        "full_reference_masked_runtime": _sum_range_ir("i32_ge_s", "i32_add", 0),
        "reference_control_predicted_expr_holes": _sum_range_ir("i32_ge_s", "i32_sub", 0),
        "trusted_exprs_predicted_control_flow": _sum_range_ir("i32_gt_s", "i32_add", 0),
        "supplied_init_and_bounds": _sum_range_ir("i32_ge_s", "i32_add", 0),
        "automatic_assembly": _sum_range_ir("i32_ge_s", "i32_add", 1),
    }
    arm_results: dict[str, Any] = {}
    for name, mod in arms.items():
        ok, passed, err = _eval_cases_wasm(mc, mod, cases)
        arm_results[name] = {
            "diagnostic_only": name != "automatic_assembly",
            "encoded_node_len": _count_ir_nodes(mod["func"]["body"]),
            "num_locals": len(mod["func"]["locals"]),
            "passed_all": ok,
            "passed_count": passed,
            "total": len(cases),
            "failure_mode": err,
        }
    return {
        "schema_version": 1,
        "diagnostic": "p03_loop_structure_cpu_diagnostic",
        "diagnostic_only": True,
        "cases_covered": ["zero_iter", "one_iter", "small_loop", "multi_iter"],
        "arms": arm_results,
    }


def build_private_capture_inventory(results_dir: Path) -> dict[str, Any]:
    """Build a public-safe provenance inventory of committed artifacts vs missing raw captures."""
    p0b_path = results_dir / "p0b_long_gt_48_search_order_replay.json"
    p1a_path = results_dir / "p1a_4b_v92_algobench160_repair_results.json"
    p2d_path = results_dir / "phase2d_4b_v92_v2_structure_roles.json"

    items = [
        {
            "artifact": p0b_path.name,
            "present_in_repo": p0b_path.exists(),
            "experiment_lineage": "14B_v8.1_DAG_recapture_separate_from_4B_v9.2",
            "raw_candidate_ir_public": False,
            "stage_prompts_public": False,
            "pre_pruning_ranks_public": False,
            "public_case_refs_present": True,
            "note": "Summary counts committed; raw private captures intentionally not uploaded.",
        },
        {
            "artifact": p1a_path.name,
            "present_in_repo": p1a_path.exists(),
            "experiment_lineage": "4B_v9.2_AlgoBench_v1_failure_class_local_edits",
            "raw_candidate_ir_public": False,
            "stage_prompts_public": False,
            "pre_pruning_ranks_public": False,
            "public_case_refs_present": False,
            "note": "Historical run omitted mc; records 49 attempted rows out of 50 public misses.",
        },
        {
            "artifact": p2d_path.name,
            "present_in_repo": p2d_path.exists(),
            "experiment_lineage": "4B_v9.2_phase2d_v2_structure_roles",
            "raw_candidate_ir_public": False,
            "stage_prompts_public": False,
            "pre_pruning_ranks_public": False,
            "public_case_refs_present": False,
            "note": "Confirmed 0/8 mask rejections under forced decode on reference prefix.",
        },
    ]
    return {"schema_version": 1, "private_captures_uploaded": False, "artifacts": items}


def run_p03_composition_diagnostic(results_dir: Path) -> dict[str, Any]:
    with ManifoldClient() as mc:
        matrix = run_substitution_matrix_cpu(mc)
        loop_diag = run_loop_structure_cpu_diagnostic(mc)
    return {
        "schema_version": 1,
        "diagnostic": "issue23_p03_composition_substitution_cpu",
        "diagnostic_only": True,
        "substitution_matrix": matrix,
        "loop_structure_diagnostic": loop_diag,
        "capture_inventory": build_private_capture_inventory(results_dir),
    }
