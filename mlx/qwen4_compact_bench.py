#!/usr/bin/env python3
"""Live local Qwen4 A/B Benchmark: Verbose IR JSON Schema vs Compact `manifold_mask` Token Stream.

Manages Splash + Hermes strictly inside try/finally so `qwen stop` ALWAYS runs.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from typing import Any

from qwen4_manifold_bench import (
    _flat_vcir_response_schema,
    _load_splash_settings,
    _memory_loop_response_schema,
    _wait_for_splash,
)
from vectorcompiler import ManifoldClient


def _call_splash_json(
    model: str,
    splash_key: str,
    system_prompt: str,
    user_prompt: str,
    response_format: dict[str, Any],
) -> tuple[dict[str, Any], float, int]:
    body = {
        "model": model,
        "temperature": 0,
        "reasoning_effort": "medium",
        "max_tokens": 2048,
        "response_format": response_format,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        "http://127.0.0.1:18100/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {splash_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    obj = json.loads(choice["message"]["content"])
    comp_toks = int(data.get("usage", {}).get("completion_tokens", 0))
    return obj, dt, comp_toks


def _tasks(mc: ManifoldClient) -> list[dict[str, Any]]:
    # Note: TypedStackMaskState provides compact i32_const_{0,1,4,-1}, local_get/set, loop_void, br_if_0, i32_load_0, i64_*, call_import_0!
    imp_popcnt = [{"module": "std.bits", "name": "popcnt", "params": 1, "result": "i32"}]
    return [
        {
            "id": "ab_01_i32_bitwise",
            "verbose_schema": _flat_vcir_response_schema(False, "i32"),
            "verbose_prompt": (
                "Write a Program IR v2 function `run(p0: i32, p1: i32) -> i32` computing `(p0 ^ p1) + (p0 & p1)` "
                "(or equivalent bitwise OR) using `local_get`, `i32_xor`, `i32_and`, `i32_add`, or `i32_or`, and `return`."
            ),
            "compact_cfg": {"mode": "i32_core", "num_params": 2, "max_body_tokens": 12},
            "compact_prompt": (
                "Emit the stack-machine token sequence `tokens` for `run(p0: i32, p1: i32) -> i32` "
                "computing `(p0 ^ p1) + (p0 & p1)` (hint: equivalent to bitwise OR `p0 | p1`), ending with `return`. "
                'Example RPN add is ["local_get_0", "local_get_1", "i32_add", "return"].'
            ),
            "run_cases": [([3, 5], 7), ([12, 10], 14), ([-1, 0], -1)],
            "typed_cases": [],
            "link_builtin": False,
            "prove_z3": True,
            "memory_hex": None,
            "spec_ir": {
                "program_ir_version": 2,
                "export_name": "run",
                "func": {
                    "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                    "locals": [],
                    "body": [
                        {"op": "local_get", "index": 0},
                        {"op": "local_get", "index": 1},
                        {"op": "i32_or"},
                        {"op": "return"},
                    ],
                },
            },
        },
        {
            "id": "ab_02_imported_popcnt",
            "verbose_schema": _flat_vcir_response_schema(True, "i32"),
            "verbose_prompt": (
                "Write a Program IR v2 function `run(p0: i32, p1: i32) -> i32` importing `std.bits` `popcnt` "
                "at import index 0 computing Hamming distance `popcnt(p0 ^ p1)` and ending with `return`."
            ),
            "compact_cfg": {
                "mode": "i32_core",
                "num_params": 2,
                "max_body_tokens": 10,
                "imports": imp_popcnt,
            },
            "compact_prompt": (
                "Emit the stack-machine token sequence `tokens` for Hamming distance `std.bits::popcnt(p0 ^ p1)` "
                "over params `p0` (`local_get_0`), `p1` (`local_get_1`), using `i32_xor`, `call_import:std.bits::popcnt`, "
                "and trailing `return`."
            ),
            "run_cases": [([0b1010, 0b0011], 2), ([255, 0], 8)],
            "typed_cases": [],
            "link_builtin": True,
            "prove_z3": True,
            "memory_hex": None,
            "spec_ir": {
                "program_ir_version": 2,
                "export_name": "run",
                "imports": [
                    {
                        "module": "std.bits",
                        "name": "popcnt",
                        "sig": {"params": ["i32"], "results": ["i32"]},
                    }
                ],
                "func": {
                    "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                    "locals": [],
                    "body": [
                        {"op": "local_get", "index": 0},
                        {"op": "local_get", "index": 1},
                        {"op": "i32_xor"},
                        {"op": "call_import", "index": 0},
                        {"op": "return"},
                    ],
                },
            },
        },
        {
            "id": "ab_03_i64_wrap_mul",
            "verbose_schema": _flat_vcir_response_schema(False, "i64"),
            "verbose_prompt": (
                "Write a Program IR v2 function `run(p0: i64, p1: i64) -> i64` computing `(p0 + p1) * p1` "
                "with `local_get`, `i64_add`, `i64_mul`, and trailing `return`."
            ),
            "compact_cfg": {
                "mode": "typed_wasm",
                "param_types": ["i64", "i64"],
                "result_type": "i64",
                "max_body_tokens": 10,
                "max_control_depth": 0,
            },
            "compact_prompt": (
                "Emit the stack-machine token sequence `tokens` for `run(p0: i64, p1: i64) -> i64` computing "
                "`(p0 + p1) * p1`: `local_get_0`, `local_get_1`, `i64_add`, `local_get_1`, `i64_mul`, `return`."
            ),
            "run_cases": [],
            "typed_cases": [
                (
                    [{"type": "i64", "value": 1_000_000_000_000}, {"type": "i64", "value": 3}],
                    3_000_000_000_009,
                )
            ],
            "link_builtin": False,
            "prove_z3": True,
            "memory_hex": None,
            "spec_ir": {
                "program_ir_version": 2,
                "export_name": "run",
                "func": {
                    "sig": {"params": ["i64", "i64"], "results": ["i64"]},
                    "locals": [],
                    "body": [
                        {"op": "local_get", "index": 0},
                        {"op": "local_get", "index": 1},
                        {"op": "i64_add"},
                        {"op": "local_get", "index": 1},
                        {"op": "i64_mul"},
                        {"op": "return"},
                    ],
                },
            },
        },
        {
            "id": "ab_04_memory_loop",
            "verbose_schema": _memory_loop_response_schema(),
            "verbose_prompt": (
                "Write a Program IR v2 function `run(n: i32) -> i32` (`n >= 1`) with `memory_pages: 1`, "
                'locals `["i32", "i32"]` (local 0 is param `n`, local 1 is loop idx `i=0`, local 2 is sum `acc=0`), '
                "summing `n` 32-bit integers from byte address `i * 4` inside a single `loop` with `br_if` depth 0, "
                "then returning `local_get 2`."
            ),
            "compact_cfg": {
                "mode": "typed_wasm",
                "num_params": 1,
                "num_locals": 2,
                "allow_memory": True,
                "max_body_tokens": 28,
                "max_control_depth": 1,
            },
            "compact_prompt": (
                "Emit `tokens` for Wasm memory accumulator `run(n: i32) -> i32` (`memory_pages=1`, locals `l1=idx, l2=acc`): "
                "initialize `local_set_1 = 0`, `local_set_2 = 0`, then `loop_void` updating `l2 += i32_load_0(l1 * 4)`, "
                "`l1 += 1`, `br_if_0` while `l1 < l0`, `end`, `local_get_2`, `return`. Available tokens include "
                "`i32_const_0`, `i32_const_1`, `i32_const_4`, `local_get_0/1/2`, `local_set_1/2`, `i32_mul`, `i32_add`, "
                "`i32_load_0`, `i32_lt_s`, `loop_void`, `br_if_0`, `end`, `return`."
            ),
            "run_cases": [([4], 65), ([2], 30)],
            "typed_cases": [],
            "link_builtin": False,
            "prove_z3": False,
            "memory_hex": "0a000000140000001e00000005000000",
            "spec_ir": None,
        },
    ]


def _verify_ir(mc: ManifoldClient, t: dict[str, Any], ir_obj: dict[str, Any]) -> dict[str, Any]:
    run_ok = True
    for args, expect in t["run_cases"]:
        res = mc.run(args, ir=ir_obj, link_builtin=t["link_builtin"], memory_hex=t["memory_hex"])
        if int(res["result_i32"]) != int(expect):
            run_ok = False
    for targs, expect in t["typed_cases"]:
        res = mc.run(typed_args=targs, ir=ir_obj, link_builtin=t["link_builtin"])
        if int(res["result_scalar"]["value"]) != int(expect):
            run_ok = False

    # Now runs `superopt` AND `decompile` on ALL 4 tasks including looping memory (Phase B!)
    sup = mc.superopt(ir=ir_obj, prove=t["prove_z3"], solver="auto", link_builtin=t["link_builtin"])
    dec = mc.decompile(sup["module"], lang="rust", optimize=False)

    eq_ok = run_ok
    if t["spec_ir"] is not None and t["prove_z3"]:
        eq = mc.prove_equiv(
            t["spec_ir"], sup["module"], solver="auto", link_builtin=t["link_builtin"]
        )
        eq_ok = bool(eq.get("equivalent"))
    return {
        "run_ok": run_ok,
        "superopt_ok": bool(sup.get("ok")),
        "orig_instrs": sup.get("orig_instrs"),
        "opt_instrs": sup.get("opt_instrs"),
        "decompile_ok": bool(dec.get("ok")),
        "formal_or_runtime_equiv": eq_ok,
    }


def run_ab_benchmark() -> dict[str, Any]:
    model, splash_key = _load_splash_settings()
    subprocess.run(["qwen", "start"], check=True)
    arms: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    try:
        _wait_for_splash(splash_key, timeout_sec=90)
        with ManifoldClient() as mc:
            for t in _tasks(mc):
                row: dict[str, Any] = {"id": t["id"]}

                # Arm A: Verbose Program IR v2 JSON
                try:
                    v_ir, v_dt, v_toks = _call_splash_json(
                        model,
                        splash_key,
                        "Output ONLY valid Program IR v2 JSON matching the requested schema.",
                        t["verbose_prompt"],
                        t["verbose_schema"],
                    )
                    v_ver = _verify_ir(mc, t, v_ir)
                    row["verbose"] = {
                        "ok": True,
                        "completion_tokens": v_toks,
                        "latency_sec": round(v_dt, 2),
                        **v_ver,
                    }
                except Exception as exc:
                    row["verbose"] = {"ok": False, "error": str(exc)}

                # Arm B: Compact `manifold_mask` Token Stream
                try:
                    c_schema = mc.compact_token_schema(**t["compact_cfg"])
                    c_obj, c_dt, c_toks = _call_splash_json(
                        model,
                        splash_key,
                        "Output ONLY compact stack-machine IR token names matching the JSON schema `tokens` array.",
                        t["compact_prompt"],
                        c_schema,
                    )
                    c_ir = mc.decode_compact_tokens(c_obj["tokens"], **t["compact_cfg"])
                    c_ver = _verify_ir(mc, t, c_ir)
                    row["compact"] = {
                        "ok": True,
                        "ir_token_count": len(c_obj["tokens"]),
                        "completion_tokens": c_toks,
                        "latency_sec": round(c_dt, 2),
                        **c_ver,
                    }
                except Exception as exc:
                    row["compact"] = {"ok": False, "error": str(exc)}

                if row["verbose"].get("ok") and row["compact"].get("ok"):
                    vt = max(1, row["verbose"]["completion_tokens"])
                    ct = max(1, row["compact"]["completion_tokens"])
                    row["token_reduction_ratio"] = round(vt / ct, 2)
                arms.append(row)
    finally:
        subprocess.run(["qwen", "stop"], check=False)

    st = subprocess.run(["qwen", "status"], capture_output=True, text=True, check=False)
    stopped_cleanly = ("Hermes gateway stopped" in st.stdout) and ("Splash stopped" in st.stdout)
    out = {
        "model": model,
        "tasks": arms,
        "qwen_stopped_cleanly": stopped_cleanly,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    if not stopped_cleanly:
        raise RuntimeError(f"qwen stop failed: {st.stdout!r}")
    return out


def main() -> None:
    print(json.dumps(run_ab_benchmark(), indent=2))


if __name__ == "__main__":
    main()
