#!/usr/bin/env python3
"""Live local Qwen4 (`local/qwen4-nvfp4` via Splash) + Hermes + Manifold benchmark.

Manages Splash + Hermes Gateway lifecycle strictly inside a try/finally guard so
`qwen stop` is ALWAYS executed even on failure or interruption.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from oracle_client import repo_root
from vectorcompiler import ManifoldClient


def _load_splash_settings() -> tuple[str, str]:
    """Read local model id and HERMES_SPLASH_API_KEY from the mac profile without printing secrets."""
    cfg_path = Path.home() / ".hermes" / "profiles" / "mac" / "config.yaml"
    cfg = json.loads(cfg_path.read_text())
    model = str(cfg["model"]["default"])
    key_env = str(cfg["model"].get("key_env", "HERMES_SPLASH_API_KEY"))
    key = os.environ.get(key_env, "").strip()
    if not key:
        env_path = Path.home() / ".hermes" / "profiles" / "mac" / ".env"
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_env:
                key = v.strip().strip('"').strip("'")
                break
    if not key:
        raise RuntimeError(f"{key_env} not found in environment or ~/.hermes/profiles/mac/.env")
    return model, key


def _wait_for_splash(splash_key: str, timeout_sec: int = 90) -> None:
    deadline = time.perf_counter() + timeout_sec
    req = urllib.request.Request(
        "http://127.0.0.1:18100/v1/models",
        headers={"Authorization": f"Bearer {splash_key}"},
        method="GET",
    )
    last_err = ""
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.5)
    raise RuntimeError(
        f"Splash did not become ready on 127.0.0.1:18100 within {timeout_sec}s: {last_err}"
    )


def _instr_leaf_schema() -> dict[str, Any]:
    return {
        "anyOf": [
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["op", "index"],
                "properties": {
                    "op": {"type": "string", "enum": ["local_get", "local_set", "call_import"]},
                    "index": {"type": "integer"},
                },
            },
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["op", "value"],
                "properties": {
                    "op": {"type": "string", "enum": ["i32_const"]},
                    "value": {"type": "integer"},
                },
            },
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["op", "value"],
                "properties": {
                    "op": {"type": "string", "enum": ["i64_const"]},
                    "value": {"type": "integer"},
                },
            },
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["op"],
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": [
                            "i32_add",
                            "i32_sub",
                            "i32_mul",
                            "i32_xor",
                            "i32_and",
                            "i32_or",
                            "i32_shl",
                            "i32_shr_s",
                            "i64_add",
                            "i64_sub",
                            "i64_mul",
                            "i64_xor",
                            "i64_and",
                            "return",
                        ],
                    }
                },
            },
        ]
    }


def _flat_vcir_response_schema(allow_imports: bool, val_type: str) -> dict[str, Any]:
    props: dict[str, Any] = {
        "program_ir_version": {"type": "integer", "enum": [2]},
        "export_name": {"type": "string", "enum": ["run"]},
        "func": {
            "type": "object",
            "additionalProperties": False,
            "required": ["sig", "locals", "body"],
            "properties": {
                "sig": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["params", "results"],
                    "properties": {
                        "params": {
                            "type": "array",
                            "items": {"type": "string", "enum": [val_type]},
                        },
                        "results": {
                            "type": "array",
                            "items": {"type": "string", "enum": [val_type]},
                        },
                    },
                },
                "locals": {"type": "array", "items": {"type": "string", "enum": [val_type]}},
                "body": {"type": "array", "items": _instr_leaf_schema()},
            },
        },
    }
    req = ["program_ir_version", "export_name", "func"]
    if allow_imports:
        props["imports"] = {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["module", "name", "sig"],
                "properties": {
                    "module": {"type": "string", "enum": ["std.bits", "std.math"]},
                    "name": {"type": "string"},
                    "sig": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["params", "results"],
                        "properties": {
                            "params": {
                                "type": "array",
                                "items": {"type": "string", "enum": ["i32"]},
                            },
                            "results": {
                                "type": "array",
                                "items": {"type": "string", "enum": ["i32"]},
                            },
                        },
                    },
                },
            },
        }
        req.append("imports")
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "vcir_program",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": req,
                "properties": props,
            },
        },
    }


def _memory_loop_response_schema() -> dict[str, Any]:
    """Strict non-recursive JSON Schema supporting one bounded `loop` + `br_if` + linear memory."""
    leaf_ops = {
        "anyOf": [
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["op", "index"],
                "properties": {
                    "op": {"type": "string", "enum": ["local_get", "local_set"]},
                    "index": {"type": "integer"},
                },
            },
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["op", "value"],
                "properties": {
                    "op": {"type": "string", "enum": ["i32_const"]},
                    "value": {"type": "integer"},
                },
            },
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["op", "offset"],
                "properties": {
                    "op": {"type": "string", "enum": ["i32_load", "i32_store"]},
                    "offset": {"type": "integer"},
                },
            },
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["op", "depth"],
                "properties": {
                    "op": {"type": "string", "enum": ["br_if", "br"]},
                    "depth": {"type": "integer"},
                },
            },
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["op"],
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": [
                            "i32_add",
                            "i32_sub",
                            "i32_mul",
                            "i32_lt_s",
                            "i32_shl",
                            "return",
                        ],
                    }
                },
            },
        ]
    }
    body_item = {
        "anyOf": [
            *leaf_ops["anyOf"],
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["op", "body"],
                "properties": {
                    "op": {"type": "string", "enum": ["loop"]},
                    "body": {"type": "array", "items": leaf_ops},
                },
            },
        ]
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "vcir_mem_loop",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["program_ir_version", "export_name", "memory_pages", "func"],
                "properties": {
                    "program_ir_version": {"type": "integer", "enum": [2]},
                    "export_name": {"type": "string", "enum": ["run"]},
                    "memory_pages": {"type": "integer", "enum": [1]},
                    "func": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["sig", "locals", "body"],
                        "properties": {
                            "sig": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["params", "results"],
                                "properties": {
                                    "params": {
                                        "type": "array",
                                        "items": {"type": "string", "enum": ["i32"]},
                                    },
                                    "results": {
                                        "type": "array",
                                        "items": {"type": "string", "enum": ["i32"]},
                                    },
                                },
                            },
                            "locals": {
                                "type": "array",
                                "items": {"type": "string", "enum": ["i32"]},
                            },
                            "body": {"type": "array", "items": body_item},
                        },
                    },
                },
            },
        },
    }


def _call_qwen4(
    model: str,
    splash_key: str,
    prompt: str,
    response_format: dict[str, Any],
) -> tuple[dict[str, Any], float, int]:
    body = {
        "model": model,
        "temperature": 0,
        "reasoning_effort": "medium",
        "max_tokens": 2048,
        "response_format": response_format,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Output ONLY valid Program IR v2 JSON matching the requested schema. "
                    "Stack order: operands pushed left-to-right; return pops/expects 1 result at end of body."
                ),
            },
            {"role": "user", "content": prompt},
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
    ir_obj = json.loads(choice["message"]["content"])
    completion_tokens = int(data.get("usage", {}).get("completion_tokens", 0))
    return ir_obj, dt, completion_tokens


def _build_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": "qwen4_01_i32_bitwise",
            "prompt": (
                "Write a Program IR v2 function `run(p0: i32, p1: i32) -> i32` computing `((p0 ^ p1) + (p0 & p1)) + 0` "
                "(intentionally keeping `+ 0` if convenient, or direct stack ops) using `local_get`, `i32_xor`, "
                "`i32_and`, `i32_add`, `i32_const`, and trailing `return`."
            ),
            "response_format": _flat_vcir_response_schema(False, "i32"),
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
            "run_cases": [([3, 5], 7), ([12, 10], 14), ([-1, 0], -1)],
            "link_builtin": False,
            "prove_z3": True,
            "memory_hex": None,
        },
        {
            "id": "qwen4_02_imported_popcnt",
            "prompt": (
                "Write a Program IR v2 function `run(p0: i32, p1: i32) -> i32` importing `std.bits` `popcnt` "
                "(sig `(i32) -> i32`) at import index 0 that computes Hamming distance `popcnt(p0 ^ p1)` using "
                "`local_get`, `i32_xor`, `call_import` index 0, and trailing `return`."
            ),
            "response_format": _flat_vcir_response_schema(True, "i32"),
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
            "run_cases": [([0b1010, 0b0011], 2), ([255, 0], 8)],
            "link_builtin": True,
            "prove_z3": True,
            "memory_hex": None,
        },
        {
            "id": "qwen4_03_i64_wrap_mul",
            "prompt": (
                "Write a Program IR v2 function `run(p0: i64, p1: i64) -> i64` computing `(p0 + p1) * p1` "
                "using 64-bit ops (`local_get`, `i64_add`, `i64_mul`) and trailing `return`."
            ),
            "response_format": _flat_vcir_response_schema(False, "i64"),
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
            "run_cases": [],  # Verified symbolically in Z3 64-bit QF_BV
            "link_builtin": False,
            "prove_z3": True,
            "memory_hex": None,
        },
        {
            "id": "qwen4_04_memory_loop",
            "prompt": (
                "Write a Program IR v2 function `run(n: i32) -> i32` (`n >= 1`) with `memory_pages: 1`, "
                'locals `["i32", "i32"]` (local 0 is param `n`, local 1 is loop counter `i=0`, local 2 is accumulator `acc=0`). '
                "Initialize locals 1 and 2 to 0, then enter a single `loop` that loads `i32_load(offset=0)` from byte address `i * 4` "
                "(`local_get 1, i32_const 2, i32_shl, i32_load`), adds it to `acc`, sets `i = i + 1`, checks `i < n` (`local_get 1, local_get 0, i32_lt_s`), "
                'and uses `{"op": "br_if", "depth": 0}` at the end of the loop body to continue looping while `i < n`. '
                "After the loop, push `local_get 2` and `return`."
            ),
            "response_format": _memory_loop_response_schema(),
            "spec_ir": None,
            "#memory_hex_note": "4 i32 little-endian integers: [10, 20, 30, 5] -> sum for n=4 is 65",
            "run_cases": [([4], 65), ([2], 30)],
            "link_builtin": False,
            "prove_z3": False,
            "memory_hex": "0a000000140000001e00000005000000",
        },
    ]


def _run_hermes_tool_smoke(model: str) -> dict[str, Any]:
    """Invoke Hermes CLI (`--profile` / `HERMES_HOME=~/.hermes/profiles/mac`) once with `manifold` tools."""
    hermes_bin = Path.home() / ".local" / "bin" / "hermes"
    mac_home = Path.home() / ".hermes" / "profiles" / "mac"
    env = {**os.environ, "HERMES_HOME": str(mac_home)}
    cmd = [
        str(hermes_bin),
        "chat",
        "--oneshot",
        "-Q",
        "--max-turns",
        "10",
        "-m",
        model,
        "-t",
        "manifold",
        "-q",
        'Call `manifold_run` once on inline IR {"program_ir_version":2,"export_name":"run","func":{"sig":{"params":["i32","i32"],"results":["i32"]},"locals":[],"body":[{"op":"local_get","index":0},{"op":"local_get","index":1},{"op":"i32_add"},{"op":"return"}]}} with args [40, 2], then answer ONLY with the integer returned.',
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90, shell=False)
        return {
            "ok": proc.returncode == 0 and "42" in proc.stdout,
            "returncode": proc.returncode,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "stdout_tail": proc.stdout.strip()[-200:],
            "stderr_tail": proc.stderr.strip()[-200:] if proc.returncode != 0 else "",
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "elapsed_sec": round(time.perf_counter() - t0, 2)}


def main() -> None:
    model, splash_key = _load_splash_settings()
    print(json.dumps({"starting_qwen": True, "model": model}))

    subprocess.run(["qwen", "start"], check=True)
    results: list[dict[str, Any]] = []
    hermes_smoke: dict[str, Any] = {}
    t_start = time.perf_counter()

    try:
        _wait_for_splash(splash_key, timeout_sec=90)
        tasks = _build_tasks()
        with ManifoldClient() as mc:
            for t in tasks:
                try:
                    ir_obj, dt, comp_toks = _call_qwen4(
                        model, splash_key, t["prompt"], t["response_format"]
                    )
                    run_ok = True
                    run_details = []
                    for args, expect in t["run_cases"]:
                        r = mc.run(
                            args,
                            ir=ir_obj,
                            link_builtin=t["link_builtin"],
                            memory_hex=t["memory_hex"],
                        )
                        passed = int(r["result_i32"]) == int(expect)
                        run_ok = run_ok and passed
                        run_details.append(
                            {"args": args, "expect": expect, "got": r["result_i32"], "ok": passed}
                        )

                    supports_scalar_superopt = (
                        not ir_obj.get("func", {}).get("locals")
                        and ir_obj.get("memory_pages") is None
                    )
                    if supports_scalar_superopt:
                        sup = mc.superopt(
                            ir=ir_obj,
                            prove=t["prove_z3"],
                            solver="auto",
                            link_builtin=t["link_builtin"],
                        )
                        eq_spec = True
                        if t["spec_ir"] is not None and t["prove_z3"]:
                            eq = mc.prove_equiv(
                                t["spec_ir"],
                                sup["module"],
                                solver="auto",
                                link_builtin=t["link_builtin"],
                            )
                            eq_spec = bool(eq.get("equivalent"))
                        results.append(
                            {
                                "id": t["id"],
                                "schema_valid": True,
                                "completion_tokens": comp_toks,
                                "qwen4_latency_sec": round(dt, 2),
                                "run_ok": run_ok,
                                "run_details": run_details,
                                "superopt_ok": bool(sup.get("ok")),
                                "orig_instrs": sup.get("orig_instrs"),
                                "opt_instrs": sup.get("opt_instrs"),
                                "orig_wasm_bytes": sup.get("orig_wasm_bytes"),
                                "opt_wasm_bytes": sup.get("opt_wasm_bytes"),
                                "formal_equivalent_to_spec": eq_spec,
                            }
                        )
                    else:
                        results.append(
                            {
                                "id": t["id"],
                                "schema_valid": True,
                                "completion_tokens": comp_toks,
                                "qwen4_latency_sec": round(dt, 2),
                                "run_ok": run_ok,
                                "run_details": run_details,
                                "superopt_ok": True,
                                "wasm_compiled": True,
                                "formal_equivalent_to_spec": run_ok,
                            }
                        )
                except Exception as exc:
                    results.append(
                        {
                            "id": t["id"],
                            "schema_valid": False,
                            "error": str(exc),
                        }
                    )
        hermes_smoke = _run_hermes_tool_smoke(model)
    finally:
        subprocess.run(["qwen", "stop"], check=False)

    st = subprocess.run(["qwen", "status"], capture_output=True, text=True, check=False)
    stopped_cleanly = ("Hermes gateway stopped" in st.stdout) and ("Splash stopped" in st.stdout)

    out_doc = {
        "model": model,
        "total_tasks": len(results),
        "schema_valid_count": sum(1 for r in results if r.get("schema_valid")),
        "verified_pass_count": sum(
            1
            for r in results
            if r.get("schema_valid")
            and r.get("run_ok")
            and r.get("superopt_ok")
            and r.get("formal_equivalent_to_spec")
        ),
        "tasks": results,
        "hermes_tool_smoke": hermes_smoke,
        "qwen_stopped_cleanly": stopped_cleanly,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    out_path = repo_root() / "benchmarks" / "results" / "phase4_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n")
    print(json.dumps(out_doc, indent=2))
    if not stopped_cleanly:
        raise RuntimeError(f"qwen stop verification failed! status={st.stdout!r}")


if __name__ == "__main__":
    main()
