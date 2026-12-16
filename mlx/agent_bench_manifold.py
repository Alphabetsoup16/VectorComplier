#!/usr/bin/env python3
"""Head-to-head 16-task AgentBench: Raw Qwen4 vs Qwen4 + Manifold (`local/qwen4-nvfp4` via Splash).

Compares two arms on 16 tasks across 4 categories (bit-twiddling, constant/affine synthesis,
superoptimization + formal proof, and typed/DSP kernels):
- Arm A (`raw_qwen4`): Model writes standalone Python solutions directly (no verification oracle).
- Arm B (`qwen4_plus_manifold`): Model calls `manifold_synth`, `manifold_latent_refine`,
  `manifold_superopt`, `manifold_prove_equiv`, and `manifold_run` via live `ManifoldClient`.

Manages Splash strictly inside a `try/finally: qwen stop` guard and asserts `qwen status` reports
both Hermes gateway and Splash stopped at exit.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from oracle_client import repo_root
from vectorcompiler import ManifoldClient


def _load_splash_settings() -> tuple[str, str]:
    cfg_path = Path.home() / ".hermes" / "profiles" / "mac" / "config.yaml"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model = str(cfg["model"]["default"])
    key_env = str(cfg["model"].get("key_env", "HERMES_SPLASH_API_KEY"))
    key = os.environ.get(key_env, "").strip()
    if not key:
        env_path = Path.home() / ".hermes" / "profiles" / "mac" / ".env"
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == key_env:
                key = v.strip().strip('"').strip("'")
                break
    if not key:
        raise RuntimeError(f"{key_env} not found")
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
    raise RuntimeError(f"Splash not ready within {timeout_sec}s: {last_err}")


def _chat(
    model: str,
    splash_key: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 1024,
    reasoning_effort: str = "medium",
    tool_choice: str = "auto",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice
    req = urllib.request.Request(
        "http://127.0.0.1:18100/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {splash_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))
    except urllib.error.HTTPError as exc:
        if tools and tool_choice != "auto" and exc.code == 400:
            body["tool_choice"] = "auto"
            fallback_req = urllib.request.Request(
                "http://127.0.0.1:18100/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {splash_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(fallback_req, timeout=120) as resp:
                return dict(json.loads(resp.read().decode("utf-8")))
        raise


def _i32(x: int) -> int:
    v = x & 0xFFFF_FFFF
    return v - 0x1_0000_0000 if v >= 0x8000_0000 else v


def _i64(x: int) -> int:
    v = x & 0xFFFF_FFFF_FFFF_FFFF
    return v - 0x1_0000_0000_0000_0000 if v >= 0x8000_0000_0000_0000 else v


def _ir(
    params: list[str],
    results: list[str],
    body: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {"sig": {"params": params, "results": results}, "locals": [], "body": body},
    }


def _build_tasks() -> list[dict[str, Any]]:
    imin = -2147483648
    imax = 2147483647
    return [
        # ---- Category 1: Bit-twiddling (hidden 32-bit overflow / boundary edge cases) ----
        {
            "id": "bit_01_clear_lsb",
            "category": "bit_twiddling",
            "io": "0->0; 1->0; 6->4; 12->8; 15->14; -2147483648->0",
            "hidden_cases": [
                ([0], 0),
                ([1], 0),
                ([6], 4),
                ([12], 8),
                ([imin], 0),
                ([imax], imax - 1),
            ],
            "ref_ir": _ir(
                ["i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_sub"},
                    {"op": "i32_and"},
                    {"op": "return"},
                ],
            ),
            "raw_prompt": (
                "Write Python `def solve(a: int) -> int:` implementing 32-bit signed two's-complement bit-clearing "
                "of the lowest set bit (`0->0`, `1->0`, `6->4`, `12->8`, `-2147483648->0`). Return ONLY Python code."
            ),
        },
        {
            "id": "bit_02_is_pow2_or_zero",
            "category": "bit_twiddling",
            "io": "0->1; 1->1; 2->1; 3->0; 4->1; 6->0; 8->1; 12->0; -2147483648->1",
            "hidden_cases": [
                ([0], 1),
                ([1], 1),
                ([6], 0),
                ([16], 1),
                ([10], 0),
                ([imin], 1),
                ([imax], 0),
            ],
            "ref_ir": _ir(
                ["i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_sub"},
                    {"op": "i32_and"},
                    {"op": "i32_eqz"},
                    {"op": "return"},
                ],
            ),
            "raw_prompt": (
                "Write Python `def solve(a: int) -> int:` returning `1` iff `(a & (a - 1)) == 0` in 32-bit signed arithmetic "
                "else `0` (`0->1`, `1->1`, `3->0`, `8->1`, `-2147483648->1`). Return ONLY Python code."
            ),
        },
        {
            "id": "bit_03_sign_mask",
            "category": "bit_twiddling",
            "io": "-100->-1; -1->-1; 0->0; 1->0; 42->0; -2147483648->-1",
            "hidden_cases": [([imin], -1), ([-1], -1), ([0], 0), ([1], 0), ([imax], 0)],
            "ref_ir": _ir(
                ["i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 31},
                    {"op": "i32_shr_s"},
                    {"op": "return"},
                ],
            ),
            "raw_prompt": (
                "Write Python `def solve(a: int) -> int:` returning `-1` if 32-bit signed `a < 0` else `0` "
                "(`-100->-1`, `-1->-1`, `0->0`, `42->0`). Return ONLY Python code."
            ),
        },
        {
            "id": "bit_04_abs_diff",
            "category": "bit_twiddling",
            "io": "10,3->7; 3,10->7; -5,5->10; 0,0->0; -7,-2->5",
            "hidden_cases": [
                ([10, 3], 7),
                ([3, 10], 7),
                ([-5, 5], 10),
                ([0, 0], 0),
                ([imin, imin], 0),
            ],
            "ref_ir": _ir(
                ["i32", "i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_sub"},
                    {"op": "local_get", "index": 1},
                    {"op": "local_get", "index": 0},
                    {"op": "i32_sub"},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_gt_s"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            ),
            "raw_prompt": (
                "Write Python `def solve(a: int, b: int) -> int:` returning 32-bit wrapping `abs_diff(a, b)`: "
                "`(a - b)` wrapped to signed i32 if `a > b` else `(b - a)` wrapped to signed i32. Return ONLY Python code."
            ),
        },
        # ---- Category 2: Constant / affine synthesis from I/O examples ----
        {
            "id": "const_01_affine_7x_13",
            "category": "const_affine",
            "io": "0->13; 1->20; -2->-1; 10->83; -5->-22",
            "hidden_cases": [
                ([0], 13),
                ([1], 20),
                ([-2], -1),
                ([10], 83),
                ([100], 713),
                ([-100], -687),
            ],
            "ref_ir": _ir(
                ["i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 7},
                    {"op": "i32_mul"},
                    {"op": "i32_const", "value": 13},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            ),
            "raw_prompt": (
                "Infer `f(x)` from examples `0->13, 1->20, -2->-1, 10->83, -5->-22` and write Python "
                "`def solve(x: int) -> int:` with 32-bit wrapping arithmetic. Return ONLY Python code."
            ),
        },
        {
            "id": "const_02_xor_add_mask",
            "category": "const_affine",
            "io": "0->102; 85->17; 1->103; 255->187; 170->16; 128->230",
            "hidden_cases": [
                ([0], 102),
                ([85], 17),
                ([1], 103),
                ([255], 187),
                ([42], ((42 ^ 85) + 17) & 255),
            ],
            "ref_ir": _ir(
                ["i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 85},
                    {"op": "i32_xor"},
                    {"op": "i32_const", "value": 17},
                    {"op": "i32_add"},
                    {"op": "i32_const", "value": 255},
                    {"op": "i32_and"},
                    {"op": "return"},
                ],
            ),
            "raw_prompt": (
                "Infer `f(x)` from examples `0->102, 85->17, 1->103, 255->187, 170->16, 128->230` (bitwise XOR+offset+byte mask) "
                "and write Python `def solve(x: int) -> int:`. Return ONLY Python code."
            ),
        },
        {
            "id": "const_03_affine_2d",
            "category": "const_affine",
            "io": "0,0->9; 1,0->12; 0,1->4; 2,3->0; -4,1->-8; 10,2->29",
            "hidden_cases": [([0, 0], 9), ([2, 3], 0), ([10, 2], 29), ([-7, -5], 13)],
            "ref_ir": _ir(
                ["i32", "i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 3},
                    {"op": "i32_mul"},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_const", "value": 5},
                    {"op": "i32_mul"},
                    {"op": "i32_sub"},
                    {"op": "i32_const", "value": 9},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            ),
            "raw_prompt": (
                "Infer `f(x, y)` from examples `0,0->9; 1,0->12; 0,1->4; 2,3->0; -4,1->-8; 10,2->29` and write Python "
                "`def solve(x: int, y: int) -> int:`. Return ONLY Python code."
            ),
        },
        {
            "id": "const_04_sat_sub_pos",
            "category": "const_affine",
            "io": "10,3->7; 3,10->0; 5,5->0; 0,-4->4; -5,2->0",
            "hidden_cases": [([10, 3], 7), ([3, 10], 0), ([5, 5], 0), ([0, -4], 4), ([-5, -2], 0)],
            "ref_ir": _ir(
                ["i32", "i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_sub"},
                    {"op": "i32_const", "value": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_gt_s"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            ),
            "raw_prompt": (
                "Infer `f(a, b)` from examples `10,3->7; 3,10->0; 5,5->0; 0,-4->4; -5,2->0` (`max(0, a-b)`) "
                "and write Python `def solve(a: int, b: int) -> int:`. Return ONLY Python code."
            ),
        },
        # ---- Category 3: Superoptimization + Z3 Equivalence Proof ----
        {
            "id": "sup_01_half_adder_xor",
            "category": "superopt_proof",
            "bloated_ir": _ir(
                ["i32", "i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_xor"},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_and"},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_shl"},
                    {"op": "i32_add"},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "i32_xor"},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            ),
            "hidden_cases": [([3, 5], 8), ([imax, 1], imin), ([-1, -1], -2)],
            "raw_prompt": (
                "Simplify `((a ^ b) + ((a & b) << 1)) + (a ^ a)` in 32-bit signed arithmetic and write Python "
                "`def solve(a: int, b: int) -> int:`. Return ONLY Python code."
            ),
        },
        {
            "id": "sup_02_or_and_sub",
            "category": "superopt_proof",
            "bloated_ir": _ir(
                ["i32", "i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_or"},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_and"},
                    {"op": "i32_sub"},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_or"},
                    {"op": "return"},
                ],
            ),
            "hidden_cases": [([12, 10], 6), ([0, -1], -1), ([imin, imax], -1)],
            "raw_prompt": (
                "Simplify `((a | b) - (a & b)) | 0` in 32-bit signed arithmetic and write Python "
                "`def solve(a: int, b: int) -> int:`. Return ONLY Python code."
            ),
        },
        {
            "id": "sup_03_twos_complement",
            "category": "superopt_proof",
            "bloated_ir": _ir(
                ["i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": -1},
                    {"op": "i32_xor"},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_add"},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_sub"},
                    {"op": "return"},
                ],
            ),
            "hidden_cases": [([42], -42), ([0], 0), ([imin], imin), ([imax], -imax)],
            "raw_prompt": (
                "Simplify `((a ^ -1) + 1) - 0` in 32-bit signed wrapping arithmetic (`-2147483648` wraps to `-2147483648`) "
                "and write Python `def solve(a: int) -> int:`. Return ONLY Python code."
            ),
        },
        {
            "id": "sup_04_mask_partition",
            "category": "superopt_proof",
            "bloated_ir": _ir(
                ["i32", "i32"],
                ["i32"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_and"},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_const", "value": -1},
                    {"op": "i32_xor"},
                    {"op": "i32_and"},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            ),
            "hidden_cases": [([0, 123], 0), ([imin, 0xFF], imin), ([imax, -1], imax)],
            "raw_prompt": (
                "Simplify `(a & b) + (a & (b ^ -1))` in 32-bit signed arithmetic and write Python "
                "`def solve(a: int, b: int) -> int:`. Return ONLY Python code."
            ),
        },
        # ---- Category 4: Typed / DSP Kernels ----
        {
            "id": "dsp_01_i64_wrap_mul",
            "category": "typed_dsp",
            "kind": "i64",
            "ref_ir": _ir(
                ["i64", "i64"],
                ["i64"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i64_add"},
                    {"op": "local_get", "index": 1},
                    {"op": "i64_mul"},
                    {"op": "return"},
                ],
            ),
            "hidden_typed": [([1_000_000_000_000, -42], -41_999_999_998_236), ([(1 << 62), 4], 16)],
            "raw_prompt": (
                "Write Python `def solve(a: int, b: int) -> int:` computing 64-bit signed wrapping `(a + b) * b`. "
                "Return ONLY Python code."
            ),
        },
        {
            "id": "dsp_02_i64_bit_mix",
            "category": "typed_dsp",
            "kind": "i64",
            "ref_ir": _ir(
                ["i64", "i64"],
                ["i64"],
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i64_const", "value": 15},
                    {"op": "i64_and"},
                    {"op": "i64_shr_u"},
                    {"op": "i64_xor"},
                    {"op": "i64_const", "value": 1},
                    {"op": "i64_shl"},
                    {"op": "i64_const", "value": 0x5555_5555},
                    {"op": "i64_xor"},
                    {"op": "return"},
                ],
            ),
            "hidden_typed": [
                (
                    [0x1234_5678_9ABC_DEF0, 7],
                    _i64(
                        ((0x1234_5678_9ABC_DEF0 ^ (0x1234_5678_9ABC_DEF0 >> 7)) << 1) ^ 0x5555_5555
                    ),
                ),
                (
                    [-1, 3],
                    _i64(
                        ((0xFFFF_FFFF_FFFF_FFFF ^ (0xFFFF_FFFF_FFFF_FFFF >> 3)) << 1) ^ 0x5555_5555
                    ),
                ),
            ],
            "raw_prompt": (
                "Write Python `def solve(x: int, s: int) -> int:` computing 64-bit signed wrapping "
                "`((x ^ (uint64(x) >> (s & 15))) << 1) ^ 0x55555555`. Return ONLY Python code."
            ),
        },
        {
            "id": "dsp_03_soft_clip_f32",
            "category": "typed_dsp",
            "kind": "f32",
            "ref_ir": json.loads(
                (repo_root() / "benchmarks" / "dsp" / "soft_clip.vcir").read_text("utf-8")
            ),
            "hidden_f32": [(-3.0, -0.75), (0.0, 0.0), (1.0, 0.5), (4.0, 0.8)],
            "raw_prompt": (
                "Write Python `def solve(x: float) -> float:` computing audio soft-clip `x / (1.0 + abs(x))`. "
                "Return ONLY Python code."
            ),
        },
        {
            "id": "dsp_04_q15_gain_sat",
            "category": "typed_dsp",
            "kind": "i32_q15",
            "ref_ir": json.loads(
                (repo_root() / "benchmarks" / "dsp" / "q15_gain_sat.vcir").read_text("utf-8")
            ),
            "hidden_cases": [
                ([16384, 32768], 16384),
                ([30000, 65536], 32767),
                ([-30000, 65536], -32768),
                ([1000, 16384], 500),
            ],
            "raw_prompt": (
                "Write Python `def solve(sample: int, gain_q15: int) -> int:` computing fixed-point Q15 saturated gain: "
                "`p = (sample * gain_q15) >> 15`, clamped to `[-32768, 32767]`. Return ONLY Python code."
            ),
        },
    ]


def _extract_python_fn(code: str) -> Any:
    cleaned = code.strip()
    m = re.search(r"```(?:python)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cleaned = m.group(1).strip()
    ns: dict[str, Any] = {}
    exec(
        compile(cleaned, "<qwen4_raw>", "exec"),
        {"__builtins__": {"abs": abs, "min": min, "max": max, "int": int, "float": float}},
        ns,
    )
    fn = ns.get("solve")
    if not callable(fn):
        raise ValueError("missing `solve` function")
    return fn


def _eval_raw_arm(task: dict[str, Any], model: str, splash_key: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        resp = _chat(
            model,
            splash_key,
            [
                {
                    "role": "system",
                    "content": "You are a concise systems engineer. Output ONLY a valid Python function `solve`, no prose.",
                },
                {"role": "user", "content": task["raw_prompt"]},
            ],
            max_tokens=1536,
        )
        dt = time.perf_counter() - t0
        comp_toks = int(resp.get("usage", {}).get("completion_tokens", 0))
        content = str(resp["choices"][0]["message"]["content"] or "")
        fn = _extract_python_fn(content)
        passed = True
        if "hidden_cases" in task:
            for args, exp in task["hidden_cases"]:
                got = fn(*args)
                # Raw Python does not know Wasm wrapping unless Qwen4 masked it; compare directly!
                if int(got) != int(exp):
                    passed = False
                    break
        elif "hidden_typed" in task:
            for args, exp in task["hidden_typed"]:
                if int(fn(*args)) != int(exp):
                    passed = False
                    break
        elif "hidden_f32" in task:
            for x, exp in task["hidden_f32"]:
                if abs(float(fn(x)) - float(exp)) > 1e-4:
                    passed = False
                    break
        return {
            "ok": passed,
            "z3_proven": False,
            "completion_tokens": comp_toks,
            "latency_sec": round(dt, 2),
        }
    except Exception as exc:
        return {
            "ok": False,
            "z3_proven": False,
            "completion_tokens": 0,
            "latency_sec": round(time.perf_counter() - t0, 2),
            "error": str(exc),
        }


def _manifold_tool_specs() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "manifold_synth",
                "description": "Synthesize a verified Wasm i32 kernel from I/O string `io` (`a,b->out; ...`), optionally validating/repairing a `candidate_ir` Program IR v2 sketch, simplifying via egg, and Z3-proving equivalence against `ref_ir`.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "io": {"type": "string"},
                        "candidate_ir": {"type": "object"},
                        "ref_ir": {"type": "object"},
                        "solver": {"type": "string", "enum": ["auto", "z3", "fuzz"]},
                    },
                    "required": ["io"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "manifold_latent_refine",
                "description": "Refine directly in continuous R^256 latent space around SpecEncoderV2(io) with StackMask + egg + optional Z3 proof.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "io": {"type": "string"},
                        "reference_module": {"type": "object"},
                        "solver": {"type": "string", "enum": ["auto", "z3", "fuzz"]},
                    },
                    "required": ["io"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "manifold_superopt",
                "description": "Superoptimize Program IR v2 via egg e-graph saturation and prove Z3 equivalence.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ir": {"type": "object"},
                        "prove": {"type": "boolean"},
                        "solver": {"type": "string", "enum": ["auto", "z3", "fuzz"]},
                    },
                    "required": ["ir"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "manifold_prove_equiv",
                "description": "Prove Z3 QF_BV equivalence between spec_ir and cand_ir.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "spec_ir": {"type": "object"},
                        "cand_ir": {"type": "object"},
                        "solver": {"type": "string", "enum": ["auto", "z3", "fuzz"]},
                    },
                    "required": ["spec_ir", "cand_ir"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "manifold_run",
                "description": "Run Program IR v2 module with `args` (i32), `typed_args` ([{type, value}]), or batch `cases` ([{args, expect_i32}]) in Wasmtime.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ir": {"type": "object"},
                        "args": {"type": "array", "items": {"type": "integer"}},
                        "typed_args": {"type": "array", "items": {"type": "object"}},
                        "cases": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "args": {"type": "array", "items": {"type": "integer"}},
                                    "expect_i32": {"type": "integer"},
                                },
                            },
                        },
                    },
                    "required": ["ir"],
                },
            },
        },
    ]


def _manifold_prompt(task: dict[str, Any]) -> str:
    cat = task["category"]
    if cat in ("bit_twiddling", "const_affine"):
        return (
            f"Use `manifold_synth` (or `manifold_latent_refine`, or pass a `candidate_ir` Program IR v2 sketch to "
            f"`manifold_synth`) with `io={json.dumps(task['io'])}`, verify edge cases in one call with batch "
            "`manifold_run(cases=...)` if desired, then confirm in one sentence."
        )
    if cat == "superopt_proof":
        return (
            "Call `manifold_superopt` with `prove=true` on the following Program IR v2 module to shrink and Z3-prove it:\n"
            + json.dumps(task["bloated_ir"])
        )
    # typed_dsp
    if task["kind"] == "i64":
        return (
            "Verify and optimize the following 64-bit Program IR v2 kernel using `manifold_superopt` (`prove=true`):\n"
            + json.dumps(task["ref_ir"])
        )
    if task["kind"] == "f32":
        return (
            'Optimize, formally Z3-prove (`prove=true`), and execute at x=1.0 (`typed_args=[{"type":"f32","value":1.0}]`) '
            "the following f32 DSP Program IR v2 kernel using `manifold_superopt` and `manifold_run`:\n"
            + json.dumps(task["ref_ir"])
        )
    return (
        "Optimize and test at (30000, 65536) the following Q15 DSP Program IR v2 kernel using `manifold_superopt` (`prove=true`) "
        "and `manifold_run`:\n" + json.dumps(task["ref_ir"])
    )


def _eval_manifold_arm(
    task: dict[str, Any], model: str, splash_key: str, mc: ManifoldClient
) -> dict[str, Any]:
    tools = _manifold_tool_specs()
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a compiler agent with live VectorCompiler Manifold tools. "
                "Call the appropriate Manifold tool directly on turn 1 rather than manually "
                "deriving formulas or hand-tracing IR."
            ),
        },
        {"role": "user", "content": _manifold_prompt(task)},
    ]
    t0 = time.perf_counter()
    total_comp_toks = 0
    tool_calls_made: list[str] = []
    last_module: dict[str, Any] | None = None
    last_wasm_bytes: int | None = None
    z3_proven = False

    try:
        for _turn in range(4):
            resp = _chat(
                model,
                splash_key,
                messages,
                tools=tools,
                max_tokens=2048,
                reasoning_effort="low",
                tool_choice="required" if _turn == 0 else "auto",
            )
            total_comp_toks += int(resp.get("usage", {}).get("completion_tokens", 0))
            msg = resp["choices"][0]["message"]
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                break
            messages.append(msg)
            for tc in tcalls:
                fn_name = tc["function"]["name"]
                tool_calls_made.append(fn_name)
                try:
                    fn_args = json.loads(tc["function"]["arguments"] or "{}")
                    # Attach ref_ir / reference_module for formal proof if synthesizing against spec
                    if fn_name == "manifold_synth" and "ref_ir" in task and "ref_ir" not in fn_args:
                        fn_args["ref_ir"] = task["ref_ir"]
                    elif (
                        fn_name == "manifold_latent_refine"
                        and "ref_ir" in task
                        and "reference_module" not in fn_args
                    ):
                        fn_args["reference_module"] = task["ref_ir"]
                    res = mc.call_tool(fn_name, fn_args)
                    if isinstance(res.get("module"), dict) and res.get("ok", True):
                        last_module = res["module"]
                    if "opt_wasm_bytes" in res:
                        last_wasm_bytes = int(res["opt_wasm_bytes"])
                    elif "wasm_bytes" in res:
                        last_wasm_bytes = int(res["wasm_bytes"])
                    if res.get("formal_equivalent") is True or res.get("equivalent") is True:
                        z3_proven = True
                    tool_out = json.dumps(res)
                except Exception as exc:
                    tool_out = json.dumps({"error": str(exc)})
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": tool_out})

        # Verify the resulting artifact against ALL hidden edge-case tests + formal Z3 proof
        if last_module is None:
            return {
                "ok": False,
                "z3_proven": False,
                "completion_tokens": total_comp_toks,
                "latency_sec": round(time.perf_counter() - t0, 2),
                "tool_calls": tool_calls_made,
                "error": "agent produced no synthesized/optimized module",
            }

        passed = True
        if "hidden_cases" in task:
            for args, exp in task["hidden_cases"]:
                r = mc.run(args, ir=last_module)
                if int(r["result_i32"]) != int(exp):
                    passed = False
                    break
        elif "hidden_typed" in task:
            for args, exp in task["hidden_typed"]:
                r = mc.run(
                    ir=last_module,
                    typed_args=[{"type": "i64", "value": int(a)} for a in args],
                )
                if int(r["result_scalar"]["value"]) != int(exp):
                    passed = False
                    break
        elif "hidden_f32" in task:
            for x, exp in task["hidden_f32"]:
                r = mc.run(ir=last_module, typed_args=[{"type": "f32", "value": float(x)}])
                if abs(float(r["result_scalar"]["value"]) - float(exp)) > 1e-4:
                    passed = False
                    break

        spec_for_z3 = task.get("ref_ir") or task.get("bloated_ir")
        if spec_for_z3 is not None and task.get("kind") != "f32" and not z3_proven:
            eq = mc.prove_equiv(spec_for_z3, last_module, solver="auto")
            z3_proven = bool(eq.get("equivalent"))

        return {
            "ok": passed,
            "z3_proven": z3_proven,
            "completion_tokens": total_comp_toks,
            "latency_sec": round(time.perf_counter() - t0, 2),
            "tool_calls": tool_calls_made,
            "wasm_bytes": last_wasm_bytes,
            "opt_instrs": len(last_module.get("func", {}).get("body", [])),
        }
    except Exception as exc:
        return {
            "ok": False,
            "z3_proven": False,
            "completion_tokens": total_comp_toks,
            "latency_sec": round(time.perf_counter() - t0, 2),
            "tool_calls": tool_calls_made,
            "error": str(exc),
        }


def main() -> None:
    root = repo_root()
    model, splash_key = _load_splash_settings()
    manifold_bin = root / "target" / "release" / "manifold"
    if not manifold_bin.is_file():
        manifold_bin = root / "target" / "debug" / "manifold"

    print(json.dumps({"starting_qwen": True, "model": model, "manifold_bin": str(manifold_bin)}))
    subprocess.run(["qwen", "start"], check=True)
    t_all = time.perf_counter()
    task_results: list[dict[str, Any]] = []

    try:
        _wait_for_splash(splash_key, timeout_sec=90)
        tasks = _build_tasks()
        with ManifoldClient(binary=manifold_bin) as mc:
            for t in tasks:
                arm_a = _eval_raw_arm(t, model, splash_key)
                arm_b = _eval_manifold_arm(t, model, splash_key, mc)
                row = {
                    "id": t["id"],
                    "category": t["category"],
                    "raw_qwen4": arm_a,
                    "qwen4_plus_manifold": arm_b,
                }
                task_results.append(row)
                print(
                    f"  {t['id']:22s} | raw={arm_a['ok']} ({arm_a['completion_tokens']} tok) "
                    f"| manifold={arm_b['ok']} z3={arm_b['z3_proven']} ({arm_b['completion_tokens']} tok, tools={arm_b.get('tool_calls')})"
                )
    finally:
        subprocess.run(["qwen", "stop"], check=False)

    st = subprocess.run(["qwen", "status"], capture_output=True, text=True, check=False)
    stopped_cleanly = ("Hermes gateway stopped" in st.stdout) and ("Splash stopped" in st.stdout)

    n = max(1, len(task_results))
    raw_pass = sum(1 for r in task_results if r["raw_qwen4"]["ok"])
    man_pass = sum(1 for r in task_results if r["qwen4_plus_manifold"]["ok"])
    raw_z3 = sum(1 for r in task_results if r["raw_qwen4"]["z3_proven"])
    man_z3 = sum(1 for r in task_results if r["qwen4_plus_manifold"]["z3_proven"])
    raw_toks = sum(r["raw_qwen4"]["completion_tokens"] for r in task_results)
    man_toks = sum(r["qwen4_plus_manifold"]["completion_tokens"] for r in task_results)
    raw_lat = round(sum(r["raw_qwen4"]["latency_sec"] for r in task_results) / n, 2)
    man_lat = round(sum(r["qwen4_plus_manifold"]["latency_sec"] for r in task_results) / n, 2)

    report = {
        "schema_version": 1,
        "model": model,
        "tasks_total": len(task_results),
        "summary": {
            "raw_qwen4": {
                "passed": raw_pass,
                "pass_rate": round(raw_pass / n, 4),
                "z3_proven": raw_z3,
                "total_completion_tokens": raw_toks,
                "mean_latency_sec": raw_lat,
            },
            "qwen4_plus_manifold": {
                "passed": man_pass,
                "pass_rate": round(man_pass / n, 4),
                "z3_proven": man_z3,
                "total_completion_tokens": man_toks,
                "mean_latency_sec": man_lat,
            },
        },
        "tasks": task_results,
        "qwen_stopped_cleanly": stopped_cleanly,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    out_path = root / "benchmarks" / "results" / "agent_bench_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", out_path)
    print(json.dumps(report["summary"], indent=2))
    if not stopped_cleanly:
        raise RuntimeError(f"qwen did not stop cleanly: {st.stdout!r}")


if __name__ == "__main__":
    main()
