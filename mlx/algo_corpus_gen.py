#!/usr/bin/env python3
"""Procedural leak-free algorithmic & multi-loop training corpus generator.

Produces ~3,000+ diverse, `MaskOracle`-certified training rows spanning all 5
categories (`i32_core`, `typed_i64`, `typed_f32`, `loop_i32`, `memory_i32`),
including natural algorithmic phrasing, bitwise k-bit idioms, `i64`/`f32` branches,
`while (i < n)` single loops, `49..115`-token nested & multi-phase loops, linear-memory
`(ptr, len)` byte/i32/i64 scan & transform loops, and `call_local`/`call_import`
compositional loops — strictly disjoint from all 5 evaluation suites.
"""

from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from train_typed_v2 import CAT_TO_SIG, TYPED_NAME_TO_ID  # noqa: E402
from vectorcompiler import MaskOracle  # noqa: E402

ALGO_MAX_SEQ_LEN = 128


def _while_blk(cond_toks: list[str], body_toks: list[str]) -> list[str]:
    return [
        "loop_void",
        *cond_toks,
        "if_void",
        *body_toks,
        "i32_const_1",
        "br_if_1",
        "end",
        "end",
    ]


def _if_void_blk(cond_toks: list[str], then_toks: list[str]) -> list[str]:
    return [*cond_toks, "if_void", *then_toks, "end"]


def _verify_candidate(
    oracle: MaskOracle,
    toks: list[str],
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    allow_memory: bool,
    helpers: list[dict[str, Any]] | None = None,
    imports: list[dict[str, Any]] | None = None,
) -> bool:
    assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
    req = {
        "mode": "typed_wasm",
        "param_types": param_types,
        "result_type": result_type,
        "num_locals": len(locs),
        "locals": locs,
        "allow_memory": allow_memory,
        "max_body_tokens": ALGO_MAX_SEQ_LEN,
        "max_control_depth": 6,
        "imports": imports or [],
        "helpers": helpers or [],
        "prefix_names": toks,
        "decode": False,
    }
    oracle._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
    oracle._proc.stdin.flush()
    resp = json.loads(oracle._proc.stdout.readline())
    return bool(resp.get("ok") and resp.get("finished"))


def _add_i32_core_candidates(
    cands: list[
        tuple[
            str,
            list[str],
            str,
            list[str],
            str,
            list[str],
            bool,
            list[dict[str, Any]],
            list[dict[str, Any]],
        ]
    ],
) -> None:
    consts = [
        ("i32_const_1", "1"),
        ("i32_const_2", "2"),
        ("i32_const_3", "3"),
        ("i32_const_4", "4"),
        ("i32_const_5", "5"),
        ("i32_const_8", "8"),
        ("i32_const_10", "10"),
        ("i32_const_16", "16"),
        ("i32_const_255", "255"),
    ]
    bins = [
        ("i32_add", "add"),
        ("i32_sub", "subtract"),
        ("i32_mul", "multiply by"),
        ("i32_xor", "XOR with"),
        ("i32_and", "bitwise AND with"),
        ("i32_or", "bitwise OR with"),
    ]

    # 1. Parameterized bit-manipulation & mask idioms (varying shift masks, constants, param pairs)
    for (cn, cs), (op, verb) in itertools.product(consts[1:], bins):
        cands.append(
            (
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                f"Modify bit (b & {cs}) on x via 1 << (b & {cs}) then {verb} y=x.",
                [
                    "local_get_0",
                    "i32_const_1",
                    "local_get_1",
                    cn,
                    "i32_and",
                    "i32_shl",
                    op,
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "i32_core",
                ["i32", "i32", "i32"],
                "i32",
                [],
                f"Mask a with {cs}, {verb} (1 << (b & 16)), and combine via OR with c.",
                [
                    "local_get_0",
                    cn,
                    "i32_and",
                    "i32_const_1",
                    "local_get_1",
                    "i32_const_16",
                    "i32_and",
                    "i32_shl",
                    op,
                    "local_get_2",
                    "i32_or",
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                f"Extract bit field ((x >> b) & {cs}) then {verb} b.",
                [
                    "local_get_0",
                    "local_get_1",
                    "i32_shr_u",
                    cn,
                    "i32_and",
                    "local_get_1",
                    op,
                    "return",
                ],
                False,
                [],
                [],
            )
        )

    # Clear / invert / toggle bit k combined with mask/offset to generate diverse distinct tokens
    for cn, cs in consts:
        cands.append(
            (
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                f"Clear k-th bit of x via ~(1 << k) and XOR result with {cs}.",
                [
                    "local_get_0",
                    "i32_const_1",
                    "local_get_1",
                    "i32_shl",
                    "i32_const_-1",
                    "i32_xor",
                    "i32_and",
                    cn,
                    "i32_xor",
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                f"Set k-th bit of (x + {cs}) leaving all lower/upper bits intact.",
                [
                    "local_get_0",
                    cn,
                    "i32_add",
                    "i32_const_1",
                    "local_get_1",
                    "i32_shl",
                    "i32_or",
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                f"Toggle bit k in x after masking x with {cs}.",
                [
                    "local_get_0",
                    cn,
                    "i32_and",
                    "i32_const_1",
                    "local_get_1",
                    "i32_shl",
                    "i32_xor",
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "i32_core",
                ["i32"],
                "i32",
                [],
                f"Isolate least significant set bit (x & -x) and add {cs}.",
                [
                    "local_get_0",
                    "i32_const_0",
                    "local_get_0",
                    "i32_sub",
                    "i32_and",
                    cn,
                    "i32_add",
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "i32_core",
                ["i32"],
                "i32",
                [],
                f"Clear lowest set bit via (x & (x - 1)) and bitwise AND with {cs}.",
                [
                    "local_get_0",
                    "local_get_0",
                    "i32_const_1",
                    "i32_sub",
                    "i32_and",
                    cn,
                    "i32_and",
                    "return",
                ],
                False,
                [],
                [],
            )
        )

    # 2. Unsigned modulo (i32_rem_u), bounds/select/if_i32, polynomials, and scratch locals 4/5
    mod_consts = [
        ("i32_const_3", "3"),
        ("i32_const_5", "5"),
        ("i32_const_10", "10"),
        ("i32_const_255", "255"),
    ]
    for (mc, ms), (c2, c2s), (op, verb) in itertools.product(mod_consts, consts[:6], bins[:5]):
        cands.append(
            (
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                f"Compute unsigned remainder (x mod {ms}), {verb} y, then add {c2s}.",
                ["local_get_0", mc, "i32_rem_u", "local_get_1", op, c2, "i32_add", "return"],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                f"Piecewise signed check: if a > b return (a mod {ms}) + {c2s} else b - {c2s}.",
                [
                    "local_get_0",
                    "local_get_1",
                    "i32_gt_s",
                    "if_i32",
                    "local_get_0",
                    mc,
                    "i32_rem_u",
                    c2,
                    "i32_add",
                    "else",
                    "local_get_1",
                    c2,
                    "i32_sub",
                    "end",
                    "return",
                ],
                False,
                [],
                [],
            )
        )

    # Select min/max/clamp/abs variants
    for c_lo, s_lo in consts[:4]:
        for c_hi, s_hi in consts[5:]:
            cands.append(
                (
                    "i32_core",
                    ["i32"],
                    "i32",
                    [],
                    f"Clamp signed i32 x to range [{s_lo}, {s_hi}] using comparisons.",
                    [
                        "local_get_0",
                        c_lo,
                        "i32_lt_s",
                        "if_i32",
                        c_lo,
                        "else",
                        c_hi,
                        "local_get_0",
                        "local_get_0",
                        c_hi,
                        "i32_gt_s",
                        "select",
                        "end",
                        "return",
                    ],
                    False,
                    [],
                    [],
                )
            )
    for (op, verb), (cn, cs) in itertools.product(bins[:4], consts[1:7]):
        cands.append(
            (
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                f"Take minimum of signed a and b, then {verb} {cs}.",
                [
                    "local_get_0",
                    "local_get_1",
                    "local_get_0",
                    "local_get_1",
                    "i32_lt_s",
                    "select",
                    cn,
                    op,
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                f"Take maximum of signed a and b, then {verb} {cs}.",
                [
                    "local_get_0",
                    "local_get_1",
                    "local_get_0",
                    "local_get_1",
                    "i32_gt_s",
                    "select",
                    cn,
                    op,
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "i32_core",
                ["i32"],
                "i32",
                [],
                f"Compute signed |x| via branchless select then {verb} {cs}.",
                [
                    "i32_const_0",
                    "local_get_0",
                    "i32_sub",
                    "local_get_0",
                    "local_get_0",
                    "i32_const_0",
                    "i32_lt_s",
                    "select",
                    cn,
                    op,
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "i32_core",
                ["i32", "i32", "i32", "i32"],
                "i32",
                ["i32", "i32"],
                f"Compute t4 = (a mod 10) and t5 = (b & 255) into scratch locals 4 and 5, combine with {verb} {cs} and c^d.",
                [
                    "local_get_0",
                    "i32_const_10",
                    "i32_rem_u",
                    "local_set_4",
                    "local_get_1",
                    "i32_const_255",
                    "i32_and",
                    "local_set_5",
                    "local_get_4",
                    "local_get_5",
                    op,
                    cn,
                    "i32_add",
                    "local_get_2",
                    "local_get_3",
                    "i32_xor",
                    "i32_add",
                    "return",
                ],
                False,
                [],
                [],
            )
        )


def _add_typed_i64_f32_candidates(
    cands: list[
        tuple[
            str,
            list[str],
            str,
            list[str],
            str,
            list[str],
            bool,
            list[dict[str, Any]],
            list[dict[str, Any]],
        ]
    ],
) -> None:
    i64_bins = [
        ("i64_add", "add"),
        ("i64_sub", "subtract"),
        ("i64_mul", "multiply by"),
        ("i64_xor", "XOR with"),
        ("i64_and", "bitwise AND with"),
        ("i64_or", "bitwise OR with"),
    ]
    # i64 branch / comparison / conversion kernels
    for c64, s64 in [("i64_const_0", "0"), ("i64_const_1", "1")]:
        for op64, v64 in i64_bins:
            cands.append(
                (
                    "typed_i64",
                    ["i64", "i64"],
                    "i64",
                    [],
                    f"Compare signed 64-bit a < b: if true return (b {v64} {s64}) else a {v64} b.",
                    [
                        "local_get_0",
                        "local_get_1",
                        "i64_lt_s",
                        "if_i64",
                        "local_get_1",
                        c64,
                        op64,
                        "else",
                        "local_get_0",
                        "local_get_1",
                        op64,
                        "end",
                        "return",
                    ],
                    False,
                    [],
                    [],
                )
            )
            cands.append(
                (
                    "typed_i64",
                    ["i64", "i64", "i64"],
                    "i64",
                    [],
                    f"Return min(a, b) among signed i64 inputs, then {v64} c + {s64}.",
                    [
                        "local_get_0",
                        "local_get_1",
                        "local_get_0",
                        "local_get_1",
                        "i64_lt_s",
                        "select",
                        "local_get_2",
                        c64,
                        "i64_add",
                        op64,
                        "return",
                    ],
                    False,
                    [],
                    [],
                )
            )
            cands.append(
                (
                    "typed_i64",
                    ["i64", "i64"],
                    "i64",
                    [],
                    f"Compute 64-bit |a - b| via signed comparison then {v64} {s64}.",
                    [
                        "local_get_0",
                        "local_get_1",
                        "i64_lt_s",
                        "if_i64",
                        "local_get_1",
                        "local_get_0",
                        "i64_sub",
                        "else",
                        "local_get_0",
                        "local_get_1",
                        "i64_sub",
                        "end",
                        c64,
                        op64,
                        "return",
                    ],
                    False,
                    [],
                    [],
                )
            )
        for mc, ms in [("i32_const_3", "3"), ("i32_const_10", "10"), ("i32_const_255", "255")]:
            cands.append(
                (
                    "typed_i64",
                    ["i32", "i32"],
                    "i64",
                    [],
                    f"Compute i64 result from (a mod {ms}) widened to i64 combined with widened b + {s64}.",
                    [
                        "local_get_0",
                        mc,
                        "i32_rem_u",
                        "i64_extend_i32_s",
                        "local_get_1",
                        "i64_extend_i32_s",
                        "i64_add",
                        c64,
                        "i64_add",
                        "return",
                    ],
                    False,
                    [],
                    [],
                )
            )
            cands.append(
                (
                    "typed_i64",
                    ["i64", "i64"],
                    "i32",
                    [],
                    f"Wrap i64 (a + b + {s64}) to 32-bit integer and return unsigned modulo {ms}.",
                    [
                        "local_get_0",
                        "local_get_1",
                        "i64_add",
                        c64,
                        "i64_add",
                        "i32_wrap_i64",
                        mc,
                        "i32_rem_u",
                        "return",
                    ],
                    False,
                    [],
                    [],
                )
            )

    # f32 arithmetic, abs, neg, max/min, clamp, convert/trunc kernels
    f_ops = [
        ("f32_add", "add"),
        ("f32_sub", "subtract"),
        ("f32_mul", "multiply by"),
        ("f32_div", "divide by"),
    ]
    for (op1, v1), (op2, v2), fc in itertools.product(
        f_ops, f_ops[:3], [("f32_const_0", "0.0"), ("f32_const_1", "1.0")]
    ):
        fcs, fstr = fc
        cands.append(
            (
                "typed_f32",
                ["f32", "f32"],
                "f32",
                [],
                f"If float x > y return (x {v1} y) {v2} {fstr} else abs(x) {v2} abs(y).",
                [
                    "local_get_0",
                    "local_get_1",
                    "f32_gt",
                    "if_f32",
                    "local_get_0",
                    "local_get_1",
                    op1,
                    fcs,
                    op2,
                    "else",
                    "local_get_0",
                    "f32_abs",
                    "local_get_1",
                    "f32_abs",
                    op2,
                    "end",
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "typed_f32",
                ["f32", "f32", "f32"],
                "f32",
                [],
                f"Compute min(a, b) among f32 floats then {v1} (neg(c) {v2} {fstr}).",
                [
                    "local_get_0",
                    "local_get_1",
                    "local_get_0",
                    "local_get_1",
                    "f32_lt",
                    "select",
                    "local_get_2",
                    "f32_neg",
                    fcs,
                    op2,
                    op1,
                    "return",
                ],
                False,
                [],
                [],
            )
        )
    for (c_s, s_str), (fop, fverb) in itertools.product(
        [("i32_const_2", "2"), ("i32_const_3", "3"), ("i32_const_5", "5"), ("i32_const_10", "10")],
        f_ops[:3],
    ):
        cands.append(
            (
                "typed_f32",
                ["f32", "f32"],
                "i32",
                [],
                f"Compute a {fverb} b as f32, truncate to signed i32, and add {s_str}.",
                ["local_get_0", "local_get_1", fop, "i32_trunc_f32_s", c_s, "i32_add", "return"],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "typed_f32",
                ["i32", "i32"],
                "f32",
                [],
                f"Convert signed integers a and b to float32 then evaluate (f(a) + {s_str}) {fverb} f(b).",
                [
                    "local_get_0",
                    c_s,
                    "i32_add",
                    "f32_convert_i32_s",
                    "local_get_1",
                    "f32_convert_i32_s",
                    fop,
                    "return",
                ],
                False,
                [],
                [],
            )
        )

    # Extended typed_i64 (64-bit iterative loops, bitwise, clamp/piecewise, cross-type)
    for (op1, v1), (op2, v2), (c64, s64) in itertools.product(
        i64_bins, i64_bins[:4], [("i64_const_0", "0"), ("i64_const_1", "1")]
    ):
        cands.append(
            (
                "typed_i64",
                ["i64", "i64", "i64"],
                "i64",
                [],
                f"Evaluate 64-bit (a {v1} b) {v2} (c + {s64}) using i64 ops.",
                ["local_get_0", "local_get_1", op1, "local_get_2", c64, "i64_add", op2, "return"],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "typed_i64",
                ["i64", "i64"],
                "i64",
                [],
                f"If 64-bit a == {s64} return b {v2} a else max(a, b) {v1} {s64}.",
                [
                    "local_get_0",
                    c64,
                    "i64_eq",
                    "if_i64",
                    "local_get_1",
                    "local_get_0",
                    op2,
                    "else",
                    "local_get_0",
                    "local_get_1",
                    "local_get_0",
                    "local_get_1",
                    "i64_lt_s",
                    "select",
                    c64,
                    op1,
                    "end",
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "typed_i64",
                ["i32", "i32"],
                "i64",
                [],
                f"Sign-extend i32 x and y to i64, compute (x {v1} y) {v2} {s64}.",
                [
                    "local_get_0",
                    "i64_extend_i32_s",
                    "local_get_1",
                    "i64_extend_i32_s",
                    op1,
                    c64,
                    op2,
                    "return",
                ],
                False,
                [],
                [],
            )
        )
    # i64 loops (~24..34 tokens) so typed_i64 also handles 64-bit iteration
    for (op64, v64), (c_s, s_s) in itertools.product(
        i64_bins[:4],
        [
            ("i32_const_1", "1"),
            ("i32_const_2", "2"),
            ("i32_const_3", "3"),
            ("i32_const_5", "5"),
            ("i32_const_10", "10"),
        ],
    ):
        cands.append(
            (
                "typed_i64",
                ["i32", "i64"],
                "i64",
                ["i64", "i32"],
                f"Loop i = 0..n-1 accumulating i64 state via (acc {v64} (base + i*{s_s})): return final i64.",
                [
                    "i64_const_0",
                    "local_set_2",
                    "i32_const_0",
                    "local_set_3",
                    *_while_blk(
                        ["local_get_3", "local_get_0", "i32_lt_s"],
                        [
                            "local_get_2",
                            "local_get_1",
                            "local_get_3",
                            c_s,
                            "i32_mul",
                            "i64_extend_i32_s",
                            "i64_add",
                            op64,
                            "local_set_2",
                            "local_get_3",
                            "i32_const_1",
                            "i32_add",
                            "local_set_3",
                        ],
                    ),
                    "local_get_2",
                    "return",
                ],
                False,
                [],
                [],
            )
        )

    # Extended typed_f32 (clamp, abs/neg, bilinear, comparisons, conditional branches)
    for (op1, v1), (op2, v2), (fc1, fs1), (fc2, fs2) in itertools.product(
        f_ops,
        f_ops[:3],
        [("f32_const_0", "0.0"), ("f32_const_1", "1.0")],
        [("f32_const_0", "0.0"), ("f32_const_1", "1.0")],
    ):
        cands.append(
            (
                "typed_f32",
                ["f32", "f32"],
                "f32",
                [],
                f"Compute |a| {v1} (|b| + {fs1}), then {v2} {fs2} if a < b else max(a, b).",
                [
                    "local_get_0",
                    "local_get_1",
                    "f32_lt",
                    "if_f32",
                    "local_get_0",
                    "f32_abs",
                    "local_get_1",
                    "f32_abs",
                    fc1,
                    "f32_add",
                    op1,
                    fc2,
                    op2,
                    "else",
                    "local_get_0",
                    "local_get_1",
                    "local_get_0",
                    "local_get_1",
                    "f32_gt",
                    "select",
                    "end",
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "typed_f32",
                ["f32", "f32", "f32", "f32"],
                "f32",
                [],
                f"Evaluate 4-arg float formula ((a {v1} {fs1}) {v2} b) + (c {v1} (d + {fs2})).",
                [
                    "local_get_0",
                    fc1,
                    op1,
                    "local_get_1",
                    op2,
                    "local_get_2",
                    "local_get_3",
                    fc2,
                    "f32_add",
                    op1,
                    "f32_add",
                    "return",
                ],
                False,
                [],
                [],
            )
        )
    for (op1, v1), (op2, v2), (fc, fs), cmpf in itertools.product(
        f_ops,
        f_ops,
        [("f32_const_0", "0.0"), ("f32_const_1", "1.0")],
        [("f32_gt", ">"), ("f32_lt", "<")],
    ):
        cands.append(
            (
                "typed_f32",
                ["f32", "f32", "f32"],
                "f32",
                [],
                f"Compute clamp/select float formula: if (a {cmpf[1]} b) return (a {v1} c) {v2} {fs} else (b {v1} c).",
                [
                    "local_get_0",
                    "local_get_2",
                    op1,
                    fc,
                    op2,
                    "local_get_1",
                    "local_get_2",
                    op1,
                    "local_get_0",
                    "local_get_1",
                    cmpf[0],
                    "select",
                    "return",
                ],
                False,
                [],
                [],
            )
        )
        cands.append(
            (
                "typed_f32",
                ["f32", "f32"],
                "f32",
                [],
                f"Evaluate float combination |(x {v1} {fs})| {v2} neg(y).",
                [
                    "local_get_0",
                    fc,
                    op1,
                    "f32_abs",
                    "local_get_1",
                    "f32_neg",
                    op2,
                    "return",
                ],
                False,
                [],
                [],
            )
        )


def _add_loop_and_long_candidates(
    cands: list[
        tuple[
            str,
            list[str],
            str,
            list[str],
            str,
            list[str],
            bool,
            list[dict[str, Any]],
            list[dict[str, Any]],
        ]
    ],
) -> None:
    consts = [
        ("i32_const_1", "1"),
        ("i32_const_2", "2"),
        ("i32_const_3", "3"),
        ("i32_const_5", "5"),
        ("i32_const_8", "8"),
        ("i32_const_10", "10"),
        ("i32_const_255", "255"),
    ]
    steps = [("i32_const_1", "1"), ("i32_const_2", "2"), ("i32_const_3", "3")]

    # A. Clean canonical single-loop algorithms (20..45 tokens): sum, squares, filtered counts, bit-scan
    for (c1, s1), (step_c, step_s), start_val in itertools.product(consts[1:], steps, ["0", "1"]):
        init_c = "i32_const_0" if start_val == "0" else "i32_const_1"
        for op, verb in [("i32_add", "sum"), ("i32_xor", "XOR reduce")]:
            # Sum/XOR transformed term (i*c1 + step) over i = start..n
            toks_s = [
                "i32_const_0",
                "local_set_1",
                init_c,
                "local_set_2",
                *_while_blk(
                    ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                    [
                        "local_get_1",
                        "local_get_2",
                        c1,
                        "i32_mul",
                        step_c,
                        "i32_add",
                        op,
                        "local_set_1",
                        "local_get_2",
                        step_c,
                        "i32_add",
                        "local_set_2",
                    ],
                ),
                "local_get_1",
                "return",
            ]
            cands.append(
                (
                    "loop_i32",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    f"Iteratively {verb} (i * {s1} + {step_s}) for i from {start_val} to n stepping by {step_s}.",
                    toks_s,
                    False,
                    [],
                    [],
                )
            )
            # Conditional remainder loop: accumulate term if (i % c1) == 0
            toks_cond = [
                "i32_const_0",
                "local_set_1",
                init_c,
                "local_set_2",
                *_while_blk(
                    ["local_get_2", "local_get_0", "i32_lt_s"],
                    [
                        *_if_void_blk(
                            ["local_get_2", c1, "i32_rem_u", "i32_eqz"],
                            [
                                "local_get_1",
                                "local_get_2",
                                "i32_const_1",
                                "i32_add",
                                op,
                                "local_set_1",
                            ],
                        ),
                        "local_get_2",
                        step_c,
                        "i32_add",
                        "local_set_2",
                    ],
                ),
                "local_get_1",
                "return",
            ]
            cands.append(
                (
                    "loop_i32",
                    ["i32"],
                    "i32",
                    ["i32", "i32"],
                    f"Loop i from {start_val} up to n-1 step {step_s}: when (i mod {s1}) == 0, {verb} (i + 1).",
                    toks_cond,
                    False,
                    [],
                    [],
                )
            )

    # B. Iterative two-arg & recurrence loops (26..48 tokens)
    for (c1, s1), (mod_c, mod_s), op2 in itertools.product(
        consts[1:6],
        [("i32_const_10", "10"), ("i32_const_255", "255"), ("i32_const_3", "3")],
        ["i32_add", "i32_xor"],
    ):
        v2 = "plus" if op2 == "i32_add" else "XOR"
        toks_rec2 = [
            "i32_const_1",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    c1,
                    "i32_mul",
                    "local_get_2",
                    op2,
                    mod_c,
                    "i32_rem_u",
                    "local_set_4",
                    "local_get_2",
                    "local_set_1",
                    "local_get_4",
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        cands.append(
            (
                "loop_i32",
                ["i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                f"Compute n-th state of modular recurrence (x, y) -> (y, (x*{s1} {v2} y) mod {mod_s}) starting at (1, 1).",
                toks_rec2,
                False,
                [],
                [],
            )
        )

    # C. Long 50..112-token nested 2D loops & multi-phase sequential loops (all 6 locals / vocab 105)
    for (c1, s1), (mod_c, mod_s), (cmp_op, cmp_s), (inner_op, inner_s) in itertools.product(
        [("i32_const_2", "2"), ("i32_const_3", "3"), ("i32_const_5", "5"), ("i32_const_8", "8")],
        [("i32_const_3", "3"), ("i32_const_10", "10"), ("i32_const_255", "255")],
        [("i32_eq", "equals"), ("i32_gt_s", "exceeds"), ("i32_lt_s", "is below")],
        [("i32_add", "plus"), ("i32_xor", "XOR")],
    ):
        # Nested 2D rectangular loop (rows=0, cols=1), locals [2=acc, 3=i, 4=j, 5=cell]
        toks_nest = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_0", "i32_lt_s"],
                [
                    "i32_const_0",
                    "local_set_4",
                    *_while_blk(
                        ["local_get_4", "local_get_1", "i32_lt_s"],
                        [
                            "local_get_3",
                            c1,
                            "i32_mul",
                            "local_get_4",
                            inner_op,
                            mod_c,
                            "i32_rem_u",
                            "local_set_5",
                            *_if_void_blk(
                                ["local_get_5", "i32_const_1", cmp_op],
                                [
                                    "local_get_2",
                                    "local_get_5",
                                    "i32_const_1",
                                    "i32_add",
                                    "i32_add",
                                    "local_set_2",
                                ],
                            ),
                            "local_get_4",
                            "i32_const_1",
                            "i32_add",
                            "local_set_4",
                        ],
                    ),
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        cands.append(
            (
                "loop_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                f"Over nested indices 0<=i<a, 0<=j<b evaluate cell = (i*{s1} {inner_s} j) mod {mod_s}; "
                f"if cell {cmp_s} 1 add (cell + 1) to sum.",
                toks_nest,
                False,
                [],
                [],
            )
        )

        # Triangular nested loop 0<=i<n, 0<=j<=i (~53..62 tokens)
        toks_tri = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "i32_const_0",
                    "local_set_3",
                    *_while_blk(
                        ["local_get_3", "local_get_2", "i32_gt_s", "i32_eqz"],
                        [
                            "local_get_2",
                            "local_get_3",
                            inner_op,
                            mod_c,
                            "i32_rem_u",
                            "local_set_4",
                            *_if_void_blk(
                                ["local_get_4", "i32_const_1", cmp_op],
                                [
                                    "local_get_1",
                                    "local_get_4",
                                    c1,
                                    "i32_add",
                                    "i32_add",
                                    "local_set_1",
                                ],
                            ),
                            "local_get_3",
                            "i32_const_1",
                            "i32_add",
                            "local_set_3",
                        ],
                    ),
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ]
        cands.append(
            (
                "loop_i32",
                ["i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                f"Triangular double loop 0<=i<n, 0<=j<=i: set cell = (i {inner_s} j) mod {mod_s}; "
                f"whenever cell {cmp_s} 1, accumulate cell + {s1}.",
                toks_tri,
                False,
                [],
                [],
            )
        )

    # D. 3-phase and 4-phase sequential loops (70..108 tokens)
    for (c1, s1), (c2, s2), (c3, s3), step2 in itertools.product(
        [("i32_const_3", "3"), ("i32_const_10", "10"), ("i32_const_255", "255")],
        [("i32_const_2", "2"), ("i32_const_5", "5"), ("i32_const_8", "8")],
        [("i32_const_3", "3"), ("i32_const_10", "10"), ("i32_const_16", "16")],
        [("i32_const_1", "1"), ("i32_const_2", "2")],
    ):
        toks_4phase = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_0", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_3",
                    c1,
                    "i32_rem_u",
                    "i32_add",
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "i32_const_0",
            "local_set_4",
            *_while_blk(
                ["local_get_4", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_4",
                    c2,
                    "i32_mul",
                    c3,
                    "i32_xor",
                    "i32_add",
                    "local_set_2",
                    "local_get_4",
                    step2[0],
                    "i32_add",
                    "local_set_4",
                ],
            ),
            "i32_const_0",
            "local_set_5",
            *_while_blk(
                ["local_get_5", "local_get_0", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_5",
                    "i32_const_255",
                    "i32_and",
                    "i32_xor",
                    "local_set_2",
                    "local_get_5",
                    "i32_const_2",
                    "i32_add",
                    "local_set_5",
                ],
            ),
            "local_get_2",
            "return",
        ]
        cands.append(
            (
                "loop_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                f"Three-phase sequential loop on (a, b): add (i mod {s1}) for i<a, add ((j*{s2}) ^ {s3}) step {step2[1]} "
                f"for j<b, then XOR (k & 255) for even k<a.",
                toks_4phase,
                False,
                [],
                [],
            )
        )

    # E. Truly deep 4-phase & 3-state recurrence loops (75..106 tokens) covering pos 70..106
    for (c1, s1), (c2, s2), (mod_c, mod_s), op_a in itertools.product(
        [("i32_const_2", "2"), ("i32_const_3", "3"), ("i32_const_5", "5")],
        [("i32_const_3", "3"), ("i32_const_8", "8"), ("i32_const_10", "10")],
        [("i32_const_10", "10"), ("i32_const_255", "255")],
        ["i32_add", "i32_xor"],
    ):
        va = "add" if op_a == "i32_add" else "XOR"
        toks_deep4 = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_0", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_3",
                    c1,
                    "i32_mul",
                    mod_c,
                    "i32_rem_u",
                    op_a,
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "i32_const_0",
            "local_set_4",
            *_while_blk(
                ["local_get_4", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_4",
                    c2,
                    "i32_add",
                    "i32_const_255",
                    "i32_and",
                    "i32_add",
                    "local_set_2",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                ],
            ),
            "i32_const_0",
            "local_set_5",
            *_while_blk(
                ["local_get_5", "local_get_0", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_5",
                    "i32_const_3",
                    "i32_rem_u",
                    op_a,
                    "local_set_2",
                    "local_get_5",
                    "i32_const_2",
                    "i32_add",
                    "local_set_5",
                ],
            ),
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    *_if_void_blk(
                        ["local_get_3", "i32_const_1", "i32_and"],
                        ["local_get_2", "local_get_3", "i32_add", "local_set_2"],
                    ),
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        cands.append(
            (
                "loop_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                f"Four-stage iterative pass on (a, b): {va} (i*{s1} mod {mod_s}) for i<a, add ((j+{s2})&255) for j<b, "
                f"{va} (k mod 3) step 2 for k<a, then add odd indices m<b.",
                toks_deep4,
                False,
                [],
                [],
            )
        )
        # 3-state DP recurrence with conditional boost (55..75 tokens)
        toks_dp3 = [
            "i32_const_1",
            "local_set_1",
            "i32_const_2",
            "local_set_2",
            "i32_const_3",
            "local_set_3",
            "i32_const_0",
            "local_set_4",
            *_while_blk(
                ["local_get_4", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    c1,
                    "i32_add",
                    "local_get_2",
                    op_a,
                    "local_get_3",
                    "i32_add",
                    mod_c,
                    "i32_rem_u",
                    "local_set_5",
                    "local_get_2",
                    "local_set_1",
                    "local_get_3",
                    "local_set_2",
                    "local_get_5",
                    "local_set_3",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                ],
            ),
            "local_get_3",
            "return",
        ]
        cands.append(
            (
                "loop_i32",
                ["i32"],
                "i32",
                ["i32", "i32", "i32", "i32", "i32"],
                f"Compute n-th step of 3-state DP recurrence initialized at (1, 2, 3) with "
                f"next = (((s0 + {s1}) {va} s1) + s2) mod {mod_s}.",
                toks_dp3,
                False,
                [],
                [],
            )
        )

    # F. Parametric long 2-phase & nested modular-stride loops (56..102 tokens)
    for (m1, s1), (m2, s2), (step1_c, step1_s), op_b in itertools.product(
        [("i32_const_2", "2"), ("i32_const_3", "3"), ("i32_const_5", "5"), ("i32_const_10", "10")],
        [
            ("i32_const_3", "3"),
            ("i32_const_8", "8"),
            ("i32_const_16", "16"),
            ("i32_const_255", "255"),
        ],
        [("i32_const_1", "1"), ("i32_const_2", "2"), ("i32_const_3", "3")],
        ["i32_add", "i32_xor", "i32_or"],
    ):
        vb = "add" if op_b == "i32_add" else ("XOR" if op_b == "i32_xor" else "OR")
        toks_dual = [
            "i32_const_0",
            "local_set_2",
            "i32_const_1",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_3",
                    m1,
                    "i32_rem_u",
                    "local_set_4",
                    *_if_void_blk(
                        ["local_get_4", "i32_const_0", "i32_gt_s"],
                        [
                            "local_get_2",
                            "local_get_4",
                            s_mult := m2,
                            "i32_mul",
                            op_b,
                            "local_set_2",
                        ],
                    ),
                    "local_get_3",
                    step1_c,
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "i32_const_0",
            "local_set_5",
            *_while_blk(
                ["local_get_5", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_5",
                    s_mult,
                    "i32_rem_u",
                    "i32_const_1",
                    "i32_add",
                    "i32_add",
                    "local_set_2",
                    "local_get_5",
                    "i32_const_1",
                    "i32_add",
                    "local_set_5",
                ],
            ),
            "local_get_2",
            "return",
        ]
        cands.append(
            (
                "loop_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                f"Two-stage parameterized loop (a, b): step i=1..a by {step1_s} when r=(i mod {s1})>0 combine {vb} (r*{s2}), "
                f"then over j=0..b-1 add ((j mod {s2}) + 1).",
                toks_dual,
                False,
                [],
                [],
            )
        )


def _add_memory_and_comp_candidates(
    cands: list[
        tuple[
            str,
            list[str],
            str,
            list[str],
            str,
            list[str],
            bool,
            list[dict[str, Any]],
            list[dict[str, Any]],
        ]
    ],
) -> None:
    # 1. Linear-memory u8 scan & in-place transform loops (ptr=0, len=1)
    for (op_acc, v_acc), (c_t, s_t), (c_m, s_m), mutate in itertools.product(
        [("i32_add", "sum"), ("i32_xor", "XOR checksum")],
        [
            ("i32_const_3", "3"),
            ("i32_const_10", "10"),
            ("i32_const_16", "16"),
            ("i32_const_255", "255"),
        ],
        [("i32_const_1", "1"), ("i32_const_3", "3"), ("i32_const_255", "255")],
        [False, True],
    ):
        if mutate:
            toks_u8 = [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                *_while_blk(
                    ["local_get_3", "local_get_1", "i32_lt_s"],
                    [
                        "local_get_0",
                        "local_get_3",
                        "i32_add",
                        "i32_load8_u_0",
                        "local_set_4",
                        *_if_void_blk(
                            ["local_get_4", c_t, "i32_lt_s"],
                            [
                                "local_get_0",
                                "local_get_3",
                                "i32_add",
                                "local_get_4",
                                c_m,
                                "i32_xor",
                                "i32_store8_0",
                                "local_get_2",
                                "i32_const_1",
                                "i32_add",
                                "local_set_2",
                            ],
                        ),
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_2",
                "return",
            ]
            pr_u8 = (
                f"In-place u8 slice transform (ptr, len): for bytes < {s_t}, overwrite byte with (b ^ {s_m}) "
                f"and return modified byte count."
            )
        else:
            toks_u8 = [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                *_while_blk(
                    ["local_get_3", "local_get_1", "i32_lt_s"],
                    [
                        "local_get_0",
                        "local_get_3",
                        "i32_add",
                        "i32_load8_u_0",
                        c_m,
                        "i32_and",
                        "local_set_4",
                        "local_get_2",
                        "local_get_4",
                        c_t,
                        "i32_add",
                        op_acc,
                        "local_set_2",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_2",
                "return",
            ]
            pr_u8 = f"Scan u8 byte slice (ptr, len) and {v_acc} ((byte & {s_m}) + {s_t}) across all elements."
        cands.append(
            (
                "memory_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                pr_u8,
                toks_u8,
                True,
                [],
                [],
            )
        )

    # 2. Linear-memory i32 & i64 array scan / mutate / 2-pointer loops
    for (op_acc, v_acc), (c_t, s_t), mutate in itertools.product(
        [("i32_add", "sum"), ("i32_xor", "XOR")],
        [("i32_const_0", "0"), ("i32_const_2", "2"), ("i32_const_3", "3"), ("i32_const_10", "10")],
        [False, True],
    ):
        if mutate:
            toks_i32_arr = [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                *_while_blk(
                    ["local_get_3", "local_get_1", "i32_lt_s"],
                    [
                        "local_get_0",
                        "local_get_3",
                        "i32_const_2",
                        "i32_shl",
                        "i32_add",
                        "i32_load_0",
                        c_t,
                        "i32_add",
                        "local_set_4",
                        "local_get_0",
                        "local_get_3",
                        "i32_const_2",
                        "i32_shl",
                        "i32_add",
                        "local_get_4",
                        "i32_store_0",
                        "local_get_2",
                        "local_get_4",
                        op_acc,
                        "local_set_2",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_2",
                "return",
            ]
            pr_arr = f"Mutate i32 array (ptr, len) in place adding {s_t} to each element and return {v_acc} of updated array."
        else:
            toks_i32_arr = [
                "i32_const_0",
                "local_set_2",
                "i32_const_0",
                "local_set_3",
                *_while_blk(
                    ["local_get_3", "local_get_1", "i32_lt_s"],
                    [
                        "local_get_0",
                        "local_get_3",
                        "i32_const_2",
                        "i32_shl",
                        "i32_add",
                        "i32_load_0",
                        "local_set_4",
                        *_if_void_blk(
                            ["local_get_4", c_t, "i32_gt_s"],
                            ["local_get_2", "local_get_4", op_acc, "local_set_2"],
                        ),
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_2",
                "return",
            ]
            pr_arr = (
                f"Iterate i32 array (ptr, len) and {v_acc} elements strictly greater than {s_t}."
            )
        cands.append(
            (
                "memory_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32", "i32"],
                pr_arr,
                toks_i32_arr,
                True,
                [],
                [],
            )
        )

        # 2-pointer i32 array operation (ptr_a=0, ptr_b=1, len=2, acc=3, i=4, tmp=5)
        toks_2ptr = [
            "i32_const_0",
            "local_set_3",
            "i32_const_0",
            "local_set_4",
            *_while_blk(
                ["local_get_4", "local_get_2", "i32_lt_s"],
                [
                    "local_get_3",
                    "local_get_0",
                    "local_get_4",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    "local_get_1",
                    "local_get_4",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    op_acc,
                    "i32_const_1",
                    "i32_add",
                    c_t,
                    "i32_xor",
                    "i32_add",
                    "local_set_3",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                ],
            ),
            "local_get_3",
            "return",
        ]
        cands.append(
            (
                "memory_i32",
                ["i32", "i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                f"Two-pointer i32 scan (ptr_a, ptr_b, len): sum (((a[i] {v_acc} b[i]) + 1) ^ {s_t}) over all i.",
                toks_2ptr,
                True,
                [],
                [],
            )
        )

    # 3. i64 linear-memory array scan (ptr=0, len=1 -> i64 result)
    for op64, v64 in [("i64_add", "sum"), ("i64_xor", "XOR accumulate")]:
        toks_i64_arr = [
            "i64_const_0",
            "local_set_3",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_1", "i32_lt_s"],
                [
                    "local_get_3",
                    "local_get_0",
                    "local_get_2",
                    "i32_const_3",
                    "i32_shl",
                    "i32_add",
                    "i64_load_0",
                    op64,
                    "local_set_3",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_3",
            "return",
        ]
        cands.append(
            (
                "memory_i32",
                ["i32", "i32"],
                "i64",
                ["i32", "i64"],
                f"Scan 64-bit i64 array in linear memory (ptr, len) and {v64} all elements.",
                toks_i64_arr,
                True,
                [],
                [],
            )
        )

    # 4. Compositional DAG & call_local/call_import loops
    h_un = {"params": ["i32"], "results": ["i32"]}
    h_bin = {"params": ["i32", "i32"], "results": ["i32"]}
    imp_un = {"module": "std.bits", "name": "popcnt", "params": 1, "result": "i32"}
    imp_bin = {"module": "std.math", "name": "gcd", "params": 2, "result": "i32"}

    for (cn, cs), (op, verb) in itertools.product(
        [("i32_const_1", "1"), ("i32_const_2", "2"), ("i32_const_3", "3"), ("i32_const_10", "10")],
        [("i32_add", "sum"), ("i32_xor", "XOR")],
    ):
        # Loop calling unary local helper0(i) and accumulating
        toks_hlp_loop = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    cn,
                    "i32_add",
                    "call_local_0",
                    op,
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ]
        cands.append(
            (
                "loop_i32",
                ["i32"],
                "i32",
                ["i32", "i32"],
                f"Loop i = 0..n-1 and {verb} local helper0(i + {cs}).",
                toks_hlp_loop,
                False,
                [h_un],
                [],
            )
        )
        # Filter loop with helper1 predicate & helper0 map
        toks_flt_loop = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    *_if_void_blk(
                        ["local_get_2", "call_local_1", cn, "i32_and"],
                        ["local_get_1", "local_get_2", "call_local_0", op, "local_set_1"],
                    ),
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ]
        cands.append(
            (
                "loop_i32",
                ["i32"],
                "i32",
                ["i32", "i32"],
                f"For i in 0..n-1, whenever (helper1(i) & {cs}) != 0 accumulate {verb} helper0(i).",
                toks_flt_loop,
                False,
                [h_un, h_un],
                [],
            )
        )
        # Loop calling binary host import0(a, i + cs)
        toks_imp_loop = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    cn,
                    "i32_add",
                    "call_import_0",
                    op,
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        cands.append(
            (
                "loop_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32"],
                f"Over loop index i = 0..b-1, invoke binary host import0(a, i + {cs}) and {verb} results.",
                toks_imp_loop,
                False,
                [],
                [imp_bin],
            )
        )
        # Loop calling unary host import0(i + cs) -> local helper0 -> acc
        toks_imp_hlp = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    cn,
                    "i32_add",
                    "call_import_0",
                    "call_local_0",
                    op,
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ]
        cands.append(
            (
                "loop_i32",
                ["i32"],
                "i32",
                ["i32", "i32"],
                f"Loop i = 0..n-1 applying host import0(i + {cs}) then helper0, accumulating via {verb}.",
                toks_imp_hlp,
                False,
                [h_un],
                [imp_un],
            )
        )
        # Binary helper DAG + threshold branch
        cands.append(
            (
                "i32_core",
                ["i32", "i32"],
                "i32",
                [],
                f"If helper0(a, b) > {cs} return helper1(a, b) {verb} {cs} else helper0(b, a).",
                [
                    "local_get_0",
                    "local_get_1",
                    "call_local_0",
                    cn,
                    "i32_gt_s",
                    "if_i32",
                    "local_get_0",
                    "local_get_1",
                    "call_local_1",
                    cn,
                    op,
                    "else",
                    "local_get_1",
                    "local_get_0",
                    "call_local_0",
                    "end",
                    "return",
                ],
                False,
                [h_bin, h_bin],
                [],
            )
        )

    # Extended memory_i32: two-pass long slice scan+mutate (55..82 tokens) & weighted array dot/filter
    for (c_t, s_t), (c_m, s_m), (op_a, v_a) in itertools.product(
        [("i32_const_3", "3"), ("i32_const_5", "5"), ("i32_const_10", "10")],
        [("i32_const_10", "10"), ("i32_const_16", "16"), ("i32_const_255", "255")],
        [("i32_add", "sum"), ("i32_xor", "XOR")],
    ):
        # Two-pass u8 normalize then weighted reduction (62..74 tokens)
        toks_u8_long = [
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    c_m,
                    "i32_and",
                    c_t,
                    "i32_add",
                    "i32_const_255",
                    "i32_and",
                    "i32_store8_0",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_4",
            *_while_blk(
                ["local_get_4", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    "local_get_4",
                    "i32_add",
                    "i32_load8_u_0",
                    op_a,
                    "local_set_2",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                ],
            ),
            "local_get_2",
            "return",
        ]
        cands.append(
            (
                "memory_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                f"Two-pass u8 slice (ptr, len): first replace each byte b with ((b & {s_m}) + {s_t}) & 255 in place, "
                f"then return {v_a} of updated bytes.",
                toks_u8_long,
                True,
                [],
                [],
            )
        )
        # i32 conditional max/count/weighted index scan (40..58 tokens)
        toks_i32_w = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    "local_set_4",
                    "local_get_2",
                    "local_get_4",
                    c_m,
                    "i32_rem_u",
                    "local_get_3",
                    c_t,
                    "i32_mul",
                    op_a,
                    op_a,
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        cands.append(
            (
                "memory_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                f"Scan i32 array (ptr, len) and {v_a} ((arr[i] mod {s_m}) {v_a} i*{s_t}) across all elements.",
                toks_i32_w,
                True,
                [],
                [],
            )
        )

    # Parametric i32 & u8 slice filter+transform matrix (~240+ unique memory_i32 kernels, up to ~74 tok)
    mem_consts = [
        ("i32_const_1", "1"),
        ("i32_const_2", "2"),
        ("i32_const_3", "3"),
        ("i32_const_5", "5"),
        ("i32_const_8", "8"),
        ("i32_const_10", "10"),
        ("i32_const_16", "16"),
    ]
    for (ct, st), (cm, sm), (op_a, v_a), (cmp_o, cmp_v) in itertools.product(
        mem_consts[:5],
        mem_consts[2:],
        [("i32_add", "sum"), ("i32_xor", "XOR")],
        [("i32_gt_s", ">"), ("i32_lt_s", "<"), ("i32_eq", "==")],
    ):
        toks_slice_flt = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "local_set_4",
                    *_if_void_blk(
                        ["local_get_4", cm, "i32_rem_u", ct, cmp_o],
                        [
                            "local_get_2",
                            "local_get_4",
                            op_a,
                            "local_set_2",
                        ],
                    ),
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        cands.append(
            (
                "memory_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                f"Scan unsigned byte slice (ptr, len) and {v_a} bytes b where (b mod {sm}) {cmp_v} {st}.",
                toks_slice_flt,
                True,
                [],
                [],
            )
        )
        # Long 56-token in-place i32 array scale+clamp+accumulate loop
        toks_arr_long = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    "local_set_4",
                    *_if_void_blk(
                        ["local_get_4", ct, cmp_o],
                        [
                            "local_get_0",
                            "local_get_3",
                            "i32_const_2",
                            "i32_shl",
                            "i32_add",
                            "local_get_4",
                            cm,
                            "i32_xor",
                            "i32_store_0",
                        ],
                    ),
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    op_a,
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        cands.append(
            (
                "memory_i32",
                ["i32", "i32"],
                "i32",
                ["i32", "i32", "i32"],
                f"In-place i32 array update (ptr, len): when arr[i] {cmp_v} {st} XOR element with {sm}, "
                f"then {v_a} all resulting elements.",
                toks_arr_long,
                True,
                [],
                [],
            )
        )


def build_algorithmic_and_long_corpus(
    binary: Path,
    forbidden_prompts: set[str],
    forbidden_tokens: set[tuple[str, ...]],
    *,
    seed: int = 8080,
) -> dict[str, list[dict[str, Any]]]:
    """Build MaskOracle-certified leak-free algorithmic, typed, loop, slice, and comp training pool."""
    cands: list[
        tuple[
            str,
            list[str],
            str,
            list[str],
            str,
            list[str],
            bool,
            list[dict[str, Any]],
            list[dict[str, Any]],
        ]
    ] = []
    _add_i32_core_candidates(cands)
    _add_typed_i64_f32_candidates(cands)
    _add_loop_and_long_candidates(cands)
    _add_memory_and_comp_candidates(cands)

    rng = random.Random(seed)
    rng.shuffle(cands)
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CAT_TO_SIG}
    seen_prompts: set[str] = set()
    seen_toks: set[tuple[str, ...]] = set()

    with MaskOracle(binary=binary, max_body_tokens=ALGO_MAX_SEQ_LEN, max_control_depth=6) as oracle:
        for cat, ptypes, rtype, locs, prompt, toks, allow_mem, helpers, imports in cands:
            pl = prompt.strip().lower()
            tt = tuple(toks)
            if pl in forbidden_prompts or pl in seen_prompts:
                continue
            if tt in forbidden_tokens or tt in seen_toks:
                continue
            if len(toks) > ALGO_MAX_SEQ_LEN or not all(t in TYPED_NAME_TO_ID for t in toks):
                continue
            if not _verify_candidate(
                oracle,
                toks,
                param_types=ptypes,
                result_type=rtype,
                locs=locs,
                allow_memory=allow_mem,
                helpers=helpers,
                imports=imports,
            ):
                continue
            seen_prompts.add(pl)
            seen_toks.add(tt)
            by_cat[cat].append(
                {
                    "category": cat,
                    "sig_id": CAT_TO_SIG[cat],
                    "prompt": prompt,
                    "tok_names": toks,
                    "param_types": ptypes,
                    "result_type": rtype,
                    "has_memory": allow_mem,
                    "ids": [TYPED_NAME_TO_ID[t] for t in toks],
                }
            )
    return by_cat


def main() -> None:
    bench_algo = json.loads(
        (ROOT / "benchmarks" / "algo_bench_v1" / "suite.json").read_text(encoding="utf-8")
    )
    f_prompts = {str(t["prompt"]).strip().lower() for t in bench_algo["tasks"]}
    f_toks = {tuple(t["ref_tokens"]) for t in bench_algo["tasks"]}
    by_cat = build_algorithmic_and_long_corpus(
        ROOT / "target" / "release" / "manifold", f_prompts, f_toks
    )
    counts = {k: len(v) for k, v in by_cat.items()}
    all_rows = [r for lst in by_cat.values() for r in lst]
    long_n = sum(1 for r in all_rows if len(r["ids"]) > 48)
    max_len = max((len(r["ids"]) for r in all_rows), default=0)
    print(
        f"Certified algorithmic corpus: total={len(all_rows)}, cats={counts}, long>48={long_n}, max_len={max_len}"
    )


if __name__ == "__main__":
    main()
