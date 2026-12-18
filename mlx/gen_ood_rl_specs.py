#!/usr/bin/env python3
"""Fresh OOD Wasmtime twin-oracle RL spec generator (`v11`).

Generates ~2,400 verified 12-case twin specifications targeting `AlgoBench_v1`'s hard
capabilities (`multi_loop_long`, `iter_loops_classic`, `mbpp_bitwise_math`,
`slice_mem_loops`, `comp_dag`) with diverse natural-language styles disjoint from
the 5 evaluation suites and from `distilled_rust_wasm_v10.jsonl` SFT prompts.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from distill_rust_wasm_corpus import (  # noqa: E402
    _load_all_eval_exclusions,
    _probe_cases_for_sig,
    _run_wasm_cases,
    _typed_sig_id,
    _verify_tokens_with_oracle,
    _while_blk,
)
from train_typed_v2 import TYPED_NAME_TO_ID, _canonical_behavior_digest  # noqa: E402
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402

MAX_SEQ_LEN = 128
MAX_CONTROL_DEPTH = 6


def _style_prompt(kind: str, body: str, sig: str, idx: int) -> str:
    """Vary phrasing cleanly across docstring, imperative, signature, and summary styles."""
    variant = idx % 4
    if variant == 0:
        return f"Task ({kind}): {body}"
    if variant == 1:
        return f"Write Wasm logic `{sig}` that {body[0].lower() + body[1:]}"
    if variant == 2:
        return f'"""{body}"""\n{sig}'
    return f"Implement function `{sig}`: {body}"


def _build_multi_loop_long_specs(target: int) -> list[dict[str, Any]]:
    """Build >48-token two-phase sequential loops and nested (i, j) loops."""
    specs: list[dict[str, Any]] = []
    consts = [
        ("i32_const_1", "1"),
        ("i32_const_2", "2"),
        ("i32_const_3", "3"),
        ("i32_const_4", "4"),
        ("i32_const_8", "8"),
        ("i32_const_10", "10"),
        ("i32_const_16", "16"),
    ]
    ops = [
        ("i32_add", "+", "sum"),
        ("i32_xor", "^", "XOR"),
        ("i32_sub", "-", "subtract"),
    ]

    idx = 0
    # 1. Nested triangular / rectangular 2D loop (p=1, l=4): acc1=local_1, i=local_2, j=local_3, acc2=local_4
    for (c1n, c1s), (c2n, c2s), (op1, s1, _), (op2, s2, _) in itertools.product(
        consts, consts[:5], ops, ops[:2]
    ):
        toks_tri = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_4",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "i32_const_0",
                    "local_set_3",
                    *_while_blk(
                        [
                            "local_get_3",
                            "local_get_2",
                            "i32_const_1",
                            "i32_add",
                            "i32_lt_s",
                        ],
                        [
                            "local_get_1",
                            "local_get_2",
                            c1n,
                            op1,
                            "local_get_3",
                            c2n,
                            op2,
                            "i32_xor",
                            "i32_add",
                            "local_set_1",
                            "local_get_4",
                            "local_get_2",
                            "local_get_3",
                            "i32_add",
                            c2n,
                            "i32_mul",
                            "i32_xor",
                            "local_set_4",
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
            "local_get_4",
            "i32_add",
            "return",
        ]
        if 49 <= len(toks_tri) <= MAX_SEQ_LEN:
            desc = (
                f"over 0 <= j <= i < n updates acc1 += ((i {s1} {c1s}) ^ (j {s2} {c2s})) "
                f"and acc2 ^= ((i + j) * {c2s}), returning acc1 + acc2."
            )
            specs.append(
                {
                    "family": "multi_loop_long",
                    "category": "loop_i32",
                    "param_types": ["i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32", "i32"],
                    "has_memory": False,
                    "helpers": [],
                    "imports": [],
                    "tok_names": toks_tri,
                    "prompt": _style_prompt("nested_loop", desc, "fn(n: i32) -> i32", idx),
                }
            )
            idx += 1

    # 2. Two-phase dual-acc sequential loop (p=1, l=3): acc1=local_1, i=local_2, acc2=local_3
    for (c1n, c1s), (c2n, c2s), (op1, s1, _), (op2, s2, _) in itertools.product(
        consts[:6], consts[:5], ops, ops
    ):
        toks_two_phase = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_3",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    c1n,
                    op1,
                    "i32_add",
                    "local_set_1",
                    "local_get_3",
                    "local_get_2",
                    c2n,
                    "i32_add",
                    "i32_xor",
                    "local_set_3",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    c2n,
                    "i32_mul",
                    op2,
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "local_get_3",
            "i32_xor",
            "return",
        ]
        if 49 <= len(toks_two_phase) <= MAX_SEQ_LEN:
            desc = (
                f"runs two passes over 0..n-1: pass 1 updates acc1 += (i {s1} {c1s}) and "
                f"acc2 ^= (i + {c2s}), pass 2 updates acc1 = acc1 {s2} (i * {c2s}), returning acc1 ^ acc2."
            )
            specs.append(
                {
                    "family": "multi_loop_long",
                    "category": "loop_i32",
                    "param_types": ["i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32"],
                    "has_memory": False,
                    "helpers": [],
                    "imports": [],
                    "tok_names": toks_two_phase,
                    "prompt": _style_prompt("two_phase_loop", desc, "fn(n: i32) -> i32", idx),
                }
            )
            idx += 1

    # 3. Branched 2D grid loop (p=2, l=3): acc=local_2, i=local_3, j=local_4 over 0..a x 0..b
    for (c1n, c1s), (op1, s1, _), (op2, s2, _) in itertools.product(consts[:6], ops, ops[:2]):
        toks_grid = [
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
                            "local_get_4",
                            "i32_const_1",
                            "i32_and",
                            "i32_eqz",
                            "if_void",
                            "local_get_2",
                            "local_get_3",
                            c1n,
                            op1,
                            "local_get_4",
                            op2,
                            "i32_add",
                            "local_set_2",
                            "else",
                            "local_get_2",
                            "local_get_3",
                            "local_get_4",
                            c1n,
                            "i32_mul",
                            "i32_add",
                            "i32_xor",
                            "local_set_2",
                            "end",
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
        if 49 <= len(toks_grid) <= MAX_SEQ_LEN:
            desc = (
                f"loops 0<=i<a, 0<=j<b: for even j adds ((i {s1} {c1s}) {s2} j), "
                f"for odd j XORs (i + (j * {c1s}))."
            )
            specs.append(
                {
                    "family": "multi_loop_long",
                    "category": "loop_i32",
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32"],
                    "has_memory": False,
                    "helpers": [],
                    "imports": [],
                    "tok_names": toks_grid,
                    "prompt": _style_prompt("grid_loop", desc, "fn(a: i32, b: i32) -> i32", idx),
                }
            )
            idx += 1

    # 4. Parity-branched loop + second reduction pass (p=1, l=3): acc1=local_1, i=local_2, acc2=local_3
    for (c1n, c1s), (c2n, c2s), (c3n, c3s) in itertools.product(consts[:5], consts[:4], consts[:4]):
        toks_branch = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_3",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_2",
                    c3n,
                    "i32_and",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "local_get_2",
                    c1n,
                    "i32_add",
                    "i32_add",
                    "local_set_1",
                    "else",
                    "local_get_1",
                    "local_get_2",
                    c2n,
                    "i32_mul",
                    "i32_xor",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_3",
                    "local_get_2",
                    c1n,
                    "i32_xor",
                    "i32_add",
                    "local_set_3",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "local_get_3",
            "i32_xor",
            "return",
        ]
        if 49 <= len(toks_branch) <= MAX_SEQ_LEN:
            desc = (
                f"runs two loops 0..n-1: loop 1 updates acc1 += (i + {c1s}) if (i & {c3s}) == 0 "
                f"else acc1 ^= (i * {c2s}); loop 2 sums (i ^ {c1s}) into acc2; returns acc1 ^ acc2."
            )
            specs.append(
                {
                    "family": "multi_loop_long",
                    "category": "loop_i32",
                    "param_types": ["i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32"],
                    "has_memory": False,
                    "helpers": [],
                    "imports": [],
                    "tok_names": toks_branch,
                    "prompt": _style_prompt("branch_loop", desc, "fn(n: i32) -> i32", idx),
                }
            )
            idx += 1

    return specs[:target]


def _build_iter_classic_specs(target: int) -> list[dict[str, Any]]:
    """Build 19..48-token classic iterative loops across (1,1), (1,2), (1,3), (2,2)."""
    specs: list[dict[str, Any]] = []
    consts = [
        ("i32_const_1", "1"),
        ("i32_const_2", "2"),
        ("i32_const_3", "3"),
        ("i32_const_4", "4"),
        ("i32_const_8", "8"),
        ("i32_const_10", "10"),
        ("i32_const_16", "16"),
    ]
    ops = [
        ("i32_add", "+"),
        ("i32_xor", "^"),
        ("i32_mul", "*"),
        ("i32_sub", "-"),
    ]
    idx = 0
    for (cn, cs), (op, sym), (acc_op, acc_sym) in itertools.product(consts, ops, ops[:3]):
        # (1, 2): while i < n
        toks = [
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
                    op,
                    acc_op,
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
        if len(toks) <= 48:
            desc = f"iterates i from 0 to n-1 and updates acc = acc {acc_sym} (i {sym} {cs})."
            specs.append(
                {
                    "family": "iter_loops_classic",
                    "category": "loop_i32",
                    "param_types": ["i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32"],
                    "has_memory": False,
                    "helpers": [],
                    "imports": [],
                    "tok_names": toks,
                    "prompt": _style_prompt("iter_loop", desc, "fn(n: i32) -> i32", idx),
                }
            )
            idx += 1

    # Range sum/xor over a..b-1 in (2, 2): acc=local_2, i=local_3
    for (cn, cs), (op, sym), (acc_op, acc_sym) in itertools.product(consts, ops, ops[:3]):
        toks_rng = [
            "i32_const_0",
            "local_set_2",
            "local_get_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_3",
                    cn,
                    op,
                    acc_op,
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
        if len(toks_rng) <= 48:
            desc = f"accumulates acc = acc {acc_sym} (i {sym} {cs}) over integer range a <= i < b."
            specs.append(
                {
                    "family": "iter_loops_classic",
                    "category": "loop_i32",
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32"],
                    "has_memory": False,
                    "helpers": [],
                    "imports": [],
                    "tok_names": toks_rng,
                    "prompt": _style_prompt("range_loop", desc, "fn(a: i32, b: i32) -> i32", idx),
                }
            )
            idx += 1

    # Dual-state recurrence loop (1, 3): x=local_1, y=local_2, i=local_3 over 0..n
    for (c1n, c1s), (op1, s1), (op2, s2) in itertools.product(consts, ops, ops):
        toks_rec = [
            "i32_const_1",
            "local_set_1",
            c1n,
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    op1,
                    "local_get_3",
                    op2,
                    "local_set_1",
                    "local_get_2",
                    "local_get_1",
                    "i32_xor",
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_1",
            "return",
        ]
        if len(toks_rec) <= 48:
            desc = (
                f"runs n steps starting from x=1, y={c1s}, updating x=(x {s1} y) {s2} i "
                f"and y=y ^ x, returning final x."
            )
            specs.append(
                {
                    "family": "iter_loops_classic",
                    "category": "loop_i32",
                    "param_types": ["i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32", "i32"],
                    "has_memory": False,
                    "helpers": [],
                    "imports": [],
                    "tok_names": toks_rec,
                    "prompt": _style_prompt("recurrence_loop", desc, "fn(n: i32) -> i32", idx),
                }
            )
            idx += 1

    # Two-parameter weighted loop (2, 2): acc=local_2, i=local_3 over 0..a mixed with b
    for (cn, cs), (op1, s1), (op2, s2) in itertools.product(consts, ops, ops):
        toks_ab = [
            "local_get_1",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_0", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_3",
                    "local_get_1",
                    op1,
                    cn,
                    op2,
                    "i32_add",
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
        if len(toks_ab) <= 48:
            desc = f"starts acc=b and loops i=0..a-1 adding ((i {s1} b) {s2} {cs}) into acc."
            specs.append(
                {
                    "family": "iter_loops_classic",
                    "category": "loop_i32",
                    "param_types": ["i32", "i32"],
                    "result_type": "i32",
                    "locals": ["i32", "i32"],
                    "has_memory": False,
                    "helpers": [],
                    "imports": [],
                    "tok_names": toks_ab,
                    "prompt": _style_prompt("ab_loop", desc, "fn(a: i32, b: i32) -> i32", idx),
                }
            )
            idx += 1

    # Countdown step-div/sub (1, 1): x=local_0, count=local_1
    for (cn, cs), step_op in itertools.product(consts, ["i32_shr_u", "i32_sub"]):
        toks_cd = [
            "i32_const_0",
            "local_set_1",
            *_while_blk(
                ["local_get_0", cn, "i32_gt_s"],
                [
                    "local_get_1",
                    "i32_const_1",
                    "i32_add",
                    "local_set_1",
                    "local_get_0",
                    cn,
                    step_op,
                    "local_set_0",
                ],
            ),
            "local_get_1",
            "return",
        ]
        verb = f"unsigned right-shifting by {cs}" if step_op == "i32_shr_u" else f"subtracting {cs}"
        desc = f"counts iterations required to reduce n to <= {cs} by repeatedly {verb}."
        specs.append(
            {
                "family": "iter_loops_classic",
                "category": "loop_i32",
                "param_types": ["i32"],
                "result_type": "i32",
                "locals": ["i32"],
                "has_memory": False,
                "helpers": [],
                "imports": [],
                "tok_names": toks_cd,
                "prompt": _style_prompt("countdown", desc, "fn(n: i32) -> i32", idx),
            }
        )
        idx += 1

    return specs[:target]


def _build_bitwise_math_specs(target: int) -> list[dict[str, Any]]:
    """Build OOD bitwise manipulation, conditionals, and i64/f32 arithmetic specs."""
    specs: list[dict[str, Any]] = []
    consts = [
        ("i32_const_1", "1"),
        ("i32_const_2", "2"),
        ("i32_const_3", "3"),
        ("i32_const_4", "4"),
        ("i32_const_8", "8"),
        ("i32_const_16", "16"),
        ("i32_const_255", "255"),
    ]
    bit_ops = [
        ("i32_and", "bitwise AND", "&"),
        ("i32_or", "bitwise OR", "|"),
        ("i32_xor", "bitwise XOR", "^"),
    ]
    shifts = [("i32_shl", "<<"), ("i32_shr_u", ">>>"), ("i32_shr_s", ">>")]

    idx = 0
    for (c1n, c1s), (c2n, c2s), (bop, _, bsym), (sh, shsym) in itertools.product(
        consts, consts[:5], bit_ops, shifts
    ):
        toks = [
            "local_get_0",
            c1n,
            sh,
            "local_get_1",
            c2n,
            bop,
            "i32_xor",
            "return",
        ]
        desc = f"returns ((a {shsym} {c1s}) ^ (b {bsym} {c2s}))."
        specs.append(
            {
                "family": "mbpp_bitwise_math",
                "category": "i32_core",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": [],
                "has_memory": False,
                "helpers": [],
                "imports": [],
                "tok_names": toks,
                "prompt": _style_prompt("bit_combine", desc, "fn(a: i32, b: i32) -> i32", idx),
            }
        )
        idx += 1

    # Conditional threshold & select idioms
    cmps = [
        ("i32_gt_s", ">"),
        ("i32_lt_s", "<"),
        ("i32_gt_u", ">u"),
        ("i32_eq", "=="),
    ]
    for (cmp_op, csym), (c1n, c1s), (c2n, c2s), (op_t, tsym), (op_f, _, fsym) in itertools.product(
        cmps, consts[:4], consts[:4], [("i32_add", "+"), ("i32_sub", "-")], bit_ops[:2]
    ):
        toks_sel = [
            "local_get_0",
            c1n,
            op_t,
            "local_get_1",
            c2n,
            op_f,
            "local_get_0",
            "local_get_1",
            cmp_op,
            "select",
            "return",
        ]
        desc = f"selects (a {tsym} {c1s}) when (a {csym} b), otherwise (b {fsym} {c2s})."
        specs.append(
            {
                "family": "mbpp_bitwise_math",
                "category": "i32_core",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": [],
                "has_memory": False,
                "helpers": [],
                "imports": [],
                "tok_names": toks_sel,
                "prompt": _style_prompt("select_branch", desc, "fn(a: i32, b: i32) -> i32", idx),
            }
        )
        idx += 1

    # i64 and f32 scalar specs
    for op64, sym64 in [("i64_add", "+"), ("i64_sub", "-"), ("i64_xor", "^"), ("i64_mul", "*")]:
        toks_64 = [
            "local_get_0",
            "i64_const_1",
            "i64_add",
            "local_get_1",
            op64,
            "i64_const_1",
            "i64_xor",
            "return",
        ]
        desc = f"computes (((a + 1_i64) {sym64} b) ^ 1_i64) in 64-bit signed arithmetic."
        specs.append(
            {
                "family": "mbpp_bitwise_math",
                "category": "typed_i64",
                "param_types": ["i64", "i64"],
                "result_type": "i64",
                "locals": [],
                "has_memory": False,
                "helpers": [],
                "imports": [],
                "tok_names": toks_64,
                "prompt": _style_prompt("i64_math", desc, "fn(a: i64, b: i64) -> i64", idx),
            }
        )
        idx += 1

    for opf, symf in [("f32_add", "+"), ("f32_sub", "-"), ("f32_mul", "*")]:
        toks_f = ["local_get_0", "f32_abs", "local_get_1", opf, "f32_const_1", "f32_add", "return"]
        desc = f"returns (abs(a) {symf} b) + 1.0 in single-precision f32."
        specs.append(
            {
                "family": "mbpp_bitwise_math",
                "category": "typed_f32",
                "param_types": ["f32", "f32"],
                "result_type": "f32",
                "locals": [],
                "has_memory": False,
                "helpers": [],
                "imports": [],
                "tok_names": toks_f,
                "prompt": _style_prompt("f32_math", desc, "fn(a: f32, b: f32) -> f32", idx),
            }
        )
        idx += 1

    return specs[:target]


def _build_slice_mem_specs(target: int) -> list[dict[str, Any]]:
    """Build tight-local (2,2) and (2,3) byte and i32 linear-memory scan loops."""
    specs: list[dict[str, Any]] = []
    consts = [
        ("i32_const_1", "1"),
        ("i32_const_2", "2"),
        ("i32_const_4", "4"),
        ("i32_const_8", "8"),
        ("i32_const_16", "16"),
        ("i32_const_255", "255"),
    ]
    idx = 0

    # Byte slice scan over (ptr=local_0, len=local_1), acc=local_2, idx=local_3 -> (2, 2)
    for (cn, cs), (acc_op, asym), (val_op, vsym) in itertools.product(
        consts,
        [("i32_add", "+"), ("i32_xor", "^")],
        [("i32_add", "+"), ("i32_and", "&"), ("i32_xor", "^")],
    ):
        toks_u8 = [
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
                    "i32_add",
                    "i32_load8_u_0",
                    cn,
                    val_op,
                    acc_op,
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
        desc = f"scans n=len bytes at ptr and computes acc = acc {asym} ((mem_u8[ptr + i] & 0xff) {vsym} {cs})."
        specs.append(
            {
                "family": "slice_mem_loops",
                "category": "memory_i32",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32"],
                "has_memory": True,
                "helpers": [],
                "imports": [],
                "tok_names": toks_u8,
                "prompt": _style_prompt(
                    "byte_slice", desc, "fn(ptr: *const u8, len: i32) -> i32", idx
                ),
            }
        )
        idx += 1

    # Strided i32 slice scan (2, 2): ptr + i * 4
    for (cn, cs), (acc_op, asym), (val_op, vsym) in itertools.product(
        consts,
        [("i32_add", "+"), ("i32_xor", "^"), ("i32_sub", "-")],
        [("i32_add", "+"), ("i32_sub", "-"), ("i32_xor", "^"), ("i32_mul", "*")],
    ):
        toks_i32 = [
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
                    "i32_const_4",
                    "i32_mul",
                    "i32_add",
                    "i32_load_0",
                    cn,
                    val_op,
                    acc_op,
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
        desc = f"iterates i=0..len-1 over an i32 slice at ptr updating acc = acc {asym} (arr[i] {vsym} {cs})."
        specs.append(
            {
                "family": "slice_mem_loops",
                "category": "memory_i32",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32"],
                "has_memory": True,
                "helpers": [],
                "imports": [],
                "tok_names": toks_i32,
                "prompt": _style_prompt(
                    "i32_slice", desc, "fn(ptr: *const i32, len: i32) -> i32", idx
                ),
            }
        )
        idx += 1

    # Conditional i32 slice accumulation + two-pass >48-token memory loops (2, 3)
    for (cn, cs), (cmp_op, csym), (acc_op, asym) in itertools.product(
        consts,
        [("i32_gt_s", ">"), ("i32_lt_s", "<"), ("i32_eq", "==")],
        [("i32_add", "+"), ("i32_xor", "^")],
    ):
        toks_cond_i32 = [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_const_4",
                    "i32_mul",
                    "i32_add",
                    "i32_load_0",
                    "local_set_4",
                    "local_get_4",
                    cn,
                    cmp_op,
                    "if_void",
                    "local_get_2",
                    "local_get_4",
                    acc_op,
                    "local_set_2",
                    "end",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        desc = f"scans i=0..len-1 over i32 slice at ptr and applies acc {asym}= arr[i] whenever arr[i] {csym} {cs}."
        specs.append(
            {
                "family": "slice_mem_loops",
                "category": "memory_i32",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32", "i32"],
                "has_memory": True,
                "helpers": [],
                "imports": [],
                "tok_names": toks_cond_i32,
                "prompt": _style_prompt(
                    "i32_cond_slice", desc, "fn(ptr: *const i32, len: i32) -> i32", idx
                ),
            }
        )
        idx += 1

    # Byte threshold count over (ptr, len) with conditional in (2, 2)
    for (cn, cs), (cmp_op, csym), (step_c, step_s) in itertools.product(
        consts,
        [("i32_gt_s", ">"), ("i32_lt_s", "<"), ("i32_eq", "==")],
        [("i32_const_1", "1"), ("i32_const_2", "2")],
    ):
        toks_cnt = [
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
                    cn,
                    cmp_op,
                    "if_void",
                    "local_get_2",
                    step_c,
                    "i32_add",
                    "local_set_2",
                    "end",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ]
        desc = f"scans bytes in mem[ptr..ptr+len] adding {step_s} whenever byte {csym} {cs}."
        specs.append(
            {
                "family": "slice_mem_loops",
                "category": "memory_i32",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32"],
                "has_memory": True,
                "helpers": [],
                "imports": [],
                "tok_names": toks_cnt,
                "prompt": _style_prompt(
                    "byte_count", desc, "fn(ptr: *const u8, len: i32) -> i32", idx
                ),
            }
        )
        idx += 1

    # Index-weighted byte + i32 mixed pass (>48 tok)
    for (cn, cs), (acc_op, asym) in itertools.product(
        consts[:5], [("i32_add", "+"), ("i32_xor", "^")]
    ):
        toks_long_mem = [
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
                    "i32_const_4",
                    "i32_mul",
                    "i32_add",
                    "i32_load_0",
                    "local_get_3",
                    cn,
                    "i32_mul",
                    "i32_xor",
                    acc_op,
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "i32_const_0",
            "local_set_3",
            *_while_blk(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_add",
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
        desc = (
            f"performs two passes on ptr[0..len]: first acc {asym}= (arr_i32[i] ^ (i * {cs})), "
            f"then sums unsigned mem_u8[ptr + i] into acc."
        )
        specs.append(
            {
                "family": "slice_mem_loops",
                "category": "memory_i32",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": ["i32", "i32"],
                "has_memory": True,
                "helpers": [],
                "imports": [],
                "tok_names": toks_long_mem,
                "prompt": _style_prompt(
                    "two_pass_mem", desc, "fn(ptr: *const i32, len: i32) -> i32", idx
                ),
            }
        )
        idx += 1

    return specs[:target]


def _build_comp_dag_specs(target: int) -> list[dict[str, Any]]:
    """Build 1-2 helper DAGs and built-in host imports (`popcnt/clz/ctz/sign/isqrt/gcd`)."""
    specs: list[dict[str, Any]] = []

    def _h1(body: list[dict[str, Any]]) -> dict[str, Any]:
        return {"sig": {"params": ["i32"], "results": ["i32"]}, "locals": [], "body": body}

    def _h2(body: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "sig": {"params": ["i32", "i32"], "results": ["i32"]},
            "locals": [],
            "body": body,
        }

    def _imp(mod: str, name: str, n_p: int) -> dict[str, Any]:
        return {
            "module": mod,
            "name": name,
            "sig": {"params": ["i32"] * n_p, "results": ["i32"]},
        }

    helpers_1 = [
        (
            "(x >>u 1) ^ 5",
            _h1(
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_shr_u"},
                    {"op": "i32_const", "value": 5},
                    {"op": "i32_xor"},
                    {"op": "return"},
                ]
            ),
        ),
        (
            "x * 3 + 7",
            _h1(
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 3},
                    {"op": "i32_mul"},
                    {"op": "i32_const", "value": 7},
                    {"op": "i32_add"},
                    {"op": "return"},
                ]
            ),
        ),
        (
            "(x ^ 0xff) - 1",
            _h1(
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 255},
                    {"op": "i32_xor"},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_sub"},
                    {"op": "return"},
                ]
            ),
        ),
        (
            "(x * x) + 1",
            _h1(
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "i32_mul"},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_add"},
                    {"op": "return"},
                ]
            ),
        ),
        (
            "(x << 2) ^ x",
            _h1(
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 2},
                    {"op": "i32_shl"},
                    {"op": "local_get", "index": 0},
                    {"op": "i32_xor"},
                    {"op": "return"},
                ]
            ),
        ),
    ]
    helpers_2 = [
        (
            "a + b + 3",
            _h2(
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_add"},
                    {"op": "i32_const", "value": 3},
                    {"op": "i32_add"},
                    {"op": "return"},
                ]
            ),
        ),
        (
            "(a ^ b) * 2",
            _h2(
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_xor"},
                    {"op": "i32_const", "value": 2},
                    {"op": "i32_mul"},
                    {"op": "return"},
                ]
            ),
        ),
        (
            "(a * 3) - b",
            _h2(
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 3},
                    {"op": "i32_mul"},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_sub"},
                    {"op": "return"},
                ]
            ),
        ),
        (
            "(a & b) + (a ^ b)",
            _h2(
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_and"},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_xor"},
                    {"op": "i32_add"},
                    {"op": "return"},
                ]
            ),
        ),
    ]
    un_imps = [
        ("std.bits", "popcnt"),
        ("std.bits", "clz"),
        ("std.bits", "ctz"),
        ("std.math", "sign"),
        ("std.math", "isqrt"),
    ]
    gcd_imp = _imp("std.math", "gcd", 2)

    idx = 0
    for (h0_d, h0), (h1_d, h1), (op, sym) in itertools.product(
        helpers_1, helpers_1, [("i32_add", "+"), ("i32_xor", "^"), ("i32_sub", "-")]
    ):
        toks = [
            "local_get_0",
            "call_local_0",
            "local_get_1",
            "call_local_1",
            op,
            "return",
        ]
        desc = f"evaluates helper0(a)={h0_d} and helper1(b)={h1_d}, returning helper0(a) {sym} helper1(b)."
        specs.append(
            {
                "family": "comp_dag",
                "category": "i32_core",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": [],
                "has_memory": False,
                "helpers": [h0, h1],
                "imports": [],
                "tok_names": toks,
                "prompt": _style_prompt("comp_helpers", desc, "fn(a: i32, b: i32) -> i32", idx),
            }
        )
        idx += 1

    for (mod, name), (hd, h2), (op, sym) in itertools.product(
        un_imps, helpers_2, [("i32_add", "+"), ("i32_xor", "^"), ("i32_mul", "*")]
    ):
        imp_u = _imp(mod, name, 1)
        toks_imp = [
            "local_get_0",
            "call_import_0",
            "local_get_0",
            "local_get_1",
            "call_local_0",
            op,
            "return",
        ]
        desc = f"calls {mod}::{name}(a) and combines with local helper0(a, b)={hd} via {sym}."
        specs.append(
            {
                "family": "comp_dag",
                "category": "i32_core",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": [],
                "has_memory": False,
                "helpers": [h2],
                "imports": [imp_u],
                "tok_names": toks_imp,
                "prompt": _style_prompt("comp_import", desc, "fn(a: i32, b: i32) -> i32", idx),
            }
        )
        idx += 1

        # Nested helper(import(a)) + b composition
        toks_nest = [
            "local_get_0",
            "call_import_0",
            "call_local_0",
            "local_get_1",
            op,
            "return",
        ]
        h0_desc, h0_def = helpers_1[idx % len(helpers_1)]
        desc_n = f"evaluates helper0({mod}::{name}(a)) {sym} b where helper0={h0_desc}."
        specs.append(
            {
                "family": "comp_dag",
                "category": "i32_core",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": [],
                "has_memory": False,
                "helpers": [h0_def],
                "imports": [imp_u],
                "tok_names": toks_nest,
                "prompt": _style_prompt("comp_nest", desc_n, "fn(a: i32, b: i32) -> i32", idx),
            }
        )
        idx += 1

        # Loop over i=0..n-1 combining helper0(i) and import0(i)
        toks_loop_dag = [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while_blk(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    "call_local_0",
                    "local_get_2",
                    "call_import_0",
                    op,
                    "i32_add",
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
        desc_l = f"sums (helper0(i) {sym} {mod}::{name}(i)) across i=0..n-1."
        specs.append(
            {
                "family": "comp_dag",
                "category": "loop_i32",
                "param_types": ["i32"],
                "result_type": "i32",
                "locals": ["i32", "i32"],
                "has_memory": False,
                "helpers": [helpers_1[0][1]],
                "imports": [imp_u],
                "tok_names": toks_loop_dag,
                "prompt": _style_prompt("comp_loop", desc_l, "fn(n: i32) -> i32", idx),
            }
        )
        idx += 1

    # Binary import gcd(a, b) + helper0
    for (hd, h2), (op, sym) in itertools.product(
        helpers_2, [("i32_add", "+"), ("i32_xor", "^"), ("i32_sub", "-")]
    ):
        toks_gcd = [
            "local_get_0",
            "local_get_1",
            "call_import_0",
            "local_get_0",
            "local_get_1",
            "call_local_0",
            op,
            "return",
        ]
        desc_g = f"computes std.math::gcd(a, b) {sym} helper0(a, b) where helper0={hd}."
        specs.append(
            {
                "family": "comp_dag",
                "category": "i32_core",
                "param_types": ["i32", "i32"],
                "result_type": "i32",
                "locals": [],
                "has_memory": False,
                "helpers": [h2],
                "imports": [gcd_imp],
                "tok_names": toks_gcd,
                "prompt": _style_prompt("comp_gcd", desc_g, "fn(a: i32, b: i32) -> i32", idx),
            }
        )
        idx += 1

    return specs[:target]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate ~2,400 fresh OOD Wasmtime twin specs for Flagship 7B RL (v11)"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--out", type=Path, default=Path("/tmp/vc-cache/ood_rl_v11.jsonl"))
    parser.add_argument("--exclude-jsonl", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1100)
    args = parser.parse_args()

    t0 = time.perf_counter()
    forb_prompts, forb_toks, forb_digs = _load_all_eval_exclusions()
    if args.exclude_jsonl is not None and args.exclude_jsonl.is_file():
        with args.exclude_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    forb_prompts.add(str(json.loads(line).get("prompt", "")).strip().lower())

    candidates: list[dict[str, Any]] = []
    candidates.extend(_build_multi_loop_long_specs(750))
    candidates.extend(_build_iter_classic_specs(650))
    candidates.extend(_build_bitwise_math_specs(600))
    candidates.extend(_build_slice_mem_specs(480))
    candidates.extend(_build_comp_dag_specs(360))
    rng = random.Random(args.seed)
    rng.shuffle(candidates)

    kept: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    leaks_blocked = 0
    invalid_or_trap = 0

    with (
        MaskOracle(
            binary=args.binary, max_body_tokens=MAX_SEQ_LEN, max_control_depth=MAX_CONTROL_DEPTH
        ) as oracle,
        ManifoldClient(binary=args.binary) as mc,
    ):
        for sp in candidates:
            pl = str(sp["prompt"]).strip().lower()
            tt = tuple(sp["tok_names"])
            if pl in forb_prompts or tt in forb_toks:
                leaks_blocked += 1
                continue
            if pl in seen_prompts or not (2 <= len(tt) <= MAX_SEQ_LEN):
                continue
            if not all(t in TYPED_NAME_TO_ID for t in tt):
                invalid_or_trap += 1
                continue
            ir_mod = _verify_tokens_with_oracle(
                oracle,
                sp["tok_names"],
                param_types=sp["param_types"],
                result_type=sp["result_type"],
                locs=sp["locals"],
                allow_memory=bool(sp["has_memory"]),
                helpers=sp["helpers"],
                imports=sp["imports"],
            )
            if ir_mod is None:
                invalid_or_trap += 1
                continue
            if sp["helpers"]:
                ir_mod["helpers"] = sp["helpers"]
            if sp["imports"]:
                ir_mod["imports"] = sp["imports"]

            is_loop = bool(sp["locals"]) or ("loop_void" in tt)
            probes = _probe_cases_for_sig(sp["param_types"], bool(sp["has_memory"]), is_loop)
            verified = _run_wasm_cases(
                mc,
                ir_mod=ir_mod,
                probe_inputs=probes,
                has_memory=bool(sp["has_memory"]),
                has_imports=bool(sp["imports"]),
            )
            if verified is None:
                invalid_or_trap += 1
                continue
            clean_cases = [{k: v for k, v in c.items() if k != "out_mem_hex"} for c in verified]
            sid = _typed_sig_id(
                sp["param_types"], sp["result_type"], bool(sp["has_memory"]), bool(sp["locals"])
            )
            dig = _canonical_behavior_digest(sid, clean_cases)
            if (sid, dig) in forb_digs:
                leaks_blocked += 1
                continue

            seen_prompts.add(pl)
            kept.append(
                {
                    "family": sp["family"],
                    "category": sp["category"],
                    "sig_id": sid,
                    "prompt": sp["prompt"],
                    "param_types": sp["param_types"],
                    "result_type": sp["result_type"],
                    "locals": sp["locals"],
                    "memory_pages": 1 if sp["has_memory"] else None,
                    "has_memory": bool(sp["has_memory"]),
                    "helpers": sp["helpers"],
                    "imports": sp["imports"],
                    "tok_names": list(sp["tok_names"]),
                    "ids": [TYPED_NAME_TO_ID[t] for t in sp["tok_names"]],
                    "cases": clean_cases,
                    "digest": dig,
                    "source": "ood_rl_v11",
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    by_fam = collections.Counter(r["family"] for r in kept)
    long_n = sum(1 for r in kept if len(r["ids"]) > 48)
    print(
        f"OOD RL twin corpus saved -> {args.out} ({len(kept)} rows, long>48={long_n}, "
        f"leaks_blocked={leaks_blocked}, rejected={invalid_or_trap}, {time.perf_counter() - t0:.1f}s)"
    )
    print(f"  by_family={dict(by_fam)}")


if __name__ == "__main__":
    main()
