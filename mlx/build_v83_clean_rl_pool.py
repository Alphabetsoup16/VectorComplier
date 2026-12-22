#!/usr/bin/env python3
"""Build & Wasmtime-verify a strictly unseen v8.3 clean RL frontier pool (`seed=83`).

Generates `~2,500–3,500` fresh, anti-gaming, `_vc_py`-verified RL tasks across 4 frontier
buckets designed to avoid saturation and reward hacking:
  1. `nested_loops` (`45..96` tok): pair/grid sums, triangular counts, outer+inner base-B
     digit loops, 4-local recurrences, and multi-branch mod dispatch.
  2. `compositional_roots` (`require_call=True`): 2-helper chains, nested helper calls,
     branch-select over helpers, helper-in-loop, import-in-loop, and hybrid helper+import.
  3. `memory_mutating_slices`: in-place `u8`, `i32`, and `i64` linear-memory transforms
     with `expect_memory_hex` and `read_memory_len` on **every** case!
  4. `domain_prose_microkernels`: natural prose + novel `snake_case` args (no `fn(...)`),
     zero-divisor guards, brackets, clamps, tiers, and bitfield/codec ops.

Anti-gaming & anti-leakage guarantees:
  - `>= 8` diverse test cases per task (including 0, negative, and boundary inputs).
  - `>= 2` distinct expected outputs per task.
  - `expect_memory_hex` + `read_memory_len` verified on ALL mutating slices.
  - `require_call=True` on ALL compositional roots (every token seq contains `call_local_*`
    or `call_import_*`).
  - Zero overlap (normalized prompt, `family`, benchmark 5-gram, exact `tok_names` sequence)
    against any `--exclude-train` JSONLs, frozen `v44_sft_val`, `eval_bundle_296`,
    `RealWorldBench_v1`, `RealWorldBench_v2`, and `CompositionalBench_v1`.
  - NEVER reads or touches `sealed_600`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "mlx", ROOT / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v42_corpus import _emit_i32_const, _i32, _i64, _pack_i32, _pack_i64, _pack_u8  # noqa: E402
from build_v82_targeted_buckets import (  # noqa: E402
    _est_prompt_tokens,
    check_benchmark_leak,
    load_benchmark_guards,
)
from tools.audit_prompt_ambiguity import audit_prompt_collisions, norm_prompt_exact  # noqa: E402
from train_typed_v2 import TYPED_NAME_TO_ID  # noqa: E402
from vectorcompiler import AccelBackend  # noqa: E402


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _tdiv_s(a: int, b: int) -> int:
    a, b = _i32(a), _i32(b)
    return 0 if b == 0 else _i32(int(a / b))


def _trem_u(a: int, b: int) -> int:
    au, bu = _u32(a), _u32(b)
    return 0 if bu == 0 else _i32(au % bu)


def _c(v: int) -> list[str]:
    out = _emit_i32_const(_i32(v), max_toks=40)
    assert out is not None, f"Failed to encode {v}"
    return out


def _c_i64(v: int) -> list[str]:
    iv = _i64(v)
    if iv == 0:
        return ["i64_const_0"]
    if iv == 1:
        return ["i64_const_1"]
    return (
        [*_c(iv), "i64_extend_i32_s"]
        if -0x80000000 <= iv <= 0x7FFFFFFF
        else [*_c(_i32(iv)), "i64_extend_i32_u"]
    )


def _g(i: int) -> str:
    return f"local_get_{i}"


def _s(i: int) -> str:
    return f"local_set_{i}"


def _for_lt(idx_l: int, bound_toks: list[str], body: list[str]) -> list[str]:
    return [
        "i32_const_0",
        _s(idx_l),
        "loop_void",
        _g(idx_l),
        *bound_toks,
        "i32_lt_s",
        "if_void",
        *body,
        _g(idx_l),
        "i32_const_1",
        "i32_add",
        _s(idx_l),
        "i32_const_1",
        "br_if_1",
        "end",
        "end",
    ]


def _sig_id_for(pt: list[str], rt: str, locs: list[str], has_mem: bool) -> int:
    if has_mem:
        return 3
    if rt == "i64" or "i64" in pt:
        return 1
    if rt == "f32" or "f32" in pt:
        return 2
    if locs:
        return 4
    return 0


def _tc(
    ptypes: list[str],
    rtype: str,
    args: list[int] | tuple[int, ...],
    expect: int,
    *,
    memory_hex: str | None = None,
    expect_memory_hex: str | None = None,
    read_memory_len: int | None = None,
) -> dict[str, Any]:
    targs = [
        {"type": pt, "value": _i64(a) if pt == "i64" else _i32(a)}
        for pt, a in zip(ptypes, args, strict=True)
    ]
    exp_d = {"type": rtype, "value": _i64(expect) if rtype == "i64" else _i32(expect)}
    c: dict[str, Any] = {"args": targs, "expect": exp_d}
    if memory_hex is not None:
        c["memory_hex"] = memory_hex
    if expect_memory_hex is not None:
        c["expect_memory_hex"] = expect_memory_hex
        c["read_memory_len"] = int(
            read_memory_len if read_memory_len is not None else len(expect_memory_hex) // 2
        )
    return c


def _distinct_expect_count(cases: list[dict[str, Any]]) -> int:
    vals: set[tuple[str, str]] = set()
    for c in cases:
        ev = c.get("expect")
        sc = f"{ev.get('type')}:{ev.get('value')}" if isinstance(ev, dict) else str(ev)
        mem = str(c["expect_memory_hex"]) if c.get("expect_memory_hex") is not None else ""
        vals.add((sc, mem))
    return len(vals)


def _mk_helper(params: list[str], result: str, body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"sig": {"params": list(params), "results": [result]}, "locals": [], "body": body}


def _mk_imp(module: str, name: str, params: list[str], result: str = "i32") -> dict[str, Any]:
    return {"module": module, "name": name, "sig": {"params": list(params), "results": [result]}}


def _build_nested_loops(rng: random.Random) -> list[dict[str, Any]]:
    """~800 unseen nested-loop & multi-local recurrence specs (45..96 tok, >=8 cases)."""
    out: list[dict[str, Any]] = []

    def _push(
        fam: str,
        prompt: str,
        ptypes: list[str],
        locs: list[str],
        toks: list[str],
        cases: list[dict[str, Any]],
    ) -> None:
        if 45 <= len(toks) <= 96 and len(cases) >= 8:
            out.append(
                {
                    "family": fam,
                    "category": "loop_and_algo",
                    "prompts": [prompt],
                    "param_types": ptypes,
                    "result_type": "i32",
                    "locals": locs,
                    "has_memory": False,
                    "helpers": [],
                    "imports": [],
                    "require_call": False,
                    "tok_names": toks,
                    "cases": cases,
                    "source": "v83_rl_nested",
                }
            )

    # 1. Grid weighted remainder sum (~320 specs)
    grid_params = [
        (a, b, k, m)
        for a in (2, 4, 5, 6, 8, 9)
        for b in (1, 3, 5, 7, 11)
        for k in (2, 3, 4)
        for m in (7, 9, 13, 15, 23, 29)
    ]
    rng.shuffle(grid_params)
    for a, b, k, m in grid_params[:320]:
        toks = [
            *_for_lt(
                3,
                [_g(0)],
                [
                    *_for_lt(
                        4,
                        [_g(1)],
                        [
                            _g(2),
                            _g(3),
                            *_c(a),
                            "i32_mul",
                            _g(4),
                            *_c(b),
                            "i32_mul",
                            "i32_add",
                            *_c(k),
                            "i32_add",
                            *_c(m),
                            "i32_rem_u",
                            "i32_add",
                            _s(2),
                        ],
                    )
                ],
            ),
            _g(2),
            "return",
        ]
        pairs = [(0, 0), (0, 5), (5, 0), (-2, 3), (1, 1), (3, 4), (5, 4), (6, 5)]
        cases = [
            _tc(
                ["i32", "i32"],
                "i32",
                [r, c],
                sum(
                    _trem_u(a * i + b * j + k, m)
                    for i in range(max(0, r))
                    for j in range(max(0, c))
                ),
            )
            for r, c in pairs
        ]
        _push(
            f"v83_grid_{a}_{b}_{k}_{m}",
            (
                f"Compute the nested matrix sum over 0 <= i < h_rows, 0 <= j < w_cols of "
                f"(({a} * i + {b} * j + {k}) %u {m})."
            ),
            ["i32", "i32"],
            ["i32", "i32", "i32"],
            toks,
            cases,
        )

    # 2. Triangular predicate counts (~200 specs)
    tri_params = [
        (p, q, mask, tgt)
        for p in (2, 3, 4, 5, 6, 7)
        for q in (1, 2, 4, 5, 6, 9)
        for mask in (3, 7, 15)
        for tgt in (0, 1, 2, 3, 4)
        if tgt <= mask
    ]
    rng.shuffle(tri_params)
    for p, q, mask, tgt in tri_params[:220]:
        toks = [
            *_for_lt(
                2,
                [_g(0)],
                [
                    *_for_lt(
                        3,
                        [_g(2)],
                        [
                            _g(2),
                            *_c(p),
                            "i32_mul",
                            _g(3),
                            *_c(q),
                            "i32_mul",
                            "i32_add",
                            *_c(mask),
                            "i32_and",
                            *_c(tgt),
                            "i32_eq",
                            "if_void",
                            _g(1),
                            "i32_const_1",
                            "i32_add",
                            _s(1),
                            "end",
                        ],
                    )
                ],
            ),
            _g(1),
            "return",
        ]
        ns = [-3, 0, 1, 2, 4, 6, 8, 12]
        cases = [
            _tc(
                ["i32"],
                "i32",
                [n],
                sum(
                    1 for i in range(max(0, n)) for j in range(i) if ((i * p + j * q) & mask) == tgt
                ),
            )
            for n in ns
        ]
        if len({c["expect"]["value"] for c in cases}) < 2:
            continue
        _push(
            f"v83_tri_{p}_{q}_{mask}_{tgt}",
            (
                f"Count upper-triangle pairs (i, j) with 0 <= j < i < span_n where "
                f"(({p} * i + {q} * j) & {mask}) == {tgt}."
            ),
            ["i32"],
            ["i32", "i32", "i32"],
            toks,
            cases,
        )

    # 3. 4-local coupled recurrence (~260 specs)
    rec_params = [
        (c1, c2, c3, bias)
        for c1 in (1, 2, 3, 4, 5)
        for c2 in (1, 2, 3, 5)
        for c3 in (1, 2, 4)
        for bias in (0, 3, 4, 6, 7, 9)
    ]
    rng.shuffle(rec_params)
    for c1, c2, c3, bias in rec_params[:260]:
        toks = [
            _g(0),
            _s(3),
            _g(1),
            _s(4),
            _g(0),
            _g(1),
            "i32_add",
            _s(5),
            *_for_lt(
                7,
                [_g(2)],
                [
                    _g(3),
                    *_c(c1),
                    "i32_mul",
                    _g(4),
                    *_c(c2),
                    "i32_mul",
                    "i32_add",
                    _g(5),
                    *_c(c3),
                    "i32_mul",
                    "i32_add",
                    *_c(bias),
                    "i32_add",
                    _s(6),
                    _g(4),
                    _s(3),
                    _g(5),
                    _s(4),
                    _g(6),
                    _s(5),
                ],
            ),
            _g(5),
            "return",
        ]
        args_l = [
            (0, 0, 0),
            (1, 2, -1),
            (1, 1, 0),
            (1, 2, 1),
            (2, 1, 3),
            (-1, 3, 4),
            (0, 2, 5),
            (3, -1, 6),
        ]
        cases = []
        for sa, sb, st in args_l:
            a, b, c = _i32(sa), _i32(sb), _i32(sa + sb)
            for _ in range(max(0, st)):
                nxt = _i32(_i32(a * c1) + _i32(b * c2) + _i32(c * c3) + bias)
                a, b, c = b, c, nxt
            cases.append(_tc(["i32", "i32", "i32"], "i32", [sa, sb, st], c))
        _push(
            f"v83_rec_{c1}_{c2}_{c3}_{bias}",
            (
                f"Seed state (x, y, z) = (init_x, init_y, init_x + init_y) and iterate "
                f"iters times: next = {c1}*x + {c2}*y + {c3}*z + {bias}, shifting (x,y,z)=(y,z,next). "
                f"Return z."
            ),
            ["i32", "i32", "i32"],
            ["i32", "i32", "i32", "i32", "i32"],
            toks,
            cases,
        )

    # 4. Outer+inner base-B digit sum (~88 specs)
    for base in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16):
        for w in (1, 2, 3, 4, 5, 6, 7, 9):
            toks_d = [
                *_for_lt(
                    2,
                    [_g(0)],
                    [
                        _g(2),
                        "i32_const_1",
                        "i32_add",
                        _s(3),
                        "i32_const_0",
                        _s(4),
                        "loop_void",
                        _g(3),
                        "i32_const_0",
                        "i32_gt_s",
                        "if_void",
                        _g(4),
                        _g(3),
                        *_c(base),
                        "i32_rem_u",
                        "i32_add",
                        _s(4),
                        _g(3),
                        *_c(base),
                        "i32_div_u",
                        _s(3),
                        "i32_const_1",
                        "br_if_1",
                        "end",
                        "end",
                        _g(1),
                        _g(4),
                        *_c(w),
                        "i32_mul",
                        "i32_add",
                        _s(1),
                    ],
                ),
                _g(1),
                "return",
            ]
            ns = [-2, 0, 1, 3, 7, 12, 21, 35]
            cases_d = []
            for n in ns:
                tot = 0
                for k in range(1, max(0, n) + 1):
                    cur, ds = k, 0
                    while cur > 0:
                        ds += cur % base
                        cur //= base
                    tot = _i32(tot + ds * w)
                cases_d.append(_tc(["i32"], "i32", [n], tot))
            _push(
                f"v83_digits_{base}_{w}",
                f"Sum the base-{base} digit sums of every integer from 1 to n_max inclusive, weighted by {w}.",
                ["i32"],
                ["i32", "i32", "i32", "i32"],
                toks_d,
                cases_d,
            )

    return out


def _build_compositional_roots(rng: random.Random) -> list[dict[str, Any]]:
    """~700 unseen compositional helper + host-import roots (require_call=True, >=8 cases)."""
    out: list[dict[str, Any]] = []

    def _push(
        fam: str,
        prompt: str,
        ptypes: list[str],
        locs: list[str],
        toks: list[str],
        helpers: list[dict[str, Any]],
        imports: list[dict[str, Any]],
        cases: list[dict[str, Any]],
    ) -> None:
        assert any(t.startswith(("call_local_", "call_import_")) for t in toks)
        assert len(cases) >= 8
        out.append(
            {
                "family": fam,
                "category": "compositional_dag",
                "prompts": [prompt],
                "param_types": ptypes,
                "result_type": "i32",
                "locals": locs,
                "has_memory": False,
                "helpers": helpers,
                "imports": imports,
                "require_call": True,
                "tok_names": toks,
                "cases": cases,
                "source": "v83_rl_comp",
            }
        )

    unary_h = [
        (
            lambda x: _i32(x * 5 + 2),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 5},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 2},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "5*x+2",
        ),
        (
            lambda x: _i32(x * 3 - 4),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 4},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
            "3*x-4",
        ),
        (
            lambda x: _i32((x ^ 7) + x),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 7},
                {"op": "i32_xor"},
                {"op": "local_get", "index": 0},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "(x^7)+x",
        ),
        (
            lambda x: _i32(x * x - 1),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
            "x*x-1",
        ),
        (
            lambda x: _i32(x * 4 - 7),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 4},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 7},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
            "4*x-7",
        ),
        (
            lambda x: _i32(_u32(x) ^ (_u32(x) >> 3)),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_shr_u"},
                {"op": "i32_xor"},
                {"op": "return"},
            ],
            "x^(x>>>3)",
        ),
        (
            lambda x: _i32((x + 3) * 2),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_add"},
                {"op": "i32_const", "value": 2},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            "2*(x+3)",
        ),
        (
            lambda x: _i32(x * 6 + 1),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 6},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "6*x+1",
        ),
    ]
    bin_h = [
        (
            lambda a, b: _i32(a * 3 + b),
            [
                {"op": "local_get", "index": 0},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "3*a+b",
        ),
        (
            lambda a, b: _i32(a + b * 4),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_const", "value": 4},
                {"op": "i32_mul"},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "a+4*b",
        ),
        (
            lambda a, b: _i32((a - b) * 3),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_sub"},
                {"op": "i32_const", "value": 3},
                {"op": "i32_mul"},
                {"op": "return"},
            ],
            "3*(a-b)",
        ),
        (
            lambda a, b: _i32((a ^ b) + b),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_xor"},
                {"op": "local_get", "index": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "(a^b)+b",
        ),
        (
            lambda a, b: _i32(a * b + 1),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_mul"},
                {"op": "i32_const", "value": 1},
                {"op": "i32_add"},
                {"op": "return"},
            ],
            "a*b+1",
        ),
        (
            lambda a, b: _i32((a | b) - (a & b)),
            [
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_or"},
                {"op": "local_get", "index": 0},
                {"op": "local_get", "index": 1},
                {"op": "i32_and"},
                {"op": "i32_sub"},
                {"op": "return"},
            ],
            "(a|b)-(a&b)",
        ),
    ]

    args2 = [(0, 0), (1, 2), (-3, 4), (5, -2), (7, 3), (-6, -1), (10, 4), (2, 9)]
    args3 = [
        (0, 0, 0),
        (1, 2, 3),
        (-2, 4, 1),
        (5, -1, 6),
        (3, 7, -2),
        (-4, -3, 5),
        (8, 1, 2),
        (2, 5, 9),
    ]

    # 1. Parameterized 2-helper chains with trailing constant mix (~240 specs)
    for ui, (ufn, ub, ud) in enumerate(unary_h):
        for bi, (bfn, bb, bd) in enumerate(bin_h):
            for bias in (0, 2, 5, 11, 17):
                h0 = _mk_helper(["i32"], "i32", ub)
                h1 = _mk_helper(["i32", "i32"], "i32", bb)
                toks = [_g(0), "call_local_0", _g(1), "call_local_1"]
                if bias:
                    toks.extend([*_c(bias), "i32_add"])
                toks.append("return")
                cases = [
                    _tc(["i32", "i32"], "i32", [a, b], _i32(bfn(ufn(a), b) + bias))
                    for a, b in args2
                ]
                _push(
                    f"v83_comp_c2_{ui}_{bi}_{bias}",
                    "Evaluate h1(h0(val_a), val_b)"
                    + (f" + {bias}" if bias else "")
                    + f" using helper h0(x)={ud} and helper h1(a,b)={bd}.",
                    ["i32", "i32"],
                    [],
                    toks,
                    [h0, h1],
                    [],
                    cases,
                )

    # 2. Nested 3-arg & branch-select helper roots (~240 specs)
    for i0, (f0, b0, d0) in enumerate(bin_h):
        for i1, (f1, b1, d1) in enumerate(bin_h):
            for thr in (-1, 0, 2, 6, 9, 13):
                h0 = _mk_helper(["i32", "i32"], "i32", b0)
                h1 = _mk_helper(["i32", "i32"], "i32", b1)
                toks = [
                    _g(2),
                    *_c(thr),
                    "i32_gt_s",
                    "if_i32",
                    _g(0),
                    _g(1),
                    "call_local_0",
                    "else",
                    _g(0),
                    _g(1),
                    "call_local_1",
                    "end",
                    "return",
                ]
                cases = [
                    _tc(["i32", "i32", "i32"], "i32", [a, b, s], f0(a, b) if s > thr else f1(a, b))
                    for a, b, s in args3
                ]
                _push(
                    f"v83_comp_br_{i0}_{i1}_{thr}",
                    f"Select helper by sel_flag > {thr}: call h0(left_x, right_y) ({d0}) else h1(left_x, right_y) ({d1}).",
                    ["i32", "i32", "i32"],
                    [],
                    toks,
                    [h0, h1],
                    [],
                    cases,
                )

    # 3. Hybrid helper + host import roots (~220 specs)
    imps_u = [
        ("std.bits", "popcnt", lambda x: _u32(x).bit_count()),
        ("std.bits", "clz", lambda x: 32 if _u32(x) == 0 else 32 - _u32(x).bit_length()),
        (
            "std.bits",
            "ctz",
            lambda x: 32 if _u32(x) == 0 else (_u32(x) & -_u32(x)).bit_length() - 1,
        ),
        ("std.math", "isqrt", lambda x: 0 if _i32(x) <= 0 else math.isqrt(_i32(x))),
        ("std.math", "abs", lambda x: _i32(abs(_i32(x)))),
    ]
    for ui, (ufn, ub, ud) in enumerate(unary_h):
        for im_mod, im_nm, im_fn in imps_u:
            for mult in (1, 2, 3, 4, 5):
                h0 = _mk_helper(["i32"], "i32", ub)
                imp0 = _mk_imp(im_mod, im_nm, ["i32"], "i32")
                toks = [
                    _g(0),
                    "call_local_0",
                    "call_import_0",
                    *_c(mult),
                    "i32_mul",
                    _g(1),
                    "i32_add",
                    "return",
                ]
                cases = [
                    _tc(["i32", "i32"], "i32", [a, b], _i32(im_fn(ufn(a)) * mult + b))
                    for a, b in args2
                ]
                _push(
                    f"v83_comp_hyb_{ui}_{im_nm}_{mult}",
                    f"Compute {im_mod}::{im_nm}(h0(arg_a)) * {mult} + arg_b where helper h0(x)={ud}.",
                    ["i32", "i32"],
                    [],
                    toks,
                    [h0],
                    [imp0],
                    cases,
                )

    rng.shuffle(out)
    return out


def _build_memory_mutating_slices(rng: random.Random) -> list[dict[str, Any]]:
    """~650 unseen mutating u8/i32/i64 linear-memory slices (expect_memory_hex on EVERY case!)."""
    out: list[dict[str, Any]] = []

    def _push(
        fam: str,
        prompt: str,
        ptypes: list[str],
        rtype: str,
        locs: list[str],
        toks: list[str],
        cases: list[dict[str, Any]],
    ) -> None:
        assert len(cases) >= 8
        assert all(
            c.get("expect_memory_hex") is not None and c.get("read_memory_len") is not None
            for c in cases
        )
        out.append(
            {
                "family": fam,
                "category": "streaming_etl_slices",
                "prompts": [prompt],
                "param_types": ptypes,
                "result_type": rtype,
                "locals": locs,
                "has_memory": True,
                "helpers": [],
                "imports": [],
                "require_call": False,
                "tok_names": toks,
                "cases": cases,
                "source": "v83_rl_mem",
            }
        )

    u8_sets = [
        [],
        [0],
        [255],
        [1, 2, 3, 4],
        [10, 50, 120, 200, 250],
        [255, 128, 64, 32, 16, 8],
        list(b"VecComp!"),
        [7, 13, 99, 145, 211, 3],
    ]
    i32_sets = [
        [],
        [0],
        [-7],
        [1, -2, 3, -4],
        [10, 20, 30, 40, 50],
        [-100, -5, 0, 5, 100],
        [42, -13, 7, 19, -8, 11],
        [3, 3, 3, 3],
    ]
    i64_sets = [
        [],
        [0],
        [-12],
        [10, 20, 30],
        [-5, 15, -25, 35],
        [1000, 2000, 3000, 4000],
        [7, -14, 21, -28, 35],
        [99, 1, -50],
    ]

    # 1. u8 in-place XOR / add-mod-256 / clamp (~240 specs)
    for key_b in range(1, 91):
        toks = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load8_u_0",
                    *_c(key_b),
                    "i32_xor",
                    "i32_const_255",
                    "i32_and",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store8_0",
                    _g(2),
                    _g(5),
                    "i32_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases = []
        for arr in u8_sets:
            mut = [(x ^ key_b) & 0xFF for x in arr]
            cases.append(
                _tc(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    sum(mut),
                    memory_hex=_pack_u8(arr),
                    expect_memory_hex=_pack_u8(mut),
                    read_memory_len=len(mut),
                )
            )
        _push(
            f"v83_mem_u8_xor_{key_b}",
            f"In-place XOR each byte of slice (buf_ptr, byte_len) with {key_b} and return the resulting sum.",
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks,
            cases,
        )

    for add_k in range(1, 91):
        toks = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load8_u_0",
                    *_c(add_k),
                    "i32_add",
                    "i32_const_255",
                    "i32_and",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store8_0",
                    _g(2),
                    _g(5),
                    "i32_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases = []
        for arr in u8_sets:
            mut = [(x + add_k) & 0xFF for x in arr]
            cases.append(
                _tc(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    sum(mut),
                    memory_hex=_pack_u8(arr),
                    expect_memory_hex=_pack_u8(mut),
                    read_memory_len=len(mut),
                )
            )
        _push(
            f"v83_mem_u8_add_{add_k}",
            f"In-place shift each byte of slice (buf_ptr, byte_len) by +{add_k} modulo 256 and return the sum.",
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks,
            cases,
        )

    # 2. u8 in-place threshold binarize (~60 specs)
    for thr in range(10, 250, 4):
        toks = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load8_u_0",
                    *_c(thr),
                    "i32_ge_u",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store8_0",
                    _g(2),
                    _g(5),
                    "i32_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases = []
        for arr in u8_sets:
            mut = [1 if (x & 0xFF) >= thr else 0 for x in arr]
            cases.append(
                _tc(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    sum(mut),
                    memory_hex=_pack_u8(arr),
                    expect_memory_hex=_pack_u8(mut),
                    read_memory_len=len(mut),
                )
            )
        _push(
            f"v83_mem_u8_bin_{thr}",
            f"Replace each byte in (buf_ptr, byte_len) in-place with 1 if unsigned byte >= {thr} else 0; return total 1s.",
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks,
            cases,
        )

    # 3. i32 in-place affine transform (~200 specs)
    aff_i32 = [(m, b) for m in range(2, 12) for b in range(-10, 11) if b != 0]
    rng.shuffle(aff_i32)
    for m, b in aff_i32[:200]:
        toks = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load_0",
                    *_c(m),
                    "i32_mul",
                    *_c(b),
                    "i32_add",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store_0",
                    _g(2),
                    _g(5),
                    "i32_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases = []
        for arr in i32_sets:
            mut = [_i32(_i32(x * m) + b) for x in arr]
            cases.append(
                _tc(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    _i32(sum(mut)),
                    memory_hex=_pack_i32(arr),
                    expect_memory_hex=_pack_i32(mut),
                    read_memory_len=len(mut) * 4,
                )
            )
        _push(
            f"v83_mem_i32_aff_{m}_{b}",
            f"Update each i32 in slice (arr_ptr, elem_cnt) in-place to v * {m} + ({b}) and return the sum.",
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks,
            cases,
        )

    # 4. i64 in-place add/mul (~200 specs)
    for d in list(range(1, 55)) + list(range(-55, -1)):
        toks = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_const_3",
                    "i32_shl",
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i64_load_0",
                    *_c_i64(d),
                    "i64_add",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i64_store_0",
                    _g(2),
                    _g(5),
                    "i64_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases = []
        for arr in i64_sets:
            mut = [_i64(x + d) for x in arr]
            cases.append(
                _tc(
                    ["i32", "i32"],
                    "i64",
                    [0, len(arr)],
                    _i64(sum(mut)),
                    memory_hex=_pack_i64(arr),
                    expect_memory_hex=_pack_i64(mut),
                    read_memory_len=len(mut) * 8,
                )
            )
        _push(
            f"v83_mem_i64_add_{d}",
            f"Add {d} in-place to every i64 in slice (arr_ptr, elem_cnt) and return the updated sum.",
            ["i32", "i32"],
            "i64",
            ["i64", "i32", "i32", "i64"],
            toks,
            cases,
        )

    for sc in range(2, 42):
        toks = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_const_3",
                    "i32_shl",
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i64_load_0",
                    *_c_i64(sc),
                    "i64_mul",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i64_store_0",
                    _g(2),
                    _g(5),
                    "i64_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases = []
        for arr in i64_sets:
            mut = [_i64(x * sc) for x in arr]
            cases.append(
                _tc(
                    ["i32", "i32"],
                    "i64",
                    [0, len(arr)],
                    _i64(sum(mut)),
                    memory_hex=_pack_i64(arr),
                    expect_memory_hex=_pack_i64(mut),
                    read_memory_len=len(mut) * 8,
                )
            )
        _push(
            f"v83_mem_i64_mul_{sc}",
            f"Scale every i64 in slice (arr_ptr, elem_cnt) in-place by {sc} and return the new sum.",
            ["i32", "i32"],
            "i64",
            ["i64", "i32", "i32", "i64"],
            toks,
            cases,
        )

    # 5. Extra i32 in-place clamp [lo, hi] (~120 specs)
    clamp_pairs = [(lo, hi) for lo in range(-20, 10, 3) for hi in range(12, 48, 3)]
    rng.shuffle(clamp_pairs)
    for lo_v, hi_v in clamp_pairs[:120]:
        toks_ic = [
            *_for_lt(
                3,
                [_g(1)],
                [
                    _g(0),
                    _g(3),
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    _s(4),
                    _g(4),
                    "i32_load_0",
                    _s(5),
                    _g(5),
                    *_c(lo_v),
                    _g(5),
                    *_c(lo_v),
                    "i32_gt_s",
                    "select",
                    _s(5),
                    _g(5),
                    *_c(hi_v),
                    _g(5),
                    *_c(hi_v),
                    "i32_lt_s",
                    "select",
                    _s(5),
                    _g(4),
                    _g(5),
                    "i32_store_0",
                    _g(2),
                    _g(5),
                    "i32_add",
                    _s(2),
                ],
            ),
            _g(2),
            "return",
        ]
        cases_ic = []
        for arr in i32_sets:
            mut = [max(lo_v, min(hi_v, _i32(x))) for x in arr]
            cases_ic.append(
                _tc(
                    ["i32", "i32"],
                    "i32",
                    [0, len(arr)],
                    _i32(sum(mut)),
                    memory_hex=_pack_i32(arr),
                    expect_memory_hex=_pack_i32(mut),
                    read_memory_len=len(mut) * 4,
                )
            )
        _push(
            f"v83_mem_i32_clamp_{lo_v}_{hi_v}",
            f"Clamp every signed i32 in slice (arr_ptr, elem_cnt) in-place to [{lo_v}, {hi_v}] and return the clamped sum.",
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            toks_ic,
            cases_ic,
        )

    rng.shuffle(out)
    return out


def _build_domain_prose_microkernels(rng: random.Random) -> list[dict[str, Any]]:
    """~700 unseen domain-prose microkernels (novel snake_case args, no fn(...), >=8 cases)."""
    out: list[dict[str, Any]] = []

    def _push(
        fam: str,
        cat: str,
        prompt: str,
        ptypes: list[str],
        locs: list[str],
        toks: list[str],
        cases: list[dict[str, Any]],
    ) -> None:
        assert "fn(" not in prompt.lower()
        assert len(cases) >= 8
        out.append(
            {
                "family": fam,
                "category": cat,
                "prompts": [prompt],
                "param_types": ptypes,
                "result_type": "i32",
                "locals": locs,
                "has_memory": False,
                "helpers": [],
                "imports": [],
                "require_call": False,
                "tok_names": toks,
                "cases": cases,
                "source": "v83_rl_prose",
            }
        )

    # 1. Guarded fixed-point fee with floor & ceiling (~300 specs)
    denoms = [139, 181, 233, 311, 439, 577, 691, 823, 997, 1301, 1777, 2311, 3119, 4409, 6101]
    rates = [13, 23, 37, 53, 71, 89, 107, 127, 151, 173]
    for d in denoms:
        for r in rates:
            lo = 3 + ((r * 3 + d) % 17)
            hi = 400 + ((d * 7 + r) % 41) * 19
            toks = [
                _g(1),
                "i32_eqz",
                "if_i32",
                "i32_const_0",
                "else",
                _g(0),
                *_c(r),
                "i32_mul",
                _g(1),
                "i32_div_s",
                _s(2),
                _g(2),
                *_c(lo),
                _g(2),
                *_c(lo),
                "i32_gt_s",
                "select",
                _s(2),
                _g(2),
                *_c(hi),
                _g(2),
                *_c(hi),
                "i32_lt_s",
                "select",
                "end",
                "return",
            ]
            args_l = [
                (0, 0),
                (0, d),
                (50, 0),
                (100, d),
                (1500, d),
                (9000, d),
                (-250, d),
                (25000, d),
            ]
            cases = []
            for amt, dv in args_l:
                if dv == 0:
                    ans = 0
                else:
                    raw = _tdiv_s(_i32(amt * r), dv)
                    ans = max(lo, min(hi, raw))
                cases.append(_tc(["i32", "i32"], "i32", [amt, dv], ans))
            _push(
                f"v83_prose_fee_{d}_{r}",
                "financial_fixed_point",
                (
                    f"Compute a clamped invoice adjustment from gross_units and scale_den: "
                    f"return 0 when scale_den is zero; otherwise take signed truncating "
                    f"(gross_units * {r}) / scale_den clamped into [{lo}, {hi}]."
                ),
                ["i32", "i32"],
                ["i32"],
                toks,
                cases,
            )

    # 2. Tiered quota penalty microkernels (~240 specs)
    for mult in (2, 3, 4, 5, 6, 7):
        for cut1 in (10, 25, 45, 70, 95, 130, 175, 220):
            for offset in (0, 4, 9, 15, 21):
                toks = [
                    _g(0),
                    *_c(cut1),
                    "i32_le_s",
                    "if_i32",
                    *_c(offset),
                    "else",
                    _g(0),
                    *_c(cut1),
                    "i32_sub",
                    *_c(mult),
                    "i32_mul",
                    *_c(offset),
                    "i32_add",
                    "end",
                    "return",
                ]
                xs = [-10, 0, cut1 - 1, cut1, cut1 + 1, cut1 + 10, cut1 + 40, cut1 + 100]
                cases = [
                    _tc(
                        ["i32"],
                        "i32",
                        [x],
                        offset if x <= cut1 else _i32((x - cut1) * mult + offset),
                    )
                    for x in xs
                ]
                _push(
                    f"v83_prose_quota_{mult}_{cut1}_{offset}",
                    "policy_agent_microkernels",
                    (
                        f"Compute burst_load surcharge: return flat {offset} while burst_load <= {cut1}, "
                        f"and return {offset} + (burst_load - {cut1}) * {mult} above {cut1}."
                    ),
                    ["i32"],
                    [],
                    toks,
                    cases,
                )

    # 3. Guarded hash-bucket with linear shift (~160 specs)
    for mult in (31, 61, 131, 193, 257, 389, 521, 769):
        for add_k in (
            7,
            13,
            29,
            43,
            67,
            83,
            101,
            127,
            149,
            163,
            191,
            211,
            229,
            251,
            277,
            307,
            331,
            359,
            373,
            401,
        ):
            toks = [
                _g(1),
                "i32_eqz",
                "if_i32",
                "i32_const_0",
                "else",
                _g(0),
                *_c(mult),
                "i32_mul",
                *_c(add_k),
                "i32_add",
                _g(1),
                "i32_rem_u",
                "end",
                "return",
            ]
            args_l = [(0, 0), (0, 8), (1, 16), (7, 11), (42, 13), (255, 19), (-5, 7), (12345, 29)]
            cases = [
                _tc(
                    ["i32", "i32"],
                    "i32",
                    [k, nb],
                    0 if nb == 0 else _trem_u(_i32(k * mult) + add_k, nb),
                )
                for k, nb in args_l
            ]
            _push(
                f"v83_prose_shard_{mult}_{add_k}",
                "policy_agent_microkernels",
                (
                    f"Route tenant_key into shard_cnt shards by computing unsigned remainder "
                    f"((tenant_key * {mult} + {add_k}) %u shard_cnt), returning 0 if shard_cnt == 0."
                ),
                ["i32", "i32"],
                [],
                toks,
                cases,
            )

    rng.shuffle(out)
    return out


def build_v83_specs(seed: int = 83) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return (
        _build_nested_loops(rng)
        + _build_compositional_roots(rng)
        + _build_memory_mutating_slices(rng)
        + _build_domain_prose_microkernels(rng)
    )


def build_and_verify_v83_pool(
    *,
    seed: int = 83,
    limit: int | None = None,
    eval_296_path: Path | None = None,
    exclude_train_paths: list[Path] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    raw_specs = build_v83_specs(seed=seed)
    if limit is not None:
        raw_specs = raw_specs[: max(1, int(limit))]

    coll_rep = audit_prompt_collisions(raw_specs)
    assert coll_rep["colliding_norm_prompts"] == 0, f"v83 pre-dedup collisions: {coll_rep}"

    guards = load_benchmark_guards(
        eval_296_path=eval_296_path, extra_jsonl_paths=exclude_train_paths
    )
    # Also exclude exact normalized prompts from any passed exclude_train_paths
    excl_np: set[str] = set()
    excl_fams: set[str] = set()
    for xp in exclude_train_paths or []:
        if xp.is_file():
            for line in xp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    if obj.get("prompt"):
                        excl_np.add(norm_prompt_exact(str(obj["prompt"])))
                    if obj.get("family"):
                        excl_fams.add(str(obj["family"]).strip())

    pre_ok: list[dict[str, Any]] = []
    drops: Counter[str] = Counter()
    seen_np: set[str] = set()
    for sp in raw_specs:
        toks = sp["tok_names"]
        if not toks or len(toks) > 124 or any(t not in TYPED_NAME_TO_ID for t in toks):
            drops[f"{sp['source']}:toks"] += 1
            continue
        if len(sp["cases"]) < 8 or _distinct_expect_count(sp["cases"]) < 2:
            drops[f"{sp['source']}:cases"] += 1
            continue
        if sp["family"] in excl_fams:
            drops[f"{sp['source']}:excl_fam"] += 1
            continue
        for pr in sp["prompts"]:
            row = {
                "category": sp["category"],
                "family": sp["family"],
                "prompt": pr.strip(),
                "param_types": list(sp["param_types"]),
                "result_type": sp["result_type"],
                "locals": list(sp["locals"]),
                "has_memory": bool(sp["has_memory"]),
                "helpers": list(sp["helpers"]),
                "imports": list(sp["imports"]),
                "require_call": bool(sp.get("require_call")),
                "tok_names": list(toks),
                "cases": list(sp["cases"]),
                "source": sp["source"],
            }
            if _est_prompt_tokens(row) > 160:
                drops[f"{sp['source']}:prompt_len"] += 1
                continue
            np_ = norm_prompt_exact(row["prompt"])
            if np_ in excl_np or np_ in seen_np:
                drops[f"{sp['source']}:dup_or_excl"] += 1
                continue
            leak = check_benchmark_leak(row, guards)
            if leak is not None:
                drops[f"{sp['source']}:leak_{leak}"] += 1
                continue
            seen_np.add(np_)
            pre_ok.append(row)

    accel = AccelBackend()
    verified: list[dict[str, Any]] = []
    for start in range(0, len(pre_ok), 256):
        chunk = pre_ok[start : start + 256]
        m_reqs = [
            {
                "mode": "typed_wasm",
                "param_types": r["param_types"],
                "result_type": r["result_type"],
                "num_params": len(r["param_types"]),
                "num_locals": len(r["locals"]),
                "locals": r["locals"],
                "allow_memory": r["has_memory"],
                "helpers": [
                    h["sig"] if isinstance(h.get("sig"), dict) else h for h in (r["helpers"] or [])
                ],
                "imports": list(r["imports"] or []),
                "max_body_tokens": 128,
                "max_control_depth": 6,
                "prefix_names": r["tok_names"],
                "decode": True,
            }
            for r in chunk
        ]
        m_resps = accel.mask_step_batch(m_reqs)
        ev_items: list[dict[str, Any]] = []
        ev_reqs: list[dict[str, Any]] = []
        for r, mr in zip(chunk, m_resps, strict=True):
            inner = mr.get("result") if isinstance(mr.get("result"), dict) else mr
            mod = inner.get("module") if isinstance(inner, dict) else None
            if not mr.get("ok") or not isinstance(mod, dict):
                drops[f"{r['source']}:mask"] += 1
                continue
            if r["helpers"]:
                mod = {**mod, "helpers": list(r["helpers"])}
            if r["imports"]:
                mod = {**mod, "imports": list(r["imports"])}
            ev_items.append(r)
            ev_reqs.append({"ir": mod, "cases": r["cases"], "fuel": 300_000})

        if not ev_reqs:
            continue
        ev_resps = accel.eval_cases_batch(ev_reqs)
        for r, ev in zip(ev_items, ev_resps, strict=True):
            if not ev.get("all_passed") or ev.get("trapped"):
                drops[f"{r['source']}:wasm"] += 1
                continue
            ids = [TYPED_NAME_TO_ID[t] for t in r["tok_names"]]
            sid = _sig_id_for(r["param_types"], r["result_type"], r["locals"], r["has_memory"])
            verified.append(
                {
                    "category": r["category"],
                    "family": r["family"],
                    "sig_id": sid,
                    "prompt": r["prompt"],
                    "param_types": r["param_types"],
                    "result_type": r["result_type"],
                    "locals": r["locals"],
                    "memory_pages": 1 if r["has_memory"] else None,
                    "has_memory": r["has_memory"],
                    "helpers": r["helpers"],
                    "imports": r["imports"],
                    "require_call": r["require_call"],
                    "tok_names": r["tok_names"],
                    "ids": ids,
                    "cases": r["cases"],
                    "hidden_cases": r["cases"],
                    "source": r["source"],
                    "raw_len": len(ids),
                    "macro_len": len(ids),
                }
            )

    summary = {
        "seed": seed,
        "raw_specs": len(raw_specs),
        "pre_dedup_collisions": coll_rep["colliding_norm_prompts"],
        "verified_rows": len(verified),
        "by_source": dict(sorted(Counter(r["source"] for r in verified).items())),
        "by_category": dict(sorted(Counter(r["category"] for r in verified).items())),
        "require_call_rows": sum(1 for r in verified if r["require_call"]),
        "memory_mutating_rows": sum(
            1
            for r in verified
            if r["has_memory"] and all(c.get("expect_memory_hex") is not None for c in r["cases"])
        ),
        "drops": dict(sorted(drops.items())),
        "eval_bundle_296_loaded": guards["eval_bundle_296_loaded"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return verified, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=83)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument("--eval-296", type=Path, default=None)
    ap.add_argument("--exclude-train", type=Path, nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows, summary = build_and_verify_v83_pool(
        seed=args.seed,
        limit=args.limit,
        eval_296_path=args.eval_296,
        exclude_train_paths=list(args.exclude_train or []),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    summary["sha256_16"] = hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]
    text = json.dumps(summary, indent=2)
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
