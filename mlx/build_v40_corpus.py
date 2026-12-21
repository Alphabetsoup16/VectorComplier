#!/usr/bin/env python3
"""Wave 4 (`v40`): Massive Leak-Free 160-Token Macro-IR v4 Corpus Builder.

Extends `v38` (`v38_sft_train.jsonl` / `v38_sft_val.jsonl`) with ~2,500+ fresh
Wasmtime-verified canonical 160-token specs targeting:
  1. `long_gt_48` multi-loop & multi-phase programs (50..124 tokens, 2..5 locals)
  2. Rich `memory_and_slices` (`i32` / `u8` / `i64` / 2-slice / multi-pass / in-place mutate)
  3. Rich `bitwise_logic`, `scalar_arith`, `i64`, `f32`, and dense coverage (>= 40 specs)
     of ALL 33 Macro-IR v4 opcodes (`127..159`), with diverse natural-language phrasings
     matching autonomous `prompt_only` queries.

STRICT M0 ISOLATION:
  - NEVER reads `sealed_600_cohort_1` or `sealed_600_cohort_2`.
  - Applies exact normalized prompt + 5-gram overlap filter against BOTH
    `eval_bundle_296.json` AND `benchmarks/research_v1/pilot_120/prompts.jsonl`.
  - Verifies EVERY generated spec via `target/release/manifold` (0 failed specs).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import struct
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from build_v38_loop_corpus import (  # noqa: E402
    CANON_160_SET,
    NEW_V4_TOKENS,
    _ce,
    _clz32,
    _ctz32,
    _f32,
    _for_range,
    _for_step,
    _i32,
    _i64,
    _norm_prompt,
    _popcnt32,
    _ref_is_prime,
    _rotl32,
    _rotr32,
    _sig_id_for_row,
    _trunc_div,
    _trunc_rem,
    _u32,
    _u64,
    _while_loop,
)
from train_typed_v2 import TYPED_NAME_TO_ID  # noqa: E402
from vectorcompiler import ManifoldClient  # noqa: E402

V38_TRAIN = Path("/tmp/vc-cache/v40_data/v38_sft_train.jsonl")
V38_VAL = Path("/tmp/vc-cache/v40_data/v38_sft_val.jsonl")
EVAL_296_PATH = Path("/tmp/vc-cache/v40_data/eval_bundle_296.json")
PILOT_120_PATH = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl"
OUT_DIR = Path("/tmp/vc-v40-build")


@dataclass
class V40Spec:
    family: str
    bucket: str  # "long_gt_48" | "memory" | "bitwise" | "loop" | "scalar_i64_f32"
    prompts: list[str]
    param_types: list[str]
    result_type: str
    locs: list[str]
    has_memory: bool
    tokens: list[str]
    cases_args: list[tuple[Any, ...]]
    ref_fn: Callable[..., Any]
    memory_pages: int | None = None
    mem_cases: list[dict[str, Any]] | None = None


def _pack_i32s(xs: list[int]) -> str:
    return b"".join(struct.pack("<i", _i32(x)) for x in xs).hex()


def _pack_u8s(xs: list[int]) -> str:
    return bytes(x & 0xFF for x in xs).hex()


def _pack_i64s(xs: list[int]) -> str:
    return b"".join(struct.pack("<q", _i64(x)) for x in xs).hex()


def _5grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < 5:
        return set()
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def _is_blocked_prompt(
    prompt: str, forb_prompts: set[str], forb_hashes: set[str], forb_5grams: set[tuple[str, ...]]
) -> bool:
    np_ = _norm_prompt(prompt)
    if np_ in forb_prompts:
        return True
    h = hashlib.sha256(np_.encode("utf-8")).hexdigest()
    if h in forb_hashes:
        return True
    grams = _5grams(prompt)
    # Require >= 2 matching 5-grams AND >= 60% overlap to avoid blocking generic phrasing like "return i32 result for"
    if len(grams) >= 3:
        hits = len(grams & forb_5grams)
        if hits >= 2 and (hits / len(grams)) >= 0.60:
            return True
    return False


def _gen_long_multi_loop_specs(rng: random.Random) -> list[V40Spec]:
    specs: list[V40Spec] = []

    # 1. Double sums: sum_{i=lo..a} sum_{j=lo..b} kernel(i, j) (1-param or 2-param)
    kernels = [
        ("i + j", ["local_get_1", "local_get_2", "i32_add"], lambda i, j: i + j),
        ("i * j", ["local_get_1", "local_get_2", "i32_mul"], lambda i, j: i * j),
        ("i ^ j", ["local_get_1", "local_get_2", "i32_xor"], lambda i, j: i ^ j),
        ("i & j", ["local_get_1", "local_get_2", "i32_and"], lambda i, j: i & j),
        ("i | j", ["local_get_1", "local_get_2", "i32_or"], lambda i, j: i | j),
        (
            "min(i, j)",
            ["local_get_1", "local_get_2", "local_get_1", "local_get_2", "i32_lt_s", "select"],
            lambda i, j: min(i, j),
        ),
        (
            "max(i, j)",
            ["local_get_1", "local_get_2", "local_get_1", "local_get_2", "i32_gt_s", "select"],
            lambda i, j: max(i, j),
        ),
        (
            "(i + j) * (i + j)",
            [
                "local_get_1",
                "local_get_2",
                "i32_add",
                "local_get_1",
                "local_get_2",
                "i32_add",
                "i32_mul",
            ],
            lambda i, j: (i + j) * (i + j),
        ),
        (
            "(i * i) + j",
            ["local_get_1", "local_get_1", "i32_mul", "local_get_2", "i32_add"],
            lambda i, j: i * i + j,
        ),
        (
            "i + (j * j)",
            ["local_get_1", "local_get_2", "local_get_2", "i32_mul", "i32_add"],
            lambda i, j: i + j * j,
        ),
        (
            "i * j + i",
            ["local_get_1", "local_get_2", "i32_mul", "local_get_1", "i32_add"],
            lambda i, j: i * j + i,
        ),
        (
            "i * j + j",
            ["local_get_1", "local_get_2", "i32_mul", "local_get_2", "i32_add"],
            lambda i, j: i * j + j,
        ),
    ]
    # 1a. Square double sums (i=1..a, j=1..a) with various offsets, multipliers, and mod filters
    for kname, ktoks, kfn in kernels:
        for lo in (0, 1):
            for c_mul in (1, 2, 3):
                # locals: 1=i, 2=j, 3=acc
                toks = [
                    "i32_const_0",
                    "local_set_3",
                    *_for_range(
                        1,
                        _ce(lo),
                        ["local_get_0"],
                        _for_range(
                            2,
                            _ce(lo),
                            ["local_get_0"],
                            [
                                "local_get_3",
                                *ktoks,
                                *([] if c_mul == 1 else [*_ce(c_mul), "i32_mul"]),
                                "i32_add",
                                "local_set_3",
                            ],
                            inclusive=True,
                        ),
                        inclusive=True,
                    ),
                    "local_get_3",
                ]
                if len(toks) > 124:
                    continue
                term_s = kname if c_mul == 1 else f"{c_mul} * ({kname})"

                def _make_ref(fn=kfn, lo_=lo, cm=c_mul):
                    def _rf(n: int) -> int:
                        n = min(_i32(n), 25)
                        s = 0
                        for i in range(lo_, n + 1):
                            for j in range(lo_, n + 1):
                                s = _i32(s + _i32(fn(i, j) * cm))
                        return s

                    return _rf

                specs.append(
                    V40Spec(
                        family="v40_double_sum_1p",
                        bucket="long_gt_48" if len(toks) > 48 else "loop",
                        prompts=[
                            f"Compute double sum of {term_s} for i={lo}..a and j={lo}..a.",
                            f"Return i32 nested loop sum of {term_s} over {lo} <= i, j <= a.",
                        ],
                        param_types=["i32"],
                        result_type="i32",
                        locs=["i32", "i32", "i32"],
                        has_memory=False,
                        tokens=toks,
                        cases_args=[(0,), (1,), (3,), (5,), (8,)],
                        ref_fn=_make_ref(),
                    )
                )

    # 1b. Rectangular 2-param double sums (i=lo..a, j=lo..b)
    # params: 0=a, 1=b; locals: 2=i, 3=j, 4=acc
    for kname, ktoks_12, kfn in kernels:
        ktoks = [t.replace("_1", "_2").replace("_2", "_3") if False else t for t in ktoks_12]
        # map carefully: local_get_1 -> local_get_2, local_get_2 -> local_get_3
        ktoks = [
            "local_get_3" if t == "local_get_2" else ("local_get_2" if t == "local_get_1" else t)
            for t in ktoks_12
        ]
        for lo in (0, 1):
            for op_cond in (None, "lt", "le", "ne"):
                if op_cond is None:
                    body_inner = ["local_get_4", *ktoks, "i32_add", "local_set_4"]
                    cond_desc = ""
                else:
                    cmp_tok = {"lt": "i32_lt_s", "le": "i32_le_s", "ne": "i32_ne"}[op_cond]
                    sym_c = {"lt": "<", "le": "<=", "ne": "!="}[op_cond]
                    body_inner = [
                        "local_get_2",
                        "local_get_3",
                        cmp_tok,
                        "if_void",
                        "local_get_4",
                        *ktoks,
                        "i32_add",
                        "local_set_4",
                        "end",
                    ]
                    cond_desc = f" where i {sym_c} j"
                toks = [
                    "i32_const_0",
                    "local_set_4",
                    *_for_range(
                        2,
                        _ce(lo),
                        ["local_get_0"],
                        _for_range(3, _ce(lo), ["local_get_1"], body_inner, inclusive=True),
                        inclusive=True,
                    ),
                    "local_get_4",
                ]
                if len(toks) > 124:
                    continue

                def _make_ref2(fn=kfn, lo_=lo, oc=op_cond):
                    def _rf(a: int, b: int) -> int:
                        a, b = min(_i32(a), 18), min(_i32(b), 18)
                        s = 0
                        for i in range(lo_, a + 1):
                            for j in range(lo_, b + 1):
                                if oc == "lt" and not (i < j):
                                    continue
                                if oc == "le" and not (i <= j):
                                    continue
                                if oc == "ne" and i == j:
                                    continue
                                s = _i32(s + fn(i, j))
                        return s

                    return _rf

                specs.append(
                    V40Spec(
                        family="v40_double_sum_2p",
                        bucket="long_gt_48" if len(toks) > 48 else "loop",
                        prompts=[
                            f"Compute sum of {kname} over i={lo}..a, j={lo}..b{cond_desc}.",
                            f"Return i32 double sum for {lo}<=i<=a and {lo}<=j<=b{cond_desc} of {kname}.",
                        ],
                        param_types=["i32", "i32"],
                        result_type="i32",
                        locs=["i32", "i32", "i32"],
                        has_memory=False,
                        tokens=toks,
                        cases_args=[(0, 0), (3, 4), (5, 3), (6, 7)],
                        ref_fn=_make_ref2(),
                    )
                )

    # 1c. Count pairs (i, j) with 1<=i<=a, 1<=j<=b satisfying divisibility / mod / bitwise predicate
    pair_preds: list[tuple[str, list[str], Callable[[int, int], bool]]] = []
    for m in (2, 3, 4, 5, 6, 7, 8, 9, 10):
        pair_preds.append(
            (
                f"(i + j) mod {m} == 0",
                ["local_get_2", "local_get_3", "i32_add", *_ce(m), "i32_rem_s", "i32_eqz"],
                lambda i, j, m_=m: (i + j) % m_ == 0,
            )
        )
        pair_preds.append(
            (
                f"(i * j) mod {m} == 0",
                ["local_get_2", "local_get_3", "i32_mul", *_ce(m), "i32_rem_s", "i32_eqz"],
                lambda i, j, m_=m: (i * j) % m_ == 0,
            )
        )
        pair_preds.append(
            (
                f"(i ^ j) < {m}",
                ["local_get_2", "local_get_3", "i32_xor", *_ce(m), "i32_lt_s"],
                lambda i, j, m_=m: (i ^ j) < m_,
            )
        )
        pair_preds.append(
            (
                f"(i & j) == {m % 4}",
                ["local_get_2", "local_get_3", "i32_and", *_ce(m % 4), "i32_eq"],
                lambda i, j, r_=m % 4: (i & j) == r_,
            )
        )
    pair_preds.append(
        (
            "i divides j",
            ["local_get_3", "local_get_2", "i32_rem_s", "i32_eqz"],
            lambda i, j: j % i == 0,
        )
    )
    pair_preds.append(
        (
            "i is coprime with j",
            # placeholder handled below
            [],
            lambda i, j: math.gcd(i, j) == 1,
        )
    )
    for pdesc, ptoks, pfn in pair_preds:
        if not ptoks:
            continue
        toks = [
            "i32_const_0",
            "local_set_4",
            *_for_range(
                2,
                ["i32_const_1"],
                ["local_get_0"],
                _for_range(
                    3,
                    ["i32_const_1"],
                    ["local_get_1"],
                    [
                        *ptoks,
                        "if_void",
                        "local_get_4",
                        "i32_const_1",
                        "i32_add",
                        "local_set_4",
                        "end",
                    ],
                    inclusive=True,
                ),
                inclusive=True,
            ),
            "local_get_4",
        ]
        if len(toks) > 124:
            continue

        def _make_pc(fn=pfn):
            def _rf(a: int, b: int) -> int:
                a, b = min(_i32(a), 20), min(_i32(b), 20)
                return sum(1 for i in range(1, a + 1) for j in range(1, b + 1) if fn(i, j))

            return _rf

        specs.append(
            V40Spec(
                family="v40_double_count_2p",
                bucket="long_gt_48" if len(toks) > 48 else "loop",
                prompts=[
                    f"Count pairs (i, j) with 1 <= i <= a, 1 <= j <= b where {pdesc}.",
                    f"Return i32 count of integer pairs in [1..a] x [1..b] satisfying {pdesc}.",
                ],
                param_types=["i32", "i32"],
                result_type="i32",
                locs=["i32", "i32", "i32"],
                has_memory=False,
                tokens=toks,
                cases_args=[(0, 0), (4, 5), (7, 6), (10, 8)],
                ref_fn=_make_pc(),
            )
        )

    # 2. Prime & divisor nested loops (pi(a), sum primes <= a, divisor counts/sums, filter by divisor count)
    # 2a. Count primes <= a with various post-transforms & lower bounds
    for lo in (2, 3, 5, 10, 20):
        for mode in ("count", "sum", "xor", "sum_sq"):
            # params: 0=a; locals: 1=n, 2=d, 3=is_p, 4=acc
            inner_chk = _while_loop(
                [
                    "local_get_2",
                    "local_get_2",
                    "i32_mul",
                    "local_get_1",
                    "i32_le_s",
                    "local_get_3",
                    "i32_and",
                ],
                [
                    "local_get_1",
                    "local_get_2",
                    "i32_rem_s",
                    "i32_eqz",
                    "if_void",
                    "i32_const_0",
                    "local_set_3",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            )
            upd = {
                "count": ["local_get_4", "i32_const_1", "i32_add", "local_set_4"],
                "sum": ["local_get_4", "local_get_1", "i32_add", "local_set_4"],
                "xor": ["local_get_4", "local_get_1", "i32_xor", "local_set_4"],
                "sum_sq": [
                    "local_get_4",
                    "local_get_1",
                    "local_get_1",
                    "i32_mul",
                    "i32_add",
                    "local_set_4",
                ],
            }[mode]
            toks = [
                "i32_const_0",
                "local_set_4",
                *_for_range(
                    1,
                    _ce(lo),
                    ["local_get_0"],
                    [
                        "i32_const_1",
                        "local_set_3",
                        "i32_const_2",
                        "local_set_2",
                        *inner_chk,
                        "local_get_3",
                        "if_void",
                        *upd,
                        "end",
                    ],
                    inclusive=True,
                ),
                "local_get_4",
            ]
            if len(toks) > 124:
                continue

            def _make_pr(lo_=lo, mode_=mode):
                def _rf(a: int) -> int:
                    a = min(_i32(a), 80)
                    acc = 0
                    for n in range(lo_, a + 1):
                        if _ref_is_prime(n):
                            if mode_ == "count":
                                acc += 1
                            elif mode_ == "sum":
                                acc = _i32(acc + n)
                            elif mode_ == "xor":
                                acc ^= n
                            else:
                                acc = _i32(acc + n * n)
                    return _i32(acc)

                return _rf

            desc = {
                "count": f"Count primes between {lo} and a inclusive.",
                "sum": f"Sum all prime numbers from {lo} to a inclusive.",
                "xor": f"Compute XOR of all prime numbers from {lo} to a inclusive.",
                "sum_sq": f"Sum squares of all primes from {lo} to a inclusive.",
            }[mode]
            specs.append(
                V40Spec(
                    family="v40_prime_nested_loop",
                    bucket="long_gt_48",
                    prompts=[desc, f"Return i32 result: {desc}"],
                    param_types=["i32"],
                    result_type="i32",
                    locs=["i32", "i32", "i32", "i32"],
                    has_memory=False,
                    tokens=toks,
                    cases_args=[(1,), (10,), (20,), (35,), (50,)],
                    ref_fn=_make_pr(),
                )
            )

    # 2b. Count integers 1..a with exactly k divisors (nested divisor count loop)
    # params: 0=a; locals: 1=n, 2=d, 3=cnt, 4=ans
    for k_div in (2, 3, 4, 6, 8):
        for cmp_kind in ("eq", "ge", "le"):
            cmp_tok = {"eq": "i32_eq", "ge": "i32_ge_s", "le": "i32_le_s"}[cmp_kind]
            cmp_w = {"eq": "exactly", "ge": "at least", "le": "at most"}[cmp_kind]
            toks = [
                "i32_const_0",
                "local_set_4",
                *_for_range(
                    1,
                    ["i32_const_1"],
                    ["local_get_0"],
                    [
                        "i32_const_0",
                        "local_set_3",
                        *_for_range(
                            2,
                            ["i32_const_1"],
                            ["local_get_1"],
                            [
                                "local_get_1",
                                "local_get_2",
                                "i32_rem_s",
                                "i32_eqz",
                                "if_void",
                                "local_get_3",
                                "i32_const_1",
                                "i32_add",
                                "local_set_3",
                                "end",
                            ],
                            inclusive=True,
                        ),
                        "local_get_3",
                        *_ce(k_div),
                        cmp_tok,
                        "if_void",
                        "local_get_4",
                        "i32_const_1",
                        "i32_add",
                        "local_set_4",
                        "end",
                    ],
                    inclusive=True,
                ),
                "local_get_4",
            ]
            if len(toks) > 124:
                continue

            def _make_dv(k_=k_div, ck=cmp_kind):
                def _rf(a: int) -> int:
                    a = min(_i32(a), 60)
                    ans = 0
                    for n in range(1, a + 1):
                        dc = sum(1 for d in range(1, n + 1) if n % d == 0)
                        if (
                            (ck == "eq" and dc == k_)
                            or (ck == "ge" and dc >= k_)
                            or (ck == "le" and dc <= k_)
                        ):
                            ans += 1
                    return ans

                return _rf

            specs.append(
                V40Spec(
                    family="v40_divisor_filter_nested",
                    bucket="long_gt_48",
                    prompts=[
                        f"Count integers from 1 to a having {cmp_w} {k_div} positive divisors.",
                        f"Return i32 count of n in 1..a with divisor count {cmp_w} {k_div}.",
                    ],
                    param_types=["i32"],
                    result_type="i32",
                    locs=["i32", "i32", "i32", "i32"],
                    has_memory=False,
                    tokens=toks,
                    cases_args=[(1,), (6,), (12,), (24,), (40,)],
                    ref_fn=_make_dv(),
                )
            )

    # 2c. Total divisor count / sum across 1..a (sum_{n=1..a} d(n) / sigma(n))
    for mode in ("cnt", "sum", "even_cnt", "odd_sum"):
        cond_toks = {
            "cnt": ["local_get_1", "local_get_2", "i32_rem_s", "i32_eqz"],
            "sum": ["local_get_1", "local_get_2", "i32_rem_s", "i32_eqz"],
            "even_cnt": [
                "local_get_1",
                "local_get_2",
                "i32_rem_s",
                "i32_eqz",
                "local_get_2",
                "i32_const_1",
                "i32_and",
                "i32_eqz",
                "i32_and",
            ],
            "odd_sum": [
                "local_get_1",
                "local_get_2",
                "i32_rem_s",
                "i32_eqz",
                "local_get_2",
                "i32_const_1",
                "i32_and",
                "i32_and",
            ],
        }[mode]
        add_tok = "i32_const_1" if "cnt" in mode else "local_get_2"
        toks = [
            "i32_const_0",
            "local_set_3",
            *_for_range(
                1,
                ["i32_const_1"],
                ["local_get_0"],
                _for_range(
                    2,
                    ["i32_const_1"],
                    ["local_get_1"],
                    [
                        *cond_toks,
                        "if_void",
                        "local_get_3",
                        add_tok,
                        "i32_add",
                        "local_set_3",
                        "end",
                    ],
                    inclusive=True,
                ),
                inclusive=True,
            ),
            "local_get_3",
        ]
        if len(toks) <= 124:

            def _make_sd(mode_=mode):
                def _rf(a: int) -> int:
                    a = min(_i32(a), 60)
                    s = 0
                    for n in range(1, a + 1):
                        for d in range(1, n + 1):
                            if n % d == 0:
                                if mode_ == "cnt":
                                    s += 1
                                elif mode_ == "sum":
                                    s += d
                                elif mode_ == "even_cnt" and d % 2 == 0:
                                    s += 1
                                elif mode_ == "odd_sum" and d % 2 == 1:
                                    s += d
                    return _i32(s)

                return _rf

            lbl = {
                "cnt": "total count of divisors across all integers 1..a",
                "sum": "sum of all divisors across integers 1..a",
                "even_cnt": "total count of even divisors across integers 1..a",
                "odd_sum": "sum of odd divisors across integers 1..a",
            }[mode]
            specs.append(
                V40Spec(
                    family="v40_divisor_total_nested",
                    bucket="long_gt_48",
                    prompts=[f"Compute the {lbl}.", f"Return i32 {lbl}."],
                    param_types=["i32"],
                    result_type="i32",
                    locs=["i32", "i32", "i32"],
                    has_memory=False,
                    tokens=toks,
                    cases_args=[(1,), (5,), (10,), (20,), (30,)],
                    ref_fn=_make_sd(),
                )
            )

    # 3. Sequential 2-phase loops: Phase 1 computes sequence/power/factorial, Phase 2 computes digit-sum/popcnt/rev/divisors
    # params: 0=a; locals: 1=x/acc1, 2=y/acc2, 3=i, 4=tmp
    for p1_name, p1_toks, p1_fn in [
        (
            "factorial(a)",
            [
                "i32_const_1",
                "local_set_1",
                *_for_range(
                    3,
                    ["i32_const_1"],
                    ["local_get_0"],
                    ["local_get_1", "local_get_3", "i32_mul", "local_set_1"],
                    inclusive=True,
                ),
            ],
            lambda a: math.factorial(max(0, min(a, 12))),
        ),
        (
            "fibonacci(a)",
            [
                "i32_const_0",
                "local_set_1",
                "i32_const_1",
                "local_set_2",
                *_for_range(
                    3,
                    ["i32_const_1"],
                    ["local_get_0"],
                    [
                        "local_get_1",
                        "local_get_2",
                        "i32_add",
                        "local_set_4",
                        "local_get_2",
                        "local_set_1",
                        "local_get_4",
                        "local_set_2",
                    ],
                    inclusive=True,
                ),
            ],
            lambda a: (lambda x: x)(0),
        ),
        (
            "sum(1..a)",
            [
                "i32_const_0",
                "local_set_1",
                *_for_range(
                    3,
                    ["i32_const_1"],
                    ["local_get_0"],
                    ["local_get_1", "local_get_3", "i32_add", "local_set_1"],
                    inclusive=True,
                ),
            ],
            lambda a: sum(range(1, max(0, min(a, 200)) + 1)),
        ),
        (
            "sum of squares 1..a",
            [
                "i32_const_0",
                "local_set_1",
                *_for_range(
                    3,
                    ["i32_const_1"],
                    ["local_get_0"],
                    [
                        "local_get_1",
                        "local_get_3",
                        "local_get_3",
                        "i32_mul",
                        "i32_add",
                        "local_set_1",
                    ],
                    inclusive=True,
                ),
            ],
            lambda a: sum(i * i for i in range(1, max(0, min(a, 100)) + 1)),
        ),
        (
            "sum of cubes 1..a",
            [
                "i32_const_0",
                "local_set_1",
                *_for_range(
                    3,
                    ["i32_const_1"],
                    ["local_get_0"],
                    [
                        "local_get_1",
                        "local_get_3",
                        "local_get_3",
                        "i32_mul",
                        "local_get_3",
                        "i32_mul",
                        "i32_add",
                        "local_set_1",
                    ],
                    inclusive=True,
                ),
            ],
            lambda a: _i32(sum(i * i * i for i in range(1, max(0, min(a, 40)) + 1))),
        ),
    ]:
        if p1_name == "fibonacci(a)":

            def _fib_fn(n: int) -> int:
                x, y = 0, 1
                for _ in range(max(0, min(n, 40))):
                    x, y = y, _i32(x + y)
                return x

            p1_fn = _fib_fn
        # Phase 2 options reading local_1 (value >= 0) -> local_2 result
        for base in (2, 8, 10, 16):
            p2_dsum = [
                "i32_const_0",
                "local_set_2",
                *_while_loop(
                    ["local_get_1", "i32_const_0", "i32_gt_s"],
                    [
                        "local_get_2",
                        "local_get_1",
                        *_ce(base),
                        "i32_rem_s",
                        "i32_add",
                        "local_set_2",
                        "local_get_1",
                        *_ce(base),
                        "i32_div_s",
                        "local_set_1",
                    ],
                ),
                "local_get_2",
            ]
            toks = [*p1_toks, *p2_dsum]
            if len(toks) <= 124:

                def _make_p12(f1=p1_fn, b_=base):
                    def _rf(a: int) -> int:
                        v = f1(min(_i32(a), 12 if "fact" in str(f1) else 30))
                        v = abs(v)
                        s = 0
                        while v > 0:
                            s += v % b_
                            v //= b_
                        return s

                    return _rf

                # Bind safe cap explicitly
                is_fact = "factorial" in p1_name
                is_fib = "fibonacci" in p1_name
                cap = 11 if is_fact else (25 if is_fib else 40)

                def _make_p12_safe(f1=p1_fn, b_=base, cap_=cap):
                    def _rf(a: int) -> int:
                        v = _i32(f1(max(0, min(_i32(a), cap_))))
                        s = 0
                        while v > 0:
                            s += v % b_
                            v //= b_
                        return _i32(s)

                    return _rf

                cases = (
                    [(0,), (1,), (5,), (8,), (10,)]
                    if is_fact
                    else [(0,), (5,), (10,), (15,), (20,)]
                )
                specs.append(
                    V40Spec(
                        family="v40_twophase_seq_digitsum",
                        bucket="long_gt_48" if len(toks) > 48 else "loop",
                        prompts=[
                            f"Compute the base-{base} digit sum of {p1_name}.",
                            f"First compute {p1_name}, then return the sum of its digits in base {base}.",
                        ],
                        param_types=["i32"],
                        result_type="i32",
                        locs=["i32", "i32", "i32", "i32"],
                        has_memory=False,
                        tokens=toks,
                        cases_args=cases,
                        ref_fn=_make_p12_safe(),
                    )
                )

        # Phase 2: count divisors of p1_name
        p2_dcnt = [
            "i32_const_0",
            "local_set_2",
            *_for_range(
                3,
                ["i32_const_1"],
                ["local_get_1"],
                [
                    "local_get_1",
                    "local_get_3",
                    "i32_rem_s",
                    "i32_eqz",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                    "end",
                ],
                inclusive=True,
            ),
            "local_get_2",
        ]
        toks = [*p1_toks, *p2_dcnt]
        if len(toks) <= 124 and "factorial" not in p1_name:
            cap = 15 if "fibonacci" in p1_name else (10 if "cubes" in p1_name else 18)

            def _make_p1d(f1=p1_fn, cap_=cap):
                def _rf(a: int) -> int:
                    v = _i32(f1(max(0, min(_i32(a), cap_))))
                    if v <= 0:
                        return 0
                    return sum(1 for d in range(1, v + 1) if v % d == 0)

                return _rf

            specs.append(
                V40Spec(
                    family="v40_twophase_seq_divcount",
                    bucket="long_gt_48",
                    prompts=[
                        f"Compute the number of positive divisors of {p1_name}.",
                        f"First compute v = {p1_name}, then count divisors of v.",
                    ],
                    param_types=["i32"],
                    result_type="i32",
                    locs=["i32", "i32", "i32", "i32"],
                    has_memory=False,
                    tokens=toks,
                    cases_args=[(1,), (3,), (5,), (7,), (9,)],
                    ref_fn=_make_p1d(),
                )
            )

    # 4. Sequential 2-phase series combinations: sum(i^p1) op sum(i^p2)
    for k1 in (1, 2, 3):
        for k2 in (1, 2, 3):
            if k1 == k2:
                continue
            for comb_name, comb_tok, comb_fn in [
                ("minus", "i32_sub", lambda x, y: _i32(x - y)),
                ("xor", "i32_xor", lambda x, y: _i32(x ^ y)),
                ("plus", "i32_add", lambda x, y: _i32(x + y)),
            ]:
                p1_expr = ["local_get_3"] * k1
                for _ in range(k1 - 1):
                    p1_expr.append("i32_mul")
                p2_expr = ["local_get_3"] * k2
                for _ in range(k2 - 1):
                    p2_expr.append("i32_mul")
                toks = [
                    "i32_const_0",
                    "local_set_1",
                    *_for_range(
                        3,
                        ["i32_const_1"],
                        ["local_get_0"],
                        ["local_get_1", *p1_expr, "i32_add", "local_set_1"],
                        inclusive=True,
                    ),
                    "i32_const_0",
                    "local_set_2",
                    *_for_range(
                        3,
                        ["i32_const_1"],
                        ["local_get_0"],
                        ["local_get_2", *p2_expr, "i32_add", "local_set_2"],
                        inclusive=True,
                    ),
                    "local_get_1",
                    "local_get_2",
                    comb_tok,
                ]
                if len(toks) <= 124:

                    def _make_sc(k1_=k1, k2_=k2, cf=comb_fn):
                        def _rf(a: int) -> int:
                            a = max(0, min(_i32(a), 30))
                            s1 = _i32(sum(i**k1_ for i in range(1, a + 1)))
                            s2 = _i32(sum(i**k2_ for i in range(1, a + 1)))
                            return cf(s1, s2)

                        return _rf

                    specs.append(
                        V40Spec(
                            family="v40_twophase_power_sums",
                            bucket="long_gt_48",
                            prompts=[
                                f"Compute (sum_{{i=1..a}} i^{k1}) {comb_name} (sum_{{i=1..a}} i^{k2}).",
                                f"In two loops from 1 to a, combine sum of i^{k1} {comb_name} sum of i^{k2}.",
                            ],
                            param_types=["i32"],
                            result_type="i32",
                            locs=["i32", "i32", "i32"],
                            has_memory=False,
                            tokens=toks,
                            cases_args=[(0,), (1,), (4,), (7,), (10,)],
                            ref_fn=_make_sc(),
                        )
                    )

    # 5. Parameterized 3-term linear recurrences (Tribonacci, Padovan, custom weights)
    # params: 0=a; locals: 1=x, 2=y, 3=z, 4=nxt, 5=i
    for c1, c2, c3, i0, i1, i2, label in [
        (1, 1, 1, 0, 0, 1, "Tribonacci"),
        (1, 1, 0, 1, 1, 1, "Padovan"),
        (2, 1, 1, 0, 1, 2, "weighted 3-term (2*x + y + z)"),
        (1, 2, 1, 1, 1, 2, "weighted 3-term (x + 2*y + z)"),
        (1, 1, 2, 0, 1, 1, "weighted 3-term (x + y + 2*z)"),
        (1, 2, 3, 0, 1, 1, "weighted 3-term (x + 2*y + 3*z)"),
        (2, 1, 0, 0, 1, 1, "Pell-like 3-term"),
        (1, 0, 2, 1, 2, 3, "skip-term recurrence"),
        (3, 1, 1, 1, 0, 1, "weighted 3-term (3*x + y + z)"),
        (1, 3, 1, 0, 1, 1, "weighted 3-term (x + 3*y + z)"),
    ]:
        for add_k in (0, 1, 2, 3):
            terms = []
            if c1:
                terms.append(["local_get_3"] if c1 == 1 else ["local_get_3", *_ce(c1), "i32_mul"])
            if c2:
                terms.append(["local_get_2"] if c2 == 1 else ["local_get_2", *_ce(c2), "i32_mul"])
            if c3:
                terms.append(["local_get_1"] if c3 == 1 else ["local_get_1", *_ce(c3), "i32_mul"])
            rec_expr = list(terms[0])
            for t in terms[1:]:
                rec_expr.extend(t)
                rec_expr.append("i32_add")
            if add_k:
                rec_expr.extend([*_ce(add_k), "i32_add"])
            toks = [
                *_ce(i0),
                "local_set_1",
                *_ce(i1),
                "local_set_2",
                *_ce(i2),
                "local_set_3",
                *_for_range(
                    5,
                    ["i32_const_1"],
                    ["local_get_0"],
                    [
                        *rec_expr,
                        "local_set_4",
                        "local_get_2",
                        "local_set_1",
                        "local_get_3",
                        "local_set_2",
                        "local_get_4",
                        "local_set_3",
                    ],
                    inclusive=True,
                ),
                "local_get_1",
            ]
            if len(toks) > 124:
                continue

            def _make_rec3(c1_=c1, c2_=c2, c3_=c3, a0=i0, a1=i1, a2=i2, ak=add_k):
                def _rf(n: int) -> int:
                    x, y, z = a0, a1, a2
                    for _ in range(max(0, min(_i32(n), 20))):
                        nxt = _i32(c1_ * z + c2_ * y + c3_ * x + ak)
                        x, y, z = y, z, nxt
                    return _i32(x)

                return _rf

            extra = f" + {add_k}" if add_k else ""
            specs.append(
                V40Spec(
                    family="v40_recurrence_3term",
                    bucket="long_gt_48" if len(toks) > 48 else "loop",
                    prompts=[
                        f"Compute {label} recurrence T(n) = {c1}*T(n-1) + {c2}*T(n-2) + {c3}*T(n-3){extra} with T(0)={i0}, T(1)={i1}, T(2)={i2} at n=a.",
                        f"Return i32 T(a) for recurrence ({i0},{i1},{i2}) step {c1}*z+{c2}*y+{c3}*x{extra}.",
                    ],
                    param_types=["i32"],
                    result_type="i32",
                    locs=["i32", "i32", "i32", "i32", "i32"],
                    has_memory=False,
                    tokens=toks,
                    cases_args=[(0,), (1,), (3,), (6,), (10,)],
                    ref_fn=_make_rec3(),
                )
            )

    # 6. Modular exponentiation (a^b mod m) & iterative pow_mod with varied moduli
    # params: 0=a, 1=b; locals: 2=res, 3=base, 4=exp
    for mod_m in (7, 10, 13, 17, 19, 31, 64, 97, 100, 101, 127, 255, 256, 1000):
        m_expr = ["i32_const_100", "i32_const_10", "i32_mul"] if mod_m == 1000 else _ce(mod_m)
        toks = [
            "i32_const_1",
            "local_set_2",
            "local_get_0",
            *m_expr,
            "i32_rem_u",
            "local_set_3",
            "local_get_1",
            "local_set_4",
            *_while_loop(
                ["local_get_4", "i32_const_0", "i32_gt_s"],
                [
                    "local_get_4",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_2",
                    "local_get_3",
                    "i32_mul",
                    *m_expr,
                    "i32_rem_u",
                    "local_set_2",
                    "end",
                    "local_get_3",
                    "local_get_3",
                    "i32_mul",
                    *m_expr,
                    "i32_rem_u",
                    "local_set_3",
                    "local_get_4",
                    "i32_const_1",
                    "i32_shr_u",
                    "local_set_4",
                ],
            ),
            "local_get_2",
        ]
        if len(toks) > 124:
            continue

        def _make_pm(m_=mod_m):
            def _rf(a: int, b: int) -> int:
                return _i32(pow(_u32(a) % m_, max(0, min(_i32(b), 1000)), m_))

            return _rf

        specs.append(
            V40Spec(
                family="v40_modpow_binary",
                bucket="long_gt_48",
                prompts=[
                    f"Compute modular exponentiation a^b mod {mod_m} using binary exponentiation.",
                    f"Return i32 (a ** b) mod {mod_m} via fast exponentiation loop.",
                ],
                param_types=["i32", "i32"],
                result_type="i32",
                locs=["i32", "i32", "i32"],
                has_memory=False,
                tokens=toks,
                cases_args=[(2, 0), (3, 5), (7, 13), (12, 19), (5, 25)],
                ref_fn=_make_pm(),
            )
        )

    # 7. Base-b digit reversal & palindrome check (long loops)
    for base in (2, 3, 4, 8, 10, 12, 16):
        # 7a. Reverse digits of a in base b
        # params: 0=a; locals: 1=x, 2=rev
        toks_rev = [
            "local_get_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while_loop(
                ["local_get_1", "i32_const_0", "i32_gt_s"],
                [
                    "local_get_2",
                    *_ce(base),
                    "i32_mul",
                    "local_get_1",
                    *_ce(base),
                    "i32_rem_s",
                    "i32_add",
                    "local_set_2",
                    "local_get_1",
                    *_ce(base),
                    "i32_div_s",
                    "local_set_1",
                ],
            ),
            "local_get_2",
        ]
        # 7b. Count palindromes in 1..a in base b (NESTED! long_gt_48!)
        # params: 0=a; locals: 1=n, 2=x, 3=rev, 4=cnt
        toks_pal = [
            "i32_const_0",
            "local_set_4",
            *_for_range(
                1,
                ["i32_const_1"],
                ["local_get_0"],
                [
                    "local_get_1",
                    "local_set_2",
                    "i32_const_0",
                    "local_set_3",
                    *_while_loop(
                        ["local_get_2", "i32_const_0", "i32_gt_s"],
                        [
                            "local_get_3",
                            *_ce(base),
                            "i32_mul",
                            "local_get_2",
                            *_ce(base),
                            "i32_rem_s",
                            "i32_add",
                            "local_set_3",
                            "local_get_2",
                            *_ce(base),
                            "i32_div_s",
                            "local_set_2",
                        ],
                    ),
                    "local_get_3",
                    "local_get_1",
                    "i32_eq",
                    "if_void",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                    "end",
                ],
                inclusive=True,
            ),
            "local_get_4",
        ]
        if len(toks_rev) <= 124:

            def _make_rv(b_=base):
                def _rf(a: int) -> int:
                    x, r = _i32(a), 0
                    while x > 0:
                        r = _i32(r * b_ + x % b_)
                        x //= b_
                    return r

                return _rf

            specs.append(
                V40Spec(
                    family="v40_digit_reverse_base",
                    bucket="long_gt_48" if len(toks_rev) > 48 else "loop",
                    prompts=[
                        f"Reverse the base-{base} digits of positive integer a.",
                        f"Return i32 base-{base} digit reversal of a.",
                    ],
                    param_types=["i32"],
                    result_type="i32",
                    locs=["i32", "i32"],
                    has_memory=False,
                    tokens=toks_rev,
                    cases_args=[(0,), (1,), (13,), (123,), (4567,)],
                    ref_fn=_make_rv(),
                )
            )
        if len(toks_pal) <= 124:

            def _make_pcnt(b_=base):
                def _rf(a: int) -> int:
                    a = max(0, min(_i32(a), 150))
                    cnt = 0
                    for n in range(1, a + 1):
                        x, r = n, 0
                        while x > 0:
                            r = r * b_ + x % b_
                            x //= b_
                        if r == n:
                            cnt += 1
                    return cnt

                return _rf

            specs.append(
                V40Spec(
                    family="v40_palindrome_count_nested",
                    bucket="long_gt_48",
                    prompts=[
                        f"Count how many integers from 1 to a are palindromes in base {base}.",
                        f"Return i32 count of base-{base} palindromic numbers in 1..a.",
                    ],
                    param_types=["i32"],
                    result_type="i32",
                    locs=["i32", "i32", "i32", "i32"],
                    has_memory=False,
                    tokens=toks_pal,
                    cases_args=[(1,), (10,), (30,), (60,), (100,)],
                    ref_fn=_make_pcnt(),
                )
            )

    # 8. Count integers 1..a with digit-sum divisible by m (nested loop)
    for base in (2, 10, 16):
        for m in (2, 3, 4, 5, 7):
            toks = [
                "i32_const_0",
                "local_set_4",
                *_for_range(
                    1,
                    ["i32_const_1"],
                    ["local_get_0"],
                    [
                        "local_get_1",
                        "local_set_2",
                        "i32_const_0",
                        "local_set_3",
                        *_while_loop(
                            ["local_get_2", "i32_const_0", "i32_gt_s"],
                            [
                                "local_get_3",
                                "local_get_2",
                                *_ce(base),
                                "i32_rem_s",
                                "i32_add",
                                "local_set_3",
                                "local_get_2",
                                *_ce(base),
                                "i32_div_s",
                                "local_set_2",
                            ],
                        ),
                        "local_get_3",
                        *_ce(m),
                        "i32_rem_s",
                        "i32_eqz",
                        "if_void",
                        "local_get_4",
                        "i32_const_1",
                        "i32_add",
                        "local_set_4",
                        "end",
                    ],
                    inclusive=True,
                ),
                "local_get_4",
            ]
            if len(toks) <= 124:

                def _make_dsm(b_=base, m_=m):
                    def _rf(a: int) -> int:
                        a = max(0, min(_i32(a), 150))
                        cnt = 0
                        for n in range(1, a + 1):
                            x, s = n, 0
                            while x > 0:
                                s += x % b_
                                x //= b_
                            if s % m_ == 0:
                                cnt += 1
                        return cnt

                    return _rf

                specs.append(
                    V40Spec(
                        family="v40_digitsum_filter_nested",
                        bucket="long_gt_48",
                        prompts=[
                            f"Count integers from 1 to a whose base-{base} digit sum is divisible by {m}.",
                            f"Return i32 count of n in 1..a with digit_sum_base{base}(n) mod {m} == 0.",
                        ],
                        param_types=["i32"],
                        result_type="i32",
                        locs=["i32", "i32", "i32", "i32"],
                        has_memory=False,
                        tokens=toks,
                        cases_args=[(1,), (10,), (25,), (50,), (80,)],
                        ref_fn=_make_dsm(),
                    )
                )

    # 9. Collatz max value + step count variants & nested sum of Collatz steps (1..a)
    # 9a. Sum of Collatz steps for 1..a (nested!)
    for mode in ("steps", "max_steps", "odd_steps"):
        step_upd = (
            ["local_get_3", "i32_const_1", "i32_add", "local_set_3"]
            if mode != "odd_steps"
            else [
                "local_get_2",
                "i32_const_1",
                "i32_and",
                "if_void",
                "local_get_3",
                "i32_const_1",
                "i32_add",
                "local_set_3",
                "end",
            ]
        )
        col_loop = _while_loop(
            ["local_get_2", "i32_const_1", "i32_gt_s"],
            [
                *step_upd,
                "local_get_2",
                "i32_const_1",
                "i32_and",
                "i32_eqz",
                "if_i32",
                "local_get_2",
                "i32_const_1",
                "i32_shr_s",
                "else",
                "local_get_2",
                "i32_const_3",
                "i32_mul",
                "i32_const_1",
                "i32_add",
                "end",
                "local_set_2",
            ],
        )
        if mode == "max_steps":
            acc_upd = [
                "local_get_3",
                "local_get_4",
                "i32_gt_s",
                "if_void",
                "local_get_3",
                "local_set_4",
                "end",
            ]
        else:
            acc_upd = ["local_get_4", "local_get_3", "i32_add", "local_set_4"]
        toks = [
            "i32_const_0",
            "local_set_4",
            *_for_range(
                1,
                ["i32_const_1"],
                ["local_get_0"],
                [
                    "local_get_1",
                    "local_set_2",
                    "i32_const_0",
                    "local_set_3",
                    *col_loop,
                    *acc_upd,
                ],
                inclusive=True,
            ),
            "local_get_4",
        ]
        if len(toks) <= 124:

            def _make_col_n(mode_=mode):
                def _rf(a: int) -> int:
                    a = max(1, min(_i32(a), 30))
                    acc = 0
                    for n in range(1, a + 1):
                        x, st = n, 0
                        while x > 1:
                            if mode_ != "odd_steps" or (x & 1):
                                st += 1
                            x = (x >> 1) if (x % 2 == 0) else (3 * x + 1)
                        acc = max(acc, st) if mode_ == "max_steps" else (acc + st)
                    return _i32(acc)

                return _rf

            lbl = {
                "steps": "total Collatz stopping steps across 1..a",
                "max_steps": "maximum Collatz stopping time among 1..a",
                "odd_steps": "total odd Collatz steps across 1..a",
            }[mode]
            specs.append(
                V40Spec(
                    family="v40_collatz_nested",
                    bucket="long_gt_48",
                    prompts=[f"Compute the {lbl}.", f"Return i32 {lbl}."],
                    param_types=["i32"],
                    result_type="i32",
                    locs=["i32", "i32", "i32", "i32"],
                    has_memory=False,
                    tokens=toks,
                    cases_args=[(1,), (5,), (10,), (15,), (20,)],
                    ref_fn=_make_col_n(),
                )
            )

    # 10. Multi-accumulator parameterized loop (3 accumulators & 4 locals -> > 48 tokens!)
    for step in (1, 2, 3):
        for c_a, c_b in ((1, 2), (2, 3), (3, 1), (2, 5), (4, 1)):
            for fin_op, fin_tok, fin_fn in [
                ("+", "i32_add", lambda x, y: _i32(x + y)),
                ("-", "i32_sub", lambda x, y: _i32(x - y)),
                ("^", "i32_xor", lambda x, y: _i32(x ^ y)),
            ]:
                # locals: 1=i, 2=acc1, 3=acc2, 4=acc3
                toks = [
                    "i32_const_0",
                    "local_set_2",
                    "i32_const_0",
                    "local_set_3",
                    "i32_const_1",
                    "local_set_4",
                    *_for_step(
                        1,
                        ["i32_const_1"],
                        ["local_get_0"],
                        step,
                        [
                            "local_get_2",
                            "local_get_1",
                            *_ce(c_a),
                            "i32_mul",
                            "i32_add",
                            "local_set_2",
                            "local_get_3",
                            "local_get_1",
                            "local_get_1",
                            "i32_mul",
                            "i32_add",
                            "local_set_3",
                            "local_get_4",
                            "local_get_1",
                            *_ce(c_b),
                            "i32_add",
                            "i32_xor",
                            "local_set_4",
                        ],
                        inclusive=True,
                    ),
                    "local_get_2",
                    "local_get_3",
                    fin_tok,
                    "local_get_4",
                    "i32_xor",
                ]
                if len(toks) > 124:
                    continue

                def _make_ma(st=step, ca=c_a, cb=c_b, ff=fin_fn):
                    def _rf(a: int) -> int:
                        a = min(_i32(a), 60)
                        acc1, acc2, acc3 = 0, 0, 1
                        i = 1
                        while i <= a:
                            acc1 = _i32(acc1 + i * ca)
                            acc2 = _i32(acc2 + i * i)
                            acc3 = _i32(acc3 ^ (i + cb))
                            i += st
                        return _i32(ff(acc1, acc2) ^ acc3)

                    return _rf

                specs.append(
                    V40Spec(
                        family="v40_multi_acc_long",
                        bucket="long_gt_48",
                        prompts=[
                            f"Loop i from 1 to a step {step}: acc1 += {c_a}*i, acc2 += i*i, acc3 ^= (i+{c_b}); return (acc1 {fin_op} acc2) ^ acc3.",
                            f"Return i32 multi-accumulator loop over 1..a step {step} with weights {c_a}, {c_b} and op {fin_op}.",
                        ],
                        param_types=["i32"],
                        result_type="i32",
                        locs=["i32", "i32", "i32", "i32"],
                        has_memory=False,
                        tokens=toks,
                        cases_args=[(0,), (1,), (5,), (10,), (15,)],
                        ref_fn=_make_ma(),
                    )
                )

    return specs


def _gen_memory_slice_specs(rng: random.Random) -> list[V40Spec]:
    specs: list[V40Spec] = []
    sample_i32_arrs = [
        [3, 9, -2, 7, 15, 0, -2, 11],
        [1, 2, 3, 4, 5, 6],
        [10, 8, 6, 4, 2],
        [-5, -1, -8, -3, -2],
        [7, 7, 2, 9, 9, 9, 1],
        [4, -3, 6, -1, 8, -2, 5],
        [0, 0, 5, 0, -3, 0],
        [12, 3, 18, 7, 21, 5, 14, 9],
    ]
    sample_u8_arrs = [
        [65, 66, 67, 48, 49, 97, 98, 32, 57],
        [10, 20, 30, 40, 255, 0, 128, 1],
        [72, 101, 108, 108, 111, 32, 87, 111, 114, 108, 100],
        [48, 49, 50, 51, 52, 53],
        [97, 97, 98, 98, 98, 99, 97],
        [5, 12, 99, 12, 200, 12, 3],
    ]

    # 1. Parameterized i32 slice reductions, counts, and searches with scalar parameter c
    # params: 0=ptr, 1=len, 2=c; locals: 3=i, 4=acc, 5=val
    for op_name, cmp_tok, cmp_fn in [
        (">", "i32_gt_s", lambda x, c: x > c),
        (">=", "i32_ge_s", lambda x, c: x >= c),
        ("<", "i32_lt_s", lambda x, c: x < c),
        ("<=", "i32_le_s", lambda x, c: x <= c),
        ("==", "i32_eq", lambda x, c: x == c),
        ("!=", "i32_ne", lambda x, c: x != c),
    ]:
        for mode in ("count", "sum", "xor", "max_val", "first_idx", "last_idx"):
            if mode == "count":
                init_toks = ["i32_const_0", "local_set_4"]
                upd = ["local_get_4", "i32_const_1", "i32_add", "local_set_4"]
                ret_toks = ["local_get_4"]

                def _rf_c(arr, c, cf=cmp_fn):
                    return sum(1 for x in arr if cf(x, c))

                desc = f"count elements {op_name} c"
            elif mode == "sum":
                init_toks = ["i32_const_0", "local_set_4"]
                upd = ["local_get_4", "local_get_5", "i32_add", "local_set_4"]
                ret_toks = ["local_get_4"]

                def _rf_c(arr, c, cf=cmp_fn):
                    return _i32(sum(x for x in arr if cf(x, c)))

                desc = f"sum elements {op_name} c"
            elif mode == "xor":
                init_toks = ["i32_const_0", "local_set_4"]
                upd = ["local_get_4", "local_get_5", "i32_xor", "local_set_4"]
                ret_toks = ["local_get_4"]

                def _rf_c(arr, c, cf=cmp_fn):
                    r = 0
                    for x in arr:
                        if cf(x, c):
                            r ^= x
                    return _i32(r)

                desc = f"XOR elements {op_name} c"
            elif mode == "max_val":
                init_toks = ["i32_const_-1", "local_set_4"]
                upd = [
                    "local_get_5",
                    "local_get_4",
                    "i32_gt_s",
                    "if_void",
                    "local_get_5",
                    "local_set_4",
                    "end",
                ]
                ret_toks = ["local_get_4"]

                def _rf_c(arr, c, cf=cmp_fn):
                    r = -1
                    for x in arr:
                        if cf(x, c) and x > r:
                            r = x
                    return _i32(r)

                desc = f"find maximum element {op_name} c (default -1)"
            elif mode == "first_idx":
                init_toks = ["i32_const_-1", "local_set_4"]
                upd = [
                    "local_get_4",
                    "i32_const_-1",
                    "i32_eq",
                    "if_void",
                    "local_get_3",
                    "local_set_4",
                    "end",
                ]
                ret_toks = ["local_get_4"]

                def _rf_c(arr, c, cf=cmp_fn):
                    for idx, x in enumerate(arr):
                        if cf(x, c):
                            return idx
                    return -1

                desc = f"find first index where element {op_name} c (or -1)"
            else:
                init_toks = ["i32_const_-1", "local_set_4"]
                upd = ["local_get_3", "local_set_4"]
                ret_toks = ["local_get_4"]

                def _rf_c(arr, c, cf=cmp_fn):
                    r = -1
                    for idx, x in enumerate(arr):
                        if cf(x, c):
                            r = idx
                    return r

                desc = f"find last index where element {op_name} c (or -1)"

            toks = [
                *init_toks,
                *_for_range(
                    3,
                    ["i32_const_0"],
                    ["local_get_1"],
                    [
                        "local_get_0",
                        "local_get_3",
                        "load_i32_idx",
                        "local_set_5",
                        "local_get_5",
                        "local_get_2",
                        cmp_tok,
                        "if_void",
                        *upd,
                        "end",
                    ],
                ),
                *ret_toks,
            ]
            if len(toks) > 124:
                continue
            mcases = []
            for arr in sample_i32_arrs[:5]:
                cval = arr[len(arr) // 2]
                mcases.append(
                    {
                        "args": [
                            {"type": "i32", "value": 0},
                            {"type": "i32", "value": len(arr)},
                            {"type": "i32", "value": _i32(cval)},
                        ],
                        "memory_hex": _pack_i32s(arr),
                        "expect": {"type": "i32", "value": _i32(_rf_c(arr, cval))},
                    }
                )
            specs.append(
                V40Spec(
                    family=f"v40_slice_i32_cmp_{mode}",
                    bucket="long_gt_48" if len(toks) > 48 else "memory",
                    prompts=[
                        f"Given i32 slice (ptr, len) and threshold c, {desc}.",
                        f"Return i32 result to {desc} in i32 slice (ptr, len).",
                    ],
                    param_types=["i32", "i32", "i32"],
                    result_type="i32",
                    locs=["i32", "i32", "i32"],
                    has_memory=True,
                    memory_pages=1,
                    tokens=toks,
                    cases_args=[],
                    ref_fn=lambda *a: 0,
                    mem_cases=mcases,
                )
            )

    # 2. Classic single-slice i32 algorithms (2-pass, Kadane, runs, peaks, inversions, sorted, palindrome, weighted/alternating)
    # params: 0=ptr, 1=len; locals: 2..5
    def _add_i32_slice_algo(
        fam: str,
        prompts: list[str],
        locs: list[str],
        toks: list[str],
        ref_arr_fn: Callable[[list[int]], int],
    ) -> None:
        if len(toks) > 124:
            return
        mcases = [
            {
                "args": [{"type": "i32", "value": 0}, {"type": "i32", "value": len(arr)}],
                "memory_hex": _pack_i32s(arr),
                "expect": {"type": "i32", "value": _i32(ref_arr_fn(arr))},
            }
            for arr in sample_i32_arrs[:6]
        ]
        specs.append(
            V40Spec(
                family=fam,
                bucket="long_gt_48" if len(toks) > 48 else "memory",
                prompts=prompts,
                param_types=["i32", "i32"],
                result_type="i32",
                locs=locs,
                has_memory=True,
                memory_pages=1,
                tokens=toks,
                cases_args=[],
                ref_fn=lambda *a: 0,
                mem_cases=mcases,
            )
        )

    # 2a. Weighted & alternating sums
    for mult in (1, 2, 3, 4):
        _add_i32_slice_algo(
            "v40_slice_i32_weighted",
            [
                f"Compute weighted sum of i32 slice (ptr, len): sum (i + {mult}) * a[i].",
                f"Return i32 sum of (index + {mult}) * element across i32 slice (ptr, len).",
            ],
            ["i32", "i32"],
            [
                "i32_const_0",
                "local_set_3",
                *_for_range(
                    2,
                    ["i32_const_0"],
                    ["local_get_1"],
                    [
                        "local_get_3",
                        "local_get_2",
                        *_ce(mult),
                        "i32_add",
                        "local_get_0",
                        "local_get_2",
                        "load_i32_idx",
                        "i32_mul",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_3",
            ],
            lambda a, m_=mult: _i32(sum((i + m_) * x for i, x in enumerate(a))),
        )
    _add_i32_slice_algo(
        "v40_slice_i32_alt_sum",
        [
            "Compute alternating sum a[0] - a[1] + a[2] - a[3] + ... of i32 slice (ptr, len).",
            "Return i32 alternating signed sum of elements in i32 slice (ptr, len).",
        ],
        ["i32", "i32"],
        [
            "i32_const_0",
            "local_set_3",
            *_for_range(
                2,
                ["i32_const_0"],
                ["local_get_1"],
                [
                    "local_get_2",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_3",
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    "i32_sub",
                    "local_set_3",
                    "else",
                    "local_get_3",
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    "i32_add",
                    "local_set_3",
                    "end",
                ],
            ),
            "local_get_3",
        ],
        lambda a: _i32(sum(x if i % 2 == 0 else -x for i, x in enumerate(a))),
    )

    # 2b. Range (max - min) in single pass (long!)
    _add_i32_slice_algo(
        "v40_slice_i32_range",
        [
            "Compute the range (max - min) of non-empty i32 slice (ptr, len).",
            "Return i32 difference between maximum and minimum elements of i32 slice (ptr, len).",
        ],
        ["i32", "i32", "i32", "i32"],
        [
            "local_get_0",
            "i32_const_0",
            "load_i32_idx",
            "local_set_3",
            "local_get_3",
            "local_set_4",
            *_for_range(
                2,
                ["i32_const_1"],
                ["local_get_1"],
                [
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    "local_set_5",
                    "local_get_5",
                    "local_get_3",
                    "i32_lt_s",
                    "if_void",
                    "local_get_5",
                    "local_set_3",
                    "end",
                    "local_get_5",
                    "local_get_4",
                    "i32_gt_s",
                    "if_void",
                    "local_get_5",
                    "local_set_4",
                    "end",
                ],
            ),
            "local_get_4",
            "local_get_3",
            "i32_sub",
        ],
        lambda a: _i32(max(a) - min(a)),
    )

    # 2c. Count local peaks (a[i] > a[i-1] && a[i] > a[i+1])
    _add_i32_slice_algo(
        "v40_slice_i32_peaks",
        [
            "Count strict local peaks in i32 slice (ptr, len) where a[i] > a[i-1] and a[i] > a[i+1].",
            "Return i32 number of interior elements strictly greater than both neighbors in i32 slice (ptr, len).",
        ],
        ["i32", "i32", "i32"],
        [
            "i32_const_0",
            "local_set_3",
            *_for_range(
                2,
                ["i32_const_1"],
                ["local_get_1", "i32_const_1", "i32_sub"],
                [
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    "local_set_4",
                    "local_get_4",
                    "local_get_0",
                    "local_get_2",
                    "i32_const_1",
                    "i32_sub",
                    "load_i32_idx",
                    "i32_gt_s",
                    "local_get_4",
                    "local_get_0",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "load_i32_idx",
                    "i32_gt_s",
                    "i32_and",
                    "if_void",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                    "end",
                ],
            ),
            "local_get_3",
        ],
        lambda a: sum(1 for i in range(1, len(a) - 1) if a[i] > a[i - 1] and a[i] > a[i + 1]),
    )

    # 2d. Adjacent inversions (a[i] > a[i+1]) & adjacent ascents (a[i] < a[i+1]) & equal adjacent pairs
    for label, cmp_tok, fn_adj in [
        ("inversions (a[i] > a[i+1])", "i32_gt_s", lambda x, y: x > y),
        ("ascents (a[i] < a[i+1])", "i32_lt_s", lambda x, y: x < y),
        ("equal adjacent pairs (a[i] == a[i+1])", "i32_eq", lambda x, y: x == y),
        ("adjacent changes (a[i] != a[i+1])", "i32_ne", lambda x, y: x != y),
    ]:
        _add_i32_slice_algo(
            "v40_slice_i32_adjacent",
            [
                f"Count {label} in i32 slice (ptr, len).",
                f"Return i32 count of {label} across i32 slice (ptr, len).",
            ],
            ["i32", "i32"],
            [
                "i32_const_0",
                "local_set_3",
                *_for_range(
                    2,
                    ["i32_const_0"],
                    ["local_get_1", "i32_const_1", "i32_sub"],
                    [
                        "local_get_0",
                        "local_get_2",
                        "load_i32_idx",
                        "local_get_0",
                        "local_get_2",
                        "i32_const_1",
                        "i32_add",
                        "load_i32_idx",
                        cmp_tok,
                        "if_void",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                        "end",
                    ],
                ),
                "local_get_3",
            ],
            lambda a, fn_=fn_adj: sum(1 for i in range(len(a) - 1) if fn_(a[i], a[i + 1])),
        )

    # 2e. 2-pass slice: count elements > mean (integer truncated mean), sum |x - mean|
    _add_i32_slice_algo(
        "v40_slice_i32_twopass_mean",
        [
            "In two passes over non-empty i32 slice (ptr, len), count elements strictly greater than the integer mean.",
            "Return i32 count of elements > (sum / len) in i32 slice (ptr, len).",
        ],
        ["i32", "i32", "i32"],
        [
            "i32_const_0",
            "local_set_3",
            *_for_range(
                2,
                ["i32_const_0"],
                ["local_get_1"],
                [
                    "local_get_3",
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_3",
            "local_get_1",
            "i32_div_s",
            "local_set_4",
            "i32_const_0",
            "local_set_3",
            *_for_range(
                2,
                ["i32_const_0"],
                ["local_get_1"],
                [
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    "local_get_4",
                    "i32_gt_s",
                    "if_void",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                    "end",
                ],
            ),
            "local_get_3",
        ],
        lambda a: sum(1 for x in a if x > _trunc_div(sum(a), len(a))),
    )
    _add_i32_slice_algo(
        "v40_slice_i32_twopass_var",
        [
            "In two passes over non-empty i32 slice (ptr, len), compute sum of squared deviations (x - mean)^2.",
            "Return i32 sum of (a[i] - floor_trunc_mean)^2 across i32 slice (ptr, len).",
        ],
        ["i32", "i32", "i32", "i32"],
        [
            "i32_const_0",
            "local_set_3",
            *_for_range(
                2,
                ["i32_const_0"],
                ["local_get_1"],
                [
                    "local_get_3",
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_3",
            "local_get_1",
            "i32_div_s",
            "local_set_4",
            "i32_const_0",
            "local_set_3",
            *_for_range(
                2,
                ["i32_const_0"],
                ["local_get_1"],
                [
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    "local_get_4",
                    "i32_sub",
                    "local_set_5",
                    "local_get_3",
                    "local_get_5",
                    "local_get_5",
                    "i32_mul",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_3",
        ],
        lambda a: _i32(sum((x - _trunc_div(sum(a), len(a))) ** 2 for x in a)),
    )

    # 2f. Kadane max subarray sum (long!)
    _add_i32_slice_algo(
        "v40_slice_i32_kadane",
        [
            "Compute maximum contiguous subarray sum (Kadane's algorithm) for non-empty i32 slice (ptr, len).",
            "Return i32 max subarray sum of i32 slice (ptr, len).",
        ],
        ["i32", "i32", "i32", "i32"],
        [
            "local_get_0",
            "i32_const_0",
            "load_i32_idx",
            "local_set_3",
            "local_get_3",
            "local_set_4",
            *_for_range(
                2,
                ["i32_const_1"],
                ["local_get_1"],
                [
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    "local_set_5",
                    "local_get_3",
                    "local_get_5",
                    "i32_add",
                    "local_get_5",
                    "local_get_3",
                    "local_get_5",
                    "i32_add",
                    "local_get_5",
                    "i32_gt_s",
                    "select",
                    "local_set_3",
                    "local_get_3",
                    "local_get_4",
                    "i32_gt_s",
                    "if_void",
                    "local_get_3",
                    "local_set_4",
                    "end",
                ],
            ),
            "local_get_4",
        ],
        lambda a: (
            lambda: (
                (cur := a[0]),
                (best := a[0]),
                [((cur := max(x, cur + x)), (best := max(best, cur))) for x in a[1:]],
                best,
            )[-1]
        )(),
    )

    # 2g. Is sorted ascending / descending & is palindrome
    _add_i32_slice_algo(
        "v40_slice_i32_is_sorted",
        [
            "Check if i32 slice (ptr, len) is sorted in non-decreasing order (1 or 0).",
            "Return 1 if a[i] <= a[i+1] for all i in i32 slice (ptr, len), else 0.",
        ],
        ["i32", "i32"],
        [
            "i32_const_1",
            "local_set_3",
            *_for_range(
                2,
                ["i32_const_0"],
                ["local_get_1", "i32_const_1", "i32_sub"],
                [
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    "local_get_0",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "load_i32_idx",
                    "i32_gt_s",
                    "if_void",
                    "i32_const_0",
                    "local_set_3",
                    "end",
                ],
            ),
            "local_get_3",
        ],
        lambda a: int(all(a[i] <= a[i + 1] for i in range(len(a) - 1))),
    )
    _add_i32_slice_algo(
        "v40_slice_i32_is_palindrome",
        [
            "Check if i32 slice (ptr, len) is a palindrome (1 or 0).",
            "Return 1 if a[i] == a[len-1-i] for all i in i32 slice (ptr, len), else 0.",
        ],
        ["i32", "i32"],
        [
            "i32_const_1",
            "local_set_3",
            *_for_range(
                2,
                ["i32_const_0"],
                ["local_get_1", "i32_const_1", "i32_shr_s"],
                [
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    "local_get_0",
                    "local_get_1",
                    "i32_const_1",
                    "i32_sub",
                    "local_get_2",
                    "i32_sub",
                    "load_i32_idx",
                    "i32_ne",
                    "if_void",
                    "i32_const_0",
                    "local_set_3",
                    "end",
                ],
            ),
            "local_get_3",
        ],
        lambda a: int(a == a[::-1]),
    )

    # 2h. Slice argmin / argmax & filtered sums (positive, negative, even, odd, divisible by k, clamped)
    for k in (2, 3, 4, 5, 6, 7):
        _add_i32_slice_algo(
            "v40_slice_i32_div_filter",
            [
                f"Sum elements divisible by {k} in i32 slice (ptr, len).",
                f"Return i32 sum of a[i] where a[i] mod {k} == 0 in i32 slice (ptr, len).",
            ],
            ["i32", "i32", "i32"],
            [
                "i32_const_0",
                "local_set_3",
                *_for_range(
                    2,
                    ["i32_const_0"],
                    ["local_get_1"],
                    [
                        "local_get_0",
                        "local_get_2",
                        "load_i32_idx",
                        "local_set_4",
                        "local_get_4",
                        *_ce(k),
                        "i32_rem_s",
                        "i32_eqz",
                        "if_void",
                        "local_get_3",
                        "local_get_4",
                        "i32_add",
                        "local_set_3",
                        "end",
                    ],
                ),
                "local_get_3",
            ],
            lambda a, k_=k: _i32(sum(x for x in a if _trunc_rem(x, k_) == 0)),
        )
        _add_i32_slice_algo(
            "v40_slice_i32_div_count",
            [
                f"Count elements divisible by {k} in i32 slice (ptr, len).",
                f"Return i32 count of a[i] divisible by {k} in i32 slice (ptr, len).",
            ],
            ["i32", "i32"],
            [
                "i32_const_0",
                "local_set_3",
                *_for_range(
                    2,
                    ["i32_const_0"],
                    ["local_get_1"],
                    [
                        "local_get_0",
                        "local_get_2",
                        "load_i32_idx",
                        *_ce(k),
                        "i32_rem_s",
                        "i32_eqz",
                        "if_void",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                        "end",
                    ],
                ),
                "local_get_3",
            ],
            lambda a, k_=k: sum(1 for x in a if _trunc_rem(x, k_) == 0),
        )

    # 2i. In-place slice transforms (scale, add constant, clamp, prefix sum) returning new sum
    for c_scale in (2, 3, 4):
        toks = [
            "i32_const_0",
            "local_set_3",
            *_for_range(
                2,
                ["i32_const_0"],
                ["local_get_1"],
                [
                    "local_get_0",
                    "local_get_2",
                    "load_i32_idx",
                    *_ce(c_scale),
                    "i32_mul",
                    "local_set_4",
                    "local_get_0",
                    "local_get_2",
                    "local_get_4",
                    "store_i32_idx",
                    "local_get_3",
                    "local_get_4",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_3",
        ]
        mcases = [
            {
                "args": [{"type": "i32", "value": 0}, {"type": "i32", "value": len(arr)}],
                "memory_hex": _pack_i32s(arr),
                "expect": {"type": "i32", "value": _i32(sum(x * c_scale for x in arr))},
                "expect_memory_hex": _pack_i32s([x * c_scale for x in arr]),
                "read_memory_len": 4 * len(arr),
            }
            for arr in sample_i32_arrs[:4]
        ]
        specs.append(
            V40Spec(
                family="v40_slice_i32_inplace_scale",
                bucket="long_gt_48" if len(toks) > 48 else "memory",
                prompts=[
                    f"Multiply every element of i32 slice (ptr, len) by {c_scale} in place and return the new sum.",
                    f"Scale i32 slice (ptr, len) by {c_scale} in memory and return total.",
                ],
                param_types=["i32", "i32"],
                result_type="i32",
                locs=["i32", "i32", "i32"],
                has_memory=True,
                memory_pages=1,
                tokens=toks,
                cases_args=[],
                ref_fn=lambda *a: 0,
                mem_cases=mcases,
            )
        )

    # 2j. In-place prefix sum returning final element
    toks_pref = [
        "i32_const_0",
        "local_set_3",
        *_for_range(
            2,
            ["i32_const_0"],
            ["local_get_1"],
            [
                "local_get_3",
                "local_get_0",
                "local_get_2",
                "load_i32_idx",
                "i32_add",
                "local_set_3",
                "local_get_0",
                "local_get_2",
                "local_get_3",
                "store_i32_idx",
            ],
        ),
        "local_get_3",
    ]

    def _pref_hex(arr: list[int]) -> tuple[int, str]:
        out, s = [], 0
        for x in arr:
            s = _i32(s + x)
            out.append(s)
        return s, _pack_i32s(out)

    specs.append(
        V40Spec(
            family="v40_slice_i32_prefix_sum",
            bucket="memory",
            prompts=[
                "Compute in-place prefix sum of i32 slice (ptr, len) and return total sum.",
                "Replace each element in i32 slice (ptr, len) with its running cumulative sum and return final sum.",
            ],
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32"],
            has_memory=True,
            memory_pages=1,
            tokens=toks_pref,
            cases_args=[],
            ref_fn=lambda *a: 0,
            mem_cases=[
                {
                    "args": [{"type": "i32", "value": 0}, {"type": "i32", "value": len(arr)}],
                    "memory_hex": _pack_i32s(arr),
                    "expect": {"type": "i32", "value": _pref_hex(arr)[0]},
                    "expect_memory_hex": _pref_hex(arr)[1],
                    "read_memory_len": 4 * len(arr),
                }
                for arr in sample_i32_arrs[:5]
            ],
        )
    )

    # 3. Byte (u8) slice scans, ASCII classifications, RLE, checksums
    def _add_u8_spec(
        fam: str,
        prompts: list[str],
        locs: list[str],
        toks: list[str],
        ref_u8_fn: Callable[[list[int]], int],
    ) -> None:
        if len(toks) > 124:
            return
        specs.append(
            V40Spec(
                family=fam,
                bucket="long_gt_48" if len(toks) > 48 else "memory",
                prompts=prompts,
                param_types=["i32", "i32"],
                result_type="i32",
                locs=locs,
                has_memory=True,
                memory_pages=1,
                tokens=toks,
                cases_args=[],
                ref_fn=lambda *a: 0,
                mem_cases=[
                    {
                        "args": [{"type": "i32", "value": 0}, {"type": "i32", "value": len(arr)}],
                        "memory_hex": _pack_u8s(arr),
                        "expect": {"type": "i32", "value": _i32(ref_u8_fn(arr))},
                    }
                    for arr in sample_u8_arrs
                ],
            )
        )

    for lo_b, hi_b, label in [
        (48, 57, "ASCII digits (48..57)"),
        (65, 90, "ASCII uppercase letters (65..90)"),
        (97, 122, "ASCII lowercase letters (97..122)"),
        (32, 126, "printable ASCII bytes (32..126)"),
        (1, 127, "non-zero 7-bit ASCII bytes (1..127)"),
    ]:
        _add_u8_spec(
            "v40_slice_u8_range_count",
            [
                f"Count {label} in byte slice (ptr, len).",
                f"Return i32 count of u8 elements in [{lo_b}, {hi_b}] for bytes (ptr, len).",
            ],
            ["i32", "i32", "i32"],
            [
                "i32_const_0",
                "local_set_3",
                *_for_range(
                    2,
                    ["i32_const_0"],
                    ["local_get_1"],
                    [
                        "local_get_0",
                        "local_get_2",
                        "load_u8_idx",
                        "local_set_4",
                        "local_get_4",
                        *_ce(lo_b),
                        "i32_ge_u",
                        "local_get_4",
                        *_ce(hi_b),
                        "i32_le_u",
                        "i32_and",
                        "if_void",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                        "end",
                    ],
                ),
                "local_get_3",
            ],
            lambda a, l_=lo_b, h_=hi_b: sum(1 for x in a if l_ <= x <= h_),
        )

    # u8 rolling checksums (XOR-rotl, polynomial base 31, Adler-like 2-acc)
    for rot_k in (1, 3, 5, 7):
        _add_u8_spec(
            "v40_slice_u8_checksum",
            [
                f"Compute rolling byte checksum in u8 slice (ptr, len): acc = rotl32(acc, {rot_k}) ^ byte.",
                f"Return i32 rotl-{rot_k} XOR hash of byte slice (ptr, len).",
            ],
            ["i32", "i32"],
            [
                "i32_const_0",
                "local_set_3",
                *_for_range(
                    2,
                    ["i32_const_0"],
                    ["local_get_1"],
                    [
                        "local_get_3",
                        *_ce(rot_k),
                        "i32_rotl",
                        "local_get_0",
                        "local_get_2",
                        "load_u8_idx",
                        "i32_xor",
                        "local_set_3",
                    ],
                ),
                "local_get_3",
            ],
            lambda a, rk=rot_k: (
                lambda: (
                    (h := 0),
                    [(h := _rotl32(h, rk) ^ (b & 0xFF)) for b in a],
                    _i32(h),
                )[-1]
            )(),
        )
    _add_u8_spec(
        "v40_slice_u8_rle_runs",
        [
            "Count the number of maximal equal-byte runs in non-empty u8 slice (ptr, len).",
            "Return i32 run count (1 + transitions) for bytes (ptr, len).",
        ],
        ["i32", "i32"],
        [
            "i32_const_1",
            "local_set_3",
            *_for_range(
                2,
                ["i32_const_1"],
                ["local_get_1"],
                [
                    "local_get_0",
                    "local_get_2",
                    "load_u8_idx",
                    "local_get_0",
                    "local_get_2",
                    "i32_const_1",
                    "i32_sub",
                    "load_u8_idx",
                    "i32_ne",
                    "if_void",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                    "end",
                ],
            ),
            "local_get_3",
        ],
        lambda a: 1 + sum(1 for i in range(1, len(a)) if a[i] != a[i - 1]),
    )
    _add_u8_spec(
        "v40_slice_u8_sum",
        [
            "Compute the sum of all bytes in u8 slice (ptr, len).",
            "Return i32 byte sum of (ptr, len).",
        ],
        ["i32", "i32"],
        [
            "i32_const_0",
            "local_set_3",
            *_for_range(
                2,
                ["i32_const_0"],
                ["local_get_1"],
                [
                    "local_get_3",
                    "local_get_0",
                    "local_get_2",
                    "load_u8_idx",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_3",
        ],
        lambda a: sum(a),
    )

    # 4. Two-slice i32 ops: (ptr_a, ptr_b, len) -> i32 (dot, L1, L2^2, Hamming, elem max sum)
    pair_arrs = [
        ([1, 2, 3, 4], [4, 3, 2, 1]),
        ([5, -2, 7], [-1, 8, 3]),
        ([10, 20, 30, 40, 50], [10, 25, 30, 35, 50]),
        ([0, 1, 0, 1, 1], [1, 1, 0, 0, 1]),
    ]
    for fam_s, prompts_s, body_s, ref_p_fn in [
        (
            "v40_two_slice_dot",
            [
                "Compute the dot product of two i32 slices (ptr_a, ptr_b, len).",
                "Return i32 inner product sum a[i]*b[i] for slices (ptr_a, ptr_b, len).",
            ],
            [
                "local_get_4",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "local_get_1",
                "local_get_3",
                "load_i32_idx",
                "i32_mul",
                "i32_add",
                "local_set_4",
            ],
            lambda a, b: _i32(sum(x * y for x, y in zip(a, b, strict=True))),
        ),
        (
            "v40_two_slice_hamming",
            [
                "Count differing positions (Hamming distance) between two i32 slices (ptr_a, ptr_b, len).",
                "Return i32 count of indices where a[i] != b[i] for (ptr_a, ptr_b, len).",
            ],
            [
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "local_get_1",
                "local_get_3",
                "load_i32_idx",
                "i32_ne",
                "if_void",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "end",
            ],
            lambda a, b: sum(1 for x, y in zip(a, b, strict=True) if x != y),
        ),
        (
            "v40_two_slice_equal_cnt",
            [
                "Count matching positions between two i32 slices (ptr_a, ptr_b, len).",
                "Return i32 count of indices where a[i] == b[i] for (ptr_a, ptr_b, len).",
            ],
            [
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "local_get_1",
                "local_get_3",
                "load_i32_idx",
                "i32_eq",
                "if_void",
                "local_get_4",
                "i32_const_1",
                "i32_add",
                "local_set_4",
                "end",
            ],
            lambda a, b: sum(1 for x, y in zip(a, b, strict=True) if x == y),
        ),
        (
            "v40_two_slice_l2sq",
            [
                "Compute squared L2 distance sum (a[i] - b[i])^2 between two i32 slices (ptr_a, ptr_b, len).",
                "Return i32 sum of squared elementwise differences for (ptr_a, ptr_b, len).",
            ],
            [
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "local_get_1",
                "local_get_3",
                "load_i32_idx",
                "i32_sub",
                "local_set_5",
                "local_get_4",
                "local_get_5",
                "local_get_5",
                "i32_mul",
                "i32_add",
                "local_set_4",
            ],
            lambda a, b: _i32(sum((x - y) ** 2 for x, y in zip(a, b, strict=True))),
        ),
        (
            "v40_two_slice_elem_max_sum",
            [
                "Compute sum of elementwise max(a[i], b[i]) for two i32 slices (ptr_a, ptr_b, len).",
                "Return i32 sum max(a[i], b[i]) over slices (ptr_a, ptr_b, len).",
            ],
            [
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "local_set_5",
                "local_get_1",
                "local_get_3",
                "load_i32_idx",
                "local_set_6",
                "local_get_4",
                "local_get_5",
                "local_get_6",
                "local_get_5",
                "local_get_6",
                "i32_gt_s",
                "select",
                "i32_add",
                "local_set_4",
            ],
            lambda a, b: _i32(sum(max(x, y) for x, y in zip(a, b, strict=True))),
        ),
    ]:
        toks = [
            "i32_const_0",
            "local_set_4",
            *_for_range(3, ["i32_const_0"], ["local_get_2"], body_s),
            "local_get_4",
        ]
        nlocs = 4 if "local_set_6" in toks else 3
        mcases = [
            {
                "args": [
                    {"type": "i32", "value": 0},
                    {"type": "i32", "value": 4 * len(aa)},
                    {"type": "i32", "value": len(aa)},
                ],
                "memory_hex": _pack_i32s(aa) + _pack_i32s(bb),
                "expect": {"type": "i32", "value": _i32(ref_p_fn(aa, bb))},
            }
            for aa, bb in pair_arrs
        ]
        specs.append(
            V40Spec(
                family=fam_s,
                bucket="long_gt_48" if len(toks) > 48 else "memory",
                prompts=prompts_s,
                param_types=["i32", "i32", "i32"],
                result_type="i32",
                locs=["i32"] * nlocs,
                has_memory=True,
                memory_pages=1,
                tokens=toks,
                cases_args=[],
                ref_fn=lambda *a: 0,
                mem_cases=mcases,
            )
        )

    # 5. i64 slice sums / counts (load_i64_idx + i64_gt_s / i64_ne / i64_div_s / i64_rem_s)
    i64_arrs = [
        [10000000000, -5000000000, 20000000000, 3],
        [0, 1, 2, 1000000000, 9999999999],
        [-10, -20, 0, 30, 40],
    ]
    for mode, body_64, rfn_64, p_64 in [
        (
            "sum",
            ["local_get_3", "local_get_0", "local_get_2", "load_i64_idx", "i64_add", "local_set_3"],
            lambda a: _i64(sum(a)),
            "Sum all elements of i64 slice (ptr, len).",
        ),
        (
            "sum_pos",
            [
                "local_get_0",
                "local_get_2",
                "load_i64_idx",
                "local_set_4",
                "local_get_4",
                "i64_const_0",
                "i64_gt_s",
                "if_void",
                "local_get_3",
                "local_get_4",
                "i64_add",
                "local_set_3",
                "end",
            ],
            lambda a: _i64(sum(x for x in a if x > 0)),
            "Sum positive elements of i64 slice (ptr, len).",
        ),
        (
            "cnt_nz",
            [
                "local_get_0",
                "local_get_2",
                "load_i64_idx",
                "i64_const_0",
                "i64_ne",
                "if_void",
                "local_get_3",
                "i64_const_1",
                "i64_add",
                "local_set_3",
                "end",
            ],
            lambda a: sum(1 for x in a if x != 0),
            "Count non-zero elements in i64 slice (ptr, len) returning i64.",
        ),
    ]:
        toks = [
            "i64_const_0",
            "local_set_3",
            *_for_range(2, ["i32_const_0"], ["local_get_1"], body_64),
            "local_get_3",
        ]
        specs.append(
            V40Spec(
                family=f"v40_slice_i64_{mode}",
                bucket="memory",
                prompts=[p_64, f"Return i64 result: {p_64}"],
                param_types=["i32", "i32"],
                result_type="i64",
                locs=["i32", "i64", "i64"] if "local_set_4" in toks else ["i32", "i64"],
                has_memory=True,
                memory_pages=1,
                tokens=toks,
                cases_args=[],
                ref_fn=lambda *a: 0,
                mem_cases=[
                    {
                        "args": [{"type": "i32", "value": 0}, {"type": "i32", "value": len(arr)}],
                        "memory_hex": _pack_i64s(arr),
                        "expect": {"type": "i64", "value": _i64(rfn_64(arr))},
                    }
                    for arr in i64_arrs
                ],
            )
        )

    return specs


def _gen_bitwise_and_v4_opcode_specs(rng: random.Random) -> list[V40Spec]:
    specs: list[V40Spec] = []

    # 1. Dense bitwise intrinsics: clz, ctz, popcnt, rotl, rotr (guarantee >= 60 specs each!)
    unary_bw = [
        ("i32_clz", "count leading zeros (clz) of", _clz32),
        ("i32_ctz", "count trailing zeros (ctz) of", _ctz32),
        ("i32_popcnt", "count set bits (popcount) of", _popcnt32),
    ]
    for tok, desc, fn in unary_bw:
        # Plain + shifted/masked + XORed + added + hex-phrased + negated
        for c in (0, 1, 2, 3, 4, 5, 7, 8, 10, 15, 16, 24, 31, 32, 85, 100, 170, 255):
            # Unary transformed input
            if c == 0:
                tlist = ["local_get_0", tok]

                def rfn(a, f=fn):
                    return f(a)

                p_list = [
                    f"Compute {desc} a.",
                    f"Return i32 {tok.replace('i32_', '')}(a).",
                    f"How many bits match {desc} a?",
                ]
            else:
                # 3 variants per constant -> ~54 specs per unary intrinsic!
                specs.append(
                    V40Spec(
                        family="v40_bw_unary_mask",
                        bucket="bitwise",
                        prompts=[
                            f"Compute {desc} (a & {c}).",
                            f"Return i32 {tok.replace('i32_', '')}(a & 0x{c:x}).",
                        ],
                        param_types=["i32"],
                        result_type="i32",
                        locs=[],
                        has_memory=False,
                        tokens=["local_get_0", *_ce(c), "i32_and", tok],
                        cases_args=[(0,), (1,), (c,), (255,), (12345,)],
                        ref_fn=lambda a, c_=c, f=fn: f(_i32(a & c_)),
                    )
                )
                specs.append(
                    V40Spec(
                        family="v40_bw_unary_xor",
                        bucket="bitwise",
                        prompts=[
                            f"Compute {desc} (a ^ {c}).",
                            f"Evaluate {tok.replace('i32_', '')}(a XOR {c}).",
                        ],
                        param_types=["i32"],
                        result_type="i32",
                        locs=[],
                        has_memory=False,
                        tokens=["local_get_0", *_ce(c), "i32_xor", tok],
                        cases_args=[(0,), (c,), (42,), (255,), (1024,)],
                        ref_fn=lambda a, c_=c, f=fn: f(_i32(a ^ c_)),
                    )
                )
                tlist = ["local_get_0", tok, *_ce(c), "i32_add"]

                def rfn(a, c_=c, f=fn):
                    return _i32(f(a) + c_)

                p_list = [
                    f"Compute {desc} a plus {c}.",
                    f"Return i32 {tok.replace('i32_', '')}(a) + {c}.",
                ]
            specs.append(
                V40Spec(
                    family="v40_bw_unary_base",
                    bucket="bitwise",
                    prompts=p_list,
                    param_types=["i32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=tlist,
                    cases_args=[(0,), (1,), (8,), (255,), (65536,)],
                    ref_fn=rfn,
                )
            )
        # 2-param binary combinations (Hamming distance, sum/diff/max/min of intrinsic)
        for op_n, op_t, op_fn in [
            ("add", "i32_add", lambda x, y: _i32(x + y)),
            ("sub", "i32_sub", lambda x, y: _i32(x - y)),
            ("xor", "i32_xor", lambda x, y: _i32(x ^ y)),
            ("and", "i32_and", lambda x, y: _i32(x & y)),
            ("or", "i32_or", lambda x, y: _i32(x | y)),
        ]:
            specs.append(
                V40Spec(
                    family="v40_bw_binary_comb",
                    bucket="bitwise",
                    prompts=[
                        f"Compute {tok.replace('i32_', '')}(a {op_n} b).",
                        f"Return i32 {desc} (a {op_n} b).",
                    ],
                    param_types=["i32", "i32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", "local_get_1", op_t, tok],
                    cases_args=[(0, 0), (15, 7), (255, 85), (1234, 5678)],
                    ref_fn=lambda a, b, of=op_fn, f=fn: f(of(a, b)),
                )
            )
            specs.append(
                V40Spec(
                    family="v40_bw_pair_comb",
                    bucket="bitwise",
                    prompts=[
                        f"Compute {tok.replace('i32_', '')}(a) {op_n} {tok.replace('i32_', '')}(b).",
                        f"Return i32 ({tok.replace('i32_', '')}(a) {op_n} {tok.replace('i32_', '')}(b)).",
                    ],
                    param_types=["i32", "i32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", tok, "local_get_1", tok, op_t],
                    cases_args=[(0, 1), (15, 8), (255, 16), (1023, 1024)],
                    ref_fn=lambda a, b, of=op_fn, f=fn: of(f(a), f(b)),
                )
            )

    # 2. Rotate left / right (`i32_rotl`, `i32_rotr`) — >= 60 specs each!
    for tok, desc, fn in [
        ("i32_rotl", "rotate left", _rotl32),
        ("i32_rotr", "rotate right", _rotr32),
    ]:
        for k in range(1, 32):
            specs.append(
                V40Spec(
                    family="v40_bw_rotate_const",
                    bucket="bitwise",
                    prompts=[
                        f"Compute 32-bit {desc} of a by {k} bits.",
                        f"Return i32 {tok.replace('i32_', '')}(a, {k}).",
                    ],
                    param_types=["i32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", *_ce(k), tok],
                    cases_args=[(0,), (1,), (0x12345678,), (-1,), (0x0000ABCD,)],
                    ref_fn=lambda a, k_=k, f=fn: f(a, k_),
                )
            )
            specs.append(
                V40Spec(
                    family="v40_bw_rotate_mask",
                    bucket="bitwise",
                    prompts=[
                        f"Compute ({desc}(a, {k}) ^ b) for 32-bit integers a and b.",
                        f"Return i32 ({tok.replace('i32_', '')}(a, {k}) XOR b).",
                    ],
                    param_types=["i32", "i32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", *_ce(k), tok, "local_get_1", "i32_xor"],
                    cases_args=[(1, 2), (0x1234, 0x5678), (255, 170), (-1, 15)],
                    ref_fn=lambda a, b, k_=k, f=fn: _i32(f(a, k_) ^ b),
                )
            )
        specs.append(
            V40Spec(
                family="v40_bw_rotate_var",
                bucket="bitwise",
                prompts=[
                    f"Compute 32-bit {desc} of a by b bits.",
                    f"Return i32 {tok.replace('i32_', '')}(a, b).",
                ],
                param_types=["i32", "i32"],
                result_type="i32",
                locs=[],
                has_memory=False,
                tokens=["local_get_0", "local_get_1", tok],
                cases_args=[(1, 3), (0x12345678, 8), (0xF0000001, 4), (42, 31)],
                ref_fn=fn,
            )
        )

    # 3. Signed & unsigned integer div/rem (`i32_div_s`, `i32_div_u`, `i32_rem_s`, `i32_rem_u`) — >= 45 each!
    for tok, desc, fn in [
        ("i32_div_s", "signed integer quotient", lambda a, b: _i32(_trunc_div(_i32(a), _i32(b)))),
        ("i32_div_u", "unsigned integer quotient", lambda a, b: _i32(_u32(a) // _u32(b))),
        ("i32_rem_s", "signed integer remainder", lambda a, b: _i32(_trunc_rem(_i32(a), _i32(b)))),
        ("i32_rem_u", "unsigned integer remainder", lambda a, b: _i32(_u32(a) % _u32(b))),
    ]:
        for d in (
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            12,
            13,
            15,
            16,
            17,
            19,
            25,
            31,
            32,
            50,
            64,
            100,
            127,
            255,
        ):
            specs.append(
                V40Spec(
                    family="v40_i32_divrem_const",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Compute {desc} of a divided by {d}.",
                        f"Return i32 {tok.replace('i32_', '')}(a, {d}).",
                    ],
                    param_types=["i32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", *_ce(d), tok],
                    cases_args=[(0,), (d,), (1234,), (-97,), (99999,)],
                    ref_fn=lambda a, d_=d, f=fn: f(a, d_),
                )
            )
            specs.append(
                V40Spec(
                    family="v40_i32_divrem_shift",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Compute {desc} of (a + b) by {d}.",
                        f"Evaluate {tok.replace('i32_', '')}(a + b, {d}).",
                    ],
                    param_types=["i32", "i32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", "local_get_1", "i32_add", *_ce(d), tok],
                    cases_args=[(10, 5), (100, 33), (-50, 12), (255, 255)],
                    ref_fn=lambda a, b, d_=d, f=fn: f(_i32(a + b), d_),
                )
            )

    # 4. Direct comparisons (`i32_ne`, `i32_le_s`, `i32_le_u`, `i32_ge_s`, `i32_ge_u`) — >= 40 each!
    for tok, sym, fn in [
        ("i32_ne", "!=", lambda a, b: int(_i32(a) != _i32(b))),
        ("i32_le_s", "<= (signed)", lambda a, b: int(_i32(a) <= _i32(b))),
        ("i32_le_u", "<= (unsigned)", lambda a, b: int(_u32(a) <= _u32(b))),
        ("i32_ge_s", ">= (signed)", lambda a, b: int(_i32(a) >= _i32(b))),
        ("i32_ge_u", ">= (unsigned)", lambda a, b: int(_u32(a) >= _u32(b))),
    ]:
        for k in (0, 1, 2, 3, 4, 5, 7, 8, 10, 16, 32, 64, 100, 128, 255, -1):
            specs.append(
                V40Spec(
                    family="v40_i32_cmp_const",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Check if a {sym} {k} (return 1 or 0).",
                        f"Return i32 {tok.replace('i32_', '')}(a, {k}).",
                    ],
                    param_types=["i32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", *_ce(k), tok],
                    cases_args=[(-5,), (0,), (k,), (k + 1,), (300,)],
                    ref_fn=lambda a, k_=k, f=fn: f(a, k_),
                )
            )
            specs.append(
                V40Spec(
                    family="v40_i32_cmp_select",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Return a if a {sym} b else b (using {tok.replace('i32_', '')}).",
                        f"Select between a and b based on a {sym} b.",
                    ],
                    param_types=["i32", "i32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=[
                        "local_get_0",
                        "local_get_1",
                        "local_get_0",
                        "local_get_1",
                        tok,
                        "select",
                    ],
                    cases_args=[(-10, 5), (7, 7), (20, 3), (0, -1)],
                    ref_fn=lambda a, b, f=fn: _i32(a) if f(a, b) else _i32(b),
                )
            )
        # Also (a cmp k) ? a : k
        for k in (1, 8, 16, 32, 100, 255):
            specs.append(
                V40Spec(
                    family="v40_i32_cmp_clamp_const",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Return a if a {sym} {k} else {k}.",
                        f"Conditional select using a {sym} {k}.",
                    ],
                    param_types=["i32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", *_ce(k), "local_get_0", *_ce(k), tok, "select"],
                    cases_args=[(-3,), (0,), (k,), (k + 5,), (500,)],
                    ref_fn=lambda a, k_=k, f=fn: _i32(a) if f(a, k_) else k_,
                )
            )

    # 5. Dense i64 v4 opcodes: div_s/u, rem_s/u, shl, shr_s/u, gt_s, ne, extend_i32_u — >= 40 specs each!
    i64_bin_ops = [
        ("i64_div_s", "signed 64-bit quotient", lambda a, b: _i64(_trunc_div(_i64(a), _i64(b)))),
        ("i64_div_u", "unsigned 64-bit quotient", lambda a, b: _i64(_u64(a) // _u64(b))),
        ("i64_rem_s", "signed 64-bit remainder", lambda a, b: _i64(_trunc_rem(_i64(a), _i64(b)))),
        ("i64_rem_u", "unsigned 64-bit remainder", lambda a, b: _i64(_u64(a) % _u64(b))),
        ("i64_shl", "64-bit left shift", lambda a, b: _i64(_u64(a) << (b & 63))),
        ("i64_shr_s", "64-bit arithmetic right shift", lambda a, b: _i64(_i64(a) >> (b & 63))),
        ("i64_shr_u", "64-bit logical right shift", lambda a, b: _i64(_u64(a) >> (b & 63))),
    ]
    for tok, desc, fn in i64_bin_ops:
        for k in (1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 16, 24, 32):
            k_toks = [*_ce(k), "i64_extend_i32_u"]
            specs.append(
                V40Spec(
                    family="v40_i64_v4_const",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Compute {desc} of 64-bit integer a with {k}.",
                        f"Return i64 {tok.replace('i64_', '')}(a, {k}).",
                    ],
                    param_types=["i64"],
                    result_type="i64",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", *k_toks, tok],
                    cases_args=[(0,), (k,), (10000000000,), (-987654321,), (1 << 40,)],
                    ref_fn=lambda a, k_=k, f=fn: f(a, k_),
                )
            )
            specs.append(
                V40Spec(
                    family="v40_i64_v4_ext_u",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Zero-extend 32-bit a to i64 and compute {desc} with {k}.",
                        f"Return i64 {tok.replace('i64_', '')}(u32_to_i64(a), {k}).",
                    ],
                    param_types=["i32"],
                    result_type="i64",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", "i64_extend_i32_u", *k_toks, tok],
                    cases_args=[(0,), (k,), (123456,), (-1,), (0x7FFFFFFF,)],
                    ref_fn=lambda a, k_=k, f=fn: f(_u32(a), k_),
                )
            )
            # Also 2-param wrapped (a + b) op k
            specs.append(
                V40Spec(
                    family="v40_i64_v4_expr",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Compute {desc} of (a + b) with {k} in 64-bit arithmetic.",
                        f"Return i64 {tok.replace('i64_', '')}(a + b, {k}).",
                    ],
                    param_types=["i64", "i64"],
                    result_type="i64",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", "local_get_1", "i64_add", *k_toks, tok],
                    cases_args=[(100, 50), (1 << 35, 1 << 20), (-1000, 333), (9999999, 1)],
                    ref_fn=lambda a, b, k_=k, f=fn: f(_i64(a + b), k_),
                )
            )
        # Direct 2-param i64 op (shifted/guarded b != 0 via b | 1 for div/rem)
        if "div" in tok or "rem" in tok:
            toks_2p = ["local_get_0", "local_get_1", "i64_const_1", "i64_or", tok]

            def rfn_2p(a, b, f=fn):
                return f(a, _i64(b) | 1)

            desc_2p = f"Compute {desc} of 64-bit a with (b | 1)."
        else:
            toks_2p = ["local_get_0", "local_get_1", tok]
            rfn_2p = fn
            desc_2p = f"Compute {desc} of 64-bit a by b."
        specs.append(
            V40Spec(
                family="v40_i64_v4_2p",
                bucket="scalar_i64_f32",
                prompts=[desc_2p, f"Return i64 result: {desc_2p}"],
                param_types=["i64", "i64"],
                result_type="i64",
                locs=[],
                has_memory=False,
                tokens=toks_2p,
                cases_args=[(100000, 7), (1 << 40, 12), (-50000, 9), (42, 3)],
                ref_fn=rfn_2p,
            )
        )

    # i64_gt_s & i64_ne (>= 40 specs each!)
    for tok, sym, fn in [
        ("i64_gt_s", ">", lambda a, b: int(_i64(a) > _i64(b))),
        ("i64_ne", "!=", lambda a, b: int(_i64(a) != _i64(b))),
    ]:
        for k in (0, 1, 2, 3, 4, 8, 10, 16, 32, 100, 255):
            k_e = [*_ce(k), "i64_extend_i32_u"]
            specs.append(
                V40Spec(
                    family="v40_i64_cmp",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Check if 64-bit integer a {sym} {k} (return 1 or 0).",
                        f"Return i32 i64_{tok.replace('i64_', '')}(a, {k}).",
                    ],
                    param_types=["i64"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", *k_e, tok],
                    cases_args=[(-5,), (0,), (k,), (k + 1,), (1 << 35,)],
                    ref_fn=lambda a, k_=k, f=fn: f(a, k_),
                )
            )
            specs.append(
                V40Spec(
                    family="v40_i64_cmp_sel",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Return i64 a if a {sym} {k} else {k}.",
                        f"Select 64-bit value using a {sym} {k}.",
                    ],
                    param_types=["i64"],
                    result_type="i64",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", *k_e, "local_get_0", *k_e, tok, "select"],
                    cases_args=[(-5,), (0,), (k,), (k + 10,), (1 << 35,)],
                    ref_fn=lambda a, k_=k, f=fn: _i64(a) if f(a, k_) else k_,
                )
            )
        for comb_n, comb_t, comb_f in [
            ("+", "i64_add", lambda x, y: _i64(x + y)),
            ("-", "i64_sub", lambda x, y: _i64(x - y)),
            ("^", "i64_xor", lambda x, y: _i64(x ^ y)),
        ]:
            for sh in (0, 1, 2, 4, 8, 16):
                specs.append(
                    V40Spec(
                        family="v40_i64_cmp_2p",
                        bucket="scalar_i64_f32",
                        prompts=[
                            f"Compare 64-bit (a {comb_n} {sh}) {sym} b (return 1 or 0).",
                            f"Return i32 result of i64 (a {comb_n} {sh}) {sym} b.",
                        ],
                        param_types=["i64", "i64"],
                        result_type="i32",
                        locs=[],
                        has_memory=False,
                        tokens=[
                            "local_get_0",
                            *_ce(sh),
                            "i64_extend_i32_u",
                            comb_t,
                            "local_get_1",
                            tok,
                        ],
                        cases_args=[(0, 5), (10, 10), (1 << 35, 1 << 34), (-20, -10)],
                        ref_fn=lambda a, b, s_=sh, cf=comb_f, f=fn: f(cf(a, s_), b),
                    )
                )

    # 6. Dense f32 v4 opcodes: f32_sqrt, f32_eq, f32_le, f32_ge (>= 40 specs each!)
    for k in range(0, 20):
        # f32_sqrt(|a| + k) and f32_sqrt(a*a + b*b + k)
        specs.append(
            V40Spec(
                family="v40_f32_sqrt",
                bucket="scalar_i64_f32",
                prompts=[
                    f"Compute float32 sqrt(|a| + {k}.0).",
                    f"Return f32 square root of abs(a) + {k}.",
                ],
                param_types=["f32"],
                result_type="f32",
                locs=[],
                has_memory=False,
                tokens=[
                    "local_get_0",
                    "f32_abs",
                    *_ce(k),
                    "f32_convert_i32_s",
                    "f32_add",
                    "f32_sqrt",
                ],
                cases_args=[(0.0,), (4.0,), (-9.0,), (16.5,)],
                ref_fn=lambda a, k_=k: _f32(math.sqrt(abs(_f32(a)) + k_)),
            )
        )
        specs.append(
            V40Spec(
                family="v40_f32_hypot",
                bucket="scalar_i64_f32",
                prompts=[
                    f"Compute float32 sqrt(a*a + b*b + {k}.0).",
                    f"Return f32 Euclidean norm with offset {k} for (a, b).",
                ],
                param_types=["f32", "f32"],
                result_type="f32",
                locs=[],
                has_memory=False,
                tokens=[
                    "local_get_0",
                    "local_get_0",
                    "f32_mul",
                    "local_get_1",
                    "local_get_1",
                    "f32_mul",
                    "f32_add",
                    *_ce(k),
                    "f32_convert_i32_s",
                    "f32_add",
                    "f32_sqrt",
                ],
                cases_args=[(0.0, 0.0), (3.0, 4.0), (-5.0, 12.0), (1.5, 2.5)],
                ref_fn=lambda a, b, k_=k: _f32(math.sqrt(_f32(a) ** 2 + _f32(b) ** 2 + k_)),
            )
        )
    for tok, sym, fn in [
        ("f32_eq", "==", lambda a, b: int(_f32(a) == _f32(b))),
        ("f32_le", "<=", lambda a, b: int(_f32(a) <= _f32(b))),
        ("f32_ge", ">=", lambda a, b: int(_f32(a) >= _f32(b))),
    ]:
        for k in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 32, 100):
            specs.append(
                V40Spec(
                    family="v40_f32_cmp",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Check if float32 a {sym} {k}.0 (return 1 or 0).",
                        f"Return i32 result of f32 a {sym} {k}.",
                    ],
                    param_types=["f32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=["local_get_0", *_ce(k), "f32_convert_i32_s", tok],
                    cases_args=[(0.0,), (float(k),), (float(k) - 0.5,), (float(k) + 1.5,)],
                    ref_fn=lambda a, k_=k, f=fn: f(a, float(k_)),
                )
            )
            specs.append(
                V40Spec(
                    family="v40_f32_cmp_sel",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Return f32 a if a {sym} {k}.0 else {k}.0.",
                        f"Select float32 value using a {sym} {k}.",
                    ],
                    param_types=["f32"],
                    result_type="f32",
                    locs=[],
                    has_memory=False,
                    tokens=[
                        "local_get_0",
                        *_ce(k),
                        "f32_convert_i32_s",
                        "local_get_0",
                        *_ce(k),
                        "f32_convert_i32_s",
                        tok,
                        "select",
                    ],
                    cases_args=[(0.0,), (float(k),), (float(k) - 1.25,), (float(k) + 2.5,)],
                    ref_fn=lambda a, k_=k, f=fn: _f32(a) if f(a, float(k_)) else _f32(float(k_)),
                )
            )
            specs.append(
                V40Spec(
                    family="v40_f32_cmp_2p",
                    bucket="scalar_i64_f32",
                    prompts=[
                        f"Check if float32 (a + {k}.0) {sym} b (return 1 or 0).",
                        f"Return i32 result of f32 (a + {k}) {sym} b.",
                    ],
                    param_types=["f32", "f32"],
                    result_type="i32",
                    locs=[],
                    has_memory=False,
                    tokens=[
                        "local_get_0",
                        *_ce(k),
                        "f32_convert_i32_s",
                        "f32_add",
                        "local_get_1",
                        tok,
                    ],
                    cases_args=[(0.0, float(k)), (1.0, float(k) + 2.0), (5.0, 2.0), (-3.0, 1.0)],
                    ref_fn=lambda a, b, k_=k, f=fn: f(_f32(_f32(a) + float(k_)), b),
                )
            )

    # 7. Deep 8-local programs exercising local_get_6/7 & local_set_6/7 (>= 45 specs each!)
    for m1 in (1, 2, 3):
        for m2 in (1, 2, 3, 4):
            for op_f, op_t, fn_f in [
                ("+", "i32_add", lambda x, y: _i32(x + y)),
                ("^", "i32_xor", lambda x, y: _i32(x ^ y)),
                ("-", "i32_sub", lambda x, y: _i32(x - y)),
                ("*", "i32_mul", lambda x, y: _i32(x * y)),
            ]:
                # params: 0=a, 1=b, 2=c; locals: 3..7 (5 locals -> 8 total slots!)
                toks = [
                    "local_get_0",
                    *_ce(m1),
                    "i32_add",
                    "local_set_3",
                    "local_get_1",
                    *_ce(m2),
                    "i32_add",
                    "local_set_4",
                    "local_get_2",
                    "local_get_3",
                    "i32_mul",
                    "local_set_5",
                    "local_get_3",
                    "local_get_4",
                    "i32_mul",
                    "local_set_6",
                    "local_get_5",
                    "local_get_6",
                    op_t,
                    "local_set_7",
                    "local_get_7",
                    "local_get_6",
                    "i32_add",
                ]
                specs.append(
                    V40Spec(
                        family="v40_deep_locals_8",
                        bucket="scalar_i64_f32",
                        prompts=[
                            f"Compute t3=a+{m1}, t4=b+{m2}, t5=c*t3, t6=t3*t4, t7=t5{op_f}t6; return t7+t6.",
                            f"Return i32 8-local pipeline ({m1},{m2},{op_f}) on (a, b, c).",
                        ],
                        param_types=["i32", "i32", "i32"],
                        result_type="i32",
                        locs=["i32", "i32", "i32", "i32", "i32"],
                        has_memory=False,
                        tokens=toks,
                        cases_args=[(1, 2, 3), (4, 5, 6), (-2, 3, 7), (10, 0, 5)],
                        ref_fn=lambda a, b, c, m1_=m1, m2_=m2, ff=fn_f: (
                            lambda t3, t4: (lambda t5, t6: _i32(ff(t5, t6) + t6))(
                                _i32(c * t3), _i32(t3 * t4)
                            )
                        )(_i32(a + m1_), _i32(b + m2_)),
                    )
                )

    return specs


def _decode_via_mask_server(oracle_proc: subprocess.Popen[str], spec: V40Spec) -> dict[str, Any]:
    assert oracle_proc.stdin is not None and oracle_proc.stdout is not None
    req: dict[str, Any] = {
        "mode": "typed_wasm",
        "param_types": spec.param_types,
        "result_type": spec.result_type,
        "locals": spec.locs,
        "allow_memory": spec.has_memory,
        "max_body_tokens": 128,
        "max_control_depth": 6,
        "prefix_names": spec.tokens,
        "decode": True,
    }
    if spec.memory_pages is not None:
        req["memory_pages"] = spec.memory_pages
    if any(
        t
        in (
            "store_u8_idx",
            "store_i32_idx",
            "store_i64_idx",
            "arena_alloc",
            "arena_mark",
            "arena_reset",
            "arena_remaining",
        )
        for t in spec.tokens
    ):
        req["allow_arena"] = True
    oracle_proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
    oracle_proc.stdin.flush()
    line = oracle_proc.stdout.readline()
    if not line:
        raise RuntimeError("mask-server EOF")
    resp = json.loads(line)
    if not resp.get("ok", True) or resp.get("error"):
        raise RuntimeError(str(resp.get("error") or resp))
    if not resp.get("finished") or resp.get("module") is None:
        raise RuntimeError(
            f"incomplete seq depth={resp.get('stack_depth')} valid={resp.get('valid_token_names')}"
        )
    return dict(resp["module"])


def _verify_spec_wasmtime(
    mc: ManifoldClient, spec: V40Spec, oracle_proc: subprocess.Popen[str]
) -> tuple[bool, list[int], list[dict[str, Any]], str]:
    if len(spec.tokens) > 126:
        return False, [], [], f"too_long:{len(spec.tokens)}"
    for t in spec.tokens:
        if t not in CANON_160_SET:
            return False, [], [], f"non_canon_token:{t}"
    try:
        mod = _decode_via_mask_server(oracle_proc, spec)
    except Exception as exc:
        return False, [], [], f"decode_err:{exc}"
    if not isinstance(mod, dict) or not mod.get("func"):
        return False, [], [], "empty_module"
    if spec.memory_pages is not None:
        mod["memory_pages"] = spec.memory_pages
    cases: list[dict[str, Any]] = []
    if spec.mem_cases:
        for mc_case in spec.mem_cases:
            run_kw: dict[str, Any] = {
                "ir": mod,
                "typed_args": mc_case["args"],
                "fuel": 500_000,
                "memory_hex": mc_case["memory_hex"],
            }
            exp_mem = mc_case.get("expect_memory_hex")
            if exp_mem is not None:
                run_kw["expect_memory_hex"] = str(exp_mem)
                run_kw["read_memory_len"] = int(
                    mc_case.get("read_memory_len") or max(8, len(str(exp_mem)) // 2)
                )
            try:
                res = mc.run(**run_kw)
            except Exception as exc:
                return False, [], [], f"mem_run_err:{exc}"
            if not res.get("ok") or res.get("trapped"):
                return False, [], [], f"trap:{res.get('trap_reason')}"
            got_obj = res.get("result_scalar") or {}
            want_obj = mc_case["expect"]
            if got_obj.get("value") is None:
                return False, [], [], f"mem_none got={got_obj}"
            if want_obj["type"] == "i64":
                if _i64(int(got_obj["value"])) != _i64(int(want_obj["value"])):
                    return False, [], [], f"mem64_mismatch got={got_obj} want={want_obj}"
            else:
                if _i32(int(got_obj["value"])) != _i32(int(want_obj["value"])):
                    return False, [], [], f"mem32_mismatch got={got_obj} want={want_obj}"
            if exp_mem is not None and not res.get("matched_expect", False):
                return False, [], [], f"mem_hex_mismatch got={res.get('memory_hex')} want={exp_mem}"
            cases.append(mc_case)
        return True, [TYPED_NAME_TO_ID[t] for t in spec.tokens], cases, "ok"

    def _sj(ty: str, v: Any) -> dict[str, Any]:
        if ty == "i32":
            return {"type": "i32", "value": _i32(int(v))}
        if ty == "i64":
            return {"type": "i64", "value": _i64(int(v))}
        return {"type": "f32", "value": _f32(float(v))}

    for raw_args in spec.cases_args:
        want_obj = _sj(spec.result_type, spec.ref_fn(*raw_args))
        t_args = [_sj(pt, v) for pt, v in zip(spec.param_types, raw_args, strict=True)]
        try:
            res = mc.run(ir=mod, typed_args=t_args, fuel=500_000)
        except Exception as exc:
            return False, [], [], f"run_err:{exc}"
        if not res.get("ok") or res.get("trapped"):
            return False, [], [], f"trap:{res.get('trap_reason')}"
        got_obj = res.get("result_scalar") or {}
        got = got_obj.get("value")
        if got is None or got_obj.get("type") != spec.result_type:
            return False, [], [], f"bad_result args={raw_args} got={got_obj} want={want_obj}"
        if spec.result_type == "i32":
            if _i32(int(got)) != want_obj["value"]:
                return False, [], [], f"mismatch args={raw_args} got={got} want={want_obj['value']}"
        elif spec.result_type == "i64":
            if _i64(int(got)) != want_obj["value"]:
                return False, [], [], f"mismatch args={raw_args} got={got} want={want_obj['value']}"
        else:
            gf, wf = float(got), float(want_obj["value"])
            if math.isnan(gf) or abs(gf - wf) > 1e-4:
                return False, [], [], f"mismatch args={raw_args} got={gf} want={wf}"
        cases.append({"args": t_args, "expect": want_obj})
    return True, [TYPED_NAME_TO_ID[t] for t in spec.tokens], cases, "ok"


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(40)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Strict leak filters vs ExecutableBench-296 AND pilot_120 (ZERO sealed_600 reads!)
    bundle = json.loads(EVAL_296_PATH.read_text(encoding="utf-8"))
    forb_prompts: set[str] = set()
    forb_hashes: set[str] = set()
    forb_5grams: set[tuple[str, ...]] = set()
    for tasks in bundle["suites"].values():
        for t in tasks:
            if t.get("prompt"):
                p = str(t["prompt"])
                np_ = _norm_prompt(p)
                forb_prompts.add(np_)
                forb_hashes.add(hashlib.sha256(np_.encode("utf-8")).hexdigest())
                forb_5grams.update(_5grams(p))
    if PILOT_120_PATH.is_file():
        for line in PILOT_120_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            p = str(json.loads(line).get("prompt") or "")
            if p:
                np_ = _norm_prompt(p)
                forb_prompts.add(np_)
                forb_hashes.add(hashlib.sha256(np_.encode("utf-8")).hexdigest())
                forb_5grams.update(_5grams(p))

    # 2. Generate all 3 groups of v40 specs
    specs = (
        _gen_long_multi_loop_specs(rng)
        + _gen_memory_slice_specs(rng)
        + _gen_bitwise_and_v4_opcode_specs(rng)
    )
    print(f"Generated {len(specs)} fresh v40 specs across 3 groups", flush=True)

    verified_rows: list[dict[str, Any]] = []
    rl_new_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    token_counts: Counter[str] = Counter()
    ok_by_fam: Counter[str] = Counter()
    ok_by_bucket: Counter[str] = Counter()
    fail_by_fam: Counter[str] = Counter()
    fail_reasons: dict[str, str] = {}
    leaked_skipped = 0

    m_bin = ROOT / "target" / "release" / "manifold"
    oracle_proc = subprocess.Popen(
        [str(m_bin), "mask-server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        with ManifoldClient(binary=m_bin) as mc:
            for idx, sp in enumerate(specs):
                if not sp.tokens or sp.tokens[-1] != "return":
                    sp.tokens = [*sp.tokens, "return"]
                kept_prompts = [
                    p
                    for p in sp.prompts
                    if not _is_blocked_prompt(p, forb_prompts, forb_hashes, forb_5grams)
                ]
                leaked_skipped += len(sp.prompts) - len(kept_prompts)
                if not kept_prompts:
                    continue
                ok, ids, cases, reason = _verify_spec_wasmtime(mc, sp, oracle_proc)
                if not ok:
                    fail_by_fam[sp.family] += 1
                    fail_reasons.setdefault(sp.family, reason)
                    continue
                ok_by_fam[sp.family] += 1
                ok_by_bucket[sp.bucket] += 1
                for t in sp.tokens:
                    token_counts[t] += 1
                sig_id = _sig_id_for_row(sp.param_types, sp.result_type, sp.locs, sp.has_memory)
                for p_idx, prompt in enumerate(kept_prompts):
                    row = {
                        "category": f"v40_{sp.bucket}",
                        "family": sp.family,
                        "bucket": sp.bucket,
                        "sig_id": sig_id,
                        "prompt": prompt,
                        "param_types": sp.param_types,
                        "result_type": sp.result_type,
                        "locals": sp.locs,
                        "memory_pages": sp.memory_pages,
                        "has_memory": sp.has_memory,
                        "helpers": [],
                        "imports": [],
                        "tok_names": sp.tokens,
                        "ids": ids,
                        "cases": cases,
                        "source": "v40_ir160_synth_verified",
                        "raw_len": len(sp.tokens),
                        "macro_len": len(sp.tokens),
                    }
                    verified_rows.append(row)
                    if p_idx == 0:
                        rl_new_by_bucket[sp.bucket].append(row)
                if (idx + 1) % 300 == 0:
                    print(
                        f"  verified {idx + 1}/{len(specs)} (ok_specs={sum(ok_by_fam.values())}, "
                        f"fails={sum(fail_by_fam.values())}, elapsed={time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
    finally:
        oracle_proc.terminate()
        oracle_proc.wait(timeout=5)

    missing_v4 = [t for t in NEW_V4_TOKENS if token_counts[t] == 0]
    low_v4 = {t: token_counts[t] for t in NEW_V4_TOKENS if token_counts[t] < 40}
    print(
        f"v40 verified specs={sum(ok_by_fam.values())}, rows={len(verified_rows)}, "
        f"failed_specs={sum(fail_by_fam.values())}, leaked_skipped={leaked_skipped}, "
        f"v4_covered={len(NEW_V4_TOKENS) - len(missing_v4)}/{len(NEW_V4_TOKENS)}, "
        f"v4_below_40={low_v4}",
        flush=True,
    )
    if fail_by_fam:
        print("  FAILURES:", dict(fail_by_fam), "reasons:", fail_reasons, flush=True)
        raise RuntimeError(f"Non-zero failed_specs={sum(fail_by_fam.values())}: {fail_reasons}")
    if missing_v4:
        raise RuntimeError(f"Missing Macro-IR v4 tokens: {missing_v4}")

    # 3. Stratified split of NEW v40 rows (88% train / 12% val per family)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in verified_rows:
        by_fam[r["family"]].append(r)
    v40_new_train: list[dict[str, Any]] = []
    v40_new_val: list[dict[str, Any]] = []
    for fam in sorted(by_fam):
        frows = by_fam[fam]
        rng.shuffle(frows)
        n_val = max(1, min(10, len(frows) // 8)) if len(frows) >= 2 else 0
        for i, r in enumerate(frows):
            clean = {k: v for k, v in r.items() if k != "cases"}
            if i < n_val:
                v40_new_val.append(r)
            else:
                v40_new_train.append(clean)

    # 4. Merge with v38_sft_train.jsonl (already contains v17 dedup + v38 + boosts)
    v38_train = [
        json.loads(line)
        for line in V38_TRAIN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v38_val = [
        json.loads(line)
        for line in V38_VAL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen_hashes: set[str] = set()
    merged_train: list[dict[str, Any]] = []
    for r in v38_train:
        ids = r.get("ids") or []
        if not ids or len(ids) > 126:
            continue
        # Remove any legacy prompt collision vs pilot_120 just in case
        if _norm_prompt(str(r.get("prompt") or "")) in forb_prompts:
            leaked_skipped += 1
            continue
        h = hashlib.sha256(
            (str(r["prompt"]).strip() + "|" + json.dumps(ids)).encode("utf-8")
        ).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            merged_train.append(r)

    for r in v40_new_train:
        h = hashlib.sha256(
            (str(r["prompt"]).strip() + "|" + json.dumps(r["ids"])).encode("utf-8")
        ).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            merged_train.append(r)

    # Spare-4-local augmentation on 50% of new v40 non-memory loops AND memory slices with len(locals) < 4
    spare_aug: list[dict[str, Any]] = []
    for r in v40_new_train:
        locs = list(r.get("locals") or [])
        if (
            (r.get("has_memory") or r.get("bucket") in ("long_gt_48", "loop"))
            and 1 <= len(locs) < 4
            and rng.random() < 0.50
        ):
            rc = dict(r)
            rc["locals"] = ["i32", "i32", "i32", "i32"]
            rc["source"] = "v40+spare4loc"
            spare_aug.append(rc)

    # 2x boost on long_gt_48 rows so >48-token multi-loop/slice tasks get ~10-12% training share!
    long_boost = [
        dict(r, source=str(r.get("source") or "v40") + "+long_boost")
        for r in v40_new_train
        if len(r.get("ids") or []) > 48
    ]
    full_train = merged_train + spare_aug + long_boost
    rng.shuffle(full_train)

    full_val = v38_val + v40_new_val
    val_long_cnt = sum(1 for r in full_val if len(r.get("ids") or []) > 48)

    # 5. Build stratified 2,800-task RL pool (prioritize long_gt_48, memory, bitwise, loops, scalar_i64_f32!)
    for blist in rl_new_by_bucket.values():
        rng.shuffle(blist)
    # Also harvest v38 verified rows that have cases (especially loop/slice/v17 bitwise)
    v38_rl_extra: list[dict[str, Any]] = []
    for r in v38_train:
        if r.get("cases") and r.get("family") in (
            "mbpp_bitwise_math",
            "slice_scans_u8_i32_i64",
            "multi_loop_long",
            "iter_loops_classic",
        ):
            v38_rl_extra.append(r)
    rng.shuffle(v38_rl_extra)

    rl_pool: list[dict[str, Any]] = []
    seen_rl: set[str] = set()

    def _add_rl(rows_src: list[dict[str, Any]], cap: int) -> int:
        added = 0
        for r in rows_src:
            if added >= cap:
                break
            p_key = _norm_prompt(str(r.get("prompt") or ""))
            if not p_key or p_key in seen_rl or p_key in forb_prompts:
                continue
            seen_rl.add(p_key)
            rl_pool.append(r)
            added += 1
        return added

    rl_counts = {
        "long_gt_48": _add_rl(rl_new_by_bucket["long_gt_48"], 750),
        "memory": _add_rl(rl_new_by_bucket["memory"], 550),
        "bitwise": _add_rl(rl_new_by_bucket["bitwise"], 600),
        "scalar_i64_f32": _add_rl(rl_new_by_bucket["scalar_i64_f32"], 600),
        "loop": _add_rl(rl_new_by_bucket["loop"], 300),
    }
    # Fill remaining to 2,800 from v38 extra / overflow
    if len(rl_pool) < 2800:
        rl_counts["v38_extra"] = _add_rl(v38_rl_extra, 2800 - len(rl_pool))
    rng.shuffle(rl_pool)

    # Exact leak audit assertion
    exact_leaks = sum(
        1 for r in full_train + rl_pool if _norm_prompt(str(r.get("prompt") or "")) in forb_prompts
    )
    assert exact_leaks == 0, f"EXACT LEAK DETECTED: {exact_leaks}"

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    _write_jsonl(OUT_DIR / "v40_sft_train.jsonl", full_train)
    _write_jsonl(OUT_DIR / "v40_sft_val.jsonl", full_val)
    _write_jsonl(OUT_DIR / "v40_rl_pool.jsonl", rl_pool)

    train_long = sum(1 for r in full_train if len(r.get("ids") or []) > 48)
    rl_long = sum(1 for r in rl_pool if len(r.get("ids") or []) > 48)
    rl_mem = sum(1 for r in rl_pool if r.get("has_memory") or r.get("memory_pages") is not None)
    summary = {
        "version": "v40_ir160_expanded",
        "vocab_size": 160,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "v40_specs_generated": len(specs),
        "v40_specs_verified": sum(ok_by_fam.values()),
        "v40_specs_failed": sum(fail_by_fam.values()),
        "v40_by_bucket": dict(sorted(ok_by_bucket.items())),
        "v40_leaked_skipped": leaked_skipped,
        "exact_leaks_after_audit": exact_leaks,
        "new_v4_tokens_covered": len(NEW_V4_TOKENS) - len(missing_v4),
        "new_v4_token_counts": {t: token_counts[t] for t in NEW_V4_TOKENS},
        "v4_below_40": low_v4,
        "v40_new_train_rows": len(v40_new_train),
        "v40_new_val_rows": len(v40_new_val),
        "spare_4loc_augmented_rows": len(spare_aug),
        "long_gt_48_boost_rows": len(long_boost),
        "total_train_rows": len(full_train),
        "total_train_long_gt_48": train_long,
        "total_val_rows": len(full_val),
        "total_val_long_gt_48": val_long_cnt,
        "rl_pool_rows": len(rl_pool),
        "rl_pool_long_gt_48": rl_long,
        "rl_pool_memory": rl_mem,
        "rl_pool_by_bucket": rl_counts,
        "counts_by_family": dict(sorted(ok_by_fam.items())),
        "isolation_note": "ZERO reads of sealed_600_cohort_1 or sealed_600_cohort_2; exact+5-gram filtered vs eval_bundle_296 and pilot_120.",
    }
    (OUT_DIR / "v40_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)

    py_hf = "/opt/homebrew/Cellar/hf/2.8.0/libexec/bin/python"
    subprocess.run(
        [
            py_hf,
            "-c",
            (
                "from huggingface_hub import HfApi; api = HfApi(); "
                "api.upload_folder(folder_path='/tmp/vc-v40-build', path_in_repo='v40', "
                "repo_id='swolf616/vectorcompiler-data-v13', repo_type='dataset', "
                "commit_message='feat(v40): expanded leak-free 160-token corpus (long_gt_48, slices, bitwise, all 33 v4 opcodes)')"
            ),
        ],
        check=True,
    )
    print("Uploaded v40/ to swolf616/vectorcompiler-data-v13!", flush=True)


if __name__ == "__main__":
    main()
