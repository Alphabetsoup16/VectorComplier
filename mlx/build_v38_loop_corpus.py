#!/usr/bin/env python3
"""Option A (`v38`): Leak-Free 160-Token Macro-IR v4 Algorithmic Loop & MVP Corpus Builder.

Generates Wasmtime-verified canonical `160`-tok Macro-IR v4 rows across textbook CS
algorithmic loop, recurrence, integer division/remainder, direct comparison, bit intrinsic,
64-bit integer, f32 math/comparison, and 8-local families, merges with deduplicated
`v17/v17_sft_train.jsonl`, applies 50% spare-local (`4`-local) scratchpad augmentation on
non-memory loop rows (`1 <= len(locals) < 4`), strictly excludes any overlap with
`ExecutableBench-296`, asserts 100% coverage of all 33 new tokens (`127..159`), and uploads
`v38/` to `swolf616/vectorcompiler-data-v13`.

STRICT M0 ISOLATION: NEVER reads `sealed_600_cohort_1` or `sealed_600_cohort_2`.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter, deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from train_typed_v2 import TYPED_NAME_TO_ID, TYPED_VOCAB_NAMES  # noqa: E402
from vectorcompiler import ManifoldClient  # noqa: E402

CANON_160_NAMES = TYPED_VOCAB_NAMES[:160]
CANON_160_SET = frozenset(CANON_160_NAMES)
NEW_V4_TOKENS = TYPED_VOCAB_NAMES[127:160]
V17_TRAIN = Path("/tmp/vc-cache/v38_data/v17_sft_train.jsonl")
V17_VAL = Path("/tmp/vc-cache/v38_data/v17_sft_val.jsonl")
EVAL_296_PATH = Path("/tmp/vc-cache/v38_data/eval_bundle_296.json")
OUT_DIR = Path("/tmp/vc-v38-build")


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _i64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


def _u64(x: int) -> int:
    return x & 0xFFFFFFFFFFFFFFFF


def _trunc_div(a: int, b: int) -> int:
    # Truncate toward zero matching WebAssembly div_s semantics
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _trunc_rem(a: int, b: int) -> int:
    # Remainder sign follows dividend matching WebAssembly rem_s semantics
    return a - _trunc_div(a, b) * b


def _rotl32(x: int, k: int) -> int:
    x = _u32(x)
    s = k & 31
    return _i32(((x << s) | (x >> ((32 - s) & 31))) & 0xFFFFFFFF)


def _rotr32(x: int, k: int) -> int:
    x = _u32(x)
    s = k & 31
    return _i32(((x >> s) | (x << ((32 - s) & 31))) & 0xFFFFFFFF)


def _clz32(x: int) -> int:
    u = _u32(x)
    return 32 if u == 0 else 32 - u.bit_length()


def _ctz32(x: int) -> int:
    u = _u32(x)
    return 32 if u == 0 else (u & -u).bit_length() - 1


def _popcnt32(x: int) -> int:
    return _u32(x).bit_count()


def _f32(x: float) -> float:
    import struct

    return float(struct.unpack("<f", struct.pack("<f", float(x)))[0])


def _norm_prompt(p: str) -> str:
    return re.sub(r"\s+", " ", p.strip().lower()).rstrip(".")


def _build_const_table(limit: int = 512) -> dict[int, list[str]]:
    atoms: list[tuple[int, str]] = [
        (-1, "i32_const_-1"),
        (0, "i32_const_0"),
        (1, "i32_const_1"),
        (2, "i32_const_2"),
        (3, "i32_const_3"),
        (4, "i32_const_4"),
        (8, "i32_const_8"),
        (10, "i32_const_10"),
        (16, "i32_const_16"),
        (32, "i32_const_32"),
        (100, "i32_const_100"),
        (255, "i32_const_255"),
    ]
    best: dict[int, list[str]] = {v: [name] for v, name in atoms}
    q: deque[int] = deque(sorted(best.keys()))
    while q:
        a = q.popleft()
        ea = best[a]
        if len(ea) >= 5:
            continue
        for b, eb in atoms:
            for nv, op in ((a + b, "i32_add"), (a - b, "i32_sub"), (a * b, "i32_mul")):
                if 0 <= nv <= limit and nv not in best:
                    best[nv] = [*ea, eb, op]
                    q.append(nv)
        for sh in (1, 2, 3, 4):
            nv = a << sh
            if 0 <= nv <= limit and nv not in best:
                sh_tok = {1: "i32_const_1", 2: "i32_const_2", 3: "i32_const_3", 4: "i32_const_4"}[
                    sh
                ]
                best[nv] = [*ea, sh_tok, "i32_shl"]
                q.append(nv)
    return best


CONST_EXPR = _build_const_table(512)


def _ce(n: int) -> list[str]:
    if n in CONST_EXPR:
        return list(CONST_EXPR[n])
    raise ValueError(f"Constant {n} not in prebuilt Macro-IR table")


def _sig_id_for_row(
    param_types: list[str], result_type: str, locs: list[str], has_memory: bool
) -> int:
    # Matches canonical v17 sig_id convention: 1=i64, 2=f32, 3=memory/multi-param, 4=1-param i32 loop
    if result_type == "i64" or "i64" in param_types:
        return 1
    if result_type == "f32" or "f32" in param_types:
        return 2
    if has_memory:
        return 3
    if locs:
        return 4 if len(param_types) == 1 else 3
    return 0


def _while_loop(cond: list[str], body: list[str]) -> list[str]:
    return ["loop_void", *cond, "if_void", *body, "i32_const_1", "br_if_1", "end", "end"]


def _for_range(
    idx: int,
    start_expr: list[str],
    bound_expr: list[str],
    body: list[str],
    *,
    inclusive: bool = False,
) -> list[str]:
    cond = (
        [f"local_get_{idx}", *bound_expr, "i32_le_s"]
        if inclusive
        else [f"local_get_{idx}", *bound_expr, "i32_lt_s"]
    )
    return [
        *start_expr,
        f"local_set_{idx}",
        *_while_loop(
            cond, [*body, f"local_get_{idx}", "i32_const_1", "i32_add", f"local_set_{idx}"]
        ),
    ]


def _for_step(
    idx: int,
    start_expr: list[str],
    bound_expr: list[str],
    step: int,
    body: list[str],
    *,
    inclusive: bool = True,
) -> list[str]:
    cond = (
        [f"local_get_{idx}", *bound_expr, "i32_le_s"]
        if inclusive
        else [f"local_get_{idx}", *bound_expr, "i32_lt_s"]
    )
    return [
        *start_expr,
        f"local_set_{idx}",
        *_while_loop(cond, [*body, f"local_get_{idx}", *_ce(step), "i32_add", f"local_set_{idx}"]),
    ]


# Reference helpers (wrapping 32-bit signed semantics)
def _ref_gcd(a: int, b: int) -> int:
    a, b = abs(_i32(a)), abs(_i32(b))
    while b != 0:
        a, b = b, a % b
    return _i32(a)


def _ref_is_prime(n: int) -> int:
    n = _i32(n)
    if n < 2:
        return 0
    d = 2
    while d * d <= n:
        if n % d == 0:
            return 0
        d += 1
    return 1


def _ref_collatz(n: int) -> int:
    n = _i32(n)
    steps = 0
    while n > 1 and steps < 500:
        n = (n // 2) if (n % 2 == 0) else _i32(3 * n + 1)
        steps += 1
    return steps


class TaskSpec:
    def __init__(
        self,
        family: str,
        param_types: list[str],
        locs: list[str],
        tokens: list[str],
        prompts: list[str],
        ref_fn: Callable[..., Any],
        cases_args: list[list[Any]],
        *,
        result_type: str = "i32",
        has_memory: bool = False,
        memory_pages: int | None = None,
        mem_cases: list[dict[str, Any]] | None = None,
    ) -> None:
        self.family = family
        self.param_types = param_types
        self.result_type = result_type
        self.locs = locs
        self.tokens = tokens
        self.prompts = prompts
        self.ref_fn = ref_fn
        self.cases_args = cases_args
        self.has_memory = has_memory
        self.memory_pages = memory_pages
        self.mem_cases = mem_cases


def _gen_all_families(rng: random.Random) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    # Fixed representative arg lists
    c1 = [[0], [1], [2], [3], [5], [7], [10], [12]]
    c1_pos = [[1], [2], [3], [5], [7], [9], [12], [15]]
    c1_big = [[0], [1], [7], [15], [27], [42], [100], [255]]
    c1_dgt = [[0], [5], [12], [99], [123], [4056], [9876], [12345]]
    c2_sm = [[0, 0], [1, 3], [2, 5], [3, 4], [4, 7], [5, 2], [6, 6], [2, 8]]
    c2_gcd = [[0, 5], [6, 4], [12, 18], [15, 25], [21, 14], [48, 18], [35, 49], [17, 13]]

    # 1. Linear / quadratic / cubic series sums
    for _c_idx in range(28):
        p = rng.choice([1, 2, 3, 4])
        q = rng.choice([0, 1, 2, 3])
        deg = rng.choice([1, 2, 3])
        if deg == 1:
            term = ["local_get_2", *_ce(p), "i32_mul", *_ce(q), "i32_add"]
            t_txt = f"{p}*i + {q}" if q else f"{p}*i"

            def fn(n, p=p, q=q):
                return _i32(sum(_i32(p * i + q) for i in range(1, max(0, n) + 1)))
        elif deg == 2:
            term = ["local_get_2", "local_get_2", "i32_mul", *_ce(p), "i32_mul", *_ce(q), "i32_add"]
            t_txt = f"{p}*i^2 + {q}" if q else f"{p}*i^2"

            def fn(n, p=p, q=q):
                return _i32(sum(_i32(p * i * i + q) for i in range(1, max(0, n) + 1)))
        else:
            term = [
                "local_get_2",
                "local_get_2",
                "i32_mul",
                "local_get_2",
                "i32_mul",
                *_ce(q),
                "i32_add",
            ]
            t_txt = f"i^3 + {q}" if q else "i^3"

            def fn(n, q=q):
                return _i32(sum(_i32(i * i * i + q) for i in range(1, max(0, n) + 1)))

        toks = [
            "zero_l1",
            *_for_range(2, ["i32_const_1"], ["local_get_0"], [*term, "acc_add_l1"], inclusive=True),
            "local_get_1",
            "return",
        ]
        prompts = [
            f"Compute the sum of ({t_txt}) for i from 1 to a inclusive.",
            f"Iteratively sum {t_txt} for i = 1..=a.",
            f"Using a loop, compute sum_{{i=1..a}} ({t_txt}).",
            f"Accumulate {t_txt} over integers 1 through a (0 if a <= 0).",
            f"Find the total of ({t_txt}) from 1 to a in i32 arithmetic.",
            f"Evaluate the series sum ({t_txt}) as i runs from 1 to a.",
        ]
        specs.append(TaskSpec("v38_series_poly", ["i32"], ["i32", "i32"], toks, prompts, fn, c1))

    # 2. Alternating sign series: sum_{i=1..n} (-1)^i * (p*i + q)
    for _ in range(18):
        p = rng.choice([1, 2, 3])
        q = rng.choice([0, 1, 2])

        def fn(n, p=p, q=q):
            return _i32(
                sum((-1 if i % 2 == 1 else 1) * (p * i + q) for i in range(1, max(0, n) + 1))
            )

        body = [
            "local_get_2",
            *_ce(p),
            "i32_mul",
            *_ce(q),
            "i32_add",
            "local_set_3",
            "local_get_2",
            "i32_const_1",
            "i32_and",
            "if_void",
            "local_get_1",
            "local_get_3",
            "i32_sub",
            "local_set_1",
            "else",
            "local_get_1",
            "local_get_3",
            "i32_add",
            "local_set_1",
            "end",
        ]
        toks = [
            "zero_l1",
            *_for_range(2, ["i32_const_1"], ["local_get_0"], body, inclusive=True),
            "local_get_1",
            "return",
        ]
        t_txt = f"{p}*i + {q}" if q else f"{p}*i"
        prompts = [
            f"Compute the alternating sum (-1)^i * ({t_txt}) for i from 1 to a.",
            f"Iteratively add ({t_txt}) for even i and subtract for odd i in 1..=a.",
            f"Sum (-1)^i * ({t_txt}) over 1 <= i <= a using a loop.",
            f"Evaluate alternating series for {t_txt} from i = 1 to a.",
            f"Compute sum_{{i=1..a}} (even(i) ? +1 : -1) * ({t_txt}).",
            f"Using a loop over 1..=a, accumulate alternating signed ({t_txt}).",
        ]
        specs.append(
            TaskSpec(
                "v38_alternating_series", ["i32"], ["i32", "i32", "i32"], toks, prompts, fn, c1
            )
        )

    # 3. Step-by-k series
    for start in (0, 1, 2):
        for step in (2, 3, 4):
            for mult in (1, 2, 3):

                def fn(n, s=start, st=step, m=mult):
                    return _i32(sum(_i32(i * m) for i in range(s, max(-1, n) + 1, st)))

                toks = [
                    "zero_l1",
                    *_for_step(
                        2,
                        _ce(start),
                        ["local_get_0"],
                        step,
                        ["local_get_2", *_ce(mult), "i32_mul", "acc_add_l1"],
                        inclusive=True,
                    ),
                    "local_get_1",
                    "return",
                ]
                prompts = [
                    f"Sum {mult}*i for i from {start} to a stepping by {step}.",
                    f"Compute sum of multiples {mult}*i starting at {start} up to a with step {step}.",
                    f"Iteratively add {mult}*i for i = {start}, {start + step}, ... <= a.",
                    f"Accumulate {mult}*i across range {start}..=a in increments of {step}.",
                    f"Find total of {mult}*i stepping by {step} from {start} through a.",
                    f"Loop from {start} to a by {step} and sum {mult}*i.",
                ]
                specs.append(
                    TaskSpec("v38_step_series", ["i32"], ["i32", "i32"], toks, prompts, fn, c1_pos)
                )

    # 4. Range a..=b sums, products, and XOR reductions
    for mode in ("sum", "sum_sq", "xor", "prod"):
        for c in (0, 1, 2, 3):
            if mode == "sum":

                def fn(a, b, c=c):
                    return _i32(sum(_i32(i + c) for i in range(a, b + 1))) if a <= b else 0

                init, acc = ["zero_l2"], ["local_get_3", *_ce(c), "i32_add", "acc_add_l2"]
                desc = f"sum of (i + {c})" if c else "sum of i"
            elif mode == "sum_sq":

                def fn(a, b, c=c):
                    return _i32(sum(_i32(i * i + c) for i in range(a, b + 1))) if a <= b else 0

                init, acc = (
                    ["zero_l2"],
                    ["local_get_3", "local_get_3", "i32_mul", *_ce(c), "i32_add", "acc_add_l2"],
                )
                desc = f"sum of (i^2 + {c})" if c else "sum of i^2"
            elif mode == "xor":

                def _x(a, b, c=c):
                    r = 0
                    for i in range(a, b + 1):
                        r ^= _i32(i + c)
                    return _i32(r)

                fn = _x
                init, acc = ["zero_l2"], ["local_get_3", *_ce(c), "i32_add", "acc_xor_l2"]
                desc = f"XOR of (i + {c})" if c else "XOR of i"
            else:

                def _pr(a, b, c=c):
                    r = 1
                    for i in range(a, b + 1):
                        r = _i32(r * _i32(i + c))
                    return _i32(r)

                fn = _pr
                init, acc = (
                    ["i32_const_1", "local_set_2"],
                    ["local_get_2", "local_get_3", *_ce(c), "i32_add", "i32_mul", "local_set_2"],
                )
                desc = f"product of (i + {c})" if c else "product of i"
            toks = [
                *init,
                *_for_range(3, ["local_get_0"], ["local_get_1"], acc, inclusive=True),
                "local_get_2",
                "return",
            ]
            prompts = [
                f"Compute the {desc} for integers i from a to b inclusive.",
                f"Iteratively find the {desc} over range a..=b.",
                f"Using a loop over a <= i <= b, compute the {desc}.",
                f"Evaluate the {desc} as i runs from a through b.",
                f"Calculate {desc} between a and b inclusive (wrapping i32).",
                f"Return the {desc} across all integers in [a, b].",
            ]
            specs.append(
                TaskSpec(
                    "v38_range_reduce", ["i32", "i32"], ["i32", "i32"], toks, prompts, fn, c2_sm
                )
            )

    # 5. Conditional modular accumulators (sum/count where i % m == r)
    for m in (2, 3, 4, 5, 7):
        for r in range(min(m, 3)):
            for kind in ("count", "sum"):
                if kind == "count":

                    def fn(n, m=m, r=r):
                        return sum(1 for i in range(1, max(0, n) + 1) if i % m == r)

                    upd = ["i32_const_1", "acc_add_l1"]
                    desc = f"count how many integers i in 1..=a satisfy i % {m} == {r}"
                else:

                    def fn(n, m=m, r=r):
                        return _i32(sum(i for i in range(1, max(0, n) + 1) if i % m == r))

                    upd = ["local_get_2", "acc_add_l1"]
                    desc = f"sum all integers i in 1..=a where i % {m} == {r}"
                body = [
                    "local_get_2",
                    *_ce(m),
                    "i32_rem_u",
                    *_ce(r),
                    "i32_eq",
                    "if_void",
                    *upd,
                    "end",
                ]
                toks = [
                    "zero_l1",
                    *_for_range(2, ["i32_const_1"], ["local_get_0"], body, inclusive=True),
                    "local_get_1",
                    "return",
                ]
                prompts = [
                    f"Using a loop, {desc}.",
                    f"Iteratively {desc}.",
                    f"Over 1 <= i <= a, {desc}.",
                    f"For integers from 1 to a inclusive, {desc}.",
                    f"Compute via loop: {desc}.",
                    f"Loop i from 1 to a and {desc}.",
                ]
                specs.append(
                    TaskSpec("v38_mod_filter", ["i32"], ["i32", "i32"], toks, prompts, fn, c1_big)
                )

    # 6. Generalized 2-term linear recurrences (incl. Fibonacci, Lucas, Pell, Jacobsthal)
    rec2_configs = [
        (0, 1, 1, 1, "Fibonacci"),
        (2, 1, 1, 1, "Lucas"),
        (0, 1, 2, 1, "Pell"),
        (0, 1, 1, 2, "Jacobsthal"),
        (1, 2, 1, 1, "shifted Fibonacci"),
        (1, 3, 1, 1, "shifted Lucas"),
        (1, 1, 2, 1, "recurrence"),
        (0, 1, 3, 1, "recurrence"),
        (1, 2, 2, 1, "recurrence"),
        (0, 2, 1, 1, "doubled Fibonacci"),
        (1, 1, 1, 2, "recurrence"),
        (2, 3, 1, 1, "recurrence"),
    ]
    for b0, b1, p, q, name in rec2_configs:

        def _r2(n, b0=b0, b1=b1, p=p, q=q):
            if n <= 0:
                return b0
            x, y = b0, b1
            for _ in range(n - 1):
                x, y = y, _i32(p * y + q * x)
            return y

        # locals: l1=prev, l2=curr, l3=tmp, l4=i
        toks = [
            "local_get_0",
            "i32_const_0",
            "i32_gt_s",
            "i32_eqz",
            "if_i32",
            *_ce(b0),
            "else",
            *_ce(b0),
            "local_set_1",
            *_ce(b1),
            "local_set_2",
            *_for_range(
                4,
                ["i32_const_2"],
                ["local_get_0"],
                [
                    "local_get_2",
                    *_ce(p),
                    "i32_mul",
                    "local_get_1",
                    *_ce(q),
                    "i32_mul",
                    "i32_add",
                    "local_set_3",
                    "local_get_2",
                    "local_set_1",
                    "local_get_3",
                    "local_set_2",
                ],
                inclusive=True,
            ),
            "local_get_2",
            "end",
            "return",
        ]
        eq_txt = f"F(i) = {p}*F(i-1) + {q}*F(i-2)" if (p > 1 or q > 1) else "F(i) = F(i-1) + F(i-2)"
        if name == "Fibonacci":
            prompts = [
                "Compute the a-th Fibonacci number iteratively with F(0)=0, F(1)=1.",
                "Find the ath Fibonacci number.",
                "Return F(a) where F(0)=0, F(1)=1, F(i)=F(i-1)+F(i-2).",
                "Iteratively compute Fibonacci(a).",
                "What is the a-th term of the Fibonacci sequence (0, 1, 1, 2, 3, ...)?",
                "Using a loop, compute the Fibonacci number at index a.",
            ]
        elif name == "Lucas":
            prompts = [
                "Compute the a-th Lucas number with L(0)=2, L(1)=1, L(i)=L(i-1)+L(i-2).",
                "Find the ath Lucas number.",
                "Return L(a) for the Lucas sequence starting at 2, 1.",
                "Iteratively compute Lucas(a).",
                "What is term a of the Lucas recurrence (2, 1, 3, 4, 7, ...)?",
                "Using a loop, evaluate the a-th Lucas number.",
            ]
        else:
            prompts = [
                f"Compute F(a) for the recurrence F(0)={b0}, F(1)={b1}, {eq_txt}.",
                f"Iteratively evaluate the {name} sequence at index a: F(0)={b0}, F(1)={b1}, {eq_txt}.",
                f"Return the a-th term with F(0)={b0}, F(1)={b1}, {eq_txt}.",
                f"Using a loop, compute F(a) given F(0)={b0}, F(1)={b1}, {eq_txt}.",
                f"Find term a of F(0)={b0}, F(1)={b1}, {eq_txt}.",
                f"Evaluate {name}(a) iteratively (wrapping i32).",
            ]
        specs.append(
            TaskSpec(
                "v38_recurrence_2",
                ["i32"],
                ["i32", "i32", "i32", "i32"],
                toks,
                prompts,
                _r2,
                [[0], [1], [2], [3], [5], [7], [10], [15]],
            )
        )

    # 7. 3-term recurrences (Tribonacci variants)
    for b0, b1, b2 in ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 1, 2)):

        def _r3(n, b0=b0, b1=b1, b2=b2):
            if n <= 0:
                return b0
            if n == 1:
                return b1
            if n == 2:
                return b2
            a0, a1, a2 = b0, b1, b2
            for _ in range(n - 2):
                a0, a1, a2 = a1, a2, _i32(a0 + a1 + a2)
            return a2

        # locals: l1=a0, l2=a1, l3=a2, l4=tmp, l5=i
        toks = [
            "local_get_0",
            "i32_const_3",
            "i32_lt_s",
            "if_i32",
            "local_get_0",
            "i32_const_0",
            "i32_gt_s",
            "i32_eqz",
            "if_i32",
            *_ce(b0),
            "else",
            "local_get_0",
            "i32_const_1",
            "i32_eq",
            "if_i32",
            *_ce(b1),
            "else",
            *_ce(b2),
            "end",
            "end",
            "else",
            *_ce(b0),
            "local_set_1",
            *_ce(b1),
            "local_set_2",
            *_ce(b2),
            "local_set_3",
            *_for_range(
                5,
                ["i32_const_3"],
                ["local_get_0"],
                [
                    "local_get_1",
                    "local_get_2",
                    "i32_add",
                    "local_get_3",
                    "i32_add",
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
            "local_get_3",
            "end",
            "return",
        ]
        prompts = [
            f"Compute T(a) for the Tribonacci recurrence T(0)={b0}, T(1)={b1}, T(2)={b2}, T(i)=T(i-1)+T(i-2)+T(i-3).",
            f"Iteratively evaluate the 3-term recurrence starting ({b0}, {b1}, {b2}) at index a.",
            f"Find the a-th term of T(0)={b0}, T(1)={b1}, T(2)={b2}, T(i)=T(i-1)+T(i-2)+T(i-3).",
            f"Using a loop, return T(a) for Tribonacci initial values ({b0}, {b1}, {b2}).",
            f"Compute the a-th Tribonacci-like number starting with {b0}, {b1}, {b2}.",
            f"Return term a of the order-3 linear recurrence ({b0}, {b1}, {b2}).",
        ]
        specs.append(
            TaskSpec(
                "v38_recurrence_3",
                ["i32"],
                ["i32", "i32", "i32", "i32", "i32"],
                toks,
                prompts,
                _r3,
                [[0], [1], [2], [3], [4], [6], [9], [12]],
            )
        )

    # 8. Iterated LCG / bitwise map a steps starting from b
    for p, q, mod in ((3, 1, 100), (5, 3, 97), (7, 1, 64), (3, 5, 128), (11, 7, 255)):

        def _lcg(n, x, p=p, q=q, m=mod):
            cur = _i32(x)
            for _ in range(max(0, n)):
                cur = (
                    _i32(_i32(cur * p + q) % m)
                    if _i32(cur * p + q) >= 0
                    else _i32(-((-_i32(cur * p + q)) % m))
                )
            return cur

        # Use unsigned rem for non-negative x; test non-neg cases
        toks = [
            "local_get_1",
            "local_set_2",
            *_for_range(
                3,
                ["i32_const_0"],
                ["local_get_0"],
                [
                    "local_get_2",
                    *_ce(p),
                    "i32_mul",
                    *_ce(q),
                    "i32_add",
                    *_ce(mod),
                    "i32_rem_u",
                    "local_set_2",
                ],
                inclusive=False,
            ),
            "local_get_2",
            "return",
        ]
        prompts = [
            f"Apply x = ({p}*x + {q}) % {mod} iteratively a times starting at x = b.",
            f"Compute the a-th iterate of map f(x) = ({p}*x + {q}) mod {mod} starting from b.",
            f"Run a steps of LCG x = ({p}*x + {q}) % {mod} with seed b.",
            f"Starting with x=b, repeat x=({p}*x+{q})%{mod} for a iterations and return x.",
            f"Iterate linear congruential step ({p}*x + {q}) mod {mod} a times on b.",
            f"Loop a times updating b = ({p}*b + {q}) % {mod} and return the result.",
        ]
        specs.append(
            TaskSpec(
                "v38_iter_lcg",
                ["i32", "i32"],
                ["i32", "i32"],
                toks,
                prompts,
                _lcg,
                [[0, 5], [1, 5], [2, 3], [3, 7], [5, 1], [6, 9], [10, 4], [4, 12]],
            )
        )

    # 9. Factorial & double factorial
    def _ref_fact(n: int) -> int:
        r = 1
        for i in range(2, max(0, n) + 1):
            r = _i32(r * i)
        return r

    toks_fact = [
        "i32_const_1",
        "local_set_1",
        *_for_range(
            2,
            ["i32_const_2"],
            ["local_get_0"],
            ["local_get_1", "local_get_2", "i32_mul", "local_set_1"],
            inclusive=True,
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_factorial",
            ["i32"],
            ["i32", "i32"],
            toks_fact,
            [
                "Compute the factorial a! iteratively (wrapping i32, 1 for a <= 1).",
                "Return a! using a loop.",
                "Calculate factorial of a via iteration.",
                "Multiply 1 * 2 * ... * a iteratively.",
                "Find a factorial (wrapping 32-bit integer).",
                "Evaluate n! iteratively for input a.",
            ],
            _ref_fact,
            [[0], [1], [2], [3], [5], [6], [8], [10]],
        )
    )

    def _ref_dfact(n: int) -> int:
        r = 1
        k = _i32(n)
        while k > 1:
            r = _i32(r * k)
            k -= 2
        return r

    toks_dfact = [
        "i32_const_1",
        "local_set_1",
        *_while_loop(
            ["local_get_0", "i32_const_1", "i32_gt_s"],
            [
                "local_get_1",
                "local_get_0",
                "i32_mul",
                "local_set_1",
                "local_get_0",
                "i32_const_2",
                "i32_sub",
                "local_set_0",
            ],
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_double_factorial",
            ["i32"],
            ["i32"],
            toks_dfact,
            [
                "Compute the double factorial a!! iteratively (a*(a-2)*(a-4)...).",
                "Return a!! by multiplying downward in steps of 2 while > 1.",
                "Calculate double factorial of a using a loop.",
                "Evaluate the product a * (a-2) * (a-4) * ... down to 1 or 2.",
                "Find a!! (wrapping i32).",
                "Iteratively compute double factorial a!!.",
            ],
            _ref_dfact,
            [[0], [1], [2], [3], [5], [6], [7], [9]],
        )
    )

    # 10. Euclidean GCD(a, b) and LCM(a, b)
    toks_gcd = [
        "local_get_0",
        "i32_const_0",
        "i32_lt_s",
        "if_void",
        "i32_const_0",
        "local_get_0",
        "i32_sub",
        "local_set_0",
        "end",
        "local_get_1",
        "i32_const_0",
        "i32_lt_s",
        "if_void",
        "i32_const_0",
        "local_get_1",
        "i32_sub",
        "local_set_1",
        "end",
        *_while_loop(
            ["local_get_1", "i32_const_0", "i32_gt_s"],
            [
                "local_get_0",
                "local_get_1",
                "i32_rem_u",
                "local_set_2",
                "local_get_1",
                "local_set_0",
                "local_get_2",
                "local_set_1",
            ],
        ),
        "local_get_0",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_gcd",
            ["i32", "i32"],
            ["i32"],
            toks_gcd,
            [
                "Compute the greatest common divisor gcd(a, b) using the Euclidean algorithm.",
                "Return gcd(a, b) via iterative remainder loop.",
                "Find the GCD of non-negative integers a and b.",
                "Calculate greatest common divisor of a and b.",
                "What is gcd(a, b)?",
                "Using Euclid's loop, compute gcd(a, b).",
            ],
            _ref_gcd,
            c2_gcd,
        )
    )

    def _ref_lcm(a: int, b: int) -> int:
        a, b = abs(_i32(a)), abs(_i32(b))
        if a == 0 or b == 0:
            return 0
        return _i32((a // _ref_gcd(a, b)) * b)

    toks_lcm = [
        "local_get_0",
        "i32_eqz",
        "local_get_1",
        "i32_eqz",
        "i32_or",
        "if_i32",
        "i32_const_0",
        "else",
        "local_get_0",
        "local_set_2",
        "local_get_1",
        "local_set_3",
        *_while_loop(
            ["local_get_3", "i32_const_0", "i32_gt_s"],
            [
                "local_get_2",
                "local_get_3",
                "i32_rem_u",
                "local_set_4",
                "local_get_3",
                "local_set_2",
                "local_get_4",
                "local_set_3",
            ],
        ),
        "local_get_0",
        "local_get_2",
        "i32_div_s",
        "local_get_1",
        "i32_mul",
        "end",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_lcm",
            ["i32", "i32"],
            ["i32", "i32", "i32"],
            toks_lcm,
            [
                "Compute the least common multiple lcm(a, b) for non-negative integers.",
                "Return lcm(a, b) via Euclidean gcd loop.",
                "Find the LCM of a and b (0 if either is 0).",
                "Calculate least common multiple of a and b.",
                "What is lcm(a, b)?",
                "Iteratively compute lcm(a, b) = (a / gcd(a, b)) * b.",
            ],
            _ref_lcm,
            [[0, 5], [4, 6], [6, 9], [12, 18], [5, 7], [15, 20], [8, 12], [9, 12]],
        )
    )

    # 11. Count divisors & sum of divisors
    for kind in ("count", "sum"):
        if kind == "count":

            def fn(n):
                return sum(1 for d in range(1, max(0, n) + 1) if n % d == 0)

            upd = ["i32_const_1", "acc_add_l1"]
            prompts = [
                "Count the number of positive divisors of a.",
                "Return how many integers d in 1..=a divide a evenly.",
                "Find the divisor count tau(a) using a loop.",
                "Compute number of factors of a.",
                "Using a loop from 1 to a, count divisors of a.",
                "How many positive divisors does a have?",
            ]
        else:

            def fn(n):
                return _i32(sum(d for d in range(1, max(0, n) + 1) if n % d == 0))

            upd = ["local_get_2", "acc_add_l1"]
            prompts = [
                "Compute the sum of all positive divisors of a.",
                "Return sigma(a), the sum of divisors of a.",
                "Find the sum of factors of a using a loop.",
                "Iteratively sum every d in 1..=a such that a % d == 0.",
                "What is the sum of positive divisors of a?",
                "Using a loop from 1 to a, add all divisors of a.",
            ]
        body = ["local_get_0", "local_get_2", "i32_rem_u", "i32_eqz", "if_void", *upd, "end"]
        toks = [
            "zero_l1",
            *_for_range(2, ["i32_const_1"], ["local_get_0"], body, inclusive=True),
            "local_get_1",
            "return",
        ]
        specs.append(
            TaskSpec(
                f"v38_divisors_{kind}",
                ["i32"],
                ["i32", "i32"],
                toks,
                prompts,
                fn,
                [[1], [2], [6], [10], [12], [16], [24], [28]],
            )
        )

    # 12. Primality check (is_prime -> 0/1) & smallest prime factor
    toks_prime = [
        "local_get_0",
        "i32_const_2",
        "i32_lt_s",
        "if_i32",
        "i32_const_0",
        "else",
        "i32_const_2",
        "local_set_1",
        "i32_const_1",
        "local_set_2",
        *_while_loop(
            [
                "local_get_1",
                "local_get_1",
                "i32_mul",
                "local_get_0",
                "i32_gt_s",
                "i32_eqz",
                "local_get_2",
                "i32_and",
            ],
            [
                "local_get_0",
                "local_get_1",
                "i32_rem_u",
                "i32_eqz",
                "if_void",
                "i32_const_0",
                "local_set_2",
                "else",
                "local_get_1",
                "i32_const_1",
                "i32_add",
                "local_set_1",
                "end",
            ],
        ),
        "local_get_2",
        "end",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_is_prime",
            ["i32"],
            ["i32", "i32"],
            toks_prime,
            [
                "Return 1 if a is prime, otherwise 0.",
                "Check primality of a via trial division loop (return 1/0).",
                "Determine whether integer a is a prime number (1 for prime, 0 otherwise).",
                "Test if a is prime using a loop up to sqrt(a).",
                "Is a prime? Return 1 if yes, 0 if no.",
                "Iteratively verify primality of a returning 1 or 0.",
            ],
            _ref_is_prime,
            [[0], [1], [2], [3], [4], [9], [17], [25]],
        )
    )

    def _ref_spf(n: int) -> int:
        n = _i32(n)
        if n < 2:
            return n
        d = 2
        while d * d <= n:
            if n % d == 0:
                return d
            d += 1
        return n

    toks_spf = [
        "local_get_0",
        "i32_const_2",
        "i32_lt_s",
        "if_i32",
        "local_get_0",
        "else",
        "i32_const_2",
        "local_set_1",
        "i32_const_0",
        "local_set_2",
        *_while_loop(
            [
                "local_get_1",
                "local_get_1",
                "i32_mul",
                "local_get_0",
                "i32_gt_s",
                "i32_eqz",
                "local_get_2",
                "i32_eqz",
                "i32_and",
            ],
            [
                "local_get_0",
                "local_get_1",
                "i32_rem_u",
                "i32_eqz",
                "if_void",
                "local_get_1",
                "local_set_2",
                "else",
                "local_get_1",
                "i32_const_1",
                "i32_add",
                "local_set_1",
                "end",
            ],
        ),
        "local_get_2",
        "if_i32",
        "local_get_2",
        "else",
        "local_get_0",
        "end",
        "end",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_smallest_prime_factor",
            ["i32"],
            ["i32", "i32"],
            toks_spf,
            [
                "Find the smallest prime factor of a (return a if a < 2).",
                "Return the least divisor > 1 of a.",
                "Compute spf(a) via trial division loop.",
                "What is the smallest factor greater than 1 of a?",
                "Iteratively locate the smallest prime divisor of a.",
                "Find the minimum prime dividing a.",
            ],
            _ref_spf,
            [[1], [2], [9], [15], [17], [21], [35], [49]],
        )
    )

    # 13. Count primes <= n & sum of primes <= n
    for kind in ("count", "sum"):
        if kind == "count":

            def fn(n):
                return sum(1 for x in range(2, max(0, n) + 1) if _ref_is_prime(x))

            upd = ["i32_const_1", "acc_add_l1"]
            prompts = [
                "Count the number of primes less than or equal to a.",
                "Compute prime counting function pi(a) iteratively.",
                "Return how many prime numbers are in 2..=a.",
                "Find the count of primes <= a using nested loops.",
                "Using a loop, count primes up to a inclusive.",
                "Evaluate pi(a) for integer a.",
            ]
        else:

            def fn(n):
                return _i32(sum(x for x in range(2, max(0, n) + 1) if _ref_is_prime(x)))

            upd = ["local_get_2", "acc_add_l1"]
            prompts = [
                "Compute the sum of all prime numbers less than or equal to a.",
                "Iteratively sum primes in 2..=a.",
                "Find the total of all primes up to a inclusive.",
                "Using nested loops, sum every prime <= a.",
                "Return the sum of primes from 2 through a.",
                "Add all prime integers <= a.",
            ]
        # l1=acc, l2=x, l3=is_p, l4=d
        inner = [
            "i32_const_1",
            "local_set_3",
            "i32_const_2",
            "local_set_4",
            *_while_loop(
                ["local_get_4", "local_get_4", "i32_mul", "local_get_2", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_2",
                    "local_get_4",
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "i32_const_0",
                    "local_set_3",
                    "end",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                ],
            ),
            "local_get_3",
            "if_void",
            *upd,
            "end",
        ]
        toks = [
            "zero_l1",
            *_for_range(2, ["i32_const_2"], ["local_get_0"], inner, inclusive=True),
            "local_get_1",
            "return",
        ]
        specs.append(
            TaskSpec(
                f"v38_primes_{kind}",
                ["i32"],
                ["i32", "i32", "i32", "i32"],
                toks,
                prompts,
                fn,
                [[1], [2], [5], [10], [15], [20], [25], [30]],
            )
        )

    # 14. Euler's totient phi(n)
    def _ref_phi(n: int) -> int:
        n = _i32(n)
        if n <= 0:
            return 0
        return sum(1 for k in range(1, n + 1) if _ref_gcd(k, n) == 1)

    # l1=count, l2=k, l3=x, l4=y, l5=t
    toks_phi = [
        "zero_l1",
        *_for_range(
            2,
            ["i32_const_1"],
            ["local_get_0"],
            [
                "local_get_2",
                "local_set_3",
                "local_get_0",
                "local_set_4",
                *_while_loop(
                    ["local_get_4", "i32_const_0", "i32_gt_s"],
                    [
                        "local_get_3",
                        "local_get_4",
                        "i32_rem_u",
                        "local_set_5",
                        "local_get_4",
                        "local_set_3",
                        "local_get_5",
                        "local_set_4",
                    ],
                ),
                "local_get_3",
                "i32_const_1",
                "i32_eq",
                "if_void",
                "i32_const_1",
                "acc_add_l1",
                "end",
            ],
            inclusive=True,
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_totient",
            ["i32"],
            ["i32", "i32", "i32", "i32", "i32"],
            toks_phi,
            [
                "Compute Euler's totient function phi(a) counting integers in 1..=a coprime to a.",
                "Return phi(a) iteratively using gcd.",
                "Count how many k in 1..=a have gcd(k, a) == 1.",
                "Calculate Euler totient of a via loop.",
                "Find phi(a) for positive integer a.",
                "Using a loop, compute the count of integers coprime to a up to a.",
            ],
            _ref_phi,
            [[0], [1], [2], [6], [9], [10], [12], [15]],
        )
    )

    # 15. Bitwise popcount (loop) & parity of set bits
    def _ref_pop(x: int) -> int:
        return bin(_u32(x)).count("1")

    toks_pop = [
        "zero_l1",
        *_while_loop(
            ["local_get_0", "i32_eqz", "i32_eqz"],
            [
                "local_get_0",
                "i32_const_1",
                "i32_and",
                "acc_add_l1",
                "local_get_0",
                "i32_const_1",
                "i32_shr_u",
                "local_set_0",
            ],
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_popcount_loop",
            ["i32"],
            ["i32"],
            toks_pop,
            [
                "Count the number of set 1-bits (popcount) in 32-bit integer a using a loop.",
                "Iteratively compute popcount(a).",
                "Return the Hamming weight of unsigned 32-bit integer a via bit-shift loop.",
                "Count how many 1 bits are set in a.",
                "Using a while loop, sum the binary digits of a.",
                "Compute the set bit count of a.",
            ],
            _ref_pop,
            c1_big,
        )
    )

    def _ref_parity(x: int) -> int:
        return bin(_u32(x)).count("1") & 1

    toks_par = [
        "zero_l1",
        *_while_loop(
            ["local_get_0", "i32_eqz", "i32_eqz"],
            [
                "local_get_0",
                "i32_const_1",
                "i32_and",
                "acc_xor_l1",
                "local_get_0",
                "i32_const_1",
                "i32_shr_u",
                "local_set_0",
            ],
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_bit_parity_loop",
            ["i32"],
            ["i32"],
            toks_par,
            [
                "Compute the parity of set bits in a (1 if odd count, 0 if even) via loop.",
                "Return popcount(a) % 2 iteratively.",
                "Determine bit parity of 32-bit integer a using a loop.",
                "XOR all bits of a together in a loop.",
                "Find odd parity bit (0 or 1) of a.",
                "Iteratively check whether a has an odd number of 1-bits.",
            ],
            _ref_parity,
            c1_big,
        )
    )

    # 16. Trailing zeros (ctz loop) & floor_log2 / bit length
    def _ref_ctz(x: int) -> int:
        u = _u32(x)
        if u == 0:
            return 32
        c = 0
        while (u & 1) == 0:
            u >>= 1
            c += 1
        return c

    toks_ctz = [
        "local_get_0",
        "i32_eqz",
        "if_i32",
        *_ce(32),
        "else",
        "zero_l1",
        *_while_loop(
            ["local_get_0", "i32_const_1", "i32_and", "i32_eqz"],
            [
                "i32_const_1",
                "acc_add_l1",
                "local_get_0",
                "i32_const_1",
                "i32_shr_u",
                "local_set_0",
            ],
        ),
        "local_get_1",
        "end",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_ctz_loop",
            ["i32"],
            ["i32"],
            toks_ctz,
            [
                "Count trailing zero bits of a via loop (32 if a == 0).",
                "Compute ctz(a) iteratively.",
                "Return how many consecutive low 0-bits a has.",
                "Using a while loop, shift right until the lowest bit is 1 and count steps.",
                "Find trailing zero count of 32-bit integer a.",
                "Evaluate count_trailing_zeros(a).",
            ],
            _ref_ctz,
            [[0], [1], [2], [4], [8], [12], [24], [80]],
        )
    )

    def _ref_bitlen(x: int) -> int:
        return _u32(x).bit_length()

    toks_blen = [
        "zero_l1",
        *_while_loop(
            ["local_get_0", "i32_eqz", "i32_eqz"],
            [
                "i32_const_1",
                "acc_add_l1",
                "local_get_0",
                "i32_const_1",
                "i32_shr_u",
                "local_set_0",
            ],
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_bit_length_loop",
            ["i32"],
            ["i32"],
            toks_blen,
            [
                "Compute the binary bit length of unsigned 32-bit integer a (0 if a == 0).",
                "Count how many right shifts by 1 turn a into 0.",
                "Return floor(log2(a)) + 1 for a > 0 (0 for a == 0).",
                "Find the number of bits needed to represent a.",
                "Iteratively compute bit_length(a).",
                "Using a loop, count divisions by 2 until a reaches 0.",
            ],
            _ref_bitlen,
            c1_big,
        )
    )

    # 17. Reverse lower k bits
    def _ref_revbits(x: int, k: int) -> int:
        u = _u32(x)
        r = 0
        for _ in range(max(0, min(k, 31))):
            r = (r << 1) | (u & 1)
            u >>= 1
        return _i32(r)

    # p0=x, p1=k, l2=res, l3=i
    toks_revb = [
        "zero_l2",
        *_for_range(
            3,
            ["i32_const_0"],
            ["local_get_1"],
            [
                "local_get_2",
                "i32_const_1",
                "i32_shl",
                "local_get_0",
                "i32_const_1",
                "i32_and",
                "i32_or",
                "local_set_2",
                "local_get_0",
                "i32_const_1",
                "i32_shr_u",
                "local_set_0",
            ],
            inclusive=False,
        ),
        "local_get_2",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_reverse_k_bits",
            ["i32", "i32"],
            ["i32", "i32"],
            toks_revb,
            [
                "Reverse the lowest b bits of integer a using a loop.",
                "Return the bit-reversal of the bottom b bits of a.",
                "Iteratively shift out b LSBs of a and build the reversed integer.",
                "Using a loop of b steps, reverse the low b bits of a.",
                "Compute reverse_low_bits(a, b).",
                "Mirror the least-significant b bits of a.",
            ],
            _ref_revbits,
            [[5, 4], [6, 4], [13, 4], [1, 8], [170, 8], [19, 6], [25, 5], [0, 8]],
        )
    )

    # 18. Base-10 & base-b digit sum
    def _ref_dsum10(n: int) -> int:
        n = abs(_i32(n))
        s = 0
        while n > 0:
            s += n % 10
            n //= 10
        return s

    toks_ds10 = [
        "local_get_0",
        "i32_const_0",
        "i32_lt_s",
        "if_void",
        "i32_const_0",
        "local_get_0",
        "i32_sub",
        "local_set_0",
        "end",
        "zero_l1",
        *_while_loop(
            ["local_get_0", "i32_const_0", "i32_gt_s"],
            [
                "local_get_0",
                "i32_const_10",
                "i32_rem_u",
                "acc_add_l1",
                "local_get_0",
                "i32_const_10",
                "i32_div_s",
                "local_set_0",
            ],
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_digit_sum_10",
            ["i32"],
            ["i32"],
            toks_ds10,
            [
                "Compute the sum of decimal digits of a.",
                "Return the base-10 digit sum of integer a using a loop.",
                "Add together all digits of a in base 10.",
                "Iteratively extract digits with % 10 and / 10 to sum them.",
                "What is the digit sum of a?",
                "Using a loop, compute sum_digits(a).",
            ],
            _ref_dsum10,
            c1_dgt,
        )
    )

    for base in (2, 3, 4, 5, 8, 16):

        def _ref_dsb(n: int, b: int = base) -> int:
            n = abs(_i32(n))
            s = 0
            while n > 0:
                s += n % b
                n //= b
            return s

        toks_dsb = [
            "local_get_0",
            "i32_const_0",
            "i32_lt_s",
            "if_void",
            "i32_const_0",
            "local_get_0",
            "i32_sub",
            "local_set_0",
            "end",
            "zero_l1",
            *_while_loop(
                ["local_get_0", "i32_const_0", "i32_gt_s"],
                [
                    "local_get_0",
                    *_ce(base),
                    "i32_rem_u",
                    "acc_add_l1",
                    "local_get_0",
                    *_ce(base),
                    "i32_div_s",
                    "local_set_0",
                ],
            ),
            "local_get_1",
            "return",
        ]
        specs.append(
            TaskSpec(
                "v38_digit_sum_base",
                ["i32"],
                ["i32"],
                toks_dsb,
                [
                    f"Compute the sum of digits of a in base {base}.",
                    f"Iteratively sum the base-{base} digits of integer a.",
                    f"Return base_{base}_digit_sum(a) using a loop.",
                    f"Extract digits using % {base} and / {base} and sum them.",
                    f"Find total of digits when a is written in base {base}.",
                    f"Loop dividing a by {base} and accumulate remainders.",
                ],
                _ref_dsb,
                c1_dgt,
            )
        )

    # 19. Count decimal digits & reverse decimal digits
    def _ref_dcnt(n: int) -> int:
        n = abs(_i32(n))
        if n == 0:
            return 1
        c = 0
        while n > 0:
            c += 1
            n //= 10
        return c

    toks_dcnt = [
        "local_get_0",
        "i32_eqz",
        "if_i32",
        "i32_const_1",
        "else",
        "local_get_0",
        "i32_const_0",
        "i32_lt_s",
        "if_void",
        "i32_const_0",
        "local_get_0",
        "i32_sub",
        "local_set_0",
        "end",
        "zero_l1",
        *_while_loop(
            ["local_get_0", "i32_const_0", "i32_gt_s"],
            [
                "i32_const_1",
                "acc_add_l1",
                "local_get_0",
                "i32_const_10",
                "i32_div_s",
                "local_set_0",
            ],
        ),
        "local_get_1",
        "end",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_digit_count",
            ["i32"],
            ["i32"],
            toks_dcnt,
            [
                "Count the number of decimal digits in integer a (1 for a == 0).",
                "Return how many base-10 digits a has.",
                "Iteratively divide a by 10 to count its digits.",
                "Find digit_count(a) using a loop.",
                "How many digits are in the decimal representation of a?",
                "Compute the decimal length of a.",
            ],
            _ref_dcnt,
            c1_dgt,
        )
    )

    def _ref_drev(n: int) -> int:
        n = max(0, _i32(n))
        r = 0
        while n > 0:
            r = _i32(r * 10 + (n % 10))
            n //= 10
        return r

    toks_drev = [
        "zero_l1",
        *_while_loop(
            ["local_get_0", "i32_const_0", "i32_gt_s"],
            [
                "local_get_1",
                "i32_const_10",
                "i32_mul",
                "local_get_0",
                "i32_const_10",
                "i32_rem_u",
                "i32_add",
                "local_set_1",
                "local_get_0",
                "i32_const_10",
                "i32_div_s",
                "local_set_0",
            ],
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_digit_reverse",
            ["i32"],
            ["i32"],
            toks_drev,
            [
                "Reverse the decimal digits of non-negative integer a.",
                "Return integer a with its base-10 digits reversed.",
                "Iteratively reverse digits of a using % 10 and / 10.",
                "Using a loop, flip the decimal digits of a.",
                "Compute reverse_digits(a).",
                "What is a written backwards in base 10?",
            ],
            _ref_drev,
            [[0], [5], [12], [120], [123], [4506], [9876], [10203]],
        )
    )

    # 20. Digital root (iterated digit sum until < 10)
    def _ref_droot(n: int) -> int:
        n = max(0, _i32(n))
        while n >= 10:
            s = 0
            while n > 0:
                s += n % 10
                n //= 10
            n = s
        return n

    toks_droot = [
        *_while_loop(
            ["local_get_0", "i32_const_10", "i32_lt_s", "i32_eqz"],
            [
                "zero_l1",
                *_while_loop(
                    ["local_get_0", "i32_const_0", "i32_gt_s"],
                    [
                        "local_get_0",
                        "i32_const_10",
                        "i32_rem_u",
                        "acc_add_l1",
                        "local_get_0",
                        "i32_const_10",
                        "i32_div_s",
                        "local_set_0",
                    ],
                ),
                "local_get_1",
                "local_set_0",
            ],
        ),
        "local_get_0",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_digital_root",
            ["i32"],
            ["i32"],
            toks_droot,
            [
                "Compute the digital root of non-negative integer a (repeatedly sum digits until < 10).",
                "Return digital_root(a) using nested loops.",
                "Iteratively replace a with its decimal digit sum until a single digit remains.",
                "Find the single-digit digital root of a.",
                "Using a loop, repeatedly add the digits of a until less than 10.",
                "Evaluate the digital root of a.",
            ],
            _ref_droot,
            [[0], [7], [10], [38], [99], [1234], [9875], [99999]],
        )
    )

    # 21. Collatz step count & halving step count
    toks_col = [
        "zero_l1",
        *_while_loop(
            ["local_get_0", "i32_const_1", "i32_gt_s"],
            [
                "local_get_0",
                "i32_const_1",
                "i32_and",
                "i32_eqz",
                "if_void",
                "local_get_0",
                "i32_const_1",
                "i32_shr_u",
                "local_set_0",
                "else",
                "local_get_0",
                "i32_const_3",
                "i32_mul",
                "i32_const_1",
                "i32_add",
                "local_set_0",
                "end",
                "i32_const_1",
                "acc_add_l1",
            ],
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_collatz_steps",
            ["i32"],
            ["i32"],
            toks_col,
            [
                "Count Collatz steps from a to reach 1 (n/2 if even, 3n+1 if odd).",
                "Return the stopping time of the Collatz sequence starting at a.",
                "Using a loop, count iterations of the 3n+1 problem from a until reaching 1.",
                "How many Collatz steps does it take for a to reach 1?",
                "Iteratively apply even->a/2, odd->3*a+1 until a==1 and return step count.",
                "Compute collatz_steps(a).",
            ],
            _ref_collatz,
            [[1], [2], [3], [6], [7], [9], [19], [27]],
        )
    )

    def _ref_halving(n: int) -> int:
        n = max(0, _i32(n))
        c = 0
        while n > 1:
            n = n // 2 if n % 2 == 0 else n - 1
            c += 1
        return c

    toks_halv = [
        "zero_l1",
        *_while_loop(
            ["local_get_0", "i32_const_1", "i32_gt_s"],
            [
                "local_get_0",
                "i32_const_1",
                "i32_and",
                "i32_eqz",
                "if_void",
                "local_get_0",
                "i32_const_1",
                "i32_shr_u",
                "local_set_0",
                "else",
                "local_get_0",
                "i32_const_1",
                "i32_sub",
                "local_set_0",
                "end",
                "i32_const_1",
                "acc_add_l1",
            ],
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_halving_steps",
            ["i32"],
            ["i32"],
            toks_halv,
            [
                "Count steps to reduce a to 1 by dividing by 2 if even or subtracting 1 if odd.",
                "Iteratively halve a (or decrement when odd) until a <= 1 and count steps.",
                "Return steps needed to turn a into 1 using (even: a/2, odd: a-1).",
                "How many steps to reach 1 from a via halving/decrementing?",
                "Using a loop, count operations reducing a to 1.",
                "Compute halving_steps(a).",
            ],
            _ref_halving,
            [[1], [2], [5], [8], [14], [15], [31], [64]],
        )
    )

    # 22. Iterative integer power a^b & modular exponentiation a^b mod m
    def _ref_pow(a: int, b: int) -> int:
        r = 1
        for _ in range(max(0, b)):
            r = _i32(r * a)
        return r

    toks_pow = [
        "i32_const_1",
        "local_set_2",
        *_for_range(
            3,
            ["i32_const_0"],
            ["local_get_1"],
            ["local_get_2", "local_get_0", "i32_mul", "local_set_2"],
            inclusive=False,
        ),
        "local_get_2",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_pow_iter",
            ["i32", "i32"],
            ["i32", "i32"],
            toks_pow,
            [
                "Compute wrapping integer power a^b iteratively for non-negative b.",
                "Return a raised to the power b using a loop.",
                "Multiply a by itself b times iteratively (wrapping i32).",
                "Calculate power(a, b) via loop.",
                "Evaluate a ** b for non-negative integer b.",
                "Iteratively compute a^b.",
            ],
            _ref_pow,
            [[2, 0], [2, 1], [2, 5], [3, 4], [5, 3], [7, 2], [-2, 3], [4, 5]],
        )
    )

    for mod in (7, 13, 17, 19, 31, 97, 100, 101, 255):

        def _ref_powmod(a: int, b: int, m: int = mod) -> int:
            r = 1 % m
            base = _u32(a) % m
            exp = max(0, _i32(b))
            while exp > 0:
                if exp & 1:
                    r = (r * base) % m
                base = (base * base) % m
                exp >>= 1
            return _i32(r)

        # p0=base, p1=exp, l2=res
        toks_pm = [
            "i32_const_1",
            "local_set_2",
            "local_get_0",
            *_ce(mod),
            "i32_rem_u",
            "local_set_0",
            *_while_loop(
                ["local_get_1", "i32_const_0", "i32_gt_s"],
                [
                    "local_get_1",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_2",
                    "local_get_0",
                    "i32_mul",
                    *_ce(mod),
                    "i32_rem_u",
                    "local_set_2",
                    "end",
                    "local_get_0",
                    "local_get_0",
                    "i32_mul",
                    *_ce(mod),
                    "i32_rem_u",
                    "local_set_0",
                    "local_get_1",
                    "i32_const_1",
                    "i32_shr_u",
                    "local_set_1",
                ],
            ),
            "local_get_2",
            "return",
        ]
        specs.append(
            TaskSpec(
                "v38_pow_mod",
                ["i32", "i32"],
                ["i32"],
                toks_pm,
                [
                    f"Compute a^b mod {mod} using binary exponentiation loop.",
                    f"Return modular power (a ** b) % {mod} iteratively.",
                    f"Calculate (a^b) mod {mod} for non-negative b.",
                    f"Using exponentiation by squaring, find a^b % {mod}.",
                    f"Evaluate power_mod(a, b, {mod}).",
                    f"Compute modular exponentiation a^b modulo {mod}.",
                ],
                _ref_powmod,
                [[2, 0], [2, 5], [3, 7], [5, 11], [7, 13], [4, 6], [9, 4], [12, 5]],
            )
        )

    # 23. Integer sqrt floor(sqrt(a)) & triangular / tetrahedral numbers
    def _ref_isqrt(n: int) -> int:
        n = max(0, _i32(n))
        return math.isqrt(n)

    toks_isqrt = [
        "zero_l1",
        *_while_loop(
            [
                "local_get_1",
                "i32_const_1",
                "i32_add",
                "local_get_1",
                "i32_const_1",
                "i32_add",
                "i32_mul",
                "local_get_0",
                "i32_gt_s",
                "i32_eqz",
            ],
            [
                "i32_const_1",
                "acc_add_l1",
            ],
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_isqrt_loop",
            ["i32"],
            ["i32"],
            toks_isqrt,
            [
                "Compute integer square root floor(sqrt(a)) using a loop.",
                "Return largest r >= 0 with r*r <= a.",
                "Find isqrt(a) iteratively.",
                "Using a loop, compute floor of the square root of non-negative a.",
                "Calculate the integer square root of a.",
                "Evaluate floor(sqrt(a)) iteratively.",
            ],
            _ref_isqrt,
            [[0], [1], [2], [4], [8], [15], [16], [100]],
        )
    )

    def _ref_tri(n: int) -> int:
        return _i32(sum(range(1, max(0, n) + 1)))

    toks_tri = [
        "zero_l1",
        *_for_range(
            2, ["i32_const_1"], ["local_get_0"], ["local_get_2", "acc_add_l1"], inclusive=True
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_triangular",
            ["i32"],
            ["i32", "i32"],
            toks_tri,
            [
                "Compute the a-th triangular number iteratively (1 + 2 + ... + a).",
                "Return the ath triangular number.",
                "Using a loop, sum 1 + 2 + ... + a.",
                "Find triangular(a) iteratively.",
                "Evaluate the sum of the first a positive integers.",
                "Compute T_a = sum_{i=1..a} i.",
            ],
            _ref_tri,
            c1_pos,
        )
    )

    def _ref_tetra(n: int) -> int:
        s = 0
        t = 0
        for i in range(1, max(0, n) + 1):
            t += i
            s = _i32(s + t)
        return s

    toks_tetra = [
        "zero_l1",
        "zero_l2",
        *_for_range(
            3,
            ["i32_const_1"],
            ["local_get_0"],
            ["local_get_3", "acc_add_l2", "local_get_2", "acc_add_l1"],
            inclusive=True,
        ),
        "local_get_1",
        "return",
    ]
    specs.append(
        TaskSpec(
            "v38_tetrahedral",
            ["i32"],
            ["i32", "i32", "i32"],
            toks_tetra,
            [
                "Compute the a-th tetrahedral number iteratively.",
                "Return sum_{i=1..a} T(i) where T(i) is the i-th triangular number.",
                "Find the ath tetrahedral number using a loop.",
                "Evaluate the prefix sum of triangular numbers from 1 to a.",
                "Using a loop, compute tetrahedral(a).",
                "Sum triangular numbers 1, 3, 6, ... up to index a.",
            ],
            _ref_tetra,
            [[0], [1], [2], [3], [4], [5], [8], [10]],
        )
    )

    # 24. Nested 2D triangular & rectangular sums
    for kind in ("rect", "tri"):
        for c in (0, 1, 2, 3):
            if kind == "rect":

                def fn(a, b, c=c):
                    return _i32(sum(i * j + c for i in range(max(0, a)) for j in range(max(0, b))))

                # p0=a, p1=b, l2=acc, l3=i, l4=j
                toks = [
                    "zero_l2",
                    *_for_range(
                        3,
                        ["i32_const_0"],
                        ["local_get_0"],
                        [
                            *_for_range(
                                4,
                                ["i32_const_0"],
                                ["local_get_1"],
                                [
                                    "local_get_3",
                                    "local_get_4",
                                    "i32_mul",
                                    *_ce(c),
                                    "i32_add",
                                    "acc_add_l2",
                                ],
                                inclusive=False,
                            ),
                        ],
                        inclusive=False,
                    ),
                    "local_get_2",
                    "return",
                ]
                expr_t = f"i*j + {c}" if c else "i*j"
                prompts = [
                    f"Compute nested 2D sum of ({expr_t}) for 0 <= i < a and 0 <= j < b.",
                    f"Using nested loops over i in 0..a-1, j in 0..b-1, sum {expr_t}.",
                    f"Return sum_{{i=0..a-1}} sum_{{j=0..b-1}} ({expr_t}).",
                    f"Accumulate {expr_t} across an a-by-b rectangular loop grid.",
                    f"Iteratively evaluate the double sum of ({expr_t}) for i < a, j < b.",
                    f"Find total of {expr_t} in nested rectangular loops bounded by a and b.",
                ]
                specs.append(
                    TaskSpec(
                        "v38_nested_rect",
                        ["i32", "i32"],
                        ["i32", "i32", "i32"],
                        toks,
                        prompts,
                        fn,
                        [[0, 0], [1, 3], [2, 3], [3, 4], [4, 2], [5, 5], [3, 6], [6, 3]],
                    )
                )
            else:

                def fn(n, c=c):
                    return _i32(sum(i + j + c for i in range(max(0, n)) for j in range(i + 1)))

                # p0=n, l1=acc, l2=i, l3=j
                toks = [
                    "zero_l1",
                    *_for_range(
                        2,
                        ["i32_const_0"],
                        ["local_get_0"],
                        [
                            *_for_range(
                                3,
                                ["i32_const_0"],
                                ["local_get_2"],
                                [
                                    "local_get_2",
                                    "local_get_3",
                                    "i32_add",
                                    *_ce(c),
                                    "i32_add",
                                    "acc_add_l1",
                                ],
                                inclusive=True,
                            ),
                        ],
                        inclusive=False,
                    ),
                    "local_get_1",
                    "return",
                ]
                expr_t = f"i + j + {c}" if c else "i + j"
                prompts = [
                    f"Compute the nested triangular double sum of ({expr_t}) for 0 <= j <= i < a.",
                    f"Using nested loops, sum {expr_t} over triangle 0 <= j <= i < a.",
                    f"Return sum_{{i=0..a-1}} sum_{{j=0..i}} ({expr_t}).",
                    f"Accumulate {expr_t} across all pairs (i, j) with 0 <= j <= i < a.",
                    f"Iteratively compute triangular 2D sum of ({expr_t}) up to a.",
                    f"Find double sum of ({expr_t}) for j from 0 to i, i from 0 to a-1.",
                ]
                specs.append(
                    TaskSpec(
                        "v38_nested_tri",
                        ["i32"],
                        ["i32", "i32", "i32"],
                        toks,
                        prompts,
                        fn,
                        [[0], [1], [2], [3], [4], [5], [7], [9]],
                    )
                )

    # --- Macro-IR v4 (160-token) Native WebAssembly MVP families ---
    # 39. Signed/unsigned i32 division & signed remainder (`i32_div_s`, `i32_div_u`, `i32_rem_s`, `i32_const_100`)
    specs.append(
        TaskSpec(
            "v38_int_div_rem",
            ["i32", "i32"],
            [],
            [
                "local_get_1",
                "i32_eqz",
                "local_get_0",
                "i32_const_1",
                "i32_const_32",
                "i32_const_1",
                "i32_sub",
                "i32_shl",
                "i32_eq",
                "local_get_1",
                "i32_const_-1",
                "i32_eq",
                "i32_and",
                "i32_or",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "local_get_1",
                "i32_div_s",
                "end",
                "return",
            ],
            [
                "Compute signed integer division a / b (returning 0 on divisor 0 or overflow).",
                "Return safe signed quotient i32_div_s(a, b) with 0 fallback on trap.",
                "Divide signed 32-bit integer a by b truncating toward zero.",
                "Evaluate safe truncating division a // b for i32 inputs.",
            ],
            lambda a, b: (
                0
                if (b == 0 or (_i32(a) == -2147483648 and _i32(b) == -1))
                else _i32(_trunc_div(_i32(a), _i32(b)))
            ),
            [[10, 3], [-10, 3], [10, -3], [-10, -3], [42, 0], [100, 7], [-25, 5], [0, 9]],
        )
    )
    specs.append(
        TaskSpec(
            "v38_int_div_rem",
            ["i32", "i32"],
            [],
            [
                "local_get_1",
                "i32_eqz",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "local_get_1",
                "i32_div_u",
                "end",
                "return",
            ],
            [
                "Compute unsigned 32-bit integer division a / b (0 if b == 0).",
                "Return i32_div_u(a, b), returning 0 when b is zero.",
                "Divide a by b interpreting both as unsigned 32-bit integers.",
                "Unsigned floor division of a by b with divide-by-zero guard.",
            ],
            lambda a, b: 0 if _u32(b) == 0 else _i32(_u32(a) // _u32(b)),
            [[10, 3], [-1, 2], [-10, 2], [255, 16], [100, 0], [1000, 33], [0, 7], [-2, 1]],
        )
    )
    specs.append(
        TaskSpec(
            "v38_int_div_rem",
            ["i32", "i32"],
            [],
            [
                "local_get_1",
                "i32_eqz",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "local_get_1",
                "i32_rem_s",
                "end",
                "return",
            ],
            [
                "Compute signed 32-bit remainder a % b (dividend sign, 0 if b == 0).",
                "Return safe signed remainder i32_rem_s(a, b).",
                "Find the remainder when signed i32 a is divided by b (0 if b == 0).",
                "Evaluate truncating signed modulo of a by b.",
            ],
            lambda a, b: 0 if _i32(b) == 0 else _i32(_trunc_rem(_i32(a), _i32(b))),
            [[10, 3], [-10, 3], [10, -3], [-10, -3], [42, 0], [99, 10], [-17, 5], [7, 7]],
        )
    )
    for pct in (10, 20, 25, 30, 40, 50, 80):
        specs.append(
            TaskSpec(
                "v38_int_div_rem",
                ["i32"],
                [],
                ["local_get_0", *_ce(pct), "i32_mul", "i32_const_100", "i32_div_s", "return"],
                [
                    f"Compute {pct}% of integer a as (a * {pct}) / 100.",
                    f"Return truncated integer percentage ({pct} * a) / 100.",
                    f"Calculate {pct} percent of a using signed i32 division by 100.",
                    f"Scale a by {pct}/100 with integer truncation toward zero.",
                ],
                lambda a, p=pct: _i32(_trunc_div(_i32(_i32(a) * p), 100)),
                [[0], [50], [100], [123], [400], [-250], [999], [1000]],
            )
        )
    # Ceiling division for positive a, b: (a + b - 1) / b
    specs.append(
        TaskSpec(
            "v38_int_div_rem",
            ["i32", "i32"],
            [],
            [
                "local_get_1",
                "i32_const_0",
                "i32_le_s",
                "local_get_0",
                "i32_const_0",
                "i32_le_s",
                "i32_or",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "local_get_1",
                "i32_add",
                "i32_const_1",
                "i32_sub",
                "local_get_1",
                "i32_div_s",
                "end",
                "return",
            ],
            [
                "Compute ceiling division ceil(a / b) for positive integers (0 otherwise).",
                "Return the smallest integer >= a / b when a > 0 and b > 0.",
                "Calculate safe positive integer ceiling quotient (a + b - 1) / b.",
                "How many buckets of size b are needed to hold a items?",
            ],
            lambda a, b: (
                0
                if (_i32(a) <= 0 or _i32(b) <= 0)
                else _i32(_trunc_div(_i32(_i32(a) + _i32(b) - 1), _i32(b)))
            ),
            [[10, 3], [9, 3], [1, 5], [0, 5], [10, 0], [100, 7], [25, 4], [-3, 2]],
        )
    )
    # Signed midpoint via div_s by 2
    specs.append(
        TaskSpec(
            "v38_int_div_rem",
            ["i32", "i32"],
            [],
            ["local_get_0", "local_get_1", "i32_add", "i32_const_2", "i32_div_s", "return"],
            [
                "Compute the average (a + b) / 2 using signed integer division.",
                "Return the truncated midpoint of i32 a and b.",
                "Find (a + b) / 2 truncating toward zero.",
                "Calculate the mean of two signed integers a and b.",
            ],
            lambda a, b: _i32(_trunc_div(_i32(_i32(a) + _i32(b)), 2)),
            [[0, 0], [4, 6], [3, 4], [-5, -2], [-10, 3], [100, 201], [7, 8], [-1, 0]],
        )
    )

    # 40. Direct comparisons (`i32_ne`, `i32_le_s`, `i32_le_u`, `i32_ge_s`, `i32_ge_u`)
    for op, label, py_fn in (
        ("i32_ne", "!=", lambda a, b: 1 if _i32(a) != _i32(b) else 0),
        ("i32_le_s", "<= (signed)", lambda a, b: 1 if _i32(a) <= _i32(b) else 0),
        ("i32_le_u", "<= (unsigned)", lambda a, b: 1 if _u32(a) <= _u32(b) else 0),
        ("i32_ge_s", ">= (signed)", lambda a, b: 1 if _i32(a) >= _i32(b) else 0),
        ("i32_ge_u", ">= (unsigned)", lambda a, b: 1 if _u32(a) >= _u32(b) else 0),
    ):
        specs.append(
            TaskSpec(
                "v38_cmp_direct",
                ["i32", "i32"],
                [],
                ["local_get_0", "local_get_1", op, "return"],
                [
                    f"Return 1 if a {label} b, else 0.",
                    f"Evaluate comparison a {op} b as an i32 boolean.",
                    f"Check whether a {label} b in 32-bit integer arithmetic.",
                    f"Compare a and b using {op}.",
                ],
                py_fn,
                [[0, 0], [1, 2], [2, 1], [-1, 1], [1, -1], [-5, -5], [-10, -3], [100, 50]],
            )
        )
    # Countdown sum loop using `i32_ge_s` and `i32_ne`
    specs.append(
        TaskSpec(
            "v38_cmp_direct",
            ["i32"],
            ["i32"],
            [
                "zero_l1",
                *_while_loop(
                    ["local_get_0", "i32_const_1", "i32_ge_s"],
                    [
                        "local_get_0",
                        "acc_add_l1",
                        "local_get_0",
                        "i32_const_1",
                        "i32_sub",
                        "local_set_0",
                    ],
                ),
                "local_get_1",
                "return",
            ],
            [
                "Count down from a while a >= 1 and sum all visited values.",
                "Iteratively accumulate a + (a-1) + ... + 1 using a >= 1 loop guard.",
                "Return the sum of integers from a down to 1 (0 if a < 1).",
                "Using a countdown loop checking a >= 1, compute triangular(a).",
            ],
            lambda n: _i32(sum(range(1, max(0, _i32(n)) + 1))),
            [[0], [-3], [1], [3], [5], [10], [15], [20]],
        )
    )
    specs.append(
        TaskSpec(
            "v38_cmp_direct",
            ["i32"],
            ["i32"],
            [
                "zero_l1",
                *_while_loop(
                    ["local_get_0", "i32_const_0", "i32_ne"],
                    [
                        "i32_const_1",
                        "acc_add_l1",
                        "local_get_0",
                        "local_get_0",
                        "i32_const_1",
                        "i32_sub",
                        "i32_and",
                        "local_set_0",
                    ],
                ),
                "local_get_1",
                "return",
            ],
            [
                "Count set bits of a using Brian Kernighan's while a != 0 loop.",
                "Loop while a != 0 clearing the lowest set bit (a & (a - 1)) and count iterations.",
                "Iteratively count 1-bits in i32 a using an i32_ne loop condition.",
                "Compute popcount(a) via repeated a &= (a - 1) while a != 0.",
            ],
            _ref_popcnt_fn := lambda a: _popcnt32(a),
            [[0], [1], [7], [255], [1023], [-1], [0x123456], [-16]],
        )
    )
    # Unsigned range check: a <= b (unsigned) and a >= c (unsigned) -> count via select/clamp
    specs.append(
        TaskSpec(
            "v38_cmp_direct",
            ["i32", "i32", "i32"],
            [],
            [
                "local_get_0",
                "local_get_1",
                "i32_ge_u",
                "local_get_0",
                "local_get_2",
                "i32_le_u",
                "i32_and",
                "return",
            ],
            [
                "Return 1 if unsigned b <= a <= c, else 0.",
                "Check whether a falls within unsigned closed interval [b, c].",
                "Test if u32(a) >= u32(b) and u32(a) <= u32(c).",
                "Unsigned inclusive bounds check returning 1 when a is in [b, c].",
            ],
            lambda a, b, c: 1 if (_u32(b) <= _u32(a) <= _u32(c)) else 0,
            [
                [5, 1, 10],
                [1, 1, 10],
                [10, 1, 10],
                [0, 1, 10],
                [11, 1, 10],
                [-1, 0, -1],
                [-5, 10, -1],
                [5, -10, -1],
            ],
        )
    )

    # 41. Bit intrinsics (`i32_clz`, `i32_ctz`, `i32_popcnt`, `i32_rotl`, `i32_rotr`, `i32_const_32`)
    specs.append(
        TaskSpec(
            "v38_bit_intrinsics",
            ["i32"],
            [],
            ["local_get_0", "i32_clz", "return"],
            [
                "Count leading zero bits in 32-bit integer a (32 if a == 0).",
                "Return i32_clz(a).",
                "How many leading zero bits precede the highest 1-bit in a?",
                "Compute hardware clz(a) on a 32-bit integer.",
            ],
            _clz32,
            [[0], [1], [2], [7], [16], [255], [0x40000000], [-1]],
        )
    )
    specs.append(
        TaskSpec(
            "v38_bit_intrinsics",
            ["i32"],
            [],
            ["i32_const_32", "local_get_0", "i32_clz", "i32_sub", "return"],
            [
                "Compute the bit length of unsigned 32-bit integer a as 32 - clz(a).",
                "Return the minimum number of bits needed to represent u32(a).",
                "Calculate bit_length(a) = 32 - i32_clz(a).",
                "Find the index (1-based) of the most significant set bit in a (0 if a == 0).",
            ],
            lambda a: 32 - _clz32(a),
            [[0], [1], [2], [3], [8], [100], [255], [-1]],
        )
    )
    specs.append(
        TaskSpec(
            "v38_bit_intrinsics",
            ["i32"],
            [],
            ["local_get_0", "i32_ctz", "return"],
            [
                "Count trailing zero bits in 32-bit integer a (32 if a == 0).",
                "Return i32_ctz(a) (the 2-adic valuation of a).",
                "How many consecutive zero bits are at the LSB end of a?",
                "Compute hardware ctz(a) on a 32-bit integer.",
            ],
            _ctz32,
            [[0], [1], [2], [4], [12], [16], [40], [1024]],
        )
    )
    specs.append(
        TaskSpec(
            "v38_bit_intrinsics",
            ["i32"],
            [],
            ["local_get_0", "i32_popcnt", "return"],
            [
                "Count the number of set 1-bits in 32-bit integer a.",
                "Return hardware popcount i32_popcnt(a).",
                "Compute the Hamming weight of 32-bit integer a.",
                "How many bits are set to 1 in the binary representation of a?",
            ],
            _popcnt32,
            [[0], [1], [3], [7], [42], [255], [0x55555555], [-1]],
        )
    )
    specs.append(
        TaskSpec(
            "v38_bit_intrinsics",
            ["i32", "i32"],
            [],
            ["local_get_0", "local_get_1", "i32_xor", "i32_popcnt", "return"],
            [
                "Compute the Hamming distance between 32-bit integers a and b.",
                "Count how many bit positions differ between a and b.",
                "Return popcnt(a ^ b) for i32 inputs a and b.",
                "Calculate bitwise edit distance of a and b.",
            ],
            lambda a, b: _popcnt32(_i32(a) ^ _i32(b)),
            [[0, 0], [1, 0], [7, 0], [5, 3], [0xFF, 0x0F], [12, 12], [-1, 0], [0xAA, 0x55]],
        )
    )
    specs.append(
        TaskSpec(
            "v38_bit_intrinsics",
            ["i32"],
            ["i32", "i32"],
            [
                "zero_l1",
                *_for_range(
                    2,
                    ["i32_const_1"],
                    ["local_get_0"],
                    ["local_get_2", "i32_popcnt", "acc_add_l1"],
                    inclusive=True,
                ),
                "local_get_1",
                "return",
            ],
            [
                "Compute the total number of 1-bits across all integers from 1 to a inclusive.",
                "Sum popcnt(i) for i = 1..=a using a loop.",
                "Return sum_{i=1..a} popcount(i).",
                "Iteratively accumulate set-bit counts from 1 through a.",
            ],
            lambda n: sum(_popcnt32(i) for i in range(1, max(0, _i32(n)) + 1)),
            [[0], [1], [2], [4], [7], [10], [15], [32]],
        )
    )
    specs.append(
        TaskSpec(
            "v38_bit_intrinsics",
            ["i32", "i32"],
            [],
            ["local_get_0", "local_get_1", "i32_rotl", "return"],
            [
                "Rotate 32-bit integer a left by b bits.",
                "Return circular left bit rotation i32_rotl(a, b).",
                "Perform 32-bit rotl(a, b & 31).",
                "Circularly shift bits of a to the left by b positions.",
            ],
            _rotl32,
            [[1, 1], [1, 31], [0x12345678, 4], [0x12345678, 8], [-1, 7], [0, 5], [5, 32], [17, 13]],
        )
    )
    specs.append(
        TaskSpec(
            "v38_bit_intrinsics",
            ["i32", "i32"],
            [],
            ["local_get_0", "local_get_1", "i32_rotr", "return"],
            [
                "Rotate 32-bit integer a right by b bits.",
                "Return circular right bit rotation i32_rotr(a, b).",
                "Perform 32-bit rotr(a, b & 31).",
                "Circularly shift bits of a to the right by b positions.",
            ],
            _rotr32,
            [[1, 1], [1, 31], [0x12345678, 4], [0x12345678, 8], [-1, 7], [0, 5], [5, 32], [17, 13]],
        )
    )

    # 42. 64-bit integer arithmetic & loops (`i64_div_s/u`, `i64_rem_s/u`, `i64_shl/shr_s/shr_u`, `i64_gt_s`, `i64_ne`, `i64_extend_i32_u`)
    for op, desc, py_fn, cases_64 in (
        (
            "i64_div_s",
            "signed 64-bit division a / b (0 if b == 0)",
            lambda a, b: 0 if _i64(b) == 0 else _i64(_trunc_div(_i64(a), _i64(b))),
            [
                [100, 7],
                [-100, 7],
                [10**12, 10**6],
                [42, 0],
                [-99, -9],
                [1, 2],
                [0, 5],
                [999999, 13],
            ],
        ),
        (
            "i64_div_u",
            "unsigned 64-bit division a / b (0 if b == 0)",
            lambda a, b: 0 if _u64(b) == 0 else _i64(_u64(a) // _u64(b)),
            [[100, 7], [-2, 2], [10**12, 10**5], [42, 0], [255, 16], [1024, 32], [0, 7], [-1, 1]],
        ),
        (
            "i64_rem_s",
            "signed 64-bit remainder a % b (0 if b == 0)",
            lambda a, b: 0 if _i64(b) == 0 else _i64(_trunc_rem(_i64(a), _i64(b))),
            [
                [100, 7],
                [-100, 7],
                [100, -7],
                [-100, -7],
                [42, 0],
                [10**12 + 19, 1000],
                [17, 17],
                [0, 9],
            ],
        ),
        (
            "i64_rem_u",
            "unsigned 64-bit remainder a % b (0 if b == 0)",
            lambda a, b: 0 if _u64(b) == 0 else _i64(_u64(a) % _u64(b)),
            [[100, 7], [-1, 10], [10**12 + 23, 1000], [42, 0], [255, 16], [17, 5], [0, 7], [-2, 3]],
        ),
    ):
        specs.append(
            TaskSpec(
                "v38_i64_arith_loops",
                ["i64", "i64"],
                [],
                [
                    "local_get_1",
                    "i64_const_0",
                    "i64_eq",
                    "if_i64",
                    "i64_const_0",
                    "else",
                    "local_get_0",
                    "local_get_1",
                    op,
                    "end",
                    "return",
                ],
                [
                    f"Compute {desc}.",
                    f"Return safe {op}(a, b) with 0 when b is zero.",
                    f"For i64 inputs (a, b), evaluate {op} guarded against division by zero.",
                ],
                py_fn,
                cases_64,
                result_type="i64",
            )
        )
    for op, desc, py_fn in (
        ("i64_shl", "left-shift i64 a by b bits", lambda a, b: _i64(_u64(a) << (_u64(b) & 63))),
        (
            "i64_shr_s",
            "arithmetic right-shift i64 a by b bits",
            lambda a, b: _i64(_i64(a) >> (_u64(b) & 63)),
        ),
        (
            "i64_shr_u",
            "logical right-shift i64 a by b bits",
            lambda a, b: _i64(_u64(a) >> (_u64(b) & 63)),
        ),
    ):
        specs.append(
            TaskSpec(
                "v38_i64_arith_loops",
                ["i64", "i64"],
                [],
                ["local_get_0", "local_get_1", op, "return"],
                [
                    f"Compute {desc}.",
                    f"Return {op}(a, b) for 64-bit integer inputs.",
                    f"Apply 64-bit shift operator {op} to a and b.",
                ],
                py_fn,
                [[1, 0], [1, 4], [1, 40], [-16, 2], [-16, 1], [1024, 5], [0x123456789, 8], [0, 7]],
                result_type="i64",
            )
        )
    # Signed 64-bit max using `i64_gt_s`
    specs.append(
        TaskSpec(
            "v38_i64_arith_loops",
            ["i64", "i64"],
            [],
            [
                "local_get_0",
                "local_get_1",
                "local_get_0",
                "local_get_1",
                "i64_gt_s",
                "select",
                "return",
            ],
            [
                "Return the maximum of two signed 64-bit integers a and b.",
                "Compute max(a, b) in i64 arithmetic using i64_gt_s.",
                "Choose the larger of signed 64-bit values a and b.",
            ],
            lambda a, b: _i64(max(_i64(a), _i64(b))),
            [
                [0, 0],
                [5, 10],
                [10, 5],
                [-5, -10],
                [-1, 1],
                [10**12, 10**11],
                [-(10**12), 0],
                [42, 42],
            ],
            result_type="i64",
        )
    )
    # High 32 bits of unsigned 32x32->64 multiply (`i64_extend_i32_u` + `i64_shr_u`)
    specs.append(
        TaskSpec(
            "v38_i64_arith_loops",
            ["i32", "i32"],
            [],
            [
                "local_get_0",
                "i64_extend_i32_u",
                "local_get_1",
                "i64_extend_i32_u",
                "i64_mul",
                "i32_const_32",
                "i64_extend_i32_u",
                "i64_shr_u",
                "i32_wrap_i64",
                "return",
            ],
            [
                "Compute the upper 32 bits of the unsigned 32x32-bit product of a and b.",
                "Return mulhi_u32(a, b) = ((u64(a) * u64(b)) >> 32) as i32.",
                "Zero-extend a and b to u64, multiply, and shift right by 32.",
            ],
            lambda a, b: _i32((_u32(a) * _u32(b)) >> 32),
            [
                [0, 0],
                [10, 20],
                [100000, 100000],
                [65536, 65536],
                [-1, 2],
                [-1, -1],
                [0x10000000, 16],
                [1234567, 890123],
            ],
        )
    )
    # 64-bit loop counting decimal digits via `i64_ne` & `i64_div_u`
    specs.append(
        TaskSpec(
            "v38_i64_arith_loops",
            ["i64"],
            ["i32"],
            [
                "zero_l1",
                *_while_loop(
                    ["local_get_0", "i64_const_0", "i64_ne"],
                    [
                        "i32_const_1",
                        "acc_add_l1",
                        "local_get_0",
                        "i32_const_10",
                        "i64_extend_i32_u",
                        "i64_div_u",
                        "local_set_0",
                    ],
                ),
                "local_get_1",
                "return",
            ],
            [
                "Count the base-10 digits of unsigned 64-bit integer a (0 if a == 0).",
                "Iteratively divide u64 a by 10 while a != 0 and return iteration count.",
                "Using an i64_ne loop and i64_div_u, count decimal digits in a.",
            ],
            lambda n: 0 if _u64(n) == 0 else len(str(_u64(n))),
            [[0], [1], [9], [42], [1000], [123456789], [10**12], [10**15 + 7]],
        )
    )

    # 43. f32 math & comparisons (`f32_sqrt`, `f32_eq`, `f32_le`, `f32_ge`)
    specs.append(
        TaskSpec(
            "v38_f32_math_cmp",
            ["f32"],
            [],
            [
                "local_get_0",
                "f32_const_0",
                "f32_lt",
                "if_f32",
                "f32_const_0",
                "else",
                "local_get_0",
                "f32_sqrt",
                "end",
                "return",
            ],
            [
                "Compute square root sqrt(a) for f32 input a (0.0 if a < 0).",
                "Return safe f32_sqrt(a), clamping negative inputs to 0.",
                "Evaluate float32 sqrt of non-negative a.",
            ],
            lambda x: 0.0 if _f32(x) < 0.0 else _f32(math.sqrt(_f32(x))),
            [[0.0], [1.0], [4.0], [9.0], [16.0], [2.25], [-4.0], [100.0]],
            result_type="f32",
        )
    )
    specs.append(
        TaskSpec(
            "v38_f32_math_cmp",
            ["f32", "f32"],
            [],
            [
                "local_get_0",
                "local_get_0",
                "f32_mul",
                "local_get_1",
                "local_get_1",
                "f32_mul",
                "f32_add",
                "f32_sqrt",
                "return",
            ],
            [
                "Compute Euclidean hypotenuse sqrt(a*a + b*b) in f32.",
                "Return the 2D vector length hypot(a, b) as float32.",
                "Calculate sqrt(a^2 + b^2) for f32 inputs a and b.",
            ],
            lambda x, y: _f32(math.sqrt(_f32(_f32(_f32(x) * _f32(x)) + _f32(_f32(y) * _f32(y))))),
            [
                [0.0, 0.0],
                [3.0, 4.0],
                [5.0, 12.0],
                [8.0, 15.0],
                [1.0, 1.0],
                [-3.0, 4.0],
                [6.0, 8.0],
                [2.0, 0.0],
            ],
            result_type="f32",
        )
    )
    for op, sym, py_fn in (
        ("f32_eq", "==", lambda x, y: 1 if _f32(x) == _f32(y) else 0),
        ("f32_le", "<=", lambda x, y: 1 if _f32(x) <= _f32(y) else 0),
        ("f32_ge", ">=", lambda x, y: 1 if _f32(x) >= _f32(y) else 0),
    ):
        specs.append(
            TaskSpec(
                "v38_f32_math_cmp",
                ["f32", "f32"],
                [],
                ["local_get_0", "local_get_1", op, "return"],
                [
                    f"Return 1 if float32 a {sym} b, else 0.",
                    f"Evaluate f32 comparison {op}(a, b) as an i32 boolean.",
                    f"Check whether f32 values satisfy a {sym} b.",
                ],
                py_fn,
                [
                    [0.0, 0.0],
                    [1.5, 1.5],
                    [1.5, 2.5],
                    [2.5, 1.5],
                    [-1.0, 1.0],
                    [-2.0, -2.0],
                    [-3.0, -1.0],
                    [4.25, 4.0],
                ],
                result_type="i32",
            )
        )
    # Clamp f32 to [0, 1] using `f32_le` and `f32_ge`
    specs.append(
        TaskSpec(
            "v38_f32_math_cmp",
            ["f32"],
            [],
            [
                "f32_const_0",
                "local_get_0",
                "local_get_0",
                "f32_const_0",
                "f32_le",
                "select",
                "local_set_0",
                "f32_const_1",
                "local_get_0",
                "local_get_0",
                "f32_const_1",
                "f32_ge",
                "select",
                "return",
            ],
            [
                "Clamp float32 input a into the unit interval [0.0, 1.0].",
                "Return min(1.0, max(0.0, a)) using f32_le and f32_ge.",
                "Saturate f32 value a to [0, 1].",
            ],
            lambda x: _f32(0.0 if _f32(x) <= 0.0 else (1.0 if _f32(x) >= 1.0 else _f32(x))),
            [[-2.5], [-0.1], [0.0], [0.25], [0.5], [0.99], [1.0], [3.5]],
            result_type="f32",
        )
    )

    # 44. Deep 8-local slots (`local_get_6`, `local_set_6`, `local_get_7`, `local_set_7`)
    # 2 params (a=0, b=1) + 6 locals (2..7) = 8 total local slots!
    def _ref_4acc(n: int, stride: int) -> int:
        n = max(0, _i32(n))
        s = _i32(stride)
        sum_i = 0
        sum_sq = 0
        alt = 0
        xor_acc = 0
        for i in range(1, n + 1):
            sum_i = _i32(sum_i + i)
            sum_sq = _i32(sum_sq + i * i)
            alt = _i32(alt + (i if i % 2 == 0 else -i))
            xor_acc = _i32(xor_acc ^ (i + s))
        return _i32(sum_i + sum_sq + alt + xor_acc)

    specs.append(
        TaskSpec(
            "v38_deep_locals_8",
            ["i32", "i32"],
            ["i32", "i32", "i32", "i32", "i32", "i32"],
            [
                "i32_const_0",
                "local_set_2",  # sum_i
                "i32_const_0",
                "local_set_3",  # sum_sq
                "i32_const_0",
                "local_set_4",  # alt
                "i32_const_0",
                "local_set_5",  # xor_acc
                "i32_const_1",
                "local_set_6",  # loop index i
                *_while_loop(
                    ["local_get_6", "local_get_0", "i32_le_s"],
                    [
                        "local_get_6",
                        "local_get_1",
                        "i32_add",
                        "local_set_7",  # tmp = i + b
                        "local_get_2",
                        "local_get_6",
                        "i32_add",
                        "local_set_2",
                        "local_get_3",
                        "local_get_6",
                        "local_get_6",
                        "i32_mul",
                        "i32_add",
                        "local_set_3",
                        "local_get_6",
                        "i32_const_1",
                        "i32_and",
                        "if_void",
                        "local_get_4",
                        "local_get_6",
                        "i32_sub",
                        "local_set_4",
                        "else",
                        "local_get_4",
                        "local_get_6",
                        "i32_add",
                        "local_set_4",
                        "end",
                        "local_get_5",
                        "local_get_7",
                        "i32_xor",
                        "local_set_5",
                        "local_get_6",
                        "i32_const_1",
                        "i32_add",
                        "local_set_6",
                    ],
                ),
                "local_get_2",
                "local_get_3",
                "i32_add",
                "local_get_4",
                "i32_add",
                "local_get_5",
                "i32_add",
                "return",
            ],
            [
                "Over i = 1..=a, accumulate sum(i), sum(i^2), alternating sum, and xor(i + b), then return their sum.",
                "Run a 4-accumulator loop over 1..=a using 8 local slots combining linear, square, alternating, and XOR(i+b) totals.",
                "Iteratively compute sum_i + sum_sq + alt_sum + xor_acc(i+b) for 1 <= i <= a.",
            ],
            _ref_4acc,
            [[0, 3], [1, 0], [3, 2], [5, 1], [7, 4], [10, 5], [12, 7], [6, 9]],
        )
    )
    # 4-state Fibonacci-like recurrence using locals 2..7
    for c_mix in (1, 2, 3):

        def _ref_rec4(n: int, k: int, cm: int = c_mix) -> int:
            n = max(0, _i32(n))
            s0, s1, s2, s3 = 0, 1, _i32(k), 1
            for _ in range(n):
                nxt = _i32(s0 + s1 + s2 + s3 * cm)
                s0, s1, s2, s3 = s1, s2, s3, nxt
            return s3

        specs.append(
            TaskSpec(
                "v38_deep_locals_8",
                ["i32", "i32"],
                ["i32", "i32", "i32", "i32", "i32", "i32"],
                [
                    "i32_const_0",
                    "local_set_2",  # s0
                    "i32_const_1",
                    "local_set_3",  # s1
                    "local_get_1",
                    "local_set_4",  # s2 = b
                    "i32_const_1",
                    "local_set_5",  # s3
                    "i32_const_0",
                    "local_set_6",  # step
                    *_while_loop(
                        ["local_get_6", "local_get_0", "i32_lt_s"],
                        [
                            "local_get_2",
                            "local_get_3",
                            "i32_add",
                            "local_get_4",
                            "i32_add",
                            "local_get_5",
                            *_ce(c_mix),
                            "i32_mul",
                            "i32_add",
                            "local_set_7",  # nxt
                            "local_get_3",
                            "local_set_2",
                            "local_get_4",
                            "local_set_3",
                            "local_get_5",
                            "local_set_4",
                            "local_get_7",
                            "local_set_5",
                            "local_get_6",
                            "i32_const_1",
                            "i32_add",
                            "local_set_6",
                        ],
                    ),
                    "local_get_5",
                    "return",
                ],
                [
                    f"Iterate 4-state recurrence s = (0, 1, b, 1) with nxt = s0 + s1 + s2 + {c_mix}*s3 for a steps and return s3.",
                    f"Run a 4-window recurrence loop a times starting from (0, 1, b, 1) with weight {c_mix} on s3.",
                    f"Compute step a of linear order-4 recurrence seeded by (0, 1, b, 1) and multiplier {c_mix}.",
                ],
                _ref_rec4,
                [[0, 2], [1, 1], [2, 3], [4, 0], [5, 2], [7, 1], [8, 4], [10, 2]],
            )
        )

    # 45. Parameterized variants for previously 1-spec classic families + linear-memory slice loops
    # 45a. Coprime & shifted GCD
    specs.append(
        TaskSpec(
            "v38_gcd",
            ["i32", "i32"],
            ["i32", "i32", "i32"],
            [
                "local_get_0",
                "local_set_2",
                "local_get_1",
                "local_set_3",
                *_while_loop(
                    ["local_get_3", "i32_const_0", "i32_ne"],
                    [
                        "local_get_2",
                        "local_get_3",
                        "i32_rem_u",
                        "local_set_4",
                        "local_get_3",
                        "local_set_2",
                        "local_get_4",
                        "local_set_3",
                    ],
                ),
                "local_get_2",
                "i32_const_1",
                "i32_eq",
                "return",
            ],
            [
                "Return 1 if non-negative integers a and b are coprime (gcd(a, b) == 1), else 0.",
                "Test whether gcd(a, b) == 1 using the Euclidean loop.",
                "Check if a and b share no common divisor greater than 1.",
                "Evaluate coprime(a, b) via iterative remainder loop.",
            ],
            lambda a, b: 1 if _ref_gcd(a, b) == 1 else 0,
            [[8, 9], [12, 18], [14, 15], [21, 14], [17, 13], [1, 5], [0, 1], [6, 9]],
        )
    )
    # 45b. Falling factorial product a * (a - 1) * ... * (a - k + 1)
    for k_ff in (2, 3, 4):

        def _ref_ff(a: int, k: int = k_ff) -> int:
            p = 1
            for j in range(k):
                p = _i32(p * (_i32(a) - j))
            return p

        specs.append(
            TaskSpec(
                "v38_factorial",
                ["i32"],
                ["i32", "i32"],
                [
                    "i32_const_1",
                    "local_set_1",
                    *_for_range(
                        2,
                        ["i32_const_0"],
                        [*_ce(k_ff)],
                        [
                            "local_get_1",
                            "local_get_0",
                            "local_get_2",
                            "i32_sub",
                            "i32_mul",
                            "local_set_1",
                        ],
                        inclusive=False,
                    ),
                    "local_get_1",
                    "return",
                ],
                [
                    f"Compute the falling factorial a * (a-1) * ... * (a-{k_ff - 1}) using a loop.",
                    f"Return the product of {k_ff} consecutive descending integers starting at a.",
                    f"Iteratively evaluate P(a, {k_ff}) in i32 arithmetic.",
                ],
                _ref_ff,
                [[0], [1], [3], [4], [5], [6], [7], [10]],
            )
        )
    # 45c. Proper divisors sum (d in 1..a-1 with a % d == 0)
    specs.append(
        TaskSpec(
            "v38_divisors_sum",
            ["i32"],
            ["i32", "i32"],
            [
                "zero_l1",
                *_for_range(
                    2,
                    ["i32_const_1"],
                    ["local_get_0"],
                    [
                        "local_get_0",
                        "local_get_2",
                        "i32_rem_u",
                        "i32_eqz",
                        "if_void",
                        "local_get_2",
                        "acc_add_l1",
                        "end",
                    ],
                    inclusive=False,
                ),
                "local_get_1",
                "return",
            ],
            [
                "Compute the sum of all proper positive divisors of a (strictly less than a).",
                "Return aliquot sum s(a) = sum_{1 <= d < a, d | a} d.",
                "Iteratively sum divisors of a excluding a itself.",
            ],
            lambda n: sum(d for d in range(1, max(1, _i32(n))) if _i32(n) % d == 0),
            [[1], [2], [6], [10], [12], [16], [28], [17]],
        )
    )
    # 45d. Base-b digit counts (b in 2, 8, 16)
    for b_dc in (2, 8, 16):

        def _ref_dcb(n: int, b: int = b_dc) -> int:
            n = abs(_i32(n))
            if n == 0:
                return 1
            c = 0
            while n > 0:
                c += 1
                n //= b
            return c

        specs.append(
            TaskSpec(
                "v38_digit_count",
                ["i32"],
                ["i32"],
                [
                    "local_get_0",
                    "i32_eqz",
                    "if_i32",
                    "i32_const_1",
                    "else",
                    "local_get_0",
                    "i32_const_0",
                    "i32_lt_s",
                    "if_void",
                    "i32_const_0",
                    "local_get_0",
                    "i32_sub",
                    "local_set_0",
                    "end",
                    "zero_l1",
                    *_while_loop(
                        ["local_get_0", "i32_const_0", "i32_gt_s"],
                        [
                            "i32_const_1",
                            "acc_add_l1",
                            "local_get_0",
                            *_ce(b_dc),
                            "i32_div_s",
                            "local_set_0",
                        ],
                    ),
                    "local_get_1",
                    "end",
                    "return",
                ],
                [
                    f"Count the number of base-{b_dc} digits in integer a (1 for a == 0).",
                    f"Iteratively divide |a| by {b_dc} to find its length in base {b_dc}.",
                    f"Return base_{b_dc}_digit_count(a) using a loop.",
                ],
                _ref_dcb,
                [[0], [1], [7], [8], [15], [64], [255], [4096]],
            )
        )

    # 45e. Max decimal digit of non-negative integer a
    def _ref_max_d(n: int) -> int:
        n = max(0, _i32(n))
        m = 0
        while n > 0:
            d = n % 10
            if d > m:
                m = d
            n //= 10
        return m

    specs.append(
        TaskSpec(
            "v38_digit_sum_10",
            ["i32"],
            ["i32", "i32"],
            [
                "zero_l1",
                *_while_loop(
                    ["local_get_0", "i32_const_0", "i32_gt_s"],
                    [
                        "local_get_0",
                        "i32_const_10",
                        "i32_rem_u",
                        "local_set_2",
                        "local_get_2",
                        "local_get_1",
                        "i32_gt_s",
                        "if_void",
                        "local_get_2",
                        "local_set_1",
                        "end",
                        "local_get_0",
                        "i32_const_10",
                        "i32_div_s",
                        "local_set_0",
                    ],
                ),
                "local_get_1",
                "return",
            ],
            [
                "Return the largest decimal digit in non-negative integer a.",
                "Iteratively scan base-10 digits of a and return the maximum digit.",
                "Find max_digit(a) using % 10 and / 10 in a loop.",
            ],
            _ref_max_d,
            [[0], [5], [19], [42], [307], [812], [9041], [12345]],
        )
    )
    # 45f. Halving/division step count by base b in (3, 4, 10)
    for b_hs in (3, 4, 10):

        def _ref_hsb(n: int, b: int = b_hs) -> int:
            n = max(0, _i32(n))
            c = 0
            while n >= b:
                n //= b
                c += 1
            return c

        specs.append(
            TaskSpec(
                "v38_halving_steps",
                ["i32"],
                ["i32"],
                [
                    "zero_l1",
                    *_while_loop(
                        ["local_get_0", *_ce(b_hs), "i32_ge_s"],
                        [
                            "local_get_0",
                            *_ce(b_hs),
                            "i32_div_s",
                            "local_set_0",
                            "i32_const_1",
                            "acc_add_l1",
                        ],
                    ),
                    "local_get_1",
                    "return",
                ],
                [
                    f"Count how many times a can be integer-divided by {b_hs} while a >= {b_hs}.",
                    f"Compute floor(log_{b_hs}(a)) via repeated division loop (0 if a < {b_hs}).",
                    f"Return the base-{b_hs} reduction step count of non-negative integer a.",
                ],
                _ref_hsb,
                [[0], [1], [3], [9], [16], [27], [100], [1000]],
            )
        )
    # 45g. Fixed-base iterative power b^a for b in (2, 3, 5)
    for b_pw in (2, 3, 5):
        specs.append(
            TaskSpec(
                "v38_pow_iter",
                ["i32"],
                ["i32", "i32"],
                [
                    "i32_const_1",
                    "local_set_1",
                    *_for_range(
                        2,
                        ["i32_const_0"],
                        ["local_get_0"],
                        ["local_get_1", *_ce(b_pw), "i32_mul", "local_set_1"],
                        inclusive=False,
                    ),
                    "local_get_1",
                    "return",
                ],
                [
                    f"Compute {b_pw}^a iteratively using a loop (1 if a <= 0).",
                    f"Return {b_pw} raised to the non-negative power a in i32 arithmetic.",
                    f"Multiply accumulator by {b_pw} exactly a times.",
                ],
                lambda n, b=b_pw: _i32(b ** max(0, _i32(n))),
                [[0], [1], [2], [3], [4], [5], [6], [8]],
            )
        )
    # 45h. Pentagonal & hexagonal numbers
    specs.append(
        TaskSpec(
            "v38_triangular",
            ["i32"],
            [],
            [
                "local_get_0",
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "local_get_0",
                "i32_const_3",
                "i32_mul",
                "i32_const_1",
                "i32_sub",
                "i32_mul",
                "i32_const_2",
                "i32_div_s",
                "end",
                "return",
            ],
            [
                "Compute the a-th pentagonal number a * (3*a - 1) / 2 (0 if a <= 0).",
                "Return pentagonal(a) using exact signed integer division.",
                "Evaluate the a-th pentagonal figurate number.",
            ],
            lambda n: 0 if _i32(n) <= 0 else _i32(_trunc_div(_i32(_i32(n) * (3 * _i32(n) - 1)), 2)),
            [[0], [1], [2], [3], [4], [5], [7], [10]],
        )
    )
    specs.append(
        TaskSpec(
            "v38_triangular",
            ["i32"],
            [],
            [
                "local_get_0",
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "local_get_0",
                "local_get_0",
                "i32_const_2",
                "i32_mul",
                "i32_const_1",
                "i32_sub",
                "i32_mul",
                "end",
                "return",
            ],
            [
                "Compute the a-th hexagonal number a * (2*a - 1) (0 if a <= 0).",
                "Return hexagonal(a) for integer a.",
                "Evaluate the a-th hexagonal figurate number.",
            ],
            lambda n: 0 if _i32(n) <= 0 else _i32(_i32(n) * (2 * _i32(n) - 1)),
            [[0], [1], [2], [3], [4], [5], [7], [10]],
        )
    )
    # 45i. Linear-memory i32 & u8 slice loop families (`v38_slice_i32_loops`, `has_memory=True`)
    import struct as _struct

    def _pack_i32s(vals: list[int]) -> str:
        return b"".join(_struct.pack("<i", _i32(v)) for v in vals).hex()

    def _pack_u8s(vals: list[int]) -> str:
        return bytes(v & 0xFF for v in vals).hex()

    i32_arrays = [
        [3, 9, -2, 7],
        [1, 2, 3, 4, 5],
        [-5, -1, -8, -3],
        [10, 0, 20, 0, 5],
        [42],
        [6, 3, 8, 1, 9, 2],
        [0, 0, 0, 0],
        [7, -7, 4, -4, 12],
    ]

    def _mk_i32_cases(fn_arr: Callable[[list[int]], int]) -> list[dict[str, Any]]:
        out = []
        for arr in i32_arrays:
            out.append(
                {
                    "args": [
                        {"type": "i32", "value": 0},
                        {"type": "i32", "value": len(arr)},
                    ],
                    "memory_hex": _pack_i32s(arr),
                    "expect": {"type": "i32", "value": _i32(fn_arr(arr))},
                }
            )
        return out

    # Slice sum, xor, count even, count positive, weighted index sum, sum(arr[i] + k)
    specs.append(
        TaskSpec(
            "v38_slice_i32_loops",
            ["i32", "i32"],
            ["i32", "i32"],
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "acc_add_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
            [
                "Compute the sum of all elements in an i32 slice (ptr, len).",
                "Iteratively accumulate arr[0..len] as i32 from linear memory.",
                "Sum the len signed 32-bit integers stored starting at ptr.",
                "Return the total of an i32 array given pointer a and length b.",
            ],
            lambda _a, _b: 0,
            [],
            has_memory=True,
            memory_pages=1,
            mem_cases=_mk_i32_cases(lambda arr: sum(arr)),
        )
    )
    specs.append(
        TaskSpec(
            "v38_slice_i32_loops",
            ["i32", "i32"],
            ["i32", "i32"],
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "acc_xor_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
            [
                "Compute the bitwise XOR reduction of an i32 slice (ptr, len).",
                "Iteratively XOR all len 32-bit integers starting at pointer ptr.",
                "Return arr[0] ^ arr[1] ^ ... ^ arr[len - 1] for an i32 slice.",
                "Find the XOR checksum of the i32 array at (ptr, len).",
            ],
            lambda _a, _b: 0,
            [],
            has_memory=True,
            memory_pages=1,
            mem_cases=_mk_i32_cases(lambda arr: eval("^".join(str(x) for x in arr)) if arr else 0),
        )
    )
    specs.append(
        TaskSpec(
            "v38_slice_i32_loops",
            ["i32", "i32"],
            ["i32", "i32"],
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "i32_const_0",
                "i32_gt_s",
                "if_void",
                "i32_const_1",
                "acc_add_l2",
                "end",
                "for_end",
                "local_get_2",
                "return",
            ],
            [
                "Count how many strictly positive elements (> 0) are in an i32 slice (ptr, len).",
                "Iteratively count entries with arr[i] > 0 in the i32 slice at (ptr, len).",
                "Return the number of positive 32-bit integers in memory slice (ptr, len).",
            ],
            lambda _a, _b: 0,
            [],
            has_memory=True,
            memory_pages=1,
            mem_cases=_mk_i32_cases(lambda arr: sum(1 for x in arr if x > 0)),
        )
    )
    specs.append(
        TaskSpec(
            "v38_slice_i32_loops",
            ["i32", "i32"],
            ["i32", "i32"],
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "i32_const_1",
                "i32_and",
                "i32_eqz",
                "if_void",
                "i32_const_1",
                "acc_add_l2",
                "end",
                "for_end",
                "local_get_2",
                "return",
            ],
            [
                "Count how many even integers are in an i32 slice (ptr, len).",
                "Return the count of elements divisible by 2 in memory slice (ptr, len).",
                "Iteratively count entries with (arr[i] & 1) == 0.",
            ],
            lambda _a, _b: 0,
            [],
            has_memory=True,
            memory_pages=1,
            mem_cases=_mk_i32_cases(lambda arr: sum(1 for x in arr if x % 2 == 0)),
        )
    )
    specs.append(
        TaskSpec(
            "v38_slice_i32_loops",
            ["i32", "i32"],
            ["i32", "i32"],
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "local_get_3",
                "i32_mul",
                "acc_add_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
            [
                "Compute the index-weighted sum sum_{i=0..len-1} arr[i] * i over an i32 slice (ptr, len).",
                "Iteratively accumulate element times its index across i32 slice (ptr, len).",
                "Return the dot product of i32 slice (ptr, len) with [0, 1, ..., len-1].",
            ],
            lambda _a, _b: 0,
            [],
            has_memory=True,
            memory_pages=1,
            mem_cases=_mk_i32_cases(lambda arr: sum(x * i for i, x in enumerate(arr))),
        )
    )
    # In-place u8 slice XOR mask returning length
    u8_samples = [
        ([1, 2, 3, 4], 0xFF),
        ([0xAA, 0x55, 0x0F], 0xF0),
        ([10, 20, 30, 40, 50], 0x03),
        ([0, 255], 0x0F),
    ]
    specs.append(
        TaskSpec(
            "v38_slice_i32_loops",
            ["i32", "i32", "i32"],
            ["i32"],
            [
                "i32_const_0",
                "local_set_3",
                *_while_loop(
                    ["local_get_3", "local_get_1", "i32_lt_s"],
                    [
                        "local_get_0",
                        "local_get_3",
                        "i32_add",
                        "local_get_0",
                        "local_get_3",
                        "i32_add",
                        "i32_load8_u_0",
                        "local_get_2",
                        "i32_xor",
                        "i32_store8_0",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                    ],
                ),
                "local_get_1",
                "return",
            ],
            [
                "XOR every byte of u8 slice (ptr, len) in place with mask c and return len.",
                "Mutate mem_u8[ptr + i] ^= mask for 0 <= i < len and return len.",
                "Apply in-place bytewise XOR with parameter c to slice (a, b).",
            ],
            lambda _a, _b, _c: 0,
            [],
            has_memory=True,
            memory_pages=1,
            mem_cases=[
                {
                    "args": [
                        {"type": "i32", "value": 0},
                        {"type": "i32", "value": len(bs)},
                        {"type": "i32", "value": msk},
                    ],
                    "memory_hex": _pack_u8s(bs),
                    "expect_memory_hex": _pack_u8s([(b ^ msk) & 0xFF for b in bs]),
                    "read_memory_len": len(bs),
                    "expect": {"type": "i32", "value": len(bs)},
                }
                for bs, msk in u8_samples
            ],
        )
    )
    # In-place i32 slice negate-if-negative (abs in-place) returning sum of absolute values
    specs.append(
        TaskSpec(
            "v38_slice_i32_loops",
            ["i32", "i32"],
            ["i32", "i32", "i32"],
            [
                "zero_l2",
                "i32_const_0",
                "local_get_1",
                "for_lt_l3",
                "local_get_0",
                "local_get_3",
                "load_i32_idx",
                "local_set_4",
                "local_get_4",
                "i32_const_0",
                "i32_lt_s",
                "if_void",
                "i32_const_0",
                "local_get_4",
                "i32_sub",
                "local_set_4",
                "local_get_0",
                "local_get_3",
                "i32_const_2",
                "i32_shl",
                "i32_add",
                "local_get_4",
                "i32_store_0",
                "end",
                "local_get_4",
                "acc_add_l2",
                "for_end",
                "local_get_2",
                "return",
            ],
            [
                "Replace negative elements in i32 slice (ptr, len) with their absolute values in place and return the sum.",
                "Mutate arr[i] = abs(arr[i]) for each element in (ptr, len) and return the total.",
                "Perform in-place abs on i32 array (ptr, len) and return the L1 norm.",
            ],
            lambda _a, _b: 0,
            [],
            has_memory=True,
            memory_pages=1,
            mem_cases=[
                {
                    "args": [
                        {"type": "i32", "value": 0},
                        {"type": "i32", "value": len(arr)},
                    ],
                    "memory_hex": _pack_i32s(arr),
                    "expect_memory_hex": _pack_i32s([abs(x) for x in arr]),
                    "read_memory_len": len(arr) * 4,
                    "expect": {"type": "i32", "value": _i32(sum(abs(x) for x in arr))},
                }
                for arr in i32_arrays[:6]
            ],
        )
    )
    # Count i32 elements == target c in slice (ptr, len)
    eq_cases = [
        ([1, 2, 1, 3, 1], 1),
        ([5, 5, 5], 5),
        ([1, 2, 3, 4], 9),
        ([0, -1, 0, 2], 0),
    ]
    specs.append(
        TaskSpec(
            "v38_slice_i32_loops",
            ["i32", "i32", "i32"],
            ["i32", "i32"],
            [
                "i32_const_0",
                "local_set_3",
                "i32_const_0",
                "local_set_4",
                *_while_loop(
                    ["local_get_4", "local_get_1", "i32_lt_s"],
                    [
                        "local_get_0",
                        "local_get_4",
                        "load_i32_idx",
                        "local_get_2",
                        "i32_eq",
                        "if_void",
                        "local_get_3",
                        "i32_const_1",
                        "i32_add",
                        "local_set_3",
                        "end",
                        "local_get_4",
                        "i32_const_1",
                        "i32_add",
                        "local_set_4",
                    ],
                ),
                "local_get_3",
                "return",
            ],
            [
                "Count occurrences of value c in i32 slice (ptr, len).",
                "Iteratively scan (ptr, len) and count how many elements equal c.",
                "Return count(arr[i] == c) for i32 array at (a, b).",
            ],
            lambda _a, _b, _c: 0,
            [],
            has_memory=True,
            memory_pages=1,
            mem_cases=[
                {
                    "args": [
                        {"type": "i32", "value": 0},
                        {"type": "i32", "value": len(arr)},
                        {"type": "i32", "value": tgt},
                    ],
                    "memory_hex": _pack_i32s(arr),
                    "expect": {"type": "i32", "value": sum(1 for x in arr if x == tgt)},
                }
                for arr, tgt in eq_cases
            ],
        )
    )

    return specs


def _scalar_json(ty: str, val: Any) -> dict[str, Any]:
    if ty == "i32":
        return {"type": "i32", "value": _i32(int(val))}
    if ty == "i64":
        return {"type": "i64", "value": _i64(int(val))}
    return {"type": "f32", "value": _f32(float(val))}


def _verify_spec_wasmtime(
    mc: ManifoldClient, spec: TaskSpec
) -> tuple[bool, list[int], list[dict[str, Any]], str]:
    for t in spec.tokens:
        if t not in CANON_160_SET:
            return False, [], [], f"non_canon_token:{t}"
    try:
        mod = mc.decode_compact_tokens(
            spec.tokens,
            mode="typed_wasm",
            param_types=spec.param_types,
            result_type=spec.result_type,
            num_locals=len(spec.locs),
            allow_memory=spec.has_memory,
            max_body_tokens=128,
            max_control_depth=6,
        )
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
                "fuel": 300_000,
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
            if got_obj.get("value") is None or _i32(int(got_obj["value"])) != int(
                want_obj["value"]
            ):
                return False, [], [], f"mem_mismatch got={got_obj} want={want_obj}"
            if exp_mem is not None and not res.get("matched_expect", False):
                return False, [], [], f"mem_hex_mismatch got={res.get('memory_hex')} want={exp_mem}"
            cases.append(mc_case)
        ids = [TYPED_NAME_TO_ID[t] for t in spec.tokens]
        return True, ids, cases, "ok"
    for raw_args in spec.cases_args:
        want_raw = spec.ref_fn(*raw_args)
        want_obj = _scalar_json(spec.result_type, want_raw)
        t_args = [_scalar_json(pt, v) for pt, v in zip(spec.param_types, raw_args, strict=True)]
        try:
            res = mc.run(ir=mod, typed_args=t_args, fuel=300_000)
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
    ids = [TYPED_NAME_TO_ID[t] for t in spec.tokens]
    return True, ids, cases, "ok"


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(38)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load ExecutableBench-296 for strict zero-leak exclusion
    bundle = json.loads(EVAL_296_PATH.read_text(encoding="utf-8"))
    forb_prompts: set[str] = set()
    forb_tok_seqs: set[tuple[str, ...]] = set()
    for tasks in bundle["suites"].values():
        for t in tasks:
            if t.get("prompt"):
                forb_prompts.add(_norm_prompt(str(t["prompt"])))
            if t.get("ref_tokens"):
                forb_tok_seqs.add(tuple(str(x) for x in t["ref_tokens"]))

    # 2. Generate & Wasmtime-verify all 24 loop/recurrence families
    specs = _gen_all_families(rng)
    print(f"Generated {len(specs)} unique Macro-IR v4 specs", flush=True)
    verified_rows: list[dict[str, Any]] = []
    rl_candidates: list[dict[str, Any]] = []
    token_counts: Counter[str] = Counter()
    fail_by_fam: Counter[str] = Counter()
    fail_reasons: dict[str, str] = {}
    leaked_skipped = 0
    ok_by_fam: Counter[str] = Counter()

    m_bin = ROOT / "target" / "release" / "manifold"
    with ManifoldClient(binary=m_bin) as mc:
        for sp in specs:
            if tuple(sp.tokens) in forb_tok_seqs:
                leaked_skipped += 1
                continue
            ok, ids, cases, reason = _verify_spec_wasmtime(mc, sp)
            if not ok:
                fail_by_fam[sp.family] += 1
                fail_reasons.setdefault(sp.family, reason)
                continue
            ok_by_fam[sp.family] += 1
            for t in sp.tokens:
                token_counts[t] += 1
            sig_id = _sig_id_for_row(sp.param_types, sp.result_type, sp.locs, sp.has_memory)
            # Emit each distinct natural-English phrasing template (filter any prompt collision)
            kept_prompts = [p for p in sp.prompts if _norm_prompt(p) not in forb_prompts]
            leaked_skipped += len(sp.prompts) - len(kept_prompts)
            for p_idx, prompt in enumerate(kept_prompts):
                row = {
                    "category": "v38_slice_loop" if sp.has_memory else "v38_loop_recurrence",
                    "family": sp.family,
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
                    "source": "v38_ir160_synth_verified",
                    "raw_len": len(sp.tokens),
                    "macro_len": len(sp.tokens),
                }
                verified_rows.append(row)
                if p_idx < 3:
                    rl_candidates.append(row)

    missing_v4 = [t for t in NEW_V4_TOKENS if token_counts[t] == 0]
    print(
        f"Verified {len(ok_by_fam)} families, {len(verified_rows)} rows "
        f"(failed_specs={sum(fail_by_fam.values())}, leaked_skipped={leaked_skipped}, "
        f"new_v4_covered={len(NEW_V4_TOKENS) - len(missing_v4)}/{len(NEW_V4_TOKENS)})",
        flush=True,
    )
    if fail_by_fam:
        print("  FAILURES:", dict(fail_by_fam), "reasons:", fail_reasons, flush=True)
    if missing_v4:
        print("  MISSING V4 TOKENS:", missing_v4, flush=True)

    if not verified_rows:
        raise RuntimeError("ZERO verified v38 rows — refusing to upload!")
    if sum(fail_by_fam.values()) > 0:
        raise RuntimeError(f"Non-zero failed_specs={sum(fail_by_fam.values())}: {fail_reasons}")
    if missing_v4:
        raise RuntimeError(f"Missing Macro-IR v4 token coverage: {missing_v4}")
    # Stratified per-family split: guarantee EVERY family has >= 80% in train AND >= 1 row in val!
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in verified_rows:
        by_fam.setdefault(r["family"], []).append(r)
    v38_val_new: list[dict[str, Any]] = []
    v38_train_new: list[dict[str, Any]] = []
    train_fam_counts: Counter[str] = Counter()
    val_fam_counts: Counter[str] = Counter()
    for fam in sorted(by_fam):
        frows = by_fam[fam]
        rng.shuffle(frows)
        n_val = max(1, min(6, len(frows) // 5)) if len(frows) >= 2 else 0
        for idx, r in enumerate(frows):
            if idx < n_val:
                v38_val_new.append(r)
                val_fam_counts[fam] += 1
            else:
                v38_train_new.append({k: v for k, v in r.items() if k != "cases"})
                train_fam_counts[fam] += 1
    missing_train_fams = [f for f in ok_by_fam if train_fam_counts[f] == 0]
    missing_val_fams = [f for f in ok_by_fam if val_fam_counts[f] == 0]
    if missing_train_fams or missing_val_fams:
        raise RuntimeError(
            f"Stratified split invariant broken: missing_train={missing_train_fams}, missing_val={missing_val_fams}"
        )

    # 3. Merge with deduplicated v17_sft_train.jsonl (+ 1x boost on non-trivial slice/multiphase families)
    v17_raw = [
        json.loads(line)
        for line in V17_TRAIN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen_hashes: set[str] = set()
    v17_dedup: list[dict[str, Any]] = []
    for r in v17_raw:
        r_ids = r.get("ids") or []
        if not r_ids:
            continue
        h = hashlib.sha256(
            (str(r["prompt"]).strip() + "|" + json.dumps(r_ids)).encode("utf-8")
        ).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            v17_dedup.append(r)

    boost_fams = frozenset(
        (
            "slice_scans_u8_i32_i64",
            "byte_word_mutate_read",
            "slice_mem_loops",
            "slice_minmax_search_earlyexit",
            "byte_slice_read_mutate_rich",
            "i32_i64_slice_scan_and_search",
            "nested_multiphase_rich",
            "multi_phase_and_2d_long",
            "comp_dag_rich",
        )
    )
    boost_rows = [
        dict(r, source=str(r.get("source") or "v17") + "+slice_boost")
        for r in v17_dedup
        if r.get("family") in boost_fams
    ]

    base_merged = list(v17_dedup)
    for r in v38_train_new:
        h = hashlib.sha256(
            (str(r["prompt"]).strip() + "|" + json.dumps(r["ids"])).encode("utf-8")
        ).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            base_merged.append(r)

    # Spare-local 4-local scratchpad augmentation (task-agnostic!) on 50% of non-memory loop rows with 1 <= len(locals) < 4
    loop_tok_ids = {
        TYPED_NAME_TO_ID[n]
        for n in ("loop_void", "for_lt_l1", "for_lt_l2", "for_lt_l3", "for_lt_l4", "for_le_l3")
    }
    spare_aug: list[dict[str, Any]] = []
    for r in base_merged:
        if r.get("has_memory") or r.get("memory_pages") is not None:
            continue
        locs = list(r.get("locals") or [])
        if not (1 <= len(locs) < 4):
            continue
        if not any(int(x) in loop_tok_ids for x in (r.get("ids") or [])):
            continue
        if rng.random() < 0.50:
            rc = dict(r)
            rc["locals"] = ["i32", "i32", "i32", "i32"]
            rc["source"] = str(r.get("source") or "v17") + "+spare4loc"
            spare_aug.append(rc)

    full_train = base_merged + boost_rows + spare_aug
    rng.shuffle(full_train)

    # Validation set: v17_sft_val + stratified v38 validation rows
    v17_val = [
        json.loads(line)
        for line in V17_VAL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    full_val = v17_val + v38_val_new

    # RL pool: up to 1,200 verified tasks sampled round-robin across ALL families
    rl_by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in rl_candidates:
        rl_by_fam.setdefault(r["family"], []).append(r)
    for frows in rl_by_fam.values():
        rng.shuffle(frows)
    rl_pool: list[dict[str, Any]] = []
    round_i = 0
    fams_sorted = sorted(rl_by_fam)
    while len(rl_pool) < 1200:
        added = False
        for fam in fams_sorted:
            frows = rl_by_fam[fam]
            if round_i < len(frows):
                rl_pool.append(frows[round_i])
                added = True
                if len(rl_pool) >= 1200:
                    break
        if not added:
            break
        round_i += 1

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    _write_jsonl(OUT_DIR / "v38_sft_train.jsonl", full_train)
    _write_jsonl(OUT_DIR / "v38_sft_val.jsonl", full_val)
    _write_jsonl(OUT_DIR / "v38_rl_pool.jsonl", rl_pool)

    summary = {
        "version": "v39_ir160_stratified",
        "vocab_size": 160,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "v17_raw_rows": len(v17_raw),
        "v17_dedup_rows": len(v17_dedup),
        "v17_slice_multiphase_boost_rows": len(boost_rows),
        "v38_specs_generated": len(specs),
        "v38_families_verified": len(ok_by_fam),
        "v38_families_in_train": len(train_fam_counts),
        "v38_families_in_val": len(val_fam_counts),
        "v38_families_failed": dict(fail_by_fam),
        "v38_fail_reasons": fail_reasons,
        "v38_leaked_skipped_vs_296": leaked_skipped,
        "v38_new_train_rows": len(v38_train_new),
        "v38_new_val_rows": len(v38_val_new),
        "new_v4_tokens_covered": len(NEW_V4_TOKENS) - len(missing_v4),
        "new_v4_token_counts": {t: token_counts[t] for t in NEW_V4_TOKENS},
        "spare_4loc_augmented_rows": len(spare_aug),
        "total_train_rows": len(full_train),
        "total_val_rows": len(full_val),
        "rl_pool_rows": len(rl_pool),
        "counts_by_family": dict(sorted(ok_by_fam.items())),
        "isolation_note": "ZERO reads of sealed_600_cohort_1 or sealed_600_cohort_2; zero-leak filtered vs ExecutableBench-296.",
    }
    (OUT_DIR / "v38_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)

    # Upload all 4 files to private swolf616/vectorcompiler-data-v13/v38/
    py_hf = "/opt/homebrew/Cellar/hf/2.8.0/libexec/bin/python"
    subprocess.run(
        [
            py_hf,
            "-c",
            (
                "from huggingface_hub import HfApi; api = HfApi(); "
                "api.upload_folder(folder_path='/tmp/vc-v38-build', path_in_repo='v38', "
                "repo_id='swolf616/vectorcompiler-data-v13', repo_type='dataset', "
                "commit_message='feat(v38): Macro-IR v4 160-token Wasmtime-verified corpus covering all 33 new MVP opcodes')"
            ),
        ],
        check=True,
    )
    print("Uploaded v38/ to swolf616/vectorcompiler-data-v13!", flush=True)


if __name__ == "__main__":
    main()
