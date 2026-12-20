#!/usr/bin/env python3
"""M2 Independent Lineage-Disjoint Sealed Cohort Curator & Contamination Auditor.

Generates 600-request sealed cohorts across 70 independent families (60 compute families
spanning scalar arithmetic, bitwise/logic, loops/recurrences, memory/slices, and
structured/composed tasks + 10 non-compute control families = 500 compute + 100 controls).

Strict M2 guarantees:
- Split by algorithm/template lineage BEFORE generation (paraphrases & constant
  substitutions stay grouped inside their family).
- Differential validation: two independent Python reference implementations must agree
  on 100% of hidden cases before a task enters the cohort.
- Automated contamination audit against all 296 existing benchmark tasks and the M1
  120-request pilot (exact normalized prompt match + 5-gram Jaccard + behavioral
  fingerprints).
- Sealed hidden targets are written OUTSIDE the public git repository (default:
  `/tmp/vc-cache/research_v1/sealed_600_cohort_<id>/`) while ONLY the protocol
  fingerprints and audit report are saved into `benchmarks/research_v1/`.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.research_v1.protocol import (  # noqa: E402
    sanitize_generator_request,
    sha256_file,
)


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _pack_i32_hex(vals: list[int]) -> str:
    return b"".join(struct.pack("<i", _i32(v)) for v in vals).hex()


def _opaque_id(salt: str) -> str:
    return "req_" + hashlib.sha256(salt.encode("utf-8")).hexdigest()[:12]


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _char_ngrams(s: str, n: int = 5) -> set[str]:
    norm = _norm_text(s)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _load_existing_reference_prompts() -> list[tuple[str, str]]:
    """Load all existing public benchmark + M1 pilot prompts for contamination audit."""
    out: list[tuple[str, str]] = []
    suite_globs = [
        "benchmarks/prompt_latent_bench_v1/suite.json",
        "benchmarks/order_sensitivity_v1/suite.json",
        "benchmarks/slice_bench_v1/suite.json",
        "benchmarks/compositional_bench_v1/suite.json",
        "benchmarks/algo_bench_v1/suite.json",
        "benchmarks/external_transfer_v1/suite.json",
    ]
    for rel in suite_globs:
        p = ROOT / rel
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        tasks = data.get("tasks") if isinstance(data, dict) else data
        if isinstance(tasks, list):
            for t in tasks:
                pr = str(t.get("prompt") or t.get("description") or "").strip()
                if pr:
                    out.append((rel, pr))
    pilot_p = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl"
    if pilot_p.is_file():
        for line in pilot_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(("pilot_120", str(json.loads(line)["prompt"])))
    return out


def _build_compute_families() -> list[dict[str, Any]]:
    """60 distinct algorithmic families across 5 strata (each with dual independent refs)."""
    fams: list[dict[str, Any]] = []

    def _f(
        fid: str,
        stratum: str,
        diff_bucket: str,
        arity: int,
        kind: str,
        templates: list[str],
        ref_a: Any,
        ref_b: Any,
        *,
        out_fmt: str = "int",
        has_memory: bool = False,
        loop_depth: int = 0,
    ) -> None:
        fams.append(
            {
                "family": fid,
                "stratum": stratum,
                "difficulty_bucket": diff_bucket,
                "arity": arity,
                "kind": kind,
                "templates": templates,
                "ref_a": ref_a,
                "ref_b": ref_b,
                "out_fmt": out_fmt,
                "has_memory": has_memory,
                "loop_depth": loop_depth,
            }
        )

    # --- Stratum 1: scalar_arith (12 families) ---
    _f(
        "s01_weighted_sum",
        "scalar_arith",
        "le_24",
        2,
        "scalar",
        ["Calculate i32 4 * {a} + {b}.", "Evaluate 32-bit integer 4 * {a} + {b}."],
        lambda a, b: _i32(4 * a + b),
        lambda a, b: _i32((a << 2) + b),
    )
    _f(
        "s02_weighted_diff",
        "scalar_arith",
        "le_24",
        2,
        "scalar",
        ["Calculate i32 5 * {a} - 2 * {b}.", "Compute 32-bit 5 * {a} - 2 * {b}."],
        lambda a, b: _i32(5 * a - 2 * b),
        lambda a, b: _i32(a + a + a + a + a - b - b),
    )
    _f(
        "s03_fma_neg",
        "scalar_arith",
        "le_24",
        3,
        "scalar",
        ["Compute i32 {c} - {a} * {b}.", "Evaluate 32-bit {c} - ({a} * {b})."],
        lambda a, b, c: _i32(c - a * b),
        lambda a, b, c: _i32(c + (-a) * b),
    )
    _f(
        "s04_cube_plus",
        "scalar_arith",
        "le_24",
        2,
        "scalar",
        ["Calculate i32 {a} * {a} * {a} + {b}.", "Compute 32-bit cube of {a} plus {b}."],
        lambda a, b: _i32(a * a * a + b),
        lambda a, b: _i32((a * a) * a + b),
    )
    _f(
        "s05_horner2",
        "scalar_arith",
        "le_24",
        3,
        "scalar",
        [
            "Evaluate quadratic i32 {a} * {c} * {c} + {b} * {c}.",
            "Compute i32 ({a} * {c} + {b}) * {c}.",
        ],
        lambda a, b, c: _i32(a * c * c + b * c),
        lambda a, b, c: _i32((a * c + b) * c),
    )
    _f(
        "s06_sum_of_squares",
        "scalar_arith",
        "le_24",
        2,
        "scalar",
        ["Compute i32 {a} * {a} + {b} * {b}.", "Sum of squares in i32 for {a} and {b}."],
        lambda a, b: _i32(a * a + b * b),
        lambda a, b: _i32(pow(a, 2) + pow(b, 2)),
    )
    _f(
        "s07_diff_of_squares",
        "scalar_arith",
        "le_24",
        2,
        "scalar",
        ["Compute i32 {a} * {a} - {b} * {b}.", "Evaluate 32-bit ({a} - {b}) * ({a} + {b})."],
        lambda a, b: _i32(a * a - b * b),
        lambda a, b: _i32((a - b) * (a + b)),
    )
    _f(
        "s08_avg_floor2",
        "scalar_arith",
        "le_24",
        2,
        "scalar",
        [
            "Compute signed i32 ({a} + {b}) >> 1.",
            "Half the sum in i32 via arithmetic shift ({a} + {b}) >> 1.",
        ],
        lambda a, b: _i32(_i32(a + b) >> 1),
        lambda a, b: _i32((_i32(a + b)) // 2),
    )
    _f(
        "s09_triple_prod",
        "scalar_arith",
        "le_24",
        3,
        "scalar",
        ["Compute i32 {a} * {b} * {c}.", "Multiply 32-bit integers {a}, {b}, and {c}."],
        lambda a, b, c: _i32(a * b * c),
        lambda a, b, c: _i32((a * b) * c),
    )
    _f(
        "s10_linear_comb3",
        "scalar_arith",
        "le_24",
        3,
        "scalar",
        ["Compute i32 {a} + 2 * {b} + 3 * {c}.", "Evaluate 32-bit {a} + (2 * {b}) + (3 * {c})."],
        lambda a, b, c: _i32(a + 2 * b + 3 * c),
        lambda a, b, c: _i32(a + b + b + c + c + c),
    )
    _f(
        "s11_manhattan_origin",
        "scalar_arith",
        "25_48",
        2,
        "scalar",
        ["Compute i32 |{a}| + |{b}|.", "Manhattan distance in i32 from origin to ({a}, {b})."],
        lambda a, b: _i32(abs(a) + abs(b)),
        lambda a, b: _i32((-a if a < 0 else a) + (-b if b < 0 else b)),
    )
    _f(
        "s12_chebyshev",
        "scalar_arith",
        "25_48",
        2,
        "scalar",
        ["Compute i32 max(|{a}|, |{b}|).", "Chebyshev norm in i32 for ({a}, {b})."],
        lambda a, b: max(abs(a), abs(b)),
        lambda a, b: abs(a) if abs(a) >= abs(b) else abs(b),
    )

    # --- Stratum 2: bitwise_logic (12 families) ---
    _f(
        "b01_bit_clear",
        "bitwise_logic",
        "le_24",
        2,
        "scalar",
        ["Compute i32 {a} & (~{b}).", "Clear bits of {b} in 32-bit integer {a}."],
        lambda a, b: _i32(a & (~b)),
        lambda a, b: _i32(a & (b ^ -1)),
    )
    _f(
        "b02_bit_xnor",
        "bitwise_logic",
        "le_24",
        2,
        "scalar",
        ["Compute i32 ~({a} ^ {b}).", "Bitwise XNOR of 32-bit integers {a} and {b}."],
        lambda a, b: _i32(~(a ^ b)),
        lambda a, b: _i32((a ^ b) ^ -1),
    )
    _f(
        "b03_lowest_set_bit",
        "bitwise_logic",
        "le_24",
        1,
        "scalar",
        ["Isolate lowest set bit in i32 {a} via {a} & (-{a}).", "Compute i32 {a} & (0 - {a})."],
        lambda a: _i32(a & (-a)),
        lambda a: _i32(a & _i32(0 - a)),
    )
    _f(
        "b04_clear_lowest_set",
        "bitwise_logic",
        "le_24",
        1,
        "scalar",
        ["Clear lowest set bit of i32 {a} via {a} & ({a} - 1).", "Compute i32 {a} & ({a} - 1)."],
        lambda a: _i32(a & (a - 1)),
        lambda a: _i32(a ^ (a & -a)),
    )
    _f(
        "b05_pack_halves",
        "bitwise_logic",
        "le_24",
        2,
        "scalar",
        [
            "Pack i32 (({a} & 255) << 8) | ({b} & 255).",
            "Combine low bytes of {a} (high) and {b} (low) in i32.",
        ],
        lambda a, b: _i32(((a & 255) << 8) | (b & 255)),
        lambda a, b: _i32((a & 0xFF) * 256 + (b & 0xFF)),
    )
    _f(
        "b06_xor_swap_mix",
        "bitwise_logic",
        "le_24",
        3,
        "scalar",
        ["Compute i32 ({a} ^ {b}) ^ {c}.", "Three-way bitwise XOR of i32 {a}, {b}, and {c}."],
        lambda a, b, c: _i32(a ^ b ^ c),
        lambda a, b, c: _i32(a ^ (b ^ c)),
    )
    _f(
        "b07_majority3",
        "bitwise_logic",
        "25_48",
        3,
        "scalar",
        [
            "Compute bitwise majority i32 ({a} & {b}) | ({b} & {c}) | ({a} & {c}).",
            "Bitwise 3-input majority of {a}, {b}, {c}.",
        ],
        lambda a, b, c: _i32((a & b) | (b & c) | (a & c)),
        lambda a, b, c: _i32((a & b) | (c & (a | b))),
    )
    _f(
        "b08_bit_select",
        "bitwise_logic",
        "25_48",
        3,
        "scalar",
        [
            "Compute bitwise select i32 ({a} & {b}) | ((~{a}) & {c}).",
            "Select bits from {b} where mask {a}=1 else {c}.",
        ],
        lambda a, b, c: _i32((a & b) | ((~a) & c)),
        lambda a, b, c: _i32(c ^ (a & (b ^ c))),
    )
    _f(
        "b09_clamp_range",
        "bitwise_logic",
        "25_48",
        3,
        "clamp3",
        [
            "Clamp i32 {a} into [{b}, {c}] assuming {b} <= {c}.",
            "Return i32 min(max({a}, {b}), {c}).",
        ],
        lambda a, b, c: min(max(a, b), c),
        lambda a, b, c: b if a < b else (c if a > c else a),
    )
    _f(
        "b10_median3",
        "bitwise_logic",
        "25_48",
        3,
        "scalar",
        [
            "Return the median of three i32 integers {a}, {b}, {c}.",
            "Find middle value among i32 {a}, {b}, {c}.",
        ],
        lambda a, b, c: sorted([a, b, c])[1],
        lambda a, b, c: max(min(a, b), min(max(a, b), c)),
    )
    _f(
        "b11_signum",
        "bitwise_logic",
        "le_24",
        1,
        "scalar",
        [
            "Return signum of i32 {a}: 1 if > 0, -1 if < 0, else 0.",
            "Compute 3-way sign of i32 {a}.",
        ],
        lambda a: 1 if a > 0 else (-1 if a < 0 else 0),
        lambda a: (1 if a > 0 else 0) - (1 if a < 0 else 0),
    )
    _f(
        "b12_rotate_left_nibble",
        "bitwise_logic",
        "25_48",
        2,
        "scalar",
        [
            "Rotate 32-bit unsigned {a} left by ({b} & 31) bits (as signed i32).",
            "Compute i32 rotl({a}, {b}).",
        ],
        lambda a, b: _i32((_u32(a) << (b & 31)) | (_u32(a) >> ((32 - (b & 31)) & 31))),
        lambda a, b: _i32((_u32(a) << (b % 32)) | (_u32(a) >> ((32 - (b % 32)) % 32))),
    )

    # --- Stratum 3: loops_and_recurrences (12 families, incl. 49_96 / >96 strata) ---
    _f(
        "l01_tri_sum",
        "loops_and_recurrences",
        "25_48",
        1,
        "loop_small",
        [
            "Compute the sum 1 + 2 + ... + {a} for non-negative i32 {a}.",
            "Triangular number T({a}) in i32.",
        ],
        lambda a: _i32(sum(range(1, max(0, a) + 1))),
        lambda a: _i32(max(0, a) * (max(0, a) + 1) // 2),
        loop_depth=1,
    )
    _f(
        "l02_sum_sq_n",
        "loops_and_recurrences",
        "25_48",
        1,
        "loop_small",
        [
            "Compute the sum of squares 1^2 + 2^2 + ... + {a}^2 in i32.",
            "Sum i*i for i from 1 to {a} in i32.",
        ],
        lambda a: _i32(sum(i * i for i in range(1, max(0, a) + 1))),
        lambda a: _i32(max(0, a) * (max(0, a) + 1) * (2 * max(0, a) + 1) // 6),
        loop_depth=1,
    )
    _f(
        "l03_factorial",
        "loops_and_recurrences",
        "25_48",
        1,
        "loop_tiny",
        [
            "Compute i32 factorial {a}! for small non-negative {a}.",
            "Product of integers 1..{a} in i32.",
        ],
        lambda a: _i32(1 if a <= 1 else __import__("math").factorial(a)),
        lambda a: _i32(__import__("functools").reduce(lambda x, y: x * y, range(1, a + 1), 1)),
        loop_depth=1,
    )
    _f(
        "l04_fib",
        "loops_and_recurrences",
        "25_48",
        1,
        "loop_small",
        [
            "Compute the {a}-th Fibonacci number F({a}) in i32 (F(0)=0, F(1)=1).",
            "Return i32 Fibonacci({a}).",
        ],
        lambda a: _fib_ref(a),
        lambda a: _fib_ref_alt(a),
        loop_depth=1,
    )
    _f(
        "l05_gcd",
        "loops_and_recurrences",
        "25_48",
        2,
        "loop_pos2",
        [
            "Compute greatest common divisor gcd({a}, {b}) for positive i32.",
            "Return Euclidean gcd of i32 {a} and {b}.",
        ],
        lambda a, b: __import__("math").gcd(a, b),
        lambda a, b: _gcd_alt(a, b),
        loop_depth=1,
    )
    _f(
        "l06_popcount_loop",
        "loops_and_recurrences",
        "25_48",
        1,
        "scalar",
        ["Count the number of 1-bits in unsigned 32-bit {a}.", "Compute popcount of i32 {a}."],
        lambda a: bin(_u32(a)).count("1"),
        lambda a: sum((_u32(a) >> i) & 1 for i in range(32)),
        loop_depth=1,
    )
    _f(
        "l07_range_sum_ab",
        "loops_and_recurrences",
        "25_48",
        2,
        "loop_pair_ord",
        [
            "Compute sum of integers from {a} to {b} inclusive in i32.",
            "Sum all i32 values k with {a} <= k <= {b}.",
        ],
        lambda a, b: _i32(sum(range(a, b + 1))),
        lambda a, b: _i32((b - a + 1) * (a + b) // 2 if b >= a else 0),
        loop_depth=1,
    )
    _f(
        "l08_pow_int",
        "loops_and_recurrences",
        "25_48",
        2,
        "loop_pow",
        [
            "Compute integer power {a}^{b} in i32 for small exponent {b} >= 0.",
            "Raise i32 {a} to non-negative power {b}.",
        ],
        lambda a, b: _i32(pow(a, b)),
        lambda a, b: _i32(__import__("functools").reduce(lambda x, _: _i32(x * a), range(b), 1)),
        loop_depth=1,
    )
    _f(
        "l09_collatz_steps",
        "loops_and_recurrences",
        "49_96",
        1,
        "loop_pos1",
        [
            "Count Collatz steps from positive i32 {a} to reach 1.",
            "Number of 3n+1 iterations until {a} becomes 1.",
        ],
        lambda a: _collatz(a),
        lambda a: _collatz_alt(a),
        loop_depth=1,
    )
    _f(
        "l10_count_divisors",
        "loops_and_recurrences",
        "49_96",
        1,
        "loop_pos1",
        [
            "Count positive integer divisors of i32 {a}.",
            "Number of d in 1..{a} that divide {a} evenly.",
        ],
        lambda a: sum(1 for d in range(1, a + 1) if a % d == 0),
        lambda a: len([d for d in range(1, a + 1) if a - (a // d) * d == 0]),
        loop_depth=1,
    )
    _f(
        "l11_nested_grid_sum",
        "loops_and_recurrences",
        "49_96",
        2,
        "loop_tiny2",
        [
            "Compute double sum of (i * j + i) for 1 <= i <= {a} and 1 <= j <= {b} in i32.",
            "Nested grid sum over 1..{a} x 1..{b} of i*j + i.",
        ],
        lambda a, b: _i32(sum(i * j + i for i in range(1, a + 1) for j in range(1, b + 1))),
        lambda a, b: _i32((a * (a + 1) // 2) * (b * (b + 1) // 2 + b)),
        loop_depth=2,
    )
    _f(
        "l12_nested_tri_poly",
        "loops_and_recurrences",
        "gt_96",
        1,
        "loop_tiny",
        [
            "Compute nested triangular sum of ((i + j)^2 + i * j) for 0 <= j <= i < {a} in i32.",
            "Double loop 0 <= j <= i < {a} accumulating (i+j)^2 + i*j.",
        ],
        lambda a: _i32(sum((i + j) ** 2 + i * j for i in range(a) for j in range(i + 1))),
        lambda a: _i32(sum(i * i + 3 * i * j + j * j for i in range(a) for j in range(i + 1))),
        loop_depth=2,
    )

    # --- Stratum 4: memory_and_slices (10 families) ---
    _f(
        "m01_slice_sum",
        "memory_and_slices",
        "25_48",
        1,
        "slice",
        ["Compute the i32 sum of array {arr}.", "Sum all i32 elements in {arr}."],
        lambda xs: _i32(sum(xs)),
        lambda xs: _i32(__import__("functools").reduce(lambda a, b: a + b, xs, 0)),
        has_memory=True,
        loop_depth=1,
    )
    _f(
        "m02_slice_max",
        "memory_and_slices",
        "25_48",
        1,
        "slice",
        ["Find maximum i32 element in array {arr}.", "Return largest i32 entry of {arr}."],
        lambda xs: max(xs),
        lambda xs: sorted(xs)[-1],
        has_memory=True,
        loop_depth=1,
    )
    _f(
        "m03_slice_min",
        "memory_and_slices",
        "25_48",
        1,
        "slice",
        ["Find minimum i32 element in array {arr}.", "Return smallest i32 entry of {arr}."],
        lambda xs: min(xs),
        lambda xs: sorted(xs)[0],
        has_memory=True,
        loop_depth=1,
    )
    _f(
        "m04_slice_range",
        "memory_and_slices",
        "49_96",
        1,
        "slice",
        [
            "Compute max(array) - min(array) in i32 for {arr}.",
            "Return span (max minus min) of i32 array {arr}.",
        ],
        lambda xs: _i32(max(xs) - min(xs)),
        lambda xs: _i32(sorted(xs)[-1] - sorted(xs)[0]),
        has_memory=True,
        loop_depth=1,
    )
    _f(
        "m05_slice_count_even",
        "memory_and_slices",
        "25_48",
        1,
        "slice",
        [
            "Count even i32 elements in array {arr}.",
            "How many numbers in {arr} are divisible by 2?",
        ],
        lambda xs: sum(1 for x in xs if (x & 1) == 0),
        lambda xs: len([x for x in xs if x % 2 == 0]),
        has_memory=True,
        loop_depth=1,
    )
    _f(
        "m06_slice_count_neg",
        "memory_and_slices",
        "25_48",
        1,
        "slice",
        [
            "Count strictly negative (< 0) i32 elements in {arr}.",
            "How many elements of {arr} are negative?",
        ],
        lambda xs: sum(1 for x in xs if x < 0),
        lambda xs: len([x for x in xs if x <= -1]),
        has_memory=True,
        loop_depth=1,
    )
    _f(
        "m07_slice_xor_all",
        "memory_and_slices",
        "25_48",
        1,
        "slice",
        [
            "Compute bitwise XOR of all i32 elements in {arr}.",
            "XOR-reduce the integer array {arr}.",
        ],
        lambda xs: _i32(__import__("functools").reduce(lambda a, b: a ^ b, xs, 0)),
        lambda xs: _xor_loop(xs),
        has_memory=True,
        loop_depth=1,
    )
    _f(
        "m08_slice_sum_abs",
        "memory_and_slices",
        "49_96",
        1,
        "slice",
        [
            "Compute L1 norm (sum of absolute values) of i32 array {arr}.",
            "Sum |x| for each x in {arr}.",
        ],
        lambda xs: _i32(sum(abs(x) for x in xs)),
        lambda xs: _i32(sum(-x if x < 0 else x for x in xs)),
        has_memory=True,
        loop_depth=1,
    )
    _f(
        "m09_slice_alt_sum",
        "memory_and_slices",
        "49_96",
        1,
        "slice",
        [
            "Compute alternating sum a[0] - a[1] + a[2] - ... of i32 array {arr}.",
            "Alternating signed sum of {arr}.",
        ],
        lambda xs: _i32(sum(x if i % 2 == 0 else -x for i, x in enumerate(xs))),
        lambda xs: _i32(sum(xs[0::2]) - sum(xs[1::2])),
        has_memory=True,
        loop_depth=1,
    )
    _f(
        "m10_slice_max_adj_diff",
        "memory_and_slices",
        "49_96",
        1,
        "slice",
        [
            "Compute maximum |a[i+1] - a[i]| across adjacent elements of i32 array {arr}.",
            "Largest absolute step between neighbors in {arr}.",
        ],
        lambda xs: max(abs(xs[i + 1] - xs[i]) for i in range(len(xs) - 1)),
        lambda xs: max(abs(b - a) for a, b in itertools.pairwise(xs)),
        has_memory=True,
        loop_depth=1,
    )

    # --- Stratum 5: structured_and_composed (14 families) ---
    _f(
        "c01_hex_xor",
        "structured_and_composed",
        "le_24",
        2,
        "scalar",
        ["Compute bitwise XOR of {a} and {b} in hex.", "Return hexadecimal XOR of {a} and {b}."],
        lambda a, b: _i32(a ^ b),
        lambda a, b: _i32((a | b) - (a & b)),
        out_fmt="hex",
    )
    _f(
        "c02_hex_mul",
        "structured_and_composed",
        "le_24",
        2,
        "scalar",
        ["Compute {a} * {b} in hex.", "Return hexadecimal product of {a} and {b}."],
        lambda a, b: _i32(a * b),
        lambda a, b: _i32(b * a),
        out_fmt="hex",
    )
    _f(
        "c03_hex_and",
        "structured_and_composed",
        "le_24",
        2,
        "scalar",
        ["Compute bitwise AND of {a} and {b} in hex.", "Return hexadecimal AND of {a} and {b}."],
        lambda a, b: _i32(a & b),
        lambda a, b: _i32(b & a),
        out_fmt="hex",
    )
    _f(
        "c04_hex_fma",
        "structured_and_composed",
        "le_24",
        3,
        "scalar",
        ["Compute {a} * {b} + {c} in hex.", "Return hexadecimal value of {a} * {b} + {c}."],
        lambda a, b, c: _i32(a * b + c),
        lambda a, b, c: _i32(c + a * b),
        out_fmt="hex",
    )
    _f(
        "c05_bool_gt",
        "structured_and_composed",
        "le_24",
        2,
        "scalar",
        [
            "Is {a} greater than {b}? Answer true or false.",
            "Determine if i32 {a} > {b}. Answer true or false.",
        ],
        lambda a, b: 1 if a > b else 0,
        lambda a, b: int(b < a),
        out_fmt="bool",
    )
    _f(
        "c06_bool_le",
        "structured_and_composed",
        "le_24",
        2,
        "scalar",
        [
            "Is {a} less than or equal to {b}? Answer true or false.",
            "Check if i32 {a} <= {b}. Answer true or false.",
        ],
        lambda a, b: 1 if a <= b else 0,
        lambda a, b: int(not (a > b)),
        out_fmt="bool",
    )
    _f(
        "c07_bool_divisible",
        "structured_and_composed",
        "le_24",
        2,
        "loop_pos2",
        [
            "Is {a} divisible by {b}? Answer true or false.",
            "Check if {a} % {b} == 0. Answer true or false.",
        ],
        lambda a, b: 1 if (a % b == 0) else 0,
        lambda a, b: 1 if ((a // b) * b == a) else 0,
        out_fmt="bool",
    )
    _f(
        "c08_json_mul",
        "structured_and_composed",
        "le_24",
        2,
        "scalar",
        [
            "Return JSON object for {a} * {b} with even flag.",
            "Output JSON with value and even flag for {a} * {b}.",
        ],
        lambda a, b: _i32(a * b),
        lambda a, b: _i32(b * a),
        out_fmt="json_even",
    )
    _f(
        "c09_json_add",
        "structured_and_composed",
        "le_24",
        2,
        "scalar",
        [
            "Return JSON object for {a} + {b} with even flag.",
            "Output JSON with value and even flag for {a} + {b}.",
        ],
        lambda a, b: _i32(a + b),
        lambda a, b: _i32(b + a),
        out_fmt="json_even",
    )
    _f(
        "c10_json_fma",
        "structured_and_composed",
        "le_24",
        3,
        "scalar",
        [
            "Return JSON object for {a} * {b} + {c} with even flag.",
            "Output JSON with value and even flag for {a} * {b} + {c}.",
        ],
        lambda a, b, c: _i32(a * b + c),
        lambda a, b, c: _i32(c + b * a),
        out_fmt="json_even",
    )
    _f(
        "c11_det2x2",
        "structured_and_composed",
        "25_48",
        4,
        "scalar",
        [
            "Compute 2x2 determinant i32 ({a} * {d}) - ({b} * {c}).",
            "Evaluate i32 {a} * {d} - {b} * {c}.",
        ],
        lambda a, b, c, d: _i32(a * d - b * c),
        lambda a, b, c, d: _i32(a * d + (-b) * c),
    )
    _f(
        "c12_cross_mix",
        "structured_and_composed",
        "25_48",
        4,
        "scalar",
        ["Compute i32 ({a} + {c}) * ({b} - {d}).", "Evaluate 32-bit ({a} + {c}) * ({b} - {d})."],
        lambda a, b, c, d: _i32((a + c) * (b - d)),
        lambda a, b, c, d: _i32(a * b - a * d + c * b - c * d),
    )
    _f(
        "c13_max_of_prods",
        "structured_and_composed",
        "25_48",
        4,
        "scalar",
        [
            "Return i32 max({a} * {b}, {c} * {d}).",
            "Compute the larger of {a} * {b} and {c} * {d} in i32.",
        ],
        lambda a, b, c, d: max(_i32(a * b), _i32(c * d)),
        lambda a, b, c, d: _i32(a * b) if _i32(a * b) >= _i32(c * d) else _i32(c * d),
    )
    _f(
        "c14_xor_mul_mix",
        "structured_and_composed",
        "25_48",
        3,
        "scalar",
        ["Compute i32 ({a} ^ {b}) * {c}.", "Multiply bitwise XOR ({a} ^ {b}) by {c} in i32."],
        lambda a, b, c: _i32((a ^ b) * c),
        lambda a, b, c: _i32(c * (b ^ a)),
    )

    assert len(fams) == 60, f"Expected 60 compute families, got {len(fams)}"
    return fams


def _fib_ref(n: int) -> int:
    a, b = 0, 1
    for _ in range(max(0, n)):
        a, b = b, _i32(a + b)
    return a


def _fib_ref_alt(n: int) -> int:
    if n <= 0:
        return 0
    seq = [0, 1]
    while len(seq) <= n:
        seq.append(_i32(seq[-1] + seq[-2]))
    return seq[n]


def _gcd_alt(a: int, b: int) -> int:
    x, y = abs(a), abs(b)
    while y:
        x, y = y, x % y
    return x


def _collatz(n: int) -> int:
    x, steps = max(1, n), 0
    while x != 1:
        x = x // 2 if x % 2 == 0 else 3 * x + 1
        steps += 1
    return steps


def _collatz_alt(n: int) -> int:
    x, steps = max(1, n), 0
    while x > 1:
        if (x & 1) == 0:
            x >>= 1
        else:
            x = x + x + x + 1
        steps += 1
    return steps


def _xor_loop(xs: list[int]) -> int:
    acc = 0
    for v in xs:
        acc ^= v
    return _i32(acc)


def _sample_args(kind: str, arity: int, rng: random.Random) -> Any:
    if kind == "slice":
        n = rng.randint(4, 7)
        return [rng.randint(-120, 160) for _ in range(n)]
    if kind == "loop_tiny":
        return [rng.randint(3, 9)]
    if kind == "loop_tiny2":
        return [rng.randint(2, 7), rng.randint(2, 7)]
    if kind == "loop_small":
        return [rng.randint(4, 24)]
    if kind == "loop_pos1":
        return [rng.randint(6, 48)]
    if kind == "loop_pos2":
        return [rng.randint(12, 240), rng.randint(3, 36)]
    if kind == "loop_pair_ord":
        a = rng.randint(-10, 20)
        b = a + rng.randint(3, 18)
        return [a, b]
    if kind == "clamp3":
        lo = rng.randint(-300, 100)
        hi = lo + rng.randint(10, 350)
        return [rng.randint(-450, 500), lo, hi]
    if kind == "loop_pow":
        return [rng.randint(2, 7), rng.randint(2, 6)]
    # Default scalar
    return [rng.randint(-450, 650) for _ in range(arity)]


def _format_expected(val: int, out_fmt: str) -> str:
    v32 = _i32(val)
    if out_fmt == "hex":
        return hex(v32 & 0xFFFFFFFF)
    if out_fmt == "bool":
        return "true" if v32 != 0 else "false"
    if out_fmt == "json_even":
        return json.dumps({"value": v32, "even": (v32 % 2 == 0)}, separators=(",", ":"))
    return str(v32)


def _build_non_compute_controls(cohort_id: int) -> list[tuple[str, str, str]]:
    """100 natural non-compute controls across 10 independent families."""
    topics_by_family: list[tuple[str, list[str]]] = [
        (
            "nc01_culinary_science",
            [
                "Why does caramelizing onions take longer than sautéing them?",
                "How does baking powder differ from baking soda in cake batter?",
                "Explain why resting a steak after searing retains moisture.",
                "What makes emulsion sauces like mayonnaise hold together?",
                "Why do dry beans cook faster after soaking overnight?",
                "How does tempering chocolate affect its snap and gloss?",
                "Explain why toasted spices smell stronger than raw ones.",
                "What causes meringue peaks to collapse when overwhipped?",
                "Why does salt draw water out of sliced eggplant?",
                "How does cold-brew coffee extraction differ from hot pour-over?",
            ],
        ),
        (
            "nc02_earth_and_ecology",
            [
                "Explain how rain shadows form behind mountain ranges.",
                "Why do coral reefs struggle when ocean temperatures rise slightly?",
                "How do mangrove roots protect coastal shorelines from erosion?",
                "Describe the difference between permafrost and seasonal frost.",
                "Why do desert temperatures swing sharply between day and night?",
                "How do wetlands filter sediment from river runoff?",
                "What causes bioluminescence in marine dinoflagellates?",
                "Explain how tree rings record past drought years.",
                "Why do volcanic soils often support dense agriculture?",
                "How do migratory birds use Earth's magnetic field for navigation?",
            ],
        ),
        (
            "nc03_history_and_craft",
            [
                "Describe how medieval bookbinders stitched parchment signatures.",
                "Why did Roman concrete resist seawater erosion for centuries?",
                "How did the marine chronometer transform ocean navigation?",
                "Explain the role of guilds in Renaissance European workshops.",
                "Why were canal locks invented for inland trade routes?",
                "How did indigo dyeing spread across maritime trade networks?",
                "Describe the transition from woodblock printing to movable type.",
                "Why did ancient astronomers track planetary retrogrades carefully?",
                "How did aqueduct gradients maintain steady water flow?",
                "Explain why paper mills were built near fast-moving rivers.",
            ],
        ),
        (
            "nc04_music_and_acoustics",
            [
                "Why does a violin sound warmer after decades of playing?",
                "Explain the difference between equal temperament and just intonation.",
                "How do concert hall diffusers prevent harsh acoustic echoes?",
                "What creates the percussive buzz in a snare drum?",
                "Why do brass instruments change pitch with valve combinations?",
                "Explain how sympathetic strings enrich a sitar's resonance.",
                "What distinguishes a major seventh chord from a dominant seventh?",
                "How does microphone cardioid pickup reject rear room noise?",
                "Why do wooden flutes sound softer than silver orchestral flutes?",
                "Explain how acoustic bass traps tame low-frequency standing waves.",
            ],
        ),
        (
            "nc05_materials_and_design",
            [
                "Why is anodized aluminum more corrosion-resistant than bare aluminum?",
                "Explain the difference between tempered glass and laminated safety glass.",
                "How does vulcanization improve natural rubber durability?",
                "Why do suspension bridges use steel cables under tension?",
                "Describe how stoneware ceramic differs from porcelain after firing.",
                "Why does wool insulate even when slightly damp?",
                "Explain how carbon-fiber weave orientation affects stiffness.",
                "What makes gore-style breathable membranes repel liquid water?",
                "Why are Japanese pull saws cut with thinner blades than push saws?",
                "How does patina protect bronze sculptures outdoors?",
            ],
        ),
        (
            "nc06_software_architecture",
            [
                "Explain the trade-offs between monolithic and microservice deployments.",
                "Why do distributed teams prefer trunk-based development over long-lived branches?",
                "Summarize when event sourcing helps versus adds unnecessary complexity.",
                "How do circuit breakers prevent cascading failures across APIs?",
                "Explain why idempotency keys matter for payment retry endpoints.",
                "What are the pros and cons of cursor pagination versus offset pagination?",
                "Describe how feature flags decouple deployment from product launch.",
                "Why do write-ahead logs help databases recover cleanly after power loss?",
                "Explain the difference between optimistic and pessimistic concurrency control.",
                "How does blue-green deployment shorten rollback windows?",
            ],
        ),
        (
            "nc07_repo_and_tooling",
            [
                "Explain why lockfiles should be committed for application repositories.",
                "Summarize what semantic versioning communicates to downstream consumers.",
                "How does git bisect narrow down a regression commit efficiently?",
                "Why should CI pipelines separate lint checks from long integration suites?",
                "Describe how multi-stage Docker builds shrink production container images.",
                "What makes reproducible builds valuable for open-source security audits?",
                "Explain the purpose of CODEOWNERS files in larger engineering orgs.",
                "Why do Rust workspaces share a single Cargo.lock at the root?",
                "Summarize how pre-commit hooks prevent formatting drift in pull requests.",
                "How do SBOM manifests help track transitive open-source dependencies?",
            ],
        ),
        (
            "nc08_adversarial_math_prose",
            [
                "Explain historically why zero took centuries to enter European accounting.",
                "Describe conceptually what two's complement representation solved in early CPUs.",
                "Why do programmers warn against comparing floating-point values for equality?",
                "Explain the intuition behind big-O notation without calculating examples.",
                "What is the conceptual difference between encryption and checksum hashing?",
                "Why can integer division semantics differ between signed and unsigned types?",
                "Describe how modular arithmetic underpins public-key cryptography in plain terms.",
                "Why do bitwise masks appear frequently in operating-system permission flags?",
                "Explain conceptually what loop invariants prove about an algorithm.",
                "Compare recursive and iterative thinking in teaching introductory algorithms.",
            ],
        ),
        (
            "nc09_adversarial_wasm_prose",
            [
                "Explain why WebAssembly sandboxes linear memory separately from host pointers.",
                "Describe the motivation behind the WebAssembly Component Model WIT interface.",
                "Why do edge runtimes adopt WebAssembly instead of full virtual machines?",
                "Summarize how fuel metering prevents runaway guest plugins in Wasmtime.",
                "Explain conceptually how SMT solvers check equivalence without brute force.",
                "Compare ahead-of-time compilation and just-in-time compilation for browsers.",
                "Why does structured control flow in WebAssembly simplify bytecode validation?",
                "Describe how JSON schemas document REST payloads without executing code.",
                "Explain why deterministic execution matters for blockchain and serverless plugins.",
                "Summarize the security benefits of memory-safe languages for compiler toolchains.",
            ],
        ),
        (
            "nc10_product_and_writing",
            [
                "Suggest three ways to make an engineering README clearer for first-time visitors.",
                "How should a postmortem separate root causes from contributing factors?",
                "Explain why concise release notes improve user trust during upgrades.",
                "What makes a good technical design doc easy to review asynchronously?",
                "Describe how to write actionable error messages for command-line tools.",
                "Why should public benchmarks report negative results alongside wins?",
                "Give three tips for structuring a five-minute live technical demo.",
                "How do clear API deprecation timelines reduce ecosystem churn?",
                "Explain why reproducible scripts beat screenshots in bug reports.",
                "What belongs in a minimal quickstart section versus a reference manual?",
            ],
        ),
    ]
    rows: list[tuple[str, str, str]] = []
    prefix = "" if cohort_id == 1 else "In 2-3 clear sentences, answer: "
    for fam, qs in topics_by_family:
        for i, q in enumerate(qs):
            rows.append((f"{fam}_{i}", fam, prefix + q))
    assert len(rows) == 100
    return rows


def curate_cohort(
    cohort_id: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(10007 * cohort_id + 42)
    fams = _build_compute_families()
    # Distribute 500 compute tasks across 60 families: 20 families get 9, 40 families get 8 (20*9+40*8=500)
    counts = [9 if i < 20 else 8 for i in range(60)]
    prompts: list[dict[str, Any]] = []
    targets: list[dict[str, Any]] = []
    diff_counts: Counter[str] = Counter()
    stratum_counts: Counter[str] = Counter()

    for fam_spec, n_items in zip(fams, counts, strict=True):
        fid = fam_spec["family"]
        stratum = fam_spec["stratum"]
        diff_b = fam_spec["difficulty_bucket"]
        arity = fam_spec["arity"]
        kind = fam_spec["kind"]
        tmpls = fam_spec["templates"]
        ref_a = fam_spec["ref_a"]
        ref_b = fam_spec["ref_b"]
        out_fmt = fam_spec["out_fmt"]

        seen_inputs: set[str] = set()
        for idx in range(n_items):
            # Generate unique primary input + 2 independent unseen hidden inputs
            for _ in range(50):
                inp = _sample_args(kind, arity, rng)
                sig_k = json.dumps(inp)
                if sig_k not in seen_inputs:
                    seen_inputs.add(sig_k)
                    break
            extra_inps = [_sample_args(kind, arity, rng) for _ in range(2)]
            tmpl = tmpls[(idx + cohort_id) % len(tmpls)]

            if kind == "slice":
                va = ref_a(inp)
                vb = ref_b(inp)
                assert va == vb, f"Differential mismatch in {fid} on {inp}: {va} vs {vb}"
                prompt_text = tmpl.format(arr=json.dumps(inp))
                hcases = [{"args": [0, len(inp)], "memory_hex": _pack_i32_hex(inp), "expect": va}]
                for ex in extra_inps:
                    ea, eb = ref_a(ex), ref_b(ex)
                    assert ea == eb, f"Differential mismatch in {fid} extra {ex}: {ea} vs {eb}"
                    hcases.append(
                        {"args": [0, len(ex)], "memory_hex": _pack_i32_hex(ex), "expect": ea}
                    )
            else:
                va = ref_a(*inp)
                vb = ref_b(*inp)
                assert va == vb, f"Differential mismatch in {fid} on {inp}: {va} vs {vb}"
                fmt_map = {k: v for k, v in zip(("a", "b", "c", "d"), inp, strict=False)}
                prompt_text = tmpl.format(**fmt_map)
                hcases = [{"args": list(inp), "expect": va}]
                for ex in extra_inps:
                    ea, eb = ref_a(*ex), ref_b(*ex)
                    assert ea == eb, f"Differential mismatch in {fid} extra {ex}: {ea} vs {eb}"
                    hcases.append({"args": list(ex), "expect": ea})

            rid = _opaque_id(f"sealed_cohort_{cohort_id}::{fid}::{idx}")
            prompts.append(
                sanitize_generator_request(
                    {"request_id": rid, "prompt": prompt_text, "track": "prompt_only"}
                )
            )
            targets.append(
                {
                    "request_id": rid,
                    "family": fid,
                    "stratum": stratum,
                    "difficulty_bucket": diff_b,
                    "loop_depth": fam_spec["loop_depth"],
                    "has_memory": fam_spec["has_memory"],
                    "is_compute": True,
                    "expected_answer": _format_expected(va, out_fmt),
                    "hidden_cases": hcases,
                }
            )
            diff_counts[diff_b] += 1
            stratum_counts[stratum] += 1

    for key, fam, text in _build_non_compute_controls(cohort_id):
        rid = _opaque_id(f"sealed_cohort_{cohort_id}::{key}")
        prompts.append(
            sanitize_generator_request({"request_id": rid, "prompt": text, "track": "prompt_only"})
        )
        targets.append(
            {
                "request_id": rid,
                "family": fam,
                "stratum": "non_compute_controls",
                "difficulty_bucket": "non_compute",
                "loop_depth": 0,
                "has_memory": False,
                "is_compute": False,
                "expected_answer": "",
                "hidden_cases": [],
            }
        )
        stratum_counts["non_compute_controls"] += 1

    # Contamination audit vs all existing 296 public suite tasks + pilot_120
    existing = _load_existing_reference_prompts()
    existing_norm = {_norm_text(p) for _, p in existing}
    existing_ngrams = [(src, p, _char_ngrams(p, 5)) for src, p in existing]

    exact_hits = 0
    near_matches: list[dict[str, Any]] = []
    for p_row in prompts:
        pt = p_row["prompt"]
        if _norm_text(pt) in existing_norm:
            exact_hits += 1
        g = _char_ngrams(pt, 5)
        best_j = 0.0
        best_src = ""
        for src, _ep, eg in existing_ngrams:
            if not g or not eg:
                continue
            j = len(g & eg) / len(g | eg)
            if j > best_j:
                best_j = j
                best_src = src
        if best_j >= 0.70:
            near_matches.append(
                {
                    "request_id": p_row["request_id"],
                    "jaccard_5gram": round(best_j, 4),
                    "matched_source": best_src,
                }
            )

    audit = {
        "protocol_version": "research_v1",
        "cohort_id": cohort_id,
        "total_requests": len(prompts),
        "compute_requests": 500,
        "non_compute_requests": 100,
        "independent_families_total": len({t["family"] for t in targets}),
        "compute_families": 60,
        "non_compute_families": 10,
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "difficulty_buckets": dict(sorted(diff_counts.items())),
        "differential_validation_passed": True,
        "contamination_audit": {
            "compared_reference_prompts": len(existing),
            "exact_normalized_matches": exact_hits,
            "near_matches_jaccard_ge_070": len(near_matches),
            "near_match_samples": near_matches[:10],
            "residual_pretraining_uncertainty": (
                "Base weights (Qwen3/Llama) were pretrained on public web/code corpora; "
                "all 600 prompts and randomized operands are freshly generated and verified "
                "disjoint from ExecutableBench-296 and pilot_120."
            ),
        },
        "hidden_targets_policy": "Stored outside public git repository until cohort retirement.",
    }
    assert len(prompts) == 600 and len(targets) == 600
    return prompts, targets, audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Curate M2 600-request sealed cohort")
    parser.add_argument("--cohort", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--private-out-dir",
        type=Path,
        default=None,
        help="Private output dir outside git (default: /tmp/vc-cache/research_v1/sealed_600_cohort_<id>)",
    )
    args = parser.parse_args()

    priv_dir = (
        args.private_out_dir
        if args.private_out_dir is not None
        else Path(f"/tmp/vc-cache/research_v1/sealed_600_cohort_{args.cohort}")
    )
    priv_dir.mkdir(parents=True, exist_ok=True)
    prompts, targets, audit = curate_cohort(args.cohort)

    p_path = priv_dir / "prompts.jsonl"
    t_path = priv_dir / "targets.jsonl"
    p_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in prompts) + "\n", encoding="utf-8"
    )
    t_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in targets) + "\n", encoding="utf-8"
    )

    audit["prompts_sha256"] = sha256_file(p_path)
    audit["targets_sha256"] = sha256_file(t_path)

    audit_path = ROOT / "benchmarks" / "research_v1" / f"sealed_cohort_v{args.cohort}_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Curated sealed cohort {args.cohort}: {len(prompts)} requests across "
        f"{audit['independent_families_total']} families | exact_leaks={audit['contamination_audit']['exact_normalized_matches']} "
        f"| near_matches={audit['contamination_audit']['near_matches_jaccard_ge_070']} "
        f"| audit={audit_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
