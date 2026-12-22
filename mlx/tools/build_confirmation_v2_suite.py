#!/usr/bin/env python3
"""Deterministic builder for the 12-task reserved `confirmation_v2` benchmark suite.

Strictly matches the 4 disjoint groups and 12 reserved task IDs in
`benchmarks/research_v1/confirmation_v2_manifest.json`. Verifies every task's
reference Program IR v2 module on 4 public + 4 disjoint hidden cases using live
Wasmtime (`manifold 6.7.0`), checks non-constant outputs and zero traps, and
asserts zero prompt/ID overlap with `AlgoBench_v1`, `RealWorldBench_v1`, and
`RealWorldBench_v2`.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_PATH = REPO_ROOT / "sdk" / "python"
if str(SDK_PATH) not in sys.path:
    sys.path.insert(0, str(SDK_PATH))

from vectorcompiler import canonical_sig_id  # noqa: E402
from vectorcompiler.client import ManifoldClient  # noqa: E402

MANIFEST_PATH = REPO_ROOT / "benchmarks" / "research_v1" / "confirmation_v2_manifest.json"
OUT_PATH = REPO_ROOT / "benchmarks" / "research_v1" / "confirmation_v2_suite.json"


def _i32(v: int) -> int:
    u = int(v) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _tdiv(a: int, b: int) -> int:
    a, b = _i32(a), _i32(b)
    if b == 0:
        return 0
    q = abs(a) // abs(b)
    return _i32(-q if (a < 0) ^ (b < 0) else q)


def _pack_i32(vals: Sequence[int], *, ptr: int = 0) -> str:
    prefix = "00" * ptr
    return prefix + b"".join(struct.pack("<i", _i32(v)) for v in vals).hex()


def _typed_i32_case(
    args: Sequence[int], expect: int, *, memory_hex: str | None = None
) -> dict[str, Any]:
    return {
        "args": [{"type": "i32", "value": _i32(a)} for a in args],
        "expect": {"type": "i32", "value": _i32(expect)},
        "memory_hex": memory_hex,
    }


def _slice_case(
    vals: Sequence[int], extra: Sequence[int], expect: int, *, ptr: int = 0
) -> dict[str, Any]:
    return _typed_i32_case([ptr, len(vals), *extra], expect, memory_hex=_pack_i32(vals, ptr=ptr))


def _load_i32(ptr_loc: int, idx_loc: int) -> list[dict[str, Any]]:
    return [
        {"op": "local_get", "index": ptr_loc},
        {"op": "local_get", "index": idx_loc},
        {"op": "i32_const", "value": 4},
        {"op": "i32_mul"},
        {"op": "i32_add"},
        {"op": "i32_load", "offset": 0},
    ]


def _loop_for(
    idx_loc: int,
    len_loc: int,
    body: list[dict[str, Any]],
    *,
    init_val: int = 0,
) -> list[dict[str, Any]]:
    return [
        {"op": "i32_const", "value": init_val},
        {"op": "local_set", "index": idx_loc},
        {
            "op": "block",
            "body": [
                {
                    "op": "loop",
                    "body": [
                        {"op": "local_get", "index": idx_loc},
                        {"op": "local_get", "index": len_loc},
                        {"op": "i32_ge_s"},
                        {"op": "br_if", "depth": 1},
                        *body,
                        {"op": "local_get", "index": idx_loc},
                        {"op": "i32_const", "value": 1},
                        {"op": "i32_add"},
                        {"op": "local_set", "index": idx_loc},
                        {"op": "br", "depth": 0},
                    ],
                }
            ],
        },
    ]


def _norm_prompt(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).rstrip(".").strip()


def _abs_ir(val_loc: int) -> list[dict[str, Any]]:
    return [
        {"op": "local_get", "index": val_loc},
        {"op": "i32_const", "value": 0},
        {"op": "i32_lt_s"},
        {
            "op": "if_else",
            "result": "i32",
            "then_body": [
                {"op": "i32_const", "value": 0},
                {"op": "local_get", "index": val_loc},
                {"op": "i32_sub"},
            ],
            "else_body": [{"op": "local_get", "index": val_loc}],
        },
    ]


def _build_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    def add_task(
        *,
        tid: str,
        group_id: str,
        algorithm_family: str,
        prompt: str,
        param_types: list[str],
        locals_: list[str],
        memory_pages: int | None,
        body: list[dict[str, Any]],
        pub: list[dict[str, Any]],
        hid: list[dict[str, Any]],
    ) -> None:
        ref_ir: dict[str, Any] = {
            "program_ir_version": 2,
            "export_name": "run",
            "func": {
                "sig": {"params": param_types, "results": ["i32"]},
                "locals": locals_,
                "body": body,
            },
        }
        if memory_pages is not None:
            ref_ir["memory_pages"] = memory_pages
        sig_id = canonical_sig_id(param_types, "i32", locals_, memory_pages is not None)
        bdig = hashlib.sha256(
            json.dumps({"pub": pub, "hid": hid}, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        tasks.append(
            {
                "id": tid,
                "family": group_id,
                "algorithm_family": algorithm_family,
                "category": group_id,
                "sig_id": sig_id,
                "prompt": prompt,
                "param_types": param_types,
                "result_type": "i32",
                "locals": locals_,
                "has_memory": memory_pages is not None,
                "memory_pages": memory_pages,
                "helpers": [],
                "imports": [],
                "overflow_policy": "i32_wrapping",
                "rounding_policy": "trunc_toward_zero",
                "behavior_digest": bdig,
                "ref_ir": ref_ir,
                "public_cases": pub,
                "hidden_cases": hid,
            }
        )

    # -------------------------------------------------------------------------
    # Group 1: conf2_slice_two_pass_stat
    # -------------------------------------------------------------------------
    # 1. conf2_above_median_approx_i32: pivot = (first + last) / 2, count elems > pivot (0 if empty).
    def _o1(vals: Sequence[int]) -> int:
        if not vals:
            return 0
        piv = _tdiv(_i32(_i32(vals[0]) + _i32(vals[-1])), 2)
        return sum(1 for v in vals if _i32(v) > piv)

    add_task(
        tid="conf2_above_median_approx_i32",
        group_id="conf2_slice_two_pass_stat",
        algorithm_family="two_pass_slice_statistics",
        prompt=(
            "Given read-only i32 slice (ptr, len), let pivot = (slice[0] + slice[len-1]) / 2 "
            "(trunc toward zero). Return how many elements are strictly greater than pivot (0 if empty)."
        ),
        param_types=["i32", "i32"],
        locals_=["i32", "i32", "i32"],  # 2=piv, 3=i, 4=cnt
        memory_pages=1,
        body=[
            {"op": "local_get", "index": 1},
            {"op": "i32_const", "value": 0},
            {"op": "i32_le_s"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [{"op": "i32_const", "value": 0}],
                "else_body": [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_load", "offset": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_sub"},
                    {"op": "i32_const", "value": 4},
                    {"op": "i32_mul"},
                    {"op": "i32_add"},
                    {"op": "i32_load", "offset": 0},
                    {"op": "i32_add"},
                    {"op": "i32_const", "value": 2},
                    {"op": "i32_div_s"},
                    {"op": "local_set", "index": 2},
                    *_loop_for(
                        3,
                        1,
                        [
                            *_load_i32(0, 3),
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
                        ],
                    ),
                    {"op": "local_get", "index": 4},
                ],
            },
            {"op": "return"},
        ],
        pub=[
            _slice_case([2, 10, 4, 8], [], _o1([2, 10, 4, 8])),
            _slice_case([-4, 0, 5, 12], [], _o1([-4, 0, 5, 12])),
            _slice_case([], [], _o1([])),
            _slice_case([6, 6, 6], [], _o1([6, 6, 6])),
        ],
        hid=[
            _slice_case([1, 9, 2, 8, 7], [], _o1([1, 9, 2, 8, 7]), ptr=8),
            _slice_case([-10, -2, -6, 2], [], _o1([-10, -2, -6, 2])),
            _slice_case([5], [], _o1([5])),
            _slice_case([3, 1, 9, 4, 5], [], _o1([3, 1, 9, 4, 5])),
        ],
    )

    # 2. conf2_count_within_mad_i32: two-pass count with |x - mean| <= tol (0 if empty).
    def _o2(vals: Sequence[int], tol: int) -> int:
        if not vals:
            return 0
        m = _tdiv(sum(_i32(v) for v in vals), len(vals))
        return sum(1 for v in vals if abs(_i32(v) - m) <= tol)

    add_task(
        tid="conf2_count_within_mad_i32",
        group_id="conf2_slice_two_pass_stat",
        algorithm_family="two_pass_slice_statistics",
        prompt=(
            "Given read-only i32 slice (ptr, len) and tolerance tol (arg 2), compute mean = sum/len "
            "(trunc toward zero; 0 if empty), then return count of elements with |x - mean| <= tol."
        ),
        param_types=["i32", "i32", "i32"],
        locals_=["i32", "i32", "i32", "i32", "i32"],  # 3=i, 4=sum, 5=mean, 6=cnt, 7=diff
        memory_pages=1,
        body=[
            {"op": "local_get", "index": 1},
            {"op": "i32_const", "value": 0},
            {"op": "i32_le_s"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [{"op": "i32_const", "value": 0}],
                "else_body": [
                    *_loop_for(
                        3,
                        1,
                        [
                            {"op": "local_get", "index": 4},
                            *_load_i32(0, 3),
                            {"op": "i32_add"},
                            {"op": "local_set", "index": 4},
                        ],
                    ),
                    {"op": "local_get", "index": 4},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_div_s"},
                    {"op": "local_set", "index": 5},
                    *_loop_for(
                        3,
                        1,
                        [
                            *_load_i32(0, 3),
                            {"op": "local_get", "index": 5},
                            {"op": "i32_sub"},
                            {"op": "local_set", "index": 7},
                            *_abs_ir(7),
                            {"op": "local_get", "index": 2},
                            {"op": "i32_le_s"},
                            {
                                "op": "if_else",
                                "then_body": [
                                    {"op": "local_get", "index": 6},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 6},
                                ],
                                "else_body": [],
                            },
                        ],
                    ),
                    {"op": "local_get", "index": 6},
                ],
            },
            {"op": "return"},
        ],
        pub=[
            _slice_case([2, 4, 6, 8], [2], _o2([2, 4, 6, 8], 2)),
            _slice_case([1, 1, 10], [1], _o2([1, 1, 10], 1)),
            _slice_case([], [5], _o2([], 5)),
            _slice_case([-5, 0, 5], [3], _o2([-5, 0, 5], 3)),
        ],
        hid=[
            _slice_case([10, 12, 11, 50], [3], _o2([10, 12, 11, 50], 3), ptr=8),
            _slice_case([-3, -3, -3], [0], _o2([-3, -3, -3], 0)),
            _slice_case([4, 8, 12, 16, 20], [4], _o2([4, 8, 12, 16, 20], 4)),
            _slice_case([7], [0], _o2([7], 0)),
        ],
    )

    # 3. conf2_variance_scaled_sum_i32: sum of (x - mean)^2 (i32 wrapping; 0 if empty).
    def _o3(vals: Sequence[int]) -> int:
        if not vals:
            return 0
        m = _tdiv(sum(_i32(v) for v in vals), len(vals))
        acc = 0
        for v in vals:
            d = _i32(_i32(v) - m)
            acc = _i32(acc + _i32(d * d))
        return acc

    add_task(
        tid="conf2_variance_scaled_sum_i32",
        group_id="conf2_slice_two_pass_stat",
        algorithm_family="two_pass_slice_statistics",
        prompt=(
            "Given read-only i32 slice (ptr, len), compute integer mean = sum/len (trunc toward zero; "
            "0 if empty) and return sum((x - mean) * (x - mean)) with wrapping i32 arithmetic."
        ),
        param_types=["i32", "i32"],
        locals_=["i32", "i32", "i32", "i32", "i32"],  # 2=i, 3=sum, 4=mean, 5=acc, 6=d
        memory_pages=1,
        body=[
            {"op": "local_get", "index": 1},
            {"op": "i32_const", "value": 0},
            {"op": "i32_le_s"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [{"op": "i32_const", "value": 0}],
                "else_body": [
                    *_loop_for(
                        2,
                        1,
                        [
                            {"op": "local_get", "index": 3},
                            *_load_i32(0, 2),
                            {"op": "i32_add"},
                            {"op": "local_set", "index": 3},
                        ],
                    ),
                    {"op": "local_get", "index": 3},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_div_s"},
                    {"op": "local_set", "index": 4},
                    *_loop_for(
                        2,
                        1,
                        [
                            *_load_i32(0, 2),
                            {"op": "local_get", "index": 4},
                            {"op": "i32_sub"},
                            {"op": "local_set", "index": 6},
                            {"op": "local_get", "index": 5},
                            {"op": "local_get", "index": 6},
                            {"op": "local_get", "index": 6},
                            {"op": "i32_mul"},
                            {"op": "i32_add"},
                            {"op": "local_set", "index": 5},
                        ],
                    ),
                    {"op": "local_get", "index": 5},
                ],
            },
            {"op": "return"},
        ],
        pub=[
            _slice_case([2, 4, 6], [], _o3([2, 4, 6])),
            _slice_case([5, 5, 5], [], _o3([5, 5, 5])),
            _slice_case([], [], _o3([])),
            _slice_case([-2, 2], [], _o3([-2, 2])),
        ],
        hid=[
            _slice_case([1, 3, 5, 7], [], _o3([1, 3, 5, 7]), ptr=8),
            _slice_case([10, 2, 6], [], _o3([10, 2, 6])),
            _slice_case([9], [], _o3([9])),
            _slice_case([-6, 0, 3, 3], [], _o3([-6, 0, 3, 3])),
        ],
    )

    # -------------------------------------------------------------------------
    # Group 2: conf2_slice_filter_cap_workflow
    # -------------------------------------------------------------------------
    # 4. conf2_eligible_capped_sum_i32: sum min(x, cap) where x >= min_val.
    def _o4(vals: Sequence[int], min_val: int, cap: int) -> int:
        return _i32(sum(min(_i32(v), cap) for v in vals if _i32(v) >= min_val))

    add_task(
        tid="conf2_eligible_capped_sum_i32",
        group_id="conf2_slice_filter_cap_workflow",
        algorithm_family="filtered_capped_aggregation",
        prompt=(
            "Given read-only i32 slice (ptr, len), min_val (arg 2), and cap (arg 3), "
            "sum min(x, cap) over all elements x >= min_val."
        ),
        param_types=["i32", "i32", "i32", "i32"],
        locals_=["i32", "i32", "i32"],  # 4=i, 5=acc, 6=v
        memory_pages=1,
        body=[
            *_loop_for(
                4,
                1,
                [
                    *_load_i32(0, 4),
                    {"op": "local_set", "index": 6},
                    {"op": "local_get", "index": 6},
                    {"op": "local_get", "index": 2},
                    {"op": "i32_ge_s"},
                    {
                        "op": "if_else",
                        "then_body": [
                            {"op": "local_get", "index": 5},
                            {"op": "local_get", "index": 3},
                            {"op": "local_get", "index": 6},
                            {"op": "local_get", "index": 6},
                            {"op": "local_get", "index": 3},
                            {"op": "i32_gt_s"},
                            {"op": "select"},
                            {"op": "i32_add"},
                            {"op": "local_set", "index": 5},
                        ],
                        "else_body": [],
                    },
                ],
            ),
            {"op": "local_get", "index": 5},
            {"op": "return"},
        ],
        pub=[
            _slice_case([1, 5, 12, 3], [3, 8], _o4([1, 5, 12, 3], 3, 8)),
            _slice_case([-4, 0, 2, 10], [0, 6], _o4([-4, 0, 2, 10], 0, 6)),
            _slice_case([], [1, 5], _o4([], 1, 5)),
            _slice_case([9, 9], [10, 20], _o4([9, 9], 10, 20)),
        ],
        hid=[
            _slice_case([4, 7, 15, 2], [4, 10], _o4([4, 7, 15, 2], 4, 10), ptr=8),
            _slice_case([-2, -1, 3, 20], [-1, 5], _o4([-2, -1, 3, 20], -1, 5)),
            _slice_case([6, 6, 6], [6, 6], _o4([6, 6, 6], 6, 6)),
            _slice_case([1, 2], [1, 10], _o4([1, 2], 1, 10)),
        ],
    )

    # 5. conf2_tiered_rebate_cap_i32: (amt - threshold)*rate/100 clamped to [0, max_rebate].
    def _o5(amt: int, thr: int, rate: int, max_reb: int) -> int:
        if amt <= thr:
            return 0
        raw = _tdiv(_i32(_i32(amt - thr) * rate), 100)
        return max(0, min(raw, max_reb))

    add_task(
        tid="conf2_tiered_rebate_cap_i32",
        group_id="conf2_slice_filter_cap_workflow",
        algorithm_family="filtered_capped_aggregation",
        prompt=(
            "Given i32 (amt, thr, rate, max_rebate), return 0 if amt <= thr else "
            "clamp((amt - thr) * rate / 100, 0, max_rebate) using trunc-toward-zero division."
        ),
        param_types=["i32", "i32", "i32", "i32"],
        locals_=["i32"],  # 4=raw
        memory_pages=None,
        body=[
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_le_s"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [{"op": "i32_const", "value": 0}],
                "else_body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_sub"},
                    {"op": "local_get", "index": 2},
                    {"op": "i32_mul"},
                    {"op": "i32_const", "value": 100},
                    {"op": "i32_div_s"},
                    {"op": "local_set", "index": 4},
                    {"op": "local_get", "index": 4},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_lt_s"},
                    {
                        "op": "if_else",
                        "result": "i32",
                        "then_body": [{"op": "i32_const", "value": 0}],
                        "else_body": [
                            {"op": "local_get", "index": 3},
                            {"op": "local_get", "index": 4},
                            {"op": "local_get", "index": 4},
                            {"op": "local_get", "index": 3},
                            {"op": "i32_gt_s"},
                            {"op": "select"},
                        ],
                    },
                ],
            },
            {"op": "return"},
        ],
        pub=[
            _typed_i32_case([500, 200, 10, 50], _o5(500, 200, 10, 50)),
            _typed_i32_case([150, 200, 10, 50], _o5(150, 200, 10, 50)),
            _typed_i32_case([2000, 100, 15, 80], _o5(2000, 100, 15, 80)),
            _typed_i32_case([200, 200, 20, 40], _o5(200, 200, 20, 40)),
        ],
        hid=[
            _typed_i32_case([1000, 300, 5, 100], _o5(1000, 300, 5, 100)),
            _typed_i32_case([1000, 300, 20, 50], _o5(1000, 300, 20, 50)),
            _typed_i32_case([250, 200, 0, 50], _o5(250, 200, 0, 50)),
            _typed_i32_case([0, 10, 5, 25], _o5(0, 10, 5, 25)),
        ],
    )

    # 6. conf2_windowed_spike_count_i32: count interior indices where s[i] > s[i-1]+jump and s[i] > s[i+1]+jump.
    def _o6(vals: Sequence[int], jump: int) -> int:
        c = 0
        for i in range(1, len(vals) - 1):
            if vals[i] > vals[i - 1] + jump and vals[i] > vals[i + 1] + jump:
                c += 1
        return c

    add_task(
        tid="conf2_windowed_spike_count_i32",
        group_id="conf2_slice_filter_cap_workflow",
        algorithm_family="filtered_capped_aggregation",
        prompt=(
            "Given read-only i32 slice (ptr, len) and jump (arg 2), count interior elements "
            "s[i] (1 <= i <= len-2) such that s[i] > s[i-1] + jump and s[i] > s[i+1] + jump."
        ),
        param_types=["i32", "i32", "i32"],
        locals_=["i32", "i32", "i32", "i32"],  # 3=i, 4=cnt, 5=lim, 6=cur
        memory_pages=1,
        body=[
            {"op": "local_get", "index": 1},
            {"op": "i32_const", "value": 3},
            {"op": "i32_lt_s"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [{"op": "i32_const", "value": 0}],
                "else_body": [
                    {"op": "local_get", "index": 1},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_sub"},
                    {"op": "local_set", "index": 5},
                    *_loop_for(
                        3,
                        5,
                        [
                            *_load_i32(0, 3),
                            {"op": "local_set", "index": 6},
                            {"op": "local_get", "index": 6},
                            {"op": "local_get", "index": 0},
                            {"op": "local_get", "index": 3},
                            {"op": "i32_const", "value": 1},
                            {"op": "i32_sub"},
                            {"op": "i32_const", "value": 4},
                            {"op": "i32_mul"},
                            {"op": "i32_add"},
                            {"op": "i32_load", "offset": 0},
                            {"op": "local_get", "index": 2},
                            {"op": "i32_add"},
                            {"op": "i32_gt_s"},
                            {
                                "op": "if_else",
                                "then_body": [
                                    {"op": "local_get", "index": 6},
                                    {"op": "local_get", "index": 0},
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "i32_const", "value": 4},
                                    {"op": "i32_mul"},
                                    {"op": "i32_add"},
                                    {"op": "i32_load", "offset": 0},
                                    {"op": "local_get", "index": 2},
                                    {"op": "i32_add"},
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
                                ],
                                "else_body": [],
                            },
                        ],
                        init_val=1,
                    ),
                    {"op": "local_get", "index": 4},
                ],
            },
            {"op": "return"},
        ],
        pub=[
            _slice_case([1, 10, 2, 12, 1], [3], _o6([1, 10, 2, 12, 1], 3)),
            _slice_case([1, 4, 2], [3], _o6([1, 4, 2], 3)),
            _slice_case([5, 10], [1], _o6([5, 10], 1)),
            _slice_case([2, 8, 2, 5, 2], [2], _o6([2, 8, 2, 5, 2], 2)),
        ],
        hid=[
            _slice_case([0, 9, 0, 9, 0, 9, 0], [5], _o6([0, 9, 0, 9, 0, 9, 0], 5), ptr=8),
            _slice_case([5, 5, 5, 5], [0], _o6([5, 5, 5, 5], 0)),
            _slice_case([-5, 0, -5], [4], _o6([-5, 0, -5], 4)),
            _slice_case([], [1], _o6([], 1)),
        ],
    )

    # -------------------------------------------------------------------------
    # Group 3: conf2_branch_guard_policy
    # -------------------------------------------------------------------------
    # 7. conf2_quota_burst_gate_i32: return 1 if (flags&1)==0 and used+cost<=quota+burst else 0.
    def _o7(used: int, cost: int, quota: int, burst: int, flags: int) -> int:
        if flags & 1:
            return 0
        return 1 if _i32(used + cost) <= _i32(quota + burst) else 0

    add_task(
        tid="conf2_quota_burst_gate_i32",
        group_id="conf2_branch_guard_policy",
        algorithm_family="multi_rule_guard_decision",
        prompt=(
            "Given i32 (used, cost, quota, burst, flags), return 1 if bit 0 of flags is 0 "
            "and used + cost <= quota + burst; otherwise return 0."
        ),
        param_types=["i32", "i32", "i32", "i32", "i32"],
        locals_=[],
        memory_pages=None,
        body=[
            {"op": "local_get", "index": 4},
            {"op": "i32_const", "value": 1},
            {"op": "i32_and"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [{"op": "i32_const", "value": 0}],
                "else_body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_add"},
                    {"op": "local_get", "index": 2},
                    {"op": "local_get", "index": 3},
                    {"op": "i32_add"},
                    {"op": "i32_le_s"},
                ],
            },
            {"op": "return"},
        ],
        pub=[
            _typed_i32_case([40, 20, 50, 10, 0], _o7(40, 20, 50, 10, 0)),
            _typed_i32_case([40, 20, 50, 10, 1], _o7(40, 20, 50, 10, 1)),
            _typed_i32_case([50, 15, 50, 10, 2], _o7(50, 15, 50, 10, 2)),
            _typed_i32_case([10, 5, 20, 0, 0], _o7(10, 5, 20, 0, 0)),
        ],
        hid=[
            _typed_i32_case([100, 1, 90, 11, 4], _o7(100, 1, 90, 11, 4)),
            _typed_i32_case([100, 2, 90, 11, 4], _o7(100, 2, 90, 11, 4)),
            _typed_i32_case([0, 0, 0, 0, 3], _o7(0, 0, 0, 0, 3)),
            _typed_i32_case([0, 0, 0, 0, 0], _o7(0, 0, 0, 0, 0)),
        ],
    )

    # 8. conf2_escalation_tier_score_i32: risk = sev*3 + age; >=20 -> 3, >=10 -> 2, >=5 -> 1, else 0.
    def _o8(sev: int, age: int) -> int:
        r = _i32(sev * 3 + age)
        return 3 if r >= 20 else (2 if r >= 10 else (1 if r >= 5 else 0))

    add_task(
        tid="conf2_escalation_tier_score_i32",
        group_id="conf2_branch_guard_policy",
        algorithm_family="multi_rule_guard_decision",
        prompt=(
            "Given i32 (sev, age), let risk = sev * 3 + age. Return 3 if risk >= 20, "
            "2 if risk >= 10, 1 if risk >= 5, else 0."
        ),
        param_types=["i32", "i32"],
        locals_=["i32"],
        memory_pages=None,
        body=[
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 3},
            {"op": "i32_mul"},
            {"op": "local_get", "index": 1},
            {"op": "i32_add"},
            {"op": "local_set", "index": 2},
            {"op": "local_get", "index": 2},
            {"op": "i32_const", "value": 20},
            {"op": "i32_ge_s"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [{"op": "i32_const", "value": 3}],
                "else_body": [
                    {"op": "local_get", "index": 2},
                    {"op": "i32_const", "value": 10},
                    {"op": "i32_ge_s"},
                    {
                        "op": "if_else",
                        "result": "i32",
                        "then_body": [{"op": "i32_const", "value": 2}],
                        "else_body": [
                            {"op": "local_get", "index": 2},
                            {"op": "i32_const", "value": 5},
                            {"op": "i32_ge_s"},
                            {
                                "op": "if_else",
                                "result": "i32",
                                "then_body": [{"op": "i32_const", "value": 1}],
                                "else_body": [{"op": "i32_const", "value": 0}],
                            },
                        ],
                    },
                ],
            },
            {"op": "return"},
        ],
        pub=[
            _typed_i32_case([1, 1], _o8(1, 1)),
            _typed_i32_case([2, 0], _o8(2, 0)),
            _typed_i32_case([3, 3], _o8(3, 3)),
            _typed_i32_case([6, 4], _o8(6, 4)),
        ],
        hid=[
            _typed_i32_case([0, 4], _o8(0, 4)),
            _typed_i32_case([0, 5], _o8(0, 5)),
            _typed_i32_case([3, 1], _o8(3, 1)),
            _typed_i32_case([8, 0], _o8(8, 0)),
        ],
    )

    # 9. conf2_retry_jitter_window_i32: min(base << min(attempt, 6), max_ms) + (seed & 31).
    def _o9(base: int, attempt: int, max_ms: int, seed: int) -> int:
        sh = max(0, min(attempt, 6))
        capped = min(_i32(base << sh), max_ms)
        return _i32(capped + (seed & 31))

    add_task(
        tid="conf2_retry_jitter_window_i32",
        group_id="conf2_branch_guard_policy",
        algorithm_family="multi_rule_guard_decision",
        prompt=(
            "Given i32 (base, attempt, max_ms, seed), shift base left by clamp(attempt, 0, 6), "
            "cap at max_ms (min), and add (seed & 31)."
        ),
        param_types=["i32", "i32", "i32", "i32"],
        locals_=["i32", "i32"],  # 4=sh, 5=d
        memory_pages=None,
        body=[
            {"op": "local_get", "index": 1},
            {"op": "i32_const", "value": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_const", "value": 0},
            {"op": "i32_gt_s"},
            {"op": "select"},
            {"op": "local_set", "index": 4},
            {"op": "i32_const", "value": 6},
            {"op": "local_get", "index": 4},
            {"op": "local_get", "index": 4},
            {"op": "i32_const", "value": 6},
            {"op": "i32_gt_s"},
            {"op": "select"},
            {"op": "local_set", "index": 4},
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 4},
            {"op": "i32_shl"},
            {"op": "local_set", "index": 5},
            {"op": "local_get", "index": 2},
            {"op": "local_get", "index": 5},
            {"op": "local_get", "index": 5},
            {"op": "local_get", "index": 2},
            {"op": "i32_gt_s"},
            {"op": "select"},
            {"op": "local_get", "index": 3},
            {"op": "i32_const", "value": 31},
            {"op": "i32_and"},
            {"op": "i32_add"},
            {"op": "return"},
        ],
        pub=[
            _typed_i32_case([10, 2, 100, 37], _o9(10, 2, 100, 37)),
            _typed_i32_case([10, 9, 100, 3], _o9(10, 9, 100, 3)),
            _typed_i32_case([20, -3, 50, 16], _o9(20, -3, 50, 16)),
            _typed_i32_case([5, 3, 200, 0], _o9(5, 3, 200, 0)),
        ],
        hid=[
            _typed_i32_case([8, 4, 120, 63], _o9(8, 4, 120, 63)),
            _typed_i32_case([8, 4, 200, 32], _o9(8, 4, 200, 32)),
            _typed_i32_case([1, 6, 100, 7], _o9(1, 6, 100, 7)),
            _typed_i32_case([1, 10, 100, 7], _o9(1, 10, 100, 7)),
        ],
    )

    # -------------------------------------------------------------------------
    # Group 4: conf2_nested_pair_scan
    # -------------------------------------------------------------------------
    # 10. conf2_monotonic_segment_count_i32: count strict increases s[i] > s[i-1] (0 if len < 2).
    def _o10(vals: Sequence[int]) -> int:
        return sum(1 for i in range(1, len(vals)) if vals[i] > vals[i - 1])

    add_task(
        tid="conf2_monotonic_segment_count_i32",
        group_id="conf2_nested_pair_scan",
        algorithm_family="adjacent_and_pair_reduction",
        prompt=(
            "Given read-only i32 slice (ptr, len), count adjacent pairs where "
            "slice[i] > slice[i-1] for i in 1..len-1 (0 if len < 2)."
        ),
        param_types=["i32", "i32"],
        locals_=["i32", "i32"],  # 2=i, 3=cnt
        memory_pages=1,
        body=[
            {"op": "local_get", "index": 1},
            {"op": "i32_const", "value": 2},
            {"op": "i32_lt_s"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [{"op": "i32_const", "value": 0}],
                "else_body": [
                    *_loop_for(
                        2,
                        1,
                        [
                            *_load_i32(0, 2),
                            {"op": "local_get", "index": 0},
                            {"op": "local_get", "index": 2},
                            {"op": "i32_const", "value": 1},
                            {"op": "i32_sub"},
                            {"op": "i32_const", "value": 4},
                            {"op": "i32_mul"},
                            {"op": "i32_add"},
                            {"op": "i32_load", "offset": 0},
                            {"op": "i32_gt_s"},
                            {
                                "op": "if_else",
                                "then_body": [
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 3},
                                ],
                                "else_body": [],
                            },
                        ],
                        init_val=1,
                    ),
                    {"op": "local_get", "index": 3},
                ],
            },
            {"op": "return"},
        ],
        pub=[
            _slice_case([1, 3, 2, 5, 5, 9], [], _o10([1, 3, 2, 5, 5, 9])),
            _slice_case([5, 4, 3], [], _o10([5, 4, 3])),
            _slice_case([7], [], _o10([7])),
            _slice_case([], [], _o10([])),
        ],
        hid=[
            _slice_case([-2, 0, 1, 1, 2], [], _o10([-2, 0, 1, 1, 2]), ptr=8),
            _slice_case([10, 20], [], _o10([10, 20])),
            _slice_case([4, 4, 4, 4], [], _o10([4, 4, 4, 4])),
            _slice_case([9, 1, 2, 0, 3, 4], [], _o10([9, 1, 2, 0, 3, 4])),
        ],
    )

    # 11. conf2_pair_inversion_count_i32: nested loop counting pairs (i < j) with s[i] > s[j].
    def _o11(vals: Sequence[int]) -> int:
        c = 0
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                if vals[i] > vals[j]:
                    c += 1
        return c

    add_task(
        tid="conf2_pair_inversion_count_i32",
        group_id="conf2_nested_pair_scan",
        algorithm_family="adjacent_and_pair_reduction",
        prompt=(
            "Given read-only i32 slice (ptr, len), count all inversions (i, j) with "
            "0 <= i < j < len and slice[i] > slice[j]."
        ),
        param_types=["i32", "i32"],
        locals_=["i32", "i32", "i32", "i32"],  # 2=i, 3=j, 4=cnt, 5=vi
        memory_pages=1,
        body=[
            *_loop_for(
                2,
                1,
                [
                    *_load_i32(0, 2),
                    {"op": "local_set", "index": 5},
                    {"op": "local_get", "index": 2},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_add"},
                    {"op": "local_set", "index": 3},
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
                                    {"op": "local_get", "index": 5},
                                    *_load_i32(0, 3),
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
                ],
            ),
            {"op": "local_get", "index": 4},
            {"op": "return"},
        ],
        pub=[
            _slice_case([3, 1, 2], [], _o11([3, 1, 2])),
            _slice_case([1, 2, 3, 4], [], _o11([1, 2, 3, 4])),
            _slice_case([4, 3, 2, 1], [], _o11([4, 3, 2, 1])),
            _slice_case([], [], _o11([])),
        ],
        hid=[
            _slice_case([2, 4, 1, 3, 5], [], _o11([2, 4, 1, 3, 5]), ptr=8),
            _slice_case([5, 5, 5], [], _o11([5, 5, 5])),
            _slice_case([-1, -5, 0, -2], [], _o11([-1, -5, 0, -2])),
            _slice_case([7], [], _o11([7])),
        ],
    )

    # 12. conf2_longest_positive_run_i32: length of longest contiguous run of elements > 0.
    def _o12(vals: Sequence[int]) -> int:
        cur = 0
        best = 0
        for v in vals:
            if v > 0:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return best

    add_task(
        tid="conf2_longest_positive_run_i32",
        group_id="conf2_nested_pair_scan",
        algorithm_family="adjacent_and_pair_reduction",
        prompt=(
            "Given read-only i32 slice (ptr, len), return the length of the longest "
            "contiguous run of strictly positive elements (> 0)."
        ),
        param_types=["i32", "i32"],
        locals_=["i32", "i32", "i32"],  # 2=i, 3=cur, 4=best
        memory_pages=1,
        body=[
            *_loop_for(
                2,
                1,
                [
                    *_load_i32(0, 2),
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_gt_s"},
                    {
                        "op": "if_else",
                        "then_body": [
                            {"op": "local_get", "index": 3},
                            {"op": "i32_const", "value": 1},
                            {"op": "i32_add"},
                            {"op": "local_set", "index": 3},
                            {"op": "local_get", "index": 3},
                            {"op": "local_get", "index": 4},
                            {"op": "i32_gt_s"},
                            {
                                "op": "if_else",
                                "then_body": [
                                    {"op": "local_get", "index": 3},
                                    {"op": "local_set", "index": 4},
                                ],
                                "else_body": [],
                            },
                        ],
                        "else_body": [
                            {"op": "i32_const", "value": 0},
                            {"op": "local_set", "index": 3},
                        ],
                    },
                ],
            ),
            {"op": "local_get", "index": 4},
            {"op": "return"},
        ],
        pub=[
            _slice_case([1, 2, -1, 3, 4, 5, 0, 1], [], _o12([1, 2, -1, 3, 4, 5, 0, 1])),
            _slice_case([-3, 0, -1], [], _o12([-3, 0, -1])),
            _slice_case([4, 5, 6], [], _o12([4, 5, 6])),
            _slice_case([], [], _o12([])),
        ],
        hid=[
            _slice_case([0, 2, 3, -5, 1, 2, 3, 4], [], _o12([0, 2, 3, -5, 1, 2, 3, 4]), ptr=8),
            _slice_case([1], [], _o12([1])),
            _slice_case([1, 0, 1, 0, 1], [], _o12([1, 0, 1, 0, 1])),
            _slice_case([-1, -2, 9, 8, -3], [], _o12([-1, -2, 9, 8, -3])),
        ],
    )

    return tasks


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_ids = [tid for g in manifest["groups"] for tid in g["reserved_task_ids"]]
    tasks = _build_tasks()
    got_ids = [t["id"] for t in tasks]
    if got_ids != expected_ids:
        raise SystemExit(f"ID mismatch vs manifest: {got_ids} != {expected_ids}")

    # Verify zero prompt/ID overlap with AlgoBench_v1, RealWorldBench_v1, RealWorldBench_v2.
    seen_prompts: set[str] = set()
    seen_ids: set[str] = set()
    for rel in (
        "benchmarks/algo_bench_v1/suite.json",
        "benchmarks/real_world_bench_v1/suite.json",
        "benchmarks/real_world_bench_v2/suite.json",
    ):
        p = REPO_ROOT / rel
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            for item in d.get("tasks", []):
                seen_prompts.add(_norm_prompt(str(item.get("prompt", ""))))
                if item.get("id"):
                    seen_ids.add(str(item["id"]))
                if item.get("name"):
                    seen_ids.add(str(item["name"]))
    for t in tasks:
        if t["id"] in seen_ids or _norm_prompt(t["prompt"]) in seen_prompts:
            raise SystemExit(f"Overlap detected for {t['id']}")

    # Live Wasmtime verification on all 12 * 8 = 96 cases.
    with ManifoldClient() as mc:
        for t in tasks:
            all_outs: set[int] = set()
            for split_name in ("public_cases", "hidden_cases"):
                for ci, c in enumerate(t[split_name]):
                    res = mc.run(
                        ir=t["ref_ir"],
                        typed_args=c["args"],
                        memory_hex=c.get("memory_hex"),
                        fuel=100_000,
                    )
                    if not res.get("ok") or res.get("trapped"):
                        raise SystemExit(f"{t['id']} {split_name}[{ci}] trapped: {res}")
                    got = (res.get("result_scalar") or {}).get("value")
                    exp = c["expect"]["value"]
                    if got != exp:
                        raise SystemExit(f"{t['id']} {split_name}[{ci}] got {got} != {exp}")
                    all_outs.add(int(got))
            if len(all_outs) < 2:
                raise SystemExit(f"{t['id']} has constant output across all cases")

    out = {
        "schema_version": 1,
        "suite": "confirmation_v2",
        "manifest_sha256": manifest["manifest_sha256"],
        "policy_frozen": True,
        "total_tasks": len(tasks),
        "all_verified_wasmtime": True,
        "usage_rules": manifest["usage_rules"],
        "tasks": tasks,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(tasks)} tasks, 96/96 live Wasmtime cases verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
