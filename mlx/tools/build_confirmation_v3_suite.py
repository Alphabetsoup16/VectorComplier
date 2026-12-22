#!/usr/bin/env python3
"""Deterministic builder for the reserved 12-task `confirmation_v3` benchmark suite.

Writes both `benchmarks/research_v1/confirmation_v3_manifest.json` and
`benchmarks/research_v1/confirmation_v3_suite.json`. Every task is verified live
under Wasmtime (`4` public + `4` disjoint hidden cases = `96/96`), checked for
non-constant outputs, and asserted to have zero prompt/ID overlap against
`confirmation_v2`, `AlgoBench_v1`, `RealWorldBench_v1`, and `RealWorldBench_v2`.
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

MANIFEST_PATH = REPO_ROOT / "benchmarks" / "research_v1" / "confirmation_v3_manifest.json"
OUT_PATH = REPO_ROOT / "benchmarks" / "research_v1" / "confirmation_v3_suite.json"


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
    return ("00" * ptr) + b"".join(struct.pack("<i", _i32(v)) for v in vals).hex()


def _typed(args: Sequence[int], expect: int, *, memory_hex: str | None = None) -> dict[str, Any]:
    return {
        "args": [{"type": "i32", "value": _i32(a)} for a in args],
        "expect": {"type": "i32", "value": _i32(expect)},
        "memory_hex": memory_hex,
    }


def _slice_case(
    vals: Sequence[int], extra: Sequence[int], expect: int, *, ptr: int = 0
) -> dict[str, Any]:
    return _typed([ptr, len(vals), *extra], expect, memory_hex=_pack_i32(vals, ptr=ptr))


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
    idx_loc: int, len_loc: int, body: list[dict[str, Any]], *, init_val: int = 0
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


def _build_manifest_and_tasks() -> tuple[dict[str, Any], list[dict[str, Any]]]:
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

    def _minmax_pass(i_loc: int, mn_loc: int, mx_loc: int, v_loc: int) -> list[dict[str, Any]]:
        return [
            *_load_i32(0, i_loc),
            {"op": "local_set", "index": v_loc},
            {"op": "local_get", "index": v_loc},
            {"op": "local_set", "index": mn_loc},
            {"op": "local_get", "index": v_loc},
            {"op": "local_set", "index": mx_loc},
            *_loop_for(
                i_loc,
                1,
                [
                    *_load_i32(0, i_loc),
                    {"op": "local_set", "index": v_loc},
                    {"op": "local_get", "index": v_loc},
                    {"op": "local_get", "index": mn_loc},
                    {"op": "i32_lt_s"},
                    {
                        "op": "if_else",
                        "then_body": [
                            {"op": "local_get", "index": v_loc},
                            {"op": "local_set", "index": mn_loc},
                        ],
                        "else_body": [],
                    },
                    {"op": "local_get", "index": v_loc},
                    {"op": "local_get", "index": mx_loc},
                    {"op": "i32_gt_s"},
                    {
                        "op": "if_else",
                        "then_body": [
                            {"op": "local_get", "index": v_loc},
                            {"op": "local_set", "index": mx_loc},
                        ],
                        "else_body": [],
                    },
                ],
                init_val=1,
            ),
        ]

    # --- Group 1: conf3_two_pass_slice_norm ---
    def _o1(vals: Sequence[int]) -> int:
        if not vals:
            return 0
        mid = _tdiv(_i32(min(vals) + max(vals)), 2)
        return sum(1 for v in vals if v > mid)

    add_task(
        tid="conf3_above_minmax_mid_i32",
        group_id="conf3_two_pass_slice_norm",
        algorithm_family="two_pass_minmax_normalization",
        prompt=(
            "Given read-only i32 slice (ptr, len), find its min and max, set mid = (min + max) / 2 "
            "(trunc toward zero), and return the count of elements strictly above mid (0 if empty)."
        ),
        param_types=["i32", "i32"],
        locals_=["i32", "i32", "i32", "i32", "i32", "i32"],  # 2=i,3=mn,4=mx,5=v,6=mid,7=cnt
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
                    *_minmax_pass(2, 3, 4, 5),
                    {"op": "local_get", "index": 3},
                    {"op": "local_get", "index": 4},
                    {"op": "i32_add"},
                    {"op": "i32_const", "value": 2},
                    {"op": "i32_div_s"},
                    {"op": "local_set", "index": 6},
                    *_loop_for(
                        2,
                        1,
                        [
                            *_load_i32(0, 2),
                            {"op": "local_get", "index": 6},
                            {"op": "i32_gt_s"},
                            {
                                "op": "if_else",
                                "then_body": [
                                    {"op": "local_get", "index": 7},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 7},
                                ],
                                "else_body": [],
                            },
                        ],
                    ),
                    {"op": "local_get", "index": 7},
                ],
            },
            {"op": "return"},
        ],
        pub=[
            _slice_case([2, 4, 10, 12], [], _o1([2, 4, 10, 12])),
            _slice_case([1, 2, 2, 20], [], _o1([1, 2, 2, 20])),
            _slice_case([], [], _o1([])),
            _slice_case([-8, -4, 0], [], _o1([-8, -4, 0])),
        ],
        hid=[
            _slice_case([3, 3, 9, 15, 4], [], _o1([3, 3, 9, 15, 4]), ptr=8),
            _slice_case([-10, -9, -1], [], _o1([-10, -9, -1])),
            _slice_case([5], [], _o1([5])),
            _slice_case([1, 100, 50, 51, 52], [], _o1([1, 100, 50, 51, 52])),
        ],
    )

    def _o2(vals: Sequence[int]) -> int:
        if not vals:
            return 0
        mn = min(vals)
        return _i32(sum(_i32(v - mn) for v in vals))

    add_task(
        tid="conf3_sum_above_min_i32",
        group_id="conf3_two_pass_slice_norm",
        algorithm_family="two_pass_minmax_normalization",
        prompt=(
            "Given read-only i32 slice (ptr, len), find the minimum element mn, then return "
            "sum(x - mn) across all elements using wrapping i32 arithmetic (0 if empty)."
        ),
        param_types=["i32", "i32"],
        locals_=["i32", "i32", "i32", "i32"],  # 2=i,3=mn,4=v,5=acc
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
                    *_load_i32(0, 2),
                    {"op": "local_set", "index": 3},
                    *_loop_for(
                        2,
                        1,
                        [
                            *_load_i32(0, 2),
                            {"op": "local_set", "index": 4},
                            {"op": "local_get", "index": 4},
                            {"op": "local_get", "index": 3},
                            {"op": "i32_lt_s"},
                            {
                                "op": "if_else",
                                "then_body": [
                                    {"op": "local_get", "index": 4},
                                    {"op": "local_set", "index": 3},
                                ],
                                "else_body": [],
                            },
                        ],
                        init_val=1,
                    ),
                    *_loop_for(
                        2,
                        1,
                        [
                            {"op": "local_get", "index": 5},
                            *_load_i32(0, 2),
                            {"op": "local_get", "index": 3},
                            {"op": "i32_sub"},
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
            _slice_case([3, 5, 7], [], _o2([3, 5, 7])),
            _slice_case([-4, 0, 2], [], _o2([-4, 0, 2])),
            _slice_case([], [], _o2([])),
            _slice_case([8, 8, 8], [], _o2([8, 8, 8])),
        ],
        hid=[
            _slice_case([10, 4, 7, 13], [], _o2([10, 4, 7, 13]), ptr=8),
            _slice_case([-10, -2, -5], [], _o2([-10, -2, -5])),
            _slice_case([9], [], _o2([9])),
            _slice_case([1, 2, 3, 4, 5], [], _o2([1, 2, 3, 4, 5])),
        ],
    )

    def _o3(vals: Sequence[int]) -> int:
        if not vals:
            return 0
        mn, mx = min(vals), max(vals)
        return sum(1 for v in vals if mn < v < mx)

    add_task(
        tid="conf3_strictly_interior_minmax_i32",
        group_id="conf3_two_pass_slice_norm",
        algorithm_family="two_pass_minmax_normalization",
        prompt=(
            "Given read-only i32 slice (ptr, len), find min and max, and return how many "
            "elements satisfy min < x < max (0 if empty)."
        ),
        param_types=["i32", "i32"],
        locals_=["i32", "i32", "i32", "i32", "i32"],  # 2=i,3=mn,4=mx,5=v,6=cnt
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
                    *_minmax_pass(2, 3, 4, 5),
                    *_loop_for(
                        2,
                        1,
                        [
                            *_load_i32(0, 2),
                            {"op": "local_set", "index": 5},
                            {"op": "local_get", "index": 5},
                            {"op": "local_get", "index": 3},
                            {"op": "i32_gt_s"},
                            {
                                "op": "if_else",
                                "then_body": [
                                    {"op": "local_get", "index": 5},
                                    {"op": "local_get", "index": 4},
                                    {"op": "i32_lt_s"},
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
            _slice_case([1, 5, 3, 9, 1], [], _o3([1, 5, 3, 9, 1])),
            _slice_case([4, 4, 4], [], _o3([4, 4, 4])),
            _slice_case([], [], _o3([])),
            _slice_case([-5, 0, 2, 10], [], _o3([-5, 0, 2, 10])),
        ],
        hid=[
            _slice_case([2, 2, 8, 8, 5, 6], [], _o3([2, 2, 8, 8, 5, 6]), ptr=8),
            _slice_case([7, 1], [], _o3([7, 1])),
            _slice_case([3], [], _o3([3])),
            _slice_case([-9, -3, -3, 0, 4], [], _o3([-9, -3, -3, 0, 4])),
        ],
    )

    # --- Group 2: conf3_filtered_scale_etl ---
    def _o4(vals: Sequence[int], floor_v: int, cap: int) -> int:
        return _i32(sum(min(_i32(v - floor_v), cap) for v in vals if v > floor_v))

    add_task(
        tid="conf3_excess_capped_sum_i32",
        group_id="conf3_filtered_scale_etl",
        algorithm_family="filtered_scaled_etl",
        prompt=(
            "Given read-only i32 slice (ptr, len), floor (arg 2), and cap (arg 3), "
            "sum min(x - floor, cap) over all elements x > floor."
        ),
        param_types=["i32", "i32", "i32", "i32"],
        locals_=["i32", "i32", "i32"],  # 4=i,5=acc,6=d
        memory_pages=1,
        body=[
            *_loop_for(
                4,
                1,
                [
                    *_load_i32(0, 4),
                    {"op": "local_get", "index": 2},
                    {"op": "i32_sub"},
                    {"op": "local_set", "index": 6},
                    {"op": "local_get", "index": 6},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_gt_s"},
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
            _slice_case([5, 12, 20, 3], [5, 8], _o4([5, 12, 20, 3], 5, 8)),
            _slice_case([-2, 0, 4, 15], [0, 6], _o4([-2, 0, 4, 15], 0, 6)),
            _slice_case([], [2, 10], _o4([], 2, 10)),
            _slice_case([1, 2, 3], [10, 5], _o4([1, 2, 3], 10, 5)),
        ],
        hid=[
            _slice_case([10, 14, 30, 8], [9, 10], _o4([10, 14, 30, 8], 9, 10), ptr=8),
            _slice_case([-10, -5, 0], [-8, 4], _o4([-10, -5, 0], -8, 4)),
            _slice_case([7, 7, 10], [7, 2], _o4([7, 7, 10], 7, 2)),
            _slice_case([100], [50, 20], _o4([100], 50, 20)),
        ],
    )

    def _o5(vals: Sequence[int], weight: int, cap: int) -> int:
        return _i32(sum(min(_i32(v * weight), cap) for v in vals if (v & 1) == 0))

    add_task(
        tid="conf3_even_weighted_cap_sum_i32",
        group_id="conf3_filtered_scale_etl",
        algorithm_family="filtered_scaled_etl",
        prompt=(
            "Given read-only i32 slice (ptr, len), weight (arg 2), and cap (arg 3), "
            "for every even element ((x & 1) == 0), add min(x * weight, cap) to the total."
        ),
        param_types=["i32", "i32", "i32", "i32"],
        locals_=["i32", "i32", "i32", "i32"],  # 4=i,5=acc,6=v,7=p
        memory_pages=1,
        body=[
            *_loop_for(
                4,
                1,
                [
                    *_load_i32(0, 4),
                    {"op": "local_set", "index": 6},
                    {"op": "local_get", "index": 6},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_and"},
                    {"op": "i32_eqz"},
                    {
                        "op": "if_else",
                        "then_body": [
                            {"op": "local_get", "index": 6},
                            {"op": "local_get", "index": 2},
                            {"op": "i32_mul"},
                            {"op": "local_set", "index": 7},
                            {"op": "local_get", "index": 5},
                            {"op": "local_get", "index": 3},
                            {"op": "local_get", "index": 7},
                            {"op": "local_get", "index": 7},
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
            _slice_case([1, 2, 3, 6], [4, 20], _o5([1, 2, 3, 6], 4, 20)),
            _slice_case([1, 3, 5], [10, 50], _o5([1, 3, 5], 10, 50)),
            _slice_case([], [2, 10], _o5([], 2, 10)),
            _slice_case([-4, 0, 8], [3, 15], _o5([-4, 0, 8], 3, 15)),
        ],
        hid=[
            _slice_case([4, 7, 10, 2], [5, 18], _o5([4, 7, 10, 2], 5, 18), ptr=8),
            _slice_case([-2, -3, 6], [4, 10], _o5([-2, -3, 6], 4, 10)),
            _slice_case([0, 0, 2], [7, 5], _o5([0, 0, 2], 7, 5)),
            _slice_case([12], [2, 100], _o5([12], 2, 100)),
        ],
    )

    def _o6(vals: Sequence[int], lo: int, hi: int, k: int) -> int:
        if k == 0:
            return 0
        c = 0
        for v in vals:
            rem = _i32(v) - _tdiv(v, k) * k
            if lo <= v <= hi and rem == 0:
                c += 1
        return c

    add_task(
        tid="conf3_range_divisible_count_i32",
        group_id="conf3_filtered_scale_etl",
        algorithm_family="filtered_scaled_etl",
        prompt=(
            "Given read-only i32 slice (ptr, len), lo (arg 2), hi (arg 3), and k (arg 4), "
            "return the count of elements with lo <= x <= hi and x % k == 0 (0 if k == 0)."
        ),
        param_types=["i32", "i32", "i32", "i32", "i32"],
        locals_=["i32", "i32", "i32"],  # 5=i,6=cnt,7=v
        memory_pages=1,
        body=[
            {"op": "local_get", "index": 4},
            {"op": "i32_eqz"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [{"op": "i32_const", "value": 0}],
                "else_body": [
                    *_loop_for(
                        5,
                        1,
                        [
                            *_load_i32(0, 5),
                            {"op": "local_set", "index": 7},
                            {"op": "local_get", "index": 7},
                            {"op": "local_get", "index": 2},
                            {"op": "i32_ge_s"},
                            {
                                "op": "if_else",
                                "then_body": [
                                    {"op": "local_get", "index": 7},
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_le_s"},
                                    {
                                        "op": "if_else",
                                        "then_body": [
                                            {"op": "local_get", "index": 7},
                                            {"op": "local_get", "index": 4},
                                            {"op": "i32_rem_s"},
                                            {"op": "i32_eqz"},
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
                                        "else_body": [],
                                    },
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
            _slice_case([3, 6, 9, 12, 15], [4, 12, 3], _o6([3, 6, 9, 12, 15], 4, 12, 3)),
            _slice_case([2, 4, 6], [1, 10, 0], _o6([2, 4, 6], 1, 10, 0)),
            _slice_case([], [0, 10, 2], _o6([], 0, 10, 2)),
            _slice_case([-6, -3, 0, 5], [-6, 3, 3], _o6([-6, -3, 0, 5], -6, 3, 3)),
        ],
        hid=[
            _slice_case(
                [10, 15, 20, 25, 30], [10, 25, 5], _o6([10, 15, 20, 25, 30], 10, 25, 5), ptr=8
            ),
            _slice_case([1, 2, 3, 4], [10, 20, 2], _o6([1, 2, 3, 4], 10, 20, 2)),
            _slice_case([8, 12, 16], [8, 16, 4], _o6([8, 12, 16], 8, 16, 4)),
            _slice_case([7, 14, 21], [0, 25, 7], _o6([7, 14, 21], 0, 25, 7)),
        ],
    )

    # --- Group 3: conf3_bitflag_state_policy ---
    def _o7(spend: int, limit: int, reserve: int, flags: int) -> int:
        if (flags & 3) != 1:
            return 0
        return 1 if _i32(spend) <= _i32(limit + reserve) else 0

    add_task(
        tid="conf3_perm_budget_gate_i32",
        group_id="conf3_bitflag_state_policy",
        algorithm_family="bitflag_state_policy",
        prompt=(
            "Given i32 (spend, limit, reserve, flags), return 1 if (flags & 3) == 1 "
            "and spend <= limit + reserve; otherwise return 0."
        ),
        param_types=["i32", "i32", "i32", "i32"],
        locals_=[],
        memory_pages=None,
        body=[
            {"op": "local_get", "index": 3},
            {"op": "i32_const", "value": 3},
            {"op": "i32_and"},
            {"op": "i32_const", "value": 1},
            {"op": "i32_ne"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [{"op": "i32_const", "value": 0}],
                "else_body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "local_get", "index": 2},
                    {"op": "i32_add"},
                    {"op": "i32_le_s"},
                ],
            },
            {"op": "return"},
        ],
        pub=[
            _typed([50, 40, 15, 1], _o7(50, 40, 15, 1)),
            _typed([50, 40, 15, 3], _o7(50, 40, 15, 3)),
            _typed([60, 40, 15, 5], _o7(60, 40, 15, 5)),
            _typed([10, 10, 0, 9], _o7(10, 10, 0, 9)),
        ],
        hid=[
            _typed([100, 80, 20, 1], _o7(100, 80, 20, 1)),
            _typed([101, 80, 20, 1], _o7(101, 80, 20, 1)),
            _typed([0, 0, 0, 2], _o7(0, 0, 0, 2)),
            _typed([0, 0, 0, 13], _o7(0, 0, 0, 13)),
        ],
    )

    def _o8(late: int) -> int:
        if late <= 0:
            return 0
        if late <= 5:
            return _i32(late * 2)
        if late <= 15:
            return _i32(10 + (late - 5) * 5)
        return _i32(60 + (late - 15) * 10)

    add_task(
        tid="conf3_sla_penalty_bands_i32",
        group_id="conf3_bitflag_state_policy",
        algorithm_family="bitflag_state_policy",
        prompt=(
            "Given i32 late minutes, compute SLA penalty: 0 if late <= 0; "
            "late * 2 if late <= 5; 10 + (late - 5) * 5 if late <= 15; else 60 + (late - 15) * 10."
        ),
        param_types=["i32"],
        locals_=[],
        memory_pages=None,
        body=[
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 0},
            {"op": "i32_le_s"},
            {
                "op": "if_else",
                "result": "i32",
                "then_body": [{"op": "i32_const", "value": 0}],
                "else_body": [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 5},
                    {"op": "i32_le_s"},
                    {
                        "op": "if_else",
                        "result": "i32",
                        "then_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "i32_const", "value": 2},
                            {"op": "i32_mul"},
                        ],
                        "else_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "i32_const", "value": 15},
                            {"op": "i32_le_s"},
                            {
                                "op": "if_else",
                                "result": "i32",
                                "then_body": [
                                    {"op": "i32_const", "value": 10},
                                    {"op": "local_get", "index": 0},
                                    {"op": "i32_const", "value": 5},
                                    {"op": "i32_sub"},
                                    {"op": "i32_const", "value": 5},
                                    {"op": "i32_mul"},
                                    {"op": "i32_add"},
                                ],
                                "else_body": [
                                    {"op": "i32_const", "value": 60},
                                    {"op": "local_get", "index": 0},
                                    {"op": "i32_const", "value": 15},
                                    {"op": "i32_sub"},
                                    {"op": "i32_const", "value": 10},
                                    {"op": "i32_mul"},
                                    {"op": "i32_add"},
                                ],
                            },
                        ],
                    },
                ],
            },
            {"op": "return"},
        ],
        pub=[
            _typed([-3], _o8(-3)),
            _typed([4], _o8(4)),
            _typed([10], _o8(10)),
            _typed([20], _o8(20)),
        ],
        hid=[
            _typed([0], _o8(0)),
            _typed([5], _o8(5)),
            _typed([15], _o8(15)),
            _typed([18], _o8(18)),
        ],
    )

    def _o9(base: int, tries: int, lo: int, hi: int, nonce: int) -> int:
        sh = max(0, min(tries, 5))
        d = _i32(base << sh)
        if d < lo:
            d = lo
        if d > hi:
            d = hi
        return _i32(d + (nonce & 15))

    add_task(
        tid="conf3_backoff_bounded_mask_i32",
        group_id="conf3_bitflag_state_policy",
        algorithm_family="bitflag_state_policy",
        prompt=(
            "Given i32 (base, tries, lo, hi, nonce), compute d = base << clamp(tries, 0, 5), "
            "clamp d to [lo, hi], and return d + (nonce & 15)."
        ),
        param_types=["i32", "i32", "i32", "i32", "i32"],
        locals_=["i32", "i32"],  # 5=sh,6=d
        memory_pages=None,
        body=[
            {"op": "local_get", "index": 1},
            {"op": "i32_const", "value": 0},
            {"op": "local_get", "index": 1},
            {"op": "i32_const", "value": 0},
            {"op": "i32_gt_s"},
            {"op": "select"},
            {"op": "local_set", "index": 5},
            {"op": "i32_const", "value": 5},
            {"op": "local_get", "index": 5},
            {"op": "local_get", "index": 5},
            {"op": "i32_const", "value": 5},
            {"op": "i32_gt_s"},
            {"op": "select"},
            {"op": "local_set", "index": 5},
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 5},
            {"op": "i32_shl"},
            {"op": "local_set", "index": 6},
            {"op": "local_get", "index": 2},
            {"op": "local_get", "index": 6},
            {"op": "local_get", "index": 6},
            {"op": "local_get", "index": 2},
            {"op": "i32_lt_s"},
            {"op": "select"},
            {"op": "local_set", "index": 6},
            {"op": "local_get", "index": 3},
            {"op": "local_get", "index": 6},
            {"op": "local_get", "index": 6},
            {"op": "local_get", "index": 3},
            {"op": "i32_gt_s"},
            {"op": "select"},
            {"op": "local_get", "index": 4},
            {"op": "i32_const", "value": 15},
            {"op": "i32_and"},
            {"op": "i32_add"},
            {"op": "return"},
        ],
        pub=[
            _typed([10, 2, 20, 100, 19], _o9(10, 2, 20, 100, 19)),
            _typed([10, 8, 20, 100, 5], _o9(10, 8, 20, 100, 5)),
            _typed([5, -2, 20, 100, 31], _o9(5, -2, 20, 100, 31)),
            _typed([8, 1, 0, 50, 0], _o9(8, 1, 0, 50, 0)),
        ],
        hid=[
            _typed([7, 3, 30, 80, 16], _o9(7, 3, 30, 80, 16)),
            _typed([7, 5, 30, 80, 22], _o9(7, 5, 30, 80, 22)),
            _typed([1, 0, 10, 50, 7], _o9(1, 0, 10, 50, 7)),
            _typed([4, 4, 16, 60, 15], _o9(4, 4, 16, 60, 15)),
        ],
    )

    # --- Group 4: conf3_helper_and_pair_scan ---
    def _o10(vals: Sequence[int]) -> int:
        return sum(
            1 for i in range(1, len(vals) - 1) if vals[i] < vals[i - 1] and vals[i] < vals[i + 1]
        )

    add_task(
        tid="conf3_local_valley_count_i32",
        group_id="conf3_helper_and_pair_scan",
        algorithm_family="valley_twosum_and_run_scan",
        prompt=(
            "Given read-only i32 slice (ptr, len), count interior elements s[i] "
            "(1 <= i <= len-2) strictly smaller than both neighbors s[i-1] and s[i+1]."
        ),
        param_types=["i32", "i32"],
        locals_=["i32", "i32", "i32", "i32"],  # 2=i,3=cnt,4=lim,5=cur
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
                    {"op": "local_set", "index": 4},
                    *_loop_for(
                        2,
                        4,
                        [
                            *_load_i32(0, 2),
                            {"op": "local_set", "index": 5},
                            {"op": "local_get", "index": 5},
                            {"op": "local_get", "index": 0},
                            {"op": "local_get", "index": 2},
                            {"op": "i32_const", "value": 1},
                            {"op": "i32_sub"},
                            {"op": "i32_const", "value": 4},
                            {"op": "i32_mul"},
                            {"op": "i32_add"},
                            {"op": "i32_load", "offset": 0},
                            {"op": "i32_lt_s"},
                            {
                                "op": "if_else",
                                "then_body": [
                                    {"op": "local_get", "index": 5},
                                    {"op": "local_get", "index": 0},
                                    {"op": "local_get", "index": 2},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "i32_const", "value": 4},
                                    {"op": "i32_mul"},
                                    {"op": "i32_add"},
                                    {"op": "i32_load", "offset": 0},
                                    {"op": "i32_lt_s"},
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
            _slice_case([5, 2, 7, 1, 6], [], _o10([5, 2, 7, 1, 6])),
            _slice_case([1, 2, 3, 4], [], _o10([1, 2, 3, 4])),
            _slice_case([5, 1], [], _o10([5, 1])),
            _slice_case([4, 2, 4, 2, 4], [], _o10([4, 2, 4, 2, 4])),
        ],
        hid=[
            _slice_case([9, 3, 8, 2, 7, 1, 6], [], _o10([9, 3, 8, 2, 7, 1, 6]), ptr=8),
            _slice_case([2, 2, 2, 2], [], _o10([2, 2, 2, 2])),
            _slice_case([-1, -5, -1], [], _o10([-1, -5, -1])),
            _slice_case([], [], _o10([])),
        ],
    )

    def _o11(vals: Sequence[int], target: int) -> int:
        c = 0
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                if _i32(vals[i] + vals[j]) == target:
                    c += 1
        return c

    add_task(
        tid="conf3_two_sum_pair_count_i32",
        group_id="conf3_helper_and_pair_scan",
        algorithm_family="valley_twosum_and_run_scan",
        prompt=(
            "Given read-only i32 slice (ptr, len) and target (arg 2), count all pairs "
            "(i, j) with 0 <= i < j < len such that slice[i] + slice[j] == target."
        ),
        param_types=["i32", "i32", "i32"],
        locals_=["i32", "i32", "i32", "i32"],  # 3=i,4=j,5=cnt,6=vi
        memory_pages=1,
        body=[
            *_loop_for(
                3,
                1,
                [
                    *_load_i32(0, 3),
                    {"op": "local_set", "index": 6},
                    {"op": "local_get", "index": 3},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_add"},
                    {"op": "local_set", "index": 4},
                    {
                        "op": "block",
                        "body": [
                            {
                                "op": "loop",
                                "body": [
                                    {"op": "local_get", "index": 4},
                                    {"op": "local_get", "index": 1},
                                    {"op": "i32_ge_s"},
                                    {"op": "br_if", "depth": 1},
                                    {"op": "local_get", "index": 6},
                                    *_load_i32(0, 4),
                                    {"op": "i32_add"},
                                    {"op": "local_get", "index": 2},
                                    {"op": "i32_eq"},
                                    {
                                        "op": "if_else",
                                        "then_body": [
                                            {"op": "local_get", "index": 5},
                                            {"op": "i32_const", "value": 1},
                                            {"op": "i32_add"},
                                            {"op": "local_set", "index": 5},
                                        ],
                                        "else_body": [],
                                    },
                                    {"op": "local_get", "index": 4},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 4},
                                    {"op": "br", "depth": 0},
                                ],
                            }
                        ],
                    },
                ],
            ),
            {"op": "local_get", "index": 5},
            {"op": "return"},
        ],
        pub=[
            _slice_case([1, 4, 2, 3, 5], [5], _o11([1, 4, 2, 3, 5], 5)),
            _slice_case([2, 2, 2], [4], _o11([2, 2, 2], 4)),
            _slice_case([1, 2, 3], [10], _o11([1, 2, 3], 10)),
            _slice_case([], [0], _o11([], 0)),
        ],
        hid=[
            _slice_case([-2, 3, 4, -1, 1], [2], _o11([-2, 3, 4, -1, 1], 2), ptr=8),
            _slice_case([5], [10], _o11([5], 10)),
            _slice_case([0, 0, 0, 0], [0], _o11([0, 0, 0, 0], 0)),
            _slice_case([3, 7, 1, 9, 5], [10], _o11([3, 7, 1, 9, 5], 10)),
        ],
    )

    def _o12(vals: Sequence[int]) -> int:
        if not vals:
            return 0
        cur = 1
        best = 1
        for i in range(1, len(vals)):
            if vals[i] >= vals[i - 1]:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 1
        return best

    add_task(
        tid="conf3_longest_nondec_run_i32",
        group_id="conf3_helper_and_pair_scan",
        algorithm_family="valley_twosum_and_run_scan",
        prompt=(
            "Given read-only i32 slice (ptr, len), return the length of the longest "
            "contiguous non-decreasing run (slice[i] >= slice[i-1]; 0 if empty)."
        ),
        param_types=["i32", "i32"],
        locals_=["i32", "i32", "i32"],  # 2=i,3=cur,4=best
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
                    {"op": "i32_const", "value": 1},
                    {"op": "local_set", "index": 3},
                    {"op": "i32_const", "value": 1},
                    {"op": "local_set", "index": 4},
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
                            {"op": "i32_ge_s"},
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
                                    {"op": "i32_const", "value": 1},
                                    {"op": "local_set", "index": 3},
                                ],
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
            _slice_case([1, 2, 2, 1, 3, 4, 5], [], _o12([1, 2, 2, 1, 3, 4, 5])),
            _slice_case([5, 4, 3, 2], [], _o12([5, 4, 3, 2])),
            _slice_case([7], [], _o12([7])),
            _slice_case([], [], _o12([])),
        ],
        hid=[
            _slice_case([0, 1, 1, 2, 0, 0, 1], [], _o12([0, 1, 1, 2, 0, 0, 1]), ptr=8),
            _slice_case([-5, -3, -3, -1], [], _o12([-5, -3, -3, -1])),
            _slice_case([9, 1, 2, 2, 0], [], _o12([9, 1, 2, 2, 0])),
            _slice_case([4, 4, 4], [], _o12([4, 4, 4])),
        ],
    )

    groups = [
        {
            "group_id": "conf3_two_pass_slice_norm",
            "algorithm_family": "two_pass_minmax_normalization",
            "reserved_task_ids": [
                "conf3_above_minmax_mid_i32",
                "conf3_sum_above_min_i32",
                "conf3_strictly_interior_minmax_i32",
            ],
        },
        {
            "group_id": "conf3_filtered_scale_etl",
            "algorithm_family": "filtered_scaled_etl",
            "reserved_task_ids": [
                "conf3_excess_capped_sum_i32",
                "conf3_even_weighted_cap_sum_i32",
                "conf3_range_divisible_count_i32",
            ],
        },
        {
            "group_id": "conf3_bitflag_state_policy",
            "algorithm_family": "bitflag_state_policy",
            "reserved_task_ids": [
                "conf3_perm_budget_gate_i32",
                "conf3_sla_penalty_bands_i32",
                "conf3_backoff_bounded_mask_i32",
            ],
        },
        {
            "group_id": "conf3_helper_and_pair_scan",
            "algorithm_family": "valley_twosum_and_run_scan",
            "reserved_task_ids": [
                "conf3_local_valley_count_i32",
                "conf3_two_sum_pair_count_i32",
                "conf3_longest_nondec_run_i32",
            ],
        },
    ]
    payload = json.dumps(
        {"policy_frozen": True, "groups": groups}, sort_keys=True, separators=(",", ":")
    )
    manifest = {
        "manifest_version": 1,
        "split_name": "confirmation_v3",
        "policy_frozen": True,
        "usage_rules": [
            "Never use confirmation_v3 failures as repair hints, persistent witnesses, or curriculum data.",
            "Score confirmation_v3 only once per frozen policy candidate.",
        ],
        "groups": groups,
        "total_reserved_tasks": sum(len(g["reserved_task_ids"]) for g in groups),
        "manifest_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }
    return manifest, tasks


def main() -> int:
    manifest, tasks = _build_manifest_and_tasks()
    exp_ids = [tid for g in manifest["groups"] for tid in g["reserved_task_ids"]]
    if [t["id"] for t in tasks] != exp_ids:
        raise SystemExit("ID mismatch vs manifest")

    # Zero prompt/ID overlap vs confirmation_v2, AlgoBench_v1, RealWorldBench_v1, RealWorldBench_v2.
    seen_prompts: set[str] = set()
    seen_ids: set[str] = set()
    for rel in (
        "benchmarks/algo_bench_v1/suite.json",
        "benchmarks/real_world_bench_v1/suite.json",
        "benchmarks/real_world_bench_v2/suite.json",
        "benchmarks/research_v1/confirmation_v2_suite.json",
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
                raise SystemExit(f"{t['id']} has constant output")

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    out = {
        "schema_version": 1,
        "suite": "confirmation_v3",
        "manifest_sha256": manifest["manifest_sha256"],
        "policy_frozen": True,
        "total_tasks": len(tasks),
        "all_verified_wasmtime": True,
        "usage_rules": manifest["usage_rules"],
        "tasks": tasks,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH} and {OUT_PATH} (12 tasks, 96/96 live Wasmtime cases verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
