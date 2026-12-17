#!/usr/bin/env python3
"""Frozen RepairBench v1 builder and evaluator for typed structural, constant, and CEGIS repair."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from vectorcompiler import ManifoldClient, ManifoldError  # noqa: E402

DEFAULT_SUITE_PATH = ROOT / "benchmarks" / "repair_bench_v1" / "suite.json"


def _mod(
    params: list[str],
    result: str,
    body: list[dict[str, Any]],
    *,
    memory_pages: int | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "program_ir_version": 2,
        "export_name": "run",
        "func": {
            "sig": {"params": params, "results": [result]},
            "locals": [],
            "body": body,
        },
    }
    if memory_pages is not None:
        out["memory_pages"] = memory_pages
    return out


def _mem_i32_hex(vals: tuple[int, int, int, int]) -> str:
    return (b"".join(struct.pack("<i", v) for v in vals) + b"\x00" * 48).hex()


def _mem_f32_hex(vals: tuple[float, float, float, float]) -> str:
    return (b"".join(struct.pack("<f", v) for v in vals) + b"\x00" * 48).hex()


def _s(ty: str, val: Any) -> dict[str, Any]:
    return {"type": ty, "value": val}


def _scalar_matches(got: dict[str, Any], want: dict[str, Any]) -> bool:
    if got.get("type") != want.get("type"):
        return False
    if want["type"] in ("i32", "i64"):
        return int(got["value"]) == int(want["value"])
    gf, wf = float(got["value"]), float(want["value"])
    if math.isnan(wf):
        return math.isnan(gf)
    return abs(gf - wf) <= 1e-5


def _raw_tasks() -> list[dict[str, Any]]:
    return [
        # 1. i32 arbitrary constants: 7*x + 13
        {
            "id": "rep_01_i32_affine_const",
            "bug_kind": "i32_two_constants",
            "category": "i32_core",
            "ref_ir": _mod(
                ["i32"],
                "i32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 7},
                    {"op": "i32_mul"},
                    {"op": "i32_const", "value": 13},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["i32"],
                "i32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_mul"},
                    {"op": "i32_const", "value": 2},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [[{"type": "i32", "value": v}] for v in (0, 1, -3, 10)],
            "hidden_inputs": [[{"type": "i32", "value": v}] for v in (-42, 7, 100, -1)],
        },
        # 2. i32 signed vs unsigned right shift: (x >>> 1)
        {
            "id": "rep_02_i32_unsigned_shr",
            "bug_kind": "i32_shr_s_vs_shr_u",
            "category": "i32_core",
            "ref_ir": _mod(
                ["i32"],
                "i32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_shr_u"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["i32"],
                "i32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_shr_s"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [[{"type": "i32", "value": v}] for v in (-1, 0, 8, -16)],
            "hidden_inputs": [[{"type": "i32", "value": v}] for v in (-(1 << 31), -7, 42, 255)],
        },
        # 3. i32 min via select polarity swap
        {
            "id": "rep_03_i32_min_select_flip",
            "bug_kind": "select_polarity_swap",
            "category": "i32_core",
            "ref_ir": _mod(
                ["i32", "i32"],
                "i32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_lt_s"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["i32", "i32"],
                "i32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_gt_s"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [
                [_s("i32", -5), _s("i32", 3)],
                [_s("i32", 12), _s("i32", 4)],
                [_s("i32", 0), _s("i32", 0)],
                [_s("i32", -9), _s("i32", -20)],
            ],
            "hidden_inputs": [
                [_s("i32", 100), _s("i32", -100)],
                [_s("i32", -(1 << 31)), _s("i32", 7)],
                [_s("i32", 42), _s("i32", 42)],
            ],
        },
        # 4. i32 wrong bitwise op: (a ^ 15) & b
        {
            "id": "rep_04_i32_mask_xor_bug",
            "bug_kind": "bitwise_op_swap",
            "category": "i32_core",
            "ref_ir": _mod(
                ["i32", "i32"],
                "i32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 15},
                    {"op": "i32_xor"},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_and"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["i32", "i32"],
                "i32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 15},
                    {"op": "i32_or"},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_and"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [
                [_s("i32", 0), _s("i32", 255)],
                [_s("i32", 15), _s("i32", 255)],
                [_s("i32", 10), _s("i32", 7)],
                [_s("i32", -3), _s("i32", 31)],
            ],
            "hidden_inputs": [
                [_s("i32", 42), _s("i32", 127)],
                [_s("i32", -1), _s("i32", -1)],
                [_s("i32", 100), _s("i32", 0)],
            ],
        },
        # 5. i32 -> i64 widening overflow bug: (a as i64) + (b as i64)
        {
            "id": "rep_05_i64_widen_sum_overflow",
            "bug_kind": "widen_overflow_bug",
            "category": "typed_i64",
            "ref_ir": _mod(
                ["i32", "i32"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i64_extend_i32_s"},
                    {"op": "local_get", "index": 1},
                    {"op": "i64_extend_i32_s"},
                    {"op": "i64_add"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["i32", "i32"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_add"},
                    {"op": "i64_extend_i32_s"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [
                [_s("i32", -5), _s("i32", 12)],
                [_s("i32", 2_000_000_000), _s("i32", 1_000_000_000)],
                [_s("i32", 0), _s("i32", 4)],
                [_s("i32", -2_000_000_000), _s("i32", -1_000_000_000)],
            ],
            "hidden_inputs": [
                [_s("i32", 2_000_000_000), _s("i32", 2_000_000_000)],
                [_s("i32", (1 << 31) - 1), _s("i32", 1)],
                [_s("i32", -(1 << 31)), _s("i32", -1)],
            ],
        },
        # 6. i32 -> i64 widening mul overflow bug: (a as i64) * (b as i64)
        {
            "id": "rep_06_i64_widen_mul_overflow",
            "bug_kind": "widen_overflow_bug",
            "category": "typed_i64",
            "ref_ir": _mod(
                ["i32", "i32"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i64_extend_i32_s"},
                    {"op": "local_get", "index": 1},
                    {"op": "i64_extend_i32_s"},
                    {"op": "i64_mul"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["i32", "i32"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_mul"},
                    {"op": "i64_extend_i32_s"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [
                [_s("i32", 3), _s("i32", -4)],
                [_s("i32", 100_000), _s("i32", 100_000)],
                [_s("i32", 0), _s("i32", 42)],
                [_s("i32", -50_000), _s("i32", 50_000)],
            ],
            "hidden_inputs": [
                [_s("i32", 1_000_000), _s("i32", 1_000_000)],
                [_s("i32", -100_000), _s("i32", -200_000)],
                [_s("i32", 7), _s("i32", 9)],
            ],
        },
        # 7. i64 max select polarity swap
        {
            "id": "rep_07_i64_max_select_flip",
            "bug_kind": "select_polarity_swap",
            "category": "typed_i64",
            "ref_ir": _mod(
                ["i64", "i64"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i64_gt_s"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["i64", "i64"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i64_lt_s"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [
                [_s("i64", -1024), _s("i64", 7)],
                [_s("i64", 1_000_000_000_000), _s("i64", -1)],
                [_s("i64", 42), _s("i64", 42)],
                [_s("i64", -100), _s("i64", -200)],
            ],
            "hidden_inputs": [
                [_s("i64", 10_000_000_000), _s("i64", 5)],
                [_s("i64", 5), _s("i64", 10_000_000_000)],
                [_s("i64", -1), _s("i64", 0)],
            ],
        },
        # 8. i64 arbitrary affine constants: 5*x + 19
        {
            "id": "rep_08_i64_affine_const",
            "bug_kind": "i64_two_constants",
            "category": "typed_i64",
            "ref_ir": _mod(
                ["i64"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i64_const", "value": 5},
                    {"op": "i64_mul"},
                    {"op": "i64_const", "value": 19},
                    {"op": "i64_add"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["i64"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i64_const", "value": 1},
                    {"op": "i64_mul"},
                    {"op": "i64_const", "value": 0},
                    {"op": "i64_add"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [[_s("i64", v)] for v in (0, 1, -3, 1_000_000_000)],
            "hidden_inputs": [[_s("i64", v)] for v in (-42, 7, 10_000_000_000, -1)],
        },
        # 9. f32 arbitrary affine constants: 0.35*x + 1.25
        {
            "id": "rep_09_f32_affine_const",
            "bug_kind": "f32_two_constants",
            "category": "typed_f32",
            "ref_ir": _mod(
                ["f32"],
                "f32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "f32_const", "value": 0.35},
                    {"op": "f32_mul"},
                    {"op": "f32_const", "value": 1.25},
                    {"op": "f32_add"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["f32"],
                "f32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "f32_const", "value": 1.0},
                    {"op": "f32_mul"},
                    {"op": "f32_const", "value": 0.0},
                    {"op": "f32_add"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [[_s("f32", v)] for v in (-2.0, 0.0, 1.0, 4.0)],
            "hidden_inputs": [[_s("f32", v)] for v in (-6.0, 0.5, 8.0, 10.0)],
        },
        # 10. f32 ReLU polarity swap
        {
            "id": "rep_10_f32_relu_polarity",
            "bug_kind": "f32_cmp_swap",
            "category": "typed_f32",
            "ref_ir": _mod(
                ["f32"],
                "f32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "f32_const", "value": 0.0},
                    {"op": "local_get", "index": 0},
                    {"op": "f32_const", "value": 0.0},
                    {"op": "f32_gt"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["f32"],
                "f32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "f32_const", "value": 0.0},
                    {"op": "local_get", "index": 0},
                    {"op": "f32_const", "value": 0.0},
                    {"op": "f32_lt"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [[_s("f32", v)] for v in (-3.5, 0.0, 1.5, -0.25)],
            "hidden_inputs": [[_s("f32", v)] for v in (6.0, -10.0, 0.25, -1.0)],
        },
        # 11. f32 soft-clip joint op + constant bug: x / (2.0 + abs(x)) vs x / (1.0 + neg(x))
        {
            "id": "rep_11_f32_soft_clip_denom",
            "bug_kind": "f32_op_plus_constant",
            "category": "typed_f32",
            "ref_ir": _mod(
                ["f32"],
                "f32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "f32_const", "value": 2.0},
                    {"op": "local_get", "index": 0},
                    {"op": "f32_abs"},
                    {"op": "f32_add"},
                    {"op": "f32_div"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["f32"],
                "f32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "f32_const", "value": 1.0},
                    {"op": "local_get", "index": 0},
                    {"op": "f32_neg"},
                    {"op": "f32_add"},
                    {"op": "f32_div"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [[_s("f32", v)] for v in (-4.0, 0.0, 2.0, 6.0)],
            "hidden_inputs": [[_s("f32", v)] for v in (-6.0, -0.5, 0.5, 10.0)],
        },
        # 12. f32 diff_sq op bug: (a - b) * (a - b) vs (a + b) * (a - b)
        {
            "id": "rep_12_f32_diff_sq_op",
            "bug_kind": "f32_binary_op_swap",
            "category": "typed_f32",
            "ref_ir": _mod(
                ["f32", "f32"],
                "f32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_sub"},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_sub"},
                    {"op": "f32_mul"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["f32", "f32"],
                "f32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_add"},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_sub"},
                    {"op": "f32_mul"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [
                [_s("f32", -3.5), _s("f32", 1.5)],
                [_s("f32", 6.0), _s("f32", -0.5)],
                [_s("f32", 1.0), _s("f32", 1.0)],
                [_s("f32", 0.0), _s("f32", 2.0)],
            ],
            "hidden_inputs": [
                [_s("f32", -4.0), _s("f32", -1.5)],
                [_s("f32", 3.5), _s("f32", 8.0)],
            ],
        },
        # 13. f32 min_val cmp swap
        {
            "id": "rep_13_f32_min_val_flip",
            "bug_kind": "f32_cmp_swap",
            "category": "typed_f32",
            "ref_ir": _mod(
                ["f32", "f32"],
                "f32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_lt"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["f32", "f32"],
                "f32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_gt"},
                    {"op": "select"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [
                [_s("f32", -3.5), _s("f32", 1.5)],
                [_s("f32", 6.0), _s("f32", -0.5)],
                [_s("f32", 1.0), _s("f32", 1.0)],
                [_s("f32", -0.25), _s("f32", -4.0)],
            ],
            "hidden_inputs": [
                [_s("f32", 0.0), _s("f32", 8.0)],
                [_s("f32", 3.5), _s("f32", 0.25)],
            ],
        },
        # 14. mem i32 load off-by-4
        {
            "id": "rep_14_mem_i32_load_offset",
            "bug_kind": "mem_offset_off_by_4",
            "category": "memory_i32",
            "ref_ir": _mod(
                ["i32", "i32"],
                "i32",
                [
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_load", "offset": 4},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
                memory_pages=1,
            ),
            "buggy_ir": _mod(
                ["i32", "i32"],
                "i32",
                [
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_load", "offset": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
                memory_pages=1,
            ),
            "public_mem": [
                (_mem_i32_hex((2, 3, 5, 7)), [_s("i32", 0), _s("i32", 10)]),
                (_mem_i32_hex((16, -4, 9, 1)), [_s("i32", 0), _s("i32", -2)]),
                (_mem_i32_hex((100, 12, 3, -8)), [_s("i32", 0), _s("i32", 5)]),
            ],
            "hidden_mem": [
                (_mem_i32_hex((7, 42, -13, 1)), [_s("i32", 0), _s("i32", -10)]),
                (_mem_i32_hex((0, 99, 1, 2)), [_s("i32", 0), _s("i32", 1)]),
            ],
        },
        # 15. mem i32 store offset off-by-4
        {
            "id": "rep_15_mem_i32_store_offset",
            "bug_kind": "mem_store_offset",
            "category": "memory_i32",
            "ref_ir": _mod(
                ["i32", "i32"],
                "i32",
                [
                    {"op": "i32_const", "value": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_store", "offset": 4},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_load", "offset": 0},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_load", "offset": 4},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
                memory_pages=1,
            ),
            "buggy_ir": _mod(
                ["i32", "i32"],
                "i32",
                [
                    {"op": "i32_const", "value": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_store", "offset": 0},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_load", "offset": 0},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_load", "offset": 4},
                    {"op": "i32_add"},
                    {"op": "return"},
                ],
                memory_pages=1,
            ),
            "public_mem": [
                (_mem_i32_hex((2, 3, 5, 7)), [_s("i32", 0), _s("i32", 10)]),
                (_mem_i32_hex((16, -4, 9, 1)), [_s("i32", 0), _s("i32", -5)]),
                (_mem_i32_hex((100, 12, 3, -8)), [_s("i32", 0), _s("i32", 4)]),
            ],
            "hidden_mem": [
                (_mem_i32_hex((7, 42, -13, 1)), [_s("i32", 0), _s("i32", 0)]),
                (_mem_i32_hex((11, 22, 33, 44)), [_s("i32", 0), _s("i32", -11)]),
            ],
        },
        # 16. mem f32 load offset off-by-4
        {
            "id": "rep_16_mem_f32_load_offset",
            "bug_kind": "mem_f32_offset",
            "category": "memory_i32",
            "ref_ir": _mod(
                ["i32", "f32"],
                "f32",
                [
                    {"op": "i32_const", "value": 0},
                    {"op": "f32_load", "offset": 4},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_add"},
                    {"op": "return"},
                ],
                memory_pages=1,
            ),
            "buggy_ir": _mod(
                ["i32", "f32"],
                "f32",
                [
                    {"op": "i32_const", "value": 0},
                    {"op": "f32_load", "offset": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_add"},
                    {"op": "return"},
                ],
                memory_pages=1,
            ),
            "public_mem": [
                (_mem_f32_hex((1.5, -0.5, 2.0, 0.25)), [_s("i32", 0), _s("f32", 1.5)]),
                (_mem_f32_hex((-2.0, 3.5, -0.25, 1.0)), [_s("i32", 0), _s("f32", -0.5)]),
                (_mem_f32_hex((6.0, 1.5, -3.5, 0.5)), [_s("i32", 0), _s("f32", 2.0)]),
            ],
            "hidden_mem": [
                (_mem_f32_hex((0.25, 4.0, -1.5, 0.0)), [_s("i32", 0), _s("f32", -1.0)]),
                (_mem_f32_hex((10.0, -2.5, 1.0, 2.0)), [_s("i32", 0), _s("f32", 5.5)]),
            ],
        },
        # 17. mem f32 EMA step weights: 0.75 * mem[0] + 0.25 * x
        {
            "id": "rep_17_mem_f32_ema_weights",
            "bug_kind": "mem_f32_constants",
            "category": "memory_i32",
            "ref_ir": _mod(
                ["i32", "f32"],
                "f32",
                [
                    {"op": "i32_const", "value": 0},
                    {"op": "f32_load", "offset": 0},
                    {"op": "f32_const", "value": 0.75},
                    {"op": "f32_mul"},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_const", "value": 0.25},
                    {"op": "f32_mul"},
                    {"op": "f32_add"},
                    {"op": "return"},
                ],
                memory_pages=1,
            ),
            "buggy_ir": _mod(
                ["i32", "f32"],
                "f32",
                [
                    {"op": "i32_const", "value": 0},
                    {"op": "f32_load", "offset": 0},
                    {"op": "f32_const", "value": 0.5},
                    {"op": "f32_mul"},
                    {"op": "local_get", "index": 1},
                    {"op": "f32_const", "value": 0.5},
                    {"op": "f32_mul"},
                    {"op": "f32_add"},
                    {"op": "return"},
                ],
                memory_pages=1,
            ),
            "public_mem": [
                (_mem_f32_hex((4.0, 0.0, 0.0, 0.0)), [_s("i32", 0), _s("f32", 0.0)]),
                (_mem_f32_hex((-2.0, 0.0, 0.0, 0.0)), [_s("i32", 0), _s("f32", 6.0)]),
                (_mem_f32_hex((1.0, 0.0, 0.0, 0.0)), [_s("i32", 0), _s("f32", 5.0)]),
            ],
            "hidden_mem": [
                (_mem_f32_hex((8.0, 0.0, 0.0, 0.0)), [_s("i32", 0), _s("f32", -4.0)]),
                (_mem_f32_hex((0.0, 0.0, 0.0, 0.0)), [_s("i32", 0), _s("f32", 12.0)]),
            ],
        },
        # 18. i64 if_else branch swap: if a < b { a - b } else { a + b }
        {
            "id": "rep_18_i64_if_else_branch_swap",
            "bug_kind": "if_else_branch_swap",
            "category": "typed_i64",
            "ref_ir": _mod(
                ["i64", "i64"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i64_lt_s"},
                    {
                        "op": "if_else",
                        "result": "i64",
                        "then_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "local_get", "index": 1},
                            {"op": "i64_sub"},
                        ],
                        "else_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "local_get", "index": 1},
                            {"op": "i64_add"},
                        ],
                    },
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["i64", "i64"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i64_lt_s"},
                    {
                        "op": "if_else",
                        "result": "i64",
                        "then_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "local_get", "index": 1},
                            {"op": "i64_add"},
                        ],
                        "else_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "local_get", "index": 1},
                            {"op": "i64_sub"},
                        ],
                    },
                    {"op": "return"},
                ],
            ),
            "public_inputs": [
                [_s("i64", -5), _s("i64", 10)],
                [_s("i64", 20), _s("i64", 3)],
                [_s("i64", 7), _s("i64", 7)],
                [_s("i64", 0), _s("i64", -4)],
            ],
            "hidden_inputs": [
                [_s("i64", 1_000_000_000_000), _s("i64", 1)],
                [_s("i64", -100), _s("i64", -1)],
            ],
        },
        # 19. Nested if_else op + constant bug: if x > 0 { x * 3 } else { x + 7 }
        {
            "id": "rep_19_i32_if_else_nested_op_const",
            "bug_kind": "nested_if_else_op_plus_const",
            "category": "i32_core",
            "ref_ir": _mod(
                ["i32"],
                "i32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_gt_s"},
                    {
                        "op": "if_else",
                        "result": "i32",
                        "then_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "i32_const", "value": 3},
                            {"op": "i32_mul"},
                        ],
                        "else_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "i32_const", "value": 7},
                            {"op": "i32_add"},
                        ],
                    },
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["i32"],
                "i32",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i32_const", "value": 0},
                    {"op": "i32_gt_s"},
                    {
                        "op": "if_else",
                        "result": "i32",
                        "then_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "i32_const", "value": 3},
                            {"op": "i32_add"},
                        ],
                        "else_body": [
                            {"op": "local_get", "index": 0},
                            {"op": "i32_const", "value": 1},
                            {"op": "i32_add"},
                        ],
                    },
                    {"op": "return"},
                ],
            ),
            "public_inputs": [[_s("i32", v)] for v in (-5, 0, 2, 10)],
            "hidden_inputs": [[_s("i32", v)] for v in (-13, 1, 7, -1)],
        },
        # 20. CEGIS + Repair trap: (a - b) as i64 passes all small public cases, Z3 catches overflow!
        {
            "id": "rep_20_i64_widen_sub_cegis_trap",
            "bug_kind": "cegis_refutes_small_spec_then_repairs",
            "category": "typed_i64",
            "ref_ir": _mod(
                ["i32", "i32"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "i64_extend_i32_s"},
                    {"op": "local_get", "index": 1},
                    {"op": "i64_extend_i32_s"},
                    {"op": "i64_sub"},
                    {"op": "return"},
                ],
            ),
            "buggy_ir": _mod(
                ["i32", "i32"],
                "i64",
                [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "i32_sub"},
                    {"op": "i64_extend_i32_s"},
                    {"op": "return"},
                ],
            ),
            "public_inputs": [
                [_s("i32", -5), _s("i32", 4)],
                [_s("i32", 10), _s("i32", 3)],
                [_s("i32", 0), _s("i32", 0)],
                [_s("i32", -2), _s("i32", -7)],
            ],
            "hidden_inputs": [
                [_s("i32", 2_000_000_000), _s("i32", -2_000_000_000)],
                [_s("i32", -(1 << 31)), _s("i32", 1)],
            ],
        },
    ]


def build_suite(out_path: Path, binary: Path) -> dict[str, Any]:
    tasks: list[dict[str, Any]] = []
    with ManifoldClient(binary=binary) as mc:
        for spec in _raw_tasks():
            ref_ir = spec["ref_ir"]
            pub_cases: list[dict[str, Any]] = []
            hid_cases: list[dict[str, Any]] = []
            if "public_mem" in spec:
                for mem_hex, args in spec["public_mem"]:
                    res = mc.run(ir=ref_ir, typed_args=args, memory_hex=mem_hex)
                    pub_cases.append(
                        {"args": args, "expect": res["result_scalar"], "memory_hex": mem_hex}
                    )
                for mem_hex, args in spec["hidden_mem"]:
                    res = mc.run(ir=ref_ir, typed_args=args, memory_hex=mem_hex)
                    hid_cases.append(
                        {"args": args, "expect": res["result_scalar"], "memory_hex": mem_hex}
                    )
            else:
                for args in spec["public_inputs"]:
                    res = mc.run(ir=ref_ir, typed_args=args)
                    pub_cases.append({"args": args, "expect": res["result_scalar"]})
                for args in spec["hidden_inputs"]:
                    res = mc.run(ir=ref_ir, typed_args=args)
                    hid_cases.append({"args": args, "expect": res["result_scalar"]})

            sig = ref_ir["func"]["sig"]
            tasks.append(
                {
                    "id": spec["id"],
                    "bug_kind": spec["bug_kind"],
                    "category": spec["category"],
                    "param_types": sig["params"],
                    "result_type": sig["results"][0],
                    "memory_pages": ref_ir.get("memory_pages"),
                    "ref_ir": ref_ir,
                    "buggy_ir": spec["buggy_ir"],
                    "public_cases": pub_cases,
                    "hidden_cases": hid_cases,
                }
            )
    suite = {
        "schema_version": 1,
        "name": "RepairBench_v1",
        "task_count": len(tasks),
        "tasks": tasks,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    return suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & evaluate RepairBench v1.")
    parser.add_argument("--build-suite", action="store_true")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE_PATH)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "repair_bench_v1_results.json",
    )
    args = parser.parse_args()

    if args.build_suite:
        s = build_suite(args.suite, args.binary)
        print(f"Built {s['name']} -> {args.suite} (tasks={s['task_count']})")
        return

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    tasks = suite["tasks"]
    outcomes: list[dict[str, Any]] = []
    with ManifoldClient(binary=args.binary) as mc:
        for t in tasks:
            t0 = time.perf_counter()
            try:
                res = mc.synth(
                    typed_cases=t["public_cases"],
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                    memory_pages=t["memory_pages"],
                    candidate_ir=t["buggy_ir"],
                    ref_ir=t["ref_ir"],
                    solver="z3",
                    smc_particles=24,
                    pop_size=32,
                    max_iters=8,
                    seed=42,
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                mod = res.get("module")
                hid_ok = bool(res.get("ok")) and isinstance(mod, dict)
                if hid_ok:
                    for hc in t["hidden_cases"]:
                        r = mc.run(ir=mod, typed_args=hc["args"], memory_hex=hc.get("memory_hex"))
                        if not _scalar_matches(r["result_scalar"], hc["expect"]):
                            hid_ok = False
                            break
                outcomes.append(
                    {
                        "id": t["id"],
                        "bug_kind": t["bug_kind"],
                        "category": t["category"],
                        "solved": bool(res.get("ok")),
                        "hidden_ok": hid_ok,
                        "formal_equivalent": res.get("formal_equivalent"),
                        "link_strategy": res.get("link_strategy"),
                        "cegis_rounds": res.get("cegis_rounds"),
                        "latency_ms": round(lat_ms, 2),
                    }
                )
            except ManifoldError as exc:
                outcomes.append(
                    {
                        "id": t["id"],
                        "bug_kind": t["bug_kind"],
                        "category": t["category"],
                        "solved": False,
                        "hidden_ok": False,
                        "formal_equivalent": False,
                        "link_strategy": "failed",
                        "cegis_rounds": 0,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "error": str(exc),
                    }
                )

    n = len(outcomes)
    solved = sum(1 for o in outcomes if o["solved"])
    hid = sum(1 for o in outcomes if o["hidden_ok"])
    z3 = sum(1 for o in outcomes if o["formal_equivalent"] is True)
    repaired = sum(1 for o in outcomes if o["link_strategy"] == "typed_repair")
    lats = sorted(o["latency_ms"] for o in outcomes)
    report = {
        "schema_version": 1,
        "suite": suite["name"],
        "tasks": n,
        "solved": solved,
        "solve_rate": round(solved / max(n, 1), 4),
        "hidden_pass_count": hid,
        "hidden_pass_rate": round(hid / max(n, 1), 4),
        "formal_z3_proven_count": z3,
        "formal_z3_proven_rate": round(z3 / max(n, 1), 4),
        "typed_repair_count": repaired,
        "median_latency_ms": lats[len(lats) // 2] if lats else 0.0,
        "outcomes": outcomes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"RepairBench v1: solved={solved}/{n} ({report['solve_rate']:.1%}), "
        f"hidden={hid}/{n} ({report['hidden_pass_rate']:.1%}), "
        f"z3_proven={z3}/{n} ({report['formal_z3_proven_rate']:.1%}), "
        f"typed_repair={repaired}, median_ms={report['median_latency_ms']}"
    )
    for o in outcomes:
        if not o["solved"] or not o["hidden_ok"]:
            print("  MISS:", o)


if __name__ == "__main__":
    main()
