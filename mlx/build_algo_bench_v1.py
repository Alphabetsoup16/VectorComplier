#!/usr/bin/env python3
"""Issue #8 (Pillar 3 & 4): Curate and verify 160-task external `AlgoBench_v1` Wasm suite.

Creates `benchmarks/algo_bench_v1/suite.json` across 8 algorithmic families (20 tasks each,
160 total), derived from MBPP / HumanEval / classic systems & array kernels lowered to typed
Program IR v2 (`vocab=105`, `max_tokens=128`, `max_control_depth=4`):
  1. `mbpp_i32_math`        (20): integer math, modulo (`i32_rem_u`), bounds, polynomials
  2. `mbpp_bitwise`         (20): bit manipulation, byte extraction, parity, rotations
  3. `mbpp_i64_f32`         (20): 64-bit integer & IEEE-754 float kernels
  4. `iter_loops_classic`   (20): sums, factorial, pow, Fibonacci, GCD, popcount, isqrt
  5. `multi_loop_long`      (20): strictly >48-token nested loops, prime sieve, digits, DP
  6. `slice_byte_scan`      (20): linear-memory `u8` scans & in-place byte mutations
  7. `slice_i32_i64_algo`   (20): linear-memory `i32`/`i64` scans, 2-ptr dot, prefix sum, sort pass
  8. `compositional_dag`    (20): multi-helper (`call_local`) & host (`call_import`) DAGs/loops

Every task is verified end-to-end through both `MaskOracle` (`TypedStackMaskState`) and live
`manifold run` Wasmtime execution across >=8 public+hidden test cases (including memory readback),
and verified leak-free against all prior benchmark suites.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from eval_typed_v1 import _scalar_matches, canonical_behavior_digest  # noqa: E402
from train_contextual_adapter import build_order_sensitivity_suite  # noqa: E402
from train_typed_v2 import TYPED_NAME_TO_ID  # noqa: E402
from vc_mlx import write_clean_json  # noqa: E402
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402


def _u32(v: int) -> int:
    return v & 0xFFFFFFFF


def _s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def _s64(v: int) -> int:
    v &= 0xFFFFFFFFFFFFFFFF
    return v - 0x10000000000000000 if v >= 0x8000000000000000 else v


def _while(cond_toks: list[str], body_toks: list[str]) -> list[str]:
    """Emit typed Program IR while-loop using depth-1 loop continuation."""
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


def _pack_u8_hex(vals: list[int]) -> str:
    return bytes(v & 0xFF for v in vals).hex()


def _pack_i32_hex(vals: list[int]) -> str:
    return b"".join(struct.pack("<i", _s32(v)) for v in vals).hex()


def _pack_i64_hex(vals: list[int]) -> str:
    return b"".join(struct.pack("<q", _s64(v)) for v in vals).hex()


@dataclass
class TaskSpec:
    tid: str
    family: str
    prompt: str
    param_types: list[str]
    result_type: str
    locals: list[str]
    memory_pages: int | None
    toks: list[str]
    cases: list[dict[str, Any]]
    ref_fn: Callable[[dict[str, Any]], tuple[int | float, str | None]]
    helpers: list[dict[str, Any]] | None = None
    imports: list[dict[str, Any]] | None = None


def _scalar_case(vals: list[tuple[str, int | float]]) -> dict[str, Any]:
    return {"args": [{"type": ty, "value": v} for ty, v in vals], "memory_hex": None}


def _mem_case(vals: list[tuple[str, int | float]], mem_hex: str) -> dict[str, Any]:
    return {"args": [{"type": ty, "value": v} for ty, v in vals], "memory_hex": mem_hex}


def _sig_category(t: TaskSpec) -> tuple[str, int]:
    if t.memory_pages is not None:
        return "memory_i32", 3
    if t.result_type == "i64" or "i64" in t.param_types:
        return "typed_i64", 1
    if t.result_type == "f32" or "f32" in t.param_types:
        return "typed_f32", 2
    if t.locals or "loop_void" in t.toks:
        return "loop_i32", 4
    return "i32_core", 0


# ---------------------------------------------------------------------------
# Family 1: mbpp_i32_math (20 tasks)
# ---------------------------------------------------------------------------
def _build_mbpp_i32_math() -> list[TaskSpec]:
    pts1 = [0, 1, 2, 3, 5, 9, 10, 27]
    spts1 = [-12, -3, -1, 0, 1, 4, 15, 25]
    pts2 = [(7, 3), (10, 4), (-5, 8), (0, 12), (25, 10), (-14, -7), (9, 9), (100, 17)]
    pts3 = [
        (5, 0, 10),
        (-3, 0, 10),
        (15, 2, 8),
        (1, 1, 4),
        (9, 3, 16),
        (-1, 0, 3),
        (0, 2, 5),
        (7, 7, 7),
    ]

    specs: list[TaskSpec] = []

    def add1(
        tid: str,
        prompt: str,
        toks: list[str],
        fn: Any,
        pts: list[int] = pts1,
    ) -> None:
        specs.append(
            TaskSpec(
                tid=f"algo_math_{tid}",
                family="mbpp_i32_math",
                prompt=prompt,
                param_types=["i32"],
                result_type="i32",
                locals=[],
                memory_pages=None,
                toks=toks,
                cases=[_scalar_case([("i32", x)]) for x in pts],
                ref_fn=lambda c, f=fn: (_s32(f(c["args"][0]["value"])), None),
            )
        )

    def add2(tid: str, prompt: str, toks: list[str], fn: Any) -> None:
        specs.append(
            TaskSpec(
                tid=f"algo_math_{tid}",
                family="mbpp_i32_math",
                prompt=prompt,
                param_types=["i32", "i32"],
                result_type="i32",
                locals=[],
                memory_pages=None,
                toks=toks,
                cases=[_scalar_case([("i32", a), ("i32", b)]) for a, b in pts2],
                ref_fn=lambda c, f=fn: (
                    _s32(f(c["args"][0]["value"], c["args"][1]["value"])),
                    None,
                ),
            )
        )

    add1(
        "01_mod3",
        "Return unsigned remainder of 32-bit integer x modulo 3.",
        ["local_get_0", "i32_const_3", "i32_rem_u", "return"],
        lambda x: _u32(x) % 3,
    )
    add1(
        "02_mod10",
        "Return last decimal digit (unsigned x mod 10) for non-negative integer x.",
        ["local_get_0", "i32_const_10", "i32_rem_u", "return"],
        lambda x: _u32(x) % 10,
    )
    add1(
        "03_div_by_3",
        "Return 1 if unsigned integer x is divisible by 3, else 0.",
        ["local_get_0", "i32_const_3", "i32_rem_u", "i32_eqz", "return"],
        lambda x: int((_u32(x) % 3) == 0),
    )
    add1(
        "04_div_by_10",
        "Return 1 if unsigned integer x is a multiple of 10, else 0.",
        ["local_get_0", "i32_const_10", "i32_rem_u", "i32_eqz", "return"],
        lambda x: int((_u32(x) % 10) == 0),
    )
    add1(
        "05_poly_3x2_10",
        "Evaluate polynomial 3 * x * x + 10 on signed integer x.",
        [
            "local_get_0",
            "local_get_0",
            "i32_mul",
            "i32_const_3",
            "i32_mul",
            "i32_const_10",
            "i32_add",
            "return",
        ],
        lambda x: 3 * x * x + 10,
        pts=spts1,
    )
    add1(
        "06_tri_double",
        "Compute x * (x + 1) representing twice the x-th triangular number.",
        ["local_get_0", "local_get_0", "i32_const_1", "i32_add", "i32_mul", "return"],
        lambda x: x * (x + 1),
        pts=spts1,
    )
    add1(
        "07_clamp_0_10",
        "Clamp signed integer x into inclusive range [0, 10].",
        [
            "local_get_0",
            "i32_const_0",
            "local_get_0",
            "i32_const_0",
            "i32_gt_s",
            "select",
            "i32_const_10",
            "local_get_0",
            "i32_const_10",
            "i32_gt_s",
            "i32_eqz",
            "select",
            "return",
        ],
        lambda x: 0 if x < 0 else (10 if x > 10 else x),
        pts=spts1,
    )
    add1(
        "08_signum",
        "Compute mathematical signum of signed integer x returning -1, 0, or 1.",
        [
            "i32_const_1",
            "i32_const_-1",
            "local_get_0",
            "i32_const_0",
            "i32_gt_s",
            "select",
            "i32_const_0",
            "local_get_0",
            "i32_eqz",
            "i32_eqz",
            "select",
            "return",
        ],
        lambda x: 0 if x == 0 else (1 if x > 0 else -1),
        pts=spts1,
    )
    add1(
        "09_round_up4",
        "Round integer x up to the next multiple of 4 via (x + 3) & ~3 arithmetic.",
        [
            "local_get_0",
            "i32_const_3",
            "i32_add",
            "i32_const_-1",
            "i32_const_3",
            "i32_xor",
            "i32_and",
            "return",
        ],
        lambda x: (x + 3) & (~3),
    )
    add1(
        "10_round_down8",
        "Align integer x down to an 8-byte boundary using bitmask (~7).",
        [
            "local_get_0",
            "i32_const_8",
            "i32_const_1",
            "i32_sub",
            "i32_const_-1",
            "i32_xor",
            "i32_and",
            "return",
        ],
        lambda x: x & ~7,
    )
    add1(
        "11_cube_plus_2x",
        "Compute x^3 + 2 * x for signed 32-bit integer x.",
        [
            "local_get_0",
            "local_get_0",
            "i32_mul",
            "local_get_0",
            "i32_mul",
            "local_get_0",
            "i32_const_2",
            "i32_mul",
            "i32_add",
            "return",
        ],
        lambda x: x * x * x + 2 * x,
        pts=spts1,
    )
    add1(
        "12_tens_approx_mod",
        "Return 10 * (x % 3) + (x & 3) for non-negative integer x.",
        [
            "local_get_0",
            "i32_const_3",
            "i32_rem_u",
            "i32_const_10",
            "i32_mul",
            "local_get_0",
            "i32_const_3",
            "i32_and",
            "i32_add",
            "return",
        ],
        lambda x: 10 * (_u32(x) % 3) + (x & 3),
    )
    add2(
        "13_clamp_u32_rem",
        "Compute ((unsigned a) + (unsigned b)) % 10.",
        ["local_get_0", "local_get_1", "i32_add", "i32_const_10", "i32_rem_u", "return"],
        lambda a, b: _u32(a + b) % 10,
    )
    add2(
        "14_dist_sq",
        "Compute squared distance (a - b) * (a - b) for signed integers a and b.",
        [
            "local_get_0",
            "local_get_1",
            "i32_sub",
            "local_get_0",
            "local_get_1",
            "i32_sub",
            "i32_mul",
            "return",
        ],
        lambda a, b: (a - b) * (a - b),
    )
    add2(
        "15_sum_cubes_2",
        "Compute a^3 + b^3 for signed integers a and b.",
        [
            "local_get_0",
            "local_get_0",
            "i32_mul",
            "local_get_0",
            "i32_mul",
            "local_get_1",
            "local_get_1",
            "i32_mul",
            "local_get_1",
            "i32_mul",
            "i32_add",
            "return",
        ],
        lambda a, b: a**3 + b**3,
    )
    add2(
        "16_manh_abs_diff",
        "Compute signed Manhattan distance |a - b| using branchless select.",
        [
            "local_get_0",
            "local_get_1",
            "i32_sub",
            "local_get_1",
            "local_get_0",
            "i32_sub",
            "local_get_0",
            "local_get_1",
            "i32_gt_s",
            "select",
            "return",
        ],
        lambda a, b: abs(a - b),
    )
    add2(
        "17_rem_sum_pair",
        "Return (unsigned a % 3) + (unsigned b % 10).",
        [
            "local_get_0",
            "i32_const_3",
            "i32_rem_u",
            "local_get_1",
            "i32_const_10",
            "i32_rem_u",
            "i32_add",
            "return",
        ],
        lambda a, b: (_u32(a) % 3) + (_u32(b) % 10),
    )
    add2(
        "18_avg_floor_s",
        "Compute average without overflow sum issue via (a >> 1) + (b >> 1) + (a & b & 1).",
        [
            "local_get_0",
            "i32_const_1",
            "i32_shr_s",
            "local_get_1",
            "i32_const_1",
            "i32_shr_s",
            "i32_add",
            "local_get_0",
            "local_get_1",
            "i32_and",
            "i32_const_1",
            "i32_and",
            "i32_add",
            "return",
        ],
        lambda a, b: (a >> 1) + (b >> 1) + (a & b & 1),
    )
    add2(
        "19_piecewise_bonus",
        "Return a * 3 + 10 if a > b else b * 2 - a.",
        [
            "local_get_0",
            "local_get_1",
            "i32_gt_s",
            "if_i32",
            "local_get_0",
            "i32_const_3",
            "i32_mul",
            "i32_const_10",
            "i32_add",
            "else",
            "local_get_1",
            "i32_const_2",
            "i32_mul",
            "local_get_0",
            "i32_sub",
            "end",
            "return",
        ],
        lambda a, b: (a * 3 + 10) if a > b else (b * 2 - a),
    )
    specs.append(
        TaskSpec(
            tid="algo_math_20_clamp3",
            family="mbpp_i32_math",
            prompt="Clamp signed 32-bit x into bounds [lo, hi] given (x, lo, hi).",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locals=[],
            memory_pages=None,
            toks=[
                "local_get_0",
                "local_get_1",
                "i32_lt_s",
                "if_i32",
                "local_get_1",
                "else",
                "local_get_2",
                "local_get_0",
                "local_get_0",
                "local_get_2",
                "i32_gt_s",
                "select",
                "end",
                "return",
            ],
            cases=[_scalar_case([("i32", x), ("i32", lo), ("i32", hi)]) for x, lo, hi in pts3],
            ref_fn=lambda c: (
                _s32(
                    max(
                        c["args"][1]["value"],
                        min(c["args"][2]["value"], c["args"][0]["value"]),
                    )
                ),
                None,
            ),
        )
    )
    return specs


# ---------------------------------------------------------------------------
# Family 2: mbpp_bitwise (20 tasks)
# ---------------------------------------------------------------------------
def _build_mbpp_bitwise() -> list[TaskSpec]:
    u_pts1 = [0, 1, 6, 12, 42, 255, 0x1234, -85]
    k_pts2 = [
        (0b10101, 0),
        (0b10101, 1),
        (0b10101, 2),
        (0xFF, 4),
        (0x1234, 8),
        (0, 3),
        (-1, 5),
        (0x80, 7),
    ]
    specs: list[TaskSpec] = []

    def add1(tid: str, prompt: str, toks: list[str], fn: Any) -> None:
        specs.append(
            TaskSpec(
                tid=f"algo_bit_{tid}",
                family="mbpp_bitwise",
                prompt=prompt,
                param_types=["i32"],
                result_type="i32",
                locals=[],
                memory_pages=None,
                toks=toks,
                cases=[_scalar_case([("i32", x)]) for x in u_pts1],
                ref_fn=lambda c, f=fn: (_s32(f(c["args"][0]["value"])), None),
            )
        )

    def add2(tid: str, prompt: str, toks: list[str], fn: Any, pts: Any = k_pts2) -> None:
        specs.append(
            TaskSpec(
                tid=f"algo_bit_{tid}",
                family="mbpp_bitwise",
                prompt=prompt,
                param_types=["i32", "i32"],
                result_type="i32",
                locals=[],
                memory_pages=None,
                toks=toks,
                cases=[_scalar_case([("i32", a), ("i32", b)]) for a, b in pts],
                ref_fn=lambda c, f=fn: (
                    _s32(f(c["args"][0]["value"], c["args"][1]["value"])),
                    None,
                ),
            )
        )

    add2(
        "01_set_bit_k",
        "Set the k-th bit of 32-bit integer x using x | (1 << k).",
        ["local_get_0", "i32_const_1", "local_get_1", "i32_shl", "i32_or", "return"],
        lambda x, k: x | (1 << (k & 31)),
    )
    add2(
        "02_clear_bit_k",
        "Clear the k-th bit of 32-bit integer x using x & ~(1 << k).",
        [
            "local_get_0",
            "i32_const_1",
            "local_get_1",
            "i32_shl",
            "i32_const_-1",
            "i32_xor",
            "i32_and",
            "return",
        ],
        lambda x, k: x & ~(1 << (k & 31)),
    )
    add2(
        "03_toggle_bit_k",
        "Toggle the k-th bit of 32-bit integer x using x ^ (1 << k).",
        ["local_get_0", "i32_const_1", "local_get_1", "i32_shl", "i32_xor", "return"],
        lambda x, k: x ^ (1 << (k & 31)),
    )
    add2(
        "04_test_bit_k",
        "Extract bit k of integer x as 0 or 1 via ((unsigned x) >> k) & 1.",
        ["local_get_0", "local_get_1", "i32_shr_u", "i32_const_1", "i32_and", "return"],
        lambda x, k: (_u32(x) >> (k & 31)) & 1,
    )
    add1(
        "05_clear_lsb",
        "Clear the lowest set bit of integer x using Kernighan trick x & (x - 1).",
        ["local_get_0", "local_get_0", "i32_const_1", "i32_sub", "i32_and", "return"],
        lambda x: x & (x - 1),
    )
    add1(
        "06_isolate_lsb",
        "Isolate the lowest set 1-bit of x using x & (0 - x).",
        ["local_get_0", "i32_const_0", "local_get_0", "i32_sub", "i32_and", "return"],
        lambda x: x & (-x),
    )
    add1(
        "07_low_byte",
        "Extract the lowest 8 bits of x via x & 255.",
        ["local_get_0", "i32_const_255", "i32_and", "return"],
        lambda x: x & 255,
    )
    add1(
        "08_byte1_extract",
        "Extract byte 1 (bits 8..15) as unsigned byte via ((unsigned x) >> 8) & 255.",
        ["local_get_0", "i32_const_8", "i32_shr_u", "i32_const_255", "i32_and", "return"],
        lambda x: (_u32(x) >> 8) & 255,
    )
    add2(
        "09_pack_two_u8",
        "Pack two low bytes into ((a & 255) << 8) | (b & 255).",
        [
            "local_get_0",
            "i32_const_255",
            "i32_and",
            "i32_const_8",
            "i32_shl",
            "local_get_1",
            "i32_const_255",
            "i32_and",
            "i32_or",
            "return",
        ],
        lambda a, b: ((a & 255) << 8) | (b & 255),
        pts=[
            (0xAB, 0xCD),
            (1, 2),
            (255, 0),
            (0, 255),
            (0x123, 0x456),
            (10, 20),
            (15, 31),
            (128, 64),
        ],
    )
    add1(
        "10_swap_nibbles_u8",
        "Swap high and low 4-bit nibbles of low byte of x.",
        [
            "local_get_0",
            "i32_const_255",
            "i32_and",
            "i32_const_4",
            "i32_shl",
            "local_get_0",
            "i32_const_255",
            "i32_and",
            "i32_const_4",
            "i32_shr_u",
            "i32_or",
            "i32_const_255",
            "i32_and",
            "return",
        ],
        lambda x: (((x & 255) << 4) | ((x & 255) >> 4)) & 255,
    )
    add2(
        "11_rotl_32",
        "Rotate unsigned 32-bit x left by k bits.",
        [
            "local_get_0",
            "local_get_1",
            "i32_shl",
            "local_get_0",
            "i32_const_16",
            "i32_const_2",
            "i32_mul",
            "local_get_1",
            "i32_sub",
            "i32_shr_u",
            "i32_or",
            "return",
        ],
        lambda x, k: _u32(x << (k & 31)) | (_u32(x) >> ((32 - (k & 31)) & 31)),
    )
    add1(
        "12_low3_mask",
        "Extract low 3 bits of integer x (x & 7) using (8 - 1).",
        ["local_get_0", "i32_const_8", "i32_const_1", "i32_sub", "i32_and", "return"],
        lambda x: x & 7,
    )
    add2(
        "13_mask_low_k",
        "Mask integer x to keep only its lowest k bits (x & ((1 << k) - 1)).",
        [
            "local_get_0",
            "i32_const_1",
            "local_get_1",
            "i32_shl",
            "i32_const_1",
            "i32_sub",
            "i32_and",
            "return",
        ],
        lambda x, k: x & ((1 << (k & 31)) - 1),
    )
    add1(
        "14_sign_bit_msb",
        "Extract the most significant sign bit of x as 0 or 1 via ((unsigned x) >> 31).",
        [
            "local_get_0",
            "i32_const_16",
            "i32_const_2",
            "i32_mul",
            "i32_const_1",
            "i32_sub",
            "i32_shr_u",
            "return",
        ],
        lambda x: _u32(x) >> 31,
    )
    add1(
        "15_invert_low_byte",
        "Bitwise-invert only the low 8 bits of x via x ^ 255.",
        ["local_get_0", "i32_const_255", "i32_xor", "return"],
        lambda x: x ^ 255,
    )
    add1(
        "16_clear_low_byte",
        "Zero out the lowest 8 bits of x via x & ~255.",
        ["local_get_0", "i32_const_255", "i32_const_-1", "i32_xor", "i32_and", "return"],
        lambda x: x & ~255,
    )
    add1(
        "17_is_pow2_pos",
        "Return 1 if x > 0 and x is an exact power of two, else 0.",
        [
            "local_get_0",
            "i32_const_0",
            "i32_gt_s",
            "if_i32",
            "local_get_0",
            "local_get_0",
            "i32_const_1",
            "i32_sub",
            "i32_and",
            "i32_eqz",
            "else",
            "i32_const_0",
            "end",
            "return",
        ],
        lambda x: int(x > 0 and (x & (x - 1)) == 0),
    )
    add1(
        "18_trailing_ones_lsb",
        "Set the lowest trailing zero bits to ones using x | (x + 1).",
        ["local_get_0", "local_get_0", "i32_const_1", "i32_add", "i32_or", "return"],
        lambda x: x | (x + 1),
    )
    add1(
        "19_xor_fold_bytes",
        "XOR byte 0 and byte 1 of x masked to unsigned byte.",
        [
            "local_get_0",
            "local_get_0",
            "i32_const_8",
            "i32_shr_u",
            "i32_xor",
            "i32_const_255",
            "i32_and",
            "return",
        ],
        lambda x: (x ^ (_u32(x) >> 8)) & 255,
    )
    specs.append(
        TaskSpec(
            tid="algo_bit_20_mux3",
            family="mbpp_bitwise",
            prompt="Compute bitwise multiplexer ((a & b) | (~a & c)) across three integers (a, b, c).",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locals=[],
            memory_pages=None,
            toks=[
                "local_get_0",
                "local_get_1",
                "i32_and",
                "local_get_0",
                "i32_const_-1",
                "i32_xor",
                "local_get_2",
                "i32_and",
                "i32_or",
                "return",
            ],
            cases=[
                _scalar_case([("i32", a), ("i32", b), ("i32", c)])
                for a, b, c in [
                    (0, 10, 20),
                    (-1, 10, 20),
                    (0xF0, 0xAA, 0x55),
                    (0xFF, 0x12, 0x34),
                    (7, 3, 9),
                    (8, 12, 5),
                    (1, 99, 44),
                    (0x55, 0xF0, 0x0F),
                ]
            ],
            ref_fn=lambda c: (
                _s32(
                    (c["args"][0]["value"] & c["args"][1]["value"])
                    | ((~c["args"][0]["value"]) & c["args"][2]["value"])
                ),
                None,
            ),
        )
    )
    return specs


# ---------------------------------------------------------------------------
# Family 3: mbpp_i64_f32 (20 tasks)
# ---------------------------------------------------------------------------
def _build_mbpp_i64_f32() -> list[TaskSpec]:
    pts_i64_2 = [
        (10, 3),
        (-8, 5),
        (0, -4),
        (100000, 99999),
        (-50, -20),
        (42, 42),
        (7, 15),
        (-3, 19),
    ]
    pts_i64_1 = [0, 1, -1, 5, -12, 1024, -500, 42]
    pts_f32_2 = [
        (3.0, 2.0),
        (-4.0, 1.5),
        (5.5, -2.5),
        (0.0, 4.0),
        (-1.5, -3.5),
        (2.25, 2.25),
        (10.0, 2.0),
        (-0.5, 0.25),
    ]
    pts_f32_1 = [0.0, 1.0, -1.0, 2.5, -3.25, 0.5, -0.5, 10.0]

    specs: list[TaskSpec] = []

    def add_i64_2(tid: str, prompt: str, toks: list[str], fn: Any, res: str = "i64") -> None:
        specs.append(
            TaskSpec(
                tid=f"algo_typed_{tid}",
                family="mbpp_i64_f32",
                prompt=prompt,
                param_types=["i64", "i64"],
                result_type=res,
                locals=[],
                memory_pages=None,
                toks=toks,
                cases=[_scalar_case([("i64", a), ("i64", b)]) for a, b in pts_i64_2],
                ref_fn=lambda c, f=fn, r=res: (
                    (_s32 if r == "i32" else _s64)(f(c["args"][0]["value"], c["args"][1]["value"])),
                    None,
                ),
            )
        )

    def add_f32_2(tid: str, prompt: str, toks: list[str], fn: Any, res: str = "f32") -> None:
        specs.append(
            TaskSpec(
                tid=f"algo_typed_{tid}",
                family="mbpp_i64_f32",
                prompt=prompt,
                param_types=["f32", "f32"],
                result_type=res,
                locals=[],
                memory_pages=None,
                toks=toks,
                cases=[_scalar_case([("f32", a), ("f32", b)]) for a, b in pts_f32_2],
                ref_fn=lambda c, f=fn, r=res: (
                    _s32(f(c["args"][0]["value"], c["args"][1]["value"]))
                    if r == "i32"
                    else float(f(c["args"][0]["value"], c["args"][1]["value"])),
                    None,
                ),
            )
        )

    add_i64_2(
        "01_i64_max",
        "Return maximum of two signed 64-bit integers a and b using comparison.",
        [
            "local_get_0",
            "local_get_1",
            "local_get_0",
            "local_get_1",
            "i64_lt_s",
            "if_i64",
            "drop",
            "else",
            "drop",
            "local_get_0",
            "end",
            "drop",
            "local_get_0",
            "local_get_1",
            "i64_lt_s",
            "if_i64",
            "local_get_1",
            "else",
            "local_get_0",
            "end",
            "return",
        ],
        lambda a, b: max(a, b),
    )
    # Simpler clean i64_max (replace above verbose version)
    specs[-1].toks = [
        "local_get_0",
        "local_get_1",
        "i64_lt_s",
        "if_i64",
        "local_get_1",
        "else",
        "local_get_0",
        "end",
        "return",
    ]
    add_i64_2(
        "02_i64_min",
        "Return minimum of two signed 64-bit integers a and b.",
        [
            "local_get_0",
            "local_get_1",
            "i64_lt_s",
            "if_i64",
            "local_get_0",
            "else",
            "local_get_1",
            "end",
            "return",
        ],
        lambda a, b: min(a, b),
    )
    add_i64_2(
        "03_i64_abs_diff",
        "Compute signed 64-bit absolute difference |a - b|.",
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
            "return",
        ],
        lambda a, b: abs(a - b),
    )
    add_i64_2(
        "04_i64_diff_sq",
        "Compute 64-bit squared difference (a - b) * (a - b).",
        [
            "local_get_0",
            "local_get_1",
            "i64_sub",
            "local_get_0",
            "local_get_1",
            "i64_sub",
            "i64_mul",
            "return",
        ],
        lambda a, b: (a - b) * (a - b),
    )
    add_i64_2(
        "05_i64_eq_ind",
        "Return i32 1 if 64-bit integers a == b else 0.",
        ["local_get_0", "local_get_1", "i64_eq", "return"],
        lambda a, b: int(a == b),
        res="i32",
    )
    add_i64_2(
        "06_i64_dot_plus1",
        "Compute 64-bit integer a * b + 1.",
        ["local_get_0", "local_get_1", "i64_mul", "i64_const_1", "i64_add", "return"],
        lambda a, b: a * b + 1,
    )
    add_i64_2(
        "07_i64_xor_sum",
        "Compute ((a ^ b) + a) in 64-bit integers.",
        ["local_get_0", "local_get_1", "i64_xor", "local_get_0", "i64_add", "return"],
        lambda a, b: (a ^ b) + a,
    )
    specs.append(
        TaskSpec(
            tid="algo_typed_08_i64_abs",
            family="mbpp_i64_f32",
            prompt="Compute signed 64-bit absolute value |x|.",
            param_types=["i64"],
            result_type="i64",
            locals=[],
            memory_pages=None,
            toks=[
                "local_get_0",
                "i64_const_0",
                "i64_lt_s",
                "if_i64",
                "i64_const_0",
                "local_get_0",
                "i64_sub",
                "else",
                "local_get_0",
                "end",
                "return",
            ],
            cases=[_scalar_case([("i64", x)]) for x in pts_i64_1],
            ref_fn=lambda c: (_s64(abs(c["args"][0]["value"])), None),
        )
    )
    specs.append(
        TaskSpec(
            tid="algo_typed_09_i32_to_i64_sq",
            family="mbpp_i64_f32",
            prompt="Sign-extend 32-bit integer x to i64 and return x * x + 1 in i64.",
            param_types=["i32"],
            result_type="i64",
            locals=[],
            memory_pages=None,
            toks=[
                "local_get_0",
                "i64_extend_i32_s",
                "local_get_0",
                "i64_extend_i32_s",
                "i64_mul",
                "i64_const_1",
                "i64_add",
                "return",
            ],
            cases=[_scalar_case([("i32", x)]) for x in [-100000, -1, 0, 1, 2, 16, 50000, 12345]],
            ref_fn=lambda c: (_s64(c["args"][0]["value"] ** 2 + 1), None),
        )
    )
    add_i64_2(
        "10_i64_wrap_add",
        "Compute low 32-bit i32 sum after subtracting two 64-bit integers a - b.",
        ["local_get_0", "local_get_1", "i64_sub", "i32_wrap_i64", "return"],
        lambda a, b: _s32(a - b),
        res="i32",
    )

    add_f32_2(
        "11_f32_l1",
        "Compute L1 norm |a| + |b| in IEEE f32 floating point.",
        ["local_get_0", "f32_abs", "local_get_1", "f32_abs", "f32_add", "return"],
        lambda a, b: abs(a) + abs(b),
    )
    add_f32_2(
        "12_f32_abs_diff",
        "Compute f32 distance |a - b|.",
        ["local_get_0", "local_get_1", "f32_sub", "f32_abs", "return"],
        lambda a, b: abs(a - b),
    )
    add_f32_2(
        "13_f32_midpoint",
        "Compute arithmetic mean (a + b) / 2.0 in f32.",
        [
            "local_get_0",
            "local_get_1",
            "f32_add",
            "f32_const_1",
            "f32_const_1",
            "f32_add",
            "f32_div",
            "return",
        ],
        lambda a, b: (a + b) / 2.0,
    )
    add_f32_2(
        "14_f32_sq_sum",
        "Compute sum of squares a^2 + b^2 in f32.",
        [
            "local_get_0",
            "local_get_0",
            "f32_mul",
            "local_get_1",
            "local_get_1",
            "f32_mul",
            "f32_add",
            "return",
        ],
        lambda a, b: a * a + b * b,
    )
    add_f32_2(
        "15_f32_max",
        "Return maximum of two f32 numbers a and b.",
        [
            "local_get_0",
            "local_get_1",
            "local_get_0",
            "local_get_1",
            "f32_gt",
            "select",
            "return",
        ],
        lambda a, b: max(a, b),
    )
    add_f32_2(
        "16_f32_min",
        "Return minimum of two f32 numbers a and b.",
        [
            "local_get_0",
            "local_get_1",
            "local_get_0",
            "local_get_1",
            "f32_lt",
            "select",
            "return",
        ],
        lambda a, b: min(a, b),
    )
    add_f32_2(
        "17_f32_gt_ind",
        "Return i32 1 if f32 a > b else 0.",
        ["local_get_0", "local_get_1", "f32_gt", "return"],
        lambda a, b: int(a > b),
        res="i32",
    )
    specs.append(
        TaskSpec(
            tid="algo_typed_18_f32_relu",
            family="mbpp_i64_f32",
            prompt="Compute ReLU activation max(0.0, x) on f32 input x.",
            param_types=["f32"],
            result_type="f32",
            locals=[],
            memory_pages=None,
            toks=[
                "local_get_0",
                "f32_const_0",
                "local_get_0",
                "f32_const_0",
                "f32_gt",
                "select",
                "return",
            ],
            cases=[_scalar_case([("f32", x)]) for x in pts_f32_1],
            ref_fn=lambda c: (max(0.0, float(c["args"][0]["value"])), None),
        )
    )
    specs.append(
        TaskSpec(
            tid="algo_typed_19_f32_clamp01",
            family="mbpp_i64_f32",
            prompt="Clamp f32 value x to the unit interval [0.0, 1.0].",
            param_types=["f32"],
            result_type="f32",
            locals=[],
            memory_pages=None,
            toks=[
                "f32_const_1",
                "local_get_0",
                "f32_const_0",
                "local_get_0",
                "f32_const_0",
                "f32_gt",
                "select",
                "local_get_0",
                "f32_const_1",
                "f32_gt",
                "select",
                "return",
            ],
            cases=[_scalar_case([("f32", x)]) for x in pts_f32_1],
            ref_fn=lambda c: (max(0.0, min(1.0, float(c["args"][0]["value"]))), None),
        )
    )
    specs.append(
        TaskSpec(
            tid="algo_typed_20_f32_trunc_double",
            family="mbpp_i64_f32",
            prompt="Convert signed integer x to f32, negate if negative? No: truncate 2.0 * f32(x) + 1.0 to signed i32? Parameter is f32: truncate (|x| + 1.0) to i32.",
            param_types=["f32"],
            result_type="i32",
            locals=[],
            memory_pages=None,
            toks=["local_get_0", "f32_abs", "f32_const_1", "f32_add", "i32_trunc_f32_s", "return"],
            cases=[_scalar_case([("f32", x)]) for x in pts_f32_1],
            ref_fn=lambda c: (_s32(int(abs(float(c["args"][0]["value"])) + 1.0)), None),
        )
    )
    # Clean wording on prompt 20
    specs[-1].prompt = "Compute trunc_i32(|x| + 1.0) for IEEE f32 input x."
    return specs


# ---------------------------------------------------------------------------
# Family 4: iter_loops_classic (20 tasks, 20-65 tokens)
# ---------------------------------------------------------------------------
def _build_iter_loops_classic() -> list[TaskSpec]:
    n_pts = [0, 1, 2, 3, 5, 7, 10, 12]
    u_pts = [0, 1, 5, 7, 13, 42, 255, 1023]
    specs: list[TaskSpec] = []

    def add_1n(
        tid: str,
        prompt: str,
        n_locs: int,
        toks: list[str],
        fn: Any,
        pts: list[int] = n_pts,
    ) -> None:
        specs.append(
            TaskSpec(
                tid=f"algo_loop_{tid}",
                family="iter_loops_classic",
                prompt=prompt,
                param_types=["i32"],
                result_type="i32",
                locals=["i32"] * n_locs,
                memory_pages=None,
                toks=toks,
                cases=[_scalar_case([("i32", x)]) for x in pts],
                ref_fn=lambda c, f=fn: (_s32(f(c["args"][0]["value"])), None),
            )
        )

    def add_2n(
        tid: str,
        prompt: str,
        n_locs: int,
        toks: list[str],
        fn: Any,
        pts: list[tuple[int, int]],
    ) -> None:
        specs.append(
            TaskSpec(
                tid=f"algo_loop_{tid}",
                family="iter_loops_classic",
                prompt=prompt,
                param_types=["i32", "i32"],
                result_type="i32",
                locals=["i32"] * n_locs,
                memory_pages=None,
                toks=toks,
                cases=[_scalar_case([("i32", a), ("i32", b)]) for a, b in pts],
                ref_fn=lambda c, f=fn: (
                    _s32(f(c["args"][0]["value"], c["args"][1]["value"])),
                    None,
                ),
            )
        )

    # 1: sum_0_to_n
    add_1n(
        "01_sum_1_to_n",
        "Iteratively sum integers 1 + 2 + ... + n using a loop (0 if n <= 0).",
        2,  # l1=acc, l2=i
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_1",
                    "local_get_2",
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
        ],
        lambda n: sum(range(1, n + 1)) if n > 0 else 0,
    )

    # 2: sum_squares_1_to_n
    add_1n(
        "02_sum_squares",
        "Compute iterative sum of squares sum_{i=1..n} i*i using a loop.",
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_1",
                    "local_get_2",
                    "local_get_2",
                    "i32_mul",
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
        ],
        lambda n: sum(i * i for i in range(1, n + 1)) if n > 0 else 0,
    )

    # 3: sum_cubes_1_to_n
    add_1n(
        "03_sum_cubes",
        "Iteratively sum cubes i^3 for i from 1 to n.",
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_1",
                    "local_get_2",
                    "local_get_2",
                    "i32_mul",
                    "local_get_2",
                    "i32_mul",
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
        ],
        lambda n: sum(i**3 for i in range(1, n + 1)) if n > 0 else 0,
    )

    # 4: factorial(n)
    add_1n(
        "04_factorial",
        "Compute wrapping factorial n! iteratively using a loop (1 for n <= 1).",
        2,
        [
            "i32_const_1",
            "local_set_1",
            "i32_const_2",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_1",
                    "local_get_2",
                    "i32_mul",
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: math.factorial(n) if n >= 0 else 1,
        pts=[0, 1, 2, 3, 4, 5, 6, 8],
    )

    # 5: power(base, exp)
    add_2n(
        "05_pow_ab",
        "Compute wrapping integer power a^b iteratively for non-negative b.",
        2,  # l2=res, l3=rem
        [
            "i32_const_1",
            "local_set_2",
            "local_get_1",
            "local_set_3",
            *_while(
                ["local_get_3", "i32_const_0", "i32_gt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    "i32_mul",
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_sub",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ],
        lambda a, b: pow(a, b) if b >= 0 else 1,
        pts=[(2, 0), (2, 5), (3, 4), (-2, 3), (-3, 4), (5, 3), (10, 4), (7, 2)],
    )

    # 6: fibonacci(n)
    add_1n(
        "06_fibonacci",
        "Compute the n-th Fibonacci number iteratively with F(0)=0, F(1)=1.",
        4,  # l1=a, l2=b, l3=i, l4=tmp
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    "i32_add",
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
            "local_get_1",
            "return",
        ],
        lambda _n: 0,
        pts=[0, 1, 2, 3, 5, 8, 10, 14],
    )

    # Clean non-recursive fib reference
    def _fib(n: int) -> int:
        a, b = 0, 1
        for _ in range(max(0, n)):
            a, b = b, a + b
        return a

    specs[-1].ref_fn = lambda c: (_s32(_fib(c["args"][0]["value"])), None)

    # 7: Euclidean GCD via i32_rem_u
    add_2n(
        "07_gcd_euclid",
        "Compute greatest common divisor gcd(a, b) for non-negative integers via Euclidean loop.",
        1,  # l2=tmp
        [
            *_while(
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
        ],
        lambda a, b: math.gcd(a, b),
        pts=[(48, 18), (105, 30), (17, 13), (0, 9), (9, 0), (100, 25), (81, 54), (270, 192)],
    )

    # 8: popcount via loop & (x & (x - 1))
    add_1n(
        "08_popcount",
        "Count the number of set 1-bits (popcount) in 32-bit integer x via loop.",
        1,  # l1=cnt
        [
            "i32_const_0",
            "local_set_1",
            *_while(
                ["local_get_0", "i32_eqz", "i32_eqz"],
                [
                    "local_get_1",
                    "i32_const_1",
                    "i32_add",
                    "local_set_1",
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
        lambda x: _u32(x).bit_count(),
        pts=u_pts,
    )

    # 9: bit_length
    add_1n(
        "09_bit_length",
        "Return number of bits needed to represent unsigned integer x (bit length, 0 for 0).",
        1,
        [
            "i32_const_0",
            "local_set_1",
            *_while(
                ["local_get_0", "i32_eqz", "i32_eqz"],
                [
                    "local_get_1",
                    "i32_const_1",
                    "i32_add",
                    "local_set_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_shr_u",
                    "local_set_0",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda x: _u32(x).bit_length(),
        pts=u_pts,
    )

    # 10: parity via popcount & 1 loop
    add_1n(
        "10_parity_loop",
        "Compute bit parity (popcount(x) & 1) using Kernighan bit-clearing loop.",
        1,
        [
            "i32_const_0",
            "local_set_1",
            *_while(
                ["local_get_0", "i32_eqz", "i32_eqz"],
                [
                    "local_get_1",
                    "i32_const_1",
                    "i32_xor",
                    "local_set_1",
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
        lambda x: _u32(x).bit_count() & 1,
        pts=u_pts,
    )

    # 11: Collatz steps (unsigned positive x >= 1)
    def _collatz(n: int) -> int:
        steps = 0
        x = n
        while x > 1:
            if x & 1:
                x = 3 * x + 1
            else:
                x >>= 1
            steps += 1
        return steps

    add_1n(
        "11_collatz_steps",
        "Count Collatz sequence steps from positive integer x down to 1.",
        1,
        [
            "i32_const_0",
            "local_set_1",
            *_while(
                ["local_get_0", "i32_const_1", "i32_gt_s"],
                [
                    "local_get_0",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_0",
                    "i32_const_3",
                    "i32_mul",
                    "i32_const_1",
                    "i32_add",
                    "local_set_0",
                    "else",
                    "local_get_0",
                    "i32_const_1",
                    "i32_shr_u",
                    "local_set_0",
                    "end",
                    "local_get_1",
                    "i32_const_1",
                    "i32_add",
                    "local_set_1",
                ],
            ),
            "local_get_1",
            "return",
        ],
        _collatz,
        pts=[1, 2, 3, 5, 6, 7, 9, 27],
    )

    # 12: floor integer sqrt(x)
    add_1n(
        "12_isqrt",
        "Compute floor integer square root isqrt(n) iteratively via loop for n >= 0.",
        1,  # l1=r
        [
            "i32_const_0",
            "local_set_1",
            *_while(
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
                ["local_get_1", "i32_const_1", "i32_add", "local_set_1"],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: math.isqrt(n) if n >= 0 else 0,
        pts=[0, 1, 3, 4, 8, 15, 25, 100],
    )

    # 13: sum of multiples of 3 in 1..=n
    add_1n(
        "13_sum_mults3",
        "Sum all integers i in 1..=n divisible by 3 using i32_rem_u inside a loop.",
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_2",
                    "i32_const_3",
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "local_get_2",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: sum(i for i in range(1, n + 1) if i % 3 == 0),
        pts=[0, 2, 3, 6, 9, 10, 15, 20],
    )

    # 14: sum_even_up_to_n
    add_1n(
        "14_sum_even_n",
        "Sum all even integers in 0..=n using bitwise parity check inside a loop.",
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_2",
                    "i32_const_1",
                    "i32_and",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "local_get_2",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: sum(i for i in range(0, n + 1) if i % 2 == 0),
    )

    # 15: sum_odd_up_to_n
    add_1n(
        "15_sum_odd_n",
        "Sum all odd integers in 1..=n iteratively via a loop.",
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_2",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_1",
                    "local_get_2",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: sum(i for i in range(1, n + 1) if i % 2 == 1),
    )

    # 16: count divisors of positive n
    add_1n(
        "16_count_divisors",
        "Count positive integer divisors d of n (1 <= d <= n) via modulo loop.",
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_0",
                    "local_get_2",
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "i32_const_1",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: sum(1 for d in range(1, n + 1) if n % d == 0) if n >= 1 else 0,
        pts=[1, 2, 4, 6, 7, 12, 16, 24],
    )

    # 17: sum divisors of n
    add_1n(
        "17_sum_divisors",
        "Sum all positive divisors d of positive integer n using i32_rem_u loop.",
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_0",
                    "local_get_2",
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "local_get_2",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: sum(d for d in range(1, n + 1) if n % d == 0) if n >= 1 else 0,
        pts=[1, 2, 6, 8, 10, 12, 15, 28],
    )

    # 18: sum mod-10 remainders sum_{i=1..n} (i % 10)
    add_1n(
        "18_sum_mod10",
        "Sum (i % 10) for i from 1 to n iteratively using a loop.",
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_1",
                    "local_get_2",
                    "i32_const_10",
                    "i32_rem_u",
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
        ],
        lambda n: sum(i % 10 for i in range(1, n + 1)) if n > 0 else 0,
        pts=[0, 1, 5, 9, 10, 15, 20, 25],
    )

    # 19: Lucas(n): L(0)=2, L(1)=1
    def _lucas(n: int) -> int:
        a, b = 2, 1
        for _ in range(max(0, n)):
            a, b = b, a + b
        return a

    add_1n(
        "19_lucas_seq",
        "Compute the n-th Lucas number iteratively starting at L(0)=2, L(1)=1.",
        4,
        [
            "i32_const_2",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    "i32_add",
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
            "local_get_1",
            "return",
        ],
        _lucas,
        pts=[0, 1, 2, 4, 6, 8, 10, 12],
    )

    # 20: count trailing zeros (returns 32 if x == 0)
    def _ctz(x: int) -> int:
        u = _u32(x)
        if u == 0:
            return 32
        c = 0
        while (u & 1) == 0:
            u >>= 1
            c += 1
        return c

    add_1n(
        "20_ctz_loop",
        "Count trailing zero bits of 32-bit integer x using a loop (32 if x == 0).",
        1,
        [
            "local_get_0",
            "i32_eqz",
            "if_i32",
            "i32_const_16",
            "i32_const_2",
            "i32_mul",
            "else",
            "i32_const_0",
            "local_set_1",
            *_while(
                ["local_get_0", "i32_const_1", "i32_and", "i32_eqz"],
                [
                    "local_get_1",
                    "i32_const_1",
                    "i32_add",
                    "local_set_1",
                    "local_get_0",
                    "i32_const_1",
                    "i32_shr_u",
                    "local_set_0",
                ],
            ),
            "local_get_1",
            "end",
            "return",
        ],
        _ctz,
        pts=[0, 1, 2, 4, 6, 8, 24, 256],
    )
    return specs


# ---------------------------------------------------------------------------
# Family 5: multi_loop_long (20 tasks, strictly token_count > 48!)
# ---------------------------------------------------------------------------
def _build_multi_loop_long() -> list[TaskSpec]:
    specs: list[TaskSpec] = []

    def add_ml(
        tid: str,
        prompt: str,
        params: list[str],
        n_locs: int,
        toks: list[str],
        fn: Any,
        pts: list[tuple[int, ...]],
    ) -> None:
        assert len(toks) > 48, f"{tid} has only {len(toks)} tokens (need >48)"
        specs.append(
            TaskSpec(
                tid=f"algo_long_{tid}",
                family="multi_loop_long",
                prompt=prompt,
                param_types=params,
                result_type="i32",
                locals=["i32"] * n_locs,
                memory_pages=None,
                toks=toks,
                cases=[_scalar_case([("i32", int(v)) for v in row]) for row in pts],
                ref_fn=lambda c, f=fn: (
                    _s32(f(*[a["value"] for a in c["args"]])),
                    None,
                ),
            )
        )

    # 1: nested quadratic triangle sum_{i=0..n-1} sum_{j=0..i} ((i + j)^2 + i * j)
    add_ml(
        "01_nested_tri_sum",
        "Compute nested sum sum_{i=0}^{n-1} sum_{j=0}^{i} ((i + j)^2 + i * j) using nested loops.",
        ["i32"],
        3,  # l1=acc, l2=i, l3=j
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "i32_const_0",
                    "local_set_3",
                    *_while(
                        ["local_get_3", "local_get_2", "i32_gt_s", "i32_eqz"],
                        [
                            "local_get_1",
                            "local_get_2",
                            "local_get_3",
                            "i32_add",
                            "local_get_2",
                            "local_get_3",
                            "i32_add",
                            "i32_mul",
                            "local_get_2",
                            "local_get_3",
                            "i32_mul",
                            "i32_add",
                            "i32_add",
                            "local_set_1",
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
        ],
        lambda n: sum(((i + j) ** 2 + i * j) for i in range(max(0, n)) for j in range(i + 1)),
        [(0,), (1,), (2,), (3,), (4,), (5,), (6,), (8,)],
    )

    # 2: nested rect filtered (((i ^ j) & 3) * 2 + 1) sum over i<a, j<b where (i + j) & 1 == 1
    add_ml(
        "02_nested_grid_xor3",
        "Sum (((i XOR j) & 3) * 2 + 1) over odd-sum cells 0<=i<a, 0<=j<b ((i+j)&1==1) via nested loops.",
        ["i32", "i32"],
        3,  # l2=acc, l3=i, l4=j
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_0", "i32_lt_s"],
                [
                    "i32_const_0",
                    "local_set_4",
                    *_while(
                        ["local_get_4", "local_get_1", "i32_lt_s"],
                        [
                            "local_get_3",
                            "local_get_4",
                            "i32_add",
                            "i32_const_1",
                            "i32_and",
                            "if_void",
                            "local_get_2",
                            "local_get_3",
                            "local_get_4",
                            "i32_xor",
                            "i32_const_3",
                            "i32_and",
                            "i32_const_2",
                            "i32_mul",
                            "i32_const_1",
                            "i32_add",
                            "i32_add",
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
        ],
        lambda a, b: sum(
            ((i ^ j) & 3) * 2 + 1
            for i in range(max(0, a))
            for j in range(max(0, b))
            if ((i + j) & 1) == 1
        ),
        [(0, 4), (1, 1), (3, 3), (4, 5), (5, 2), (6, 4), (2, 7), (7, 5)],
    )

    # 3: count pairs (i, j) in 0..n where (i + j) % 3 == 0 and (i ^ j) & 1 == 1
    add_ml(
        "03_nested_pairs_mod3",
        "Count pairs 0<=i<n, 0<=j<n where (i+j)%3 == 0 and ((i^j)&1) == 1 using nested loops.",
        ["i32"],
        3,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "i32_const_0",
                    "local_set_3",
                    *_while(
                        ["local_get_3", "local_get_0", "i32_lt_s"],
                        [
                            "local_get_2",
                            "local_get_3",
                            "i32_add",
                            "i32_const_3",
                            "i32_rem_u",
                            "i32_eqz",
                            "local_get_2",
                            "local_get_3",
                            "i32_xor",
                            "i32_const_1",
                            "i32_and",
                            "i32_and",
                            "if_void",
                            "local_get_1",
                            "i32_const_1",
                            "i32_add",
                            "local_set_1",
                            "end",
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
        ],
        lambda n: sum(
            1
            for i in range(max(0, n))
            for j in range(max(0, n))
            if (i + j) % 3 == 0 and ((i ^ j) & 1) == 1
        ),
        [(0,), (1,), (2,), (3,), (4,), (5,), (6,), (9,)],
    )

    # 4: count_primes(n) via nested divisor-count loop
    def _is_prime(k: int) -> bool:
        return k >= 2 and all(k % d != 0 for d in range(2, k))

    add_ml(
        "04_count_primes",
        "Count prime numbers p in 2..=n using an outer candidate loop and inner trial-division loop.",
        ["i32"],
        4,  # l1=cnt, l2=k, l3=d, l4=div_cnt
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_2",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "i32_const_0",
                    "local_set_4",
                    "i32_const_2",
                    "local_set_3",
                    *_while(
                        ["local_get_3", "local_get_2", "i32_lt_s"],
                        [
                            "local_get_2",
                            "local_get_3",
                            "i32_rem_u",
                            "i32_eqz",
                            "if_void",
                            "local_get_4",
                            "i32_const_1",
                            "i32_add",
                            "local_set_4",
                            "end",
                            "local_get_3",
                            "i32_const_1",
                            "i32_add",
                            "local_set_3",
                        ],
                    ),
                    "local_get_4",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "i32_const_1",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: sum(1 for k in range(2, n + 1) if _is_prime(k)),
        [(0,), (1,), (2,), (5,), (7,), (10,), (15,), (20,)],
    )

    # 5: sum_primes(n)
    add_ml(
        "05_sum_primes",
        "Sum all prime numbers in 2..=n using nested trial-division loops.",
        ["i32"],
        4,
        specs[-1].toks[: specs[-1].toks.index("i32_const_1")]  # rebuild cleanly
        if False
        else [
            "i32_const_0",
            "local_set_1",
            "i32_const_2",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "i32_const_0",
                    "local_set_4",
                    "i32_const_2",
                    "local_set_3",
                    *_while(
                        ["local_get_3", "local_get_2", "i32_lt_s"],
                        [
                            "local_get_2",
                            "local_get_3",
                            "i32_rem_u",
                            "i32_eqz",
                            "if_void",
                            "local_get_4",
                            "i32_const_1",
                            "i32_add",
                            "local_set_4",
                            "end",
                            "local_get_3",
                            "i32_const_1",
                            "i32_add",
                            "local_set_3",
                        ],
                    ),
                    "local_get_4",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "local_get_2",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: sum(k for k in range(2, n + 1) if _is_prime(k)),
        [(0,), (2,), (4,), (7,), (10,), (13,), (17,), (20,)],
    )

    # 6: weighted sum_{i=1..n} popcount(i) * ((i % 3) + 1) using nested loops
    add_ml(
        "06_sum_popcounts",
        "Sum popcount(i) * ((i % 3) + 1) for integers 1..=n using an outer loop and inner bit loop.",
        ["i32"],
        4,  # l1=acc, l2=i, l3=tmp, l4=pc
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "i32_const_0",
                    "local_set_4",
                    "local_get_2",
                    "local_set_3",
                    *_while(
                        ["local_get_3", "i32_eqz", "i32_eqz"],
                        [
                            "local_get_4",
                            "i32_const_1",
                            "i32_add",
                            "local_set_4",
                            "local_get_3",
                            "local_get_3",
                            "i32_const_1",
                            "i32_sub",
                            "i32_and",
                            "local_set_3",
                        ],
                    ),
                    "local_get_1",
                    "local_get_4",
                    "local_get_2",
                    "i32_const_3",
                    "i32_rem_u",
                    "i32_const_1",
                    "i32_add",
                    "i32_mul",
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
        ],
        lambda n: sum(i.bit_count() * ((i % 3) + 1) for i in range(1, max(0, n) + 1)),
        [(0,), (1,), (3,), (5,), (7,), (10,), (15,), (20,)],
    )

    # 7: base10_digit_sq_mod3_sum(n): sum_{d in digits(n)} (d*d + d%3)
    add_ml(
        "07_digit_sum_b10",
        "Sum (d^2 + d%3) across base-10 digits d of non-negative x using mod-10 and subtractive div-10 loops.",
        ["i32"],
        3,  # l1=acc, l2=q, l3=d
        [
            "i32_const_0",
            "local_set_1",
            *_while(
                ["local_get_0", "i32_const_0", "i32_gt_s"],
                [
                    "local_get_0",
                    "i32_const_10",
                    "i32_rem_u",
                    "local_set_3",
                    "local_get_1",
                    "local_get_3",
                    "local_get_3",
                    "i32_mul",
                    "local_get_3",
                    "i32_const_3",
                    "i32_rem_u",
                    "i32_add",
                    "i32_add",
                    "local_set_1",
                    "i32_const_0",
                    "local_set_2",
                    *_while(
                        ["local_get_0", "i32_const_10", "i32_lt_s", "i32_eqz"],
                        [
                            "local_get_0",
                            "i32_const_10",
                            "i32_sub",
                            "local_set_0",
                            "local_get_2",
                            "i32_const_1",
                            "i32_add",
                            "local_set_2",
                        ],
                    ),
                    "local_get_2",
                    "local_set_0",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: sum((int(d) ** 2 + (int(d) % 3)) for d in str(max(0, n))) if n > 0 else 0,
        [(0,), (7,), (10,), (42,), (99,), (123,), (409,), (9876,)],
    )

    # 8: base10 reverse + palindrome tag: rev * 2 + (1 if rev == orig else 0)
    add_ml(
        "08_digit_reverse_b10",
        "Reverse base-10 digits of non-negative x and return rev * 2 + (1 if rev == x else 0).",
        ["i32"],
        3,  # l1=rev, l2=q, l3=orig
        [
            "i32_const_0",
            "local_set_1",
            "local_get_0",
            "local_set_3",
            *_while(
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
                    "i32_const_0",
                    "local_set_2",
                    *_while(
                        ["local_get_0", "i32_const_10", "i32_lt_s", "i32_eqz"],
                        [
                            "local_get_0",
                            "i32_const_10",
                            "i32_sub",
                            "local_set_0",
                            "local_get_2",
                            "i32_const_1",
                            "i32_add",
                            "local_set_2",
                        ],
                    ),
                    "local_get_2",
                    "local_set_0",
                ],
            ),
            "local_get_1",
            "i32_const_2",
            "i32_mul",
            "local_get_1",
            "local_get_3",
            "i32_eq",
            "i32_add",
            "return",
        ],
        lambda n: (
            (int(str(n)[::-1]) if n > 0 else 0) * 2 + int((int(str(n)[::-1]) if n > 0 else 0) == n)
        ),
        [(0,), (5,), (11,), (120,), (121,), (404,), (1234,), (9876,)],
    )

    # 9: mod_pow series sum: given (a, n, m), maintain cur = (cur * a) % m and accumulate weighted powers
    def _mod_series(a: int, n: int, m: int) -> int:
        acc = 0
        cur = 1 % m
        for _ in range(max(0, n)):
            cur = (cur * a) % m
            acc += (cur * 2 if (cur & 1) else cur) + (cur % 3)
        return acc

    add_ml(
        "09_mod_pow",
        "Sum weighted modular powers over k=1..n maintaining cur=(cur*a)%m and adding (2*cur if odd else cur) + (cur%3).",
        ["i32", "i32", "i32"],
        3,  # l3=acc, l4=cur, l5=i
        [
            "i32_const_0",
            "local_set_3",
            "i32_const_1",
            "local_get_2",
            "i32_rem_u",
            "local_set_4",
            "i32_const_0",
            "local_set_5",
            *_while(
                ["local_get_5", "local_get_1", "i32_lt_s"],
                [
                    "local_get_4",
                    "local_get_0",
                    "i32_mul",
                    "local_get_2",
                    "i32_rem_u",
                    "local_set_4",
                    "local_get_4",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_3",
                    "local_get_4",
                    "i32_const_2",
                    "i32_mul",
                    "i32_add",
                    "local_set_3",
                    "else",
                    "local_get_3",
                    "local_get_4",
                    "i32_add",
                    "local_set_3",
                    "end",
                    "local_get_3",
                    "local_get_4",
                    "i32_const_3",
                    "i32_rem_u",
                    "i32_add",
                    "local_set_3",
                    "local_get_5",
                    "i32_const_1",
                    "i32_add",
                    "local_set_5",
                ],
            ),
            "local_get_3",
            "return",
        ],
        _mod_series,
        [
            (2, 0, 7),
            (2, 5, 100),
            (3, 4, 13),
            (5, 4, 19),
            (7, 4, 10),
            (10, 3, 7),
            (6, 5, 17),
            (12, 4, 23),
        ],
    )

    # 10: nested mult table mod-10 filtered sum ((i + j) & 1 == 0)
    add_ml(
        "10_nested_mul_mod10",
        "Sum ((i * j) % 10) for 1<=i<=a, 1<=j<=b where (i+j) is even via nested loops.",
        ["i32", "i32"],
        3,  # l2=acc, l3=i, l4=j
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_1",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "i32_const_1",
                    "local_set_4",
                    *_while(
                        ["local_get_4", "local_get_1", "i32_gt_s", "i32_eqz"],
                        [
                            "local_get_3",
                            "local_get_4",
                            "i32_add",
                            "i32_const_1",
                            "i32_and",
                            "i32_eqz",
                            "if_void",
                            "local_get_2",
                            "local_get_3",
                            "local_get_4",
                            "i32_mul",
                            "i32_const_10",
                            "i32_rem_u",
                            "i32_add",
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
        ],
        lambda a, b: sum(
            (i * j) % 10 for i in range(1, a + 1) for j in range(1, b + 1) if ((i + j) & 1) == 0
        ),
        [(0, 5), (1, 1), (3, 3), (4, 5), (5, 5), (6, 4), (7, 3), (2, 8)],
    )

    # 11: sum divisor (d + 1 + (d & 1)) across k=1..n
    add_ml(
        "11_sum_divisor_counts",
        "Sum (d + 1 + (d & 1)) over all positive divisors d of k for k=1..n via nested division loops.",
        ["i32"],
        3,  # l1=acc, l2=k, l3=d
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "i32_const_1",
                    "local_set_3",
                    *_while(
                        ["local_get_3", "local_get_2", "i32_gt_s", "i32_eqz"],
                        [
                            "local_get_2",
                            "local_get_3",
                            "i32_rem_u",
                            "i32_eqz",
                            "if_void",
                            "local_get_1",
                            "local_get_3",
                            "i32_const_1",
                            "i32_add",
                            "local_get_3",
                            "i32_const_1",
                            "i32_and",
                            "i32_add",
                            "i32_add",
                            "local_set_1",
                            "end",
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
        ],
        lambda n: sum(
            (d + 1 + (d & 1)) for k in range(1, n + 1) for d in range(1, k + 1) if k % d == 0
        ),
        [(0,), (1,), (3,), (5,), (6,), (8,), (10,), (12,)],
    )

    # 12: count pairs (i, j) with 1 <= i <= n, 1 <= j <= n and (i*i + j*j) <= n*n
    add_ml(
        "12_lattice_circle_quad",
        "Count positive integer lattice points (i, j) with 1<=i<=n, 1<=j<=n, i^2+j^2 <= n^2.",
        ["i32"],
        3,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "i32_const_1",
                    "local_set_3",
                    *_while(
                        ["local_get_3", "local_get_0", "i32_gt_s", "i32_eqz"],
                        [
                            "local_get_2",
                            "local_get_2",
                            "i32_mul",
                            "local_get_3",
                            "local_get_3",
                            "i32_mul",
                            "i32_add",
                            "local_get_0",
                            "local_get_0",
                            "i32_mul",
                            "i32_gt_s",
                            "i32_eqz",
                            "if_void",
                            "local_get_1",
                            "i32_const_1",
                            "i32_add",
                            "local_set_1",
                            "end",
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
        ],
        lambda n: sum(
            1 for i in range(1, n + 1) for j in range(1, n + 1) if i * i + j * j <= n * n
        ),
        [(0,), (1,), (2,), (3,), (5,), (6,), (8,), (10,)],
    )

    # 13: longest run of consecutive 1-bits * 16 + total set 1-bits across 32 bits
    def _max_run_ones(x: int) -> int:
        u = _u32(x)
        cur = 0
        best = 0
        tot = 0
        for _ in range(32):
            if u & 1:
                tot += 1
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
            u >>= 1
        return best * 16 + tot

    add_ml(
        "13_max_consecutive_ones",
        "Scan all 32 bits of unsigned x and return (longest_run_of_1_bits * 16) + popcount(x).",
        ["i32"],
        4,  # l1=best, l2=cur, l3=step, l4=tot
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "i32_const_0",
            "local_set_4",
            *_while(
                ["local_get_3", "i32_const_16", "i32_const_2", "i32_mul", "i32_lt_s"],
                [
                    "local_get_0",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                    "local_get_2",
                    "local_get_1",
                    "i32_gt_s",
                    "if_void",
                    "local_get_2",
                    "local_set_1",
                    "end",
                    "else",
                    "i32_const_0",
                    "local_set_2",
                    "end",
                    "local_get_0",
                    "i32_const_1",
                    "i32_shr_u",
                    "local_set_0",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_1",
            "i32_const_16",
            "i32_mul",
            "local_get_4",
            "i32_add",
            "return",
        ],
        _max_run_ones,
        [(0,), (1,), (0b1101110,), (0xFF,), (0b1111011111,), (0x5555,), (-1,), (0x0F0F,)],
    )

    # 14: multi-branch alternating sign weighted cube sum + mod10 bonus
    def _alt_wsum(n: int) -> int:
        s = 0
        for i in range(1, max(0, n) + 1):
            term = i * i * i + (i % 3)
            s = s + term if (i & 1) else s - term
            if i % 10 == 0:
                s += 10
        return s

    add_ml(
        "14_alt_weighted_sq",
        "Accumulate +-(i^3 + i%3) for i=1..n (add odd, sub even) plus 10 whenever i%10 == 0.",
        ["i32"],
        3,  # l1=acc, l2=i, l3=term
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_2",
                    "local_get_2",
                    "i32_mul",
                    "local_get_2",
                    "i32_mul",
                    "local_get_2",
                    "i32_const_3",
                    "i32_rem_u",
                    "i32_add",
                    "local_set_3",
                    "local_get_2",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_1",
                    "local_get_3",
                    "i32_add",
                    "local_set_1",
                    "else",
                    "local_get_1",
                    "local_get_3",
                    "i32_sub",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_10",
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "i32_const_10",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        _alt_wsum,
        [(0,), (1,), (2,), (3,), (5,), (7,), (10,), (12,)],
    )

    # 15: Weighted Tribonacci DP prefix sum: sum_{k=0..n-1} (T(k) * ((k % 3) + 1) + (T(k) & 3) + (k & 1))
    def _trib_weighted_sum(n: int) -> int:
        a, b, c = 0, 1, 1
        acc = 0
        for k in range(max(0, n)):
            acc += a * ((k % 3) + 1) + (a & 3) + (k & 1)
            a, b, c = b, c, a + b + c
        return acc

    add_ml(
        "15_tribonacci_dp",
        "Compute weighted Tribonacci prefix sum_{k=0}^{n-1} (T(k)*((k%3)+1) + (T(k)&3) + (k&1)) with T(0)=0, T(1)=1, T(2)=1.",
        ["i32"],
        5,  # l1=a, l2=b, l3=c, l4=k, l5=acc
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            "i32_const_1",
            "local_set_3",
            "i32_const_0",
            "local_set_4",
            "i32_const_0",
            "local_set_5",
            *_while(
                ["local_get_4", "local_get_0", "i32_lt_s"],
                [
                    "local_get_5",
                    "local_get_1",
                    "local_get_4",
                    "i32_const_3",
                    "i32_rem_u",
                    "i32_const_1",
                    "i32_add",
                    "i32_mul",
                    "local_get_1",
                    "i32_const_3",
                    "i32_and",
                    "i32_add",
                    "local_get_4",
                    "i32_const_1",
                    "i32_and",
                    "i32_add",
                    "i32_add",
                    "local_set_5",
                    "local_get_1",
                    "local_get_2",
                    "i32_add",
                    "local_get_3",
                    "i32_add",
                    "local_get_2",
                    "local_set_1",
                    "local_get_3",
                    "local_set_2",
                    "local_set_3",
                    "local_get_4",
                    "i32_const_1",
                    "i32_add",
                    "local_set_4",
                ],
            ),
            "local_get_5",
            "return",
        ],
        _trib_weighted_sum,
        [(0,), (1,), (2,), (3,), (5,), (7,), (10,), (12,)],
    )

    # 16: weighted coprime sum: sum (i + i%3) for 1<=i<=b with gcd(a, i) == 1
    def _coprime_sum(a: int, b: int) -> int:
        return sum(i + (i % 3) for i in range(1, b + 1) if math.gcd(a, i) == 1)

    add_ml(
        "16_count_coprime_pairs",
        "Sum (i + i%3) over integers i in 1..=b coprime to a (gcd(a, i) == 1) using nested Euclidean loop.",
        ["i32", "i32"],
        4,  # l2=acc, l3=i, l4=x, l5=y
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_1",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_0",
                    "local_set_4",
                    "local_get_3",
                    "local_set_5",
                    *_while(
                        ["local_get_5", "i32_const_0", "i32_gt_s"],
                        [
                            "local_get_5",
                            "local_get_4",
                            "local_get_5",
                            "i32_rem_u",
                            "local_set_5",
                            "local_set_4",
                        ],
                    ),
                    "local_get_4",
                    "i32_const_1",
                    "i32_eq",
                    "if_void",
                    "local_get_2",
                    "local_get_3",
                    "local_get_3",
                    "i32_const_3",
                    "i32_rem_u",
                    "i32_add",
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
        ],
        _coprime_sum,
        [(6, 10), (12, 12), (9, 9), (15, 10), (7, 10), (1, 8), (10, 0), (20, 15)],
    )

    # 17: multi-round hash mix (8 iterations mixing local_0 via branch & double shift)
    def _mix8(x: int) -> int:
        h = _s32(x)
        for i in range(8):
            h = _s32((h * 3 + i) ^ (_u32(h) >> 2))
            h = _s32(h + 10) if (h & 1) else _s32(h ^ 255)
            h = _s32(h ^ _s32(h << 3))
        return h

    add_ml(
        "17_hash_mix_8r",
        "Run 8 hash rounds on x: h=(h*3+i)^(h>>2), add 10 if odd else XOR 255, then XOR (h<<3).",
        ["i32"],
        2,  # l1=h, l2=i
        [
            "local_get_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "i32_const_8", "i32_lt_s"],
                [
                    "local_get_1",
                    "i32_const_3",
                    "i32_mul",
                    "local_get_2",
                    "i32_add",
                    "local_get_1",
                    "i32_const_2",
                    "i32_shr_u",
                    "i32_xor",
                    "local_set_1",
                    "local_get_1",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_1",
                    "i32_const_10",
                    "i32_add",
                    "local_set_1",
                    "else",
                    "local_get_1",
                    "i32_const_255",
                    "i32_xor",
                    "local_set_1",
                    "end",
                    "local_get_1",
                    "local_get_1",
                    "i32_const_3",
                    "i32_shl",
                    "i32_xor",
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        _mix8,
        [(0,), (1,), (7,), (42,), (255,), (1024,), (-5,), (12345,)],
    )

    # 18: factorial mod 10 branching sum: if f odd add f*2 + (i%3), else add f + (i&3)
    def _sum_fact_mod10(n: int) -> int:
        f = 1
        s = 0
        for i in range(1, max(0, n) + 1):
            f = (f * i) % 10
            if f & 1:
                s += f * 2 + (i % 3)
            else:
                s += f + (i & 3)
        return s

    add_ml(
        "18_sum_fact_mod10",
        "Maintain f=(f*i)%10 for i=1..n, adding f*2+(i%3) if f is odd else f+(i&3).",
        ["i32"],
        3,  # l1=s, l2=f, l3=i
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            "i32_const_1",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_2",
                    "local_get_3",
                    "i32_mul",
                    "i32_const_10",
                    "i32_rem_u",
                    "local_set_2",
                    "local_get_2",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_1",
                    "local_get_2",
                    "i32_const_2",
                    "i32_mul",
                    "local_get_3",
                    "i32_const_3",
                    "i32_rem_u",
                    "i32_add",
                    "i32_add",
                    "local_set_1",
                    "else",
                    "local_get_1",
                    "local_get_2",
                    "local_get_3",
                    "i32_const_3",
                    "i32_and",
                    "i32_add",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_1",
            "return",
        ],
        _sum_fact_mod10,
        [(0,), (1,), (2,), (3,), (4,), (5,), (7,), (10,)],
    )

    # 19: nested sum (i + j + 1) over pairs 0 <= i < j < n with ((i ^ j) & 1) == 0
    add_ml(
        "19_nested_triangle_even_xor",
        "Sum (i + j + 1) across ordered pairs 0 <= i < j < n where ((i ^ j) & 1) == 0 via nested loops.",
        ["i32"],
        3,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                    *_while(
                        ["local_get_3", "local_get_0", "i32_lt_s"],
                        [
                            "local_get_2",
                            "local_get_3",
                            "i32_xor",
                            "i32_const_1",
                            "i32_and",
                            "i32_eqz",
                            "if_void",
                            "local_get_1",
                            "local_get_2",
                            "local_get_3",
                            "i32_add",
                            "i32_const_1",
                            "i32_add",
                            "i32_add",
                            "local_set_1",
                            "end",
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
        ],
        lambda n: sum(
            (i + j + 1)
            for i in range(max(0, n))
            for j in range(i + 1, max(0, n))
            if ((i ^ j) & 1) == 0
        ),
        [(0,), (1,), (2,), (4,), (5,), (6,), (8,), (10,)],
    )

    # 20: multi-step mod3 / mod10 / even-parity weighted dispatch
    def _fizzbuzz_weight(n: int) -> int:
        acc = 0
        for i in range(1, max(0, n) + 1):
            if i % 3 == 0:
                acc += 3
            if i % 10 == 0:
                acc += 10
            else:
                acc += i & 3
            if (i & 1) == 0:
                acc += 2
        return acc

    add_ml(
        "20_mod3_mod10_dispatch",
        "Loop i=1..n adding 3 if i%3==0, 10 if i%10==0 else (i&3), and 2 whenever i is even.",
        ["i32"],
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_2",
                    "i32_const_3",
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "i32_const_3",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_10",
                    "i32_rem_u",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "i32_const_10",
                    "i32_add",
                    "local_set_1",
                    "else",
                    "local_get_1",
                    "local_get_2",
                    "i32_const_3",
                    "i32_and",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_and",
                    "i32_eqz",
                    "if_void",
                    "local_get_1",
                    "i32_const_2",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        _fizzbuzz_weight,
        [(0,), (1,), (3,), (5,), (9,), (10,), (15,), (22,)],
    )
    return specs


# ---------------------------------------------------------------------------
# Family 6: slice_byte_scan (20 tasks, linear memory u8 algorithms)
# ---------------------------------------------------------------------------
def _build_slice_byte_scan() -> list[TaskSpec]:
    byte_bufs = [
        [],
        [42],
        [0, 1, 2, 3],
        [10, 20, 10, 255, 5],
        [0, 0, 128, 129, 255],
        [7, 0, 9, 10, 0, 11],
        [200, 15, 16, 17, 3, 2],
        [1, 2, 3, 4, 5, 6, 7, 8],
    ]
    ptr_offs = [0, 0, 4, 0, 2, 1, 0, 8]
    specs: list[TaskSpec] = []

    def add_b2(
        tid: str, prompt: str, n_locs: int, toks: list[str], fn: Any, mutate: bool = False
    ) -> None:
        cases = []
        for idx, buf in enumerate(byte_bufs):
            ptr = ptr_offs[idx]
            full_mem = ([0] * ptr) + list(buf)
            if not full_mem:
                full_mem = [0]
            cases.append(_mem_case([("i32", ptr), ("i32", len(buf))], _pack_u8_hex(full_mem)))

        def _ref(c: dict[str, Any], f: Any = fn, mut: bool = mutate) -> tuple[int, str | None]:
            raw = bytearray.fromhex(c["memory_hex"])
            ptr_v = c["args"][0]["value"]
            ln_v = c["args"][1]["value"]
            ret = _s32(f(raw, ptr_v, ln_v))
            return ret, (raw.hex() if mut else None)

        specs.append(
            TaskSpec(
                tid=f"algo_u8_{tid}",
                family="slice_byte_scan",
                prompt=prompt,
                param_types=["i32", "i32"],
                result_type="i32",
                locals=["i32"] * n_locs,
                memory_pages=1,
                toks=toks,
                cases=cases,
                ref_fn=_ref,
            )
        )

    def _sum_u8(m: bytearray, p: int, n: int) -> int:
        return sum(m[p + i] for i in range(n))

    add_b2(
        "01_sum_u8",
        "Sum all unsigned bytes in linear-memory slice (ptr, len).",
        2,  # l2=acc, l3=i
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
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
        ],
        _sum_u8,
    )

    add_b2(
        "02_xor_u8",
        "Compute XOR checksum over unsigned bytes in slice (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_xor",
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
        lambda _m, _p, _n: 0,
    )

    def _xor_u8(m: bytearray, p: int, n: int) -> int:
        r = 0
        for i in range(n):
            r ^= m[p + i]
        return r

    specs[-1].ref_fn = lambda c: (
        _s32(
            _xor_u8(
                bytearray.fromhex(c["memory_hex"]), c["args"][0]["value"], c["args"][1]["value"]
            )
        ),
        None,
    )

    def _cnt_nz(m: bytearray, p: int, n: int) -> int:
        return sum(1 for i in range(n) if m[p + i] != 0)

    add_b2(
        "03_count_nonzero",
        "Count non-zero bytes in byte slice (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        _cnt_nz,
    )

    def _cnt_eq10(m: bytearray, p: int, n: int) -> int:
        return sum(1 for i in range(n) if m[p + i] == 10)

    add_b2(
        "04_count_eq_10",
        "Count occurrences of newline byte 10 (0x0A) in byte slice (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_const_10",
                    "i32_eq",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        _cnt_eq10,
    )

    def _max_u8(m: bytearray, p: int, n: int) -> int:
        return max((m[p + i] for i in range(n)), default=0)

    add_b2(
        "05_max_u8",
        "Return maximum unsigned byte in slice (ptr, len) or 0 when empty.",
        3,  # l2=best, l3=i, l4=cur
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "local_set_4",
                    "local_get_4",
                    "local_get_2",
                    "i32_gt_s",
                    "if_void",
                    "local_get_4",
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
        ],
        _max_u8,
    )

    def _min_u8(m: bytearray, p: int, n: int) -> int:
        return min((m[p + i] for i in range(n)), default=255)

    add_b2(
        "06_min_u8",
        "Return minimum unsigned byte in slice (ptr, len) or 255 when empty.",
        3,
        [
            "i32_const_255",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "local_set_4",
                    "local_get_4",
                    "local_get_2",
                    "i32_lt_s",
                    "if_void",
                    "local_get_4",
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
        ],
        _min_u8,
    )

    def _find_zero_u8(m: bytearray, p: int, n: int) -> int:
        for i in range(n):
            if m[p + i] == 0:
                return i
        return -1

    add_b2(
        "07_find_zero_u8",
        "Find index of first zero byte (nul) in slice (ptr, len) or return -1.",
        3,  # l2=res, l3=i, l4=found
        [
            "i32_const_-1",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            "i32_const_0",
            "local_set_4",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s", "local_get_4", "i32_eqz", "i32_and"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_eqz",
                    "if_void",
                    "local_get_3",
                    "local_set_2",
                    "i32_const_1",
                    "local_set_4",
                    "end",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ],
        _find_zero_u8,
    )

    def _cnt_gt16(m: bytearray, p: int, n: int) -> int:
        return sum(1 for i in range(n) if m[p + i] > 16)

    add_b2(
        "08_count_gt_16",
        "Count unsigned bytes strictly greater than 16 in slice (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_const_16",
                    "i32_gt_s",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        _cnt_gt16,
    )

    def _cnt_even(m: bytearray, p: int, n: int) -> int:
        return sum(1 for i in range(n) if (m[p + i] & 1) == 0)

    add_b2(
        "09_count_even_u8",
        "Count even unsigned bytes in slice (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_const_1",
                    "i32_and",
                    "i32_eqz",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        _cnt_even,
    )

    def _sum_even_idx(m: bytearray, p: int, n: int) -> int:
        return sum(m[p + i] for i in range(0, n, 2))

    add_b2(
        "10_sum_even_indices",
        "Sum unsigned bytes at even indices (0, 2, 4, ...) in slice (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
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
                    "i32_const_2",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ],
        _sum_even_idx,
    )

    # 11-20: In-place mutations + checksum / multi-byte loops!
    def _inplace_xor_255(m: bytearray, p: int, n: int) -> int:
        s = 0
        for i in range(n):
            v = m[p + i] ^ 255
            m[p + i] = v
            s += v
        return s

    add_b2(
        "11_inplace_xor255",
        "Bitwise invert every byte in-place (b ^ 255) in slice (ptr, len) and return sum.",
        3,  # l2=sum, l3=i, l4=v
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_const_255",
                    "i32_xor",
                    "local_set_4",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "local_get_4",
                    "i32_store8_0",
                    "local_get_2",
                    "local_get_4",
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
        ],
        _inplace_xor_255,
        mutate=True,
    )

    def _inplace_clamp_16(m: bytearray, p: int, n: int) -> int:
        c = 0
        for i in range(n):
            if m[p + i] > 16:
                m[p + i] = 16
                c += 1
        return c

    add_b2(
        "12_inplace_clamp16",
        "Clamp every byte in slice (ptr, len) down to max 16 in-place and return clamped count.",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_const_16",
                    "i32_gt_s",
                    "if_void",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_const_16",
                    "i32_store8_0",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        _inplace_clamp_16,
        mutate=True,
    )

    def _inplace_prefix_xor(m: bytearray, p: int, n: int) -> int:
        acc = 0
        for i in range(n):
            acc ^= m[p + i]
            m[p + i] = acc
        return acc

    add_b2(
        "13_inplace_prefix_xor",
        "Overwrite byte slice (ptr, len) in-place with running prefix XOR and return final XOR.",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_xor",
                    "local_set_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "local_get_2",
                    "i32_store8_0",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ],
        _inplace_prefix_xor,
        mutate=True,
    )

    def _inplace_reverse_u8(m: bytearray, p: int, n: int) -> int:
        lo, hi = 0, n - 1
        swaps = 0
        while lo < hi:
            a, b = m[p + lo], m[p + hi]
            m[p + lo], m[p + hi] = b, a
            lo += 1
            hi -= 1
            swaps += 1
        return swaps

    # Two-pointer in-place byte reverse using locals 2..5 (6 tokens total locals including params 0,1!)
    # params: 0=ptr, 1=len; locals: l2=lo, l3=hi, l4=tmp, l5=swaps
    add_b2(
        "14_inplace_reverse_u8",
        "Reverse unsigned byte slice (ptr, len) in-place via two pointers and return swap count.",
        4,
        [
            "i32_const_0",
            "local_set_2",
            "local_get_1",
            "i32_const_1",
            "i32_sub",
            "local_set_3",
            "i32_const_0",
            "local_set_5",
            *_while(
                ["local_get_2", "local_get_3", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_2",
                    "i32_add",
                    "i32_load8_u_0",
                    "local_set_4",
                    "local_get_0",
                    "local_get_2",
                    "i32_add",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_store8_0",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "local_get_4",
                    "i32_store8_0",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_sub",
                    "local_set_3",
                    "local_get_5",
                    "i32_const_1",
                    "i32_add",
                    "local_set_5",
                ],
            ),
            "local_get_5",
            "return",
        ],
        _inplace_reverse_u8,
        mutate=True,
    )

    def _inplace_add1(m: bytearray, p: int, n: int) -> int:
        for i in range(n):
            m[p + i] = (m[p + i] + 1) & 0xFF
        return n

    add_b2(
        "15_inplace_inc_u8",
        "Increment each byte in slice (ptr, len) by 1 mod 256 in-place and return len.",
        1,
        [
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_2",
                    "i32_add",
                    "local_get_0",
                    "local_get_2",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_const_1",
                    "i32_add",
                    "i32_store8_0",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        _inplace_add1,
        mutate=True,
    )

    def _inplace_mod10(m: bytearray, p: int, n: int) -> int:
        s = 0
        for i in range(n):
            v = m[p + i] % 10
            m[p + i] = v
            s += v
        return s

    add_b2(
        "16_inplace_mod10_u8",
        "Reduce every byte b in slice (ptr, len) to (b % 10) in-place and return total sum.",
        3,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_const_10",
                    "i32_rem_u",
                    "local_set_4",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "local_get_4",
                    "i32_store8_0",
                    "local_get_2",
                    "local_get_4",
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
        ],
        _inplace_mod10,
        mutate=True,
    )

    def _rolling_hash(m: bytearray, p: int, n: int) -> int:
        h = 0
        for i in range(n):
            h = _s32(h * 3 + m[p + i])
        return h

    add_b2(
        "17_poly_hash_u8",
        "Compute base-3 rolling polynomial hash over byte slice (ptr, len): h = h * 3 + b.",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "i32_const_3",
                    "i32_mul",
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
        ],
        _rolling_hash,
    )

    def _count_transitions(m: bytearray, p: int, n: int) -> int:
        if n <= 1:
            return 0
        return sum(1 for i in range(n - 1) if m[p + i] != m[p + i + 1])

    add_b2(
        "18_count_adj_diff_u8",
        "Count adjacent unequal byte pairs (b[i] != b[i+1]) in slice (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_const_1", "i32_sub", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_const_1",
                    "i32_add",
                    "i32_load8_u_0",
                    "i32_eq",
                    "i32_eqz",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        _count_transitions,
    )

    def _count_popcnt_u8_slice(m: bytearray, p: int, n: int) -> int:
        return sum(m[p + i].bit_count() for i in range(n))

    add_b2(
        "19_slice_total_bits_u8",
        "Count total set 1-bits across every byte in slice (ptr, len) using nested loop.",
        3,  # l2=tot, l3=i, l4=cur
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    "local_set_4",
                    *_while(
                        ["local_get_4", "i32_eqz", "i32_eqz"],
                        [
                            "local_get_2",
                            "i32_const_1",
                            "i32_add",
                            "local_set_2",
                            "local_get_4",
                            "local_get_4",
                            "i32_const_1",
                            "i32_sub",
                            "i32_and",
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
        ],
        _count_popcnt_u8_slice,
    )

    def _inplace_add_k(m: bytearray, p: int, n: int, k: int) -> int:
        for i in range(n):
            m[p + i] = (m[p + i] + k) & 0xFF
        return n

    specs.append(
        TaskSpec(
            tid="algo_u8_20_inplace_add_k",
            family="slice_byte_scan",
            prompt="Add i32 constant k mod 256 to every byte in-place across slice (ptr, len, k) and return len.",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locals=["i32"],  # l3=i
            memory_pages=1,
            toks=[
                "i32_const_0",
                "local_set_3",
                *_while(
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
                        "i32_add",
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
            cases=[
                _mem_case(
                    [("i32", 0 if i % 2 == 0 else 4), ("i32", len(buf)), ("i32", i + 3)],
                    _pack_u8_hex(([0] * (0 if i % 2 == 0 else 4)) + (buf if buf else [0])),
                )
                for i, buf in enumerate(byte_bufs)
            ],
            ref_fn=lambda c: (
                lambda m: (
                    _s32(
                        _inplace_add_k(
                            m, c["args"][0]["value"], c["args"][1]["value"], c["args"][2]["value"]
                        )
                    ),
                    m.hex(),
                )
            )(bytearray.fromhex(c["memory_hex"])),
        )
    )
    return specs


# ---------------------------------------------------------------------------
# Family 7: slice_i32_i64_algo (20 tasks, word array algorithms)
# ---------------------------------------------------------------------------
def _build_slice_i32_i64_algo() -> list[TaskSpec]:
    i32_arrs = [
        [],
        [42],
        [5, -3, 10, 2],
        [-10, -2, -5, -1],
        [3, 1, 4, 1, 5],
        [8, 6, 4, 2, 0],
        [0, -7, 7, -14, 21],
        [1, 3, 5, 7, 9, 11],
    ]
    ptrs = [0, 0, 8, 0, 4, 0, 8, 0]
    specs: list[TaskSpec] = []

    def add_w(
        tid: str,
        prompt: str,
        n_locs: int,
        toks: list[str],
        fn: Any,
        *,
        mutate: bool = False,
        res: str = "i32",
        is_i64: bool = False,
        extra_locals: list[str] | None = None,
    ) -> None:
        cases = []
        for idx, arr in enumerate(i32_arrs):
            step = 8 if is_i64 else 4
            p = ptrs[idx] * 2 if is_i64 else ptrs[idx]
            pad = ([0] * (p // step)) + list(arr)
            if not pad:
                pad = [0]
            hex_s = _pack_i64_hex(pad) if is_i64 else _pack_i32_hex(pad)
            cases.append(_mem_case([("i32", p), ("i32", len(arr))], hex_s))

        def _ref(c: dict[str, Any], f: Any = fn) -> tuple[int, str | None]:
            raw = bytearray.fromhex(c["memory_hex"])
            p = c["args"][0]["value"]
            n = c["args"][1]["value"]
            fmt = "<q" if is_i64 else "<i"
            step = 8 if is_i64 else 4
            vals = [struct.unpack_from(fmt, raw, p + i * step)[0] for i in range(n)]
            ret = f(vals)
            if mutate:
                for i, v in enumerate(vals):
                    struct.pack_into(fmt, raw, p + i * step, _s64(v) if is_i64 else _s32(v))
            return (_s64(ret) if res == "i64" else _s32(ret)), (raw.hex() if mutate else None)

        specs.append(
            TaskSpec(
                tid=f"algo_arr_{tid}",
                family="slice_i32_i64_algo",
                prompt=prompt,
                param_types=["i32", "i32"],
                result_type=res,
                locals=extra_locals if extra_locals is not None else (["i32"] * n_locs),
                memory_pages=1,
                toks=toks,
                cases=cases,
                ref_fn=_ref,
            )
        )

    def _addr32(idx_get: str = "local_get_3") -> list[str]:
        return ["local_get_0", idx_get, "i32_const_2", "i32_shl", "i32_add"]

    # 1: sum_i32
    add_w(
        "01_sum_i32",
        "Sum all i32 elements in linear-memory array (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    *_addr32(),
                    "i32_load_0",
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
        ],
        sum,
    )

    # 2: max_i32 (when empty return 0, else max a[i])
    def _max_arr(vals: list[int]) -> int:
        return max(vals) if vals else 0

    add_w(
        "02_max_i32",
        "Return maximum signed i32 element in array (ptr, len) or 0 if empty.",
        3,  # l2=best, l3=i, l4=cur
        [
            "local_get_1",
            "i32_const_0",
            "i32_gt_s",
            "if_i32",
            "local_get_0",
            "i32_load_0",
            "local_set_2",
            "i32_const_1",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    "local_set_4",
                    "local_get_4",
                    "local_get_2",
                    "i32_gt_s",
                    "if_void",
                    "local_get_4",
                    "local_set_2",
                    "end",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "else",
            "i32_const_0",
            "end",
            "return",
        ],
        _max_arr,
    )

    # 3: min_i32
    def _min_arr(vals: list[int]) -> int:
        return min(vals) if vals else 0

    add_w(
        "03_min_i32",
        "Return minimum signed i32 element in array (ptr, len) or 0 if empty.",
        3,
        [
            "local_get_1",
            "i32_const_0",
            "i32_gt_s",
            "if_i32",
            "local_get_0",
            "i32_load_0",
            "local_set_2",
            "i32_const_1",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    "local_set_4",
                    "local_get_4",
                    "local_get_2",
                    "i32_lt_s",
                    "if_void",
                    "local_get_4",
                    "local_set_2",
                    "end",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "else",
            "i32_const_0",
            "end",
            "return",
        ],
        _min_arr,
    )

    # 4: count_positive_i32
    add_w(
        "04_count_positive",
        "Count strictly positive (> 0) i32 elements in array (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    "i32_const_0",
                    "i32_gt_s",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        lambda vs: sum(1 for x in vs if x > 0),
    )

    # 5: count_even_i32
    add_w(
        "05_count_even_i32",
        "Count even signed i32 values in array (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    "i32_const_1",
                    "i32_and",
                    "i32_eqz",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        lambda vs: sum(1 for x in vs if (x & 1) == 0),
    )

    # 6: sum_abs_i32
    add_w(
        "06_sum_abs_i32",
        "Compute L1 sum of |a[i]| across i32 array (ptr, len).",
        3,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    "local_set_4",
                    "local_get_4",
                    "i32_const_0",
                    "i32_lt_s",
                    "if_void",
                    "i32_const_0",
                    "local_get_4",
                    "i32_sub",
                    "local_set_4",
                    "end",
                    "local_get_2",
                    "local_get_4",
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
        ],
        lambda vs: sum(abs(x) for x in vs),
    )

    # 7: sum_squares_i32
    add_w(
        "07_sum_sq_i32",
        "Compute squared L2 norm sum a[i]*a[i] across i32 array (ptr, len).",
        3,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    "local_set_4",
                    "local_get_2",
                    "local_get_4",
                    "local_get_4",
                    "i32_mul",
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
        ],
        lambda vs: sum(x * x for x in vs),
    )

    # 8: find_argmax_i32 (returns -1 when empty)
    def _argmax_arr(vals: list[int]) -> int:
        if not vals:
            return -1
        best_i = 0
        for i in range(1, len(vals)):
            if vals[i] > vals[best_i]:
                best_i = i
        return best_i

    add_w(
        "08_argmax_i32",
        "Return 0-based index of maximum i32 element in array (ptr, len) or -1 if empty.",
        4,  # l2=best_val, l3=i, l4=best_idx, l5=cur
        [
            "local_get_1",
            "i32_const_0",
            "i32_gt_s",
            "if_i32",
            "local_get_0",
            "i32_load_0",
            "local_set_2",
            "i32_const_0",
            "local_set_4",
            "i32_const_1",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    "local_set_5",
                    "local_get_5",
                    "local_get_2",
                    "i32_gt_s",
                    "if_void",
                    "local_get_5",
                    "local_set_2",
                    "local_get_3",
                    "local_set_4",
                    "end",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_4",
            "else",
            "i32_const_-1",
            "end",
            "return",
        ],
        _argmax_arr,
    )

    # 9: is_sorted_i32 (ascending <=)
    def _is_sorted(vals: list[int]) -> int:
        return int(all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)))

    add_w(
        "09_is_sorted_i32",
        "Return 1 if i32 array (ptr, len) is sorted non-decreasing (a[i] <= a[i+1]), else 0.",
        2,  # l2=ok, l3=i
        [
            "i32_const_1",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_const_1", "i32_sub", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    *_addr32(),
                    "i32_load_4",
                    "i32_gt_s",
                    "if_void",
                    "i32_const_0",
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
        ],
        _is_sorted,
    )

    # 10: count adjacent inversions (a[i] > a[i+1])
    add_w(
        "10_count_adj_inv_i32",
        "Count adjacent inversions a[i] > a[i+1] in i32 array (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_const_1", "i32_sub", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    *_addr32(),
                    "i32_load_4",
                    "i32_gt_s",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        lambda vs: sum(1 for i in range(len(vs) - 1) if vs[i] > vs[i + 1]),
    )

    # 11: max adjacent |a[i] - a[i+1]|
    def _max_adj_diff(vals: list[int]) -> int:
        best = 0
        for i in range(len(vals) - 1):
            d = abs(vals[i] - vals[i + 1])
            if d > best:
                best = d
        return best

    add_w(
        "11_max_adj_diff_i32",
        "Return maximum adjacent difference |a[i] - a[i+1]| in i32 array (ptr, len).",
        3,  # l2=best, l3=i, l4=diff
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_const_1", "i32_sub", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    *_addr32(),
                    "i32_load_4",
                    "i32_sub",
                    "local_set_4",
                    "local_get_4",
                    "i32_const_0",
                    "i32_lt_s",
                    "if_void",
                    "i32_const_0",
                    "local_get_4",
                    "i32_sub",
                    "local_set_4",
                    "end",
                    "local_get_4",
                    "local_get_2",
                    "i32_gt_s",
                    "if_void",
                    "local_get_4",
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
        ],
        _max_adj_diff,
    )

    # 12: weighted_sum_index: sum (i + 1) * a[i]
    add_w(
        "12_weighted_sum_i32",
        "Compute 1-indexed weighted sum sum_{i=0}^{len-1} (i + 1) * a[i] on i32 array (ptr, len).",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    *_addr32(),
                    "i32_load_0",
                    "i32_mul",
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
        ],
        lambda vs: sum((i + 1) * x for i, x in enumerate(vs)),
    )

    # 13-17: in-place word array mutations
    def _negate_mut(vs: list[int]) -> int:
        for i in range(len(vs)):
            vs[i] = -vs[i]
        return sum(vs)

    add_w(
        "13_inplace_negate_i32",
        "Negate every element in i32 array (ptr, len) in-place and return new sum.",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_const_0",
                    *_addr32(),
                    "i32_load_0",
                    "i32_sub",
                    "i32_store_0",
                    "local_get_2",
                    *_addr32(),
                    "i32_load_0",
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
        ],
        _negate_mut,
        mutate=True,
    )

    def _relu_mut(vs: list[int]) -> int:
        z = 0
        for i in range(len(vs)):
            if vs[i] < 0:
                vs[i] = 0
                z += 1
        return z

    add_w(
        "14_inplace_relu_i32",
        "Clamp negative i32 elements to 0 in-place in array (ptr, len) and return zeroed count.",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    "i32_const_0",
                    "i32_lt_s",
                    "if_void",
                    *_addr32(),
                    "i32_const_0",
                    "i32_store_0",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        _relu_mut,
        mutate=True,
    )

    def _prefix_sum_mut(vs: list[int]) -> int:
        acc = 0
        for i in range(len(vs)):
            acc += vs[i]
            vs[i] = acc
        return acc

    add_w(
        "15_inplace_prefix_sum_i32",
        "Replace i32 array (ptr, len) in-place with inclusive prefix sums and return final sum.",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    *_addr32(),
                    "i32_load_0",
                    "i32_add",
                    "local_set_2",
                    *_addr32(),
                    "local_get_2",
                    "i32_store_0",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                ],
            ),
            "local_get_2",
            "return",
        ],
        _prefix_sum_mut,
        mutate=True,
    )

    def _scale2_mut(vs: list[int]) -> int:
        for i in range(len(vs)):
            vs[i] *= 2
        return sum(vs)

    add_w(
        "16_inplace_scale2_i32",
        "Double every element in i32 array (ptr, len) in-place and return scaled sum.",
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    *_addr32(),
                    *_addr32(),
                    "i32_load_0",
                    "i32_const_1",
                    "i32_shl",
                    "i32_store_0",
                    "local_get_2",
                    *_addr32(),
                    "i32_load_0",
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
        ],
        _scale2_mut,
        mutate=True,
    )

    def _bubble_pass_mut(vs: list[int]) -> int:
        swaps = 0
        for i in range(len(vs) - 1):
            if vs[i] > vs[i + 1]:
                vs[i], vs[i + 1] = vs[i + 1], vs[i]
                swaps += 1
        return swaps

    add_w(
        "17_bubble_sort_pass_i32",
        "Perform one adjacent bubble-sort pass over i32 array (ptr, len), swapping a[i] > a[i+1], and return swaps.",
        4,  # l2=swaps, l3=i, l4=va, l5=vb
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_const_1", "i32_sub", "i32_lt_s"],
                [
                    *_addr32(),
                    "i32_load_0",
                    "local_set_4",
                    *_addr32(),
                    "i32_load_4",
                    "local_set_5",
                    "local_get_4",
                    "local_get_5",
                    "i32_gt_s",
                    "if_void",
                    *_addr32(),
                    "local_get_5",
                    "i32_store_0",
                    *_addr32(),
                    "local_get_4",
                    "i32_store_4",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        _bubble_pass_mut,
        mutate=True,
    )

    # 18: i64 array sum (uses i32_const_3 for << 3!)
    add_w(
        "18_sum_i64_arr",
        "Sum all signed 64-bit i64 integers in linear-memory array (ptr, len).",
        2,  # l2=acc:i64, l3=i:i32
        [
            "i64_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_const_3",
                    "i32_shl",
                    "i32_add",
                    "i64_load_0",
                    "i64_add",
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
        sum,
        res="i64",
        is_i64=True,
        extra_locals=["i64", "i32"],
    )

    # 19: inplace_add1_i64_arr
    def _i64_inc_mut(vs: list[int]) -> int:
        for i in range(len(vs)):
            vs[i] += 1
        return sum(vs)

    add_w(
        "19_inplace_inc_i64_arr",
        "Increment every i64 element by 1 in linear-memory array (ptr, len) and return total sum.",
        2,
        [
            "i64_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_3",
                    "i32_const_3",
                    "i32_shl",
                    "i32_add",
                    "local_get_0",
                    "local_get_3",
                    "i32_const_3",
                    "i32_shl",
                    "i32_add",
                    "i64_load_0",
                    "i64_const_1",
                    "i64_add",
                    "i64_store_0",
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_const_3",
                    "i32_shl",
                    "i32_add",
                    "i64_load_0",
                    "i64_add",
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
        _i64_inc_mut,
        mutate=True,
        res="i64",
        is_i64=True,
        extra_locals=["i64", "i32"],
    )

    # 20: dot product over two separate i32 arrays (ptr_a, ptr_b, len) using l3=acc, l4=i!
    dot_pairs = [
        ([], []),
        ([3], [7]),
        ([1, 2, 3], [4, 5, 6]),
        ([2, -3, 4], [5, 2, -1]),
        ([10, 0, -5, 2], [3, 9, 4, -8]),
        ([1, 1, 1, 1], [2, 3, 4, 5]),
        ([-2, 3, -4, 5], [6, -7, 8, -9]),
        ([7, 8, 9, 10, 11], [1, 2, 0, -1, 3]),
    ]
    dot_cases = []
    for a_v, b_v in dot_pairs:
        pa, pb = 0, max(4, len(a_v) * 4 + 4)
        buf = [0] * (pb // 4 + max(1, len(b_v)))
        for idx, v in enumerate(a_v):
            buf[idx] = v
        for idx, v in enumerate(b_v):
            buf[(pb // 4) + idx] = v
        dot_cases.append(
            _mem_case([("i32", pa), ("i32", pb), ("i32", len(a_v))], _pack_i32_hex(buf))
        )

    def _dot_ref(c: dict[str, Any]) -> tuple[int, str | None]:
        raw = bytearray.fromhex(c["memory_hex"])
        pa, pb, n = c["args"][0]["value"], c["args"][1]["value"], c["args"][2]["value"]
        tot = 0
        for i in range(n):
            va = struct.unpack_from("<i", raw, pa + i * 4)[0]
            vb = struct.unpack_from("<i", raw, pb + i * 4)[0]
            tot += va * vb
        return _s32(tot), None

    specs.append(
        TaskSpec(
            tid="algo_arr_20_dot_product_i32",
            family="slice_i32_i64_algo",
            prompt="Compute integer dot product sum_{i=0}^{len-1} a[i] * b[i] across two i32 arrays (ptr_a, ptr_b, len).",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locals=["i32", "i32"],  # l3=acc, l4=i
            memory_pages=1,
            toks=[
                "i32_const_0",
                "local_set_3",
                "i32_const_0",
                "local_set_4",
                *_while(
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
                        "i32_mul",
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
            ],
            cases=dot_cases,
            ref_fn=_dot_ref,
        )
    )
    return specs


# ---------------------------------------------------------------------------
# Family 8: compositional_dag (20 tasks: multi-helper & host-import loops/DAGs)
# ---------------------------------------------------------------------------
def _make_helper(params: list[str], res: str, body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"sig": {"params": params, "results": [res]}, "locals": [], "body": body}


def _make_imp(mod: str, name: str, params: list[str], res: str) -> dict[str, Any]:
    return {"module": mod, "name": name, "sig": {"params": params, "results": [res]}}


def _build_compositional_dag() -> list[TaskSpec]:
    h_sq = _make_helper(
        ["i32"],
        "i32",
        [
            {"op": "local_get", "index": 0},
            {"op": "local_get", "index": 0},
            {"op": "i32_mul"},
            {"op": "return"},
        ],
    )
    h_inc = _make_helper(
        ["i32"],
        "i32",
        [
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 1},
            {"op": "i32_add"},
            {"op": "return"},
        ],
    )
    h_dbl = _make_helper(
        ["i32"],
        "i32",
        [
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 1},
            {"op": "i32_shl"},
            {"op": "return"},
        ],
    )
    h_max = _make_helper(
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
    )
    h_mix2 = _make_helper(
        ["i32", "i32"],
        "i32",
        [
            {"op": "local_get", "index": 0},
            {"op": "i32_const", "value": 3},
            {"op": "i32_mul"},
            {"op": "local_get", "index": 1},
            {"op": "i32_xor"},
            {"op": "return"},
        ],
    )

    n_pts1 = [0, 1, 2, 3, 4, 5, 6, 8]
    pts2 = [(3, 4), (-5, 7), (10, -2), (0, 6), (8, 8), (12, 5), (-3, -9), (15, 20)]
    specs: list[TaskSpec] = []

    def add_comp(
        tid: str,
        prompt: str,
        params: list[str],
        n_locs: int,
        toks: list[str],
        fn: Any,
        pts: list[tuple[int, ...]],
        helpers: list[dict[str, Any]] | None = None,
        imports: list[dict[str, Any]] | None = None,
    ) -> None:
        specs.append(
            TaskSpec(
                tid=f"algo_comp_{tid}",
                family="compositional_dag",
                prompt=prompt,
                param_types=params,
                result_type="i32",
                locals=["i32"] * n_locs,
                memory_pages=None,
                toks=toks,
                cases=[_scalar_case([("i32", int(v)) for v in row]) for row in pts],
                ref_fn=lambda c, f=fn: (_s32(f(*[a["value"] for a in c["args"]])), None),
                helpers=helpers or [],
                imports=imports or [],
            )
        )

    # 1..10: call_local helper DAGs & helper loops
    add_comp(
        "01_helper_map_sum",
        "Sum helper0(i) over i = 0..n-1 inside a loop.",
        ["i32"],
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    "call_local_0",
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
        ],
        lambda n: sum(i * i for i in range(max(0, n))),
        [(x,) for x in n_pts1],
        helpers=[h_sq],
    )
    add_comp(
        "02_helper_filter_odd_sum",
        "Loop i=0..n-1 and sum helper0(i) whenever helper1(i) is odd.",
        ["i32"],
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_2",
                    "call_local_1",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_1",
                    "local_get_2",
                    "call_local_0",
                    "i32_add",
                    "local_set_1",
                    "end",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: sum(i * i for i in range(max(0, n)) if ((i + 1) & 1) == 1),
        [(x,) for x in n_pts1],
        helpers=[h_sq, h_inc],
    )
    add_comp(
        "03_helper_3stage_chain",
        "Apply helper0, then helper1, then helper2 to (a + b) sequentially.",
        ["i32", "i32"],
        0,
        [
            "local_get_0",
            "local_get_1",
            "i32_add",
            "call_local_0",
            "call_local_1",
            "call_local_2",
            "return",
        ],
        lambda a, b: (((a + b) * (a + b)) + 1) << 1,
        pts2,
        helpers=[h_sq, h_inc, h_dbl],
    )
    add_comp(
        "04_helper_fold_max",
        "Fold helper0(acc, helper1(i)) over i=0..n-1 inside a loop.",
        ["i32"],
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    "call_local_1",
                    "call_local_0",
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda n: max([0, *[3 * i ^ 0 for i in range(max(0, n))]]),
        [(x,) for x in n_pts1],
        helpers=[h_max, h_dbl],
    )
    # Fix #04 ref to match h_dbl
    specs[-1].ref_fn = lambda c: (
        _s32(max([0, *[2 * i for i in range(max(0, c["args"][0]["value"]))]])),
        None,
    )

    add_comp(
        "05_helper_fold_mix2",
        "Fold acc = helper0(acc, i) across i=1..=n using binary helper0.",
        ["i32"],
        2,
        [
            "i32_const_1",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_1",
                    "local_get_2",
                    "call_local_0",
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda _n: 0,
        [(x,) for x in n_pts1],
        helpers=[h_mix2],
    )

    def _fold_mix(n: int) -> int:
        acc = 1
        for i in range(1, max(0, n) + 1):
            acc = _s32((acc * 3) ^ i)
        return acc

    specs[-1].ref_fn = lambda c: (_s32(_fold_mix(c["args"][0]["value"])), None)

    add_comp(
        "06_helper_branch_sel",
        "Return helper0(a) if a > b else helper1(b).",
        ["i32", "i32"],
        0,
        [
            "local_get_0",
            "local_get_1",
            "i32_gt_s",
            "if_i32",
            "local_get_0",
            "call_local_0",
            "else",
            "local_get_1",
            "call_local_1",
            "end",
            "return",
        ],
        lambda a, b: (a * a) if a > b else (b << 1),
        pts2,
        helpers=[h_sq, h_dbl],
    )
    add_comp(
        "07_helper_norm2_3args",
        "Combine 3 inputs (a, b, c) via helper0(helper1(a, b), helper1(b, c)) + helper2(c).",
        ["i32", "i32", "i32"],
        0,
        [
            "local_get_0",
            "local_get_1",
            "call_local_1",
            "local_get_1",
            "local_get_2",
            "call_local_1",
            "call_local_0",
            "local_get_2",
            "call_local_2",
            "i32_add",
            "return",
        ],
        lambda a, b, c: _s32((max(a, b) * 3) ^ max(b, c)) + _s32(c + 1),
        [
            (1, 4, 2),
            (10, 3, -2),
            (-5, -1, -9),
            (0, 0, 5),
            (7, 2, 8),
            (3, 9, 4),
            (-2, 6, 1),
            (11, 5, 3),
        ],
        helpers=[h_mix2, h_max, h_inc],
    )
    add_comp(
        "08_helper_compose_twice",
        "Compute helper0(helper0(a)) - helper1(b) cleanly.",
        ["i32", "i32"],
        0,
        [
            "local_get_0",
            "call_local_0",
            "call_local_0",
            "local_get_1",
            "call_local_1",
            "i32_sub",
            "return",
        ],
        lambda a, b: (a**4) - (b + 1),
        pts2,
        helpers=[h_sq, h_inc],
    )
    add_comp(
        "09_helper_loop_xor_sum",
        "Accumulate acc ^= helper0(i) + helper1(i) over i=0..n-1.",
        ["i32"],
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    "call_local_0",
                    "local_get_2",
                    "call_local_1",
                    "i32_add",
                    "i32_xor",
                    "local_set_1",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "return",
        ],
        lambda _n: 0,
        [(x,) for x in n_pts1],
        helpers=[h_sq, h_inc],
    )

    def _xor_sq_inc(n: int) -> int:
        r = 0
        for i in range(max(0, n)):
            r ^= i * i + (i + 1)
        return r

    specs[-1].ref_fn = lambda c: (_s32(_xor_sq_inc(c["args"][0]["value"])), None)

    add_comp(
        "10_helper_nested_2call",
        "Compute helper0(helper1(a, b), helper1(a - 1, b + 1)) for two inputs (a, b).",
        ["i32", "i32"],
        0,
        [
            "local_get_0",
            "local_get_1",
            "call_local_1",
            "local_get_0",
            "i32_const_1",
            "i32_sub",
            "local_get_1",
            "i32_const_1",
            "i32_add",
            "call_local_1",
            "call_local_0",
            "return",
        ],
        lambda a, b: max(a, b) * 3 ^ max(a - 1, b + 1),
        pts2,
        helpers=[h_mix2, h_max],
    )

    # 11..20: host imports (std.math / std.bits / std.hash / std.signal)
    imp_pop = _make_imp("std.bits", "popcnt", ["i32"], "i32")
    imp_clz = _make_imp("std.bits", "clz", ["i32"], "i32")
    imp_rotl = _make_imp("std.bits", "rotl", ["i32", "i32"], "i32")
    imp_gcd = _make_imp("std.math", "gcd", ["i32", "i32"], "i32")
    imp_lcm = _make_imp("std.math", "lcm", ["i32", "i32"], "i32")
    imp_isqrt = _make_imp("std.math", "isqrt", ["i32"], "i32")
    imp_abs = _make_imp("std.math", "abs", ["i32"], "i32")
    imp_fnv = _make_imp("std.hash", "fnv1a_step", ["i32", "i32"], "i32")
    imp_sat_add = _make_imp("std.signal", "sat_add", ["i32", "i32"], "i32")

    add_comp(
        "11_imp_popcnt_loop",
        "Sum std.bits::popcnt(i) across integers i = 1..=n via host import0 inside a loop.",
        ["i32"],
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_1",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_1",
                    "local_get_2",
                    "call_import_0",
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
        ],
        lambda n: sum(i.bit_count() for i in range(1, max(0, n) + 1)),
        [(0,), (1,), (3,), (7,), (10,), (15,), (20,), (31,)],
        imports=[imp_pop],
    )
    add_comp(
        "12_imp_gcd_loop",
        "Count i in 1..=b where host import0 std.math::gcd(a, i) > 1.",
        ["i32", "i32"],
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_1",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_gt_s", "i32_eqz"],
                [
                    "local_get_0",
                    "local_get_3",
                    "call_import_0",
                    "i32_const_1",
                    "i32_gt_s",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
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
        ],
        lambda a, b: sum(1 for i in range(1, max(0, b) + 1) if math.gcd(abs(a), i) > 1),
        [(6, 10), (12, 12), (10, 5), (7, 10), (15, 9), (1, 10), (0, 6), (18, 12)],
        imports=[imp_gcd],
    )
    add_comp(
        "13_imp_fnv1a_chain",
        "Hash loop index i=0..n-1 with seed a via std.hash::fnv1a_step host import0.",
        ["i32", "i32"],
        1,
        [
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_1", "i32_lt_s"],
                [
                    "local_get_0",
                    "local_get_2",
                    "call_import_0",
                    "local_set_0",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_0",
            "return",
        ],
        lambda _a, _n: 0,
        [(0, 0), (1, 4), (42, 5), (0x811C9DC5 - 2**32, 3), (7, 8), (100, 1), (-1, 4), (17, 6)],
        imports=[imp_fnv],
    )

    def _fnv_loop(a: int, n: int) -> int:
        h = _s32(a)
        for i in range(max(0, n)):
            h = _s32((h ^ (i & 0xFF)) * 0x01000193)
        return h

    specs[-1].ref_fn = lambda c: (
        _s32(_fnv_loop(c["args"][0]["value"], c["args"][1]["value"])),
        None,
    )

    add_comp(
        "14_imp_gcd_lcm_sum",
        "Return import0 std.math::gcd(a, b) + import1 std.math::lcm(a, b).",
        ["i32", "i32"],
        0,
        [
            "local_get_0",
            "local_get_1",
            "call_import_0",
            "local_get_0",
            "local_get_1",
            "call_import_1",
            "i32_add",
            "return",
        ],
        lambda a, b: math.gcd(abs(a), abs(b)) + math.lcm(abs(a), abs(b)),
        [(4, 6), (12, 18), (7, 13), (0, 5), (9, 9), (15, 25), (8, 12), (21, 14)],
        imports=[imp_gcd, imp_lcm],
    )
    add_comp(
        "15_imp_isqrt_abs_sum",
        "Compute std.math::isqrt(std.math::abs(a) + std.math::abs(b)) using import0 and import1.",
        ["i32", "i32"],
        0,
        [
            "local_get_0",
            "call_import_1",
            "local_get_1",
            "call_import_1",
            "i32_add",
            "call_import_0",
            "return",
        ],
        lambda a, b: math.isqrt(abs(a) + abs(b)),
        pts2,
        imports=[imp_isqrt, imp_abs],
    )
    add_comp(
        "16_imp_popcnt_rotl",
        "XOR a with 255, rotate left by b via import0 std.bits::rotl, and return import1 std.bits::popcnt(rot) + 1.",
        ["i32", "i32"],
        0,
        [
            "local_get_0",
            "i32_const_255",
            "i32_xor",
            "local_get_1",
            "call_import_0",
            "call_import_1",
            "i32_const_1",
            "i32_add",
            "return",
        ],
        lambda a, b: (_u32(a) ^ 255).bit_count() + 1,
        [
            (0xFF, 4),
            (0, 7),
            (-1, 3),
            (0x1234, 8),
            (0x80000001 - 2**32, 1),
            (42, 5),
            (0xF0F0, 12),
            (1, 31),
        ],
        imports=[imp_rotl, imp_pop],
    )
    add_comp(
        "17_imp_clz_gt_popcnt",
        "Compute import0 clz(x) - import1 popcnt(x) for integer x.",
        ["i32"],
        0,
        ["local_get_0", "call_import_0", "local_get_0", "call_import_1", "i32_sub", "return"],
        lambda x: (32 - _u32(x).bit_length()) - _u32(x).bit_count(),
        [(0,), (1,), (7,), (16,), (255,), (1024,), (-1,), (0x0F0F0F0F,)],
        imports=[imp_clz, imp_pop],
    )
    add_comp(
        "18_imp_and_helper_loop",
        "Sum helper0(import0 popcnt(i)) for i = 0..n-1 combining local helper and host import.",
        ["i32"],
        2,
        [
            "i32_const_0",
            "local_set_1",
            "i32_const_0",
            "local_set_2",
            *_while(
                ["local_get_2", "local_get_0", "i32_lt_s"],
                [
                    "local_get_1",
                    "local_get_2",
                    "call_import_0",
                    "call_local_0",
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
        ],
        lambda n: sum(i.bit_count() ** 2 for i in range(max(0, n))),
        [(x,) for x in n_pts1],
        helpers=[h_sq],
        imports=[imp_pop],
    )
    add_comp(
        "19_imp_sat_add_loop",
        "Accumulate saturating additions via std.signal::sat_add(acc, a + i) for i=0..b-1.",
        ["i32", "i32"],
        2,
        [
            "i32_const_0",
            "local_set_2",
            "i32_const_0",
            "local_set_3",
            *_while(
                ["local_get_3", "local_get_1", "i32_lt_s"],
                [
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "call_import_0",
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
        lambda a, b: sum(a + i for i in range(max(0, b))),
        [(0, 0), (1, 5), (-3, 4), (10, 6), (2**30, 3), (-(2**30), 3), (5, 1), (100, 3)],
        imports=[imp_sat_add],
    )

    # Use clamped 32-bit saturating ref for #19!
    def _sat32_loop(a: int, b: int) -> int:
        acc = 0
        for i in range(max(0, b)):
            v = acc + _s32(a + i)
            acc = max(-(1 << 31), min((1 << 31) - 1, v))
        return acc

    specs[-1].ref_fn = lambda c: (
        _s32(_sat32_loop(c["args"][0]["value"], c["args"][1]["value"])),
        None,
    )

    add_comp(
        "20_imp_helper_cond_branch",
        "If a < 0 return import0 abs(a), else return helper0(import1 isqrt(a)).",
        ["i32"],
        0,
        [
            "local_get_0",
            "i32_const_0",
            "i32_lt_s",
            "if_i32",
            "local_get_0",
            "call_import_0",
            "else",
            "local_get_0",
            "call_import_1",
            "call_local_0",
            "end",
            "return",
        ],
        lambda a: abs(a) if a < 0 else (math.isqrt(a) ** 2),
        [(-15,), (-1,), (0,), (1,), (8,), (9,), (20,), (100,)],
        helpers=[h_sq],
        imports=[imp_abs, imp_isqrt],
    )
    return specs


def main() -> None:
    binary = ROOT / "target" / "release" / "manifold"
    out_path = ROOT / "benchmarks" / "algo_bench_v1" / "suite.json"

    all_specs = (
        _build_mbpp_i32_math()
        + _build_mbpp_bitwise()
        + _build_mbpp_i64_f32()
        + _build_iter_loops_classic()
        + _build_multi_loop_long()
        + _build_slice_byte_scan()
        + _build_slice_i32_i64_algo()
        + _build_compositional_dag()
    )
    assert len(all_specs) == 160, f"Expected 160 tasks, got {len(all_specs)}"

    # Load prior benchmark suites to guarantee zero prompt/token leakage
    plb = json.loads((ROOT / "benchmarks" / "prompt_latent_bench_v1" / "suite.json").read_text())
    ord_suite = build_order_sensitivity_suite()
    sl_suite = json.loads((ROOT / "benchmarks" / "slice_bench_v1" / "suite.json").read_text())
    cp_suite = json.loads(
        (ROOT / "benchmarks" / "compositional_bench_v1" / "suite.json").read_text()
    )

    forbidden_prompts = (
        {
            str(t["prompt"]).strip().lower()
            for t in plb.get("zero_shot_tasks", []) + plb.get("disambiguation_tasks", [])
        }
        | {str(t["prompt"]).strip().lower() for t in ord_suite}
        | {str(t["prompt"]).strip().lower() for t in sl_suite.get("tasks", []) if t.get("prompt")}
        | {str(t["prompt"]).strip().lower() for t in cp_suite.get("tasks", []) if t.get("prompt")}
    )
    forbidden_tokens = {tuple(t.get("token_names") or []) for t in sl_suite.get("tasks", [])} | {
        tuple(t.get("ref_tokens") or []) for t in cp_suite.get("tasks", [])
    }

    seen_prompts: set[str] = set()
    seen_toks: set[tuple[str, ...]] = set()
    built_tasks: list[dict[str, Any]] = []

    with MaskOracle(binary=binary) as oracle, ManifoldClient(binary=binary) as client:
        for idx, sp in enumerate(all_specs):
            assert len(sp.param_types) + len(sp.locals) <= 6, f"{sp.tid} exceeds 6 locals"
            for tn in sp.toks:
                if tn not in TYPED_NAME_TO_ID:
                    raise ValueError(f"Task {sp.tid} references unknown token {tn!r}")
            assert len(sp.toks) <= 128, f"Task {sp.tid} has {len(sp.toks)} > 128 tokens"
            pl = sp.prompt.strip().lower()
            tt = tuple(sp.toks)
            if pl in forbidden_prompts or pl in seen_prompts:
                raise AssertionError(f"Prompt collision in {sp.tid}: {sp.prompt!r}")
            if tt in forbidden_tokens or tt in seen_toks:
                raise AssertionError(f"Token collision in {sp.tid}: {tt}")
            seen_prompts.add(pl)
            seen_toks.add(tt)

            imps_cfg = [
                {
                    "module": im["module"],
                    "name": im["name"],
                    "params": len(im["sig"]["params"]),
                    "result": str(im["sig"]["results"][0]),
                }
                for im in (sp.imports or [])
            ]
            assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
            mask_req = {
                "mode": "typed_wasm",
                "param_types": sp.param_types,
                "result_type": sp.result_type,
                "num_locals": len(sp.locals),
                "locals": sp.locals,
                "allow_memory": sp.memory_pages is not None,
                "max_body_tokens": 128,
                "max_control_depth": 6,
                "imports": imps_cfg,
                "helpers": [h["sig"] for h in (sp.helpers or [])],
                "prefix_names": sp.toks,
                "decode": True,
            }
            oracle._proc.stdin.write(json.dumps(mask_req, separators=(",", ":")) + "\n")
            oracle._proc.stdin.flush()
            m_resp = json.loads(oracle._proc.stdout.readline())
            if not (
                m_resp.get("ok")
                and m_resp.get("finished")
                and isinstance(m_resp.get("module"), dict)
            ):
                raise RuntimeError(f"MaskOracle rejected {sp.tid}: {m_resp}")

            mod = dict(m_resp["module"])
            if sp.helpers:
                mod["helpers"] = list(sp.helpers)
            if sp.imports:
                mod["imports"] = list(sp.imports)
            if sp.memory_pages is not None:
                mod["memory_pages"] = sp.memory_pages

            verified_cases: list[dict[str, Any]] = []
            for ci, c in enumerate(sp.cases):
                exp_val, exp_mem = sp.ref_fn(c)
                if sp.result_type == "f32" and isinstance(exp_val, float):
                    exp_obj = {"type": "f32", "value": round(exp_val, 6) if False else exp_val}
                else:
                    exp_obj = {"type": sp.result_type, "value": int(exp_val)}

                run_kw: dict[str, Any] = {
                    "ir": mod,
                    "typed_args": c["args"],
                    "memory_hex": c.get("memory_hex"),
                    "fuel": 500_000,
                }
                if sp.imports:
                    run_kw["link_builtin"] = True
                if exp_mem is not None:
                    run_kw["expect_memory_hex"] = exp_mem
                    run_kw["read_memory_len"] = max(4, len(exp_mem) // 2)

                rr = client.run(**run_kw)
                if not rr.get("ok") or not _scalar_matches(rr.get("result_scalar"), exp_obj):
                    raise RuntimeError(
                        f"Wasmtime mismatch on {sp.tid} case {ci}: args={c['args']} exp={exp_obj} got={rr}"
                    )
                case_entry: dict[str, Any] = {
                    "args": c["args"],
                    "expect": rr["result_scalar"],
                    "memory_hex": c.get("memory_hex"),
                }
                if exp_mem is not None:
                    case_entry["expect_memory_hex"] = exp_mem
                verified_cases.append(case_entry)

            cat, sid = _sig_category(sp)
            dig = canonical_behavior_digest(sid, verified_cases)
            split = len(verified_cases) // 2
            built_tasks.append(
                {
                    "id": sp.tid,
                    "family": sp.family,
                    "category": cat,
                    "sig_id": sid,
                    "prompt": sp.prompt,
                    "param_types": sp.param_types,
                    "result_type": sp.result_type,
                    "locals": sp.locals,
                    "memory_pages": sp.memory_pages,
                    "helpers": list(sp.helpers or []),
                    "imports": list(sp.imports or []),
                    "ref_ir": mod,
                    "ref_tokens": sp.toks,
                    "ref_token_ids": [TYPED_NAME_TO_ID[t] for t in sp.toks],
                    "token_count": len(sp.toks),
                    "long_gt_48": len(sp.toks) > 48,
                    "behavior_digest": dig,
                    "public_cases": verified_cases[:split],
                    "hidden_cases": verified_cases[split:],
                }
            )
            if (idx + 1) % 40 == 0:
                print(f"Verified {idx + 1}/160 AlgoBench_v1 tasks...")

    long_n = sum(1 for t in built_tasks if t["long_gt_48"])
    fam_counts = {
        fam: sum(1 for t in built_tasks if t["family"] == fam)
        for fam in dict.fromkeys(t["family"] for t in built_tasks)
    }
    payload = {
        "schema_version": 1,
        "name": "AlgoBench_v1",
        "task_count": len(built_tasks),
        "long_gt_48_count": long_n,
        "families": fam_counts,
        "tasks": built_tasks,
    }
    write_clean_json(out_path, payload)
    print(f"Saved AlgoBench_v1 ({len(built_tasks)} tasks, long>48={long_n}) -> {out_path}")


if __name__ == "__main__":
    main()
