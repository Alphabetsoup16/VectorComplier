#!/usr/bin/env python3
"""Build & Wasmtime-verify `RealWorldBench_v2` (40 production-domain tasks, Issue #12).

Preserves the exact 40-task, 4-category structure (10 tasks each) from `RealWorldBench_v1`
while fixing all verified prompt underspecifications and strengthening linear-memory checks:
  - `rw_4`, `rw_9`, `rw_36`, `rw_39`: explicitly state zero-divisor `return 0` guards.
  - `rw_6` (`fx_convert_fixed4`): explicitly state `+5000` half-up rounding.
  - `rw_10` (`fnv1a_byte_slice`): explicitly state FNV-1a offset `0x811C9DC5` / prime `0x01000193`.
  - `rw_12` (`adler32_byte_slice`): explicitly state per-step Adler-32 recurrence with mod `65521`.
  - `rw_13` (`murmur3_fmix32`): explicitly state shifts `(16, 13, 16)` and constants `(0x85EBCA6B, 0xC2B2AE35)`.
  - `rw_16` (`rgb565_pack`): explicitly state RGB565 bit-packing formula.
  - `rw_17` (`crc8_step_byte`): explicitly state MSB-first CRC-8 rule with polynomial `0x07`.
  - `rw_22` (`inplace_byte_clamp_sum`): add `expect_memory_hex` and `read_memory_len` verifying
    mutated linear memory across all memory test cases.

`benchmarks/real_world_bench_v1/` is NEVER modified.
"""

from __future__ import annotations

import json
import re
import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "mlx", ROOT / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from typed_inference import TYPED_NAME_TO_ID  # noqa: E402
from vectorcompiler import ManifoldClient  # noqa: E402


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _tdiv(a: int, b: int) -> int:
    a, b = _i32(a), _i32(b)
    if b == 0:
        return 0
    return _i32(int(a / b))


def _trem(a: int, b: int) -> int:
    a, b = _i32(a), _i32(b)
    if b == 0:
        return 0
    q = int(a / b)
    return _i32(a - q * b)


def _popcnt32(x: int) -> int:
    return bin(_u32(x)).count("1")


def _rotl32(x: int, n: int) -> int:
    x = _u32(x)
    n &= 31
    return _i32(((x << n) | (x >> ((32 - n) & 31))) & 0xFFFFFFFF)


def _rotr32(x: int, n: int) -> int:
    x = _u32(x)
    n &= 31
    return _i32(((x >> n) | (x << ((32 - n) & 31))) & 0xFFFFFFFF)


def _pack_u8s(xs: list[int]) -> str:
    return bytes(x & 0xFF for x in xs).hex()


def _pack_i32s(xs: list[int]) -> str:
    return b"".join(struct.pack("<i", _i32(x)) for x in xs).hex()


def _ce(val: int) -> list[str]:
    """Emit compact canonical 160-vocab i32 constant expression."""
    v = _i32(val)
    direct = {
        -1: ["i32_const_-1"],
        0: ["i32_const_0"],
        1: ["i32_const_1"],
        2: ["i32_const_2"],
        3: ["i32_const_3"],
        4: ["i32_const_4"],
        8: ["i32_const_8"],
        10: ["i32_const_10"],
        16: ["i32_const_16"],
        32: ["i32_const_32"],
        100: ["i32_const_100"],
        255: ["i32_const_255"],
    }
    if v in direct:
        return list(direct[v])
    if v == 10000:
        return ["i32_const_100", "i32_const_100", "i32_mul"]
    if v == 1000:
        return ["i32_const_100", "i32_const_10", "i32_mul"]
    if 0 < v < 256:
        parts: list[str] = []
        for bit_val, tok in (
            (100, "i32_const_100"),
            (32, "i32_const_32"),
            (16, "i32_const_16"),
            (10, "i32_const_10"),
            (8, "i32_const_8"),
            (4, "i32_const_4"),
            (3, "i32_const_3"),
            (2, "i32_const_2"),
            (1, "i32_const_1"),
        ):
            while v >= bit_val:
                if not parts:
                    parts.append(tok)
                else:
                    parts.extend([tok, "i32_add"])
                v -= bit_val
        return parts
    if v > 0:
        # Express via base-16 Horner factorization
        digits: list[int] = []
        cur = v
        while cur > 0:
            digits.append(cur & 0xFF)
            cur >>= 8
        out = _ce(digits[-1])
        for d in reversed(digits[:-1]):
            out.extend(["i32_const_8", "i32_shl"])
            if d:
                out.extend([*_ce(d), "i32_or"])
        return out
    return ["i32_const_0", *_ce(-v), "i32_sub"]


def _get(idx: int) -> str:
    return f"local_get_{idx}"


def _set(idx: int) -> str:
    return f"local_set_{idx}"


def _for_lt(idx_local: int, bound_toks: list[str], body: list[str]) -> list[str]:
    return [
        "i32_const_0",
        _set(idx_local),
        "loop_void",
        _get(idx_local),
        *bound_toks,
        "i32_lt_s",
        "if_void",
        *body,
        _get(idx_local),
        "i32_const_1",
        "i32_add",
        _set(idx_local),
        "i32_const_1",
        "br_if_1",
        "end",
        "end",
    ]


@dataclass
class RWTask:
    name: str
    category: str
    prompt: str
    param_types: list[str]
    result_type: str
    locs: list[str]
    has_memory: bool
    tokens: list[str]
    args_list: list[tuple[Any, ...]]
    ref_fn: Callable[..., int]
    mem_cases: list[dict[str, Any]] | None = None


def _build_tasks() -> list[RWTask]:
    tasks: list[RWTask] = []

    # =========================================================================
    # 1. financial_fixed_point (10 tasks)
    # =========================================================================
    tasks.append(
        RWTask(
            name="bps_fee_capped",
            category="financial_fixed_point",
            prompt="Compute basis-point trading fee (amount * bps / 10000) capped at max_fee for i32 inputs.",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=["i32"],
            has_memory=False,
            tokens=[
                _get(0),
                _get(1),
                "i32_mul",
                *_ce(10000),
                "i32_div_s",
                _set(3),
                _get(3),
                _get(2),
                _get(3),
                _get(2),
                "i32_lt_s",
                "select",
                "return",
            ],
            args_list=[(50000, 25, 200), (500000, 50, 1000), (1000, 10, 50), (0, 30, 100)],
            ref_fn=lambda amt, bps, cap: min(_tdiv(_i32(amt * bps), 10000), cap),
        )
    )
    tasks.append(
        RWTask(
            name="tiered_tax_two_bracket",
            category="financial_fixed_point",
            prompt="Calculate two-bracket integer tax: 10% up to threshold plus 25% on amount above threshold.",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(0),
                _get(1),
                "i32_le_s",
                "if_i32",
                _get(0),
                "i32_const_10",
                "i32_mul",
                "i32_const_100",
                "i32_div_s",
                "else",
                _get(1),
                "i32_const_10",
                "i32_mul",
                "i32_const_100",
                "i32_div_s",
                _get(0),
                _get(1),
                "i32_sub",
                *_ce(25),
                "i32_mul",
                "i32_const_100",
                "i32_div_s",
                "i32_add",
                "end",
                "return",
            ],
            args_list=[(4000, 5000), (5000, 5000), (9000, 5000), (12000, 3000)],
            ref_fn=lambda inc, thr: (
                _tdiv(inc * 10, 100)
                if inc <= thr
                else _i32(_tdiv(thr * 10, 100) + _tdiv((inc - thr) * 25, 100))
            ),
        )
    )
    tasks.append(
        RWTask(
            name="compound_int_growth_bps",
            category="financial_fixed_point",
            prompt="Compound principal for periods steps applying integer rate_bps basis points each period.",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=["i32"],
            has_memory=False,
            tokens=[
                *_for_lt(
                    3,
                    [_get(2)],
                    [
                        _get(0),
                        _get(0),
                        _get(1),
                        "i32_mul",
                        *_ce(10000),
                        "i32_div_s",
                        "i32_add",
                        _set(0),
                    ],
                ),
                _get(0),
                "return",
            ],
            args_list=[(10000, 500, 3), (20000, 250, 4), (5000, 1000, 2), (10000, 100, 0)],
            ref_fn=lambda p, bps, n: _compound_ref(p, bps, n),
        )
    )
    tasks.append(
        RWTask(
            name="weighted_avg_pair_i32",
            category="financial_fixed_point",
            prompt="Compute integer weighted average (v1 * w1 + v2 * w2) / (w1 + w2) guarding zero total weight.",
            param_types=["i32", "i32", "i32", "i32"],
            result_type="i32",
            locs=["i32"],
            has_memory=False,
            tokens=[
                _get(1),
                _get(3),
                "i32_add",
                _set(4),
                _get(4),
                "i32_eqz",
                "if_i32",
                "i32_const_0",
                "else",
                _get(0),
                _get(1),
                "i32_mul",
                _get(2),
                _get(3),
                "i32_mul",
                "i32_add",
                _get(4),
                "i32_div_s",
                "end",
                "return",
            ],
            args_list=[(100, 3, 200, 1), (50, 0, 80, 0), (120, 4, 90, 2), (75, 5, 105, 5)],
            ref_fn=lambda v1, w1, v2, w2: (
                0 if (w1 + w2) == 0 else _tdiv(_i32(v1 * w1 + v2 * w2), _i32(w1 + w2))
            ),
        )
    )
    tasks.append(
        RWTask(
            name="slippage_bps_i32",
            category="financial_fixed_point",
            prompt="Calculate unsigned absolute slippage in basis points |exec_px - ref_px| * 10000 / ref_px, returning 0 if ref_px == 0.",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32"],
            has_memory=False,
            tokens=[
                _get(1),
                "i32_eqz",
                "if_i32",
                "i32_const_0",
                "else",
                _get(0),
                _get(1),
                "i32_sub",
                _set(2),
                _get(2),
                "i32_const_0",
                "i32_lt_s",
                "if_i32",
                "i32_const_0",
                _get(2),
                "i32_sub",
                "else",
                _get(2),
                "end",
                *_ce(10000),
                "i32_mul",
                _get(1),
                "i32_div_s",
                "end",
                "return",
            ],
            args_list=[(1005, 1000), (992, 1000), (1000, 1000), (510, 500), (100, 0)],
            ref_fn=lambda ex, rf: 0 if rf == 0 else _tdiv(_i32(abs(_i32(ex - rf)) * 10000), rf),
        )
    )
    tasks.append(
        RWTask(
            name="late_fee_penalty_i32",
            category="financial_fixed_point",
            prompt="Compute daily late fee: zero within grace_days, otherwise (days - grace_days) * daily_fee capped at cap.",
            param_types=["i32", "i32", "i32", "i32"],
            result_type="i32",
            locs=["i32"],
            has_memory=False,
            tokens=[
                _get(0),
                _get(1),
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                _get(0),
                _get(1),
                "i32_sub",
                _get(2),
                "i32_mul",
                _set(4),
                _get(4),
                _get(3),
                _get(4),
                _get(3),
                "i32_lt_s",
                "select",
                "end",
                "return",
            ],
            args_list=[(3, 5, 10, 100), (5, 5, 10, 100), (8, 5, 15, 100), (30, 5, 10, 120)],
            ref_fn=lambda d, g, f, c: 0 if d <= g else min(_i32((d - g) * f), c),
        )
    )
    tasks.append(
        RWTask(
            name="fx_convert_fixed4",
            category="financial_fixed_point",
            prompt="Convert integer amount using fixed-point 10000-scaled FX rate with half-up rounding: (amount * rate + 5000) / 10000.",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(0),
                _get(1),
                "i32_mul",
                *_ce(5000),
                "i32_add",
                *_ce(10000),
                "i32_div_s",
                "return",
            ],
            args_list=[(100, 10850), (250, 9234), (1000, 12500), (37, 15000)],
            ref_fn=lambda amt, rate: _tdiv(_i32(amt * rate + 5000), 10000),
        )
    )
    tasks.append(
        RWTask(
            name="prorated_billing_cents",
            category="financial_fixed_point",
            prompt="Prorate monthly price_cents across active_days out of cycle_days returning 0 when cycle_days <= 0.",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(2),
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                _get(0),
                _get(1),
                "i32_mul",
                _get(2),
                "i32_div_s",
                "end",
                "return",
            ],
            args_list=[(3000, 15, 30), (9900, 10, 31), (4500, 0, 30), (1000, 5, 0)],
            ref_fn=lambda p, a, c: 0 if c <= 0 else _tdiv(_i32(p * a), c),
        )
    )
    tasks.append(
        RWTask(
            name="margin_health_ok",
            category="financial_fixed_point",
            prompt="Return 1 if equity * 10000 >= exposure * min_margin_bps else 0.",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(0),
                *_ce(10000),
                "i32_mul",
                _get(1),
                _get(2),
                "i32_mul",
                "i32_ge_s",
                "return",
            ],
            args_list=[
                (1500, 10000, 1200),
                (1000, 10000, 1200),
                (2000, 10000, 2000),
                (500, 2000, 2500),
            ],
            ref_fn=lambda eq, ex, mb: 1 if _i32(eq * 10000) >= _i32(ex * mb) else 0,
        )
    )
    tasks.append(
        RWTask(
            name="installment_ceil_div",
            category="financial_fixed_point",
            prompt="Split positive total cents into n equal ceiling-rounded installments (total + n - 1) / n, returning 0 if n <= 0.",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(1),
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                _get(0),
                _get(1),
                "i32_add",
                "i32_const_1",
                "i32_sub",
                _get(1),
                "i32_div_s",
                "end",
                "return",
            ],
            args_list=[(100, 3), (99, 3), (1000, 7), (50, 0), (1, 12)],
            ref_fn=lambda t, n: 0 if n <= 0 else _tdiv(_i32(t + n - 1), n),
        )
    )

    # =========================================================================
    # 2. checksum_hash_codec (10 tasks)
    # =========================================================================
    tasks.append(
        RWTask(
            name="fnv1a_byte_slice",
            category="checksum_hash_codec",
            prompt=(
                "Compute 32-bit FNV-1a checksum over linear-memory byte slice (ptr, len): "
                "start with offset basis 0x811C9DC5 and for each byte update h = (h ^ byte) * 0x01000193."
            ),
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32"],
            has_memory=True,
            tokens=[
                *_ce(0x811C9DC5),
                _set(2),
                *_for_lt(
                    3,
                    [_get(1)],
                    [
                        _get(2),
                        _get(0),
                        _get(3),
                        "i32_add",
                        "i32_load8_u_0",
                        "i32_xor",
                        *_ce(0x01000193),
                        "i32_mul",
                        _set(2),
                    ],
                ),
                _get(2),
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {
                    "args": [0, 5],
                    "memory_hex": _pack_u8s(list(b"hello")),
                    "expect": _fnv1a_ref(list(b"hello")),
                },
                {
                    "args": [0, 6],
                    "memory_hex": _pack_u8s(list(b"wasm32")),
                    "expect": _fnv1a_ref(list(b"wasm32")),
                },
                {"args": [0, 0], "memory_hex": _pack_u8s([]), "expect": _fnv1a_ref([])},
                {
                    "args": [4, 4],
                    "memory_hex": _pack_u8s([0, 0, 0, 0, 1, 2, 3, 4]),
                    "expect": _fnv1a_ref([1, 2, 3, 4]),
                },
            ],
        )
    )
    tasks.append(
        RWTask(
            name="djb2_byte_slice",
            category="checksum_hash_codec",
            prompt="Compute DJB2 rolling hash (h = h * 33 + byte, seed 5381) over byte slice (ptr, len).",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32"],
            has_memory=True,
            tokens=[
                *_ce(5381),
                _set(2),
                *_for_lt(
                    3,
                    [_get(1)],
                    [
                        _get(2),
                        *_ce(33),
                        "i32_mul",
                        _get(0),
                        _get(3),
                        "i32_add",
                        "i32_load8_u_0",
                        "i32_add",
                        _set(2),
                    ],
                ),
                _get(2),
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {
                    "args": [0, 5],
                    "memory_hex": _pack_u8s(list(b"hello")),
                    "expect": _djb2_ref(list(b"hello")),
                },
                {
                    "args": [0, 3],
                    "memory_hex": _pack_u8s([10, 20, 30]),
                    "expect": _djb2_ref([10, 20, 30]),
                },
                {"args": [0, 0], "memory_hex": _pack_u8s([]), "expect": _djb2_ref([])},
            ],
        )
    )
    tasks.append(
        RWTask(
            name="adler32_byte_slice",
            category="checksum_hash_codec",
            prompt=(
                "Compute Adler-32 checksum over byte slice (ptr, len): initialize a=1, b=0; "
                "for each byte update a=(a+byte)%65521 and b=(b+a)%65521; return (b<<16)|a."
            ),
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32", "i32"],
            has_memory=True,
            tokens=[
                "i32_const_1",
                _set(2),
                "i32_const_0",
                _set(3),
                *_for_lt(
                    4,
                    [_get(1)],
                    [
                        _get(2),
                        _get(0),
                        _get(4),
                        "i32_add",
                        "i32_load8_u_0",
                        "i32_add",
                        *_ce(65521),
                        "i32_rem_u",
                        _set(2),
                        _get(3),
                        _get(2),
                        "i32_add",
                        *_ce(65521),
                        "i32_rem_u",
                        _set(3),
                    ],
                ),
                _get(3),
                "i32_const_16",
                "i32_shl",
                _get(2),
                "i32_or",
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {
                    "args": [0, 9],
                    "memory_hex": _pack_u8s(list(b"Wikipedia")),
                    "expect": _adler32_ref(list(b"Wikipedia")),
                },
                {
                    "args": [0, 3],
                    "memory_hex": _pack_u8s([1, 2, 3]),
                    "expect": _adler32_ref([1, 2, 3]),
                },
                {"args": [0, 0], "memory_hex": _pack_u8s([]), "expect": _adler32_ref([])},
            ],
        )
    )
    tasks.append(
        RWTask(
            name="murmur3_fmix32",
            category="checksum_hash_codec",
            prompt=(
                "Apply Murmur3 32-bit finalizer avalanche mix (fmix32) to an i32 key using "
                "unsigned right shifts (16, 13, 16) and multipliers (0x85EBCA6B, 0xC2B2AE35): "
                "h^=h>>>16; h*=0x85EBCA6B; h^=h>>>13; h*=0xC2B2AE35; h^=h>>>16."
            ),
            param_types=["i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(0),
                _get(0),
                "i32_const_16",
                "i32_shr_u",
                "i32_xor",
                *_ce(0x85EBCA6B),
                "i32_mul",
                _set(0),
                _get(0),
                _get(0),
                *_ce(13),
                "i32_shr_u",
                "i32_xor",
                *_ce(0xC2B2AE35),
                "i32_mul",
                _set(0),
                _get(0),
                _get(0),
                "i32_const_16",
                "i32_shr_u",
                "i32_xor",
                "return",
            ],
            args_list=[(0,), (1,), (42,), (123456789,), (-999,)],
            ref_fn=lambda h: _fmix32_ref(h),
        )
    )
    tasks.append(
        RWTask(
            name="zigzag_encode_i32",
            category="checksum_hash_codec",
            prompt="Zig-zag encode signed i32 to unsigned varint representation ((n << 1) ^ (n >> 31)).",
            param_types=["i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(0),
                "i32_const_1",
                "i32_shl",
                _get(0),
                *_ce(31),
                "i32_shr_s",
                "i32_xor",
                "return",
            ],
            args_list=[(0,), (-1,), (1,), (-2,), (214748364,), (-100000,)],
            ref_fn=lambda n: _i32((_u32(n << 1)) ^ (_u32(_i32(n) >> 31))),
        )
    )
    tasks.append(
        RWTask(
            name="zigzag_decode_i32",
            category="checksum_hash_codec",
            prompt="Zig-zag decode unsigned i32 varint back to signed integer ((n >>> 1) ^ -(n & 1)).",
            param_types=["i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(0),
                "i32_const_1",
                "i32_shr_u",
                "i32_const_0",
                _get(0),
                "i32_const_1",
                "i32_and",
                "i32_sub",
                "i32_xor",
                "return",
            ],
            args_list=[(0,), (1,), (2,), (3,), (42,), (99999,)],
            ref_fn=lambda n: _i32((_u32(n) >> 1) ^ _u32(-(_u32(n) & 1))),
        )
    )
    tasks.append(
        RWTask(
            name="rgb565_pack",
            category="checksum_hash_codec",
            prompt=(
                "Pack 8-bit r, g, b color channels into a 16-bit RGB565 integer: "
                "((r >>> 3) << 11) | ((g >>> 2) << 5) | (b >>> 3)."
            ),
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(0),
                "i32_const_3",
                "i32_shr_u",
                *_ce(11),
                "i32_shl",
                _get(1),
                "i32_const_2",
                "i32_shr_u",
                *_ce(5),
                "i32_shl",
                "i32_or",
                _get(2),
                "i32_const_3",
                "i32_shr_u",
                "i32_or",
                "return",
            ],
            args_list=[(255, 0, 0), (0, 255, 0), (0, 0, 255), (180, 120, 64), (255, 255, 255)],
            ref_fn=lambda r, g, b: _i32(
                ((_u32(r) >> 3) << 11) | ((_u32(g) >> 2) << 5) | (_u32(b) >> 3)
            ),
        )
    )
    tasks.append(
        RWTask(
            name="crc8_step_byte",
            category="checksum_hash_codec",
            prompt=(
                "Advance MSB-first CRC-8 checksum by one byte using polynomial 0x07 (8 bit iterations): "
                "c=(crc^byte)&0xFF; repeat 8 times: if (c&0x80) then c=((c<<1)^0x07)&0xFF else c=(c<<1)&0xFF."
            ),
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32"],
            has_memory=False,
            tokens=[
                _get(0),
                _get(1),
                "i32_xor",
                "i32_const_255",
                "i32_and",
                _set(0),
                *_for_lt(
                    2,
                    ["i32_const_8"],
                    [
                        _get(0),
                        *_ce(128),
                        "i32_and",
                        "if_void",
                        _get(0),
                        "i32_const_1",
                        "i32_shl",
                        *_ce(7),
                        "i32_xor",
                        "i32_const_255",
                        "i32_and",
                        _set(0),
                        "else",
                        _get(0),
                        "i32_const_1",
                        "i32_shl",
                        "i32_const_255",
                        "i32_and",
                        _set(0),
                        "end",
                    ],
                ),
                _get(0),
                "return",
            ],
            args_list=[(0, 0x31), (0x55, 0xAA), (0xFF, 0x01), (0x12, 0x34)],
            ref_fn=lambda crc, byte: _crc8_step_ref(crc, byte),
        )
    )
    tasks.append(
        RWTask(
            name="hamming_distance_u32",
            category="checksum_hash_codec",
            prompt="Compute Hamming bit distance between two 32-bit integers using popcnt(a ^ b).",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[_get(0), _get(1), "i32_xor", "i32_popcnt", "return"],
            args_list=[(0, 0), (0b1011, 0b0110), (-1, 0), (0xF0F0, 0x0F0F)],
            ref_fn=lambda a, b: _popcnt32(a ^ b),
        )
    )
    tasks.append(
        RWTask(
            name="rot_xor_checksum_i32",
            category="checksum_hash_codec",
            prompt="Combine three i32 words via rotate-left 7 and rotate-right 5 XOR checksum.",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(0),
                *_ce(7),
                "i32_rotl",
                _get(1),
                *_ce(5),
                "i32_rotr",
                "i32_xor",
                _get(2),
                "i32_xor",
                "return",
            ],
            args_list=[(1, 2, 3), (0x12345678, 0x0F0F0F0F, 99), (255, 65535, 13)],
            ref_fn=lambda a, b, c: _i32(_rotl32(a, 7) ^ _rotr32(b, 5) ^ c),
        )
    )

    # =========================================================================
    # 3. streaming_etl_slices (10 tasks)
    # =========================================================================
    tasks.append(
        RWTask(
            name="ascii_uppercase_count",
            category="streaming_etl_slices",
            prompt="Count ASCII uppercase letters ('A'..'Z', 65..90) in byte slice (ptr, len).",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32", "i32"],
            has_memory=True,
            tokens=[
                *_for_lt(
                    3,
                    [_get(1)],
                    [
                        _get(0),
                        _get(3),
                        "i32_add",
                        "i32_load8_u_0",
                        _set(4),
                        _get(4),
                        *_ce(65),
                        "i32_ge_u",
                        _get(4),
                        *_ce(90),
                        "i32_le_u",
                        "i32_and",
                        "if_void",
                        _get(2),
                        "i32_const_1",
                        "i32_add",
                        _set(2),
                        "end",
                    ],
                ),
                _get(2),
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {"args": [0, 10], "memory_hex": _pack_u8s(list(b"HelloWASM!")), "expect": 5},
                {"args": [0, 5], "memory_hex": _pack_u8s(list(b"lower")), "expect": 0},
                {"args": [0, 0], "memory_hex": _pack_u8s([]), "expect": 0},
            ],
        )
    )
    tasks.append(
        RWTask(
            name="ascii_digit_count",
            category="streaming_etl_slices",
            prompt="Count ASCII decimal digits ('0'..'9', 48..57) in byte slice (ptr, len).",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32", "i32"],
            has_memory=True,
            tokens=[
                *_for_lt(
                    3,
                    [_get(1)],
                    [
                        _get(0),
                        _get(3),
                        "i32_add",
                        "i32_load8_u_0",
                        _set(4),
                        _get(4),
                        *_ce(48),
                        "i32_ge_u",
                        _get(4),
                        *_ce(57),
                        "i32_le_u",
                        "i32_and",
                        "if_void",
                        _get(2),
                        "i32_const_1",
                        "i32_add",
                        _set(2),
                        "end",
                    ],
                ),
                _get(2),
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {"args": [0, 9], "memory_hex": _pack_u8s(list(b"ab12c345z")), "expect": 5},
                {"args": [0, 4], "memory_hex": _pack_u8s(list(b"test")), "expect": 0},
                {"args": [0, 0], "memory_hex": _pack_u8s([]), "expect": 0},
            ],
        )
    )
    tasks.append(
        RWTask(
            name="inplace_byte_clamp_sum",
            category="streaming_etl_slices",
            prompt="Clamp each byte in-place in slice (ptr, len) to unsigned max_val and return the clamped sum.",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=["i32", "i32", "i32"],
            has_memory=True,
            tokens=[
                *_for_lt(
                    4,
                    [_get(1)],
                    [
                        _get(0),
                        _get(4),
                        "i32_add",
                        "i32_load8_u_0",
                        _set(5),
                        _get(5),
                        _get(2),
                        _get(5),
                        _get(2),
                        "i32_lt_u",
                        "select",
                        _set(5),
                        _get(0),
                        _get(4),
                        "i32_add",
                        _get(5),
                        "i32_store8_0",
                        _get(3),
                        _get(5),
                        "i32_add",
                        _set(3),
                    ],
                ),
                _get(3),
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {
                    "args": [0, 5, 100],
                    "memory_hex": _pack_u8s([50, 120, 90, 250, 10]),
                    "expect": 350,
                    "expect_memory_hex": _pack_u8s([50, 100, 90, 100, 10]),
                    "read_memory_len": 5,
                },
                {
                    "args": [0, 3, 20],
                    "memory_hex": _pack_u8s([30, 40, 50]),
                    "expect": 60,
                    "expect_memory_hex": _pack_u8s([20, 20, 20]),
                    "read_memory_len": 3,
                },
                {
                    "args": [0, 0, 10],
                    "memory_hex": _pack_u8s([]),
                    "expect": 0,
                    "expect_memory_hex": _pack_u8s([]),
                    "read_memory_len": 0,
                },
            ],
        )
    )
    tasks.append(
        RWTask(
            name="slice_i32_max_val",
            category="streaming_etl_slices",
            prompt="Return maximum signed i32 element in i32 slice (ptr, len), or 0 if empty.",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32", "i32"],
            has_memory=True,
            tokens=[
                _get(1),
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                _get(0),
                "i32_load_0",
                _set(2),
                "i32_const_1",
                _set(3),
                "loop_void",
                _get(3),
                _get(1),
                "i32_lt_s",
                "if_void",
                _get(0),
                _get(3),
                "i32_const_2",
                "i32_shl",
                "i32_add",
                "i32_load_0",
                _set(4),
                _get(4),
                _get(2),
                "i32_gt_s",
                "if_void",
                _get(4),
                _set(2),
                "end",
                _get(3),
                "i32_const_1",
                "i32_add",
                _set(3),
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                _get(2),
                "end",
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {"args": [0, 5], "memory_hex": _pack_i32s([-10, 3, 99, 42, -5]), "expect": 99},
                {"args": [0, 3], "memory_hex": _pack_i32s([-9, -2, -15]), "expect": -2},
                {"args": [0, 0], "memory_hex": _pack_i32s([]), "expect": 0},
            ],
        )
    )
    tasks.append(
        RWTask(
            name="slice_i32_dot_product",
            category="streaming_etl_slices",
            prompt="Compute signed i32 dot product of two equal-length i32 slices (ptr_a, ptr_b, len).",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=["i32", "i32"],
            has_memory=True,
            tokens=[
                *_for_lt(
                    4,
                    [_get(2)],
                    [
                        _get(3),
                        _get(0),
                        _get(4),
                        "i32_const_2",
                        "i32_shl",
                        "i32_add",
                        "i32_load_0",
                        _get(1),
                        _get(4),
                        "i32_const_2",
                        "i32_shl",
                        "i32_add",
                        "i32_load_0",
                        "i32_mul",
                        "i32_add",
                        _set(3),
                    ],
                ),
                _get(3),
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {"args": [0, 12, 3], "memory_hex": _pack_i32s([1, 2, 3, 4, 5, 6]), "expect": 32},
                {"args": [0, 8, 2], "memory_hex": _pack_i32s([-3, 7, 10, 2]), "expect": -16},
                {"args": [0, 0, 0], "memory_hex": _pack_i32s([]), "expect": 0},
            ],
        )
    )
    tasks.append(
        RWTask(
            name="slice_threshold_count_i32",
            category="streaming_etl_slices",
            prompt="Count how many elements in i32 slice (ptr, len) are strictly greater than threshold.",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=["i32", "i32"],
            has_memory=True,
            tokens=[
                *_for_lt(
                    4,
                    [_get(1)],
                    [
                        _get(0),
                        _get(4),
                        "i32_const_2",
                        "i32_shl",
                        "i32_add",
                        "i32_load_0",
                        _get(2),
                        "i32_gt_s",
                        "if_void",
                        _get(3),
                        "i32_const_1",
                        "i32_add",
                        _set(3),
                        "end",
                    ],
                ),
                _get(3),
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {"args": [0, 5, 10], "memory_hex": _pack_i32s([5, 10, 11, 25, 0]), "expect": 2},
                {"args": [0, 4, -5], "memory_hex": _pack_i32s([-1, -6, 0, 3]), "expect": 3},
                {"args": [0, 0, 0], "memory_hex": _pack_i32s([]), "expect": 0},
            ],
        )
    )
    tasks.append(
        RWTask(
            name="slice_prefix_sum_abs_i32",
            category="streaming_etl_slices",
            prompt="Return sum of absolute values over signed i32 slice (ptr, len).",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32", "i32"],
            has_memory=True,
            tokens=[
                *_for_lt(
                    3,
                    [_get(1)],
                    [
                        _get(0),
                        _get(3),
                        "i32_const_2",
                        "i32_shl",
                        "i32_add",
                        "i32_load_0",
                        _set(4),
                        _get(4),
                        "i32_const_0",
                        "i32_lt_s",
                        "if_void",
                        "i32_const_0",
                        _get(4),
                        "i32_sub",
                        _set(4),
                        "end",
                        _get(2),
                        _get(4),
                        "i32_add",
                        _set(2),
                    ],
                ),
                _get(2),
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {"args": [0, 4], "memory_hex": _pack_i32s([-5, 10, -3, 2]), "expect": 20},
                {"args": [0, 3], "memory_hex": _pack_i32s([-1, -2, -3]), "expect": 6},
                {"args": [0, 0], "memory_hex": _pack_i32s([]), "expect": 0},
            ],
        )
    )
    tasks.append(
        RWTask(
            name="slice_rle_transitions_u8",
            category="streaming_etl_slices",
            prompt="Count run-length transitions where adjacent bytes differ in byte slice (ptr, len).",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32"],
            has_memory=True,
            tokens=[
                _get(1),
                "i32_const_1",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                "i32_const_1",
                _set(3),
                "loop_void",
                _get(3),
                _get(1),
                "i32_lt_s",
                "if_void",
                _get(0),
                _get(3),
                "i32_add",
                "i32_load8_u_0",
                _get(0),
                _get(3),
                "i32_add",
                "i32_const_1",
                "i32_sub",
                "i32_load8_u_0",
                "i32_ne",
                "if_void",
                _get(2),
                "i32_const_1",
                "i32_add",
                _set(2),
                "end",
                _get(3),
                "i32_const_1",
                "i32_add",
                _set(3),
                "i32_const_1",
                "br_if_1",
                "end",
                "end",
                _get(2),
                "end",
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {"args": [0, 7], "memory_hex": _pack_u8s([1, 1, 2, 2, 2, 3, 1]), "expect": 3},
                {"args": [0, 4], "memory_hex": _pack_u8s([5, 5, 5, 5]), "expect": 0},
                {"args": [0, 1], "memory_hex": _pack_u8s([9]), "expect": 0},
            ],
        )
    )
    tasks.append(
        RWTask(
            name="slice_histogram_range_u8",
            category="streaming_etl_slices",
            prompt="Count bytes in slice (ptr, len) falling inside inclusive range [lo, hi].",
            param_types=["i32", "i32", "i32", "i32"],
            result_type="i32",
            locs=["i32", "i32", "i32"],
            has_memory=True,
            tokens=[
                *_for_lt(
                    5,
                    [_get(1)],
                    [
                        _get(0),
                        _get(5),
                        "i32_add",
                        "i32_load8_u_0",
                        _set(6),
                        _get(6),
                        _get(2),
                        "i32_ge_u",
                        _get(6),
                        _get(3),
                        "i32_le_u",
                        "i32_and",
                        "if_void",
                        _get(4),
                        "i32_const_1",
                        "i32_add",
                        _set(4),
                        "end",
                    ],
                ),
                _get(4),
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {
                    "args": [0, 6, 10, 50],
                    "memory_hex": _pack_u8s([5, 10, 30, 50, 51, 200]),
                    "expect": 3,
                },
                {"args": [0, 3, 0, 5], "memory_hex": _pack_u8s([10, 20, 30]), "expect": 0},
            ],
        )
    )
    tasks.append(
        RWTask(
            name="slice_byte_sum_even_idx",
            category="streaming_etl_slices",
            prompt="Sum byte values located at even indices (0, 2, 4, ...) in byte slice (ptr, len).",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32"],
            has_memory=True,
            tokens=[
                *_for_lt(
                    3,
                    [_get(1)],
                    [
                        _get(3),
                        "i32_const_1",
                        "i32_and",
                        "i32_eqz",
                        "if_void",
                        _get(2),
                        _get(0),
                        _get(3),
                        "i32_add",
                        "i32_load8_u_0",
                        "i32_add",
                        _set(2),
                        "end",
                    ],
                ),
                _get(2),
                "return",
            ],
            args_list=[],
            ref_fn=lambda *_a: 0,
            mem_cases=[
                {"args": [0, 6], "memory_hex": _pack_u8s([10, 99, 20, 88, 30, 77]), "expect": 60},
                {"args": [0, 1], "memory_hex": _pack_u8s([42]), "expect": 42},
                {"args": [0, 0], "memory_hex": _pack_u8s([]), "expect": 0},
            ],
        )
    )

    # =========================================================================
    # 4. policy_agent_microkernels (10 tasks)
    # =========================================================================
    tasks.append(
        RWTask(
            name="rbac_bitmask_allow",
            category="policy_agent_microkernels",
            prompt="Return 1 if user_mask grants all bits required by required_mask ((user & req) == req).",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[_get(0), _get(1), "i32_and", _get(1), "i32_eq", "return"],
            args_list=[(0b1101, 0b0101), (0b1100, 0b0101), (0xFF, 0x0F), (0, 0)],
            ref_fn=lambda u, r: 1 if (u & r) == r else 0,
        )
    )
    tasks.append(
        RWTask(
            name="ipv4_cidr_match",
            category="policy_agent_microkernels",
            prompt="Return 1 if IPv4 address ip matches subnet prefix under prefix_len bits (1..32).",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(0),
                _get(1),
                "i32_xor",
                *_ce(32),
                _get(2),
                "i32_sub",
                "i32_shr_u",
                "i32_eqz",
                "return",
            ],
            args_list=[
                (0xC0A80105, 0xC0A80100, 24),
                (0xC0A80205, 0xC0A80100, 24),
                (0x0A000001, 0x0A0000FF, 8),
                (0x0A000001, 0x0A000001, 32),
            ],
            ref_fn=lambda ip, net, pl: 1 if ((_u32(ip ^ net) >> (32 - pl)) == 0) else 0,
        )
    )
    tasks.append(
        RWTask(
            name="token_bucket_consume",
            category="policy_agent_microkernels",
            prompt="Token bucket step: refill capped at capacity, then deduct cost if sufficient else return -1.",
            param_types=["i32", "i32", "i32", "i32"],
            result_type="i32",
            locs=["i32"],
            has_memory=False,
            tokens=[
                _get(0),
                _get(1),
                "i32_add",
                _set(4),
                _get(4),
                _get(2),
                _get(4),
                _get(2),
                "i32_lt_s",
                "select",
                _set(4),
                _get(4),
                _get(3),
                "i32_ge_s",
                "if_i32",
                _get(4),
                _get(3),
                "i32_sub",
                "else",
                "i32_const_-1",
                "end",
                "return",
            ],
            args_list=[(5, 3, 10, 4), (5, 10, 10, 6), (2, 1, 10, 5), (10, 0, 10, 10)],
            ref_fn=lambda tok, ref, cap, cost: (
                (min(tok + ref, cap) - cost) if min(tok + ref, cap) >= cost else -1
            ),
        )
    )
    tasks.append(
        RWTask(
            name="luhn_double_digit",
            category="policy_agent_microkernels",
            prompt="Compute Luhn checksum doubled-digit step: if 2*d >= 10 return 2*d - 9 else 2*d.",
            param_types=["i32"],
            result_type="i32",
            locs=["i32"],
            has_memory=False,
            tokens=[
                _get(0),
                "i32_const_2",
                "i32_mul",
                _set(1),
                _get(1),
                "i32_const_10",
                "i32_ge_s",
                "if_i32",
                _get(1),
                *_ce(9),
                "i32_sub",
                "else",
                _get(1),
                "end",
                "return",
            ],
            args_list=[(0,), (3,), (4,), (5,), (7,), (9,)],
            ref_fn=lambda d: (2 * d - 9) if 2 * d >= 10 else 2 * d,
        )
    )
    tasks.append(
        RWTask(
            name="circuit_breaker_trip",
            category="policy_agent_microkernels",
            prompt="Return 1 if failures * 100 >= total * threshold_pct (with total > 0) else 0.",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(1),
                "i32_const_0",
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                _get(0),
                "i32_const_100",
                "i32_mul",
                _get(1),
                _get(2),
                "i32_mul",
                "i32_ge_s",
                "end",
                "return",
            ],
            args_list=[(5, 100, 5), (4, 100, 5), (10, 20, 40), (5, 0, 50)],
            ref_fn=lambda fail, tot, thr: (
                0 if tot <= 0 else (1 if _i32(fail * 100) >= _i32(tot * thr) else 0)
            ),
        )
    )
    tasks.append(
        RWTask(
            name="sla_tier_classify",
            category="policy_agent_microkernels",
            prompt="Classify latency_ms into SLA tier: 0 if <= 50, 1 if <= 200, else 2.",
            param_types=["i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(0),
                *_ce(50),
                "i32_le_s",
                "if_i32",
                "i32_const_0",
                "else",
                _get(0),
                *_ce(200),
                "i32_le_s",
                "if_i32",
                "i32_const_1",
                "else",
                "i32_const_2",
                "end",
                "end",
                "return",
            ],
            args_list=[(10,), (50,), (51,), (200,), (201,), (999,)],
            ref_fn=lambda ms: 0 if ms <= 50 else (1 if ms <= 200 else 2),
        )
    )
    tasks.append(
        RWTask(
            name="ring_buffer_wrap_idx",
            category="policy_agent_microkernels",
            prompt="Advance ring buffer index (idx + step) modulo capacity using unsigned remainder, returning 0 if capacity == 0.",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(2),
                "i32_eqz",
                "if_i32",
                "i32_const_0",
                "else",
                _get(0),
                _get(1),
                "i32_add",
                _get(2),
                "i32_rem_u",
                "end",
                "return",
            ],
            args_list=[(7, 3, 8), (0, 5, 16), (15, 1, 16), (3, 2, 0)],
            ref_fn=lambda idx, step, cap: 0 if cap == 0 else _i32(_u32(idx + step) % _u32(cap)),
        )
    )
    tasks.append(
        RWTask(
            name="exp_backoff_capped_ms",
            category="policy_agent_microkernels",
            prompt="Compute capped exponential backoff min(base_ms << attempt, max_ms) with attempt clamped to 10.",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=["i32"],
            has_memory=False,
            tokens=[
                _get(1),
                "i32_const_10",
                _get(1),
                "i32_const_10",
                "i32_lt_s",
                "select",
                _set(1),
                _get(0),
                _get(1),
                "i32_shl",
                _set(3),
                _get(3),
                _get(2),
                _get(3),
                _get(2),
                "i32_lt_s",
                "select",
                "return",
            ],
            args_list=[(100, 0, 5000), (100, 3, 5000), (100, 8, 5000), (100, 15, 5000)],
            ref_fn=lambda base, att, cap: min(_i32(base << min(att, 10)), cap),
        )
    )
    tasks.append(
        RWTask(
            name="quota_remaining_clamp",
            category="policy_agent_microkernels",
            prompt="Return remaining quota max(limit - used - pending, 0).",
            param_types=["i32", "i32", "i32"],
            result_type="i32",
            locs=["i32"],
            has_memory=False,
            tokens=[
                _get(0),
                _get(1),
                "i32_sub",
                _get(2),
                "i32_sub",
                _set(3),
                _get(3),
                "i32_const_0",
                _get(3),
                "i32_const_0",
                "i32_gt_s",
                "select",
                "return",
            ],
            args_list=[(100, 40, 20), (100, 80, 30), (50, 50, 0), (10, 0, 5)],
            ref_fn=lambda lim, used, pend: max(_i32(lim - used - pend), 0),
        )
    )
    tasks.append(
        RWTask(
            name="deterministic_hash_bucket",
            category="policy_agent_microkernels",
            prompt="Map key_id into [0, num_buckets) deterministically via ((key * 2654435761) >>> 0) % num_buckets, returning 0 if num_buckets == 0.",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=[],
            has_memory=False,
            tokens=[
                _get(1),
                "i32_eqz",
                "if_i32",
                "i32_const_0",
                "else",
                _get(0),
                *_ce(0x9E3779B1),
                "i32_mul",
                _get(1),
                "i32_rem_u",
                "end",
                "return",
            ],
            args_list=[(1, 16), (42, 10), (9999, 64), (7, 0), (12345, 7)],
            ref_fn=lambda key, nb: 0 if nb == 0 else _i32(_u32(key * 0x9E3779B1) % _u32(nb)),
        )
    )
    return tasks


def _compound_ref(p: int, bps: int, n: int) -> int:
    cur = _i32(p)
    for _ in range(n):
        cur = _i32(cur + _tdiv(_i32(cur * bps), 10000))
    return cur


def _fnv1a_ref(data: list[int]) -> int:
    h = 0x811C9DC5
    for b in data:
        h = ((h ^ (b & 0xFF)) * 0x01000193) & 0xFFFFFFFF
    return _i32(h)


def _djb2_ref(data: list[int]) -> int:
    h = 5381
    for b in data:
        h = (h * 33 + (b & 0xFF)) & 0xFFFFFFFF
    return _i32(h)


def _adler32_ref(data: list[int]) -> int:
    a, b = 1, 0
    for x in data:
        a = (a + (x & 0xFF)) % 65521
        b = (b + a) % 65521
    return _i32(((b << 16) | a) & 0xFFFFFFFF)


def _fmix32_ref(h: int) -> int:
    h = _u32(h)
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    return _i32(h)


def _crc8_step_ref(crc: int, byte: int) -> int:
    c = (crc ^ byte) & 0xFF
    for _ in range(8):
        c = (((c << 1) ^ 0x07) & 0xFF) if (c & 0x80) else ((c << 1) & 0xFF)
    return _i32(c)


def _norm_p(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()


def _5grams(s: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", s.lower())
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def main() -> None:
    tasks = _build_tasks()
    assert len(tasks) == 40, f"Expected 40 tasks, got {len(tasks)}"

    # Load pilot_120 (and optional eval_bundle_296) prompts for leak check
    forb_norm: set[str] = set()
    forb_5g: set[tuple[str, ...]] = set()
    p120 = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl"
    for line in p120.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pr = json.loads(line)["prompt"]
            forb_norm.add(_norm_p(pr))
            forb_5g |= _5grams(pr)
    eval296_checked = False
    for cand_e296 in (
        ROOT / "benchmarks" / "eval_bundle_296.json",
        Path("/tmp/vc-v44-data/benchmarks/eval_bundle_296.json"),
    ):
        if cand_e296.is_file():
            eval296_checked = True
            e296 = json.loads(cand_e296.read_text(encoding="utf-8"))
            for row in e296.get("tasks", e296 if isinstance(e296, list) else []):
                if isinstance(row, dict) and row.get("prompt"):
                    forb_norm.add(_norm_p(str(row["prompt"])))
                    forb_5g |= _5grams(str(row["prompt"]))
            break
    if not eval296_checked:
        print("Note: eval_bundle_296.json not found locally; checked pilot_120 only.")

    suite_tasks: list[dict[str, Any]] = []
    cat_counts: dict[str, int] = {}

    with ManifoldClient() as mc:
        for t in tasks:
            # Leak check
            assert _norm_p(t.prompt) not in forb_norm, f"Prompt collision: {t.name}"
            gs = _5grams(t.prompt)
            if gs:
                overlap = len(gs & forb_5g) / len(gs)
                assert overlap < 0.6, f"5-gram overlap {overlap:.2f} for {t.name}"

            # Validate tokens & decode through manifold_mask
            ids: list[int] = []
            for tok in t.tokens:
                if tok not in TYPED_NAME_TO_ID:
                    raise SystemExit(f"Task {t.name}: unknown token {tok!r}")
                ids.append(TYPED_NAME_TO_ID[tok])

            dec = mc.mask(
                mode="typed_wasm",
                param_types=t.param_types,
                result_type=t.result_type,
                num_params=len(t.param_types),
                num_locals=len(t.locs),
                allow_memory=t.has_memory,
                max_body_tokens=160,
                max_control_depth=6,
                prefix_names=t.tokens,
                decode=True,
            )
            if not dec.get("finished") or dec.get("module") is None:
                raise SystemExit(
                    f"Task {t.name} failed MaskOracle decode: len={len(t.tokens)} "
                    f"stack={dec.get('stack_depth')} valid_next={dec.get('valid_token_names')}"
                )
            mod = dec["module"]

            # Execute every test case in live Wasmtime
            verified_cases: list[dict[str, Any]] = []
            if t.mem_cases is not None:
                for c in t.mem_cases:
                    rm_len = c.get("read_memory_len")
                    run_kwargs: dict[str, Any] = {
                        "args": [int(a) for a in c["args"]],
                        "ir": mod,
                        "memory_hex": c["memory_hex"],
                        "fuel": 200_000,
                    }
                    if rm_len is not None and int(rm_len) > 0:
                        run_kwargs["read_memory_len"] = int(rm_len)
                    r = mc.run(**run_kwargs)
                    if not r.get("ok") or r.get("trapped"):
                        raise SystemExit(f"Task {t.name} mem case trapped: {r}")
                    got = _i32(int((r.get("result_scalar") or {}).get("value", 0)))
                    exp = _i32(int(c["expect"]))
                    if got != exp:
                        raise SystemExit(
                            f"Task {t.name} mem mismatch for args={c['args']}: got={got} exp={exp}"
                        )
                    vc_case: dict[str, Any] = {
                        "args": list(c["args"]),
                        "memory_hex": c["memory_hex"],
                        "expect": exp,
                    }
                    if c.get("expect_memory_hex") is not None:
                        exp_mem = str(c["expect_memory_hex"]).lower()
                        assert rm_len is not None, f"Task {t.name} missing read_memory_len"
                        if int(rm_len) > 0:
                            got_mem = str(
                                r.get("memory_out_hex") or r.get("memory_hex") or ""
                            ).lower()
                            if got_mem[: len(exp_mem)] != exp_mem:
                                raise SystemExit(
                                    f"Task {t.name} memory mismatch for args={c['args']}: "
                                    f"got={got_mem[: len(exp_mem)]} exp={exp_mem}"
                                )
                        vc_case["expect_memory_hex"] = exp_mem
                        vc_case["read_memory_len"] = int(rm_len)
                    verified_cases.append(vc_case)
            else:
                for a_tup in t.args_list:
                    exp = _i32(int(t.ref_fn(*a_tup)))
                    r = mc.run(args=[_i32(int(x)) for x in a_tup], ir=mod, fuel=200_000)
                    if not r.get("ok") or r.get("trapped"):
                        raise SystemExit(f"Task {t.name} trapped on {a_tup}: {r}")
                    got = _i32(int((r.get("result_scalar") or {}).get("value", 0)))
                    if got != exp:
                        raise SystemExit(f"Task {t.name} mismatch on {a_tup}: got={got} exp={exp}")
                    verified_cases.append({"args": [_i32(int(x)) for x in a_tup], "expect": exp})

            cat_counts[t.category] = cat_counts.get(t.category, 0) + 1
            sig_id = 3 if t.has_memory else (4 if t.locs else 0)
            suite_tasks.append(
                {
                    "name": t.name,
                    "category": t.category,
                    "prompt": t.prompt,
                    "param_types": t.param_types,
                    "result_type": t.result_type,
                    "locals": t.locs,
                    "has_memory": t.has_memory,
                    "sig_id": sig_id,
                    "token_names": t.tokens,
                    "ids": ids,
                    "token_len": len(ids),
                    "hidden_cases": verified_cases,
                    "module": mod,
                }
            )

    out_path = ROOT / "benchmarks" / "real_world_bench_v2" / "suite.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "suite": "RealWorldBench_v2",
        "vocab_size": 160,
        "total_tasks": len(suite_tasks),
        "categories": cat_counts,
        "all_verified_wasmtime": True,
        "eval_bundle_296_checked": eval296_checked,
        "tasks": suite_tasks,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(suite_tasks)}/40 RealWorldBench_v2 tasks -> {out_path}")
    print("Categories:", json.dumps(cat_counts))


if __name__ == "__main__":
    main()
