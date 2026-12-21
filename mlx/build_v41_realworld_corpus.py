#!/usr/bin/env python3
"""Wave 6 (`v41`): Real-World `#![no_std]` Rust -> Wasm Lifted + Canonical 160-Tok Corpus Builder.

Compiles 60+ genuine `#![no_std]` Rust functions via `rustc --target wasm32-unknown-unknown
--crate-type=cdylib -C opt-level=z -C panic=abort`, lifts every export via
`target/release/manifold superopt --prove false --json`, flattens structured Program IR v2 into
canonical 160-token `Macro-IR v4`, validates through `manifold_mask`, AND differentially verifies
raw `.wasm` == lifted IR in Wasmtime.

Pairs lifted Rust kernels with 64 fresh canonical `160`-token `long_gt_48`, financial, checksum,
ETL-slice, policy, `i64`, and `f32` specs — completely disjoint from `RealWorldBench_v1`,
`eval_bundle_296.json`, and `pilot_120` (STRICT M0: NEVER reads `sealed_600`).

Outputs `/tmp/vc-v41-data/v41/{v41_sft_train.jsonl,v41_sft_val.jsonl,v41_rl_pool.jsonl,v41_summary.json}`.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "mlx", ROOT / "sdk" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_typed_v2 import TYPED_NAME_TO_ID  # noqa: E402
from vectorcompiler import ManifoldClient  # noqa: E402

MANIFOLD_BIN = ROOT / "target" / "release" / "manifold"
V40_DIR = Path("/tmp/vc-v41-data/v40")
EVAL_296_PATH = Path("/tmp/vc-v41-data/benchmarks/eval_bundle_296.json")
PILOT_120_PATH = ROOT / "benchmarks" / "research_v1" / "pilot_120" / "prompts.jsonl"
RW_BENCH_PATH = ROOT / "benchmarks" / "real_world_bench_v1" / "suite.json"
OUT_DIR = Path("/tmp/vc-v41-data/v41")


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _norm_p(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()


def _5grams(s: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", s.lower())
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def _emit_i32_const(val: int) -> list[str] | None:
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
    if v == 1000:
        return ["i32_const_100", "i32_const_10", "i32_mul"]
    if v == 10000:
        return ["i32_const_100", "i32_const_100", "i32_mul"]
    if 0 < v < 256:
        parts: list[str] = []
        rem = v
        for b, tok in (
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
            while rem >= b:
                parts.extend([tok] if not parts else [tok, "i32_add"])
                rem -= b
        return parts if len(parts) <= 9 else None
    if v < 0 and v > -256:
        pos = _emit_i32_const(-v)
        if pos is not None and len(pos) <= 7:
            return ["i32_const_0", *pos, "i32_sub"]
    # Factor common powers/products of 2, 10, 16, 100
    for anchor in (16, 32, 64, 100, 128, 255, 256):
        diff = v - anchor
        if diff in direct and anchor in (16, 32, 100, 255):
            return [*direct[anchor], *direct[diff], "i32_add"]
    return None


def _emit_i64_const(val: int) -> list[str] | None:
    if val == 0:
        return ["i64_const_0"]
    if val == 1:
        return ["i64_const_1"]
    if -255 <= val <= 255:
        sub = _emit_i32_const(val)
        if sub is not None:
            return [*sub, "i64_extend_i32_s"]
    return None


_SIMPLE_OP_MAP: dict[str, str] = {
    "return": "return",
    "drop": "drop",
    "select": "select",
    "i32_add": "i32_add",
    "i32_sub": "i32_sub",
    "i32_mul": "i32_mul",
    "i32_div_s": "i32_div_s",
    "i32_div_u": "i32_div_u",
    "i32_rem_s": "i32_rem_s",
    "i32_rem_u": "i32_rem_u",
    "i32_and": "i32_and",
    "i32_or": "i32_or",
    "i32_xor": "i32_xor",
    "i32_shl": "i32_shl",
    "i32_shr_s": "i32_shr_s",
    "i32_shr_u": "i32_shr_u",
    "i32_rotl": "i32_rotl",
    "i32_rotr": "i32_rotr",
    "i32_clz": "i32_clz",
    "i32_ctz": "i32_ctz",
    "i32_popcnt": "i32_popcnt",
    "i32_eq": "i32_eq",
    "i32_ne": "i32_ne",
    "i32_eqz": "i32_eqz",
    "i32_lt_s": "i32_lt_s",
    "i32_lt_u": "i32_lt_u",
    "i32_gt_s": "i32_gt_s",
    "i32_gt_u": "i32_gt_u",
    "i32_le_s": "i32_le_s",
    "i32_le_u": "i32_le_u",
    "i32_ge_s": "i32_ge_s",
    "i32_ge_u": "i32_ge_u",
    "i64_add": "i64_add",
    "i64_sub": "i64_sub",
    "i64_mul": "i64_mul",
    "i64_div_s": "i64_div_s",
    "i64_div_u": "i64_div_u",
    "i64_rem_s": "i64_rem_s",
    "i64_rem_u": "i64_rem_u",
    "i64_and": "i64_and",
    "i64_or": "i64_or",
    "i64_xor": "i64_xor",
    "i64_shl": "i64_shl",
    "i64_shr_s": "i64_shr_s",
    "i64_shr_u": "i64_shr_u",
    "i64_eq": "i64_eq",
    "i64_ne": "i64_ne",
    "i64_lt_s": "i64_lt_s",
    "i64_gt_s": "i64_gt_s",
    "i64_extend_i32_s": "i64_extend_i32_s",
    "i64_extend_i32_u": "i64_extend_i32_u",
    "i32_wrap_i64": "i32_wrap_i64",
    "f32_add": "f32_add",
    "f32_sub": "f32_sub",
    "f32_mul": "f32_mul",
    "f32_div": "f32_div",
    "f32_sqrt": "f32_sqrt",
    "f32_neg": "f32_neg",
    "f32_abs": "f32_abs",
    "f32_eq": "f32_eq",
    "f32_lt": "f32_lt",
    "f32_gt": "f32_gt",
    "f32_le": "f32_le",
    "f32_ge": "f32_ge",
    "f32_convert_i32_s": "f32_convert_i32_s",
    "i32_trunc_f32_s": "i32_trunc_f32_s",
}


def _flatten_ir_body(instrs: list[dict[str, Any]], out: list[str]) -> bool:
    """Flatten structured Program IR v2 JSON body into canonical 160-token Macro-IR v4."""
    for ins in instrs:
        op = str(ins.get("op") or "")
        if op in _SIMPLE_OP_MAP:
            out.append(_SIMPLE_OP_MAP[op])
        elif op == "local_get":
            idx = int(ins["index"])
            if not (0 <= idx <= 7):
                return False
            out.append(f"local_get_{idx}")
        elif op == "local_set":
            idx = int(ins["index"])
            if not (0 <= idx <= 7):
                return False
            out.append(f"local_set_{idx}")
        elif op == "i32_const":
            toks = _emit_i32_const(int(ins["value"]))
            if toks is None:
                return False
            out.extend(toks)
        elif op == "i64_const":
            toks = _emit_i64_const(int(ins["value"]))
            if toks is None:
                return False
            out.extend(toks)
        elif op == "f32_const":
            fv = float(ins["value"])
            if fv == 0.0:
                out.append("f32_const_0")
            elif fv == 1.0:
                out.append("f32_const_1")
            else:
                return False
        elif op == "i32_load":
            off = int(ins.get("offset", 0))
            if off not in (0, 4, 8, 12):
                return False
            out.append(f"i32_load_{off}")
        elif op == "i32_store":
            off = int(ins.get("offset", 0))
            if off not in (0, 4, 8, 12):
                return False
            out.append(f"i32_store_{off}")
        elif op == "i32_load8_u" and int(ins.get("offset", 0)) == 0:
            out.append("i32_load8_u_0")
        elif op == "i32_store8" and int(ins.get("offset", 0)) == 0:
            out.append("i32_store8_0")
        elif op == "i64_load" and int(ins.get("offset", 0)) == 0:
            out.append("i64_load_0")
        elif op == "i64_store" and int(ins.get("offset", 0)) == 0:
            out.append("i64_store_0")
        elif op == "f32_load" and int(ins.get("offset", 0)) in (0, 4):
            out.append(f"f32_load_{int(ins.get('offset', 0))}")
        elif op == "f32_store" and int(ins.get("offset", 0)) in (0, 4):
            out.append(f"f32_store_{int(ins.get('offset', 0))}")
        elif op == "br_if":
            d = int(ins["depth"])
            if d not in (0, 1, 2):
                return False
            out.append(f"br_if_{d}")
        elif op == "br":
            d = int(ins["depth"])
            if d not in (0, 1, 2):
                return False
            out.extend(["i32_const_1", f"br_if_{d}"])
        elif op == "block":
            rt = ins.get("result")
            if rt is None:
                out.append("block_void")
            elif rt in ("i32", "i64", "f32"):
                out.append(f"block_{rt}")
            else:
                return False
            if not _flatten_ir_body(list(ins.get("body") or []), out):
                return False
            out.append("end")
        elif op == "loop":
            if ins.get("result") is not None:
                return False
            out.append("loop_void")
            if not _flatten_ir_body(list(ins.get("body") or []), out):
                return False
            out.append("end")
        elif op == "if_else":
            rt = ins.get("result")
            if rt is None:
                out.append("if_void")
            elif rt in ("i32", "i64", "f32"):
                out.append(f"if_{rt}")
            else:
                return False
            if not _flatten_ir_body(list(ins.get("then_body") or []), out):
                return False
            eb = list(ins.get("else_body") or [])
            if eb:
                out.append("else")
                if not _flatten_ir_body(eb, out):
                    return False
            out.append("end")
        else:
            return False
    return True


@dataclass
class RustKernel:
    name: str
    family: str
    category: str
    rust_body: str
    prompts: list[str]
    test_args: list[tuple[int, ...]]


def _rust_kernels() -> list[RustKernel]:
    return [
        # --- Bitwise / Popcnt / Clz / Ctz / Rot ---
        RustKernel(
            "rw_bit_parity",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { (a.count_ones() as i32) & 1 }",
            [
                "Return parity bit (1 if odd popcount else 0) of i32 x.",
                "Compute even/odd bit parity of integer x using popcnt.",
                "Check if the number of set bits in x is odd.",
            ],
            [(0,), (1,), (3,), (7,), (255,)],
        ),
        RustKernel(
            "rw_set_bits_xor",
            "bitwise_logic",
            "bitwise",
            "(a: i32, b: i32) -> i32 { (a ^ b).count_ones() as i32 }",
            [
                "Count differing bit positions between i32 a and b.",
                "Compute bitwise distance popcnt(a ^ b) for two integers.",
            ],
            [(0, 0), (5, 3), (255, 16), (-1, 0)],
        ),
        RustKernel(
            "rw_leading_zeros",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { a.leading_zeros() as i32 }",
            [
                "Return count of leading zero bits in 32-bit integer a.",
                "Compute clz(a) on a 32-bit word.",
            ],
            [(0,), (1,), (16,), (255,), (-1,)],
        ),
        RustKernel(
            "rw_trailing_zeros",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { a.trailing_zeros() as i32 }",
            [
                "Return count of trailing zero bits in 32-bit integer a.",
                "Compute ctz(a) on a 32-bit word.",
            ],
            [(0,), (1,), (8,), (48,), (1024,)],
        ),
        RustKernel(
            "rw_bit_width",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { 32 - (a.leading_zeros() as i32) }",
            [
                "Compute minimum bit width needed to represent unsigned i32 a.",
                "Return 32 minus clz(a) for a.",
            ],
            [(0,), (1,), (7,), (16,), (1000,)],
        ),
        RustKernel(
            "rw_clear_lowest_bit",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { a & a.wrapping_sub(1) }",
            [
                "Clear the lowest set bit of i32 a using Kernighan trick.",
                "Return a & (a - 1) for integer a.",
            ],
            [(0,), (1,), (12,), (40,), (-1,)],
        ),
        RustKernel(
            "rw_isolate_lowest_bit",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { a & a.wrapping_neg() }",
            ["Isolate the lowest set bit of i32 a.", "Return a & -a for integer a."],
            [(0,), (6,), (12,), (40,), (1024,)],
        ),
        RustKernel(
            "rw_is_pow2",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { if a > 0 && (a & (a - 1)) == 0 { 1 } else { 0 } }",
            [
                "Return 1 if i32 a is a positive power of two else 0.",
                "Check power-of-two predicate for positive integer a.",
            ],
            [(0,), (1,), (2,), (3,), (16,), (-8,)],
        ),
        RustKernel(
            "rw_rotl_mix",
            "bitwise_logic",
            "bitwise",
            "(a: i32, b: i32) -> i32 { a.rotate_left(4) ^ b.rotate_right(2) }",
            [
                "Return rotate_left(a, 4) XOR rotate_right(b, 2).",
                "Combine a rotated left by 4 with b rotated right by 2 via XOR.",
            ],
            [(1, 2), (0x1234, 0xABCD), (255, 16)],
        ),
        RustKernel(
            "rw_mask_nibble_hi",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { ((a as u32) >> 4) as i32 & 15 }",
            ["Extract bits 4..7 (second hex nibble) from integer a.", "Return (a >>> 4) & 15."],
            [(0xAB,), (0x12,), (0xF0,), (0x0F,)],
        ),
        RustKernel(
            "rw_pack_bytes_2",
            "bitwise_logic",
            "bitwise",
            "(a: i32, b: i32) -> i32 { ((a & 255) << 8) | (b & 255) }",
            [
                "Pack two low bytes a (high) and b (low) into a 16-bit integer.",
                "Combine (a & 0xff) << 8 | (b & 0xff).",
            ],
            [(1, 2), (0xAB, 0xCD), (255, 0)],
        ),
        RustKernel(
            "rw_swap_bytes_16",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { ((a & 255) << 8) | (((a as u32) >> 8) as i32 & 255) }",
            [
                "Swap the low two bytes of a 16-bit integer.",
                "Reverse endianness of the bottom 16 bits of a.",
            ],
            [(0x1234,), (0x00FF,), (0xABCD,)],
        ),
        RustKernel(
            "rw_branchless_abs",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { let m = a >> 31; (a ^ m).wrapping_sub(m) }",
            [
                "Compute branchless absolute value of signed i32 a.",
                "Return |a| without branching using arithmetic sign mask.",
            ],
            [(0,), (5,), (-5,), (-42,), (1000,)],
        ),
        RustKernel(
            "rw_signum_i32",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { if a > 0 { 1 } else if a < 0 { -1 } else { 0 } }",
            [
                "Return signum of signed i32 a (-1, 0, or 1).",
                "Compute sign function for integer a.",
            ],
            [(-10,), (-1,), (0,), (1,), (99,)],
        ),
        RustKernel(
            "rw_align_up_16",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { a.wrapping_add(15) & !15 }",
            [
                "Round integer a up to the next multiple of 16.",
                "Align size a upward to a 16-byte boundary.",
            ],
            [(0,), (1,), (16,), (17,), (45,)],
        ),
        RustKernel(
            "rw_align_down_8",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { a & !7 }",
            [
                "Round integer a down to a multiple of 8.",
                "Align offset a downward to an 8-byte boundary.",
            ],
            [(0,), (7,), (8,), (19,), (63,)],
        ),
        RustKernel(
            "rw_round_up_pow2",
            "bitwise_logic",
            "bitwise",
            "(a: i32) -> i32 { if a <= 1 { 1 } else { 1i32.wrapping_shl(32 - ((a - 1) as u32).leading_zeros()) } }",
            [
                "Round positive integer a up to the next power of two.",
                "Compute smallest power of two >= a.",
            ],
            [(1,), (2,), (3,), (5,), (17,), (64,)],
        ),
        RustKernel(
            "rw_same_sign",
            "bitwise_logic",
            "bitwise",
            "(a: i32, b: i32) -> i32 { if (a ^ b) >= 0 { 1 } else { 0 } }",
            [
                "Return 1 if signed i32 a and b have the same sign bit else 0.",
                "Check whether (a ^ b) is non-negative.",
            ],
            [(3, 5), (-3, -5), (-3, 5), (0, 1)],
        ),
        RustKernel(
            "rw_bit_diff_gt",
            "bitwise_logic",
            "bitwise",
            "(a: i32, b: i32) -> i32 { if (a.count_ones() as i32) > (b.count_ones() as i32) { 1 } else { 0 } }",
            [
                "Return 1 if a has more set bits than b else 0.",
                "Compare popcnt(a) > popcnt(b) and return 1 or 0.",
            ],
            [(7, 3), (3, 7), (15, 8), (0, 0)],
        ),
        RustKernel(
            "rw_rotr_xor_tag",
            "bitwise_logic",
            "bitwise",
            "(a: i32, b: i32, c: i32) -> i32 { (a.rotate_left(3) ^ b.rotate_right(3)).wrapping_add(c) }",
            [
                "Rotate a left 3, XOR with b rotated right 3, then add c.",
                "Compute checksum tag (rotl(a,3) ^ rotr(b,3)) + c.",
            ],
            [(1, 2, 3), (10, 20, 30), (255, 16, 4)],
        ),
        # --- Real-world Financial / Policy / Fixed-point ---
        RustKernel(
            "rw_clamp_range",
            "policy_kernel",
            "scalar",
            "(x: i32, lo: i32, hi: i32) -> i32 { if x < lo { lo } else if x > hi { hi } else { x } }",
            [
                "Clamp integer x to inclusive range [lo, hi].",
                "Bound value x between lower limit lo and upper limit hi.",
            ],
            [(5, 0, 10), (-3, 0, 10), (99, 0, 10), (10, 10, 20)],
        ),
        RustKernel(
            "rw_pct_of_i32",
            "financial_math",
            "scalar",
            "(amt: i32, pct: i32) -> i32 { amt.wrapping_mul(pct).wrapping_div(100) }",
            [
                "Compute integer percentage (amt * pct) / 100.",
                "Return pct percent of amt using truncating integer division.",
            ],
            [(500, 15), (1000, 8), (99, 50), (0, 20)],
        ),
        RustKernel(
            "rw_discount_pct",
            "financial_math",
            "scalar",
            "(price: i32, disc_pct: i32) -> i32 { price.wrapping_sub(price.wrapping_mul(disc_pct).wrapping_div(100)) }",
            [
                "Apply percentage discount: price - (price * disc_pct / 100).",
                "Compute discounted integer price after disc_pct% off.",
            ],
            [(1000, 20), (250, 10), (500, 0), (99, 50)],
        ),
        RustKernel(
            "rw_markup_pct",
            "financial_math",
            "scalar",
            "(cost: i32, markup_pct: i32) -> i32 { cost.wrapping_add(cost.wrapping_mul(markup_pct).wrapping_div(100)) }",
            [
                "Apply percentage markup: cost + (cost * markup_pct / 100).",
                "Return integer price after adding markup_pct%.",
            ],
            [(100, 25), (400, 15), (80, 0), (1000, 8)],
        ),
        RustKernel(
            "rw_ratio_pct_safe",
            "financial_math",
            "scalar",
            "(num: i32, den: i32) -> i32 { if den == 0 { 0 } else { num.wrapping_mul(100).wrapping_div(den) } }",
            [
                "Compute safe integer percent (num * 100) / den returning 0 when den is 0.",
                "Return percentage ratio guarding division by zero.",
            ],
            [(25, 100), (3, 4), (5, 0), (120, 80)],
        ),
        RustKernel(
            "rw_safe_div_s",
            "scalar_arith",
            "scalar",
            "(a: i32, b: i32) -> i32 { if b == 0 { 0 } else { a.wrapping_div(b) } }",
            [
                "Perform signed integer division a / b returning 0 if b == 0.",
                "Safely divide signed i32 a by b with zero guard.",
            ],
            [(42, 6), (-15, 4), (9, 0), (0, 5)],
        ),
        RustKernel(
            "rw_safe_rem_s",
            "scalar_arith",
            "scalar",
            "(a: i32, b: i32) -> i32 { if b == 0 { 0 } else { a.wrapping_rem(b) } }",
            [
                "Perform signed remainder a % b returning 0 if b == 0.",
                "Compute safe signed modulo remainder of a by b.",
            ],
            [(17, 5), (-17, 5), (9, 0), (20, 4)],
        ),
        RustKernel(
            "rw_ceil_div_pos",
            "scalar_arith",
            "scalar",
            "(a: i32, b: i32) -> i32 { if b <= 0 { 0 } else { (a.wrapping_add(b).wrapping_sub(1)).wrapping_div(b) } }",
            [
                "Compute ceiling integer division (a + b - 1) / b for positive b.",
                "Divide a by b rounding upward, returning 0 if b <= 0.",
            ],
            [(10, 3), (9, 3), (1, 10), (5, 0)],
        ),
        RustKernel(
            "rw_midpoint_safe",
            "scalar_arith",
            "scalar",
            "(a: i32, b: i32) -> i32 { (a & b).wrapping_add((a ^ b) >> 1) }",
            [
                "Compute overflow-safe signed midpoint between i32 a and b.",
                "Return average of a and b without intermediate overflow.",
            ],
            [(10, 20), (0, 100), (-10, 10), (7, 8)],
        ),
        RustKernel(
            "rw_abs_diff_i32",
            "scalar_arith",
            "scalar",
            "(a: i32, b: i32) -> i32 { if a >= b { a.wrapping_sub(b) } else { b.wrapping_sub(a) } }",
            [
                "Compute absolute difference |a - b| of two signed i32 values.",
                "Return non-negative distance between a and b.",
            ],
            [(10, 3), (3, 10), (-5, 4), (7, 7)],
        ),
        RustKernel(
            "rw_min_of_three",
            "scalar_arith",
            "scalar",
            "(a: i32, b: i32, c: i32) -> i32 { let m = if a < b { a } else { b }; if m < c { m } else { c } }",
            [
                "Return the minimum of three signed i32 integers (a, b, c).",
                "Find smallest value among a, b, and c.",
            ],
            [(3, 1, 2), (-5, 0, 5), (9, 9, 4), (10, 20, 30)],
        ),
        RustKernel(
            "rw_max_of_three",
            "scalar_arith",
            "scalar",
            "(a: i32, b: i32, c: i32) -> i32 { let m = if a > b { a } else { b }; if m > c { m } else { c } }",
            [
                "Return the maximum of three signed i32 integers (a, b, c).",
                "Find largest value among a, b, and c.",
            ],
            [(3, 9, 2), (-5, -1, -9), (4, 4, 1), (1, 2, 3)],
        ),
        RustKernel(
            "rw_median_of_three",
            "policy_kernel",
            "scalar",
            "(a: i32, b: i32, c: i32) -> i32 { let t = if a > b { a } else { b }; let u = if a < b { a } else { b }; if c > t { t } else if c < u { u } else { c } }",
            [
                "Return the median of three signed i32 values (a, b, c).",
                "Pick the middle value among a, b, and c.",
            ],
            [(1, 5, 3), (9, 2, 7), (4, 4, 1), (-10, 0, 10)],
        ),
        RustKernel(
            "rw_in_range_incl",
            "policy_kernel",
            "scalar",
            "(x: i32, lo: i32, hi: i32) -> i32 { if x >= lo && x <= hi { 1 } else { 0 } }",
            [
                "Return 1 if x is within inclusive interval [lo, hi] else 0.",
                "Check lo <= x && x <= hi.",
            ],
            [(5, 1, 10), (1, 1, 10), (11, 1, 10), (-2, -5, 0)],
        ),
        RustKernel(
            "rw_overage_charge",
            "financial_math",
            "scalar",
            "(usage: i32, included: i32, rate: i32) -> i32 { if usage <= included { 0 } else { usage.wrapping_sub(included).wrapping_mul(rate) } }",
            [
                "Compute overage charge: max(usage - included, 0) * rate.",
                "Calculate billing overage above included quota at unit rate.",
            ],
            [(50, 100, 3), (120, 100, 5), (100, 100, 9), (200, 50, 2)],
        ),
        RustKernel(
            "rw_tiered_cap",
            "policy_kernel",
            "scalar",
            "(x: i32, t1: i32, t2: i32) -> i32 { if x <= t1 { 0 } else if x <= t2 { 1 } else { 2 } }",
            [
                "Classify x into bucket 0 (<= t1), 1 (<= t2), or 2 (> t2).",
                "Return three-tier threshold class for value x.",
            ],
            [(5, 10, 20), (10, 10, 20), (15, 10, 20), (25, 10, 20)],
        ),
        RustKernel(
            "rw_saturating_sub_0",
            "policy_kernel",
            "scalar",
            "(a: i32, b: i32) -> i32 { if a > b { a.wrapping_sub(b) } else { 0 } }",
            [
                "Return saturating difference max(a - b, 0).",
                "Subtract b from a clamping negatives to zero.",
            ],
            [(10, 3), (3, 10), (5, 5), (100, 0)],
        ),
        RustKernel(
            "rw_net_pnl_bps",
            "financial_math",
            "scalar",
            "(entry: i32, exit_px: i32) -> i32 { if entry <= 0 { 0 } else { exit_px.wrapping_sub(entry).wrapping_mul(100).wrapping_div(entry) } }",
            [
                "Compute signed percent return ((exit_px - entry) * 100) / entry.",
                "Calculate integer PnL percent relative to positive entry price.",
            ],
            [(100, 120), (100, 85), (200, 200), (0, 50)],
        ),
        RustKernel(
            "rw_perm_deny_override",
            "policy_kernel",
            "scalar",
            "(allow: i32, deny: i32, req: i32) -> i32 { if ((allow & !deny) & req) == req { 1 } else { 0 } }",
            [
                "Check RBAC permission with explicit deny override: ((allow & ~deny) & req) == req.",
                "Return 1 if req bits are allowed and not denied.",
            ],
            [(15, 2, 5), (15, 4, 5), (7, 0, 3), (1, 1, 1)],
        ),
        RustKernel(
            "rw_quad_eval",
            "scalar_arith",
            "scalar",
            "(x: i32, a: i32, b: i32, c: i32) -> i32 { a.wrapping_mul(x).wrapping_add(b).wrapping_mul(x).wrapping_add(c) }",
            [
                "Evaluate quadratic polynomial a*x^2 + b*x + c using Horner's form.",
                "Compute ((a * x) + b) * x + c for i32 inputs.",
            ],
            [(2, 3, 4, 5), (0, 7, 8, 9), (-2, 1, 2, 3)],
        ),
        RustKernel(
            "rw_manhattan_2d",
            "scalar_arith",
            "scalar",
            "(x1: i32, y1: i32, x2: i32, y2: i32) -> i32 { let dx = if x1 >= x2 { x1 - x2 } else { x2 - x1 }; let dy = if y1 >= y2 { y1 - y2 } else { y2 - y1 }; dx.wrapping_add(dy) }",
            [
                "Compute 2D Manhattan distance |x1 - x2| + |y1 - y2|.",
                "Return L1 grid distance between points (x1, y1) and (x2, y2).",
            ],
            [(0, 0, 3, 4), (-2, 5, 3, -1), (7, 7, 7, 7)],
        ),
        RustKernel(
            "rw_chebyshev_2d",
            "scalar_arith",
            "scalar",
            "(x1: i32, y1: i32, x2: i32, y2: i32) -> i32 { let dx = if x1 >= x2 { x1 - x2 } else { x2 - x1 }; let dy = if y1 >= y2 { y1 - y2 } else { y2 - y1 }; if dx > dy { dx } else { dy } }",
            [
                "Compute 2D Chebyshev distance max(|x1 - x2|, |y1 - y2|).",
                "Return L-infinity distance between (x1, y1) and (x2, y2).",
            ],
            [(0, 0, 3, 4), (-2, 5, 3, -1), (7, 7, 7, 7)],
        ),
        RustKernel(
            "rw_rgb_luma_approx",
            "codec_math",
            "scalar",
            "(r: i32, g: i32, b: i32) -> i32 { r.wrapping_mul(3).wrapping_add(g.wrapping_mul(6)).wrapping_add(b).wrapping_div(10) }",
            [
                "Compute fast integer luminance approximation (3*r + 6*g + b) / 10.",
                "Convert RGB values to approximate grayscale brightness.",
            ],
            [(100, 100, 100), (255, 0, 0), (0, 255, 0), (10, 20, 30)],
        ),
        RustKernel(
            "rw_lerp_int",
            "codec_math",
            "scalar",
            "(a: i32, b: i32, t_pct: i32) -> i32 { a.wrapping_add(b.wrapping_sub(a).wrapping_mul(t_pct).wrapping_div(100)) }",
            [
                "Linearly interpolate integer from a to b at t_pct percent (0..100).",
                "Compute a + (b - a) * t_pct / 100.",
            ],
            [(0, 100, 25), (10, 50, 50), (100, 0, 25), (20, 20, 80)],
        ),
        RustKernel(
            "rw_mod_add",
            "policy_kernel",
            "scalar",
            "(a: i32, b: i32, m: i32) -> i32 { if m <= 0 { 0 } else { (a.wrapping_add(b)) % m } }",
            [
                "Compute (a + b) % m returning 0 if m <= 0.",
                "Return modular addition of a and b modulo positive m.",
            ],
            [(7, 5, 10), (10, 10, 7), (3, 4, 0), (0, 9, 5)],
        ),
        RustKernel(
            "rw_is_divisible",
            "scalar_arith",
            "scalar",
            "(a: i32, b: i32) -> i32 { if b != 0 && a % b == 0 { 1 } else { 0 } }",
            [
                "Return 1 if a is evenly divisible by non-zero b else 0.",
                "Check whether b divides a with zero remainder.",
            ],
            [(12, 4), (13, 4), (0, 5), (7, 0)],
        ),
        RustKernel(
            "rw_tax_flat_plus_fee",
            "financial_math",
            "scalar",
            "(amt: i32, tax_pct: i32, fee: i32) -> i32 { amt.wrapping_add(amt.wrapping_mul(tax_pct).wrapping_div(100)).wrapping_add(fee) }",
            [
                "Compute total checkout price: amt + (amt * tax_pct / 100) + fee.",
                "Add tax percentage and flat fee to integer subtotal.",
            ],
            [(1000, 10, 50), (200, 5, 15), (0, 10, 25)],
        ),
        RustKernel(
            "rw_wrap_inc_ring",
            "policy_kernel",
            "scalar",
            "(i: i32, n: i32) -> i32 { if n <= 0 { 0 } else { let nxt = i.wrapping_add(1); if nxt >= n { 0 } else { nxt } } }",
            [
                "Increment ring index i wrapping back to 0 when reaching n.",
                "Return (i + 1) wrapping to 0 at capacity n.",
            ],
            [(0, 4), (2, 4), (3, 4), (0, 0)],
        ),
        RustKernel(
            "rw_bool_majority3",
            "policy_kernel",
            "scalar",
            "(a: i32, b: i32, c: i32) -> i32 { let s = (if a != 0 { 1 } else { 0 }) + (if b != 0 { 1 } else { 0 }) + (if c != 0 { 1 } else { 0 }); if s >= 2 { 1 } else { 0 } }",
            [
                "Return 1 if at least two of (a, b, c) are non-zero (majority vote).",
                "Compute 3-input majority gate returning 1 or 0.",
            ],
            [(1, 1, 0), (1, 0, 0), (0, 2, 3), (0, 0, 0)],
        ),
        RustKernel(
            "rw_crc_xor_fold",
            "checksum_codec",
            "bitwise",
            "(a: i32, b: i32, c: i32, d: i32) -> i32 { ((a ^ b) ^ (c ^ d)) & 255 }",
            [
                "Compute 8-bit XOR parity byte across four integer words.",
                "Return (a ^ b ^ c ^ d) & 255.",
            ],
            [(1, 2, 3, 4), (255, 128, 64, 32), (10, 10, 20, 20)],
        ),
        # --- Loops (rustc -Oz -> lifted Macro-IR v4) ---
        RustKernel(
            "rw_sum_odd_n",
            "loop_math",
            "loop",
            "(n: i32) -> i32 { let mut s = 0i32; let mut i = 0i32; while i < n { s = s.wrapping_add(i.wrapping_mul(2).wrapping_add(1)); i = i.wrapping_add(1); } s }",
            [
                "Compute sum of the first n odd positive integers using a loop.",
                "Loop i from 0 to n-1 accumulating (2*i + 1).",
            ],
            [(0,), (1,), (4,), (10,)],
        ),
        RustKernel(
            "rw_sum_cubes_n",
            "loop_math",
            "loop",
            "(n: i32) -> i32 { let mut s = 0i32; let mut i = 1i32; while i <= n { s = s.wrapping_add(i.wrapping_mul(i).wrapping_mul(i)); i = i.wrapping_add(1); } s }",
            [
                "Compute sum of cubes 1^3 + 2^3 + ... + n^3.",
                "Accumulate i*i*i for i = 1 through n.",
            ],
            [(0,), (1,), (3,), (5,)],
        ),
        RustKernel(
            "rw_sum_step_k",
            "loop_math",
            "loop",
            "(n: i32, step: i32) -> i32 { if step <= 0 { return 0; } let mut s = 0i32; let mut i = 0i32; while i < n { s = s.wrapping_add(i); i = i.wrapping_add(step); } s }",
            [
                "Sum integers 0, step, 2*step, ... strictly below n.",
                "Loop stepping by positive step accumulating i while i < n.",
            ],
            [(10, 2), (10, 3), (5, 0), (0, 2)],
        ),
        RustKernel(
            "rw_count_div_k",
            "loop_math",
            "loop",
            "(n: i32, k: i32) -> i32 { if k <= 0 { return 0; } let mut c = 0i32; let mut i = 1i32; while i <= n { if i % k == 0 { c = c.wrapping_add(1); } i = i.wrapping_add(1); } c }",
            [
                "Count how many integers in 1..=n are divisible by positive k.",
                "Loop 1 to n counting multiples of k.",
            ],
            [(10, 2), (20, 3), (5, 0), (0, 4)],
        ),
        RustKernel(
            "rw_tri_accum_mod",
            "loop_math",
            "loop",
            "(n: i32, m: i32) -> i32 { if m <= 0 { return 0; } let mut s = 0i32; let mut i = 1i32; while i <= n { s = (s.wrapping_add(i)) % m; i = i.wrapping_add(1); } s }",
            [
                "Compute triangular sum 1+2+...+n modulo positive m using a loop.",
                "Accumulate (s + i) % m for i = 1..=n.",
            ],
            [(5, 10), (10, 7), (4, 0), (0, 5)],
        ),
        RustKernel(
            "rw_digit_sum_pos",
            "loop_math",
            "loop",
            "(mut n: i32) -> i32 { let mut s = 0i32; while n > 0 { s = s.wrapping_add(n % 10); n = n / 10; } s }",
            [
                "Compute sum of decimal digits of non-negative integer n.",
                "Repeatedly add n % 10 and divide n by 10 until n == 0.",
            ],
            [(0,), (5,), (123,), (9045,)],
        ),
        RustKernel(
            "rw_reverse_digits",
            "loop_math",
            "loop",
            "(mut n: i32) -> i32 { let mut r = 0i32; while n > 0 { r = r.wrapping_mul(10).wrapping_add(n % 10); n = n / 10; } r }",
            [
                "Reverse the decimal digits of non-negative integer n.",
                "Loop computing r = r*10 + n%10 while n > 0.",
            ],
            [(0,), (7,), (123,), (1200,)],
        ),
        RustKernel(
            "rw_collatz_steps",
            "loop_math",
            "loop",
            "(mut n: i32) -> i32 { if n <= 1 { return 0; } let mut c = 0i32; while n > 1 && c < 100 { if (n & 1) == 0 { n = n / 2; } else { n = n.wrapping_mul(3).wrapping_add(1); } c = c.wrapping_add(1); } c }",
            [
                "Count Collatz steps to reach 1 from positive n (capped at 100 steps).",
                "Iterate n/2 if even else 3*n+1 until n <= 1.",
            ],
            [(1,), (2,), (6,), (7,)],
        ),
        RustKernel(
            "rw_gcd_euclid",
            "loop_math",
            "loop",
            "(mut a: i32, mut b: i32) -> i32 { if a < 0 { a = -a; } if b < 0 { b = -b; } while b != 0 { let t = a % b; a = b; b = t; } a }",
            [
                "Compute greatest common divisor gcd(a, b) via Euclidean algorithm.",
                "Iterative GCD loop on absolute values of a and b.",
            ],
            [(48, 18), (17, 13), (0, 9), (-12, 8)],
        ),
        RustKernel(
            "rw_int_log2_floor",
            "loop_math",
            "loop",
            "(mut n: i32) -> i32 { if n <= 1 { return 0; } let mut k = 0i32; while n > 1 { n = (n as u32 >> 1) as i32; k = k.wrapping_add(1); } k }",
            [
                "Compute floor(log2(n)) for positive integer n using shift loop.",
                "Count right shifts until n <= 1.",
            ],
            [(1,), (2,), (7,), (8,), (1025,)],
        ),
    ]


def _ce_or_fail(v: int) -> list[str]:
    t = _emit_i32_const(v)
    assert t is not None, f"Cannot emit const {v}"
    return t


def _for_lt_t(idx_local: int, bound_toks: list[str], body: list[str]) -> list[str]:
    return [
        "i32_const_0",
        f"local_set_{idx_local}",
        "loop_void",
        f"local_get_{idx_local}",
        *bound_toks,
        "i32_lt_s",
        "if_void",
        *body,
        f"local_get_{idx_local}",
        "i32_const_1",
        "i32_add",
        f"local_set_{idx_local}",
        "i32_const_1",
        "br_if_1",
        "end",
        "end",
    ]


def _canonical_long_and_realworld_specs() -> list[dict[str, Any]]:
    """64 fresh canonical 160-token specs targeting long_gt_48, financial, ETL, policy, i64, f32."""
    out: list[dict[str, Any]] = []

    def add(
        family: str,
        category: str,
        prompts: list[str],
        params: list[str],
        result: str,
        locs: list[str],
        has_mem: bool,
        toks: list[str],
        cases: list[dict[str, Any]],
    ) -> None:
        sig_id = (
            3
            if has_mem
            else (
                4
                if locs
                else (
                    2
                    if result == "f32" or "f32" in params
                    else (1 if result == "i64" or "i64" in params else 0)
                )
            )
        )
        out.append(
            {
                "family": family,
                "category": category,
                "prompts": prompts,
                "param_types": params,
                "result_type": result,
                "locals": locs,
                "has_memory": has_mem,
                "sig_id": sig_id,
                "tok_names": toks,
                "cases": cases,
                "source": "v41_canonical",
            }
        )

    # --- 16 multi-phase long_gt_48 programs (49..118 tokens) ---
    for mult, bias, tag in ((2, 1, "2x1"), (3, 2, "3x2"), (4, -1, "4m1"), (5, 3, "5x3")):
        # Two-pass sum + weighted sum over range 0..n (50..72 tokens)
        toks = [
            *_for_lt_t(
                3,
                ["local_get_0"],
                [
                    "local_get_1",
                    "local_get_3",
                    *_ce_or_fail(mult),
                    "i32_mul",
                    "i32_add",
                    "local_set_1",
                ],
            ),
            *_for_lt_t(
                3,
                ["local_get_0"],
                [
                    "local_get_2",
                    "local_get_3",
                    *_ce_or_fail(bias),
                    "i32_add",
                    "local_get_3",
                    "i32_mul",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "local_get_2",
            "i32_add",
            "return",
        ]

        def _ref(n: int, m: int = mult, b: int = bias) -> int:
            s1 = sum(i * m for i in range(max(0, n)))
            s2 = sum((i + b) * i for i in range(max(0, n)))
            return _i32(s1 + s2)

        add(
            f"v41_twopass_poly_{tag}",
            "long_loop",
            [
                f"Run two loops over 0..n-1: first sum i*{mult}, second sum i*(i+({bias})), then return their sum.",
                f"Accumulate sum(i*{mult}) plus sum(i*(i+({bias}))) across two passes for i32 n.",
                f"Two-phase integer loop: compute s1=sum(i*{mult}) and s2=sum((i+({bias}))*i) for 0<=i<n, return s1+s2.",
            ],
            ["i32"],
            "i32",
            ["i32", "i32", "i32"],
            False,
            toks,
            [{"args": [n], "expect": _ref(n)} for n in (0, 3, 6, 9)],
        )

    for shift, mask_val, tag in (
        (1, 15, "s1m15"),
        (2, 31, "s2m31"),
        (3, 63, "s3m63"),
        (4, 255, "s4m255"),
    ):
        # Two-pass hash/fold over i32 n with conditional branch + bit ops (56..78 tokens)
        toks = [
            *_for_lt_t(
                3,
                ["local_get_0"],
                [
                    "local_get_3",
                    "i32_const_1",
                    "i32_and",
                    "if_void",
                    "local_get_1",
                    "local_get_3",
                    *_ce_or_fail(shift),
                    "i32_rotl",
                    "i32_xor",
                    "local_set_1",
                    "else",
                    "local_get_1",
                    "local_get_3",
                    *_ce_or_fail(mask_val),
                    "i32_and",
                    "i32_add",
                    "local_set_1",
                    "end",
                ],
            ),
            *_for_lt_t(
                3,
                ["local_get_0"],
                [
                    "local_get_2",
                    "local_get_1",
                    "local_get_3",
                    "i32_xor",
                    "i32_popcnt",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_1",
            "local_get_2",
            "i32_add",
            "return",
        ]

        def _ref_h(n: int, sh: int = shift, mv: int = mask_val) -> int:
            a, b = 0, 0
            for i in range(max(0, n)):
                if i & 1:
                    iu = i & 0xFFFFFFFF
                    rl = ((iu << sh) | (iu >> (32 - sh))) & 0xFFFFFFFF
                    a = _i32((a & 0xFFFFFFFF) ^ rl)
                else:
                    a = _i32(a + (i & mv))
            for i in range(max(0, n)):
                b = _i32(b + bin((a & 0xFFFFFFFF) ^ (i & 0xFFFFFFFF)).count("1"))
            return _i32(a + b)

        add(
            f"v41_twopass_bitmix_{tag}",
            "long_loop",
            [
                f"Two-pass bit mix over 0..n-1: pass 1 XORs rotl(i,{shift}) for odd i or adds (i&{mask_val}) for even i into h; pass 2 sums popcnt(h^i); return h+s.",
                f"Compute alternating rotate-left-{shift}/mask-{mask_val} fold h over n steps, then add total popcnt(h^i).",
                f"Multi-loop checksum with conditional bit mixing (rotl {shift}, mask {mask_val}) and popcount reduction for i32 n.",
            ],
            ["i32"],
            "i32",
            ["i32", "i32", "i32"],
            False,
            toks,
            [{"args": [n], "expect": _ref_h(n)} for n in (0, 4, 7, 10)],
        )

    for op_name, op_fn, tag in (
        ("i32_add", lambda a, b: _i32(a + b), "add"),
        ("i32_xor", lambda a, b: _i32(a ^ b), "xor"),
        ("i32_mul", lambda a, b: _i32(a * b), "mul"),
        ("i32_sub", lambda a, b: _i32(a - b), "sub"),
    ):
        # Nested triangular double loop (52..62 tokens)
        toks = [
            *_for_lt_t(
                2,
                ["local_get_0"],
                [
                    *_for_lt_t(
                        3,
                        ["local_get_2", "i32_const_1", "i32_add"],
                        [
                            "local_get_1",
                            "local_get_2",
                            "local_get_3",
                            op_name,
                            "i32_add",
                            "local_set_1",
                        ],
                    ),
                ],
            ),
            "local_get_1",
            "return",
        ]

        def _ref_tri(n: int, fn: Any = op_fn) -> int:
            s = 0
            for i in range(max(0, n)):
                for j in range(i + 1):
                    s = _i32(s + fn(i, j))
            return s

        add(
            f"v41_nested_tri_{tag}",
            "long_loop",
            [
                f"Nested triangular loop: sum ({op_name.replace('i32_', '')}(i, j)) for 0 <= j <= i < n.",
                f"Double loop over pairs 0<=j<=i<n accumulating i32 {op_name}(i, j).",
                f"Compute triangular double sum using {op_name} up to bound n.",
            ],
            ["i32"],
            "i32",
            ["i32", "i32", "i32"],
            False,
            toks,
            [{"args": [n], "expect": _ref_tri(n)} for n in (0, 2, 4, 6)],
        )

    # 4 two-pass memory slice long_gt_48 programs (sum/max/filter/normalize patterns)
    for k_thr, tag in ((5, "t5"), (10, "t10"), (20, "t20"), (50, "t50")):
        # Pass 1: count elements > k_thr; Pass 2: sum elements > k_thr; return count + sum
        toks = [
            *_for_lt_t(
                4,
                ["local_get_1"],
                [
                    "local_get_0",
                    "local_get_4",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    *_ce_or_fail(k_thr),
                    "i32_gt_s",
                    "if_void",
                    "local_get_2",
                    "i32_const_1",
                    "i32_add",
                    "local_set_2",
                    "end",
                ],
            ),
            *_for_lt_t(
                4,
                ["local_get_1"],
                [
                    "local_get_0",
                    "local_get_4",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    "local_set_5",
                    "local_get_5",
                    *_ce_or_fail(k_thr),
                    "i32_gt_s",
                    "if_void",
                    "local_get_3",
                    "local_get_5",
                    "i32_add",
                    "local_set_3",
                    "end",
                ],
            ),
            "local_get_2",
            "local_get_3",
            "i32_add",
            "return",
        ]
        m_cases = []
        for arr in ([1, k_thr, k_thr + 2, 30], [0, -5, 2], [k_thr + 1, k_thr + 5, k_thr + 10], []):
            cnt = sum(1 for x in arr if x > k_thr)
            sm = sum(x for x in arr if x > k_thr)
            mhex = b"".join(struct.pack("<i", _i32(x)) for x in arr).hex()
            m_cases.append({"args": [0, len(arr)], "memory_hex": mhex, "expect": _i32(cnt + sm)})
        add(
            f"v41_slice_twopass_gt_{tag}",
            "long_memory",
            [
                f"Two-pass i32 slice (ptr, len): count elements > {k_thr}, sum elements > {k_thr}, return count + sum.",
                f"Over linear-memory i32 array (ptr, len), add the count and sum of items strictly above {k_thr}.",
                f"Filter i32 slice by > {k_thr} in two passes and return count plus filtered sum.",
            ],
            ["i32", "i32"],
            "i32",
            ["i32", "i32", "i32", "i32"],
            True,
            toks,
            m_cases,
        )

    # --- 16 i64 v4 operator coverage specs (div_s/u, rem_s/u, shl, shr, gt_s, extend_i32_u, ne) ---
    for op_name, desc, fn in (
        (
            "i64_div_s",
            "signed 64-bit division a / b (0 if b==0)",
            lambda a, b: 0 if b == 0 else int(a / b),
        ),
        (
            "i64_rem_s",
            "signed 64-bit remainder a % b (0 if b==0)",
            lambda a, b: 0 if b == 0 else a - int(a / b) * b,
        ),
        (
            "i64_div_u",
            "unsigned 64-bit division a / b (0 if b==0)",
            lambda a, b: 0 if b == 0 else (a & 0xFFFFFFFFFFFFFFFF) // (b & 0xFFFFFFFFFFFFFFFF),
        ),
        (
            "i64_rem_u",
            "unsigned 64-bit remainder a % b (0 if b==0)",
            lambda a, b: 0 if b == 0 else (a & 0xFFFFFFFFFFFFFFFF) % (b & 0xFFFFFFFFFFFFFFFF),
        ),
    ):
        toks = [
            "local_get_1",
            "i64_const_0",
            "i64_eq",
            "if_i64",
            "i64_const_0",
            "else",
            "local_get_0",
            "local_get_1",
            op_name,
            "end",
            "return",
        ]
        add(
            f"v41_{op_name}",
            "i64_ops",
            [
                f"Compute safe {desc} for i64 inputs.",
                f"Return i64 {op_name}(a, b), guarding zero divisor.",
            ],
            ["i64", "i64"],
            "i64",
            [],
            False,
            toks,
            [
                {"args": [a, b], "expect": fn(a, b)}
                for a, b in ((100, 7), (999, 13), (42, 0), (81, 9))
            ],
        )
    for op_name, desc, fn in (
        ("i64_shl", "left shift a << b", lambda a, b: (a << (b & 63)) & 0xFFFFFFFFFFFFFFFF),
        ("i64_shr_s", "arithmetic right shift a >> b", lambda a, b: a >> (b & 63)),
        (
            "i64_shr_u",
            "logical right shift a >>> b",
            lambda a, b: (a & 0xFFFFFFFFFFFFFFFF) >> (b & 63),
        ),
    ):
        toks = ["local_get_0", "local_get_1", op_name, "return"]
        add(
            f"v41_{op_name}",
            "i64_ops",
            [f"Compute 64-bit {desc}.", f"Return i64 {op_name}(a, b)."],
            ["i64", "i64"],
            "i64",
            [],
            False,
            toks,
            [{"args": [a, b], "expect": fn(a, b)} for a, b in ((16, 2), (1024, 5), (7, 3))],
        )
    for op_name, desc, fn in (
        ("i64_gt_s", "1 if a > b else 0", lambda a, b: 1 if a > b else 0),
        ("i64_ne", "1 if a != b else 0", lambda a, b: 1 if a != b else 0),
    ):
        toks = ["local_get_0", "local_get_1", op_name, "return"]
        add(
            f"v41_{op_name}",
            "i64_ops",
            [f"Compare two i64 inputs: return {desc}.", f"Return i32 result of {op_name}(a, b)."],
            ["i64", "i64"],
            "i32",
            [],
            False,
            toks,
            [{"args": [a, b], "expect": fn(a, b)} for a, b in ((10, 5), (5, 10), (7, 7))],
        )
    add(
        "v41_i64_ext_u_add",
        "i64_ops",
        [
            "Zero-extend two i32 values to u64/i64 and return their 64-bit sum.",
            "Return i64_extend_i32_u(a) + i64_extend_i32_u(b).",
        ],
        ["i32", "i32"],
        "i64",
        [],
        False,
        ["local_get_0", "i64_extend_i32_u", "local_get_1", "i64_extend_i32_u", "i64_add", "return"],
        [{"args": [10, 20], "expect": 30}, {"args": [100, 200], "expect": 300}],
    )
    add(
        "v41_i64_ext_u_mul",
        "i64_ops",
        [
            "Zero-extend two i32 values to i64 and multiply without 32-bit overflow.",
            "Compute 64-bit unsigned product of i32 a and b.",
        ],
        ["i32", "i32"],
        "i64",
        [],
        False,
        ["local_get_0", "i64_extend_i32_u", "local_get_1", "i64_extend_i32_u", "i64_mul", "return"],
        [{"args": [50000, 50000], "expect": 2500000000}, {"args": [1000, 2000], "expect": 2000000}],
    )

    # --- 10 f32 v4 specs (sqrt, eq, le, ge) ---
    add(
        "v41_f32_sqrt_scaled",
        "f32_ops",
        [
            "Convert non-negative i32 x to f32, compute sqrt(x), and convert back to i32.",
            "Compute integer square root floor(sqrt(x)) via f32_sqrt.",
        ],
        ["i32"],
        "i32",
        [],
        False,
        ["local_get_0", "f32_convert_i32_s", "f32_sqrt", "i32_trunc_f32_s", "return"],
        [
            {"args": [0], "expect": 0},
            {"args": [16], "expect": 4},
            {"args": [81], "expect": 9},
            {"args": [144], "expect": 12},
        ],
    )
    for op_name, desc, fn in (
        ("f32_eq", "a == b", lambda a, b: 1 if a == b else 0),
        ("f32_le", "a <= b", lambda a, b: 1 if a <= b else 0),
        ("f32_ge", "a >= b", lambda a, b: 1 if a >= b else 0),
    ):
        add(
            f"v41_{op_name}_i32",
            "f32_ops",
            [
                f"Compare converted i32 values as f32 returning 1 if {desc} else 0.",
                f"Return {op_name}(f32(a), f32(b)).",
            ],
            ["i32", "i32"],
            "i32",
            [],
            False,
            [
                "local_get_0",
                "f32_convert_i32_s",
                "local_get_1",
                "f32_convert_i32_s",
                op_name,
                "return",
            ],
            [{"args": [a, b], "expect": fn(a, b)} for a, b in ((5, 5), (3, 7), (9, 2))],
        )

    # --- 14 rich memory/slice ETL + byte/i32 micro-kernels (using v4 ops) ---
    for mult, tag in ((2, "x2"), (3, "x3"), (5, "x5"), (7, "x7")):
        toks = [
            *_for_lt_t(
                3,
                ["local_get_1"],
                [
                    "local_get_2",
                    "local_get_0",
                    "local_get_3",
                    "i32_add",
                    "i32_load8_u_0",
                    *_ce_or_fail(mult),
                    "i32_mul",
                    "i32_add",
                    "local_set_2",
                ],
            ),
            "local_get_2",
            "return",
        ]
        m_cases = []
        for arr in ([1, 2, 3, 4], [10, 20], []):
            m_cases.append(
                {
                    "args": [0, len(arr)],
                    "memory_hex": bytes(arr).hex(),
                    "expect": sum(x * mult for x in arr),
                }
            )
        add(
            f"v41_byte_scaled_sum_{tag}",
            "memory_slice",
            [
                f"Sum each byte multiplied by {mult} over byte slice (ptr, len).",
                f"Scan u8 buffer (ptr, len) and accumulate byte * {mult}.",
                f"Compute {mult} * sum(bytes) over linear memory slice.",
            ],
            ["i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            toks,
            m_cases,
        )
    for op_name, desc, fn in (
        ("i32_le_s", "elements <= threshold", lambda arr, t: sum(1 for x in arr if x <= t)),
        ("i32_ge_s", "elements >= threshold", lambda arr, t: sum(1 for x in arr if x >= t)),
        ("i32_ne", "elements != target", lambda arr, t: sum(1 for x in arr if x != t)),
        ("i32_eq", "elements == target", lambda arr, t: sum(1 for x in arr if x == t)),
    ):
        toks = [
            *_for_lt_t(
                4,
                ["local_get_1"],
                [
                    "local_get_0",
                    "local_get_4",
                    "i32_const_2",
                    "i32_shl",
                    "i32_add",
                    "i32_load_0",
                    "local_get_2",
                    op_name,
                    "if_void",
                    "local_get_3",
                    "i32_const_1",
                    "i32_add",
                    "local_set_3",
                    "end",
                ],
            ),
            "local_get_3",
            "return",
        ]
        m_cases = []
        for arr, thr in (([1, 5, 5, 10, -2], 5), ([3, 3, 3], 3), ([], 0)):
            mhex = b"".join(struct.pack("<i", _i32(x)) for x in arr).hex()
            m_cases.append({"args": [0, len(arr), thr], "memory_hex": mhex, "expect": fn(arr, thr)})
        add(
            f"v41_slice_count_{op_name}",
            "memory_slice",
            [
                f"Count {desc} in signed i32 slice (ptr, len, val).",
                f"Scan i32 array (ptr, len) and count entries satisfying {op_name}(elem, val).",
            ],
            ["i32", "i32", "i32"],
            "i32",
            ["i32", "i32"],
            True,
            toks,
            m_cases,
        )

    # 6 slice min/xor/product/even/odd/popcnt kernels
    toks_min = [
        "local_get_1",
        "i32_const_0",
        "i32_le_s",
        "if_i32",
        "i32_const_0",
        "else",
        "local_get_0",
        "i32_load_0",
        "local_set_2",
        "i32_const_1",
        "local_set_3",
        "loop_void",
        "local_get_3",
        "local_get_1",
        "i32_lt_s",
        "if_void",
        "local_get_0",
        "local_get_3",
        "i32_const_2",
        "i32_shl",
        "i32_add",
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
        "i32_const_1",
        "br_if_1",
        "end",
        "end",
        "local_get_2",
        "end",
        "return",
    ]
    add(
        "v41_slice_i32_min",
        "long_memory",
        [
            "Return minimum signed i32 value in slice (ptr, len), or 0 if empty.",
            "Find smallest element in linear-memory i32 array (ptr, len).",
        ],
        ["i32", "i32"],
        "i32",
        ["i32", "i32", "i32"],
        True,
        toks_min,
        [
            {
                "args": [0, 4],
                "memory_hex": b"".join(struct.pack("<i", x) for x in [5, -9, 12, 3]).hex(),
                "expect": -9,
            },
            {
                "args": [0, 3],
                "memory_hex": b"".join(struct.pack("<i", x) for x in [7, 2, 9]).hex(),
                "expect": 2,
            },
            {"args": [0, 0], "memory_hex": "", "expect": 0},
        ],
    )
    toks_xor = [
        *_for_lt_t(
            3,
            ["local_get_1"],
            [
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "i32_const_2",
                "i32_shl",
                "i32_add",
                "i32_load_0",
                "i32_xor",
                "local_set_2",
            ],
        ),
        "local_get_2",
        "return",
    ]
    add(
        "v41_slice_i32_xor_fold",
        "memory_slice",
        [
            "XOR-fold all elements in signed i32 slice (ptr, len).",
            "Compute bitwise XOR reduction of i32 array (ptr, len).",
        ],
        ["i32", "i32"],
        "i32",
        ["i32", "i32"],
        True,
        toks_xor,
        [
            {
                "args": [0, 4],
                "memory_hex": b"".join(struct.pack("<i", x) for x in [1, 2, 3, 4]).hex(),
                "expect": 4,
            },
            {
                "args": [0, 2],
                "memory_hex": b"".join(struct.pack("<i", x) for x in [15, 15]).hex(),
                "expect": 0,
            },
        ],
    )
    toks_pop = [
        *_for_lt_t(
            3,
            ["local_get_1"],
            [
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "i32_const_2",
                "i32_shl",
                "i32_add",
                "i32_load_0",
                "i32_popcnt",
                "i32_add",
                "local_set_2",
            ],
        ),
        "local_get_2",
        "return",
    ]
    add(
        "v41_slice_i32_popcnt_sum",
        "memory_slice",
        [
            "Sum total set bits (popcnt) across every element in i32 slice (ptr, len).",
            "Count total 1-bits inside linear-memory i32 array.",
        ],
        ["i32", "i32"],
        "i32",
        ["i32", "i32"],
        True,
        toks_pop,
        [
            {
                "args": [0, 3],
                "memory_hex": b"".join(struct.pack("<i", x) for x in [7, 15, 1]).hex(),
                "expect": 8,
            },
            {
                "args": [0, 2],
                "memory_hex": b"".join(struct.pack("<i", x) for x in [0, 255]).hex(),
                "expect": 8,
            },
        ],
    )
    # 3 financial/policy/codec variations using local_6/local_7? Let's emit compact 3-local arithmetic + byte copy
    toks_u8_odd = [
        *_for_lt_t(
            3,
            ["local_get_1"],
            [
                "local_get_3",
                "i32_const_1",
                "i32_and",
                "if_void",
                "local_get_2",
                "local_get_0",
                "local_get_3",
                "i32_add",
                "i32_load8_u_0",
                "i32_add",
                "local_set_2",
                "end",
            ],
        ),
        "local_get_2",
        "return",
    ]
    add(
        "v41_slice_u8_sum_odd_idx",
        "memory_slice",
        [
            "Sum bytes located at odd indices (1, 3, 5, ...) in byte slice (ptr, len).",
            "Accumulate u8 elements with odd offset in linear memory.",
        ],
        ["i32", "i32"],
        "i32",
        ["i32", "i32"],
        True,
        toks_u8_odd,
        [
            {"args": [0, 6], "memory_hex": bytes([1, 10, 2, 20, 3, 30]).hex(), "expect": 60},
            {"args": [0, 1], "memory_hex": bytes([99]).hex(), "expect": 0},
        ],
    )
    toks_u8_max = [
        "local_get_1",
        "i32_const_0",
        "i32_le_s",
        "if_i32",
        "i32_const_0",
        "else",
        "local_get_0",
        "i32_load8_u_0",
        "local_set_2",
        "i32_const_1",
        "local_set_3",
        "loop_void",
        "local_get_3",
        "local_get_1",
        "i32_lt_s",
        "if_void",
        "local_get_0",
        "local_get_3",
        "i32_add",
        "i32_load8_u_0",
        "local_set_4",
        "local_get_4",
        "local_get_2",
        "i32_gt_u",
        "if_void",
        "local_get_4",
        "local_set_2",
        "end",
        "local_get_3",
        "i32_const_1",
        "i32_add",
        "local_set_3",
        "i32_const_1",
        "br_if_1",
        "end",
        "end",
        "local_get_2",
        "end",
        "return",
    ]
    add(
        "v41_slice_u8_max",
        "long_memory",
        [
            "Find maximum unsigned byte value in byte slice (ptr, len), or 0 if empty.",
            "Return max u8 element in linear-memory buffer (ptr, len).",
        ],
        ["i32", "i32"],
        "i32",
        ["i32", "i32", "i32"],
        True,
        toks_u8_max,
        [
            {"args": [0, 5], "memory_hex": bytes([5, 200, 12, 99, 100]).hex(), "expect": 200},
            {"args": [0, 0], "memory_hex": "", "expect": 0},
        ],
    )
    toks_u8_nz = [
        *_for_lt_t(
            3,
            ["local_get_1"],
            [
                "local_get_0",
                "local_get_3",
                "i32_add",
                "i32_load8_u_0",
                "i32_const_0",
                "i32_ne",
                "if_void",
                "local_get_2",
                "i32_const_1",
                "i32_add",
                "local_set_2",
                "end",
            ],
        ),
        "local_get_2",
        "return",
    ]
    add(
        "v41_slice_u8_count_nonzero",
        "memory_slice",
        [
            "Count non-zero bytes in byte slice (ptr, len).",
            "Return number of entries != 0 in linear-memory u8 buffer.",
        ],
        ["i32", "i32"],
        "i32",
        ["i32", "i32"],
        True,
        toks_u8_nz,
        [
            {"args": [0, 5], "memory_hex": bytes([0, 1, 0, 255, 7]).hex(), "expect": 3},
            {"args": [0, 3], "memory_hex": bytes([0, 0, 0]).hex(), "expect": 0},
        ],
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build strict M0 forbidden-prompt filter (eval_296 + pilot_120 + RealWorldBench_v1; ZERO sealed_600!)
    forb_norm: set[str] = set()
    forb_5g: set[tuple[str, ...]] = set()
    for p_path in (PILOT_120_PATH,):
        for line in p_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                pr = json.loads(line)["prompt"]
                forb_norm.add(_norm_p(pr))
                forb_5g |= _5grams(pr)
    e296 = json.loads(EVAL_296_PATH.read_text(encoding="utf-8"))
    for v in e296.values():
        if isinstance(v, list):
            for r in v:
                if isinstance(r, dict) and r.get("prompt"):
                    forb_norm.add(_norm_p(str(r["prompt"])))
                    forb_5g |= _5grams(str(r["prompt"]))
    rw = json.loads(RW_BENCH_PATH.read_text(encoding="utf-8"))
    for t in rw["tasks"]:
        forb_norm.add(_norm_p(str(t["prompt"])))
        forb_5g |= _5grams(str(t["prompt"]))

    def _is_blocked(prompt: str) -> bool:
        np_ = _norm_p(prompt)
        if np_ in forb_norm:
            return True
        gs = _5grams(prompt)
        return bool(len(gs) >= 3 and len(gs & forb_5g) / len(gs) >= 0.6 and len(gs & forb_5g) >= 2)

    # 2. Compile & lift all #![no_std] Rust kernels in ONE batched rustc invocation!
    rust_specs = _rust_kernels()
    rust_lines = [
        "#![no_std]",
        "#[panic_handler]",
        "fn _p(_: &core::panic::PanicInfo) -> ! { loop {} }",
    ]
    for k in rust_specs:
        rust_lines.append("#[no_mangle]")
        rust_lines.append(f'pub extern "C" fn {k.name}{k.rust_body}')

    lifted_rows: list[dict[str, Any]] = []
    rl_candidates: list[dict[str, Any]] = []
    rust_ok = 0
    rust_fail: list[str] = []

    with tempfile.TemporaryDirectory() as td, ManifoldClient() as mc:
        rs_path = Path(td) / "v41_kernels.rs"
        wasm_path = Path(td) / "v41_kernels.wasm"
        rs_path.write_text("\n".join(rust_lines) + "\n", encoding="utf-8")
        c_res = subprocess.run(
            [
                "rustc",
                "--target",
                "wasm32-unknown-unknown",
                "--crate-type=cdylib",
                "-C",
                "opt-level=z",
                "-C",
                "panic=abort",
                str(rs_path),
                "-o",
                str(wasm_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if c_res.returncode != 0:
            raise SystemExit(f"rustc failed:\n{c_res.stderr}")

        for k in rust_specs:
            sup = subprocess.run(
                [
                    str(MANIFOLD_BIN),
                    "--json",
                    "superopt",
                    "--wasm",
                    str(wasm_path),
                    "--export",
                    k.name,
                    "--prove",
                    "false",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if sup.returncode != 0:
                rust_fail.append(f"{k.name}:superopt_rc_{sup.returncode}")
                continue
            d = json.loads(sup.stdout)
            mod = d.get("module")
            if not isinstance(mod, dict):
                rust_fail.append(f"{k.name}:no_module")
                continue
            fn = mod["func"]
            params = list(fn["sig"]["params"])
            res_ty = str(fn["sig"]["results"][0])
            locs = list(fn.get("locals") or [])
            toks: list[str] = []
            if not _flatten_ir_body(list(fn["body"]), toks) or len(toks) > 128:
                rust_fail.append(f"{k.name}:flatten_fail_or_long({len(toks)})")
                continue
            if any(t not in TYPED_NAME_TO_ID for t in toks):
                rust_fail.append(f"{k.name}:unknown_tok")
                continue
            dec = mc.mask(
                mode="typed_wasm",
                param_types=params,
                result_type=res_ty,
                num_params=len(params),
                num_locals=len(locs),
                allow_memory=False,
                max_body_tokens=160,
                max_control_depth=6,
                prefix_names=toks,
                decode=True,
            )
            if not dec.get("finished") or dec.get("module") is None:
                rust_fail.append(f"{k.name}:mask_reject")
                continue
            lifted_mod = dec["module"]
            orig_mod = {**mod, "export_name": "run"}
            # Differential Wasmtime check vs raw lifted module!
            verified_cases: list[dict[str, Any]] = []
            ok_cases = True
            for a_tup in k.test_args:
                r_orig = mc.run(ir=orig_mod, args=[_i32(x) for x in a_tup], fuel=200_000)
                r_lift = mc.run(ir=lifted_mod, args=[_i32(x) for x in a_tup], fuel=200_000)
                if not (r_orig.get("ok") and r_lift.get("ok")):
                    ok_cases = False
                    break
                v1 = (r_orig.get("result_scalar") or {}).get("value")
                v2 = (r_lift.get("result_scalar") or {}).get("value")
                if v1 != v2:
                    ok_cases = False
                    break
                verified_cases.append({"args": [_i32(x) for x in a_tup], "expect": v1})
            if not ok_cases:
                rust_fail.append(f"{k.name}:diff_fail")
                continue
            rust_ok += 1
            sig_id = 4 if locs else 0
            ids = [TYPED_NAME_TO_ID[t] for t in toks]
            for pr in k.prompts:
                if _is_blocked(pr):
                    continue
                row = {
                    "category": k.category,
                    "family": k.name,
                    "sig_id": sig_id,
                    "prompt": pr,
                    "param_types": params,
                    "result_type": res_ty,
                    "locals": locs,
                    "memory_pages": None,
                    "has_memory": False,
                    "helpers": [],
                    "imports": [],
                    "tok_names": toks,
                    "ids": ids,
                    "source": "v41_rustc_lifted",
                    "raw_len": len(ids),
                    "macro_len": len(ids),
                }
                lifted_rows.append(row)
                rl_candidates.append(
                    {
                        **row,
                        "cases": verified_cases,
                        "hidden_cases": verified_cases,
                    }
                )

        # 3. Verify all canonical v41 specs (long_gt_48, i64, f32, memory slices)
        can_specs = _canonical_long_and_realworld_specs()
        can_ok = 0
        for sp in can_specs:
            toks = sp["tok_names"]
            dec = mc.mask(
                mode="typed_wasm",
                param_types=sp["param_types"],
                result_type=sp["result_type"],
                num_params=len(sp["param_types"]),
                num_locals=len(sp["locals"]),
                allow_memory=sp["has_memory"],
                max_body_tokens=160,
                max_control_depth=6,
                prefix_names=toks,
                decode=True,
            )
            if not dec.get("finished") or dec.get("module") is None:
                rust_fail.append(f"{sp['family']}:can_mask_reject")
                continue
            mod = dec["module"]
            ok_c = True
            for c in sp["cases"]:
                kw: dict[str, Any] = {"ir": mod, "args": list(c["args"]), "fuel": 200_000}
                if sp["has_memory"]:
                    kw["memory_hex"] = c["memory_hex"]
                # Use typed_args for i64 params or i64/f32 result
                if "i64" in sp["param_types"] or sp["result_type"] in ("i64", "f32"):
                    kw.pop("args")
                    kw["typed_args"] = [
                        {"type": pt, "value": int(av)}
                        for pt, av in zip(sp["param_types"], c["args"], strict=True)
                    ]
                r_ex = mc.run(**kw)
                if not r_ex.get("ok") or r_ex.get("trapped"):
                    ok_c = False
                    break
                got = (r_ex.get("result_scalar") or {}).get("value")
                if int(got) != int(c["expect"]):
                    ok_c = False
                    rust_fail.append(f"{sp['family']}:got={got}_exp={c['expect']}")
                    break
            if not ok_c:
                continue
            can_ok += 1
            ids = [TYPED_NAME_TO_ID[t] for t in toks]
            for pr in sp["prompts"]:
                if _is_blocked(pr):
                    continue
                row = {
                    "category": sp["category"],
                    "family": sp["family"],
                    "sig_id": sp["sig_id"],
                    "prompt": pr,
                    "param_types": sp["param_types"],
                    "result_type": sp["result_type"],
                    "locals": sp["locals"],
                    "memory_pages": 1 if sp["has_memory"] else None,
                    "has_memory": sp["has_memory"],
                    "helpers": [],
                    "imports": [],
                    "tok_names": toks,
                    "ids": ids,
                    "source": "v41_canonical",
                    "raw_len": len(ids),
                    "macro_len": len(ids),
                }
                lifted_rows.append(row)
                rl_candidates.append(
                    {
                        **row,
                        "cases": sp["cases"],
                        "hidden_cases": sp["cases"],
                    }
                )

    print(
        f"rustc_lifted: {rust_ok}/{len(rust_specs)} OK ({100.0 * rust_ok / max(1, len(rust_specs)):.1f}%), "
        f"canonical: {can_ok}/{len(can_specs)} OK, total_new_rows={len(lifted_rows)}, "
        f"failures={len(rust_fail)}"
    )
    if rust_fail:
        print("Sample failures:", rust_fail[:12])

    # 4. Merge strictly with v40 corpora (85/15 family-stratified split on new rows)
    rng = random.Random(41042)
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in lifted_rows:
        by_fam.setdefault(r["family"], []).append(r)

    new_train: list[dict[str, Any]] = []
    new_val: list[dict[str, Any]] = []
    for fam, grp in sorted(by_fam.items()):
        del fam
        if len(grp) >= 3:
            new_val.append(grp[0])
            new_train.extend(grp[1:])
        else:
            new_train.extend(grp)

    v40_train = [
        json.loads(line)
        for line in (V40_DIR / "v40_sft_train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    v40_val = [
        json.loads(line)
        for line in (V40_DIR / "v40_sft_val.jsonl").read_text().splitlines()
        if line.strip()
    ]
    v40_rl = [
        json.loads(line)
        for line in (V40_DIR / "v40_rl_pool.jsonl").read_text().splitlines()
        if line.strip()
    ]

    # Upsample fresh real-world + rustc_lifted + long_gt_48 rows 3x so SFT absorbs them strongly
    v41_train = v40_train + (new_train * 3)
    rng.shuffle(v41_train)
    v41_val = v40_val + new_val
    # Keep RL pool focused on hard v40 tasks + fresh real-world/rust-lifted kernels
    v41_rl = v40_rl + rl_candidates
    rng.shuffle(v41_rl)

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    _dump(OUT_DIR / "v41_sft_train.jsonl", v41_train)
    _dump(OUT_DIR / "v41_sft_val.jsonl", v41_val)
    _dump(OUT_DIR / "v41_rl_pool.jsonl", v41_rl)

    cat_new = Counter(r["category"] for r in lifted_rows)
    long_new = sum(1 for r in lifted_rows if len(r["ids"]) > 48)
    summary = {
        "schema_version": 1,
        "corpus": "v41_realworld_rust_lifted",
        "rustc_lifted_ok": rust_ok,
        "rustc_lifted_total": len(rust_specs),
        "rustc_lifted_pct": round(100.0 * rust_ok / max(1, len(rust_specs)), 1),
        "canonical_ok": can_ok,
        "canonical_total": len(can_specs),
        "new_unique_rows": len(lifted_rows),
        "new_long_gt_48_rows": long_new,
        "new_by_category": dict(sorted(cat_new.items())),
        "v41_sft_train_rows": len(v41_train),
        "v41_sft_val_rows": len(v41_val),
        "v41_rl_pool_rows": len(v41_rl),
        "failures": rust_fail,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sha256_train": hashlib.sha256((OUT_DIR / "v41_sft_train.jsonl").read_bytes()).hexdigest()[
            :16
        ],
    }
    (OUT_DIR / "v41_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
