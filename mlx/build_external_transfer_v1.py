#!/usr/bin/env python3
"""Build the sealed 40-task `ExternalTransfer_40` out-of-distribution benchmark suite.

Constructed and sealed *before* generating `v16` training data so every prompt, token tuple,
and `(sig_id, behavior_digest)` is guaranteed 0-overlap with all SFT and RL corpora.

Categories (8 tasks each = 40 tasks):
  1. `bit_hacks_math`: Hacker's Delight bit tricks, masks, branchless ops, modular math.
  2. `i64_f32_numeric`: 64-bit integer mixing/clamping and `f32` numeric/DSP kernels.
  3. `iterative_algorithms`: classic CS scalar loops (log2, popcount, digit sum, GCD, isqrt).
  4. `slice_algorithms`: linear-memory `u8`/`i32`/`i64` scans, searches, checksums, mutations.
  5. `compositional_and_multiphase`: helper/import DAGs, 2-arg folds, nested & 2-phase loops.
"""

from __future__ import annotations

import json
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from distill_rust_wasm_corpus import (  # noqa: E402
    _format_mask_helpers,
    _format_mask_imports,
    _load_all_eval_exclusions,
    _typed_sig_id,
)
from train_typed_v2 import _canonical_behavior_digest  # noqa: E402
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402

OUT_PATH = ROOT / "benchmarks" / "external_transfer_v1" / "suite.json"


def _helper(params: list[str], result: str, body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"sig": {"params": params, "results": [result]}, "locals": [], "body": body}


def _imp(module: str, name: str, params: list[str], result: str = "i32") -> dict[str, Any]:
    return {"module": module, "name": name, "sig": {"params": params, "results": [result]}}


def _h_body_scale_add(mul: int, add: int) -> list[dict[str, Any]]:
    return [
        {"op": "local_get", "index": 0},
        {"op": "i32_const", "value": mul},
        {"op": "i32_mul"},
        {"op": "i32_const", "value": add},
        {"op": "i32_add"},
        {"op": "return"},
    ]


def _h_body_mix2(c: int) -> list[dict[str, Any]]:
    return [
        {"op": "local_get", "index": 0},
        {"op": "local_get", "index": 1},
        {"op": "i32_const", "value": c},
        {"op": "i32_mul"},
        {"op": "i32_add"},
        {"op": "return"},
    ]


def _h_body_xor_shift(sh: int) -> list[dict[str, Any]]:
    return [
        {"op": "local_get", "index": 0},
        {"op": "local_get", "index": 0},
        {"op": "i32_const", "value": sh},
        {"op": "i32_shr_u"},
        {"op": "i32_xor"},
        {"op": "return"},
    ]


def _task_specs() -> list[dict[str, Any]]:
    # Each task either carries `rust_fn` (compiled independently with rustc wasm32)
    # OR `ir_func` + `helpers`/`imports` for Wasm-native compositional tasks.
    return [
        # --- 1. bit_hacks_math (8) ---
        {
            "id": "ext_bit_01_isolate_lsb",
            "family": "bit_hacks_math",
            "category": "i32_core",
            "prompt": "Isolate the lowest set bit of integer x using two's complement arithmetic.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: i32) -> i32 { x & (0i32.wrapping_sub(x)) }',
        },
        {
            "id": "ext_bit_02_clear_lsb",
            "family": "bit_hacks_math",
            "category": "i32_core",
            "prompt": "Clear the rightmost 1-bit in integer x and return the result.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: i32) -> i32 { x & x.wrapping_sub(1) }',
        },
        {
            "id": "ext_bit_03_is_pow2",
            "family": "bit_hacks_math",
            "category": "i32_core",
            "prompt": "Return 1 if signed integer x is a positive power of two, otherwise return 0.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: i32) -> i32 { if x > 0 && (x & x.wrapping_sub(1)) == 0 { 1 } else { 0 } }',
        },
        {
            "id": "ext_bit_04_safe_midpoint_u",
            "family": "bit_hacks_math",
            "category": "i32_core",
            "prompt": "Compute floor((a + b) / 2) for unsigned integers without overflow using (a & b) + ((a ^ b) >> 1).",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(a: i32, b: i32) -> i32 { (a & b).wrapping_add(((a ^ b) as u32 >> 1) as i32) }',
        },
        {
            "id": "ext_bit_05_swap_byte_nibbles",
            "family": "bit_hacks_math",
            "category": "i32_core",
            "prompt": "Swap the high and low 4-bit nibbles of the lowest byte of x (mask result to 0..255).",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: i32) -> i32 { let b = x & 255; ((b << 4) | ((b as u32 >> 4) as i32)) & 255 }',
        },
        {
            "id": "ext_bit_06_signum",
            "family": "bit_hacks_math",
            "category": "i32_core",
            "prompt": "Return the sign of signed integer x: 1 if positive, -1 if negative, 0 if zero.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: i32) -> i32 { if x > 0 { 1 } else if x < 0 { -1 } else { 0 } }',
        },
        {
            "id": "ext_bit_07_align_up_16",
            "family": "bit_hacks_math",
            "category": "i32_core",
            "prompt": "Round integer x upward to the nearest multiple of 16 using bit masking.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: i32) -> i32 { x.wrapping_add(15) & !15 }',
        },
        {
            "id": "ext_bit_08_parity_bit_even",
            "family": "bit_hacks_math",
            "category": "i32_core",
            "prompt": "Return 1 if (a ^ b) has an even remainder mod 3, else return 0.",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(a: i32, b: i32) -> i32 { if (((a ^ b) as u32) % 3) == 0 { 1 } else { 0 } }',
        },
        # --- 2. i64_f32_numeric (8) ---
        {
            "id": "ext_num_01_i64_xor_fold",
            "family": "i64_f32_numeric",
            "category": "i64_core",
            "prompt": "Return the 64-bit value (x ^ y) + (x & y) in wrapping i64 arithmetic.",
            "param_types": ["i64", "i64"],
            "result_type": "i64",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: i64, y: i64) -> i64 { (x ^ y).wrapping_add(x & y) }',
        },
        {
            "id": "ext_num_02_i64_diff_sq",
            "family": "i64_f32_numeric",
            "category": "i64_core",
            "prompt": "Compute (a - b) * (a + b) as a 64-bit wrapping integer.",
            "param_types": ["i64", "i64"],
            "result_type": "i64",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(a: i64, b: i64) -> i64 { a.wrapping_sub(b).wrapping_mul(a.wrapping_add(b)) }',
        },
        {
            "id": "ext_num_03_i64_clamp_nonneg",
            "family": "i64_f32_numeric",
            "category": "i64_core",
            "prompt": "Clamp signed 64-bit integer x to at least 0 (ReLU in i64).",
            "param_types": ["i64"],
            "result_type": "i64",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: i64) -> i64 { if x < 0 { 0 } else { x } }',
        },
        {
            "id": "ext_num_04_i64_min",
            "family": "i64_f32_numeric",
            "category": "i64_core",
            "prompt": "Return the smaller of two signed 64-bit integers a and b.",
            "param_types": ["i64", "i64"],
            "result_type": "i64",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(a: i64, b: i64) -> i64 { if a < b { a } else { b } }',
        },
        {
            "id": "ext_num_05_f32_lerp_half",
            "family": "i64_f32_numeric",
            "category": "f32_core",
            "prompt": "Compute the arithmetic midpoint of floats a and b as (a + b) * 0.5.",
            "param_types": ["f32", "f32"],
            "result_type": "f32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(a: f32, b: f32) -> f32 { (a + b) * 0.5 }',
        },
        {
            "id": "ext_num_06_f32_l1_dist",
            "family": "i64_f32_numeric",
            "category": "f32_core",
            "prompt": "Return the absolute distance |a - b| between two 32-bit floats.",
            "param_types": ["f32", "f32"],
            "result_type": "f32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(a: f32, b: f32) -> f32 { (a - b).abs() }',
        },
        {
            "id": "ext_num_07_f32_clamp_unit",
            "family": "i64_f32_numeric",
            "category": "f32_core",
            "prompt": "Saturate float x into the closed interval [0.0, 1.0].",
            "param_types": ["f32"],
            "result_type": "f32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: f32) -> f32 { if x < 0.0 { 0.0 } else if x > 1.0 { 1.0 } else { x } }',
        },
        {
            "id": "ext_num_08_f32_max_abs",
            "family": "i64_f32_numeric",
            "category": "f32_core",
            "prompt": "Return whichever of |a| and |b| is larger as an f32.",
            "param_types": ["f32", "f32"],
            "result_type": "f32",
            "locals": [],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(a: f32, b: f32) -> f32 { let aa = a.abs(); let bb = b.abs(); if aa > bb { aa } else { bb } }',
        },
        # --- 3. iterative_algorithms (8) ---
        {
            "id": "ext_iter_01_popcount",
            "family": "iterative_algorithms",
            "category": "loop_i32",
            "prompt": "Count the number of 1-bits (Hamming weight) in non-negative integer x.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: i32) -> i32 { let mut v = x; let mut c = 0; while v != 0 { v &= v.wrapping_sub(1); c += 1; } c }',
        },
        {
            "id": "ext_iter_02_bit_length",
            "family": "iterative_algorithms",
            "category": "loop_i32",
            "prompt": "Return the number of bits needed to represent unsigned integer x (0 for x == 0).",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: i32) -> i32 { let mut v = x as u32; let mut b = 0; while v != 0 { v >>= 1; b += 1; } b }',
        },
        {
            "id": "ext_iter_03_sum_1_to_n",
            "family": "iterative_algorithms",
            "category": "loop_i32",
            "prompt": "Accumulate the inclusive sum of integers 1 + 2 + ... + n (0 when n <= 0).",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(n: i32) -> i32 { let mut s = 0i32; let mut i = 1i32; while i <= n { s = s.wrapping_add(i); i += 1; } s }',
        },
        {
            "id": "ext_iter_04_sum_odd_1_to_n",
            "family": "iterative_algorithms",
            "category": "loop_i32",
            "prompt": "Sum only the odd integers i in the inclusive range 1..=n.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(n: i32) -> i32 { let mut s = 0i32; let mut i = 1i32; while i <= n { if (i & 1) == 1 { s = s.wrapping_add(i); } i += 1; } s }',
        },
        {
            "id": "ext_iter_05_count_div3_and_5",
            "family": "iterative_algorithms",
            "category": "loop_i32",
            "prompt": "Count integers i from 1 to n inclusive that are divisible by 3 or divisible by 5.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(n: i32) -> i32 { let mut c = 0i32; let mut i = 1i32; while i <= n { if (i as u32 % 3 == 0) || (i as u32 % 5 == 0) { c += 1; } i += 1; } c }',
        },
        {
            "id": "ext_iter_06_weighted_squares",
            "family": "iterative_algorithms",
            "category": "loop_i32",
            "prompt": "Compute sum over i = 0..n-1 of (i * i + i) in wrapping i32.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(n: i32) -> i32 { let mut s = 0i32; let mut i = 0i32; while i < n { s = s.wrapping_add(i.wrapping_mul(i).wrapping_add(i)); i += 1; } s }',
        },
        {
            "id": "ext_iter_07_sum_digits_u",
            "family": "iterative_algorithms",
            "category": "loop_i32",
            "prompt": "Sum the base-10 digits of unsigned integer x (loop taking x % 10 and x / 10).",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(x: i32) -> i32 { let mut v = x as u32; let mut s = 0i32; while v > 0 { s = s.wrapping_add((v % 10) as i32); v /= 10; } s }',
        },
        {
            "id": "ext_iter_08_pow_i32",
            "family": "iterative_algorithms",
            "category": "loop_i32",
            "prompt": "Compute base raised to non-negative exponent exp (base^exp) using repeated wrapping multiplication.",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(base: i32, exp: i32) -> i32 { let mut acc = 1i32; let mut i = 0i32; while i < exp { acc = acc.wrapping_mul(base); i += 1; } acc }',
        },
        # --- 4. slice_algorithms (8) ---
        {
            "id": "ext_slice_01_u8_max",
            "family": "slice_algorithms",
            "category": "memory_slice",
            "prompt": "Find the maximum unsigned byte in slice (ptr, len), returning 0 if len <= 0.",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": True,
            "elem_kind": "u8",
            "rust_fn": 'pub unsafe extern "C" fn solve(ptr: *const u8, len: i32) -> i32 { let mut mx = 0i32; let mut i = 0i32; while i < len { let b = *ptr.add(i as usize) as i32; if b > mx { mx = b; } i += 1; } mx }',
        },
        {
            "id": "ext_slice_02_u8_count_upper",
            "family": "slice_algorithms",
            "category": "memory_slice",
            "prompt": "Count bytes in slice (ptr, len) within inclusive ASCII uppercase range 65..=90.",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": True,
            "elem_kind": "u8",
            "rust_fn": 'pub unsafe extern "C" fn solve(ptr: *const u8, len: i32) -> i32 { let mut c = 0i32; let mut i = 0i32; while i < len { let b = *ptr.add(i as usize) as i32; if b >= 65 && b <= 90 { c += 1; } i += 1; } c }',
        },
        {
            "id": "ext_slice_03_u8_rolling_hash",
            "family": "slice_algorithms",
            "category": "memory_slice",
            "prompt": "Compute rolling hash over bytes (ptr, len): start h=0, for each byte update h = h * 31 + byte (wrapping i32).",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": True,
            "elem_kind": "u8",
            "rust_fn": 'pub unsafe extern "C" fn solve(ptr: *const u8, len: i32) -> i32 { let mut h = 0i32; let mut i = 0i32; while i < len { h = h.wrapping_mul(31).wrapping_add(*ptr.add(i as usize) as i32); i += 1; } h }',
        },
        {
            "id": "ext_slice_04_u8_xor_all",
            "family": "slice_algorithms",
            "category": "memory_slice",
            "prompt": "Return the bitwise XOR checksum of all bytes in memory slice (ptr, len).",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": True,
            "elem_kind": "u8",
            "rust_fn": 'pub unsafe extern "C" fn solve(ptr: *const u8, len: i32) -> i32 { let mut x = 0i32; let mut i = 0i32; while i < len { x ^= *ptr.add(i as usize) as i32; i += 1; } x }',
        },
        {
            "id": "ext_slice_05_i32_count_pos",
            "family": "slice_algorithms",
            "category": "memory_slice",
            "prompt": "Count how many 32-bit signed integers in slice (ptr, len) are strictly positive (> 0).",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": True,
            "elem_kind": "i32",
            "rust_fn": 'pub unsafe extern "C" fn solve(ptr: *const i32, len: i32) -> i32 { let mut c = 0i32; let mut i = 0i32; while i < len { if *ptr.add(i as usize) > 0 { c += 1; } i += 1; } c }',
        },
        {
            "id": "ext_slice_06_i32_sum_abs",
            "family": "slice_algorithms",
            "category": "memory_slice",
            "prompt": "Compute the sum of absolute values of all i32 elements in slice (ptr, len).",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": True,
            "elem_kind": "i32",
            "rust_fn": 'pub unsafe extern "C" fn solve(ptr: *const i32, len: i32) -> i32 { let mut s = 0i32; let mut i = 0i32; while i < len { let v = *ptr.add(i as usize); let a = if v < 0 { 0i32.wrapping_sub(v) } else { v }; s = s.wrapping_add(a); i += 1; } s }',
        },
        {
            "id": "ext_slice_07_i64_sum",
            "family": "slice_algorithms",
            "category": "memory_slice",
            "prompt": "Sum all signed 64-bit integers in memory slice (ptr, len) and return the i64 total.",
            "param_types": ["i32", "i32"],
            "result_type": "i64",
            "locals": ["i64", "i32"],
            "has_memory": True,
            "elem_kind": "i64",
            "rust_fn": 'pub unsafe extern "C" fn solve(ptr: *const i64, len: i32) -> i64 { let mut s = 0i64; let mut i = 0i32; while i < len { s = s.wrapping_add(*ptr.add(i as usize)); i += 1; } s }',
        },
        {
            "id": "ext_slice_08_u8_inplace_xor_mask",
            "family": "slice_algorithms",
            "category": "memory_slice",
            "prompt": "In-place XOR every byte in slice (ptr, len) with mask (3rd arg) and return len.",
            "param_types": ["i32", "i32", "i32"],
            "result_type": "i32",
            "locals": ["i32"],
            "has_memory": True,
            "elem_kind": "u8",
            "has_store": True,
            "rust_fn": 'pub unsafe extern "C" fn solve(ptr: *mut u8, len: i32, mask: i32) -> i32 { let mut i = 0i32; while i < len { let p = ptr.add(i as usize); *p ^= mask as u8; i += 1; } len }',
        },
        # --- 5. compositional_and_multiphase (8) ---
        {
            "id": "ext_comp_01_diamond_3h",
            "family": "compositional_and_multiphase",
            "category": "compositional",
            "prompt": "Apply helper 0 to x, helper 1 to x, and combine the two results using helper 2.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "helpers": [
                _helper(["i32"], "i32", _h_body_scale_add(3, 1)),
                _helper(["i32"], "i32", _h_body_xor_shift(2)),
                _helper(["i32", "i32"], "i32", _h_body_mix2(5)),
            ],
            "ir_func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "call_local", "index": 0},
                    {"op": "local_get", "index": 0},
                    {"op": "call_local", "index": 1},
                    {"op": "call_local", "index": 2},
                    {"op": "return"},
                ],
            },
        },
        {
            "id": "ext_comp_02_helper_fold_loop",
            "family": "compositional_and_multiphase",
            "category": "compositional",
            "prompt": "Start acc=0 and loop i from 0 to n-1 updating acc = h0(acc, i); return acc.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": False,
            "helpers": [_helper(["i32", "i32"], "i32", _h_body_mix2(3))],
            "ir_func": {
                "sig": {"params": ["i32"], "results": ["i32"]},
                "locals": ["i32", "i32"],
                "body": [
                    {"op": "i32_const", "value": 0},
                    {"op": "local_set", "index": 1},
                    {"op": "i32_const", "value": 0},
                    {"op": "local_set", "index": 2},
                    {
                        "op": "block",
                        "block_type": "empty",
                        "body": [
                            {
                                "op": "loop",
                                "block_type": "empty",
                                "body": [
                                    {"op": "local_get", "index": 2},
                                    {"op": "local_get", "index": 0},
                                    {"op": "i32_lt_s"},
                                    {"op": "i32_eqz"},
                                    {"op": "br_if", "depth": 1},
                                    {"op": "local_get", "index": 1},
                                    {"op": "local_get", "index": 2},
                                    {"op": "call_local", "index": 0},
                                    {"op": "local_set", "index": 1},
                                    {"op": "local_get", "index": 2},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 2},
                                    {"op": "br", "depth": 0},
                                ],
                            }
                        ],
                    },
                    {"op": "local_get", "index": 1},
                    {"op": "return"},
                ],
            },
        },
        {
            "id": "ext_comp_03_imp_plus_helper",
            "family": "compositional_and_multiphase",
            "category": "compositional",
            "prompt": "Compute helper 0 applied to (gcd(a, b) + 1).",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": [],
            "has_memory": False,
            "helpers": [_helper(["i32"], "i32", _h_body_scale_add(2, 3))],
            "imports": [_imp("std.math", "gcd", ["i32", "i32"], "i32")],
            "ir_func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": [],
                "body": [
                    {"op": "local_get", "index": 0},
                    {"op": "local_get", "index": 1},
                    {"op": "call_import", "index": 0},
                    {"op": "i32_const", "value": 1},
                    {"op": "i32_add"},
                    {"op": "call_local", "index": 0},
                    {"op": "return"},
                ],
            },
        },
        {
            "id": "ext_comp_04_helper_map_u8_sum",
            "family": "compositional_and_multiphase",
            "category": "compositional",
            "prompt": "Sum helper 0 applied to each unsigned byte in slice (ptr, len).",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": True,
            "elem_kind": "u8",
            "helpers": [_helper(["i32"], "i32", _h_body_scale_add(3, 2))],
            "ir_func": {
                "sig": {"params": ["i32", "i32"], "results": ["i32"]},
                "locals": ["i32", "i32"],
                "body": [
                    {"op": "i32_const", "value": 0},
                    {"op": "local_set", "index": 2},
                    {"op": "i32_const", "value": 0},
                    {"op": "local_set", "index": 3},
                    {
                        "op": "block",
                        "block_type": "empty",
                        "body": [
                            {
                                "op": "loop",
                                "block_type": "empty",
                                "body": [
                                    {"op": "local_get", "index": 3},
                                    {"op": "local_get", "index": 1},
                                    {"op": "i32_lt_s"},
                                    {"op": "i32_eqz"},
                                    {"op": "br_if", "depth": 1},
                                    {"op": "local_get", "index": 2},
                                    {"op": "local_get", "index": 0},
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_add"},
                                    {"op": "i32_load8_u", "offset": 0},
                                    {"op": "call_local", "index": 0},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 2},
                                    {"op": "local_get", "index": 3},
                                    {"op": "i32_const", "value": 1},
                                    {"op": "i32_add"},
                                    {"op": "local_set", "index": 3},
                                    {"op": "br", "depth": 0},
                                ],
                            }
                        ],
                    },
                    {"op": "local_get", "index": 2},
                    {"op": "return"},
                ],
            },
        },
        {
            "id": "ext_comp_05_two_phase_sum_then_xor",
            "family": "compositional_and_multiphase",
            "category": "loop_i32",
            "prompt": "Two-phase loop over n: first sum (i * 2 + 1) for i=0..n-1, then XOR with (j * 3) for j=0..=n.",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": ["i32", "i32", "i32"],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(n: i32) -> i32 { let mut acc = 0i32; let mut i = 0i32; while i < n { acc = acc.wrapping_add(i.wrapping_mul(2).wrapping_add(1)); i += 1; } let mut j = 0i32; while j <= n { acc ^= j.wrapping_mul(3); j += 1; } acc }',
        },
        {
            "id": "ext_comp_06_nested_rect_sum",
            "family": "compositional_and_multiphase",
            "category": "loop_i32",
            "prompt": "Compute the double sum over i = 0..a-1 and j = 0..b-1 of (i ^ j) in wrapping i32.",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32", "i32"],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(a: i32, b: i32) -> i32 { let mut s = 0i32; let mut i = 0i32; while i < a { let mut j = 0i32; while j < b { s = s.wrapping_add(i ^ j); j += 1; } i += 1; } s }',
        },
        {
            "id": "ext_comp_07_nested_tri_prod",
            "family": "compositional_and_multiphase",
            "category": "loop_i32",
            "prompt": "Compute triangular nested sum over i = 0..n-1 and j = 0..=i of (i * j + 1).",
            "param_types": ["i32"],
            "result_type": "i32",
            "locals": ["i32", "i32", "i32"],
            "has_memory": False,
            "rust_fn": 'pub extern "C" fn solve(n: i32) -> i32 { let mut s = 0i32; let mut i = 0i32; while i < n { let mut j = 0i32; while j <= i { s = s.wrapping_add(i.wrapping_mul(j).wrapping_add(1)); j += 1; } i += 1; } s }',
        },
        {
            "id": "ext_comp_08_two_pass_u8_count_above_mean",
            "family": "compositional_and_multiphase",
            "category": "memory_slice",
            "prompt": "Two-pass byte slice (ptr, len): first compute sum s of all bytes, then count bytes b where b * len > s.",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32", "i32"],
            "has_memory": True,
            "elem_kind": "u8",
            "rust_fn": 'pub unsafe extern "C" fn solve(ptr: *const u8, len: i32) -> i32 { let mut s = 0i32; let mut i = 0i32; while i < len { s = s.wrapping_add(*ptr.add(i as usize) as i32); i += 1; } let mut c = 0i32; let mut j = 0i32; while j < len { if (*ptr.add(j as usize) as i32).wrapping_mul(len) > s { c += 1; } j += 1; } c }',
        },
    ]


def _compile_rust_to_wasm(rust_fn: str, out_wasm: Path, tmpdir: Path) -> None:
    rs_file = tmpdir / "lib.rs"
    src = f"#![no_std]\n#[panic_handler]\nfn panic(_: &core::panic::PanicInfo) -> ! {{ loop {{}} }}\n#[no_mangle]\n{rust_fn}\n"
    rs_file.write_text(src, encoding="utf-8")
    proc = subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "--crate-type=cdylib",
            "--target=wasm32-unknown-unknown",
            "-C",
            "opt-level=2",
            "-o",
            str(out_wasm),
            str(rs_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{proc.stderr}\nSRC:\n{src}")


def _build_mem(elem_kind: str, seed: int) -> str:
    rng = random.Random(seed)
    if elem_kind == "i64":
        vals = [rng.choice([-25, -7, -1, 0, 2, 5, 11, 42, 1000, -999]) for _ in range(12)]
        return struct.pack("<12q", *vals).hex()
    if elem_kind == "i32":
        vals = [rng.choice([-15, -4, -1, 0, 1, 3, 7, 12, 25, -9, 18]) for _ in range(20)]
        return struct.pack("<20i", *vals).hex()
    # u8 with ASCII uppercase and diverse bytes
    pool = [0, 5, 32, 64, 65, 72, 90, 91, 97, 122, 128, 200, 255]
    return bytes(rng.choice(pool) for _ in range(32)).hex()


def _make_cases(spec: dict[str, Any], seed: int, n_cases: int = 8) -> list[dict[str, Any]]:
    ptypes = spec["param_types"]
    has_mem = bool(spec["has_memory"])
    ek = str(spec.get("elem_kind") or "u8")
    fam = spec["family"]
    rng = random.Random(seed)
    i32_vals = [0, 1, 2, 3, 4, 5, 7, 8, 12, 16, 25, 42, -1, -3, -8, 123, 255, 1024]
    i64_vals = [0, 1, -1, 2, -5, 7, 19, -42, 100003, -99991]
    f32_vals = [-3.5, -1.25, -0.25, 0.0, 0.25, 0.5, 1.5, 2.25, 4.0]
    cases: list[dict[str, Any]] = []
    for ci in range(n_cases):
        mem_hex: str | None = None
        targs: list[dict[str, Any]] = []
        if has_mem:
            mem_hex = _build_mem(ek, seed + ci * 131)
            sl = [0, 1, 2, 4, 5, 7, 8, 10][ci % 8]
            for pi, _pt in enumerate(ptypes):
                if pi == 0:
                    targs.append({"type": "i32", "value": 0})
                elif pi == 1:
                    targs.append({"type": "i32", "value": sl})
                else:
                    targs.append(
                        {"type": "i32", "value": [0x5A, 0x0F, 0xFF, 0x33, 1, 7, 13, 42][ci % 8]}
                    )
        else:
            for pi, pt in enumerate(ptypes):
                if pt == "i32":
                    if fam in ("iterative_algorithms", "compositional_and_multiphase"):
                        if spec["id"] in (
                            "ext_iter_01_popcount",
                            "ext_iter_02_bit_length",
                            "ext_iter_07_sum_digits_u",
                        ):
                            val = [0, 1, 5, 7, 15, 42, 255, 1023][ci % 8]
                        elif spec["id"] == "ext_iter_08_pow_i32":
                            val = (
                                ([2, 3, -2, 5, 1, 4, 3, 7][ci % 8])
                                if pi == 0
                                else ([0, 1, 2, 3, 4, 5, 2, 3][ci % 8])
                            )
                        else:
                            val = (
                                [0, 1, 2, 3, 4, 5, 6, 8][ci % 8]
                                if pi == 0
                                else [0, 1, 2, 3, 4, 5, 3, 2][ci % 8]
                            )
                    elif spec["id"] == "ext_bit_03_is_pow2":
                        val = [0, 1, 2, 3, 4, 8, 12, -4][ci % 8]
                    elif spec["id"] == "ext_bit_06_signum":
                        val = [0, 1, -1, 5, -9, 42, -100, 7][ci % 8]
                    elif spec["id"] == "ext_bit_07_align_up_16":
                        val = [0, 1, 15, 16, 17, 33, 64, 100][ci % 8]
                    else:
                        val = i32_vals[ci % len(i32_vals)] if pi == 0 else rng.choice(i32_vals)
                    targs.append({"type": "i32", "value": val})
                elif pt == "i64":
                    targs.append({"type": "i64", "value": i64_vals[(ci + pi * 3) % len(i64_vals)]})
                else:
                    targs.append({"type": "f32", "value": f32_vals[(ci + pi * 2) % len(f32_vals)]})
        entry: dict[str, Any] = {"args": targs}
        if mem_hex is not None:
            entry["memory_hex"] = mem_hex
        cases.append(entry)
    return cases


def main() -> None:
    forb_p, _forb_t, forb_d = _load_all_eval_exclusions()
    specs = _task_specs()
    assert len(specs) == 40, f"Expected 40 tasks, got {len(specs)}"
    tasks: list[dict[str, Any]] = []

    with (
        tempfile.TemporaryDirectory() as tmpd_str,
        ManifoldClient(binary=ROOT / "target" / "release" / "manifold") as mc,
        MaskOracle(
            binary=ROOT / "target" / "release" / "manifold",
            max_body_tokens=128,
            max_control_depth=6,
        ) as oracle,
    ):
        tmpdir = Path(tmpd_str)
        for idx, spec in enumerate(specs):
            prompt = str(spec["prompt"]).strip()
            assert prompt.lower() not in forb_p, f"Prompt collides with internal suite: {prompt}"
            ptypes = list(spec["param_types"])
            rtype = str(spec["result_type"])
            locs = list(spec.get("locals") or [])
            has_mem = bool(spec["has_memory"])
            helps = list(spec.get("helpers") or [])
            imps = list(spec.get("imports") or [])
            has_store = bool(spec.get("has_store"))
            sid = _typed_sig_id(ptypes, rtype, has_mem, bool(locs))

            # Verify MaskOracle accepts task signature cleanly
            assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
            mreq = {
                "mode": "typed_wasm",
                "param_types": ptypes,
                "result_type": rtype,
                "num_locals": len(locs),
                "locals": locs,
                "allow_memory": has_mem,
                "max_body_tokens": 128,
                "max_control_depth": 6,
                "imports": _format_mask_imports(imps),
                "helpers": _format_mask_helpers(helps),
                "prefix_names": [],
                "decode": False,
            }
            oracle._proc.stdin.write(json.dumps(mreq) + "\n")
            oracle._proc.stdin.flush()
            mresp = json.loads(oracle._proc.stdout.readline())
            assert mresp.get("ok") and (mresp.get("result") or mresp).get("valid_token_names"), (
                f"MaskOracle rejected spec for {spec['id']}: {mresp}"
            )

            probe_cases = _make_cases(spec, seed=16000 + idx * 17)
            wasm_path: Path | None = None
            ir_mod: dict[str, Any] | None = None
            if "rust_fn" in spec:
                wasm_path = tmpdir / f"{spec['id']}.wasm"
                _compile_rust_to_wasm(spec["rust_fn"], wasm_path, tmpdir)
            else:
                ir_mod = {"program_ir_version": 2, "export_name": "run", "func": spec["ir_func"]}
                if has_mem:
                    ir_mod["memory_pages"] = 1
                if helps:
                    ir_mod["helpers"] = helps
                if imps:
                    ir_mod["imports"] = imps

            verified_cases: list[dict[str, Any]] = []
            distinct_vals: set[str] = set()
            for c in probe_cases:
                kw: dict[str, Any] = {"typed_args": c["args"], "fuel": 500_000}
                if wasm_path is not None:
                    kw["wasm_path"] = str(wasm_path)
                    kw["export"] = "solve"
                else:
                    kw["ir"] = ir_mod
                if c.get("memory_hex") is not None:
                    kw["memory_hex"] = c["memory_hex"]
                elif wasm_path is not None:
                    # Authorize rustc's default linear memory section during reference oracle run.
                    kw["memory_hex"] = "00"
                if imps:
                    kw["link_builtin"] = True
                if has_store:
                    kw["read_memory_len"] = 32
                res = mc.run(**kw)
                assert res.get("ok"), f"Execution failed for {spec['id']}: {res}"
                got = res.get("result_scalar")
                assert isinstance(got, dict), f"Missing result_scalar for {spec['id']}: {res}"
                if got["type"] == "f32":
                    assert math.isfinite(float(got["value"])), f"Non-finite f32 for {spec['id']}"
                entry: dict[str, Any] = {"args": c["args"], "expect": got}
                if c.get("memory_hex") is not None:
                    entry["memory_hex"] = c["memory_hex"]
                if has_store:
                    mem_out = res.get("memory_out_hex") or res.get("memory_hex")
                    assert mem_out, f"Missing mutated memory for {spec['id']}: {res}"
                    entry["expect_memory_hex"] = str(mem_out).lower()
                    distinct_vals.add(entry["expect_memory_hex"])
                else:
                    distinct_vals.add(json.dumps(got, sort_keys=True))
                verified_cases.append(entry)

            assert len(distinct_vals) >= 2, f"Degenerate constant outputs for {spec['id']}"
            # Re-verify round-trip with _scalar_matches
            dig = _canonical_behavior_digest(sid, verified_cases)
            assert (sid, dig) not in forb_d, (
                f"Behavior digest collides with internal suite: {spec['id']}"
            )
            assert dig not in {d for _, d in forb_d}, (
                f"Raw digest collides with internal suite: {spec['id']}"
            )
            tasks.append(
                {
                    "id": spec["id"],
                    "family": spec["family"],
                    "category": spec["category"],
                    "sig_id": sid,
                    "prompt": prompt,
                    "param_types": ptypes,
                    "result_type": rtype,
                    "locals": locs,
                    "memory_pages": 1 if has_mem else None,
                    "helpers": helps,
                    "imports": imps,
                    "behavior_digest": dig,
                    "hidden_cases": verified_cases,
                }
            )
            print(
                f"  [OK] {spec['id']} ({spec['family']}, sig={sid}, distinct={len(distinct_vals)})"
            )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "name": "ExternalTransfer_40",
        "sealed": True,
        "task_count": len(tasks),
        "families": {
            f: sum(1 for t in tasks if t["family"] == f)
            for f in sorted({t["family"] for t in tasks})
        },
        "tasks": tasks,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved sealed ExternalTransfer_40 -> {OUT_PATH} ({len(tasks)} tasks)")


if __name__ == "__main__":
    main()
