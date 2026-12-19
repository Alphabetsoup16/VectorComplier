#!/usr/bin/env python3
"""Prepare uncapped leak-free `v13` Macro-IR datasets & rich 32B distillation prompt bank.

Modes:
  1. `--build-base`:
     - Ensures `typed_corpus_v5`, `distilled_v10_raw.jsonl`, `ood_v11_raw.jsonl`, and `mbpp.jsonl`
       exist under `/tmp/vc-cache/`.
     - Compiles ~40 handwritten local `#![no_std]` `i64`/`i32`/`u8` slice & loop Rust seeds
       (`$0`, curing the `load_i64_idx: 6` & `for_le_l3` drought) with multi-phrasing prompts.
     - Loads **uncapped** `train_corpus` + `train_comp` from `build_v6_direct_dataset`, plus
       `algo_corpus_gen`, `distilled_v10_raw.jsonl`, `ood_v11_raw.jsonl`, and local seeds.
     - Folds all rows into canonical `120`-token Macro-IR and strictly strips eval overlap
       across all 5 suites (`PLB_40`, `OrderSensitivity_20`, `SliceBench_v1`,
       `CompositionalBench_v1`, `AlgoBench_v1`).
     - Writes `v13_base_train.jsonl`, `v13_val.jsonl`, `v13_32b_prompts.jsonl` (~2,000+ rich
       prompts with explicit `rust_sig`), and `dataset_summary.json` into `--out-dir`.
  2. `--compile-32b-candidates <jsonl>`:
     - Parallel-compiles candidate `#![no_std]` Rust functions produced by `mlx/hf_distill_32b.py`
       via `rustc --target wasm32-unknown-unknown` (`ThreadPoolExecutor(12)`) + `manifold` +
       Wasmtime + `macro_ir_codec.py`, strictly leak-filters, and merges with
       `v13_base_train.jsonl` into `v13_full_train.jsonl`.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "mlx") not in sys.path:
    sys.path.insert(0, str(ROOT / "mlx"))
if str(ROOT / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "sdk" / "python"))

from algo_corpus_gen import build_algorithmic_and_long_corpus  # noqa: E402
from distill_real_algorithms import (  # noqa: E402
    _compress_and_verify_rows,
    _infer_category,
    _select_mbpp_candidates,
)
from distill_rust_wasm_corpus import (  # noqa: E402
    _distill_rust_module_batch,
    _load_all_eval_exclusions,
)
from macro_ir_codec import compress_to_macro_tokens  # noqa: E402
from train_direct_v3_and_in_llm_feedback import build_v6_direct_dataset  # noqa: E402
from train_typed_v2 import CATEGORIES, TYPED_NAME_TO_ID  # noqa: E402
from vectorcompiler import ManifoldClient, MaskOracle  # noqa: E402

DEFAULT_CACHE_DIR = Path("/tmp/vc-cache")
DEFAULT_OUT_DIR = Path("/tmp/vc-cache/v13")
MBPP_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
)
_EXTERN_FN_RE = re.compile(r'(pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+)[a-zA-Z0-9_]+')


def _build_local_rust_seeds() -> tuple[str, list[tuple[str, str, str]]]:
    """Handwritten `#![no_std]` `i64`/`i32`/`u8` slice & loop Rust seeds targeting Macro-IR gaps."""
    defs: list[tuple[str, str, str, list[str]]] = [
        # --- i64 array slice scans (cures `load_i64_idx: 6` drought!) ---
        (
            "seed_i64_sum_wrap",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_sum_wrap(ptr: *const i64, len: i32) -> i64 { '
            "let mut s: i64 = 0; let mut i: i32 = 0; "
            "while i < len { s = s.wrapping_add(*ptr.add(i as usize)); i = i.wrapping_add(1); } s }",
            [
                "Return the wrapping sum of all i64 elements in linear-memory array (ptr, len).",
                "Sum len signed 64-bit integers starting at pointer ptr (wrapping i64).",
                "Iterate over i64 slice (ptr, len) and accumulate total in i64.",
            ],
        ),
        (
            "seed_i64_xor_all",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_xor_all(ptr: *const i64, len: i32) -> i64 { '
            "let mut acc: i64 = 0; let mut i: i32 = 0; "
            "while i < len { acc ^= *ptr.add(i as usize); i = i.wrapping_add(1); } acc }",
            [
                "Compute the bitwise XOR of all i64 values in array (ptr, len).",
                "Return XOR fold across len 64-bit integers at ptr.",
            ],
        ),
        (
            "seed_i64_xor_k5",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_xor_k5(ptr: *const i64, len: i32) -> i64 { '
            "let mut acc: i64 = 0; let mut i: i32 = 0; "
            "while i < len { acc ^= *ptr.add(i as usize) ^ 5; i = i.wrapping_add(1); } acc }",
            [
                "XOR every element of i64 slice (ptr, len) with 5 and fold with XOR.",
            ],
        ),
        (
            "seed_i64_sum_pos",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_sum_pos(ptr: *const i64, len: i32) -> i64 { '
            "let mut s: i64 = 0; let mut i: i32 = 0; "
            "while i < len { let v = *ptr.add(i as usize); if v > 0 { s = s.wrapping_add(v); } i = i.wrapping_add(1); } s }",
            [
                "Sum all strictly positive i64 elements in array (ptr, len).",
                "Accumulate elements > 0 from signed 64-bit slice (ptr, len).",
            ],
        ),
        (
            "seed_i64_cnt_pos",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_cnt_pos(ptr: *const i64, len: i32) -> i32 { '
            "let mut c: i32 = 0; let mut i: i32 = 0; "
            "while i < len { if *ptr.add(i as usize) > 0 { c = c.wrapping_add(1); } i = i.wrapping_add(1); } c }",
            [
                "Count how many i64 elements in array (ptr, len) are strictly positive.",
                "Return the number of entries greater than 0 in i64 slice (ptr, len).",
            ],
        ),
        (
            "seed_i64_cnt_neg",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_cnt_neg(ptr: *const i64, len: i32) -> i32 { '
            "let mut c: i32 = 0; let mut i: i32 = 0; "
            "while i < len { if *ptr.add(i as usize) < 0 { c = c.wrapping_add(1); } i = i.wrapping_add(1); } c }",
            [
                "Count strictly negative i64 entries in linear-memory array (ptr, len).",
            ],
        ),
        (
            "seed_i64_cnt_even",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_cnt_even(ptr: *const i64, len: i32) -> i32 { '
            "let mut c: i32 = 0; let mut i: i32 = 0; "
            "while i < len { if (*ptr.add(i as usize) & 1) == 0 { c = c.wrapping_add(1); } i = i.wrapping_add(1); } c }",
            [
                "Count even i64 integers in linear-memory array (ptr, len).",
            ],
        ),
        (
            "seed_i64_max",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_max(ptr: *const i64, len: i32) -> i64 { '
            "if len <= 0 { return 0; } let mut best = *ptr; let mut i: i32 = 1; "
            "while i < len { let v = *ptr.add(i as usize); if v > best { best = v; } i = i.wrapping_add(1); } best }",
            [
                "Find the maximum signed i64 element in array (ptr, len), returning 0 if empty.",
            ],
        ),
        (
            "seed_i64_min",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_min(ptr: *const i64, len: i32) -> i64 { '
            "if len <= 0 { return 0; } let mut best = *ptr; let mut i: i32 = 1; "
            "while i < len { let v = *ptr.add(i as usize); if v < best { best = v; } i = i.wrapping_add(1); } best }",
            [
                "Find the minimum signed i64 element in array (ptr, len), returning 0 if empty.",
            ],
        ),
        (
            "seed_i64_sum_sq_low",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_sum_sq_low(ptr: *const i64, len: i32) -> i64 { '
            "let mut s: i64 = 0; let mut i: i32 = 0; "
            "while i < len { let v = *ptr.add(i as usize); s = s.wrapping_add(v.wrapping_mul(v)); i = i.wrapping_add(1); } s }",
            [
                "Compute wrapping sum of squares of i64 elements in array (ptr, len).",
            ],
        ),
        (
            "seed_i64_wsum",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_wsum(ptr: *const i64, len: i32) -> i64 { '
            "let mut s: i64 = 0; let mut i: i32 = 0; "
            "while i < len { let v = *ptr.add(i as usize); s = s.wrapping_add(v.wrapping_mul(i as i64)); i = i.wrapping_add(1); } s }",
            [
                "Compute index-weighted wrapping sum sum(a[i] * i) over i64 slice (ptr, len).",
            ],
        ),
        (
            "seed_i64_sum_alt",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_sum_alt(ptr: *const i64, len: i32) -> i64 { '
            "let mut s: i64 = 0; let mut i: i32 = 0; "
            "while i < len { let v = *ptr.add(i as usize); if (i & 1) == 0 { s = s.wrapping_add(v); } else { s = s.wrapping_sub(v); } i = i.wrapping_add(1); } s }",
            [
                "Compute alternating sum a[0] - a[1] + a[2] - ... over i64 array (ptr, len).",
            ],
        ),
        (
            "seed_i64_sum_wrap_i32",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_sum_wrap_i32(ptr: *const i64, len: i32) -> i32 { '
            "let mut s: i64 = 0; let mut i: i32 = 0; "
            "while i < len { s = s.wrapping_add(*ptr.add(i as usize)); i = i.wrapping_add(1); } s as i32 }",
            [
                "Sum all i64 elements in array (ptr, len) and wrap the result to low 32 bits (i32).",
            ],
        ),
        (
            "seed_i64_dot",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_dot(pa: *const i64, pb: *const i64, len: i32) -> i64 { '
            "let mut s: i64 = 0; let mut i: i32 = 0; "
            "while i < len { s = s.wrapping_add((*pa.add(i as usize)).wrapping_mul(*pb.add(i as usize))); i = i.wrapping_add(1); } s }",
            [
                "Compute wrapping dot product of two i64 slices (pa, pb, len).",
            ],
        ),
        (
            "seed_i64_eq_cnt",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i64_eq_cnt(pa: *const i64, pb: *const i64, len: i32) -> i32 { '
            "let mut c: i32 = 0; let mut i: i32 = 0; "
            "while i < len { if *pa.add(i as usize) == *pb.add(i as usize) { c = c.wrapping_add(1); } i = i.wrapping_add(1); } c }",
            [
                "Count matching element positions across two i64 arrays (pa, pb, len).",
            ],
        ),
        # --- byte slice scans (`load_u8_idx`) ---
        (
            "seed_u8_sum",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_sum(ptr: *const u8, len: i32) -> i32 { '
            "let mut s: i32 = 0; let mut i: i32 = 0; "
            "while i < len { s = s.wrapping_add(*ptr.add(i as usize) as i32); i = i.wrapping_add(1); } s }",
            [
                "Accumulate the unsigned byte sum over linear-memory buffer (ptr, len).",
                "Return wrapping total of len u8 bytes starting at ptr.",
            ],
        ),
        (
            "seed_u8_xor",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_xor(ptr: *const u8, len: i32) -> i32 { '
            "let mut acc: i32 = 0; let mut i: i32 = 0; "
            "while i < len { acc ^= *ptr.add(i as usize) as i32; i = i.wrapping_add(1); } acc }",
            [
                "Compute XOR parity checksum across unsigned bytes in buffer (ptr, len).",
                "Bitwise-XOR every byte b in slice (ptr, len).",
            ],
        ),
        (
            "seed_u8_cnt_nz",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_cnt_nz(ptr: *const u8, len: i32) -> i32 { '
            "let mut c: i32 = 0; let mut i: i32 = 0; "
            "while i < len { if *ptr.add(i as usize) != 0 { c = c.wrapping_add(1); } i = i.wrapping_add(1); } c }",
            [
                "Count non-zero unsigned bytes in linear-memory slice (ptr, len).",
            ],
        ),
        (
            "seed_u8_cnt_z",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_cnt_z(ptr: *const u8, len: i32) -> i32 { '
            "let mut c: i32 = 0; let mut i: i32 = 0; "
            "while i < len { if *ptr.add(i as usize) == 0 { c = c.wrapping_add(1); } i = i.wrapping_add(1); } c }",
            [
                "Count zero bytes in linear-memory buffer (ptr, len).",
            ],
        ),
        (
            "seed_u8_cnt_high",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_cnt_high(ptr: *const u8, len: i32) -> i32 { '
            "let mut c: i32 = 0; let mut i: i32 = 0; "
            "while i < len { if *ptr.add(i as usize) >= 128 { c = c.wrapping_add(1); } i = i.wrapping_add(1); } c }",
            [
                "Count unsigned bytes with high bit set (b >= 128) in slice (ptr, len).",
            ],
        ),
        (
            "seed_u8_cnt_odd",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_cnt_odd(ptr: *const u8, len: i32) -> i32 { '
            "let mut c: i32 = 0; let mut i: i32 = 0; "
            "while i < len { if (*ptr.add(i as usize) & 1) != 0 { c = c.wrapping_add(1); } i = i.wrapping_add(1); } c }",
            [
                "Count odd unsigned bytes in slice (ptr, len).",
            ],
        ),
        (
            "seed_u8_max",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_max(ptr: *const u8, len: i32) -> i32 { '
            "let mut m: i32 = 0; let mut i: i32 = 0; "
            "while i < len { let b = *ptr.add(i as usize) as i32; if b > m { m = b; } i = i.wrapping_add(1); } m }",
            [
                "Find maximum unsigned byte value in buffer (ptr, len), returning 0 if empty.",
            ],
        ),
        (
            "seed_u8_wsum",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_wsum(ptr: *const u8, len: i32) -> i32 { '
            "let mut s: i32 = 0; let mut i: i32 = 0; "
            "while i < len { s = s.wrapping_add((*ptr.add(i as usize) as i32).wrapping_mul(i.wrapping_add(1))); i = i.wrapping_add(1); } s }",
            [
                "Compute weighted byte sum sum(b[i] * (i + 1)) over slice (ptr, len).",
            ],
        ),
        (
            "seed_u8_djb",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_djb(ptr: *const u8, len: i32) -> i32 { '
            "let mut h: i32 = 0; let mut i: i32 = 0; "
            "while i < len { h = h.wrapping_mul(33).wrapping_add(*ptr.add(i as usize) as i32); i = i.wrapping_add(1); } h }",
            [
                "Compute DJB-style hash h = h * 33 + b across unsigned byte slice (ptr, len).",
            ],
        ),
        (
            "seed_u8_hamming",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_hamming(pa: *const u8, pb: *const u8, len: i32) -> i32 { '
            "let mut c: i32 = 0; let mut i: i32 = 0; "
            "while i < len { if *pa.add(i as usize) != *pb.add(i as usize) { c = c.wrapping_add(1); } i = i.wrapping_add(1); } c }",
            [
                "Count byte mismatches (Hamming distance) between buffers (pa, pb, len).",
            ],
        ),
        (
            "seed_u8_eq",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_eq(pa: *const u8, pb: *const u8, len: i32) -> i32 { '
            "let mut i: i32 = 0; "
            "while i < len { if *pa.add(i as usize) != *pb.add(i as usize) { return 0; } i = i.wrapping_add(1); } 1 }",
            [
                "Return 1 if two byte buffers (pa, pb, len) are identical, else 0.",
            ],
        ),
        (
            "seed_u8_find_z",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_find_z(ptr: *const u8, len: i32) -> i32 { '
            "let mut i: i32 = 0; "
            "while i < len { if *ptr.add(i as usize) == 0 { return i; } i = i.wrapping_add(1); } -1 }",
            [
                "Return index of first zero byte in buffer (ptr, len), or -1 if absent.",
            ],
        ),
        (
            "seed_u8_dot",
            "memory_i32",
            'pub unsafe extern "C" fn seed_u8_dot(pa: *const u8, pb: *const u8, len: i32) -> i32 { '
            "let mut s: i32 = 0; let mut i: i32 = 0; "
            "while i < len { s = s.wrapping_add((*pa.add(i as usize) as i32).wrapping_mul(*pb.add(i as usize) as i32)); i = i.wrapping_add(1); } s }",
            [
                "Compute wrapping dot product of two unsigned byte slices (pa, pb, len).",
            ],
        ),
        # --- i32 slice algorithms (`load_i32_idx`) ---
        (
            "seed_i32_sum_abs_pos",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i32_sum_abs_pos(ptr: *const i32, len: i32) -> i32 { '
            "let mut s: i32 = 0; let mut i: i32 = 0; "
            "while i < len { let v = *ptr.add(i as usize); let a = if v < 0 { 0i32.wrapping_sub(v) } else { v }; s = s.wrapping_add(a); i = i.wrapping_add(1); } s }",
            [
                "Sum absolute values (wrapping i32) of all elements in i32 slice (ptr, len).",
            ],
        ),
        (
            "seed_i32_xor_idx",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i32_xor_idx(ptr: *const i32, len: i32) -> i32 { '
            "let mut acc: i32 = 0; let mut i: i32 = 0; "
            "while i < len { acc ^= (*ptr.add(i as usize)).wrapping_add(i); i = i.wrapping_add(1); } acc }",
            [
                "XOR (elem + i) for every element in i32 slice (ptr, len).",
            ],
        ),
        (
            "seed_i32_kadane",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i32_kadane(ptr: *const i32, len: i32) -> i32 { '
            "let mut cur: i32 = 0; let mut best: i32 = 0; let mut i: i32 = 0; "
            "while i < len { let v = *ptr.add(i as usize); cur = cur.wrapping_add(v); if cur < 0 { cur = 0; } if cur > best { best = cur; } i = i.wrapping_add(1); } best }",
            [
                "Compute maximum subarray sum (clamped at 0) over i32 slice (ptr, len) using Kadane's algorithm.",
            ],
        ),
        (
            "seed_i32_dot",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i32_dot(pa: *const i32, pb: *const i32, len: i32) -> i32 { '
            "let mut s: i32 = 0; let mut i: i32 = 0; "
            "while i < len { s = s.wrapping_add((*pa.add(i as usize)).wrapping_mul(*pb.add(i as usize))); i = i.wrapping_add(1); } s }",
            [
                "Compute wrapping dot product of two i32 arrays (pa, pb, len).",
            ],
        ),
        (
            "seed_i32_argmax",
            "memory_i32",
            'pub unsafe extern "C" fn seed_i32_argmax(ptr: *const i32, len: i32) -> i32 { '
            "if len <= 0 { return -1; } let mut best = *ptr; let mut bi: i32 = 0; let mut i: i32 = 1; "
            "while i < len { let v = *ptr.add(i as usize); if v > best { best = v; bi = i; } i = i.wrapping_add(1); } bi }",
            [
                "Return index of the maximum element in i32 slice (ptr, len), or -1 if empty.",
            ],
        ),
        # --- inclusive loops (`for_le_l3`) & classic iterative loops ---
        (
            "seed_loop_sum_le_sq",
            "loop_i32",
            'pub extern "C" fn seed_loop_sum_le_sq(n: i32) -> i32 { '
            "let mut s: i32 = 0; let mut i: i32 = 0; "
            "while i <= n { s = s.wrapping_add(i.wrapping_mul(i)); i = i.wrapping_add(1); } s }",
            [
                "Sum squares 0^2 + 1^2 + ... + n^2 inclusive using a wrapping i32 loop.",
                "Iteratively accumulate i * i for i = 0..=n in wrapping i32.",
            ],
        ),
        (
            "seed_loop_sum_le_cube",
            "loop_i32",
            'pub extern "C" fn seed_loop_sum_le_cube(n: i32) -> i32 { '
            "let mut s: i32 = 0; let mut i: i32 = 0; "
            "while i <= n { s = s.wrapping_add(i.wrapping_mul(i).wrapping_mul(i)); i = i.wrapping_add(1); } s }",
            [
                "Sum cubes 1^3 + 2^3 + ... + n^3 inclusive using a wrapping i32 loop.",
            ],
        ),
        (
            "seed_loop_fact_wrap",
            "loop_i32",
            'pub extern "C" fn seed_loop_fact_wrap(n: i32) -> i32 { '
            "let mut p: i32 = 1; let mut i: i32 = 1; "
            "while i <= n { p = p.wrapping_mul(i); i = i.wrapping_add(1); } p }",
            [
                "Compute wrapping i32 factorial product 1 * 2 * ... * n iteratively (1 if n <= 0).",
            ],
        ),
        (
            "seed_loop_fib_iter",
            "loop_i32",
            'pub extern "C" fn seed_loop_fib_iter(n: i32) -> i32 { '
            "let mut a: i32 = 0; let mut b: i32 = 1; let mut i: i32 = 0; "
            "while i < n { let t = a.wrapping_add(b); a = b; b = t; i = i.wrapping_add(1); } a }",
            [
                "Compute the n-th Fibonacci number iteratively in wrapping i32 (F(0)=0, F(1)=1).",
            ],
        ),
        (
            "seed_loop_tri_le",
            "loop_i32",
            'pub extern "C" fn seed_loop_tri_le(n: i32) -> i32 { '
            "let mut s: i32 = 0; let mut i: i32 = 1; "
            "while i <= n { s = s.wrapping_add(i); i = i.wrapping_add(1); } s }",
            [
                "Return the wrapping triangular sum 1 + 2 + ... + n via an inclusive loop.",
            ],
        ),
        (
            "seed_loop_sum_odd_le",
            "loop_i32",
            'pub extern "C" fn seed_loop_sum_odd_le(n: i32) -> i32 { '
            "let mut s: i32 = 0; let mut i: i32 = 1; "
            "while i <= n { if (i & 1) != 0 { s = s.wrapping_add(i); } i = i.wrapping_add(1); } s }",
            [
                "Sum all odd integers from 1 through n inclusive using a loop.",
            ],
        ),
        (
            "seed_loop_nested_grid_xor",
            "loop_i32",
            'pub extern "C" fn seed_loop_nested_grid_xor(n: i32) -> i32 { '
            "let mut acc: i32 = 0; let mut i: i32 = 0; "
            "while i < n { let mut j: i32 = 0; while j <= i { acc ^= i.wrapping_mul(j).wrapping_add(i).wrapping_add(j); j = j.wrapping_add(1); } i = i.wrapping_add(1); } acc }",
            [
                "Compute nested loop over 0 <= j <= i < n folding acc ^= i*j + i + j in wrapping i32.",
            ],
        ),
        (
            "seed_loop_two_pass",
            "loop_i32",
            'pub extern "C" fn seed_loop_two_pass(n: i32) -> i32 { '
            "let mut s: i32 = 0; let mut i: i32 = 0; "
            "while i < n { s = s.wrapping_add(i.wrapping_mul(3).wrapping_add(1)); i = i.wrapping_add(1); } "
            "let mut x: i32 = 0; let mut j: i32 = 0; "
            "while j < n { x ^= s.wrapping_add(j.wrapping_mul(2)); j = j.wrapping_add(1); } x }",
            [
                "Two sequential loops: first sum (3*i + 1) for i in 0..n into s, then XOR (s + 2*j) for j in 0..n.",
            ],
        ),
    ]
    bundle = (
        "#![no_std]\n#[panic_handler]\nfn p(_: &core::panic::PanicInfo) -> ! { loop {} }\n\n"
        + "\n\n".join(f"#[no_mangle]\n{src}" for _, _, src, _ in defs)
    )
    specs: list[tuple[str, str, str]] = []
    for fn_name, cat, _src, prompts in defs:
        for p in prompts:
            specs.append((fn_name, cat, p))
    return bundle, specs


def _row_to_macro_entry(row: dict[str, Any], *, source: str) -> dict[str, Any] | None:
    toks = list(row.get("tok_names") or [])
    prompt = str(row.get("prompt", "")).strip()
    if not toks or not prompt:
        return None
    ptypes = list(row.get("param_types") or ["i32"])
    rtype = str(row.get("result_type") or "i32")
    locs = list(row["locals"]) if "locals" in row and row["locals"] is not None else None
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
    mac = compress_to_macro_tokens(toks, param_types=ptypes, locs=locs, has_memory=has_mem)
    if not mac or len(mac) > 128 or not all(t in TYPED_NAME_TO_ID for t in mac):
        return None
    return {
        "category": str(row.get("category", "i32_core")),
        "family": str(row.get("family", row.get("category", "i32_core"))),
        "sig_id": int(row["sig_id"]),
        "prompt": prompt,
        "param_types": ptypes,
        "result_type": rtype,
        "locals": list(locs or []),
        "memory_pages": 1 if has_mem else None,
        "has_memory": has_mem,
        "helpers": list(row.get("helpers") or []),
        "imports": list(row.get("imports") or []),
        "tok_names": mac,
        "ids": [TYPED_NAME_TO_ID[t] for t in mac],
        "source": source,
        "raw_len": len(toks),
        "macro_len": len(mac),
    }


def _generate_rich_32b_prompts(
    forb_prompts: set[str], *, seed: int = 13099
) -> list[dict[str, Any]]:
    """Generate ~1,800 diverse leak-free algorithmic prompts with explicit `rust_sig`."""
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []
    seen: set[str] = set()
    fam_counts: dict[str, int] = collections.Counter()

    def _add(
        family: str,
        param_types: list[str],
        result_type: str,
        rust_sig: str,
        text: str,
        mem: bool = False,
    ) -> None:
        tl = text.strip().lower()
        if tl in forb_prompts or tl in seen:
            return
        seen.add(tl)
        fam_counts[family] += 1
        prompts.append(
            {
                "id": f"syn_{family}_{len(prompts):04d}",
                "family": family,
                "param_types": param_types,
                "result_type": result_type,
                "has_memory": mem,
                "rust_sig": rust_sig,
                "prompt": text.strip(),
            }
        )

    # 1. Classic iterative loops (~420): named algorithms + parameterized recurrences
    sig1 = 'pub extern "C" fn solve(n: i32) -> i32'
    sig2 = 'pub extern "C" fn solve(a: i32, b: i32) -> i32'
    named_loops = [
        (sig1, ["i32"], "Compute n-th Lucas number iteratively (L(0)=2, L(1)=1) in wrapping i32."),
        (
            sig1,
            ["i32"],
            "Compute n-th Tribonacci number iteratively (T(0)=0, T(1)=0, T(2)=1) in wrapping i32.",
        ),
        (
            sig2,
            ["i32", "i32"],
            "Compute greatest common divisor GCD(a, b) of non-negative integers via Euclidean loop.",
        ),
        (
            sig1,
            ["i32"],
            "Return 1 if n >= 2 is prime, else 0, using trial division while d*d <= n.",
        ),
        (sig1, ["i32"], "Count how many primes exist in 2..=n using bounded trial division."),
        (sig1, ["i32"], "Count positive divisors of n (0 if n <= 0) via loop i = 1..=n."),
        (sig1, ["i32"], "Sum all proper positive divisors of n (0 if n <= 1)."),
        (
            sig1,
            ["i32"],
            "Compute integer floor square root of non-negative n using an iterative loop.",
        ),
        (sig1, ["i32"], "Compute integer floor cube root of non-negative n using a loop."),
        (sig1, ["i32"], "Compute floor log2(n) for positive n (0 if n <= 1) using right shifts."),
        (sig1, ["i32"], "Count Collatz steps from n to 1 (cap at 128 iterations, 0 if n <= 1)."),
        (sig1, ["i32"], "Reverse the decimal digits of non-negative integer n iteratively."),
        (sig1, ["i32"], "Sum the decimal digits of non-negative integer n via loop."),
        (
            sig1,
            ["i32"],
            "Count decimal digits equal to 7 in non-negative integer n (0 if n <= 0).",
        ),
        (sig1, ["i32"], "Reverse all 32 bits of integer n using a 32-iteration loop."),
        (sig1, ["i32"], "Count leading zero bits of n using a 32-step shift loop."),
        (sig1, ["i32"], "Count trailing zero bits of n (32 if n == 0) using a loop."),
        (sig1, ["i32"], "Return parity (number of 1-bits mod 2) of 32-bit integer n via loop."),
        (sig2, ["i32", "i32"], "Compute binary exponentiation a^b (for b >= 0) in wrapping i32."),
        (
            sig1,
            ["i32"],
            "Compute n-th pentagonal number sum iteratively: sum_{k=0}^{n-1} (3*k + 1) in wrapping i32.",
        ),
        (
            sig1,
            ["i32"],
            "Compute n-th tetrahedral number sum_{i=1}^{n} (i*(i+1)/2) in wrapping i32.",
        ),
        (
            sig1,
            ["i32"],
            "Compute alternating harmonic-like integer sum sum_{i=1}^{n} (if i odd {i*i} else {-i*i}).",
        ),
        (
            sig1,
            ["i32"],
            "Compute XOR of all integers from 0 to n inclusive using a wrapping loop.",
        ),
        (sig1, ["i32"], "Sum all multiples of 3 or 5 strictly below n in wrapping i32."),
        (
            sig1,
            ["i32"],
            "Compute Catalan-style prefix accumulator: start acc=1, for i in 1..=n update acc = acc*2 + (i^acc).",
        ),
        (
            sig2,
            ["i32", "i32"],
            "Count how many integers in 1..=a are coprime with b (gcd loop inside outer loop).",
        ),
        (
            sig2,
            ["i32", "i32"],
            "Sum all integers i from a to b inclusive in wrapping i32 (0 if a > b).",
        ),
        (
            sig2,
            ["i32", "i32"],
            "Multiply a by b iteratively via repeated wrapping addition (|b| capped at 64).",
        ),
        (
            sig2,
            ["i32", "i32"],
            "Compute sum_{i=0}^{a-1} (i * b ^ (i + b)) in wrapping i32.",
        ),
        (
            sig1,
            ["i32"],
            "Compute 32-step LFSR-like mix starting from n: x = (x >> 1) ^ (-(x & 1) & 0x55).",
        ),
    ]
    for s, pt, desc in named_loops:
        _add("iter_loops_classic", pt, "i32", s, desc)

    for k in range(1, 16):
        for c in (1, 2, 3, 5, 7, 11, 13):
            for s, pt, desc in (
                (
                    sig1,
                    ["i32"],
                    f"Iteratively compute sum for i = 0..n-1 of ({k}*i*i + {c}*i) in wrapping i32 (0 if n <= 0).",
                ),
                (
                    sig1,
                    ["i32"],
                    f"Sum all integers i from 0 to n-1 where (i & {k}) == 0, adding (i + {c}) in wrapping i32.",
                ),
                (
                    sig1,
                    ["i32"],
                    f"Compute wrapping i32 accumulator starting at 0: for i in 0..n, acc = (acc ^ (i * {k} + {c})).wrapping_add(i).",
                ),
                (
                    sig1,
                    ["i32"],
                    f"Iteratively accumulate for i = 1..=n: add (i * {k}) if i is odd else (i + {c}) in wrapping i32.",
                ),
                (
                    sig1,
                    ["i32"],
                    f"Count how many integers i in 0..n satisfy ((i * {k}) ^ {c}) < n as i32.",
                ),
                (
                    sig1,
                    ["i32"],
                    f"Starting with acc={c}, run n iterations i=0..n-1 updating acc = acc.wrapping_add((i * {k}) ^ (acc >> 1)).",
                ),
                (
                    sig1,
                    ["i32"],
                    f"For i in 0..=n, accumulate min(i * {k}, {c * 7}) into a wrapping i32 sum.",
                ),
                (
                    sig2,
                    ["i32", "i32"],
                    f"Iteratively update a = (a.wrapping_mul({k}) ^ b.wrapping_add({c})) for i in 0..b (cap b at 64).",
                ),
            ):
                _add("iter_loops_classic", pt, "i32", s, desc)
                if fam_counts["iter_loops_classic"] >= 430:
                    break
            if fam_counts["iter_loops_classic"] >= 430:
                break
        if fam_counts["iter_loops_classic"] >= 430:
            break

    # 2. Multi-loop & nested loops (~360)
    for a in (1, 2, 3, 4, 5, 7, 9):
        for b in (1, 2, 3, 5, 6, 8):
            for s, pt, desc in (
                (
                    sig1,
                    ["i32"],
                    f"Compute nested sum for i in 0..n, for j in 0..=i: add ({a}*i*i + {b}*j*j + i*j) in wrapping i32.",
                ),
                (
                    sig1,
                    ["i32"],
                    f"First loop i in 0..n sums (i*{a} + {b}); second loop j in 0..n XORs (j*{b} ^ acc) and returns wrapping i32.",
                ),
                (
                    sig2,
                    ["i32", "i32"],
                    f"Compute nested loop i in 0..a, j in 0..b: acc ^= ((i + {a}) * (j + {b})); return acc as wrapping i32.",
                ),
                (
                    sig1,
                    ["i32"],
                    f"Nested loop i in 0..n, j in 0..i: sum min(i + {a}, j + {b}) plus (i ^ j) in wrapping i32.",
                ),
                (
                    sig2,
                    ["i32", "i32"],
                    f"Nested loop i in 0..a, j in 0..b: count pairs where ((i * {a}) + (j * {b})) < (a + b).",
                ),
                (
                    sig1,
                    ["i32"],
                    f"Loop i in 0..n updates s1 += i*{a} and s2 ^= (s1 + i + {b}); then loop j in 0..n adds (s2 & j) to s1.",
                ),
                (
                    sig1,
                    ["i32"],
                    f"Nested loop i in 0..n, j in 0..=i: add (i*{a} - j*{b}) if ((i+j) & 1) == 0 else (i ^ j).",
                ),
                (
                    sig2,
                    ["i32", "i32"],
                    f"Three-stage loop: sum i*{a} over 0..a, add j*{b} over 0..b, then XOR (k ^ s) over 0..a.",
                ),
            ):
                _add("multi_loop_long", pt, "i32", s, desc)
                if fam_counts["multi_loop_long"] >= 360:
                    break
            if fam_counts["multi_loop_long"] >= 360:
                break
        if fam_counts["multi_loop_long"] >= 360:
            break

    # 3. Byte slice scans (~360, explicit raw-pointer signatures)
    u8_sig = 'pub unsafe extern "C" fn solve(ptr: *const u8, len: i32) -> i32'
    u8_2sig = 'pub unsafe extern "C" fn solve(pa: *const u8, pb: *const u8, len: i32) -> i32'
    for k in (1, 2, 3, 5, 7, 10, 13, 19, 31, 48, 63, 65, 90, 97, 122, 127, 200, 255):
        for s, pt, desc in (
            (
                u8_sig,
                ["i32", "i32"],
                f"Sum all unsigned bytes in linear-memory slice (ptr, len) with (b ^ {k}) added in wrapping i32.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Count unsigned bytes b in slice (ptr, len) satisfying b > {k} and return count as i32.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Count unsigned bytes b in slice (ptr, len) satisfying (b & {k}) == 0 and return count as i32.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Compute XOR checksum of all unsigned bytes b in slice (ptr, len) masked with {k}.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Compute wrapping weighted byte sum for i in 0..len: acc = acc.wrapping_add((b as i32) * (i + {k})).",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Compute polynomial rolling hash over byte slice (ptr, len) with multiplier {k * 2 + 1} in wrapping i32.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Return maximum value of (b ^ {k}) over unsigned bytes in slice (ptr, len), or 0 if empty.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Return count of unsigned bytes in slice (ptr, len) where b == {k}.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Compute FNV-style mix over byte slice (ptr, len): acc = (acc ^ b).wrapping_mul({k * 16 + 33}).",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Return the index of the first byte b in slice (ptr, len) with b >= {k}, or -1 if none.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Return the index of the last byte b in slice (ptr, len) with b == {k}, or -1 if none.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Count adjacent byte pairs in slice (ptr, len) where cur + prev > {k}.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Count ASCII-like bytes in slice (ptr, len) in closed range [{k // 2}, {k}].",
            ),
            (
                u8_2sig,
                ["i32", "i32", "i32"],
                f"Sum |a[i] - b[i]| across two u8 slices (pa, pb, len) capped by mask {k | 15}.",
            ),
            (
                u8_2sig,
                ["i32", "i32", "i32"],
                f"Count positions i in 0..len where ((pa[i] ^ pb[i]) as i32) > {k}.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Return 1 if byte slice (ptr, len) has all bytes <= {k}, else 0.",
            ),
            (
                u8_sig,
                ["i32", "i32"],
                f"Count run transitions where b[i] != b[i-1] and b[i] >= {k} in byte slice (ptr, len).",
            ),
        ):
            _add("slice_byte_scan", pt, "i32", s, desc, mem=True)
            if fam_counts["slice_byte_scan"] >= 360:
                break
        if fam_counts["slice_byte_scan"] >= 360:
            break

    # 4. Typed i32 & i64 array algorithms (~360, heavy `i64` representation!)
    i32_sig = 'pub unsafe extern "C" fn solve(ptr: *const i32, len: i32) -> i32'
    i32_2sig = 'pub unsafe extern "C" fn solve(pa: *const i32, pb: *const i32, len: i32) -> i32'
    i64_sig = 'pub unsafe extern "C" fn solve(ptr: *const i64, len: i32) -> i64'
    i64_i32 = 'pub unsafe extern "C" fn solve(ptr: *const i64, len: i32) -> i32'
    i64_2sig = 'pub unsafe extern "C" fn solve(pa: *const i64, pb: *const i64, len: i32) -> i64'
    for k in (1, 2, 3, 5, 7, 9, 11, 15, 23, 31, 47, 63, 100):
        for s, pt, rt, desc in (
            (
                i32_sig,
                ["i32", "i32"],
                "i32",
                f"Given i32 array (ptr, len), return wrapping sum of elem ^ {k} for all len elements.",
            ),
            (
                i32_sig,
                ["i32", "i32"],
                "i32",
                f"Given i32 array (ptr, len), count elements strictly greater than {k}.",
            ),
            (
                i32_sig,
                ["i32", "i32"],
                "i32",
                f"Given i32 array (ptr, len), count elements x where (x & {k}) != 0.",
            ),
            (
                i32_sig,
                ["i32", "i32"],
                "i32",
                f"Given i32 array (ptr, len), compute wrapping dot product with (i + {k}).",
            ),
            (
                i32_sig,
                ["i32", "i32"],
                "i32",
                f"Given i32 array (ptr, len), return max element (0 if len <= 0) added to {k}.",
            ),
            (
                i32_sig,
                ["i32", "i32"],
                "i32",
                f"Given i32 array (ptr, len), XOR all elements shifted left by {k & 7}.",
            ),
            (
                i32_sig,
                ["i32", "i32"],
                "i32",
                f"Given i32 array (ptr, len), count local peaks where a[i] > a[i-1] + {k}.",
            ),
            (
                i32_2sig,
                ["i32", "i32", "i32"],
                "i32",
                f"Given two i32 slices (pa, pb, len), sum (pa[i] * {k} - pb[i]) in wrapping i32.",
            ),
            (
                i32_2sig,
                ["i32", "i32", "i32"],
                "i32",
                f"Given two i32 slices (pa, pb, len), count indices where pa[i] > pb[i] + {k}.",
            ),
            (
                i64_sig,
                ["i32", "i32"],
                "i64",
                f"Given i64 array (ptr, len), return wrapping sum of (elem + {k}i64) across all elements.",
            ),
            (
                i64_sig,
                ["i32", "i32"],
                "i64",
                f"Given i64 array (ptr, len), XOR all i64 elements with {k}i64.",
            ),
            (
                i64_sig,
                ["i32", "i32"],
                "i64",
                f"Given i64 array (ptr, len), return wrapping sum of elem * {k}i64 for elem > 0.",
            ),
            (
                i64_sig,
                ["i32", "i32"],
                "i64",
                f"Given i64 array (ptr, len), compute wrapping hash h = h * {k * 2 + 3}i64 + elem.",
            ),
            (
                i64_i32,
                ["i32", "i32"],
                "i32",
                f"Given i64 array (ptr, len), count elements strictly less than {k}i64.",
            ),
            (
                i64_i32,
                ["i32", "i32"],
                "i32",
                f"Given i64 array (ptr, len), count elements where (elem & {k}i64) != 0.",
            ),
            (
                i64_i32,
                ["i32", "i32"],
                "i32",
                f"Given i64 array (ptr, len), return index of first element >= {k}i64, or -1 if none.",
            ),
            (
                i64_2sig,
                ["i32", "i32", "i32"],
                "i64",
                f"Given two i64 slices (pa, pb, len), sum ((pa[i] ^ pb[i]) + {k}i64) in wrapping i64.",
            ),
        ):
            _add("slice_i32_i64_algo", pt, rt, s, desc, mem=True)
            if fam_counts["slice_i32_i64_algo"] >= 360:
                break
        if fam_counts["slice_i32_i64_algo"] >= 360:
            break

    # 5. Bitwise & i64/f32 math (~150)
    b_sig = 'pub extern "C" fn solve(a: i32, b: i32) -> i32'
    i64_msig = 'pub extern "C" fn solve(a: i64, b: i64) -> i64'
    f32_msig = 'pub extern "C" fn solve(a: f32, b: f32) -> f32'
    for k in range(1, 26):
        sh1 = k % 15
        sh2 = (k + 3) % 15
        _add(
            "mbpp_bitwise",
            ["i32", "i32"],
            "i32",
            b_sig,
            f"Return ((a ^ b) << {sh1}) | ((a & b) >> {sh2}) in wrapping i32.",
        )
        _add(
            "mbpp_bitwise",
            ["i32", "i32"],
            "i32",
            b_sig,
            f"Clear bit {sh1} of a, toggle bit {sh2} of b, and return their wrapping XOR.",
        )
        _add(
            "mbpp_i64_f32",
            ["i64", "i64"],
            "i64",
            i64_msig,
            f"Return (a.wrapping_mul({k}) ^ b.wrapping_add(a)) as wrapping i64.",
        )
        _add(
            "mbpp_i64_f32",
            ["i64", "i64"],
            "i64",
            i64_msig,
            f"Return max(a, b) + ((a & b) << {sh1 % 8}) in wrapping i64.",
        )
        _add(
            "mbpp_i64_f32",
            ["f32", "f32"],
            "f32",
            f32_msig,
            f"Return ({float(k)} * a + b) * (a - b) as f32.",
        )
        _add(
            "mbpp_i64_f32",
            ["f32", "f32"],
            "f32",
            f32_msig,
            f"Return (a * {float(k) * 0.5} + b * 0.25) if a > b else (b - a) as f32.",
        )

    rng.shuffle(prompts)
    return prompts


def _ensure_prerequisites(cache_dir: Path, binary: Path) -> tuple[Path, Path, Path, Path]:
    corpus_dir = cache_dir / "typed_corpus_v5"
    dist_v10 = cache_dir / "distilled_v10_raw.jsonl"
    ood_v11 = cache_dir / "ood_v11_raw.jsonl"
    mbpp_path = cache_dir / "mbpp.jsonl"
    vectorc_bin = ROOT / "target" / "release" / "vectorc"

    cache_dir.mkdir(parents=True, exist_ok=True)
    if not vectorc_bin.is_file() or not binary.is_file():
        print("Building release `vectorc` and `manifold` binaries...")
        subprocess.run(
            ["cargo", "build", "--release", "--locked", "--bin", "vectorc", "--bin", "manifold"],
            cwd=ROOT,
            check=True,
        )

    if not corpus_dir.is_dir() or not (corpus_dir / "manifest.json").is_file():
        print(f"Generating typed corpus -> {corpus_dir} ...")
        subprocess.run(
            [
                str(vectorc_bin),
                "gen-corpus",
                "--mode",
                "typed",
                "--target",
                "16000",
                "--seed",
                "220",
                "--out",
                str(corpus_dir),
            ],
            cwd=ROOT,
            check=True,
        )

    if not dist_v10.is_file():
        print(f"Running distill_rust_wasm_corpus.py -> {dist_v10} ...")
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(ROOT / "mlx" / "distill_rust_wasm_corpus.py"),
                "--binary",
                str(binary),
                "--out",
                str(dist_v10),
            ],
            cwd=ROOT,
            check=True,
        )

    if not ood_v11.is_file():
        print(f"Running gen_ood_rl_specs.py -> {ood_v11} ...")
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(ROOT / "mlx" / "gen_ood_rl_specs.py"),
                "--binary",
                str(binary),
                "--out",
                str(ood_v11),
            ],
            cwd=ROOT,
            check=True,
        )

    if not mbpp_path.is_file():
        print(f"Downloading MBPP -> {mbpp_path} ...")
        urllib.request.urlretrieve(MBPP_URL, mbpp_path)

    return corpus_dir, dist_v10, ood_v11, mbpp_path


def _cmd_build_base(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    corpus_dir, dist_v10, ood_v11, mbpp_path = _ensure_prerequisites(args.cache_dir, args.binary)
    forb_prompts, forb_toks, forb_digs = _load_all_eval_exclusions()

    ds = build_v6_direct_dataset(args.binary, corpus_dir)
    rng = random.Random(13042)

    # 1. UNCAPPED base corpus (`train_corpus` + `train_comp`) -> Macro-IR
    base_entries: list[dict[str, Any]] = []
    for src_name, src_dict in (("corpus_v5", ds["train_corpus"]), ("comp_v5", ds["train_comp"])):
        for cat in CATEGORIES:
            for r in src_dict.get(cat, []):
                e = _row_to_macro_entry(r, source=src_name)
                if (
                    e is not None
                    and e["prompt"].lower() not in forb_prompts
                    and tuple(e["tok_names"]) not in forb_toks
                ):
                    base_entries.append(e)

    # 2. Algorithmic & long corpus generator
    algo_gen = build_algorithmic_and_long_corpus(args.binary, forb_prompts, forb_toks)
    algo_entries: list[dict[str, Any]] = []
    for lst in algo_gen.values():
        for r in lst:
            e = _row_to_macro_entry(r, source="algo_corpus_gen")
            if e is not None:
                algo_entries.append(e)

    # 3. Real Rust->Wasm + OOD v11 twin specs + handwritten local i64/i32/u8/loop Rust seeds
    raw_distilled: list[dict[str, Any]] = []
    for p in (dist_v10, ood_v11):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_distilled.append(json.loads(line))
    seed_bundle, seed_specs = _build_local_rust_seeds()
    with (
        MaskOracle(binary=args.binary, max_body_tokens=128, max_control_depth=6) as oracle,
        ManifoldClient(binary=args.binary) as mc,
    ):
        seed_raw, seed_stats = _distill_rust_module_batch(
            seed_bundle, seed_specs, mc=mc, oracle=oracle, source_tag="local_rust_seed_v13"
        )
        print(f"Local Rust seeds stats: {seed_stats} (verified={len(seed_raw)})")
        seed_macro, seed_c_stats = _compress_and_verify_rows(
            seed_raw,
            oracle=oracle,
            mc=mc,
            forb_prompts=forb_prompts,
            forb_toks=forb_toks,
            forb_digs=forb_digs,
        )
        dist_macro, c_stats = _compress_and_verify_rows(
            raw_distilled,
            oracle=oracle,
            mc=mc,
            forb_prompts=forb_prompts,
            forb_toks=forb_toks,
            forb_digs=forb_digs,
        )
    print(f"Local Rust seeds Macro-IR: {len(seed_macro)} | stats={seed_c_stats}")

    # 4. Deduplicate train rows by `(prompt.lower(), tuple(ids))`, upsample loops/memory & seeds
    seen_pairs: set[tuple[str, tuple[int, ...]]] = set()
    train_rows: list[dict[str, Any]] = []
    for e in base_entries + dist_macro + algo_entries + seed_macro:
        key = (e["prompt"].lower(), tuple(e["ids"]))
        if key not in seen_pairs:
            seen_pairs.add(key)
            train_rows.append(e)
    upsampled = list(train_rows)
    for e in dist_macro + algo_entries:
        if e["category"] in ("loop_i32", "memory_i32") or e["macro_len"] >= 16:
            upsampled.append(e)
    # Give handwritten i64/u8/for_le Rust seeds extra representation (especially rare `load_i64_idx`)
    for e in seed_macro:
        mult = 8 if "load_i64_idx" in e["tok_names"] else 4
        upsampled.extend([e] * mult)
    rng.shuffle(upsampled)

    # 5. Validation set (uncapped val_rows + 10% holdout slice of dist_macro)
    val_rows: list[dict[str, Any]] = []
    for r in ds["val_rows"]:
        e = _row_to_macro_entry(r, source="val_v5")
        if e is not None and e["prompt"].lower() not in forb_prompts:
            val_rows.append(e)
    n_hold = min(200, max(20, len(dist_macro) // 10))
    val_rows.extend(dist_macro[:n_hold])
    val_p = {r["prompt"].lower() for r in val_rows}
    upsampled = [r for r in upsampled if r["prompt"].lower() not in val_p]

    # 6. Build rich ~2,000+ prompt bank for Qwen2.5-Coder-32B-Instruct
    mbpp_cands = _select_mbpp_candidates(mbpp_path, forb_prompts, max_tasks=600)
    prompt_bank: list[dict[str, Any]] = []
    for m in mbpp_cands:
        prompt_bank.append(
            {
                "id": f"mbpp_{m['task_id']}",
                "family": "mbpp_real",
                "param_types": [],
                "result_type": "i32",
                "has_memory": False,
                "prompt": m["text"],
            }
        )
    prompt_bank.extend(_generate_rich_32b_prompts(forb_prompts))
    rng.shuffle(prompt_bank)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    base_train_p = out_dir / "v13_base_train.jsonl"
    val_p_file = out_dir / "v13_val.jsonl"
    prompts_p_file = out_dir / "v13_32b_prompts.jsonl"
    summary_p = out_dir / "dataset_summary.json"

    for path, items in (
        (base_train_p, upsampled),
        (val_p_file, val_rows),
        (prompts_p_file, prompt_bank),
    ):
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, separators=(",", ":")) + "\n")

    macro_freqs: dict[str, int] = collections.Counter()
    for r in upsampled:
        for t, tid in zip(r["tok_names"], r["ids"], strict=True):
            if tid >= 105:
                macro_freqs[t] += 1

    summary = {
        "schema_version": 1,
        "base_entries_uncapped": len(base_entries),
        "algo_gen_entries": len(algo_entries),
        "distilled_macro_entries": len(dist_macro),
        "local_seed_macro_entries": len(seed_macro),
        "train_rows_total": len(upsampled),
        "train_unique_prompts": len({r["prompt"].lower() for r in upsampled}),
        "train_by_category": dict(collections.Counter(r["category"] for r in upsampled)),
        "train_by_source": dict(collections.Counter(r["source"] for r in upsampled)),
        "macro_token_freqs": dict(sorted(macro_freqs.items(), key=lambda kv: -kv[1])),
        "val_rows": len(val_rows),
        "prompts_32b_total": len(prompt_bank),
        "prompts_32b_by_family": dict(collections.Counter(p["family"] for p in prompt_bank)),
        "compress_stats": c_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote v13 base artifacts -> {out_dir}")


def _compile_one_rs(
    item: tuple[str, str, str, str, Path],
) -> tuple[str, str, str, str] | None:
    fn_name, _fam, prompt, renamed, td = item
    rs_file = td / f"{fn_name}.rs"
    wasm_file = td / f"{fn_name}.wasm"
    rs_file.write_text(
        "#![no_std]\n#[panic_handler]\nfn p(_: &core::panic::PanicInfo) -> ! { loop {} }\n\n"
        + renamed,
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            "rustc",
            "--crate-type=cdylib",
            "--target",
            "wasm32-unknown-unknown",
            "-C",
            "opt-level=z",
            "-C",
            "link-arg=-zstack-size=4096",
            "-A",
            "warnings",
            str(rs_file),
            "-o",
            str(wasm_file),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        return (fn_name, _infer_category(renamed), prompt, renamed)
    return None


def _cmd_compile_32b_candidates(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    cand_path: Path = args.compile_32b_candidates
    base_train_p = args.out_dir / "v13_base_train.jsonl"
    if not cand_path.is_file():
        raise FileNotFoundError(f"Missing 32B candidates file: {cand_path}")
    if not base_train_p.is_file():
        raise FileNotFoundError(f"Missing base train file: {base_train_p} (run --build-base first)")

    forb_prompts, forb_toks, forb_digs = _load_all_eval_exclusions()
    seen_src: set[str] = set()
    work: list[tuple[str, str, str, str, Path]] = []

    with tempfile.TemporaryDirectory(prefix="vc-c32b-") as tmpd:
        td = Path(tmpd)
        for line in cand_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = str(row.get("prompt", "")).strip()
            if not prompt or prompt.lower() in forb_prompts:
                continue
            fam = str(row.get("family", "mbpp_real"))
            for fn_src in row.get("rust_candidates") or []:
                src = str(fn_src).strip()
                if not src or src in seen_src:
                    continue
                seen_src.add(src)
                fn_name = f"k32_{len(work):05d}"
                renamed = _EXTERN_FN_RE.sub(rf"\1{fn_name}", src, count=1)
                if f"fn {fn_name}" not in renamed:
                    continue
                if not renamed.startswith("#[no_mangle]"):
                    renamed = f"#[no_mangle]\n{renamed}"
                work.append((fn_name, fam, prompt, renamed, td))

        print(f"Parallel-compiling {len(work)} unique 32B Rust candidates (12 workers)...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            compiled = [r for r in pool.map(_compile_one_rs, work) if r is not None]

    # Keep up to 2 unique compiling implementations per prompt to avoid single-prompt dominance
    by_p_count: dict[str, int] = collections.Counter()
    kept_blocks: list[tuple[str, str, str, str]] = []
    for entry in compiled:
        p = entry[2]
        if by_p_count[p] < 2:
            by_p_count[p] += 1
            kept_blocks.append(entry)

    print(
        f"rustc wasm32 compiled {len(compiled)}/{len(work)} candidates "
        f"(kept {len(kept_blocks)} across {len(by_p_count)} prompts)"
    )
    verified_macro: list[dict[str, Any]] = []
    if kept_blocks:
        with (
            MaskOracle(binary=args.binary, max_body_tokens=128, max_control_depth=6) as oracle,
            ManifoldClient(binary=args.binary) as mc,
        ):
            raw_verified: list[dict[str, Any]] = []
            for s in range(0, len(kept_blocks), 80):
                chunk = kept_blocks[s : s + 80]
                rs_bundle = (
                    "#![no_std]\n#[panic_handler]\nfn p(_: &core::panic::PanicInfo) -> ! { loop {} }\n\n"
                    + "\n\n".join(src for _, _, _, src in chunk)
                )
                specs = [(fn_name, cat, prompt) for fn_name, cat, prompt, _ in chunk]
                try:
                    rows, _ = _distill_rust_module_batch(
                        rs_bundle, specs, mc=mc, oracle=oracle, source_tag="qwen32b_distill"
                    )
                    raw_verified.extend(rows)
                except RuntimeError:
                    # Fallback per-item if one chunk item conflicts with bundle compilation
                    for fn_name, cat, prompt, src in chunk:
                        rs_one = (
                            "#![no_std]\n#[panic_handler]\n"
                            "fn p(_: &core::panic::PanicInfo) -> ! { loop {} }\n\n" + src
                        )
                        try:
                            rows, _ = _distill_rust_module_batch(
                                rs_one,
                                [(fn_name, cat, prompt)],
                                mc=mc,
                                oracle=oracle,
                                source_tag="qwen32b_distill",
                            )
                            raw_verified.extend(rows)
                        except RuntimeError:
                            continue
            verified_macro, c_stats = _compress_and_verify_rows(
                raw_verified,
                oracle=oracle,
                mc=mc,
                forb_prompts=forb_prompts,
                forb_toks=forb_toks,
                forb_digs=forb_digs,
            )
            print(f"Verified 32B Macro-IR rows: {len(verified_macro)} | stats={c_stats}")

    base_rows = [
        json.loads(line)
        for line in base_train_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    merged = base_rows + verified_macro * 3
    rng = random.Random(13043)
    rng.shuffle(merged)
    full_train_p = args.out_dir / "v13_full_train.jsonl"
    with full_train_p.open("w", encoding="utf-8") as fh:
        for r in merged:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(
        f"Merged {len(base_rows)} base + {len(verified_macro)}x3 32B rows = {len(merged)} -> "
        f"{full_train_p} ({time.perf_counter() - t0:.1f}s)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare uncapped v13 Macro-IR datasets & 32B bank"
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "manifold")
    parser.add_argument("--build-base", action="store_true")
    parser.add_argument("--compile-32b-candidates", type=Path, default=None)
    args = parser.parse_args()

    if args.build_base:
        _cmd_build_base(args)
    if args.compile_32b_candidates is not None:
        _cmd_compile_32b_candidates(args)
    if not args.build_base and args.compile_32b_candidates is None:
        parser.error("Specify --build-base and/or --compile-32b-candidates <path>")


if __name__ == "__main__":
    main()
