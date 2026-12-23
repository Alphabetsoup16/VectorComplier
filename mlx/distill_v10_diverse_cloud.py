#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.51.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "accelerate>=1.0.0",
# ]
# ///
"""Diverse OOD `rustc -Oz -> Wasm -> Macro-IR v5 -> Wasmtime` distillation engine (v10, #33).

Three modes:
  - `--self-test`: Pure-CPU end-to-end test compiling 3 synthetic `#![no_std]` Rust snippets
    (prompt literal `137`, read-only slice loop, and helper-call composition) through `rustc`,
    `manifold superopt --prove false`, Macro-IR v5 literal-slot encoding, `MaskOracle`, and
    live Wasmtime equivalence.
  - `--phase generate`: Cloud GPU generator (`Qwen/Qwen3-Coder-30B-A3B-Instruct`, bf16) producing
    non-template problem specs + paraphrases + `#![no_std]` Rust across 8 OOD domains.
  - `--phase compile-lift-verify`: Local parallel CPU compiler/lifter/verifier converting raw
    specs into leak-free, live-Wasmtime-verified 172-token `Macro-IR v5` training rows.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "sdk" / "python", ROOT / "mlx"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from vectorcompiler.prompt_conditioning import (  # noqa: E402
    BUILTIN_I32_CONSTS,
    extract_prompt_literals,
)

# Pure-Python IR canonicalization helpers are inlined below so CPU lifting and
# `--phase generate` never transitively import `mlx`. `macro_ir_codec` is optional.
_TYPED_VOCAB_V5_CACHE: dict[str, int] | None = None


def _v5_name_to_id() -> dict[str, int]:
    global _TYPED_VOCAB_V5_CACHE
    if _TYPED_VOCAB_V5_CACHE is None:
        from vectorcompiler.neural import TYPED_VOCAB_NAMES_V5

        _TYPED_VOCAB_V5_CACHE = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES_V5)}
    return _TYPED_VOCAB_V5_CACHE


MAX_SEQ_LEN = 128
MAX_PROMPT_TOKENS = 256
GUARD_PREFIX_HEX = "cafebabe00000000"
GUARD_SUFFIX_HEX = "deadbeef"

REQUIRED_EXCLUSION_SUITES: tuple[tuple[str, str], ...] = (
    ("AlgoBench_v1", "benchmarks/algo_bench_v1/suite.json"),
    ("RealWorldBench_v1", "benchmarks/real_world_bench_v1/suite.json"),
    ("RealWorldBench_v2", "benchmarks/real_world_bench_v2/suite.json"),
    ("confirmation_v2", "benchmarks/research_v1/confirmation_v2_suite.json"),
    ("confirmation_v3", "benchmarks/research_v1/confirmation_v3_suite.json"),
)

_CONSTRAINT_HINTS: tuple[str, ...] = (
    "use 2 distinct non-builtin constants (primes or bps values between 11 and 997)",
    "use realistic domain constants (avoid only 0/1/2/10/100)",
    "include explicit empty/zero/boundary handling",
)

VERIFICATION_TIER_TRANSLATION = "translation_verified"
VERIFICATION_TIER_INDEPENDENT = "independent_semantic_verified"

_FUNNEL_KEYS: tuple[str, ...] = (
    "raw_specs",
    "parseable",
    "compiled_wasm",
    "lifted_ir",
    "oracle_valid",
    "wasm_equiv_passed",
    "helper_exec_verified",
    "independent_semantic_verified",
    "independent_semantic_failed",
    "overlap_rejected",
    "token_len_rejected",
    "exact_duplicates",
    "paraphrases_admitted",
    "admitted_total",
    "admitted_translation_verified",
    "admitted_independent_semantic_verified",
)

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FN_SOLVE_RE = re.compile(
    r'pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+solve\s*\([^)]*\)\s*->\s*(?:i32|i64|f32)\s*\{'
)
_FN_HELPER_RE = re.compile(r"fn\s+helper0\s*\([^)]*\)\s*->\s*(?:i32|i64|f32)\s*\{")

DOMAINS: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    (
        "twopass_slice_stats",
        2,
        (
            "two-pass i32 slice: pass 1 computes mean/max/min/sum/median-proxy, pass 2 counts or sums elements meeting a condition vs pass-1 stat (0 if empty)",
            "two-pass u8 slice: pass 1 finds range or average byte, pass 2 counts deviations or accumulates clamped residuals (0 if empty)",
            "two-pass i32 slice: pass 1 computes threshold from first+last or max-min, pass 2 sums scaled distances (0 if empty)",
            "two-pass i32 slice: pass 1 counts positives/evens, pass 2 sums only elements above/below that count (0 if empty)",
            "two-pass u8 slice: pass 1 computes XOR checksum, pass 2 counts bytes matching checksum mask or parity",
        ),
    ),
    (
        "etl_filter_transform",
        2,
        (
            "i32 slice ETL: filter by range [lo, hi] or threshold, clamp/scale qualifying values, and accumulate total (0 if empty)",
            "u8 slice ETL: skip header or filter ASCII class/mask bytes, map with affine or XOR rule, and return checksum or count",
            "i32 slice ETL: strided scan (every 2nd or 3rd element), clip outliers to [lo, hi], and sum or return max",
            "i32 slice ETL: weighted reduction sum(a[i] * weight(i)) with conditional drop of negatives or sentinel values",
            "in-place u8/i32 slice normalization: clamp or mask elements in place and return count of modified elements",
        ),
    ),
    (
        "policy_tiered_guard",
        2,
        (
            "multi-rule fee/risk/priority scoring function using 2-4 arbitrary integer thresholds and bitflag overrides",
            "tiered bracket pricing or rebate calculation with explicit base rate, caps, and floor clamps",
            "access/eligibility policy engine combining bitmask flags, bounded shift penalties, and tier limits",
            "rate-limit/quota evaluator adjusting allowance by tier, burst flag, and minimum/maximum bounds",
            "multi-stage alert classifier returning severity code based on signed deltas, hysteresis bands, and override bits",
        ),
    ),
    (
        "nested_pair_window",
        2,
        (
            "nested i < j pair scan over i32/u8 slice counting inversions, pairs summing to target, or pairs within diff bound",
            "2D rectangular or triangular nested loop accumulating parity-filtered products, XORs, or min/max values",
            "3-element sliding window over i32/u8 slice counting strict peaks, valleys, monotonic triples, or max window sum",
            "longest contiguous run/streak scan (increasing, equal, nonzero, positive, or matching mask) over i32/u8 slice",
            "adjacent-pair transition scan over i32/u8 slice counting sign flips, bounded jumps, or cumulative abs diff",
        ),
    ),
    (
        "fixed_point_finance",
        1,
        (
            "basis-point (10000 denom) fee, tax, or yield computation with floor/ceil/trunc rounding and cap/floor",
            "fixed-point scaled currency split, surcharge, or progressive two/three-bracket tax in integer cents",
            "compound-step loop applying integer bps interest or depreciation over n periods with wrapping/clamping",
            "loan/escrow/margin check computing ratio thresholds, reserve shortfall, or capped payout in integer units",
            "inventory/ledger reconciliation combining unit price, volume discount tier, restocking fee, and minimum charge",
        ),
    ),
    (
        "bitwise_codec_hash",
        1,
        (
            "bitfield pack/unpack/merge across multiple i32 inputs with arbitrary hex or decimal masks and shifts",
            "rolling hash (FNV-style, DJB2-style, or polynomial mod prime) over u8/i32 slice with custom seed/multiplier",
            "popcount/clz/ctz/rotate bit-manipulation kernel for parity, leading-zero bucket, or bit-mask distance",
            "compact frame header encode/decode checking magic bits, flag masks, and bounded field extraction",
            "checksum mixing XOR, rotate, addition, and mask constants over a byte/i32 slice",
        ),
    ),
    (
        "iterative_math_state",
        1,
        (
            "integer GCD, LCM-proxy, coprime count, or Euclidean step count with zero/negative guards",
            "integer floor sqrt, floor log2, digit sum, base-k digit reversal, or palindrome test over non-negative i32",
            "bounded iterative recurrence (weighted Fibonacci, linear congruential step, Collatz step count capped at limit)",
            "modular exponentiation or modular product/sum loop with runtime modulus and zero guard",
            "triangular/alternating/step-filtered series sum or piecewise convergence counter",
        ),
    ),
    (
        "helper_composition",
        2,
        (
            "pure helper0(x) -> i32 called inside solve over an i32 slice loop to filter, map, or accumulate values",
            "slice summary helper0(ptr, len) -> i32 called once in solve, whose return value drives a second pass over the slice",
            "pure two-arg or three-arg policy/transform helper0(v, thr, cap) -> i32 invoked per element in solve",
            "pure scalar helper0(x) -> i32 called in solve with post-processing arithmetic (scale, clamp, or branch) using helper0's output",
            "pure predicate/score helper0(a, b) -> i32 called across adjacent pairs or sliding window in solve",
        ),
    ),
)

_SYSTEM_PROMPT = """\
You are a Rust-to-WebAssembly benchmark problem author.
Emit ONE valid JSON object (no markdown fences, no commentary) with exact keys:
{
  "prompt": "concise natural-language spec with exact arg names, rounding, empty->0, and every non-trivial constant written explicitly as a number",
  "paraphrase": "a distinct natural-language rephrasing preserving exact semantics and EVERY exact numeric constant from prompt",
  "param_types": ["i32", ...],
  "result_type": "i32",
  "has_memory": true or false,
  "rust_fn": "pub extern \\"C\\" fn solve(...) -> i32 { ... }",
  "helper_rust_fn": null or "fn helper0(...) -> i32 { ... }"
}
Strict rules:
- `#![no_std]` pure Rust, NO imports, NO std, NO heap, NO recursion, NO panics, NO unwrap, NO slices (&[i32]) — use raw pointers (`ptr: *const i32, len: i32` or `ptr: *const u8, len: i32` or `*mut`) with `unsafe { *ptr.add(i as usize) }`.
- Keep total params <= 4 and total local variables <= 4 so compiled Wasm fits cleanly in <= 128 IR tokens.
- Use `.wrapping_add`, `.wrapping_sub`, `.wrapping_mul` for integer arithmetic and guard `len <= 0` returning `0` and any divisor `== 0` returning `0`.
- Keep functions short (<= 30 lines), clean, single-purpose, and mathematically interesting (no trivial `a+b`).
- Every non-builtin integer constant used in `solve` (outside -1,0,1,2,3,4,8,10,16,32,100,255) MUST appear verbatim in BOTH `prompt` and `paraphrase`.
- For `helper_composition` ONLY: put a non-empty `fn helper0(...) -> i32` in `helper_rust_fn`, call `helper0(...)` from `solve`, and include a short number-free `Helper ...` role sentence inside both `prompt` and `paraphrase`. For all other domains set `"helper_rust_fn": null`.
- Use ONLY `result_type: "i32"` and `param_types` entries from `["i32"]` (pointers are `"i32"` in `param_types`).
"""

_FEWSHOT_EXAMPLES = """\
Example A (scalar policy with literal):
{"prompt": "Given signed i32 amount and flags, apply 175 bps fee truncated toward zero (0 if amount <= 0), double it if bit 2 of flags is set, and cap at 450.", "paraphrase": "For i32 (amount, flags), return 0 when amount <= 0; otherwise compute amount * 175 / 10000, double when (flags & 4) != 0, and clamp the result to at most 450.", "param_types": ["i32", "i32"], "result_type": "i32", "has_memory": false, "rust_fn": "pub extern \\"C\\" fn solve(amount: i32, flags: i32) -> i32 { if amount <= 0 { return 0; } let mut fee = amount.wrapping_mul(175) / 10000; if (flags & 4) != 0 { fee = fee.wrapping_mul(2); } if fee > 450 { 450 } else { fee } }", "helper_rust_fn": null}

Example B (helper_composition):
{"prompt": "Read-only i32 slice (ptr, len) with helper0(ptr,len)->i32: call helper0 and count elements strictly greater than its value (0 if empty). Helper returns mean truncated toward zero.", "paraphrase": "Given i32 slice (ptr, len) and helper0(ptr,len)->i32, count items above helper0(ptr, len) returning 0 if empty. Helper returns integer average rounded toward zero.", "param_types": ["i32", "i32"], "result_type": "i32", "has_memory": true, "rust_fn": "pub extern \\"C\\" fn solve(ptr: *const i32, len: i32) -> i32 { if len <= 0 { return 0; } let thr = helper0(ptr, len); let mut i = 0; let mut cnt = 0; while i < len { let v = unsafe { *ptr.add(i as usize) }; if v > thr { cnt = cnt.wrapping_add(1); } i = i.wrapping_add(1); } cnt }", "helper_rust_fn": "fn helper0(ptr: *const i32, len: i32) -> i32 { if len <= 0 { return 0; } let mut i = 0; let mut s = 0i32; while i < len { s = s.wrapping_add(unsafe { *ptr.add(i as usize) }); i = i.wrapping_add(1); } s / len }"}
"""


def _i32(v: int) -> int:
    u = int(v) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _trunc_div_i32(a: int, b: int) -> int:
    """Signed 32-bit integer division truncated toward zero (matches Rust/Wasm i32.div_s)."""
    a32, b32 = _i32(a), _i32(b)
    if b32 == 0:
        return 0
    q = abs(a32) // abs(b32)
    return _i32(-q if (a32 < 0) ^ (b32 < 0) else q)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unavailable"


def compute_cost_per_1k(invoiced_usd: float | None, admitted_count: int) -> dict[str, Any]:
    """Compute invoiced cost per 1,000 admitted examples; fail closed on zero output."""
    if admitted_count <= 0:
        raise ValueError("Cannot compute cost per 1,000 examples with 0 admitted examples")
    if invoiced_usd is None:
        return {
            "status": "unavailable",
            "invoiced_usd": None,
            "admitted_count": int(admitted_count),
            "cost_per_1k_usd": None,
        }
    return {
        "status": "ok",
        "invoiced_usd": float(invoiced_usd),
        "admitted_count": int(admitted_count),
        "cost_per_1k_usd": float(invoiced_usd) * 1000.0 / float(admitted_count),
    }


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower()).rstrip(".").strip()


def _ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+|[+\-*/%&|^<>=!]+", _norm(text))
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


_VOCAB_I32_CONSTS: dict[int, str] = {
    -1: "i32_const_-1",
    0: "i32_const_0",
    1: "i32_const_1",
    2: "i32_const_2",
    3: "i32_const_3",
    4: "i32_const_4",
    8: "i32_const_8",
    10: "i32_const_10",
    16: "i32_const_16",
    255: "i32_const_255",
}


def _emit_i32_const(val: int, out: list[str]) -> bool:
    """Emit a `105`-vocab token sequence pushing 32-bit signed constant `val`."""
    # Wrap to signed 32-bit
    val = ((val + (1 << 31)) % (1 << 32)) - (1 << 31)
    if val in _VOCAB_I32_CONSTS:
        out.append(_VOCAB_I32_CONSTS[val])
        return True
    # Common small integers, bitmasks, powers of 2
    direct_pairs: dict[int, list[str]] = {
        5: ["i32_const_4", "i32_const_1", "i32_add"],
        6: ["i32_const_4", "i32_const_2", "i32_add"],
        7: ["i32_const_8", "i32_const_-1", "i32_add"],
        9: ["i32_const_8", "i32_const_1", "i32_add"],
        11: ["i32_const_10", "i32_const_1", "i32_add"],
        12: ["i32_const_8", "i32_const_4", "i32_add"],
        13: ["i32_const_10", "i32_const_3", "i32_add"],
        14: ["i32_const_16", "i32_const_2", "i32_sub"],
        15: ["i32_const_16", "i32_const_1", "i32_sub"],
        17: ["i32_const_16", "i32_const_1", "i32_add"],
        18: ["i32_const_16", "i32_const_2", "i32_add"],
        20: ["i32_const_16", "i32_const_4", "i32_add"],
        24: ["i32_const_16", "i32_const_8", "i32_add"],
        26: ["i32_const_16", "i32_const_10", "i32_add"],
        30: ["i32_const_10", "i32_const_3", "i32_mul"],
        31: ["i32_const_16", "i32_const_2", "i32_mul", "i32_const_1", "i32_sub"],
        32: ["i32_const_16", "i32_const_2", "i32_mul"],
        40: ["i32_const_10", "i32_const_4", "i32_mul"],
        48: ["i32_const_16", "i32_const_3", "i32_mul"],
        63: ["i32_const_16", "i32_const_4", "i32_mul", "i32_const_1", "i32_sub"],
        64: ["i32_const_16", "i32_const_4", "i32_mul"],
        80: ["i32_const_10", "i32_const_8", "i32_mul"],
        100: ["i32_const_10", "i32_const_10", "i32_mul"],
        127: ["i32_const_16", "i32_const_8", "i32_mul", "i32_const_1", "i32_sub"],
        128: ["i32_const_16", "i32_const_8", "i32_mul"],
        256: ["i32_const_16", "i32_const_16", "i32_mul"],
        1000: ["i32_const_10", "i32_const_10", "i32_mul", "i32_const_10", "i32_mul"],
        -2: ["i32_const_0", "i32_const_2", "i32_sub"],
        -3: ["i32_const_0", "i32_const_3", "i32_sub"],
        -4: ["i32_const_0", "i32_const_4", "i32_sub"],
        -8: ["i32_const_0", "i32_const_8", "i32_sub"],
        -10: ["i32_const_0", "i32_const_10", "i32_sub"],
        -16: ["i32_const_0", "i32_const_16", "i32_sub"],
    }
    if val in direct_pairs:
        out.extend(direct_pairs[val])
        return True
    # Any x in [-100, 100]: decompose via nearest anchor
    for anchor, aname in (
        (16, "i32_const_16"),
        (10, "i32_const_10"),
        (8, "i32_const_8"),
        (4, "i32_const_4"),
        (0, "i32_const_0"),
        (255, "i32_const_255"),
    ):
        diff = val - anchor
        if diff in _VOCAB_I32_CONSTS:
            out.extend([aname, _VOCAB_I32_CONSTS[diff], "i32_add"])
            return True
    # Negative of representable positive small constant
    if val < 0 and (-val) in direct_pairs and len(direct_pairs[-val]) <= 3:
        out.append("i32_const_0")
        out.extend(direct_pairs[-val])
        out.append("i32_sub")
        return True
    return False


def _collect_used_locals(instrs: list[dict[str, Any]], n_params: int) -> list[int]:
    used: set[int] = set()

    def _walk(seq: list[dict[str, Any]]) -> None:
        for ins in seq:
            op = ins.get("op")
            if op in ("local_get", "local_set", "local_tee"):
                idx = int(ins["index"])
                if idx >= n_params:
                    used.add(idx)
            elif op in ("block", "loop"):
                _walk(ins.get("body", []))
            elif op == "if_else":
                _walk(ins.get("then_body", []))
                _walk(ins.get("else_body", []))

    _walk(instrs)
    return sorted(used)


def _remap_locals_in_body(instrs: list[dict[str, Any]], mapping: dict[int, int]) -> None:
    for ins in instrs:
        op = ins.get("op")
        if op in ("local_get", "local_set", "local_tee"):
            idx = int(ins["index"])
            if idx in mapping:
                ins["index"] = mapping[idx]
        elif op in ("block", "loop"):
            _remap_locals_in_body(ins.get("body", []), mapping)
        elif op == "if_else":
            _remap_locals_in_body(ins.get("then_body", []), mapping)
            _remap_locals_in_body(ins.get("else_body", []), mapping)


def _rewrite_llvm_while_pattern(
    body: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int | None]:
    """Recognize LLVM `rustc -Oz` top-level or nested block->loop(result i32)->exit-block lowering.

    Transforms:
      Block { body: [...pre..., Loop { result: Some(_), body: [Block { body: [...cond..., BrIf(0), LocalGet(acc), LocalSet(ret), Br(2)] }, ...step..., Br(0)] }, LocalSet(ret)] },
      LocalGet(ret), Return
    into canonical `loop_void <cond> if_void <step> br(1) end end LocalGet(acc) Return`
    (dropping redundant `ret` local and eliminating `block_void` + `br_if_2`), OR drops dead
    result from tail-`br 0` loops cleanly.
    """
    out = copy.deepcopy(body)

    # Top-level single-block loop idiom: [Block([...pre..., Loop(..., body=[Block(...br_if(0), get acc, set ret, br(2)), ...rest..., br(0)]), set ret]), get ret, return]
    if (
        len(out) == 3
        and out[0].get("op") == "block"
        and out[1].get("op") == "local_get"
        and out[2].get("op") == "return"
    ):
        blk_body = list(out[0].get("body") or [])
        ret_idx = int(out[1]["index"])
        if (
            len(blk_body) >= 2
            and blk_body[-1].get("op") == "local_set"
            and int(blk_body[-1]["index"]) == ret_idx
            and blk_body[-2].get("op") == "loop"
        ):
            pre = blk_body[:-2]
            lp = blk_body[-2]
            lbody = list(lp.get("body") or [])
            if (
                len(lbody) >= 3
                and lbody[0].get("op") == "block"
                and lbody[-1] == {"op": "br", "depth": 0}
            ):
                exit_blk = list(lbody[0].get("body") or [])
                # Check suffix: br_if(0), local_get(acc), local_set(ret_idx), br(2)
                if (
                    len(exit_blk) >= 5
                    and exit_blk[-1] == {"op": "br", "depth": 2}
                    and exit_blk[-2] == {"op": "local_set", "index": ret_idx}
                    and exit_blk[-3].get("op") == "local_get"
                    and exit_blk[-4] == {"op": "br_if", "depth": 0}
                ):
                    acc_idx = int(exit_blk[-3]["index"])
                    cond = exit_blk[:-4]
                    rest = lbody[1:-1]
                    # Only unwrap directly when `rest` has no `br` targeting outer Block (depth >= 1 at rest)
                    # and `ret_idx` is not read inside `rest` or `pre`.
                    ret_str = json.dumps({"index": ret_idx, "op": "local_get"})
                    if ret_str not in json.dumps(pre) and ret_str not in json.dumps(rest):
                        has_outer_br = any(
                            ins.get("op") in ("br", "br_if") and int(ins.get("depth", 0)) >= 1
                            for ins in rest
                        )
                        if not has_outer_br:
                            can_unwrap_inner = not any(
                                ins.get("op") in ("block", "loop", "if_else") for ins in rest
                            )
                            if can_unwrap_inner:
                                canon_loop = {
                                    "op": "loop",
                                    "result": None,
                                    "body": [
                                        *cond,
                                        {
                                            "op": "if_else",
                                            "result": None,
                                            "then_body": [*rest, {"op": "br", "depth": 1}],
                                            "else_body": [],
                                        },
                                    ],
                                }
                                return [
                                    *pre,
                                    canon_loop,
                                    {"op": "local_get", "index": acc_idx},
                                    {"op": "return"},
                                ], None

    def _clean_loops(seq: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        i = 0
        while i < len(seq):
            ins = seq[i]
            op = ins.get("op")
            if op == "block":
                ins["body"] = _clean_loops(ins.get("body", []))
                cleaned.append(ins)
            elif op == "if_else":
                ins["then_body"] = _clean_loops(ins.get("then_body", []))
                ins["else_body"] = _clean_loops(ins.get("else_body", []))
                cleaned.append(ins)
            elif op == "loop":
                lbody = _clean_loops(ins.get("body", []))
                # Unreachable after `br 0` -> convert result-bearing Loop to `loop_void`
                if (
                    ins.get("result") is not None
                    and lbody
                    and lbody[-1] == {"op": "br", "depth": 0}
                    and i + 1 < len(seq)
                    and seq[i + 1].get("op") in ("local_set", "drop")
                ):
                    ins["result"] = None
                    ins["body"] = lbody
                    cleaned.append(ins)
                    i += 2  # skip unreachable local_set/drop after infinite loop
                    continue
                ins["body"] = lbody
                cleaned.append(ins)
            else:
                cleaned.append(ins)
            i += 1
        return cleaned

    return _clean_loops(out), None


def _emit_i32_v5(val: int, out: list[str], i32_lits: list[int]) -> bool:
    """Emit a `172`-vocab token sequence for signed i32 `val` using builtins or `i32_lit_k`."""
    w = _i32(val)
    if _emit_i32_const(w, out):
        return True
    for idx, lv in enumerate(i32_lits):
        if _i32(lv) == w:
            out.append(f"i32_lit_{idx}")
            return True
    # Try simple builtin sum/diff/mul fallback only when prompt has no slot (rare).
    return False


def _ir_body_to_v5_tokens(
    instrs: list[dict[str, Any]],
    out: list[str],
    i32_lits: list[int],
    i64_lits: list[int],
) -> bool:
    """Recursively convert Program IR v2 body into Macro-IR v5 token names (with literal slots)."""
    v5_map = _v5_name_to_id()
    for ins in instrs:
        op = str(ins.get("op"))
        if op in ("local_get", "local_set"):
            name = f"{op}_{int(ins['index'])}"
        elif op == "local_tee":
            idx = int(ins["index"])
            s_name, g_name = f"local_set_{idx}", f"local_get_{idx}"
            if s_name not in v5_map or g_name not in v5_map:
                return False
            out.extend([s_name, g_name])
            continue
        elif op == "i32_const":
            if not _emit_i32_v5(int(ins["value"]), out, i32_lits):
                return False
            continue
        elif op == "i64_const":
            val = int(ins["value"])
            if val in (0, 1):
                name = f"i64_const_{val}"
            elif any(int(lv) == val for lv in i64_lits):
                slot = next(idx for idx, lv in enumerate(i64_lits) if int(lv) == val)
                name = f"i64_lit_{slot}"
            elif _emit_i32_v5(val, out, i32_lits):
                out.append("i64_extend_i32_s")
                continue
            else:
                return False
        elif op == "f32_const":
            fv = float(ins["value"])
            if fv == 0.0:
                name = "f32_const_0"
            elif fv == 1.0:
                name = "f32_const_1"
            elif abs(fv - round(fv)) < 1e-6 and _emit_i32_v5(round(fv), out, i32_lits):
                out.append("f32_convert_i32_s")
                continue
            else:
                return False
        elif op in ("i32_load", "i32_store"):
            off = int(ins.get("offset", 0))
            if off not in (0, 4, 8, 12):
                return False
            name = f"{op}_{off}"
        elif op in ("i32_load8_u", "i32_store8", "i64_load", "i64_store"):
            off = int(ins.get("offset", 0))
            if off != 0:
                return False
            name = f"{op}_0"
        elif op in ("br_if", "br"):
            d = int(ins["depth"])
            if op == "br":
                if d not in (0, 1, 2):
                    return False
                out.extend(["i32_const_1", f"br_if_{d}"])
                continue
            name = f"br_if_{d}"
        elif op in ("call_import", "call_local"):
            idx = int(ins["index"])
            if idx != 0 and idx != 1:
                return False
            name = f"{op}_{idx}"
        elif op == "block":
            res = ins.get("result") or "void"
            opener = f"block_{res}"
            if opener not in v5_map:
                return False
            out.append(opener)
            if not _ir_body_to_v5_tokens(list(ins.get("body") or []), out, i32_lits, i64_lits):
                return False
            out.append("end")
            continue
        elif op == "loop":
            res = ins.get("result") or "void"
            if res != "void":
                return False
            out.append("loop_void")
            if not _ir_body_to_v5_tokens(list(ins.get("body") or []), out, i32_lits, i64_lits):
                return False
            out.append("end")
            continue
        elif op == "if_else":
            res = ins.get("result") or "void"
            opener = f"if_{res}"
            if opener not in v5_map:
                return False
            out.append(opener)
            if not _ir_body_to_v5_tokens(list(ins.get("then_body") or []), out, i32_lits, i64_lits):
                return False
            eb = list(ins.get("else_body") or [])
            if eb:
                out.append("else")
                if not _ir_body_to_v5_tokens(eb, out, i32_lits, i64_lits):
                    return False
            out.append("end")
            continue
        else:
            name = op
        if name not in v5_map:
            return False
        out.append(name)
    return True


def _canonicalize_v5_module(
    mod: dict[str, Any],
    i32_lits: list[int],
    i64_lits: list[int],
) -> tuple[list[str], list[str], int | None] | None:
    v5_map = _v5_name_to_id()
    func = mod["func"]
    sig = func["sig"]
    params = list(sig.get("params") or [])
    results = list(sig.get("results") or [])
    if len(results) != 1 or results[0] != "i32":
        return None
    if len(params) > 4:
        return None
    orig_locals = list(func.get("locals") or [])
    rewritten, _ = _rewrite_llvm_while_pattern(copy.deepcopy(func["body"]))
    for cand_body in (rewritten, copy.deepcopy(func["body"])):
        used = _collect_used_locals(cand_body, len(params))
        if len(params) + len(used) > 6:
            continue
        mapping = {old_idx: len(params) + i for i, old_idx in enumerate(used)}
        if any(old_idx != new_idx for old_idx, new_idx in mapping.items()):
            _remap_locals_in_body(cand_body, mapping)
        compact_locals = [
            orig_locals[old_idx - len(params)]
            if (old_idx - len(params)) < len(orig_locals)
            else "i32"
            for old_idx in used
        ]
        toks: list[str] = []
        if not _ir_body_to_v5_tokens(cand_body, toks, i32_lits, i64_lits):
            continue
        if not toks or toks[-1] != "return":
            toks.append("return")
        if not (2 <= len(toks) <= MAX_SEQ_LEN):
            continue
        mem_pages = 1 if mod.get("memory_pages") is not None else None
        try:
            from macro_ir_codec import compress_to_macro_tokens

            folded = compress_to_macro_tokens(
                toks,
                param_types=params,
                locs=compact_locals,
                has_memory=mem_pages is not None,
            )
            if folded and len(folded) <= len(toks):
                toks = folded
        except Exception:
            pass
        if all(t in v5_map for t in toks) and 2 <= len(toks) <= MAX_SEQ_LEN:
            return toks, compact_locals, mem_pages
    return None


def _pack_guarded_i32(vals: Sequence[int]) -> tuple[int, str]:
    raw = b"".join(struct.pack("<i", _i32(v)) for v in vals).hex()
    return 8, GUARD_PREFIX_HEX + raw + GUARD_SUFFIX_HEX


def _pack_guarded_u8(vals: Sequence[int]) -> tuple[int, str]:
    raw = bytes(int(v) & 0xFF for v in vals).hex()
    return 8, GUARD_PREFIX_HEX + raw + GUARD_SUFFIX_HEX


def _build_probe_cases(
    param_types: list[str],
    *,
    has_memory: bool,
    rust_fn: str,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    uses_u8 = "*const u8" in rust_fn or "*mut u8" in rust_fn
    if has_memory and len(param_types) >= 2:
        cases: list[dict[str, Any]] = []
        slices: list[list[int]] = [
            [],
            [rng.randint(1, 20)],
            [rng.randint(-10, 40) for _ in range(4)]
            if not uses_u8
            else [rng.randint(0, 127) for _ in range(5)],
            [rng.randint(-5, 25) for _ in range(6)]
            if not uses_u8
            else [rng.randint(32, 122) for _ in range(6)],
            [rng.randint(0, 15) for _ in range(5)]
            if not uses_u8
            else [rng.randint(0, 255) for _ in range(4)],
            [5, 5, 5] if not uses_u8 else [65, 65, 65],
        ]
        for s in slices:
            ptr, mh = _pack_guarded_u8(s) if uses_u8 else _pack_guarded_i32(s)
            extra = [rng.randint(-5, 20) for _ in range(len(param_types) - 2)]
            cases.append({"args": [ptr, len(s), *extra], "memory_hex": mh})
        return cases
    pools = (
        [0, 1, 5, 12, 25, 100, 10000],
        [-4, 0, 3, 7, 15, 42, 50000],
        [1, 2, 4, 8, 17, 250, 100000],
    )
    out: list[dict[str, Any]] = []
    for ci in range(7):
        args = [pools[(ci + pi) % len(pools)][(ci * 2 + pi) % 7] for pi in range(len(param_types))]
        out.append({"args": args})
    return out


def _oracle_decode_v5(
    oracle: Any,
    toks: list[str],
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str],
    allow_memory: bool,
    memory_pages: int | None,
    helpers: list[dict[str, Any]],
    i32_lits: list[int],
    i64_lits: list[int],
) -> dict[str, Any] | None:
    assert oracle._proc.stdin is not None and oracle._proc.stdout is not None
    req: dict[str, Any] = {
        "mode": "typed_wasm",
        "param_types": param_types,
        "result_type": result_type,
        "num_locals": len(locs),
        "locals": locs,
        "allow_memory": allow_memory,
        "max_body_tokens": MAX_SEQ_LEN,
        "max_control_depth": 6,
        "imports": [],
        "helpers": [
            {"params": list(h["sig"]["params"]), "results": list(h["sig"]["results"])}
            if isinstance(h.get("sig"), dict)
            else h
            for h in helpers
        ],
        "prefix_names": toks,
        "decode": True,
    }
    if memory_pages is not None:
        req["memory_pages"] = int(memory_pages)
    if i32_lits:
        req["i32_lits"] = list(i32_lits)
    if i64_lits:
        req["i64_lits"] = list(i64_lits)
    oracle._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
    oracle._proc.stdin.flush()
    resp = json.loads(oracle._proc.stdout.readline())
    if not resp.get("ok"):
        return None
    res = resp.get("result") or resp
    mod = res.get("module")
    if not isinstance(mod, dict):
        return None
    if helpers:
        mod["helpers"] = copy.deepcopy(helpers)
    if memory_pages is not None:
        mod["memory_pages"] = int(memory_pages)
    return mod


def _rewrite_import0_to_local0(body: list[dict[str, Any]]) -> None:
    """Recursively rewrite `call_import 0` to `call_local 0` for linked helper IR."""
    for insn in body:
        if insn.get("op") == "call_import" and int(insn.get("index", -1)) == 0:
            insn["op"] = "call_local"
        for k in ("body", "then_body", "else_body"):
            sub = insn.get(k)
            if isinstance(sub, list):
                _rewrite_import0_to_local0(sub)


def _extract_helper0_decl(helper_fn: str) -> str | None:
    """Extract `fn helper0(...) -> T;` signature line for separate extern compilation."""
    m = re.search(r"fn\s+helper0\s*\([^)]*\)\s*->\s*(?:i32|i64|f32)", helper_fn)
    if not m:
        return None
    return m.group(0) + ";"


def _match_independent_semantic_oracle(
    spec: dict[str, Any],
    *,
    prompt: str,
    ptypes: Sequence[str],
    allow_mem: bool,
    has_helper: bool,
    is_mut: bool,
    uses_u8: bool,
) -> tuple[str, list[dict[str, Any]]] | None:
    """Return `(oracle_name, expected_cases)` derived purely from prompt/contract, never `rust_fn`.

    Each case has `{"args": [...], "expect": int, "memory_hex": str | None, "expect_memory_hex": str | None}`.
    Returns `None` when no independent semantic oracle applies (so the row stays `translation_verified`).
    """
    if has_helper:
        return None

    contract = spec.get("semantic_contract")
    if isinstance(contract, dict):
        kind = str(contract.get("kind") or "")
        if kind == "scalar_affine_poly" and not allow_mem:
            op = str(contract.get("op") or "")
            if op == "xy_plus_c" and len(ptypes) == 2:
                c = int(contract["c"])
                pts = [(0, 0), (1, 1), (-1, 5), (-7, -3), (100, -12), (32767, 2), (50000, 50000)]
                return (
                    "scalar_affine_poly_i32",
                    [
                        {
                            "args": [x, y],
                            "expect": _i32(_i32(x * y) + c),
                            "memory_hex": None,
                            "expect_memory_hex": None,
                        }
                        for x, y in pts
                    ],
                )
            if op == "ax_plus_b" and len(ptypes) == 1:
                a = int(contract["a"])
                b = int(contract["b"])
                pts1 = [0, 1, -1, 7, -19, 1000, 100_000_000]
                return (
                    "scalar_affine_poly_i32",
                    [
                        {
                            "args": [x],
                            "expect": _i32(_i32(a * x) + b),
                            "memory_hex": None,
                            "expect_memory_hex": None,
                        }
                        for x in pts1
                    ],
                )
        if kind == "bps_clamped_fee" and not allow_mem and len(ptypes) in (1, 2):
            bps = int(contract["bps"])
            denom = int(contract.get("denom", 10000))
            double_mask = (
                int(contract["double_mask"]) if contract.get("double_mask") is not None else None
            )
            cap_val = int(contract["cap"]) if contract.get("cap") is not None else None
            floor_val = int(contract["floor"]) if contract.get("floor") is not None else None
            return (
                "scalar_bps_clamped_fee_i32",
                _build_bps_fee_oracle_cases(
                    num_params=len(ptypes),
                    bps=bps,
                    denom=denom,
                    double_mask=double_mask,
                    cap_val=cap_val,
                    floor_val=floor_val,
                ),
            )
        if (
            kind == "slice_threshold_agg"
            and allow_mem
            and not is_mut
            and not uses_u8
            and len(ptypes) == 2
        ):
            op = str(contract["op"])
            cmp_op = str(contract["cmp"])
            thr = int(contract["threshold"])
            if op in ("sum", "count") and cmp_op in (">", ">=", "<", "<=", "=="):
                return (
                    "slice_threshold_agg_i32",
                    _build_slice_threshold_oracle_cases(op=op, cmp_op=cmp_op, threshold=thr),
                )

    pl = prompt.lower()

    # Pattern 1: pure scalar affine/polynomial (`x * y +/- c` or `a * x +/- b`)
    _complex_scalar_guard = (
        "clamp",
        "cap",
        "if ",
        "when ",
        "bit ",
        "flag",
        "/",
        "%",
        "shift",
        "xor",
        "^",
        "&",
        "|",
        "max",
        "min",
        "loop",
        "abs",
        "bps",
    )
    if not allow_mem and not any(tok in pl for tok in _complex_scalar_guard):
        if len(ptypes) == 2:
            m_xy = re.search(r"\b([a-z])\s*\*\s*([a-z])\s*([+-])\s*(\d+)\b", pl)
            if m_xy and m_xy.group(1) != m_xy.group(2):
                sign = 1 if m_xy.group(3) == "+" else -1
                c = sign * int(m_xy.group(4))
                pts = [(0, 0), (1, 1), (-1, 5), (-7, -3), (100, -12), (32767, 2), (50000, 50000)]
                return (
                    "scalar_affine_poly_i32",
                    [
                        {
                            "args": [x, y],
                            "expect": _i32(_i32(x * y) + c),
                            "memory_hex": None,
                            "expect_memory_hex": None,
                        }
                        for x, y in pts
                    ],
                )
        elif len(ptypes) == 1:
            m_ax = re.search(r"\b(?:(\d+)\s*\*\s*x|x\s*\*\s*(\d+))\s*([+-])\s*(\d+)\b", pl)
            if m_ax:
                a = int(m_ax.group(1) or m_ax.group(2))
                sign = 1 if m_ax.group(3) == "+" else -1
                b = sign * int(m_ax.group(4))
                pts1 = [0, 1, -1, 7, -19, 1000, 100_000_000]
                return (
                    "scalar_affine_poly_i32",
                    [
                        {
                            "args": [x],
                            "expect": _i32(_i32(a * x) + b),
                            "memory_hex": None,
                            "expect_memory_hex": None,
                        }
                        for x in pts1
                    ],
                )

    # Pattern 2: scalar basis-point clamped fee rule (`amount * bps / 10000`, optional flag double, cap)
    if not allow_mem and len(ptypes) == 2 and ("amount <= 0" in pl):
        bps_m = re.search(r"(\d+)\s*bps\s*fee", pl) or re.search(
            r"amount\s*\*\s*(\d+)\s*/\s*10000", pl
        )
        cap_m = re.search(r"(?:cap(?:ped)?\s+at|at\s+most)\s+(\d+)", pl)
        if bps_m and cap_m:
            bps = int(bps_m.group(1))
            cap_val = int(cap_m.group(1))
            prompt_double_mask: int | None = None
            m_bit = re.search(r"double[^.,;]*bit\s+(\d+)\s+of\s+flags", pl)
            m_mask = re.search(r"double[^.,;]*\(\s*flags\s*&\s*(\d+)\s*\)\s*!=\s*0", pl)
            if m_bit:
                prompt_double_mask = 1 << int(m_bit.group(1))
            elif m_mask:
                prompt_double_mask = int(m_mask.group(1))
            if prompt_double_mask is not None:
                return (
                    "scalar_bps_clamped_fee_i32",
                    _build_bps_fee_oracle_cases(
                        num_params=2,
                        bps=bps,
                        denom=10000,
                        double_mask=prompt_double_mask,
                        cap_val=cap_val,
                        floor_val=None,
                    ),
                )

    # Pattern 3: read-only i32 slice threshold sum/count (`0 if empty`)
    _complex_slice_guard = (
        "two-pass",
        "pass 2",
        "helper",
        "mean",
        "average",
        "median",
        "xor",
        "clamp",
        "scale",
        "weight",
        "strided",
        "every 2nd",
        "every 3rd",
        "in-place",
        "modify",
        "normalize",
        "nested",
        "window",
        "adjacent",
        "run",
        "streak",
    )
    if (
        allow_mem
        and not is_mut
        and not uses_u8
        and len(ptypes) == 2
        and "i32 slice" in pl
        and "empty" in pl
        and not any(tok in pl for tok in _complex_slice_guard)
    ):
        m_sl = re.search(
            r"\b(sum|count)\b[^.,;]*?\b(?:elements|values|items)\b\s*"
            r"(strictly greater than|greater than or equal to|strictly less than|less than or equal to|>=|<=|>|<|==)\s*"
            r"(-?\d+)",
            pl,
        )
        if m_sl:
            op_map = {
                "strictly greater than": ">",
                "greater than or equal to": ">=",
                "strictly less than": "<",
                "less than or equal to": "<=",
                ">": ">",
                ">=": ">=",
                "<": "<",
                "<=": "<=",
                "==": "==",
            }
            return (
                "slice_threshold_agg_i32",
                _build_slice_threshold_oracle_cases(
                    op=m_sl.group(1),
                    cmp_op=op_map[m_sl.group(2)],
                    threshold=int(m_sl.group(3)),
                ),
            )

    return None


def _build_bps_fee_oracle_cases(
    *,
    num_params: int,
    bps: int,
    denom: int,
    double_mask: int | None,
    cap_val: int | None,
    floor_val: int | None,
) -> list[dict[str, Any]]:
    mask = double_mask if double_mask is not None else 0
    raw_inputs: list[tuple[int, int]] = [
        (-500, 0),
        (0, 0),
        (0, mask),
        (1, 0),
        (100, 0),
        (10000, 0),
        (10000, mask),
        (500000, 0),
        (500000, mask),
    ]
    cases: list[dict[str, Any]] = []
    for amount, flags in raw_inputs:
        if amount <= 0:
            exp = 0
        else:
            fee = _trunc_div_i32(_i32(amount * bps), denom)
            if double_mask is not None and (flags & double_mask) != 0:
                fee = _i32(fee * 2)
            if floor_val is not None and fee < floor_val:
                fee = floor_val
            if cap_val is not None and fee > cap_val:
                fee = cap_val
            exp = _i32(fee)
        args = [amount] if num_params == 1 else [amount, flags]
        cases.append({"args": args, "expect": exp, "memory_hex": None, "expect_memory_hex": None})
    return cases


def _build_slice_threshold_oracle_cases(
    *,
    op: str,
    cmp_op: str,
    threshold: int,
) -> list[dict[str, Any]]:
    cmp_fns: dict[str, Callable[[int, int], bool]] = {
        ">": lambda v, t: v > t,
        ">=": lambda v, t: v >= t,
        "<": lambda v, t: v < t,
        "<=": lambda v, t: v <= t,
        "==": lambda v, t: v == t,
    }
    pred = cmp_fns[cmp_op]
    test_slices: list[tuple[list[int], int | None]] = [
        ([], 0),
        ([], -1),
        ([threshold], 1),
        ([threshold - 1, threshold, threshold + 1], 3),
        ([-100, threshold, threshold + 5, 1000], 4),
        ([threshold + 1, threshold + 1, threshold + 1], 3),
    ]
    cases: list[dict[str, Any]] = []
    for vals, explicit_len in test_slices:
        ptr, mh = _pack_guarded_i32(vals)
        length = len(vals) if explicit_len is None else explicit_len
        if length <= 0:
            exp = 0
        else:
            acc = 0
            for v in vals[:length]:
                if pred(_i32(v), _i32(threshold)):
                    acc = _i32(acc + (1 if op == "count" else _i32(v)))
            exp = acc
        cases.append(
            {
                "args": [ptr, length],
                "expect": exp,
                "memory_hex": mh,
                "expect_memory_hex": mh.lower(),
            }
        )
    return cases


def _compile_and_lift_one_detailed(spec: dict[str, Any]) -> dict[str, Any]:
    """Compile one `#![no_std]` Rust spec -> `.wasm` -> Macro-IR v5 -> explicit staged verification."""
    from vectorcompiler import canonical_sig_id
    from vectorcompiler.client import ManifoldClient
    from vectorcompiler.helper_library import inspect_helper_execution
    from vectorcompiler.mask import MaskOracle

    fam = str(spec.get("family") or "v10_diverse")
    spec_id = str(spec.get("id") or spec.get("prompt_id") or "")
    stages: dict[str, bool] = {
        "parseable": False,
        "compiled_wasm": False,
        "lifted_ir": False,
        "oracle_valid": False,
        "wasm_equiv_passed": False,
        "helper_exec_verified": False,
        "independent_semantic_verified": False,
        "independent_semantic_failed": False,
    }

    def _reject(stage: str, *, semantic_oracle_name: str | None = None) -> dict[str, Any]:
        return {
            "id": spec_id,
            "family": fam,
            "stages": stages,
            "reject_stage": stage,
            "verification_tier": None,
            "semantic_oracle": semantic_oracle_name,
            "rows": [],
        }

    v5_map = _v5_name_to_id()
    rust_fn = str(spec.get("rust_fn") or "").strip()
    helper_fn = spec.get("helper_rust_fn")
    prompt = str(spec.get("prompt") or "").strip()
    paraphrase = str(spec.get("paraphrase") or "").strip()
    if not rust_fn or not prompt or not _FN_SOLVE_RE.search(rust_fn):
        return _reject("parseable")
    if helper_fn:
        helper_fn = str(helper_fn).strip()
        if not _FN_HELPER_RE.search(helper_fn) or "helper0(" not in rust_fn:
            return _reject("parseable")
    if "std::" in rust_fn or (helper_fn and "std::" in helper_fn):
        return _reject("parseable")
    if "println" in rust_fn or "panic!" in rust_fn:
        return _reject("parseable")
    h_decl: str | None = None
    if helper_fn:
        h_decl = _extract_helper0_decl(helper_fn)
        if not h_decl:
            return _reject("parseable")
    stages["parseable"] = True

    header = (
        "#![no_std]\n"
        "#![allow(unused_unsafe, dead_code, unused_mut)]\n"
        "use core::panic::PanicInfo;\n"
        "#[panic_handler] fn panic(_info: &PanicInfo) -> ! { loop {} }\n"
    )
    if "#[unsafe(no_mangle)]" not in rust_fn and "#[no_mangle]" not in rust_fn:
        solve_export = "#[unsafe(no_mangle)]\n" + rust_fn
    else:
        solve_export = rust_fn

    i32_lits, i64_lits = extract_prompt_literals(prompt)
    has_mem = (
        bool(spec.get("has_memory"))
        or ("*const" in rust_fn)
        or ("*mut" in rust_fn)
        or bool(helper_fn and ("*const" in helper_fn or "*mut" in helper_fn))
    )

    def _rustc(rs_path: Path, wasm_path: Path, *, allow_undefined: bool = False) -> bool:
        cmd = [
            "rustc",
            "--target",
            "wasm32-unknown-unknown",
            "--crate-type=cdylib",
            "-C",
            "opt-level=z",
            "-C",
            "panic=abort",
            "-C",
            "link-arg=-zstack-size=4096",
            "-A",
            "warnings",
        ]
        if allow_undefined:
            cmd.extend(["-C", "link-arg=--allow-undefined"])
        cmd.extend([str(rs_path), "-o", str(wasm_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        return proc.returncode == 0 and wasm_path.is_file()

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        wasm_p = td / "cand.wasm"
        rs_p = td / "cand.rs"
        if helper_fn:
            assert h_decl is not None
            rs_p.write_text(f"{header}\n{helper_fn}\n\n{solve_export}\n", encoding="utf-8")
            if not _rustc(rs_p, wasm_p):
                return _reject("compiled_wasm")
            h_rs, h_wasm = td / "h.rs", td / "h.wasm"
            h_pub = re.sub(
                r"^(?:#\[[^\]]+\]\s*)*fn\s+helper0",
                '#[unsafe(no_mangle)]\npub extern "C" fn helper0',
                helper_fn,
            )
            h_rs.write_text(f"{header}\n{h_pub}\n", encoding="utf-8")
            s_rs, s_wasm = td / "s.rs", td / "s.wasm"
            s_body_src = f'{header}\nextern "C" {{ {h_decl} }}\n{solve_export}\n'
            s_rs.write_text(s_body_src, encoding="utf-8")
            if not _rustc(h_rs, h_wasm):
                return _reject("compiled_wasm")
            if not _rustc(s_rs, s_wasm, allow_undefined=True):
                m_sig = _FN_SOLVE_RE.search(solve_export)
                if not m_sig:
                    return _reject("compiled_wasm")
                wrap_src = (
                    f'{header}\nextern "C" {{ {h_decl} }}\n'
                    f"{solve_export[: m_sig.end()]} unsafe {{ {solve_export[m_sig.end() : -1]} }} }}\n"
                )
                s_rs.write_text(wrap_src, encoding="utf-8")
                if not _rustc(s_rs, s_wasm, allow_undefined=True):
                    return _reject("compiled_wasm")
        else:
            rs_p.write_text(f"{header}\n{solve_export}\n", encoding="utf-8")
            if not _rustc(rs_p, wasm_p):
                return _reject("compiled_wasm")
        stages["compiled_wasm"] = True

        with ManifoldClient() as mc, MaskOracle(mode="typed_wasm") as oracle:
            try:
                if helper_fn:
                    h_sup = mc.superopt(wasm_path=str(td / "h.wasm"), export="helper0", prove=False)
                    s_sup = mc.call_tool(
                        "manifold_superopt",
                        {
                            "wasm_path": str(td / "s.wasm"),
                            "export": "solve",
                            "prove": False,
                            "verify_probes": False,
                        },
                    )
                    h_mod = h_sup["module"]
                    lifted = s_sup["module"]
                    imps = list(lifted.get("imports") or [])
                    if len(imps) != 1 or imps[0].get("name") != "helper0":
                        return _reject("lifted_ir")
                    _rewrite_import0_to_local0(list(lifted["func"]["body"]))
                    lifted["imports"] = []
                    lifted["helpers"] = [h_mod["func"]]
                else:
                    sup = mc.superopt(wasm_path=str(wasm_p), export="solve", prove=False)
                    lifted = sup["module"]
            except Exception:
                return _reject("lifted_ir")
            if not isinstance(lifted, dict) or lifted.get("imports"):
                return _reject("lifted_ir")
            helpers = list(lifted.get("helpers") or [])
            if bool(helper_fn) != bool(helpers):
                return _reject("lifted_ir")
            if len(helpers) > 1:
                return _reject("lifted_ir")
            if has_mem and lifted.get("memory_pages") is None:
                lifted["memory_pages"] = 1
            canon = _canonicalize_v5_module(lifted, i32_lits, i64_lits)
            if canon is None:
                return _reject("lifted_ir")
            stages["lifted_ir"] = True
            toks, locs, mem_pages = canon
            sig = lifted["func"]["sig"]
            ptypes = [str(x) for x in sig["params"]]
            rtype = str(sig["results"][0])
            allow_mem = mem_pages is not None

            ir_mod = _oracle_decode_v5(
                oracle,
                toks,
                param_types=ptypes,
                result_type=rtype,
                locs=locs,
                allow_memory=allow_mem,
                memory_pages=mem_pages,
                helpers=helpers,
                i32_lits=i32_lits,
                i64_lits=i64_lits,
            )
            if ir_mod is None:
                return _reject("oracle_valid")
            stages["oracle_valid"] = True

            seed_val = hash(str(spec.get("id") or prompt)) & 0xFFFFFFFF
            probes = _build_probe_cases(
                ptypes, has_memory=allow_mem, rust_fn=rust_fn, seed=seed_val
            )
            verified_cases: list[dict[str, Any]] = []
            distinct_outs: set[int] = set()
            is_mut = "*mut" in rust_fn
            uses_u8 = "*const u8" in rust_fn or "*mut u8" in rust_fn
            for pcase in probes:
                try:
                    r_raw = mc.run(
                        wasm_path=str(wasm_p),
                        export="solve",
                        args=[int(a) for a in pcase["args"]],
                        memory_hex=pcase.get("memory_hex") or "00",
                        read_memory_len=(len(pcase["memory_hex"]) // 2)
                        if pcase.get("memory_hex")
                        else None,
                        fuel=100_000,
                    )
                    r_ir = mc.run(
                        ir=ir_mod,
                        args=[int(a) for a in pcase["args"]],
                        memory_hex=pcase.get("memory_hex"),
                        read_memory_len=(len(pcase["memory_hex"]) // 2)
                        if pcase.get("memory_hex")
                        else None,
                        fuel=100_000,
                    )
                except Exception:
                    return _reject("wasm_equiv_passed")
                if not r_raw.get("ok") or r_raw.get("trapped"):
                    return _reject("wasm_equiv_passed")
                if not r_ir.get("ok") or r_ir.get("trapped"):
                    return _reject("wasm_equiv_passed")
                raw_v = r_raw.get("result_i32")
                ir_v = r_ir.get("result_i32")
                if raw_v is None or raw_v != ir_v:
                    return _reject("wasm_equiv_passed")
                if pcase.get("memory_hex"):
                    m_raw = str(r_raw.get("memory_out_hex") or "").lower()
                    m_ir = str(r_ir.get("memory_out_hex") or "").lower()
                    # Require observable memory results on both sides when memory is present.
                    if not m_raw or not m_ir or m_raw != m_ir:
                        return _reject("wasm_equiv_passed")
                    if not is_mut and m_ir != str(pcase["memory_hex"]).lower():
                        return _reject("wasm_equiv_passed")
                distinct_outs.add(int(ir_v))
                vc: dict[str, Any] = {
                    "args": [{"type": "i32", "value": _i32(a)} for a in pcase["args"]],
                    "expect": {"type": "i32", "value": _i32(ir_v)},
                }
                if pcase.get("memory_hex"):
                    vc["memory_hex"] = pcase["memory_hex"]
                verified_cases.append(vc)
            if len(distinct_outs) < 2:
                return _reject("wasm_equiv_passed")
            stages["wasm_equiv_passed"] = True

            if helper_fn and helpers:
                plain_cases = [
                    {
                        "args": [int(a["value"]) for a in c["args"]],
                        "expect": int(c["expect"]["value"]),
                        **({"memory_hex": c["memory_hex"]} if c.get("memory_hex") else {}),
                    }
                    for c in verified_cases
                ]
                exec_info = inspect_helper_execution(
                    mc,
                    ir_mod,
                    plain_cases,
                    helper_func_index=0,
                    fuel=100_000,
                    check_output_sensitivity=True,
                    require_orig_pass=True,
                )
                if (
                    exec_info.get("execution_status")
                    not in (
                        "executed_all_cases",
                        "executed_some_cases",
                    )
                    or exec_info.get("output_sensitivity") != "output_sensitive"
                ):
                    return _reject("helper_exec_verified")
                stages["helper_exec_verified"] = True

            # Independent semantic verification (derived strictly from prompt/contract, never rust_fn).
            verification_tier = VERIFICATION_TIER_TRANSLATION
            semantic_oracle_name: str | None = None
            oracle_match = _match_independent_semantic_oracle(
                spec,
                prompt=prompt,
                ptypes=ptypes,
                allow_mem=allow_mem,
                has_helper=bool(helper_fn and helpers),
                is_mut=is_mut,
                uses_u8=uses_u8,
            )
            if oracle_match is not None:
                semantic_oracle_name, semantic_cases = oracle_match
                for scase in semantic_cases:
                    try:
                        r_sem = mc.run(
                            ir=ir_mod,
                            args=[int(a) for a in scase["args"]],
                            memory_hex=scase.get("memory_hex"),
                            read_memory_len=(len(scase["memory_hex"]) // 2)
                            if scase.get("memory_hex")
                            else None,
                            fuel=100_000,
                        )
                    except Exception:
                        stages["independent_semantic_failed"] = True
                        return _reject(
                            "independent_semantic_failed",
                            semantic_oracle_name=semantic_oracle_name,
                        )
                    if not r_sem.get("ok") or r_sem.get("trapped"):
                        stages["independent_semantic_failed"] = True
                        return _reject(
                            "independent_semantic_failed",
                            semantic_oracle_name=semantic_oracle_name,
                        )
                    got_v = r_sem.get("result_i32")
                    if got_v is None or _i32(got_v) != _i32(scase["expect"]):
                        stages["independent_semantic_failed"] = True
                        return _reject(
                            "independent_semantic_failed",
                            semantic_oracle_name=semantic_oracle_name,
                        )
                    if scase.get("expect_memory_hex"):
                        m_sem = str(r_sem.get("memory_out_hex") or "").lower()
                        if not m_sem or m_sem != str(scase["expect_memory_hex"]).lower():
                            stages["independent_semantic_failed"] = True
                            return _reject(
                                "independent_semantic_failed",
                                semantic_oracle_name=semantic_oracle_name,
                            )
                stages["independent_semantic_verified"] = True
                verification_tier = VERIFICATION_TIER_INDEPENDENT

            ids = [v5_map[t] for t in toks]
            sig_id = canonical_sig_id(
                ptypes,
                rtype,
                locs=locs,
                has_memory=allow_mem,
            )
            base_row: dict[str, Any] = {
                "family": fam,
                "source": f"v10_30b_{fam}",
                "prompt": prompt,
                "param_types": ptypes,
                "result_type": rtype,
                "locals": locs,
                "has_memory": allow_mem,
                "memory_pages": mem_pages,
                "helpers": helpers,
                "imports": [],
                "i32_lits": i32_lits,
                "i64_lits": i64_lits,
                "sig_id": sig_id,
                "ir_vocab_version": "v5",
                "tok_names": toks,
                "ids": ids,
                "cases": verified_cases,
                "verification_tier": verification_tier,
                "semantic_oracle": semantic_oracle_name,
                "is_paraphrase": False,
            }
            out_rows = [base_row]
            if paraphrase and _norm(paraphrase) != _norm(prompt):
                p_i32, p_i64 = extract_prompt_literals(paraphrase)
                if p_i32 == i32_lits and p_i64 == i64_lits:
                    para_row = copy.deepcopy(base_row)
                    para_row["prompt"] = paraphrase
                    para_row["source"] = f"v10_30b_{fam}_para"
                    para_row["is_paraphrase"] = True
                    out_rows.append(para_row)
            return {
                "id": spec_id,
                "family": fam,
                "stages": stages,
                "reject_stage": None,
                "verification_tier": verification_tier,
                "semantic_oracle": semantic_oracle_name,
                "rows": out_rows,
            }


def _compile_and_lift_one(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Compile one `#![no_std]` Rust spec -> `.wasm` -> Macro-IR v5 -> dual Wasmtime verification."""
    return list(_compile_and_lift_one_detailed(spec)["rows"])


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    cleaned = _THINK_RE.sub("", text).strip()
    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = cleaned[start : idx + 1]
                try:
                    obj = json.loads(blob)
                except json.JSONDecodeError:
                    return None
                if isinstance(obj, dict) and {"prompt", "rust_fn", "param_types"} <= set(obj):
                    return obj
                return None
    return None


_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}


def _extract_tag(text: str, tag: str) -> str | None:
    pat = _TAG_RE_CACHE.get(tag)
    if pat is None:
        pat = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.DOTALL | re.IGNORECASE)
        _TAG_RE_CACHE[tag] = pat
    m = pat.search(text)
    if not m:
        return None
    val = m.group(1).strip()
    if val.startswith("```"):
        lines = val.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        val = "\n".join(lines).strip()
    return val


def _extract_tagged_spec(text: str) -> dict[str, Any] | None:
    cleaned = _THINK_RE.sub("", text).strip()
    prompt = _extract_tag(cleaned, "PROMPT")
    paraphrase = _extract_tag(cleaned, "PARAPHRASE") or ""
    rust_fn = _extract_tag(cleaned, "RUST")
    helper_raw = _extract_tag(cleaned, "HELPER")
    if not prompt or not rust_fn:
        return None
    if not _FN_SOLVE_RE.search(rust_fn):
        return None
    helper_fn: str | None = None
    if helper_raw and helper_raw.lower() not in ("none", "null", "n/a", ""):
        if _FN_HELPER_RE.search(helper_raw):
            helper_fn = helper_raw
        else:
            return None
    has_mem = (
        ("*const" in rust_fn)
        or ("*mut" in rust_fn)
        or bool(helper_fn and ("*const" in helper_fn or "*mut" in helper_fn))
    )
    sig_m = re.search(r"fn\s+solve\s*\(([^)]*)\)", rust_fn)
    if not sig_m:
        return None
    params_raw = [p.strip() for p in sig_m.group(1).split(",") if p.strip()]
    if not (1 <= len(params_raw) <= 4):
        return None
    return {
        "prompt": prompt,
        "paraphrase": paraphrase,
        "param_types": ["i32"] * len(params_raw),
        "result_type": "i32",
        "has_memory": has_mem,
        "rust_fn": rust_fn,
        "helper_rust_fn": helper_fn,
    }


_TAG_SYSTEM_PROMPT = """\
You are a Rust-to-WebAssembly benchmark author.
Emit ONLY these tagged blocks (NO markdown fences, NO extra text, NO JSON):
<PROMPT>concise spec with exact arg names, rounding, empty->0, and every non-trivial constant written as a number</PROMPT>
<PARAPHRASE>distinct rephrasing preserving exact semantics and EVERY numeric constant from PROMPT</PARAPHRASE>
<HELPER>NONE or fn helper0(...) -> i32 { ... }</HELPER>
<RUST>pub extern "C" fn solve(...) -> i32 { ... }</RUST>

Strict rules:
- Pure `#![no_std]` Rust: NO std, NO imports, NO heap, NO recursion, NO panics, NO unwrap, NO slices (`&[i32]`).
- For arrays/slices use raw pointers (`ptr: *const i32, len: i32` or `ptr: *const u8, len: i32` or `*mut`) with `unsafe { *ptr.add(i as usize) }`.
- Total params <= 4, total local vars <= 4, function body <= 28 lines (must fit <= 128 Wasm IR tokens).
- Use `.wrapping_add`, `.wrapping_sub`, `.wrapping_mul`; return `0` when `len <= 0` or divisor `== 0`.
- Return type MUST be `i32`. Non-builtin constants (outside -1,0,1,2,3,4,8,10,16,32,100,255) MUST appear verbatim as numbers in BOTH PROMPT and PARAPHRASE.
- For `helper_composition` ONLY: emit `fn helper0(...) -> i32 { ... }` inside `<HELPER>`, call `helper0(...)` inside `solve`, and add a short number-free `Helper ...` role sentence in both PROMPT and PARAPHRASE. Otherwise emit `<HELPER>NONE</HELPER>`.
"""

_TAG_FEWSHOT = """\
Example A:
<PROMPT>Given signed i32 amount and flags, compute amount * 175 / 10000 truncated toward zero (0 if amount <= 0), double if bit 2 of flags is set, and cap at 450.</PROMPT>
<PARAPHRASE>For i32 (amount, flags), return 0 if amount <= 0; otherwise take amount * 175 / 10000, double when (flags & 4) != 0, and clamp to at most 450.</PARAPHRASE>
<HELPER>NONE</HELPER>
<RUST>pub extern "C" fn solve(amount: i32, flags: i32) -> i32 { if amount <= 0 { return 0; } let mut fee = amount.wrapping_mul(175) / 10000; if (flags & 4) != 0 { fee = fee.wrapping_mul(2); } if fee > 450 { 450 } else { fee } }</RUST>

Example B (helper_composition):
<PROMPT>Read-only i32 slice (ptr, len) with helper0(ptr,len)->i32: call helper0 and count elements strictly greater than its value (0 if empty). Helper returns mean truncated toward zero.</PROMPT>
<PARAPHRASE>Given i32 slice (ptr, len) and helper0(ptr,len)->i32, count items above helper0(ptr, len), returning 0 when empty. Helper returns integer average rounded toward zero.</PARAPHRASE>
<HELPER>fn helper0(ptr: *const i32, len: i32) -> i32 { if len <= 0 { return 0; } let mut i = 0; let mut s = 0i32; while i < len { s = s.wrapping_add(unsafe { *ptr.add(i as usize) }); i = i.wrapping_add(1); } s / len }</HELPER>
<RUST>pub extern "C" fn solve(ptr: *const i32, len: i32) -> i32 { if len <= 0 { return 0; } let thr = helper0(ptr, len); let mut i = 0; let mut cnt = 0; while i < len { let v = unsafe { *ptr.add(i as usize) }; if v > thr { cnt = cnt.wrapping_add(1); } i = i.wrapping_add(1); } cnt }</RUST>
"""


def _format_task_text(dname: str, idea: str, c_hint: str, task_number: int) -> str:
    helper_note = (
        "IMPORTANT: This task MUST define `fn helper0(...) -> i32` in `<HELPER>` and call `helper0(...)` from `solve`."
        if dname == "helper_composition"
        else "IMPORTANT: Emit `<HELPER>NONE</HELPER>`."
    )
    return (
        f"Domain: {dname}\n"
        f"Task pattern: {idea}\n"
        f"Extra constraint: {c_hint}.\n"
        f"{helper_note}\n"
        f"Make task #{task_number} genuinely distinct in logic and wording."
    )


def _strip_embedded_fewshot(text: str) -> str:
    needle = f"\n\n{_TAG_FEWSHOT}"
    if text.endswith(needle):
        return text[: -len(needle)]
    if text.endswith(_TAG_FEWSHOT):
        return text[: -len(_TAG_FEWSHOT)].rstrip()
    return text


def _build_chat_messages(
    item: dict[str, Any], *, prefix_order: str = "system_fewshot"
) -> list[dict[str, str]]:
    """Build `[system, user]` chat messages for `system_fewshot` (APC-friendly) or `user_fewshot`."""
    if prefix_order not in ("system_fewshot", "user_fewshot"):
        raise ValueError(f"Unsupported prefix_order: {prefix_order!r}")
    raw_task = item.get("task_text")
    task_text = (
        str(raw_task)
        if raw_task is not None
        else _strip_embedded_fewshot(str(item.get("user") or ""))
    )
    if prefix_order == "system_fewshot":
        system_content = f"{_TAG_SYSTEM_PROMPT.rstrip()}\n\n{_TAG_FEWSHOT}"
        user_content = task_text
    else:
        system_content = _TAG_SYSTEM_PROMPT
        user_content = f"{task_text}\n\n{_TAG_FEWSHOT}"
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


def _render_messages_plain(messages: Sequence[dict[str, str]]) -> str:
    return "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in messages)


def _shared_prefix_len_chars(texts: Sequence[str]) -> int:
    if not texts:
        return 0
    if len(texts) == 1:
        return len(texts[0])
    min_len = min(len(t) for t in texts)
    first = texts[0]
    for i in range(min_len):
        ch = first[i]
        if any(t[i] != ch for t in texts[1:]):
            return i
    return min_len


def _shared_prefix_len_tokens(token_seqs: Sequence[Sequence[int]]) -> int:
    if not token_seqs:
        return 0
    if len(token_seqs) == 1:
        return len(token_seqs[0])
    min_len = min(len(s) for s in token_seqs)
    first = token_seqs[0]
    for i in range(min_len):
        tok_id = first[i]
        if any(seq[i] != tok_id for seq in token_seqs[1:]):
            return i
    return min_len


def _build_gen_prompts(
    num_prompts: int,
    seed: int,
    *,
    prefix_order: str = "system_fewshot",
) -> list[dict[str, Any]]:
    if prefix_order not in ("system_fewshot", "user_fewshot"):
        raise ValueError(f"Unsupported prefix_order: {prefix_order!r}")
    rng = random.Random(seed)
    weighted_domains: list[tuple[str, tuple[str, ...]]] = []
    for name, weight, ideas in DOMAINS:
        for _ in range(weight):
            weighted_domains.append((name, ideas))
    prompts_meta: list[dict[str, Any]] = []
    for i in range(num_prompts):
        dname, ideas = rng.choice(weighted_domains)
        idea = rng.choice(ideas)
        c_hint = rng.choice(_CONSTRAINT_HINTS)
        task_text = _format_task_text(dname, idea, c_hint, i + 1)
        user_msg = (
            task_text if prefix_order == "system_fewshot" else f"{task_text}\n\n{_TAG_FEWSHOT}"
        )
        pid = f"v10_{i:05d}"
        prompts_meta.append(
            {
                "id": pid,
                "prompt_id": pid,
                "family": dname,
                "idea": idea,
                "constraint_hint": c_hint,
                "task_text": task_text,
                "user": user_msg,
            }
        )
    return prompts_meta


def build_paired_manifest(
    seed: int = 1001,
    *,
    prompts_per_domain: int = 8,
    num_samples: int = 2,
) -> dict[str, Any]:
    """Build deterministic development paired manifest (default: 8 prompts x 8 domains x 2 samples = 128)."""
    if prompts_per_domain <= 0 or num_samples <= 0:
        raise ValueError("prompts_per_domain and num_samples must be positive")
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []
    global_idx = 0
    for domain_idx, (dname, _weight, ideas) in enumerate(DOMAINS):
        idea_order = list(ideas)
        rng.shuffle(idea_order)
        for local_idx in range(prompts_per_domain):
            idea = idea_order[local_idx % len(idea_order)]
            c_hint = _CONSTRAINT_HINTS[
                (domain_idx * prompts_per_domain + local_idx) % len(_CONSTRAINT_HINTS)
            ]
            prompt_id = f"pair_s{seed}_{domain_idx:02d}_{dname}_{local_idx:02d}"
            task_text = _format_task_text(dname, idea, c_hint, global_idx + 1)
            prompts.append(
                {
                    "id": prompt_id,
                    "prompt_id": prompt_id,
                    "family": dname,
                    "domain_index": domain_idx,
                    "local_index": local_idx,
                    "prompt_index": global_idx,
                    "idea": idea,
                    "constraint_hint": c_hint,
                    "task_text": task_text,
                    "num_samples": int(num_samples),
                    "sample_seed": int(seed) * 10_000 + global_idx,
                }
            )
            global_idx += 1
    manifest_sha256 = _sha256_json(prompts)
    return {
        "schema_version": "v10_paired_manifest_v1",
        "seed": int(seed),
        "num_domains": len(DOMAINS),
        "prompts_per_domain": int(prompts_per_domain),
        "num_samples": int(num_samples),
        "total_prompts": len(prompts),
        "total_completions": len(prompts) * int(num_samples),
        "manifest_sha256": manifest_sha256,
        "prompts": prompts,
    }


def save_paired_manifest(path: Path, manifest: dict[str, Any]) -> Path:
    _atomic_write_json(path, manifest)
    return path


def load_paired_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Paired manifest not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("prompts"), list)
        or not data["prompts"]
    ):
        raise ValueError(f"Invalid paired manifest format: {path}")
    prompts = data["prompts"]
    expected_sha = data.get("manifest_sha256")
    if expected_sha is not None:
        actual_sha = _sha256_json(prompts)
        if str(expected_sha) != actual_sha:
            raise ValueError(
                f"Paired manifest SHA-256 mismatch for {path}: expected {expected_sha}, got {actual_sha}"
            )
    seen_ids: set[str] = set()
    for item in prompts:
        if not isinstance(item, dict):
            raise ValueError("Paired manifest prompt entry must be a dict")
        pid = str(item.get("prompt_id") or item.get("id") or "")
        if not pid:
            raise ValueError("Paired manifest prompt entry missing prompt_id")
        if pid in seen_ids:
            raise ValueError(f"Duplicate prompt_id in paired manifest: {pid}")
        seen_ids.add(pid)
        item.setdefault("prompt_id", pid)
        item.setdefault("id", pid)
        if not item.get("family") or not (item.get("task_text") or item.get("user")):
            raise ValueError(f"Paired manifest entry {pid} missing family or task_text")
    return data


def _compute_generation_config_hash(
    *,
    model_id: str,
    gen_backend: str,
    prefix_order: str,
    quantization: str,
    dtype: str,
    kv_cache_dtype: str,
    enable_prefix_caching: bool,
    num_samples: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    seed: int,
    vllm_chunk_size: int,
    prompt_ids: Sequence[str],
) -> str:
    return _sha256_json(
        {
            "model_id": model_id,
            "gen_backend": gen_backend,
            "prefix_order": prefix_order,
            "quantization": quantization,
            "dtype": dtype,
            "kv_cache_dtype": kv_cache_dtype,
            "enable_prefix_caching": bool(enable_prefix_caching),
            "num_samples": int(num_samples),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_new_tokens": int(max_new_tokens),
            "seed": int(seed),
            "vllm_chunk_size": int(vllm_chunk_size),
            "prompt_ids_sha256": _sha256_json(list(prompt_ids)),
        }
    )


_SHARD_NAME_RE = re.compile(r"^shard_(\d{4})\.jsonl$")


class ShardStore:
    """Immutable completed shards + atomic `progress.json` commit protocol for resumable generation."""

    def __init__(self, shard_dir: Path, config_hash: str, *, resume: bool = False) -> None:
        self.shard_dir = Path(shard_dir)
        self.progress_path = self.shard_dir / "progress.json"
        self.config_hash = str(config_hash)
        self.completed_prompt_ids: list[str] = []
        self.completed_prompt_id_set: set[str] = set()
        self.shard_files: list[str] = []
        self.total_parsed: int = 0
        self.total_outputs: int = 0
        self.seen_normalized_prompts: set[str] = set()
        self.resumed: bool = False

        self.shard_dir.mkdir(parents=True, exist_ok=True)
        if self.progress_path.is_file():
            if not resume:
                raise FileExistsError(
                    f"Shard progress already exists at {self.progress_path}; "
                    "pass --resume or choose a fresh --shard-dir."
                )
            raw = json.loads(self.progress_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"Corrupt progress.json at {self.progress_path}")
            found_hash = str(raw.get("config_hash") or "")
            if found_hash != self.config_hash:
                raise ValueError(
                    f"Resume config_hash mismatch in {self.progress_path}: "
                    f"expected {self.config_hash}, found {found_hash}"
                )
            shard_files = [str(x) for x in (raw.get("shard_files") or [])]
            completed_ids = [str(x) for x in (raw.get("completed_prompt_ids") or [])]
            if len(completed_ids) != len(set(completed_ids)):
                raise ValueError("Corrupt progress.json: duplicate completed_prompt_ids")
            seen_record_ids: set[str] = set()
            for sf in shard_files:
                sp = self.shard_dir / sf
                if not sp.is_file():
                    raise FileNotFoundError(
                        f"Committed shard listed in progress.json missing: {sp}"
                    )
                for line in sp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    rid = str(rec.get("id") or "")
                    if rid:
                        if rid in seen_record_ids:
                            raise ValueError(f"Duplicate record id {rid!r} across committed shards")
                        seen_record_ids.add(rid)
                    pl = _norm(str(rec.get("prompt") or ""))
                    if pl:
                        self.seen_normalized_prompts.add(pl)
            self.shard_files = shard_files
            self.completed_prompt_ids = completed_ids
            self.completed_prompt_id_set = set(completed_ids)
            self.total_parsed = int(raw.get("total_parsed", 0))
            self.total_outputs = int(raw.get("total_outputs", 0))
            self.resumed = True

    def _next_shard_name(self) -> str:
        max_idx = -1
        for sf in self.shard_files:
            m = _SHARD_NAME_RE.match(sf)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        for p in self.shard_dir.iterdir():
            if not p.is_file():
                continue
            m = _SHARD_NAME_RE.match(p.name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        return f"shard_{max_idx + 1:04d}.jsonl"

    def commit_chunk(
        self,
        chunk_prompt_ids: Sequence[str],
        records: Sequence[dict[str, Any]],
        *,
        chunk_outputs: int,
    ) -> Path:
        for pid in chunk_prompt_ids:
            if pid in self.completed_prompt_id_set:
                raise ValueError(f"Duplicate prompt_id commit attempted: {pid}")
        shard_name = self._next_shard_name()
        shard_path = self.shard_dir / shard_name
        lines = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
        _atomic_write_text(shard_path, lines)

        self.shard_files.append(shard_name)
        for pid in chunk_prompt_ids:
            self.completed_prompt_ids.append(pid)
            self.completed_prompt_id_set.add(pid)
        self.total_parsed += len(records)
        self.total_outputs += int(chunk_outputs)
        for rec in records:
            pl = _norm(str(rec.get("prompt") or ""))
            if pl:
                self.seen_normalized_prompts.add(pl)

        _atomic_write_json(
            self.progress_path,
            {
                "schema_version": "v10_shard_progress_v1",
                "config_hash": self.config_hash,
                "completed_prompt_ids": self.completed_prompt_ids,
                "shard_files": self.shard_files,
                "total_parsed": self.total_parsed,
                "total_outputs": self.total_outputs,
            },
        )
        return shard_path

    def assemble_output(self, out_jsonl: Path) -> int:
        out_lines: list[str] = []
        seen_ids: set[str] = set()
        seen_prompt_sample: set[tuple[str, str]] = set()
        for sf in self.shard_files:
            sp = self.shard_dir / sf
            if not sp.is_file():
                raise FileNotFoundError(f"Committed shard missing during assembly: {sp}")
            for line in sp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                rid = str(rec.get("id") or "")
                pid = str(rec.get("prompt_id") or "")
                if rid:
                    if rid in seen_ids:
                        raise ValueError(f"Duplicate record id during shard assembly: {rid}")
                    seen_ids.add(rid)
                if pid and rid:
                    key = (pid, rid)
                    if key in seen_prompt_sample:
                        raise ValueError(f"Duplicate (prompt_id, id) during assembly: {key}")
                    seen_prompt_sample.add(key)
                out_lines.append(json.dumps(rec, separators=(",", ":")) + "\n")
        _atomic_write_text(out_jsonl, "".join(out_lines))
        return len(out_lines)


def gen_manifest_path(out_jsonl: Path) -> Path:
    return Path(f"{out_jsonl}.gen_manifest.json")


def _inspect_hf_quantization_config(model_id: str) -> dict[str, Any] | None:
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
        qcfg = getattr(cfg, "quantization_config", None)
        if qcfg is None and hasattr(cfg, "to_dict"):
            qcfg = cfg.to_dict().get("quantization_config")
        if isinstance(qcfg, dict):
            return qcfg
    except Exception:
        pass
    return None


def _build_vllm_llm_kwargs(
    args: argparse.Namespace,
    *,
    hf_quant_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    quant = str(getattr(args, "quantization", "auto"))
    if quant not in ("auto", "fp8", "none"):
        raise ValueError(f"Unsupported --quantization: {quant!r}")
    if quant == "none" and hf_quant_config:
        raise ValueError(
            f"--quantization none requested, but checkpoint {args.model_id} defines "
            f"quantization_config={hf_quant_config!r}"
        )
    kwargs: dict[str, Any] = {
        "model": args.model_id,
        "dtype": str(getattr(args, "dtype", "bfloat16")),
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.90,
        "trust_remote_code": False,
        "enable_prefix_caching": bool(getattr(args, "enable_prefix_caching", True)),
    }
    kv_dtype = str(getattr(args, "kv_cache_dtype", "auto"))
    if kv_dtype != "auto":
        kwargs["kv_cache_dtype"] = kv_dtype
    if quant == "fp8":
        kwargs["quantization"] = "fp8"
    return kwargs


def _collect_runtime_env_info(
    *,
    llm: Any = None,
    gen_backend: str,
    args: argparse.Namespace,
    hf_quant_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    vllm_ver: str | None = None
    torch_ver: str | None = None
    gpu_info: dict[str, Any] = {"available": False, "name": None, "vram_gb": None, "count": 0}
    try:
        import vllm

        vllm_ver = str(getattr(vllm, "__version__", "unknown"))
    except Exception:
        pass
    try:
        import torch

        torch_ver = str(getattr(torch, "__version__", "unknown"))
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_info = {
                "available": True,
                "name": str(torch.cuda.get_device_name(0)),
                "vram_gb": round(float(props.total_memory) / float(1024**3), 2),
                "count": int(torch.cuda.device_count()),
                "cuda_version": str(getattr(torch.version, "cuda", None)),
            }
    except Exception:
        pass

    resolved_dtype = str(getattr(args, "dtype", "bfloat16"))
    resolved_kv_dtype = str(getattr(args, "kv_cache_dtype", "auto"))
    resolved_apc = bool(getattr(args, "enable_prefix_caching", True))
    resolved_quant: str | None = None
    if isinstance(hf_quant_config, dict) and hf_quant_config.get("quant_method"):
        resolved_quant = str(hf_quant_config["quant_method"])
    elif getattr(args, "quantization", "auto") == "fp8":
        resolved_quant = "fp8"
    elif getattr(args, "quantization", "auto") == "none":
        resolved_quant = "none"

    if llm is not None:
        eng = getattr(llm, "llm_engine", None)
        mc = getattr(eng, "model_config", None) if eng is not None else None
        cc = getattr(eng, "cache_config", None) if eng is not None else None
        if mc is not None:
            if getattr(mc, "dtype", None) is not None:
                resolved_dtype = str(mc.dtype)
            if getattr(mc, "quantization", None) is not None:
                resolved_quant = str(mc.quantization)
        if cc is not None:
            if getattr(cc, "cache_dtype", None) is not None:
                resolved_kv_dtype = str(cc.cache_dtype)
            if getattr(cc, "enable_prefix_caching", None) is not None:
                resolved_apc = bool(cc.enable_prefix_caching)

    return {
        "gen_backend": gen_backend,
        "vllm_version": vllm_ver,
        "torch_version": torch_ver,
        "gpu": gpu_info,
        "dtype": resolved_dtype,
        "kv_cache_dtype": resolved_kv_dtype,
        "enable_prefix_caching": resolved_apc,
        "requested_quantization": str(getattr(args, "quantization", "auto")),
        "resolved_quantization": resolved_quant or "none",
        "quantization_config": hf_quant_config,
    }


def _resolve_generation_prompts(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], int, dict[str, Any] | None]:
    if args.paired_manifest_in is not None and args.paired_manifest_out is not None:
        raise ValueError("Pass at most one of --paired-manifest-in or --paired-manifest-out")
    if args.paired_manifest_in is not None:
        manifest = load_paired_manifest(args.paired_manifest_in)
        return (
            list(manifest["prompts"]),
            int(manifest.get("num_samples", args.num_samples)),
            manifest,
        )
    if args.paired_manifest_out is not None:
        manifest = build_paired_manifest(
            seed=args.seed,
            prompts_per_domain=8,
            num_samples=args.num_samples,
        )
        save_paired_manifest(args.paired_manifest_out, manifest)
        return list(manifest["prompts"]), int(manifest["num_samples"]), manifest
    prompts = _build_gen_prompts(args.num_prompts, args.seed, prefix_order=args.prefix_order)
    return prompts, int(args.num_samples), None


def _run_generate_vllm(args: argparse.Namespace) -> dict[str, Any]:
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    if args.resume and args.shard_dir is None:
        raise ValueError("--resume requires --shard-dir")
    prompts_meta, eff_num_samples, paired_manifest = _resolve_generation_prompts(args)
    prompt_ids = [str(it.get("prompt_id") or it["id"]) for it in prompts_meta]
    chunk_sz = max(1, int(args.vllm_chunk_size))
    push_every = max(0, int(args.push_every))

    config_hash = _compute_generation_config_hash(
        model_id=args.model_id,
        gen_backend="vllm",
        prefix_order=args.prefix_order,
        quantization=args.quantization,
        dtype=args.dtype,
        kv_cache_dtype=args.kv_cache_dtype,
        enable_prefix_caching=bool(args.enable_prefix_caching),
        num_samples=eff_num_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        vllm_chunk_size=chunk_sz,
        prompt_ids=prompt_ids,
    )

    shard_store: ShardStore | None = None
    if args.shard_dir is not None:
        shard_store = ShardStore(args.shard_dir, config_hash, resume=bool(args.resume))

    pending_prompts = (
        [
            it
            for it in prompts_meta
            if str(it.get("prompt_id") or it["id"]) not in shard_store.completed_prompt_id_set
        ]
        if shard_store is not None
        else list(prompts_meta)
    )
    skipped_resume = len(prompts_meta) - len(pending_prompts)

    print(
        f"[vllm] Loading {args.model_id} (prefix_order={args.prefix_order}, "
        f"quantization={args.quantization}, chunk_size={chunk_sz}, push_every={push_every}) "
        f"for {len(pending_prompts)}/{len(prompts_meta)} prompts x {eff_num_samples} samples...",
        flush=True,
    )
    hf_quant_config = _inspect_hf_quantization_config(args.model_id)
    llm_kwargs = _build_vllm_llm_kwargs(args, hf_quant_config=hf_quant_config)

    load_t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_id)
    llm = LLM(**llm_kwargs)
    model_load_s = time.perf_counter() - load_t0

    sampling = SamplingParams(
        n=eff_num_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    # Measure shared prefix on rendered chat prompts for telemetry.
    sample_for_prefix = prompts_meta[: min(16, len(prompts_meta))]
    rendered_sample = [
        tok.apply_chat_template(
            _build_chat_messages(it, prefix_order=args.prefix_order),
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in sample_for_prefix
    ]
    shared_prefix_chars = _shared_prefix_len_chars(rendered_sample)
    shared_prefix_tokens: int | None = None
    if rendered_sample:
        try:
            tok_seqs = [tok.encode(r, add_special_tokens=False) for r in rendered_sample]
            shared_prefix_tokens = _shared_prefix_len_tokens(tok_seqs)
        except Exception:
            shared_prefix_tokens = None

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set(shard_store.seen_normalized_prompts) if shard_store is not None else set()
    total_parsed = shard_store.total_parsed if shard_store is not None else 0
    total_outputs = shard_store.total_outputs if shard_store is not None else 0
    all_records_unsharded: list[dict[str, Any]] = []
    printed_sample = False
    generation_s = 0.0
    upload_s = 0.0
    prompts_since_push = 0

    def _push() -> None:
        nonlocal upload_s
        if args.no_remote_upload:
            return
        token = os.environ.get("HF_TOKEN")
        if token and args.hf_push_repo and args.hf_push_path and args.out_jsonl.is_file():
            ut0 = time.perf_counter()
            HfApi(token=token).upload_file(
                path_or_fileobj=str(args.out_jsonl),
                path_in_repo=args.hf_push_path,
                repo_id=args.hf_push_repo,
                repo_type="dataset",
                commit_message=f"chore(v10): raw vLLM distilled specs ({total_parsed} parsed)",
            )
            upload_s += time.perf_counter() - ut0
            print(f"  [push] -> {args.hf_push_repo}/{args.hf_push_path}", flush=True)

    for s in range(0, len(pending_prompts), chunk_sz):
        chunk = pending_prompts[s : s + chunk_sz]
        rendered = [
            tok.apply_chat_template(
                _build_chat_messages(it, prefix_order=args.prefix_order),
                tokenize=False,
                add_generation_prompt=True,
            )
            for it in chunk
        ]
        gt0 = time.perf_counter()
        outputs = llm.generate(rendered, sampling)
        generation_s += time.perf_counter() - gt0

        chunk_records: list[dict[str, Any]] = []
        chunk_outputs = 0
        chunk_prompt_ids: list[str] = []
        for it, req_out in zip(chunk, outputs, strict=True):
            pid = str(it.get("prompt_id") or it["id"])
            chunk_prompt_ids.append(pid)
            for ri, comp in enumerate(req_out.outputs):
                chunk_outputs += 1
                total_outputs += 1
                txt = comp.text
                if not printed_sample:
                    print(f"  [sample-raw] {txt[:500]!r}", flush=True)
                    printed_sample = True
                parsed = _extract_tagged_spec(txt)
                if parsed is None:
                    continue
                if it["family"] == "helper_composition" and not parsed["helper_rust_fn"]:
                    continue
                pl = _norm(str(parsed["prompt"]))
                if not pl or pl in seen:
                    continue
                seen.add(pl)
                rec = {
                    "id": f"{pid}_s{ri}",
                    "prompt_id": pid,
                    "sample_index": ri,
                    "family": it["family"],
                    **parsed,
                }
                chunk_records.append(rec)
                total_parsed += 1

        if shard_store is not None:
            shard_store.commit_chunk(chunk_prompt_ids, chunk_records, chunk_outputs=chunk_outputs)
        else:
            all_records_unsharded.extend(chunk_records)
            _atomic_write_text(
                args.out_jsonl,
                "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in all_records_unsharded),
            )

        done = skipped_resume + s + len(chunk)
        prompts_since_push += len(chunk)
        el = time.perf_counter() - t0
        rate = 100.0 * total_parsed / max(1, total_outputs)
        print(
            f"  [vllm-gen] {done:04d}/{len(prompts_meta)} parsed={total_parsed}/{total_outputs} "
            f"({rate:.1f}% unique, gen={generation_s:.1f}s, total={el:.1f}s)",
            flush=True,
        )
        if not args.no_remote_upload and push_every > 0 and prompts_since_push >= push_every:
            if shard_store is not None:
                shard_store.assemble_output(args.out_jsonl)
            _push()
            prompts_since_push = 0

    if shard_store is not None:
        shard_store.assemble_output(args.out_jsonl)
    elif not args.out_jsonl.is_file():
        _atomic_write_text(
            args.out_jsonl,
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in all_records_unsharded),
        )
    if not args.no_remote_upload and prompts_since_push > 0:
        _push()

    env_info = _collect_runtime_env_info(
        llm=llm,
        gen_backend="vllm",
        args=args,
        hf_quant_config=hf_quant_config,
    )
    total_s = time.perf_counter() - t0
    manifest_obj: dict[str, Any] = {
        "schema_version": "v10_gen_manifest_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "model_id": args.model_id,
        "prefix_order": args.prefix_order,
        "seed": int(args.seed),
        "num_prompts": len(prompts_meta),
        "num_samples": eff_num_samples,
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "max_new_tokens": int(args.max_new_tokens),
        "vllm_chunk_size": chunk_sz,
        "push_every": push_every,
        "no_remote_upload": bool(args.no_remote_upload),
        "paired_manifest_in": str(args.paired_manifest_in) if args.paired_manifest_in else None,
        "paired_manifest_out": str(args.paired_manifest_out) if args.paired_manifest_out else None,
        "paired_manifest_sha256": (
            paired_manifest.get("manifest_sha256") if paired_manifest else None
        ),
        "shard_dir": str(args.shard_dir) if args.shard_dir else None,
        "resumed": bool(shard_store.resumed) if shard_store is not None else False,
        "config_hash": config_hash,
        "shared_prefix_chars": shared_prefix_chars,
        "shared_prefix_tokens": shared_prefix_tokens,
        "timing": {
            "model_load_s": round(model_load_s, 3),
            "generation_s": round(generation_s, 3),
            "upload_s": round(upload_s, 3),
            "total_s": round(total_s, 3),
        },
        "counts": {
            "prompts_total": len(prompts_meta),
            "prompts_executed": len(pending_prompts),
            "prompts_skipped_resume": skipped_resume,
            "total_outputs": total_outputs,
            "total_parsed": total_parsed,
        },
        **env_info,
    }
    _atomic_write_json(gen_manifest_path(args.out_jsonl), manifest_obj)
    print(f"Done vLLM generate: {total_parsed} unique specs in {total_s:.1f}s")
    return manifest_obj


def _run_generate(args: argparse.Namespace) -> dict[str, Any]:
    if args.gen_backend == "vllm":
        return _run_generate_vllm(args)
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    if args.resume and args.shard_dir is None:
        raise ValueError("--resume requires --shard-dir")
    prompts_meta, eff_num_samples, paired_manifest = _resolve_generation_prompts(args)
    prompt_ids = [str(it.get("prompt_id") or it["id"]) for it in prompts_meta]
    config_hash = _compute_generation_config_hash(
        model_id=args.model_id,
        gen_backend="transformers",
        prefix_order=args.prefix_order,
        quantization=args.quantization,
        dtype=args.dtype,
        kv_cache_dtype=args.kv_cache_dtype,
        enable_prefix_caching=False,
        num_samples=eff_num_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        vllm_chunk_size=args.batch_size,
        prompt_ids=prompt_ids,
    )
    shard_store = (
        ShardStore(args.shard_dir, config_hash, resume=bool(args.resume))
        if args.shard_dir is not None
        else None
    )
    pending_prompts = (
        [
            it
            for it in prompts_meta
            if str(it.get("prompt_id") or it["id"]) not in shard_store.completed_prompt_id_set
        ]
        if shard_store is not None
        else list(prompts_meta)
    )
    skipped_resume = len(prompts_meta) - len(pending_prompts)

    print(
        f"Loading {args.model_id} for {len(pending_prompts)}/{len(prompts_meta)} prompts "
        f"x {eff_num_samples} samples...",
        flush=True,
    )
    hf_quant_config = _inspect_hf_quantization_config(args.model_id)
    load_t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    model_load_s = time.perf_counter() - load_t0

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set(shard_store.seen_normalized_prompts) if shard_store is not None else set()
    total_parsed = shard_store.total_parsed if shard_store is not None else 0
    total_outputs = shard_store.total_outputs if shard_store is not None else 0
    all_records_unsharded: list[dict[str, Any]] = []
    done_since_push = 0
    printed_sample = False
    generation_s = 0.0
    upload_s = 0.0

    def _push() -> None:
        nonlocal upload_s
        if args.no_remote_upload:
            return
        token = os.environ.get("HF_TOKEN")
        if token and args.hf_push_repo and args.hf_push_path and args.out_jsonl.is_file():
            ut0 = time.perf_counter()
            HfApi(token=token).upload_file(
                path_or_fileobj=str(args.out_jsonl),
                path_in_repo=args.hf_push_path,
                repo_id=args.hf_push_repo,
                repo_type="dataset",
                commit_message=f"chore(v10): raw distilled specs ({total_parsed} parsed)",
            )
            upload_s += time.perf_counter() - ut0
            print(f"  [push] -> {args.hf_push_repo}/{args.hf_push_path}", flush=True)

    for s in range(0, len(pending_prompts), args.batch_size):
        batch = pending_prompts[s : s + args.batch_size]
        texts = [
            tok.apply_chat_template(
                _build_chat_messages(it, prefix_order=args.prefix_order),
                tokenize=False,
                add_generation_prompt=True,
            )
            for it in batch
        ]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(
            model.device
        )
        p_len = int(enc["input_ids"].shape[1])
        gt0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                num_return_sequences=eff_num_samples,
                pad_token_id=tok.pad_token_id,
            )
        generation_s += time.perf_counter() - gt0

        chunk_records: list[dict[str, Any]] = []
        chunk_outputs = 0
        chunk_prompt_ids: list[str] = []
        for bi, it in enumerate(batch):
            pid = str(it.get("prompt_id") or it["id"])
            chunk_prompt_ids.append(pid)
            for ri in range(eff_num_samples):
                chunk_outputs += 1
                total_outputs += 1
                txt = tok.decode(out[bi * eff_num_samples + ri, p_len:], skip_special_tokens=True)
                if not printed_sample:
                    print(f"  [sample-raw] {txt[:500]!r}", flush=True)
                    printed_sample = True
                parsed = _extract_tagged_spec(txt)
                if parsed is None:
                    continue
                pl = _norm(str(parsed["prompt"]))
                if not pl or pl in seen:
                    continue
                seen.add(pl)
                rec = {
                    "id": f"{pid}_s{ri}",
                    "prompt_id": pid,
                    "sample_index": ri,
                    "family": it["family"],
                    **parsed,
                }
                chunk_records.append(rec)
                total_parsed += 1
        if shard_store is not None:
            shard_store.commit_chunk(chunk_prompt_ids, chunk_records, chunk_outputs=chunk_outputs)
        else:
            all_records_unsharded.extend(chunk_records)
            _atomic_write_text(
                args.out_jsonl,
                "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in all_records_unsharded),
            )
        done = skipped_resume + s + len(batch)
        done_since_push += len(batch)
        el = time.perf_counter() - t0
        eta = (el / max(1, done)) * (len(prompts_meta) - done)
        print(
            f"  [gen] {done:04d}/{len(prompts_meta)} parsed={total_parsed} ({el:.1f}s, eta={eta:.0f}s)",
            flush=True,
        )
        if not args.no_remote_upload and args.push_every > 0 and done_since_push >= args.push_every:
            if shard_store is not None:
                shard_store.assemble_output(args.out_jsonl)
            _push()
            done_since_push = 0

    if shard_store is not None:
        shard_store.assemble_output(args.out_jsonl)
    elif not args.out_jsonl.is_file():
        _atomic_write_text(
            args.out_jsonl,
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in all_records_unsharded),
        )
    if not args.no_remote_upload and done_since_push > 0:
        _push()

    env_info = _collect_runtime_env_info(
        llm=None,
        gen_backend="transformers",
        args=args,
        hf_quant_config=hf_quant_config,
    )
    total_s = time.perf_counter() - t0
    manifest_obj: dict[str, Any] = {
        "schema_version": "v10_gen_manifest_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "model_id": args.model_id,
        "prefix_order": args.prefix_order,
        "seed": int(args.seed),
        "num_prompts": len(prompts_meta),
        "num_samples": eff_num_samples,
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "max_new_tokens": int(args.max_new_tokens),
        "vllm_chunk_size": int(args.batch_size),
        "push_every": int(args.push_every),
        "no_remote_upload": bool(args.no_remote_upload),
        "paired_manifest_in": str(args.paired_manifest_in) if args.paired_manifest_in else None,
        "paired_manifest_out": str(args.paired_manifest_out) if args.paired_manifest_out else None,
        "paired_manifest_sha256": (
            paired_manifest.get("manifest_sha256") if paired_manifest else None
        ),
        "shard_dir": str(args.shard_dir) if args.shard_dir else None,
        "resumed": bool(shard_store.resumed) if shard_store is not None else False,
        "config_hash": config_hash,
        "timing": {
            "model_load_s": round(model_load_s, 3),
            "generation_s": round(generation_s, 3),
            "upload_s": round(upload_s, 3),
            "total_s": round(total_s, 3),
        },
        "counts": {
            "prompts_total": len(prompts_meta),
            "prompts_executed": len(pending_prompts),
            "prompts_skipped_resume": skipped_resume,
            "total_outputs": total_outputs,
            "total_parsed": total_parsed,
        },
        **env_info,
    }
    _atomic_write_json(gen_manifest_path(args.out_jsonl), manifest_obj)
    print(f"Done generate: {total_parsed} unique specs in {total_s:.1f}s")
    return manifest_obj


def _load_forbidden_with_manifest(
    extra_val_jsonl: Path | None,
    *,
    strict: bool = False,
    repo_root: Path | None = None,
    required_suites: Sequence[tuple[str, str]] = REQUIRED_EXCLUSION_SUITES,
) -> tuple[set[str], set[tuple[str, ...]], dict[str, Any]]:
    base_root = repo_root if repo_root is not None else ROOT
    prompts: set[str] = set()
    ngrams: set[tuple[str, ...]] = set()
    suites_manifest: list[dict[str, Any]] = []

    for suite_name, rel in required_suites:
        p = base_root / rel
        if not p.is_file():
            if strict:
                raise FileNotFoundError(f"Missing required exclusion benchmark {suite_name}: {p}")
            suites_manifest.append(
                {
                    "name": suite_name,
                    "rel_path": rel,
                    "present": False,
                    "sha256": None,
                    "task_count": 0,
                }
            )
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        tasks = d.get("tasks", [])
        if strict and not isinstance(tasks, list):
            raise ValueError(f"Invalid exclusion benchmark format in {suite_name}: {p}")
        count = 0
        for t in tasks:
            pr = _norm(str(t.get("prompt", "")))
            if pr:
                prompts.add(pr)
                ngrams |= _ngrams(pr)
                count += 1
        suites_manifest.append(
            {
                "name": suite_name,
                "rel_path": rel,
                "present": True,
                "sha256": _sha256_file(p),
                "task_count": count,
            }
        )

    val_manifest: dict[str, Any] = {
        "path": str(extra_val_jsonl) if extra_val_jsonl is not None else None,
        "present": False,
        "sha256": None,
        "row_count": 0,
    }
    if extra_val_jsonl is None:
        if strict:
            raise ValueError("--strict-exclusions requires --val-jsonl")
    else:
        if not extra_val_jsonl.is_file():
            raise FileNotFoundError(f"Validation exclusion file not found: {extra_val_jsonl}")
        val_rows = 0
        with extra_val_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                pr = _norm(str(row.get("prompt", "")))
                if pr:
                    prompts.add(pr)
                    ngrams |= _ngrams(pr)
                    val_rows += 1
        val_manifest = {
            "path": str(extra_val_jsonl),
            "present": True,
            "sha256": _sha256_file(extra_val_jsonl),
            "row_count": val_rows,
        }

    manifest = {
        "strict": bool(strict),
        "suites": suites_manifest,
        "val_jsonl": val_manifest,
        "total_forbidden_prompts": len(prompts),
        "total_forbidden_5grams": len(ngrams),
    }
    return prompts, ngrams, manifest


def _load_forbidden(extra_val_jsonl: Path | None) -> tuple[set[str], set[tuple[str, ...]]]:
    prompts, ngrams, _ = _load_forbidden_with_manifest(extra_val_jsonl, strict=False)
    return prompts, ngrams


def _load_pinned_tokenizer(
    tokenizer_json: Path | None,
    expected_sha256: str | None,
    *,
    strict: bool = False,
) -> tuple[Any, dict[str, Any]]:
    tok_path = tokenizer_json
    if tok_path is None:
        if strict:
            raise ValueError("--strict-exclusions requires --tokenizer-json")
        if expected_sha256 is not None:
            raise ValueError("--expected-tokenizer-sha256 requires --tokenizer-json")
        cand = Path("/tmp/vc-cache/qwen3-14b-4bit/tokenizer.json")
        if cand.is_file():
            tok_path = cand
        else:
            return None, {
                "path": None,
                "present": False,
                "sha256": None,
                "expected_sha256": None,
                "verified": False,
            }

    if not tok_path.is_file():
        raise FileNotFoundError(f"Tokenizer JSON not found: {tok_path}")

    actual_sha = _sha256_file(tok_path)
    if strict and not expected_sha256:
        raise ValueError("--strict-exclusions requires --expected-tokenizer-sha256")
    verified = False
    if expected_sha256 is not None:
        exp_norm = str(expected_sha256).strip().lower()
        if not _HEX64_RE.match(exp_norm):
            raise ValueError(
                f"Invalid --expected-tokenizer-sha256 (must be 64 hex chars): {expected_sha256!r}"
            )
        if actual_sha.lower() != exp_norm:
            raise ValueError(
                f"Tokenizer SHA-256 mismatch for {tok_path}: expected {exp_norm}, got {actual_sha}"
            )
        verified = True

    from vectorcompiler.mlx_runtime import load_qwen_bpe_tokenizer

    qtok = load_qwen_bpe_tokenizer(tok_path)
    return qtok, {
        "path": str(tok_path),
        "present": True,
        "sha256": actual_sha,
        "expected_sha256": expected_sha256.strip().lower() if expected_sha256 else None,
        "verified": verified,
    }


def _empty_funnel_bucket() -> dict[str, int]:
    return {k: 0 for k in _FUNNEL_KEYS}


def _run_compile_lift_verify(
    args: argparse.Namespace,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    from vectorcompiler.prompt_conditioning import format_row_prompt

    t0 = time.perf_counter()
    strict = bool(getattr(args, "strict_exclusions", False))
    forb_prompts, forb_5grams, exclusion_manifest = _load_forbidden_with_manifest(
        args.val_jsonl,
        strict=strict,
        repo_root=repo_root,
    )
    qtok, tokenizer_manifest = _load_pinned_tokenizer(
        getattr(args, "tokenizer_json", None),
        getattr(args, "expected_tokenizer_sha256", None),
        strict=strict,
    )

    raw_specs = [
        json.loads(line)
        for line in args.in_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        raw_specs = raw_specs[: args.limit]

    totals = _empty_funnel_bucket()
    by_family_funnel: dict[str, dict[str, int]] = {}

    def _fam_bucket(fam: str) -> dict[str, int]:
        if fam not in by_family_funnel:
            by_family_funnel[fam] = _empty_funnel_bucket()
        return by_family_funnel[fam]

    def _inc(fam: str, key: str, delta: int = 1) -> None:
        totals[key] += delta
        _fam_bucket(fam)[key] += delta

    accepted: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    by_family_admitted: Counter[str] = Counter()

    if args.workers <= 1:
        detailed_iter = map(_compile_and_lift_one_detailed, raw_specs)
        detailed_results = list(detailed_iter)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            detailed_results = list(
                pool.map(_compile_and_lift_one_detailed, raw_specs, chunksize=8)
            )

    for res in detailed_results:
        fam = str(res.get("family") or "v10_diverse")
        _inc(fam, "raw_specs")
        st = res.get("stages") or {}
        for k in (
            "parseable",
            "compiled_wasm",
            "lifted_ir",
            "oracle_valid",
            "wasm_equiv_passed",
            "helper_exec_verified",
            "independent_semantic_verified",
            "independent_semantic_failed",
        ):
            if st.get(k):
                _inc(fam, k)

        for r in res.get("rows") or []:
            np = _norm(r["prompt"])
            if np in forb_prompts or (_ngrams(np) & forb_5grams):
                _inc(fam, "overlap_rejected")
                continue
            if np in seen_prompts:
                _inc(fam, "exact_duplicates")
                continue
            if (
                qtok is not None
                and len(qtok.encode(format_row_prompt(r, "sig_header_v2"))) > MAX_PROMPT_TOKENS
            ):
                _inc(fam, "token_len_rejected")
                continue
            seen_prompts.add(np)
            accepted.append(r)
            by_family_admitted[fam] += 1
            _inc(fam, "admitted_total")
            if r.get("is_paraphrase") or str(r.get("source") or "").endswith("_para"):
                _inc(fam, "paraphrases_admitted")
            tier = str(r.get("verification_tier") or VERIFICATION_TIER_TRANSLATION)
            if tier == VERIFICATION_TIER_INDEPENDENT:
                _inc(fam, "admitted_independent_semantic_verified")
            else:
                _inc(fam, "admitted_translation_verified")

    _atomic_write_text(
        args.out_jsonl,
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in accepted),
    )
    dt = time.perf_counter() - t0
    report: dict[str, Any] = {
        "schema_version": "v10_verify_funnel_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "status": "ok" if totals["admitted_total"] > 0 else "failed_zero_admitted",
        "wall_time_s": round(dt, 3),
        "strict_exclusions": strict,
        "exclusion_manifest": exclusion_manifest,
        "tokenizer_manifest": tokenizer_manifest,
        "totals": totals,
        "by_family": dict(sorted(by_family_funnel.items())),
    }
    report_path = getattr(args, "report_json", None)
    if report_path is not None:
        _atomic_write_json(report_path, report)

    yield_pct = 100.0 * totals["wasm_equiv_passed"] / max(1, totals["raw_specs"])
    print(
        f"compile-lift-verify DONE: {totals['raw_specs']} raw specs -> "
        f"{totals['wasm_equiv_passed']} translation_verified ({yield_pct:.1f}%), "
        f"{totals['independent_semantic_verified']} independent_semantic_verified -> "
        f"{totals['admitted_total']} admitted "
        f"(overlap={totals['overlap_rejected']}, dup={totals['exact_duplicates']}, "
        f"tok_len={totals['token_len_rejected']}, {dt:.1f}s)"
    )
    print(f"by_family={dict(sorted(by_family_admitted.items()))}")

    if totals["admitted_total"] == 0 and not bool(getattr(args, "allow_zero_admitted", False)):
        raise RuntimeError(
            "compile-lift-verify admitted 0 examples (zero-admitted fail-closed gate triggered)"
        )
    return report


def _run_self_test() -> None:
    specs = [
        {
            "id": "st_lit_137",
            "family": "fixed_point_finance",
            "prompt": "Given signed i32 x and y, return x * y + 137 wrapped to 32 bits.",
            "paraphrase": "Compute wrapping 32-bit x * y + 137 for i32 inputs (x, y).",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "has_memory": False,
            "rust_fn": (
                'pub extern "C" fn solve(x: i32, y: i32) -> i32 { '
                "x.wrapping_mul(y).wrapping_add(137) }"
            ),
            "helper_rust_fn": None,
        },
        {
            "id": "st_slice_sum",
            "family": "twopass_slice_stats",
            "prompt": "Read-only i32 slice (ptr, len): return sum of elements strictly greater than 12 (0 if empty).",
            "paraphrase": "Given i32 slice (ptr, len), sum all values > 12 returning 0 if empty.",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "has_memory": True,
            "rust_fn": (
                'pub extern "C" fn solve(ptr: *const i32, len: i32) -> i32 { '
                "if len <= 0 { return 0; } let mut i = 0; let mut s = 0i32; "
                "while i < len { let v = unsafe { *ptr.add(i as usize) }; "
                "if v > 12 { s = s.wrapping_add(v); } i = i.wrapping_add(1); } s }"
            ),
            "helper_rust_fn": None,
        },
        {
            "id": "st_helper_comp",
            "family": "helper_composition",
            "prompt": (
                "Given i32 x with helper0(i32)->i32: return helper0(x) + 1. "
                "Helper returns triple x plus offset."
            ),
            "paraphrase": "",
            "param_types": ["i32"],
            "result_type": "i32",
            "has_memory": False,
            "rust_fn": ('pub extern "C" fn solve(x: i32) -> i32 { helper0(x).wrapping_add(1) }'),
            "helper_rust_fn": ("fn helper0(x: i32) -> i32 { x.wrapping_mul(3).wrapping_add(7) }"),
        },
    ]
    total = 0
    for sp in specs:
        detail = _compile_and_lift_one_detailed(sp)
        rows = detail["rows"]
        assert rows, f"Self-test failed on {sp['id']} (reject_stage={detail['reject_stage']})"
        total += len(rows)
        print(
            f"  [self-test] {sp['id']}: {len(rows)} rows, tok_len={len(rows[0]['tok_names'])}, "
            f"lits={rows[0]['i32_lits']}, tier={rows[0]['verification_tier']}"
        )
    assert 137 not in BUILTIN_I32_CONSTS
    sample_tagged = (
        "<PROMPT>Given i32 x, return x * 13 + 7.</PROMPT>\n"
        "<PARAPHRASE>For i32 x compute 13*x+7.</PARAPHRASE>\n"
        "<HELPER>NONE</HELPER>\n"
        '<RUST>pub extern "C" fn solve(x: i32) -> i32 { x.wrapping_mul(13).wrapping_add(7) }</RUST>'
    )
    pt = _extract_tagged_spec(sample_tagged)
    assert pt is not None and pt["helper_rust_fn"] is None and pt["param_types"] == ["i32"]
    print(f"distill_v10_diverse_cloud self-test PASSED ({total} verified Macro-IR v5 rows).")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=["generate", "compile-lift-verify", "paired-manifest"],
        default="compile-lift-verify",
    )
    parser.add_argument("--gen-backend", choices=["vllm", "transformers"], default="vllm")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model-id", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    parser.add_argument(
        "--prefix-order",
        choices=["system_fewshot", "user_fewshot"],
        default="system_fewshot",
    )
    parser.add_argument(
        "--quantization",
        choices=["auto", "fp8", "none"],
        default="auto",
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--num-prompts", type=int, default=1200)
    parser.add_argument("--num-samples", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--vllm-chunk-size", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=450)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--push-every", type=int, default=200)
    parser.add_argument("--no-remote-upload", action="store_true")
    parser.add_argument("--shard-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--paired-manifest-out", type=Path, default=None)
    parser.add_argument("--paired-manifest-in", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--hf-push-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument("--hf-push-path", default="v10/raw_30b_specs.jsonl")
    parser.add_argument("--in-jsonl", type=Path, default=Path("/tmp/vc-v10-raw-30b.jsonl"))
    parser.add_argument("--out-jsonl", type=Path, default=Path("/tmp/vc-v10-pillar-b.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--strict-exclusions", action="store_true")
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    parser.add_argument("--expected-tokenizer-sha256", default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--allow-zero-admitted", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        _run_self_test()
        return 0
    if args.phase == "paired-manifest":
        if args.paired_manifest_out is None:
            raise ValueError("--phase paired-manifest requires --paired-manifest-out")
        manifest = build_paired_manifest(
            seed=args.seed,
            prompts_per_domain=8,
            num_samples=args.num_samples,
        )
        save_paired_manifest(args.paired_manifest_out, manifest)
        print(
            f"Saved paired manifest ({manifest['total_prompts']} prompts x {manifest['num_samples']} samples "
            f"= {manifest['total_completions']} completions) -> {args.paired_manifest_out}"
        )
        return 0
    if args.phase == "generate":
        _run_generate(args)
    else:
        _run_compile_lift_verify(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
