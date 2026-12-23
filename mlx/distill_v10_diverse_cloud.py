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
from collections.abc import Sequence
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

# `distill_rust_wasm_corpus` (transitively `mlx`) and `macro_ir_codec` are imported
# lazily inside CPU-only lifting helpers so `--phase generate` runs cleanly on CUDA.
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


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower()).rstrip(".").strip()


def _ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+|[+\-*/%&|^<>=!]+", _norm(text))
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _emit_i32_v5(val: int, out: list[str], i32_lits: list[int]) -> bool:
    """Emit a `172`-vocab token sequence for signed i32 `val` using builtins or `i32_lit_k`."""
    from distill_rust_wasm_corpus import _emit_i32_const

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
    from distill_rust_wasm_corpus import (
        _collect_used_locals,
        _remap_locals_in_body,
        _rewrite_llvm_while_pattern,
    )
    from macro_ir_codec import compress_to_macro_tokens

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
            folded, _ = compress_to_macro_tokens(
                toks,
                param_types=params,
                locals=compact_locals,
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
        [0, 1, 5, 12, 25, 100],
        [-4, 0, 3, 7, 15, 42],
        [1, 2, 4, 8, 17, 250],
    )
    out: list[dict[str, Any]] = []
    for ci in range(6):
        args = [pools[(ci + pi) % len(pools)][(ci * 2 + pi) % 6] for pi in range(len(param_types))]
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


def _compile_and_lift_one(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Compile one `#![no_std]` Rust spec -> `.wasm` -> Macro-IR v5 -> dual Wasmtime verification."""
    from vectorcompiler import canonical_sig_id
    from vectorcompiler.client import ManifoldClient
    from vectorcompiler.helper_library import inspect_helper_execution
    from vectorcompiler.mask import MaskOracle

    v5_map = _v5_name_to_id()
    rust_fn = str(spec.get("rust_fn") or "").strip()
    helper_fn = spec.get("helper_rust_fn")
    prompt = str(spec.get("prompt") or "").strip()
    paraphrase = str(spec.get("paraphrase") or "").strip()
    if not rust_fn or not prompt or not _FN_SOLVE_RE.search(rust_fn):
        return []
    if helper_fn:
        helper_fn = str(helper_fn).strip()
        if not _FN_HELPER_RE.search(helper_fn) or "helper0(" not in rust_fn:
            return []
    if "std::" in rust_fn or (helper_fn and "std::" in helper_fn):
        return []
    if "println" in rust_fn or "panic!" in rust_fn:
        return []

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
            h_decl = _extract_helper0_decl(helper_fn)
            if not h_decl:
                return []
            # Combined oracle binary (real helper0 linked with solve).
            rs_p.write_text(f"{header}\n{helper_fn}\n\n{solve_export}\n", encoding="utf-8")
            if not _rustc(rs_p, wasm_p):
                return []
            # Separate helper0 & extern-solve binaries to prevent LLVM inlining during lift.
            h_rs, h_wasm = td / "h.rs", td / "h.wasm"
            h_pub = re.sub(
                r"^(?:#\[[^\]]+\]\s*)*fn\s+helper0",
                '#[unsafe(no_mangle)]\npub extern "C" fn helper0',
                helper_fn,
            )
            h_rs.write_text(f"{header}\n{h_pub}\n", encoding="utf-8")
            s_rs, s_wasm = td / "s.rs", td / "s.wasm"
            s_call = re.sub(r"\bhelper0\s*\(", "unsafe { helper0(", rust_fn)
            # Safer: wrap the entire solve body in an unsafe block via extern decl.
            _ = s_call
            s_body_src = f'{header}\nextern "C" {{ {h_decl} }}\n{solve_export}\n'
            s_rs.write_text(s_body_src, encoding="utf-8")
            if not _rustc(h_rs, h_wasm):
                return []
            if not _rustc(s_rs, s_wasm, allow_undefined=True):
                # Fallback wrapping solve body call sites if caller lacked `unsafe`.
                m_sig = _FN_SOLVE_RE.search(solve_export)
                if not m_sig:
                    return []
                wrap_src = (
                    f'{header}\nextern "C" {{ {h_decl} }}\n'
                    f"{solve_export[: m_sig.end()]} unsafe {{ {solve_export[m_sig.end() : -1]} }} }}\n"
                )
                s_rs.write_text(wrap_src, encoding="utf-8")
                if not _rustc(s_rs, s_wasm, allow_undefined=True):
                    return []
        else:
            rs_p.write_text(f"{header}\n{solve_export}\n", encoding="utf-8")
            if not _rustc(rs_p, wasm_p):
                return []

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
                        return []
                    _rewrite_import0_to_local0(list(lifted["func"]["body"]))
                    lifted["imports"] = []
                    lifted["helpers"] = [h_mod["func"]]
                else:
                    sup = mc.superopt(wasm_path=str(wasm_p), export="solve", prove=False)
                    lifted = sup["module"]
            except Exception:
                return []
            if not isinstance(lifted, dict) or lifted.get("imports"):
                return []
            helpers = list(lifted.get("helpers") or [])
            if bool(helper_fn) != bool(helpers):
                return []
            if len(helpers) > 1:
                return []
            if has_mem and lifted.get("memory_pages") is None:
                lifted["memory_pages"] = 1
            canon = _canonicalize_v5_module(lifted, i32_lits, i64_lits)
            if canon is None:
                return []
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
                return []

            seed_val = hash(str(spec.get("id") or prompt)) & 0xFFFFFFFF
            probes = _build_probe_cases(
                ptypes, has_memory=allow_mem, rust_fn=rust_fn, seed=seed_val
            )
            verified_cases: list[dict[str, Any]] = []
            distinct_outs: set[int] = set()
            is_mut = "*mut" in rust_fn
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
                    return []
                if not r_raw.get("ok") or r_raw.get("trapped"):
                    return []
                if not r_ir.get("ok") or r_ir.get("trapped"):
                    return []
                raw_v = r_raw.get("result_i32")
                ir_v = r_ir.get("result_i32")
                if raw_v is None or raw_v != ir_v:
                    return []
                if pcase.get("memory_hex"):
                    m_raw = str(r_raw.get("memory_out_hex") or "").lower()
                    m_ir = str(r_ir.get("memory_out_hex") or "").lower()
                    if m_raw and m_ir and m_raw != m_ir:
                        return []
                    if not is_mut and m_ir and m_ir != str(pcase["memory_hex"]).lower():
                        return []
                distinct_outs.add(int(ir_v))
                vc: dict[str, Any] = {
                    "args": [{"type": "i32", "value": _i32(a)} for a in pcase["args"]],
                    "expect": {"type": "i32", "value": _i32(ir_v)},
                }
                if pcase.get("memory_hex"):
                    vc["memory_hex"] = pcase["memory_hex"]
                verified_cases.append(vc)
            if len(distinct_outs) < 2:
                return []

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
                    return []

            ids = [v5_map[t] for t in toks]
            sig_id = canonical_sig_id(
                ptypes,
                rtype,
                locs=locs,
                has_memory=allow_mem,
            )
            fam = str(spec.get("family") or "v10_diverse")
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
            }
            out_rows = [base_row]
            if paraphrase and _norm(paraphrase) != _norm(prompt):
                p_i32, p_i64 = extract_prompt_literals(paraphrase)
                if p_i32 == i32_lits and p_i64 == i64_lits:
                    para_row = copy.deepcopy(base_row)
                    para_row["prompt"] = paraphrase
                    para_row["source"] = f"v10_30b_{fam}_para"
                    out_rows.append(para_row)
            return out_rows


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


def _build_gen_prompts(num_prompts: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    weighted_domains: list[tuple[str, tuple[str, ...]]] = []
    for name, weight, ideas in DOMAINS:
        for _ in range(weight):
            weighted_domains.append((name, ideas))
    prompts_meta: list[dict[str, Any]] = []
    for i in range(num_prompts):
        dname, ideas = rng.choice(weighted_domains)
        idea = rng.choice(ideas)
        c_hint = rng.choice(
            [
                "use 2 distinct non-builtin constants (primes or bps values between 11 and 997)",
                "use realistic domain constants (avoid only 0/1/2/10/100)",
                "include explicit empty/zero/boundary handling",
            ]
        )
        helper_note = (
            "IMPORTANT: This task MUST define `fn helper0(...) -> i32` in `<HELPER>` and call `helper0(...)` from `solve`."
            if dname == "helper_composition"
            else "IMPORTANT: Emit `<HELPER>NONE</HELPER>`."
        )
        user_msg = (
            f"Domain: {dname}\n"
            f"Task pattern: {idea}\n"
            f"Extra constraint: {c_hint}.\n"
            f"{helper_note}\n"
            f"Make task #{i + 1} genuinely distinct in logic and wording.\n\n"
            f"{_TAG_FEWSHOT}"
        )
        prompts_meta.append({"id": f"v10_{i:05d}", "family": dname, "user": user_msg})
    return prompts_meta


def _run_generate_vllm(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    prompts_meta = _build_gen_prompts(args.num_prompts, args.seed)
    print(
        f"[vllm] Loading {args.model_id} for {len(prompts_meta)} prompts x {args.num_samples} samples...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model_id)
    llm = LLM(
        model=args.model_id,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
    )
    sampling = SamplingParams(
        n=args.num_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
    )

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    total_parsed = 0
    total_outputs = 0
    printed_sample = False

    def _push() -> None:
        token = os.environ.get("HF_TOKEN")
        if token and args.hf_push_repo and args.hf_push_path and args.out_jsonl.is_file():
            HfApi(token=token).upload_file(
                path_or_fileobj=str(args.out_jsonl),
                path_in_repo=args.hf_push_path,
                repo_id=args.hf_push_repo,
                repo_type="dataset",
                commit_message=f"chore(v10): raw vLLM distilled specs ({total_parsed} parsed)",
            )
            print(f"  [push] -> {args.hf_push_repo}/{args.hf_push_path}", flush=True)

    chunk_sz = max(64, int(args.push_every))
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for s in range(0, len(prompts_meta), chunk_sz):
            chunk = prompts_meta[s : s + chunk_sz]
            rendered = [
                tok.apply_chat_template(
                    [
                        {"role": "system", "content": _TAG_SYSTEM_PROMPT},
                        {"role": "user", "content": it["user"]},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for it in chunk
            ]
            outputs = llm.generate(rendered, sampling)
            for it, req_out in zip(chunk, outputs, strict=True):
                for ri, comp in enumerate(req_out.outputs):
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
                    rec = {"id": f"{it['id']}_s{ri}", "family": it["family"], **parsed}
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    total_parsed += 1
            fh.flush()
            done = s + len(chunk)
            el = time.perf_counter() - t0
            rate = 100.0 * total_parsed / max(1, total_outputs)
            print(
                f"  [vllm-gen] {done:04d}/{len(prompts_meta)} parsed={total_parsed}/{total_outputs} "
                f"({rate:.1f}% unique, {el:.1f}s)",
                flush=True,
            )
            _push()
    print(f"Done vLLM generate: {total_parsed} unique specs in {time.perf_counter() - t0:.1f}s")


def _run_generate(args: argparse.Namespace) -> None:
    if args.gen_backend == "vllm":
        _run_generate_vllm(args)
        return
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    prompts_meta = _build_gen_prompts(args.num_prompts, args.seed)
    print(
        f"Loading {args.model_id} for {len(prompts_meta)} prompts x {args.num_samples} samples...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    total_parsed = 0
    done_since_push = 0
    printed_sample = False

    def _push() -> None:
        token = os.environ.get("HF_TOKEN")
        if token and args.hf_push_repo and args.hf_push_path and args.out_jsonl.is_file():
            HfApi(token=token).upload_file(
                path_or_fileobj=str(args.out_jsonl),
                path_in_repo=args.hf_push_path,
                repo_id=args.hf_push_repo,
                repo_type="dataset",
                commit_message=f"chore(v10): raw distilled specs ({total_parsed} parsed)",
            )
            print(f"  [push] -> {args.hf_push_repo}/{args.hf_push_path}", flush=True)

    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for s in range(0, len(prompts_meta), args.batch_size):
            batch = prompts_meta[s : s + args.batch_size]
            texts = [
                tok.apply_chat_template(
                    [
                        {"role": "system", "content": _TAG_SYSTEM_PROMPT},
                        {"role": "user", "content": it["user"]},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for it in batch
            ]
            enc = tok(
                texts, return_tensors="pt", padding=True, truncation=True, max_length=1024
            ).to(model.device)
            p_len = int(enc["input_ids"].shape[1])
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_return_sequences=args.num_samples,
                    pad_token_id=tok.pad_token_id,
                )
            for bi, it in enumerate(batch):
                for ri in range(args.num_samples):
                    txt = tok.decode(
                        out[bi * args.num_samples + ri, p_len:], skip_special_tokens=True
                    )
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
                    rec = {"id": f"{it['id']}_s{ri}", "family": it["family"], **parsed}
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    total_parsed += 1
            fh.flush()
            done = s + len(batch)
            done_since_push += len(batch)
            el = time.perf_counter() - t0
            eta = (el / done) * (len(prompts_meta) - done)
            print(
                f"  [gen] {done:04d}/{len(prompts_meta)} parsed={total_parsed} "
                f"({el:.1f}s, eta={eta:.0f}s)",
                flush=True,
            )
            if done_since_push >= args.push_every:
                _push()
                done_since_push = 0
    _push()
    print(f"Done generate: {total_parsed} unique specs in {time.perf_counter() - t0:.1f}s")


def _load_forbidden(extra_val_jsonl: Path | None) -> tuple[set[str], set[tuple[str, ...]]]:
    prompts: set[str] = set()
    ngrams: set[tuple[str, ...]] = set()
    for rel in (
        "benchmarks/algo_bench_v1/suite.json",
        "benchmarks/real_world_bench_v1/suite.json",
        "benchmarks/real_world_bench_v2/suite.json",
        "benchmarks/research_v1/confirmation_v2_suite.json",
        "benchmarks/research_v1/confirmation_v3_suite.json",
    ):
        p = ROOT / rel
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for t in d.get("tasks", []):
            pr = _norm(str(t.get("prompt", "")))
            if pr:
                prompts.add(pr)
                ngrams |= _ngrams(pr)
    if extra_val_jsonl is not None and extra_val_jsonl.exists():
        with extra_val_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                pr = _norm(str(row.get("prompt", "")))
                if pr:
                    prompts.add(pr)
                    ngrams |= _ngrams(pr)
    return prompts, ngrams


def _run_compile_lift_verify(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    raw_specs = [
        json.loads(line)
        for line in args.in_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        raw_specs = raw_specs[: args.limit]
    forb_prompts, forb_5grams = _load_forbidden(args.val_jsonl)

    qtok = None
    tok_cand = Path("/tmp/vc-cache/qwen3-14b-4bit/tokenizer.json")
    if tok_cand.is_file():
        from vectorcompiler.mlx_runtime import load_qwen_bpe_tokenizer
        from vectorcompiler.prompt_conditioning import format_row_prompt

        qtok = load_qwen_bpe_tokenizer(tok_cand)

    accepted: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    by_family = Counter()
    skipped_leak = 0
    skipped_tok = 0
    lifted_specs = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rows in pool.map(_compile_and_lift_one, raw_specs, chunksize=8):
            if not rows:
                continue
            lifted_specs += 1
            for r in rows:
                np = _norm(r["prompt"])
                if np in seen_prompts or np in forb_prompts or (_ngrams(np) & forb_5grams):
                    skipped_leak += 1
                    continue
                if (
                    qtok is not None
                    and len(qtok.encode(format_row_prompt(r, "sig_header_v2"))) > MAX_PROMPT_TOKENS
                ):
                    skipped_tok += 1
                    continue
                seen_prompts.add(np)
                accepted.append(r)
                by_family[r["family"]] += 1

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for r in accepted:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    dt = time.perf_counter() - t0
    yield_pct = 100.0 * lifted_specs / max(1, len(raw_specs))
    print(
        f"compile-lift-verify DONE: {len(raw_specs)} raw specs -> {lifted_specs} lifted ({yield_pct:.1f}%) "
        f"-> {len(accepted)} rows (skipped_leak={skipped_leak}, skipped_tok={skipped_tok}, {dt:.1f}s)"
    )
    print(f"by_family={dict(sorted(by_family.items()))}")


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
        rows = _compile_and_lift_one(sp)
        assert rows, f"Self-test failed on {sp['id']}"
        total += len(rows)
        print(
            f"  [self-test] {sp['id']}: {len(rows)} rows, tok_len={len(rows[0]['tok_names'])}, lits={rows[0]['i32_lits']}"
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=["generate", "compile-lift-verify"], default="compile-lift-verify"
    )
    parser.add_argument("--gen-backend", choices=["vllm", "transformers"], default="vllm")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model-id", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    parser.add_argument("--num-prompts", type=int, default=1200)
    parser.add_argument("--num-samples", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=450)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--push-every", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--hf-push-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument("--hf-push-path", default="v10/raw_30b_specs.jsonl")
    parser.add_argument("--in-jsonl", type=Path, default=Path("/tmp/vc-v10-raw-30b.jsonl"))
    parser.add_argument("--out-jsonl", type=Path, default=Path("/tmp/vc-v10-pillar-b.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return 0
    if args.phase == "generate":
        _run_generate(args)
    else:
        _run_compile_lift_verify(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
