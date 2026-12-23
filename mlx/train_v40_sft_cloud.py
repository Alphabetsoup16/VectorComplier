# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7.0",
#   "transformers>=4.49.0,<6.0.0",
#   "safetensors>=0.4.5",
#   "huggingface_hub>=0.28.0",
#   "accelerate>=1.0.0",
#   "numpy>=1.26.0",
# ]
# ///
"""Flagship `Macro-IR v4` (160-token) + `v38` Corpus Trainer & Full Evaluator (Cloud GPU).

Trains a 50%-depth upper-layer LoRA + native 160-token Wasm head on `swolf616/vectorcompiler-data-v13/v38/`,
IMMEDIATELY uploads the MLX-compatible `.safetensors` adapter checkpoint to `swolf616/vectorcompiler-v13`
BEFORE running eval (so trained weights are preserved even if eval is interrupted), then runs:
  1. `v38_val` (held-out Wasmtime-verified `Macro-IR v4` rows with per-family breakdown)
  2. `ExecutableBench-296` (Greedy + exact early-exit `FLEx-Bo8` + CUDA prefill/decode latency)
  3. `M2 sealed_600_cohort_1` (`prompt_only`, 500 compute tasks, fixed ordinal parser, `iter_locals=4`)
  4. `M2 sealed_600_cohort_2` (`prompt_only`, 500 compute tasks, fixed ordinal parser, `iter_locals=4`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import random
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint as grad_ckpt

TYPED_BOS_ID = 1
TYPED_VOCAB_NAMES: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "return",
    "end",
    "else",
    "block_void",
    "block_i32",
    "block_i64",
    "block_f32",
    "loop_void",
    "if_void",
    "if_i32",
    "if_i64",
    "if_f32",
    "i32_const_0",
    "i32_const_1",
    "i32_const_2",
    "i32_const_4",
    "i32_const_8",
    "i32_const_16",
    "i32_const_-1",
    "i64_const_0",
    "i64_const_1",
    "f32_const_0",
    "f32_const_1",
    "i32_add",
    "i32_sub",
    "i32_mul",
    "i32_and",
    "i32_or",
    "i32_xor",
    "i32_shl",
    "i32_shr_s",
    "i32_shr_u",
    "i32_eq",
    "i32_eqz",
    "i32_lt_s",
    "i32_lt_u",
    "i32_gt_s",
    "i32_gt_u",
    "i64_add",
    "i64_sub",
    "i64_mul",
    "i64_and",
    "i64_or",
    "i64_xor",
    "i64_eq",
    "i64_lt_s",
    "i64_extend_i32_s",
    "i32_wrap_i64",
    "f32_convert_i32_s",
    "i32_trunc_f32_s",
    "f32_add",
    "f32_sub",
    "f32_mul",
    "f32_div",
    "f32_gt",
    "f32_lt",
    "f32_neg",
    "f32_abs",
    "select",
    "drop",
    "local_get_0",
    "local_set_0",
    "local_get_1",
    "local_set_1",
    "local_get_2",
    "local_set_2",
    "local_get_3",
    "local_set_3",
    "br_if_0",
    "br_if_1",
    "br_if_2",
    "i32_load_0",
    "i32_load_4",
    "i32_load_8",
    "i32_load_12",
    "i32_store_0",
    "i32_store_4",
    "i32_store_8",
    "i32_store_12",
    "f32_load_0",
    "f32_load_4",
    "f32_store_0",
    "f32_store_4",
    "call_import_0",
    "call_import_1",
    "call_import_2",
    "call_import_3",
    "call_local_0",
    "call_local_1",
    "call_local_2",
    "call_local_3",
    "i32_load8_u_0",
    "i32_store8_0",
    "i64_load_0",
    "i64_store_0",
    "local_get_4",
    "local_set_4",
    "local_get_5",
    "local_set_5",
    "i32_rem_u",
    "i32_const_3",
    "i32_const_10",
    "i32_const_255",
    "for_lt_l1",
    "for_lt_l2",
    "for_lt_l3",
    "for_lt_l4",
    "for_le_l3",
    "for_end",
    "load_u8_idx",
    "load_i32_idx",
    "load_i64_idx",
    "zero_l1",
    "zero_l2",
    "acc_add_l1",
    "acc_add_l2",
    "acc_xor_l1",
    "acc_xor_l2",
    "arena_alloc",
    "arena_mark",
    "arena_reset",
    "arena_remaining",
    "store_u8_idx",
    "store_i32_idx",
    "store_i64_idx",
    "i32_div_s",
    "i32_div_u",
    "i32_rem_s",
    "i32_ne",
    "i32_le_s",
    "i32_le_u",
    "i32_ge_s",
    "i32_ge_u",
    "i32_clz",
    "i32_ctz",
    "i32_popcnt",
    "i32_rotl",
    "i32_rotr",
    "i64_div_s",
    "i64_div_u",
    "i64_rem_s",
    "i64_rem_u",
    "i64_shl",
    "i64_shr_s",
    "i64_shr_u",
    "i64_gt_s",
    "f32_sqrt",
    "local_get_6",
    "local_set_6",
    "local_get_7",
    "local_set_7",
    "i32_const_32",
    "i32_const_100",
    "f32_eq",
    "f32_le",
    "f32_ge",
    "i64_extend_i32_u",
    "i64_ne",
)
TYPED_VOCAB_SIZE = len(TYPED_VOCAB_NAMES)
TYPED_NAME_TO_ID = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES)}
TYPED_VOCAB_NAMES_V4 = TYPED_VOCAB_NAMES
TYPED_VOCAB_V5_EXTRA: tuple[str, ...] = tuple(
    [f"i32_lit_{i}" for i in range(8)] + [f"i64_lit_{i}" for i in range(4)]
)
TYPED_VOCAB_NAMES_V5: tuple[str, ...] = TYPED_VOCAB_NAMES_V4 + TYPED_VOCAB_V5_EXTRA

# Active vocab globals (default v4 / 160 tokens; switched via --ir-vocab-version v5).
ACTIVE_IR_VOCAB_VERSION = "v4"
ACTIVE_VOCAB_NAMES: tuple[str, ...] = TYPED_VOCAB_NAMES_V4
ACTIVE_VOCAB_SIZE: int = len(ACTIVE_VOCAB_NAMES)
ACTIVE_NAME_TO_ID: dict[str, int] = dict(TYPED_NAME_TO_ID)


def _configure_ir_vocab(version: str) -> None:
    global ACTIVE_IR_VOCAB_VERSION, ACTIVE_VOCAB_NAMES, ACTIVE_VOCAB_SIZE, ACTIVE_NAME_TO_ID
    if version == "v4":
        ACTIVE_IR_VOCAB_VERSION = "v4"
        ACTIVE_VOCAB_NAMES = TYPED_VOCAB_NAMES_V4
    elif version == "v5":
        ACTIVE_IR_VOCAB_VERSION = "v5"
        ACTIVE_VOCAB_NAMES = TYPED_VOCAB_NAMES_V5
    else:
        raise ValueError(f"Unsupported ir_vocab_version={version!r}; expected 'v4' or 'v5'")
    ACTIVE_VOCAB_SIZE = len(ACTIVE_VOCAB_NAMES)
    ACTIVE_NAME_TO_ID = {n: i for i, n in enumerate(ACTIVE_VOCAB_NAMES)}


_V5_BUILTIN_I32_CONSTS = frozenset({-1, 0, 1, 2, 3, 4, 8, 10, 16, 32, 100, 255})
_V5_LIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?<!\d\.)(?<!\w\.)(?<!')(?P<neg>-)?(?:(?P<hex>0[xX][0-9a-fA-F]+)|(?P<dec>[0-9]+))(?!')(?![A-Za-z0-9_])(?!\.[0-9])(?!-bit\b)",
    re.IGNORECASE,
)


def _extract_prompt_literals_v5(prompt: str) -> tuple[list[int], list[int]]:
    """Extract up to 8 i32 and 4 i64 prompt literals using shared SDK helper (with fallback)."""
    sdk_root = Path(__file__).resolve().parents[1] / "sdk" / "python"
    if sdk_root.is_dir() and str(sdk_root) not in sys.path:
        sys.path.insert(0, str(sdk_root))
    try:
        from vectorcompiler.prompt_conditioning import extract_prompt_literals

        i32_l, i64_l = extract_prompt_literals(prompt)
        return [int(v) for v in i32_l], [int(v) for v in i64_l]
    except ImportError:
        pass
    i32_lits: list[int] = []
    i64_lits: list[int] = []
    seen_i32: set[int] = set()
    seen_i64: set[int] = set()
    text = str(prompt)
    for m in _V5_LIT_RE.finditer(text):
        neg_raw = m.group("neg")
        hex_raw = m.group("hex")
        dec_raw = m.group("dec")
        val = int(hex_raw, 16) if hex_raw is not None else int(dec_raw, 10)
        if neg_raw is not None:
            start = m.start()
            prev = text[start - 1] if start > 0 else ""
            if start == 0 or prev in " \t\n([,{:=;<>+-*/%&|^!~?":
                val = -val
        if val in _V5_BUILTIN_I32_CONSTS:
            continue
        if -0x80000000 <= val <= 0xFFFFFFFF:
            wrapped = _i32(val)
            if wrapped in _V5_BUILTIN_I32_CONSTS:
                continue
            if wrapped not in seen_i32 and len(i32_lits) < 8:
                seen_i32.add(wrapped)
                i32_lits.append(wrapped)
        elif -0x8000000000000000 <= val <= 0xFFFFFFFFFFFFFFFF:
            wrapped64 = _i64(val)
            if wrapped64 not in seen_i64 and len(i64_lits) < 4:
                seen_i64.add(wrapped64)
                i64_lits.append(wrapped64)
    return i32_lits, i64_lits


def _resolve_task_lits_v5(task: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Return prompt-derived `(i32_lits, i64_lits)` and reject mismatched cached values."""
    exp_i32, exp_i64 = _extract_prompt_literals_v5(str(task.get("prompt") or ""))
    has_i32 = task.get("i32_lits") is not None
    has_i64 = task.get("i64_lits") is not None
    if has_i32 or has_i64:
        got_i32 = [_i32(int(v)) for v in (task.get("i32_lits") or [])] if has_i32 else exp_i32
        got_i64 = [_i64(int(v)) for v in (task.get("i64_lits") or [])] if has_i64 else exp_i64
        if got_i32 != exp_i32 or got_i64 != exp_i64:
            raise ValueError(
                f"Cached prompt literals mismatch extract_prompt_literals(prompt) "
                f"(cached=({got_i32}, {got_i64}) != extracted=({exp_i32}, {exp_i64}))"
            )
    return exp_i32, exp_i64


def _format_sig_header_v2_row(row: dict[str, Any]) -> str:
    """Format row prompt with `sig_header_v2` (sig_header_v1 + prompt-extracted literal table)."""
    i32_lits, i64_lits = _resolve_task_lits_v5(row)
    base = _format_sig_header_v1(row)
    if not i32_lits and not i64_lits:
        return base
    raw = str(row["prompt"]).strip()
    close_idx = base.find("] ")
    if close_idx == -1:
        return base
    extra: list[str] = []
    if i32_lits:
        extra.append("lits:" + ",".join(f"L{k}={v}" for k, v in enumerate(i32_lits)))
    if i64_lits:
        extra.append("lits64:" + ",".join(f"M{k}={v}" for k, v in enumerate(i64_lits)))
    return f"{base[:close_idx]} {' '.join(extra)}] {raw}"


def _format_prompt_for_active_ir(row: dict[str, Any]) -> str:
    if ACTIVE_IR_VOCAB_VERSION == "v5":
        return _format_sig_header_v2_row(row)
    return _format_sig_header_v1(row)


MAX_SEQ_LEN = 128
MAX_PROMPT_LEN = 160
ALL_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MLP_PROJS = frozenset(("gate_proj", "up_proj", "down_proj"))


def _format_sig_header_v1(row: dict[str, Any]) -> str:
    raw = str(row["prompt"]).strip()
    ptypes = [str(p) for p in (row.get("param_types") or ["i32"])]
    rtype = str(row.get("result_type") or "i32")
    locs = [str(x) for x in (row.get("locals") or [])]
    has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
    parts = [f"fn({','.join(ptypes)})->{rtype}"]
    if locs:
        parts.append(f"loc[{len(ptypes)}..{len(ptypes) + len(locs) - 1}]:{','.join(locs)}")
    if has_mem:
        parts.append("mem")
    if row.get("helpers"):
        hl = []
        for idx, h in enumerate(row["helpers"]):
            sig = h["sig"] if isinstance(h.get("sig"), dict) else h
            hp = ",".join(str(x) for x in (sig.get("params") or []))
            hr = str((sig.get("results") or ["i32"])[0])
            hl.append(f"h{idx}({hp})->{hr}")
        parts.append("help:" + ";".join(hl))
    if row.get("imports"):
        il = []
        for idx, imp in enumerate(row["imports"]):
            sig = imp.get("sig")
            if isinstance(sig, dict):
                ip = ",".join(str(x) for x in (sig.get("params") or []))
                ir = str((sig.get("results") or ["i32"])[0])
            else:
                ip = ",".join(["i32"] * int(imp.get("params", 1)))
                ir = str(imp.get("result", "i32"))
            il.append(f"i{idx}:{imp.get('name') or f'i{idx}'}({ip})->{ir}")
        parts.append("imp:" + ";".join(il))
    return f"[{' '.join(parts)}] {raw}"


# Exact canonical prompt_only interface inference matching sdk/python/vectorcompiler/interface_extractor.py
def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _i64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


def _row_sig_id(row: dict[str, Any]) -> int:
    return _sig_id_for(
        [str(p) for p in (row.get("param_types") or ["i32"])],
        str(row.get("result_type") or "i32"),
        [str(x) for x in (row.get("locals") or [])],
        bool(row.get("has_memory")) or (row.get("memory_pages") is not None),
    )


def _norm_split_prompt(text: str) -> str:
    """Operator-preserving prompt normalization (keeps + - * / % & | ^ << >> < > <= >= == !=)."""
    return re.sub(r"\s+", " ", str(text).strip().lower()).rstrip(".").strip()


_EQ_CMP_RE = re.compile(r"(?:==|!=|\bequal to\b)", re.I)


def _sig_id_for(
    param_types: list[str],
    result_type: str,
    locs: list[str] | None = None,
    has_memory: bool = False,
) -> int:
    if has_memory:
        return 3
    if result_type == "i64" or "i64" in param_types:
        return 1
    if result_type == "f32" or "f32" in param_types:
        return 2
    if locs:
        return 4
    return 0


_ITERATIVE_HINT_RE = re.compile(
    r"\b("
    r"loop|iterate|iterations?|iterative|factorial|fibonacci|lucas|tribonacci|pell|padovan|"
    r"catalan|binomial|choose|ncr|gcd|greatest common divisor|lcm|totient|coprime|modpow|"
    r"modular|popcount|set bits|1-bits|bit count|reverse bits|bit reversal|gray|parity|"
    r"collatz|divisor|divisors|prime|primes|triangular|series|harmonic|palindrome|"
    r"double sum|nested|product of|sum of|sum 1|from\s+\d+\s+to|up to|between|"
    r"power|exponent|sqrt|isqrt|square root|digits?|steps?|reach 1|recurrence|"
    r"prefix|running|cumulative|subarray|kadane|inversions?|peaks?|count|until|while|repeat"
    r")\b|\.\.\.|<=.*\bi\b|\bi\s*<=|\bfor\s+\w+\s+in\b|\^\d+\b|\*\*\s*\d",
    re.IGNORECASE,
)
_SMALL_COEFF_TOKS = frozenset(("2", "3", "4", "5"))
_ANCHOR_LITERAL_TOKS = frozenset(("-1", "0", "1", "2", "3", "4", "8", "16", "31", "32", "255"))
_BITWISE_PREFIX_RE = re.compile(r"(?:&|<<|>>|%|\bmod\b)\s*$", re.IGNORECASE)
_ANCHOR_PREFIX_RE = re.compile(
    r"(?:f\(|fib\(|a\(|==|!=|<=|>=|=|<|>|\breturn|\belse|\breach|\bmod|"
    r"\bdivisible by|\bmultiple of|\bbase|\bstep)\s*$",
    re.IGNORECASE,
)
_TYPE_DIM_SUFFIX_RE = re.compile(r"^(?:-bit|x2|x3|-way|-input|-element)\b", re.I)
_POSITIONAL_NOUN_RE = re.compile(
    r"^(?:st|nd|rd|th)\s+(?:byte|element|item|bit|half|part|pass|phase|word|arg|param|input)\b",
    re.I,
)
_BYTE_ARRAY_RE = re.compile(r"\b(?:bytes?|u8|uint8|ascii|chars?|characters?)\b", re.I)
_I64_ARRAY_RE = re.compile(r"\b(?:i64|int64|64-bit\s+(?:array|slice|integers?|elements?))\b", re.I)
_TWO_ARRAY_ELEMENTWISE_RE = re.compile(
    r"\b(?:dot|dot product|inner product|l1|l2|squared|distance|hamming|equal|matching|elementwise|pairwise|zip|diff)\b",
    re.I,
)
_SCALAR_I64_RE = re.compile(r"\b(?:i64|int64|64-bit)\b", re.I)
_SCALAR_F32_RE = re.compile(r"\b(?:f32|float|floating(?:-point)?)\b", re.I)
_INT_SQRT_RE = re.compile(r"\b(?:isqrt|integer square root|floor\s*\(\s*sqrt)\b", re.I)
_INT_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(-?(?:0x[0-9a-fA-F]+|0b[01]+|\d+))(?:(?=(?:st|nd|rd|th)\b)|(?![A-Za-z0-9_]))",
    re.IGNORECASE,
)
_ARRAY_LITERAL_RE = re.compile(
    r"\[\s*(-?(?:0x[0-9a-fA-F]+|0b[01]+|\d+)(?:\s*,\s*-?(?:0x[0-9a-fA-F]+|0b[01]+|\d+))*)\s*\]",
    re.IGNORECASE,
)
_FLOAT_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+\.\d+)(?![A-Za-z0-9_])")
_EXPLICIT_VAR_DEF_RE = re.compile(r"\b([a-z])\s*=\s*-?(?:0x[0-9a-fA-F]+|0b[01]+|\d+)\b", re.I)
_RECURRENCE_CUE_RE = re.compile(r"\b(?:f|fib|a|t|p)\(\s*\d+\s*\)\s*=", re.I)
_FORMAT_CUE_RE = re.compile(r"\b(?:hex|hexadecimal|bool|boolean|true|false|json|even|flag)\b", re.I)


def _parse_int_lit(tok: str) -> int:
    s = tok.strip().lower()
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    if s.startswith("0x"):
        v = int(s, 16)
    elif s.startswith("0b"):
        v = int(s, 2)
    else:
        v = int(s, 10)
    return -v if neg else v


def _is_syntactic_literal_constant(prompt: str, tok: str, start: int, end: int) -> bool:
    before_2 = prompt[max(0, start - 2) : start]
    before_4 = prompt[max(0, start - 4) : start]
    before_16 = prompt[max(0, start - 16) : start].lower()
    after_12 = prompt[end : end + 12]
    nt = tok.lower()
    if before_2.endswith("^") or before_2.endswith("**"):
        return True
    if nt in _SMALL_COEFF_TOKS and re.match(r"\s*\*", after_12):
        return True
    if _BITWISE_PREFIX_RE.search(before_4) or re.search(r"\bmod\s+$", before_16):
        return True
    if _TYPE_DIM_SUFFIX_RE.match(after_12) or (
        nt in ("1", "2", "3") and _POSITIONAL_NOUN_RE.match(after_12)
    ):
        return True
    if nt == "1" and before_4.rstrip().endswith("-") and after_12.lstrip().startswith(")"):
        return True
    if re.match(r"\s*\+\s*2\s*\+", after_12) and nt == "1":
        return True
    if nt == "2" and re.match(r"\s*\+\s*\.\.\.", after_12):
        return True
    if nt in ("0", "1") and before_16.endswith("from ") and re.match(r"\s+to\b", after_12, re.I):
        return True
    return nt in _ANCHOR_LITERAL_TOKS and bool(_ANCHOR_PREFIX_RE.search(before_16))


def _substitute_args(
    prompt: str,
    token_matches: list[re.Match[str]],
    *,
    skip_literals: bool,
    var_names: tuple[str, ...] = ("a", "b", "c", "d"),
    reuse_identical: bool = False,
) -> tuple[str, list[int]]:
    arg_vals: list[int] = []
    val_to_var: dict[int, str] = {}
    rebuilt_parts: list[str] = []
    cursor = 0
    for m in token_matches:
        tok = m.group(1)
        start, end = m.span(1)
        if skip_literals and _is_syntactic_literal_constant(prompt, tok, start, end):
            continue
        val = _parse_int_lit(tok)
        if reuse_identical and val in val_to_var:
            vname = val_to_var[val]
        elif len(arg_vals) < len(var_names):
            vname = var_names[len(arg_vals)]
            val_to_var[val] = vname
            arg_vals.append(val)
        else:
            continue
        rebuilt_parts.append(prompt[cursor:start])
        rebuilt_parts.append(vname)
        cursor = end
    rebuilt_parts.append(prompt[cursor:])
    return "".join(rebuilt_parts), arg_vals


def _pack_arr_bytes(elems: list[int], elem_kind: str) -> bytes:
    if elem_kind == "u8":
        return bytes(v & 0xFF for v in elems)
    if elem_kind == "i64":
        return b"".join(struct.pack("<q", _i64(v)) for v in elems)
    return b"".join(struct.pack("<i", _i32(v)) for v in elems)


def _load_iface_extractor_np(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    with path.open("rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        hdr = json.loads(fh.read(n).decode("utf-8"))
        blob = fh.read()
    meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    tens: dict[str, np.ndarray] = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        dt = np.float16 if info["dtype"] == "F16" else np.float32
        s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        arr = np.frombuffer(blob, dtype=dt, count=(e - s) // np.dtype(dt).itemsize, offset=s)
        tens[k] = np.array(
            arr.reshape(tuple(int(d) for d in info["shape"])), dtype=np.float32, copy=True
        )
    return tens, meta


def _predict_iface_np(
    tens: dict[str, np.ndarray], h_split: np.ndarray
) -> tuple[int, float, str, float]:
    hs = np.asarray(h_split, dtype=np.float32)
    if hs.ndim == 3:
        hs = hs[0]
    pq = tens["pool_q"]
    sc = (hs @ pq) / math.sqrt(float(hs.shape[1]))
    sc = sc - np.max(sc)
    w = np.exp(sc) / np.sum(np.exp(sc))
    feat = np.concatenate([w @ hs, hs[-1]], axis=0)
    rms = float(np.sqrt(np.mean(feat * feat) + 1e-6))
    xn = (feat / rms) * tens["norm_w"]
    hr = xn @ tens["w1"].T + tens["b1"]
    h = 0.5 * hr * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (hr + 0.044715 * (hr**3))))
    lp = h @ tens["w_locs"].T + tens["b_locs"]
    lp = np.exp(lp - np.max(lp))
    lp /= np.sum(lp)
    fp = h @ tens["w_fmt"].T + tens["b_fmt"]
    fp = np.exp(fp - np.max(fp))
    fp /= np.sum(fp)
    n_locs = (0, 2, 4)[int(np.argmax(lp))]
    needs_prob = float(lp[1] + lp[2])
    fmts = ("int", "hex", "bool", "json_even")
    fi = int(np.argmax(fp))
    return n_locs, needs_prob, fmts[fi], float(fp[fi])


def _infer_interface_from_prompt(
    prompt: str,
    *,
    iter_locals: int = 4,
    iface_tens: dict[str, np.ndarray] | None = None,
    h_split: np.ndarray | None = None,
) -> dict[str, Any]:
    low = prompt.lower()
    if "json" in low and "even" in low:
        out_fmt = "json_even"
    elif "in hex" in low or "hexadecimal" in low:
        out_fmt = "hex"
    elif "true or false" in low:
        out_fmt = "bool"
    else:
        out_fmt = "int"

    n_locs_pred, needs_prob = 0, 0.0
    if iface_tens is not None and h_split is not None:
        n_locs_pred, needs_prob, fp_name, fp_prob = _predict_iface_np(iface_tens, h_split)
        if out_fmt == "int" and fp_prob >= 0.85 and _FORMAT_CUE_RE.search(prompt):
            out_fmt = fp_name

    min_mem_locs = max(3, int(iter_locals))
    arr_matches = list(_ARRAY_LITERAL_RE.finditer(prompt))
    if arr_matches:
        elem_kind = (
            "u8"
            if _BYTE_ARRAY_RE.search(prompt)
            else ("i64" if _I64_ARRAY_RE.search(prompt) else "i32")
        )
        arr_elems = [[_parse_int_lit(x) for x in m.group(1).split(",")] for m in arr_matches[:2]]
        locs = ["i32"] * min_mem_locs
        if len(arr_elems) == 2:
            b0 = _pack_arr_bytes(arr_elems[0], elem_kind)
            pad_len = (4 - (len(b0) % 4)) % 4
            offset_b = len(b0) + pad_len
            b1 = _pack_arr_bytes(arr_elems[1], elem_kind)
            mem_hex = (b0 + (b"\x00" * pad_len) + b1).hex()
            cleaned = _ARRAY_LITERAL_RE.sub(f"{elem_kind} slice", prompt, count=2)
            if len(arr_elems[0]) == len(arr_elems[1]) and _TWO_ARRAY_ELEMENTWISE_RE.search(prompt):
                ptypes = ["i32", "i32", "i32"]
                targs = [
                    {"type": "i32", "value": 0},
                    {"type": "i32", "value": offset_b},
                    {"type": "i32", "value": len(arr_elems[0])},
                ]
            else:
                ptypes = ["i32", "i32", "i32", "i32"]
                targs = [
                    {"type": "i32", "value": 0},
                    {"type": "i32", "value": len(arr_elems[0])},
                    {"type": "i32", "value": offset_b},
                    {"type": "i32", "value": len(arr_elems[1])},
                ]
            rtype = "i64" if elem_kind == "i64" and "count" not in low else "i32"
            return {
                "prompt": f"Return {rtype} result for: {cleaned}",
                "param_types": ptypes,
                "result_type": rtype,
                "locals": locs,
                "has_memory": True,
                "sig_id": _sig_id_for(ptypes, rtype, locs, True),
                "typed_args": targs,
                "memory_hex": mem_hex,
                "output_format": out_fmt,
            }

        m0 = arr_matches[0]
        elems0 = arr_elems[0]
        mem_hex = _pack_arr_bytes(elems0, elem_kind).hex()
        ph = "__VC_SLICE_0__"
        masked = prompt[: m0.start()] + ph + prompt[m0.end() :]
        smatches = [
            om
            for om in _INT_TOKEN_RE.finditer(masked)
            if not _is_syntactic_literal_constant(masked, om.group(1), om.span(1)[0], om.span(1)[1])
        ]
        if smatches:
            sub_out, extra_vals = _substitute_args(
                masked,
                smatches[:2],
                skip_literals=False,
                var_names=("c", "d"),
                reuse_identical=False,
            )
            cleaned = sub_out.replace(ph, f"{elem_kind} slice (ptr, len)")
            ptypes = ["i32"] * (2 + len(extra_vals))
            targs = [
                {"type": "i32", "value": 0},
                {"type": "i32", "value": len(elems0)},
                *[{"type": "i32", "value": _i32(v)} for v in extra_vals],
            ]
        else:
            cleaned = masked.replace(ph, f"{elem_kind} slice (ptr, len)")
            ptypes = ["i32", "i32"]
            targs = [{"type": "i32", "value": 0}, {"type": "i32", "value": len(elems0)}]
        rtype = "i64" if elem_kind == "i64" and "count" not in low else "i32"
        return {
            "prompt": f"Return {rtype} result for: {cleaned}",
            "param_types": ptypes,
            "result_type": rtype,
            "locals": locs,
            "has_memory": True,
            "sig_id": _sig_id_for(ptypes, rtype, locs, True),
            "typed_args": targs,
            "memory_hex": mem_hex,
            "output_format": out_fmt,
        }

    fmatches = list(_FLOAT_TOKEN_RE.finditer(prompt))
    if not _INT_SQRT_RE.search(prompt) and fmatches:
        vnames = ("a", "b", "c", "d")
        fvals: list[float] = []
        parts: list[str] = []
        cur = 0
        for fm in fmatches[:4]:
            fvals.append(float(fm.group(1)))
            parts.append(prompt[cur : fm.start(1)])
            parts.append(vnames[len(fvals) - 1])
            cur = fm.end(1)
        parts.append(prompt[cur:])
        symbolic = re.sub(r"\s*Answer true or false\.?", "", "".join(parts), flags=re.I)
        symbolic = re.sub(r"\s*in hex(?:adecimal)?\.?", "", symbolic, flags=re.I).strip()
        ptypes = ["f32"] * len(fvals)
        locs_f = ["i32"] * n_locs_pred if (needs_prob >= 0.65 and n_locs_pred > 0) else []
        targs = [
            {"type": "f32", "value": float(struct.unpack("<f", struct.pack("<f", v))[0])}
            for v in fvals
        ]
        return {
            "prompt": symbolic,
            "param_types": ptypes,
            "result_type": "f32",
            "locals": locs_f,
            "has_memory": False,
            "sig_id": _sig_id_for(ptypes, "f32", locs_f, False),
            "typed_args": targs,
            "memory_hex": None,
            "output_format": out_fmt,
        }

    token_matches = list(_INT_TOKEN_RE.finditer(prompt))
    reuse_same = not bool(_EQ_CMP_RE.search(prompt))
    symbolic, arg_vals = _substitute_args(
        prompt, token_matches, skip_literals=True, reuse_identical=reuse_same
    )
    if not arg_vals and token_matches:
        symbolic, arg_vals = _substitute_args(
            prompt, token_matches, skip_literals=False, reuse_identical=reuse_same
        )
    symbolic = re.sub(r"\s*Answer true or false\.?", "", symbolic, flags=re.I)
    symbolic = re.sub(r"\s*in hex(?:adecimal)?\.?", "", symbolic, flags=re.I)
    symbolic = re.sub(
        r"Return JSON object for\s+(.+?)\s+with even flag\.?",
        r"Return i32 \1.",
        symbolic,
        flags=re.I,
    ).strip()
    if not arg_vals:
        arg_vals = [0, 0]
    is_i64 = bool(
        _SCALAR_I64_RE.search(prompt) or any(v > 0xFFFFFFFF or v < -0x80000000 for v in arg_vals)
    )
    ptype = "i64" if is_i64 else "i32"
    param_types = [ptype] * len(arg_vals)
    locs = ["i32"] * max(0, int(iter_locals)) if _ITERATIVE_HINT_RE.search(prompt) else []
    if needs_prob >= 0.65 and n_locs_pred > len(locs):
        locs = ["i32"] * n_locs_pred
    targs = (
        [{"type": "i64", "value": _i64(v)} for v in arg_vals]
        if is_i64
        else [{"type": "i32", "value": _i32(v)} for v in arg_vals]
    )
    return {
        "prompt": symbolic,
        "param_types": param_types,
        "result_type": ptype,
        "locals": locs,
        "has_memory": False,
        "sig_id": _sig_id_for(param_types, ptype, locs, False),
        "typed_args": targs,
        "memory_hex": None,
        "output_format": out_fmt,
    }


def _format_live_result(val: int | float, output_format: str, result_type: str = "i32") -> str:
    if result_type == "f32" or isinstance(val, float):
        return f"{float(val):.6g}"
    if result_type == "i64":
        v64 = _i64(int(val))
        if output_format == "hex":
            return hex(v64 & 0xFFFFFFFFFFFFFFFF)
        if output_format == "bool":
            return "true" if v64 != 0 else "false"
        if output_format == "json_even":
            return json.dumps({"value": v64, "even": (v64 % 2 == 0)}, separators=(",", ":"))
        return str(v64)
    v32 = _i32(int(val))
    if output_format == "hex":
        return hex(v32 & 0xFFFFFFFF)
    if output_format == "bool":
        return "true" if v32 != 0 else "false"
    if output_format == "json_even":
        return json.dumps({"value": v32, "even": (v32 % 2 == 0)}, separators=(",", ":"))
    return str(v32)


def _try_import_native_batch() -> Any | None:
    import importlib

    for mod_name in ("vectorcompiler._vc_py", "_vc_py"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if callable(getattr(mod, "mask_step_batch", None)) and callable(
            getattr(mod, "eval_cases_batch", None)
        ):
            return mod
    return None


def _resolve_manifold_bin(data_dir: Path, bin_subdir: str = "bin") -> Path:
    sub = data_dir / bin_subdir
    for name in ("manifold", "manifold-linux-x86_64"):
        cand = sub / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"No manifold binary found under {sub} (checked 'manifold' and 'manifold-linux-x86_64')"
    )


def _maybe_install_vc_py_wheel(data_dir: Path, *, bin_subdir: str = "bin") -> bool:
    import sys

    if _try_import_native_batch() is not None:
        return True
    candidates: list[Path] = []
    env_whl = os.environ.get("VC_PY_WHEEL")
    if env_whl:
        candidates.append(Path(env_whl))
    bin_dir = data_dir / bin_subdir
    if bin_dir.is_dir():
        candidates.extend(sorted(bin_dir.glob("vectorcompiler_native-*.whl")))
    for whl in candidates:
        if not whl.is_file():
            continue
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", str(whl)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and _try_import_native_batch() is not None:
            print(f"Installed native PyO3 accelerator wheel: {whl.name}", flush=True)
            return True
    return False


class _ManifoldPool:
    def __init__(
        self,
        binary: Path,
        *,
        n_mask: int = 4,
        n_exec: int = 4,
        prefer_native: bool = True,
    ) -> None:
        self._binary = binary
        self._env = {**os.environ, "RUST_LOG": "error"}
        self._native: Any | None = _try_import_native_batch() if prefer_native else None
        self._mask_procs: list[subprocess.Popen[str]] = []
        self._exec_procs: list[subprocess.Popen[str]] = []
        self._mask_q: queue.Queue[subprocess.Popen[str]] = queue.Queue()
        self._exec_q: queue.Queue[subprocess.Popen[str]] = queue.Queue()
        if self._native is not None:
            print(
                f"ManifoldPool: using native PyO3 batch accelerator ({self._native.abi_version()})",
                flush=True,
            )
            return
        for _ in range(n_mask):
            p = subprocess.Popen(
                [str(binary), "mask-server"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=self._env,
            )
            self._mask_procs.append(p)
            self._mask_q.put(p)
        for _ in range(n_exec):
            self._spawn_exec_proc()

    def _spawn_exec_proc(self) -> subprocess.Popen[str]:
        p = subprocess.Popen(
            [str(self._binary), "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=self._env,
        )
        assert p.stdin is not None and p.stdout is not None
        p.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "vc-v38-flagship", "version": "1.0"},
                    },
                }
            )
            + "\n"
        )
        p.stdin.flush()
        p.stdout.readline()
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        p.stdin.flush()
        self._exec_procs.append(p)
        self._exec_q.put(p)
        return p

    @staticmethod
    def _build_mask_req(
        task: dict[str, Any], prefix_names: list[str], *, decode: bool
    ) -> tuple[dict[str, Any], list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
        locs = list(task.get("locals") or [])
        has_mem = bool(task.get("has_memory")) or (task.get("memory_pages") is not None)
        helpers = list(task.get("helpers") or []) or None
        imports = list(task.get("imports") or []) or None
        f_helpers = [h["sig"] if isinstance(h.get("sig"), dict) else h for h in (helpers or [])]
        f_imports = []
        for imp in imports or []:
            if isinstance(imp.get("params"), int):
                f_imports.append(imp)
            else:
                sig = imp.get("sig") or {}
                f_imports.append(
                    {
                        "module": imp["module"],
                        "name": imp["name"],
                        "params": len(sig.get("params") or []),
                        "result": str((sig.get("results") or ["i32"])[0]),
                    }
                )
        req: dict[str, Any] = {
            "mode": "typed_wasm",
            "param_types": list(task["param_types"]),
            "result_type": str(task["result_type"]),
            "num_locals": len(locs),
            "locals": locs,
            "allow_memory": has_mem,
            "max_body_tokens": MAX_SEQ_LEN,
            "max_control_depth": 6,
            "imports": f_imports,
            "helpers": f_helpers,
            "prefix_names": prefix_names,
            "decode": decode,
        }
        if ACTIVE_IR_VOCAB_VERSION == "v5":
            i32_lits, i64_lits = _resolve_task_lits_v5(task)
            req["i32_lits"] = i32_lits
            req["i64_lits"] = i64_lits
        return req, helpers, imports

    def close(self) -> None:
        for p in (*self._mask_procs, *self._exec_procs):
            try:
                if p.stdin:
                    p.stdin.close()
                p.wait(timeout=3)
            except Exception:
                p.kill()

    def query_mask_batch(
        self, items: list[tuple[dict[str, Any], list[str], bool]]
    ) -> list[tuple[list[int], dict[str, Any] | None]]:
        if not items:
            return []
        if self._native is not None:
            reqs: list[dict[str, Any]] = []
            extras: list[tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None]] = []
            for task, prefix_names, decode in items:
                req, helpers, imports = self._build_mask_req(task, prefix_names, decode=decode)
                reqs.append(req)
                extras.append((helpers, imports))
            raw = self._native.mask_step_batch(json.dumps(reqs, separators=(",", ":")))
            parsed = json.loads(raw)
            out: list[tuple[list[int], dict[str, Any] | None]] = []
            for resp, (helpers, imports) in zip(parsed, extras, strict=True):
                if not isinstance(resp, dict) or not resp.get("ok"):
                    out.append(([], None))
                    continue
                ids = [
                    ACTIVE_NAME_TO_ID[n]
                    for n in (resp.get("valid_token_names") or [])
                    if n in ACTIVE_NAME_TO_ID
                ]
                mod = resp.get("module") if isinstance(resp.get("module"), dict) else None
                if mod is not None:
                    if helpers:
                        mod["helpers"] = helpers
                    if imports:
                        mod["imports"] = imports
                out.append((ids, mod))
            return out
        return [
            self.query_mask(task, prefix_names, decode=decode)
            for task, prefix_names, decode in items
        ]

    def query_mask(
        self, task: dict[str, Any], prefix_names: list[str], *, decode: bool
    ) -> tuple[list[int], dict[str, Any] | None]:
        if self._native is not None:
            return self.query_mask_batch([(task, prefix_names, decode)])[0]
        proc = self._mask_q.get()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            req, helpers, imports = self._build_mask_req(task, prefix_names, decode=decode)
            proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                return [], None
            resp = json.loads(line)
            if not resp.get("ok"):
                return [], None
            res = resp.get("result") or resp
            ids = [
                ACTIVE_NAME_TO_ID[n]
                for n in (res.get("valid_token_names") or [])
                if n in ACTIVE_NAME_TO_ID
            ]
            mod = res.get("module") if isinstance(res.get("module"), dict) else None
            if mod is not None:
                if helpers:
                    mod["helpers"] = helpers
                if imports:
                    mod["imports"] = imports
            return ids, mod
        finally:
            self._mask_q.put(proc)

    def eval_cases_batch(
        self, items: list[tuple[dict[str, Any] | None, list[dict[str, Any]]]]
    ) -> list[dict[str, Any]]:
        if not items:
            return []
        if self._native is not None:
            reqs = [
                {"ir": mod if isinstance(mod, dict) else None, "cases": cases, "fuel": 300_000}
                for mod, cases in items
            ]
            raw = self._native.eval_cases_batch(json.dumps(reqs, separators=(",", ":")))
            parsed = json.loads(raw)
            return [
                {
                    "all_passed": bool(r.get("all_passed", False)),
                    "pass_rate": float(r.get("pass_rate", 0.0)),
                    "trapped": bool(r.get("trapped", False)),
                    "passed": int(r.get("passed", 0)),
                }
                for r in parsed
            ]
        return [self.eval_cases_detailed(mod, cases) for mod, cases in items]

    def eval_cases_detailed(
        self, mod: dict[str, Any] | None, cases: list[dict[str, Any]]
    ) -> dict[str, Any]:
        if self._native is not None:
            return self.eval_cases_batch([(mod, cases)])[0]
        if not isinstance(mod, dict) or not cases:
            return {"all_passed": False, "pass_rate": 0.0, "trapped": False, "passed": 0}
        proc = self._exec_q.get()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            has_imp = bool(mod.get("imports"))
            passed = 0
            trapped = False
            for ci, c in enumerate(cases, start=10):
                raw_args = c["args"]
                typed_args = [
                    a if isinstance(a, dict) and "type" in a else {"type": "i32", "value": int(a)}
                    for a in raw_args
                ]
                payload: dict[str, Any] = {
                    "ir": mod,
                    "typed_args": typed_args,
                    "fuel": 300_000,
                    "link_builtin": has_imp,
                    "trace": False,
                }
                if c.get("memory_hex") is not None:
                    payload["memory_hex"] = c["memory_hex"]
                exp_mem = c.get("expect_memory_hex")
                if exp_mem is not None:
                    payload["expect_memory_hex"] = str(exp_mem)
                    payload["read_memory_len"] = int(
                        c.get("read_memory_len") or max(8, len(str(exp_mem)) // 2)
                    )
                elif c.get("read_memory_len") is not None:
                    payload["read_memory_len"] = int(c["read_memory_len"])
                req = {
                    "jsonrpc": "2.0",
                    "id": ci,
                    "method": "tools/call",
                    "params": {"name": "manifold_run", "arguments": payload},
                }
                proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    continue
                res = json.loads(line).get("result") or {}
                out = res.get("structuredContent")
                if not isinstance(out, dict):
                    for item in res.get("content") or []:
                        if isinstance(item, dict) and item.get("type") == "text":
                            try:
                                out = json.loads(item["text"])
                                break
                            except Exception:
                                pass
                if not isinstance(out, dict) or not out.get("ok") or out.get("trapped"):
                    if isinstance(out, dict) and out.get("trapped"):
                        trapped = True
                    continue
                got = out.get("result_scalar") or {}
                want = c.get("expect")
                gv = got.get("value")
                scalar_ok = False
                if gv is not None:
                    if isinstance(want, dict):
                        ty, wv = want.get("type"), want.get("value")
                        if (
                            got.get("type") == ty
                            and wv is not None
                            and (
                                (ty in ("i32", "i64") and int(gv) == int(wv))
                                or (
                                    ty not in ("i32", "i64")
                                    and not math.isnan(float(gv))
                                    and abs(float(gv) - float(wv)) <= 1e-4
                                )
                            )
                        ):
                            scalar_ok = True
                    elif gv == want:
                        scalar_ok = True
                if exp_mem is not None:
                    mem_ok = bool(out.get("matched_expect", False))
                    if scalar_ok and mem_ok:
                        passed += 1
                elif scalar_ok:
                    passed += 1
            return {
                "all_passed": passed == len(cases),
                "pass_rate": passed / len(cases),
                "trapped": trapped,
                "passed": passed,
            }
        finally:
            self._exec_q.put(proc)

    def run_single(
        self,
        mod: dict[str, Any] | None,
        typed_args: list[dict[str, Any]],
        memory_hex: str | None = None,
    ) -> tuple[bool, int | None, bool]:
        if not isinstance(mod, dict):
            return False, None, False
        if not self._exec_procs:
            self._spawn_exec_proc()
        proc = self._exec_q.get()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            payload: dict[str, Any] = {
                "ir": mod,
                "typed_args": typed_args,
                "fuel": 300_000,
                "link_builtin": bool(mod.get("imports")),
                "trace": False,
            }
            if memory_hex is not None:
                payload["memory_hex"] = memory_hex
            req = {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "manifold_run", "arguments": payload},
            }
            proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                return False, None, False
            res = json.loads(line).get("result") or {}
            out = res.get("structuredContent")
            if not isinstance(out, dict):
                for item in res.get("content") or []:
                    if isinstance(item, dict) and item.get("type") == "text":
                        try:
                            out = json.loads(item["text"])
                            break
                        except Exception:
                            pass
            if not isinstance(out, dict) or not out.get("ok"):
                return False, None, bool(isinstance(out, dict) and out.get("trapped"))
            if out.get("trapped"):
                return False, None, True
            sc = out.get("result_scalar") or {}
            if sc.get("value") is None:
                return False, None, False
            val_out = float(sc["value"]) if sc.get("type") == "f32" else int(sc["value"])
            return True, val_out, False
        finally:
            self._exec_q.put(proc)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, nkv, t, hd = x.shape
    return x[:, :, None, :, :].expand(b, nkv, n_rep, t, hd).reshape(b, nkv * n_rep, t, hd)


class _FlexState:
    def __init__(self) -> None:
        self.prefix_next: dict[tuple[int, ...], dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.step_tok: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    def record(self, seq: list[int]) -> None:
        for i, tok in enumerate(seq):
            self.step_tok[i][tok] += 1
            for k in (1, 2, 3):
                if i >= k:
                    self.prefix_next[tuple(seq[i - k : i])][tok] += 1

    def apply(
        self,
        logits: np.ndarray,
        valid_ids: list[int],
        hist: list[int],
        step: int,
        n_done: int,
        *,
        flex_alpha: float = 2.2,
        step_beta: float = 0.25,
    ) -> np.ndarray:
        if n_done == 0:
            return logits
        adj = logits.astype(np.float32, copy=True)
        denom = float(max(1, n_done))
        sc = self.step_tok.get(step)
        if sc:
            for vid in valid_ids:
                cnt = sc.get(vid, 0)
                if cnt:
                    adj[vid] -= step_beta * (cnt / denom)
        for k in (1, 2, 3):
            if len(hist) >= k:
                pc = self.prefix_next.get(tuple(hist[-k:]))
                if pc:
                    w = flex_alpha * (1.0 + 0.5 * (k - 1))
                    for vid in valid_ids:
                        cnt = pc.get(vid, 0)
                        if cnt:
                            adj[vid] -= w * (cnt / denom)
        return adj


class _DepthAwareNativeHead(nn.Module):
    """Upper-layer LoRA + native Macro-IR v4 (160) / v5 (172) Wasm head."""

    def __init__(
        self,
        base_model: Any,
        *,
        layer_split: int,
        rank: int = 32,
        alpha: float = 64.0,
        num_think: int = 8,
        use_ckpt: bool = False,
        device: torch.device,
        act_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.inner = base_model.model
        self.layer_split = int(layer_split)
        self.n_layers = int(base_model.config.num_hidden_layers)
        self.d_model = int(base_model.config.hidden_size)
        self.n_heads = int(base_model.config.num_attention_heads)
        self.n_kv_heads = int(base_model.config.num_key_value_heads)
        self.head_dim = int(getattr(base_model.config, "head_dim", self.d_model // self.n_heads))
        self.num_think = int(num_think)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.use_ckpt = bool(use_ckpt)
        self.device = device
        self.act_dtype = act_dtype
        self.vocab_size = ACTIVE_VOCAB_SIZE
        self.ir_vocab_version = ACTIVE_IR_VOCAB_VERSION

        self.wasm_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.sig_emb = nn.Embedding(8, self.d_model)
        self.wasm_head = nn.Linear(self.d_model, self.vocab_size)
        nn.init.normal_(self.wasm_emb.weight, std=0.02)
        nn.init.normal_(self.sig_emb.weight, std=0.02)
        nn.init.normal_(self.wasm_head.weight, std=0.02)
        nn.init.zeros_(self.wasm_head.bias)
        self.emb_scale = nn.Parameter(torch.ones(1))
        self.think_emb = (
            nn.Parameter(torch.randn(self.num_think, self.d_model) * 0.02)
            if self.num_think > 0
            else None
        )

        self.loras = nn.ModuleDict()
        for li in range(self.layer_split, self.n_layers):
            layer = self.inner.layers[li]
            for proj in ALL_TARGETS:
                mod = getattr(layer.mlp if proj in MLP_PROJS else layer.self_attn, proj)
                a = nn.Linear(mod.in_features, self.rank, bias=False)
                b = nn.Linear(self.rank, mod.out_features, bias=False)
                nn.init.normal_(a.weight, std=0.02)
                nn.init.zeros_(b.weight)
                self.loras[f"l{li}_{proj}"] = nn.Sequential(a, b)
        self.to(device)

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def adapter_size_mb_fp16(self) -> float:
        return round(self.trainable_param_count() * 2.0 / (1024 * 1024), 2)

    def save_mlx_compatible_safetensors(self, path: Path, *, source_model: str) -> None:
        """Save using exact key layout & metadata expected by `train_native_wasm_head_7b.py`."""
        tensors: dict[str, torch.Tensor] = {
            "wasm_emb.weight": self.wasm_emb.weight.detach().to(torch.float16).cpu().contiguous(),
            "sig_emb.weight": self.sig_emb.weight.detach().to(torch.float16).cpu().contiguous(),
            "wasm_head.weight": self.wasm_head.weight.detach().to(torch.float16).cpu().contiguous(),
            "wasm_head.bias": self.wasm_head.bias.detach().to(torch.float16).cpu().contiguous(),
            "emb_scale": self.emb_scale.detach().to(torch.float32).reshape(1).cpu().contiguous(),
        }
        if self.think_emb is not None:
            tensors["think_emb.weight"] = (
                self.think_emb.detach().to(torch.float16).cpu().contiguous()
            )
        for li in range(self.layer_split, self.n_layers):
            for proj in ALL_TARGETS:
                section = "mlp" if proj in MLP_PROJS else "self_attn"
                seq = self.loras[f"l{li}_{proj}"]
                # nn.Linear(in_features, rank).weight is already (rank, in_dim)
                tensors[f"layers.{li}.{section}.{proj}.lora_a"] = (
                    seq[0].weight.detach().to(torch.float16).cpu().contiguous()
                )
                # nn.Linear(rank, out_features).weight is already (out_dim, rank)
                tensors[f"layers.{li}.{section}.{proj}.lora_b"] = (
                    seq[1].weight.detach().to(torch.float16).cpu().contiguous()
                )
        meta = {
            "arch": "qwen25_native_wasm_head_v1",
            "backbone_family": "qwen3" if "qwen3" in source_model.lower() else "qwen2",
            "source_model": source_model,
            "d_model": str(self.d_model),
            "layer_split": str(self.layer_split),
            "n_layers": str(self.n_layers),
            "vocab_size": str(self.vocab_size),
            "ir_vocab_version": self.ir_vocab_version,
            "max_sigs": "8",
            "lora_rank": str(self.rank),
            "lora_alpha": str(int(self.alpha)),
            "lora_targets": ",".join(ALL_TARGETS),
            "num_think_tokens": str(self.num_think),
            "prompt_conditioning": (
                "sig_header_v2" if self.ir_vocab_version == "v5" else "sig_header_v1"
            ),
            "max_prompt_len": str(MAX_PROMPT_LEN),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=meta)

    def load_mlx_compatible_safetensors(
        self,
        path: Path,
        *,
        allow_vocab_expand: bool = False,
        allow_think_expand: bool = False,
    ) -> None:
        """Load weights saved by `save_mlx_compatible_safetensors` (exact or v4->v5 / think expand)."""
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as fh:
            meta = dict(fh.metadata() or {})
            src_vocab = int(meta.get("vocab_size", 0))
            expanding_v4_to_v5 = (
                allow_vocab_expand
                and src_vocab == len(TYPED_VOCAB_NAMES_V4)
                and self.vocab_size == len(TYPED_VOCAB_NAMES_V5)
            )
            if src_vocab != self.vocab_size and not expanding_v4_to_v5:
                raise ValueError(
                    f"Init ckpt vocab_size={meta.get('vocab_size')} != {self.vocab_size}"
                    + (
                        " (pass --allow-vocab-expand to warm-start v5 172 from v4 160)"
                        if src_vocab == len(TYPED_VOCAB_NAMES_V4)
                        and self.vocab_size == len(TYPED_VOCAB_NAMES_V5)
                        else ""
                    )
                )
            if int(meta.get("layer_split", -1)) != self.layer_split:
                raise ValueError(
                    f"Init ckpt layer_split={meta.get('layer_split')} != {self.layer_split}"
                )
            with torch.no_grad():
                if expanding_v4_to_v5:
                    src_emb = fh.get_tensor("wasm_emb.weight").to(self.device)
                    src_hw = fh.get_tensor("wasm_head.weight").to(self.device)
                    src_hb = fh.get_tensor("wasm_head.bias").to(self.device)
                    self.wasm_emb.weight[:src_vocab].copy_(src_emb)
                    nn.init.normal_(self.wasm_emb.weight[src_vocab:], std=0.02)
                    self.wasm_head.weight[:src_vocab].copy_(src_hw)
                    nn.init.normal_(self.wasm_head.weight[src_vocab:], std=0.02)
                    self.wasm_head.bias[:src_vocab].copy_(src_hb)
                    nn.init.zeros_(self.wasm_head.bias[src_vocab:])
                    print(
                        f"Expanded Wasm vocab head {src_vocab} -> {self.vocab_size} "
                        f"(copied [:160], initialized [{src_vocab}:{self.vocab_size}])",
                        flush=True,
                    )
                else:
                    self.wasm_emb.weight.copy_(fh.get_tensor("wasm_emb.weight").to(self.device))
                    self.wasm_head.weight.copy_(fh.get_tensor("wasm_head.weight").to(self.device))
                    self.wasm_head.bias.copy_(fh.get_tensor("wasm_head.bias").to(self.device))
                self.sig_emb.weight.copy_(fh.get_tensor("sig_emb.weight").to(self.device))
                self.emb_scale.copy_(fh.get_tensor("emb_scale").reshape(1).to(self.device))
                if self.think_emb is not None and "think_emb.weight" in fh.keys():  # noqa: SIM118
                    src_think_t = fh.get_tensor("think_emb.weight").to(self.device)
                    if src_think_t.shape[0] == self.think_emb.shape[0]:
                        self.think_emb.copy_(src_think_t)
                    elif allow_think_expand and src_think_t.shape[0] < self.think_emb.shape[0]:
                        src_nt = int(src_think_t.shape[0])
                        self.think_emb[:src_nt].copy_(src_think_t)
                        nn.init.normal_(self.think_emb[src_nt:], std=0.02)
                        print(
                            f"Expanded think tokens {src_nt} -> {self.think_emb.shape[0]} "
                            f"(copied [:{src_nt}], initialized [{src_nt}:])",
                            flush=True,
                        )
                    else:
                        raise ValueError(
                            f"Init ckpt think_emb={src_think_t.shape[0]} != {self.think_emb.shape[0]} "
                            "(pass --allow-think-expand to expand think tokens)"
                        )
                for li in range(self.layer_split, self.n_layers):
                    for proj in ALL_TARGETS:
                        section = "mlp" if proj in MLP_PROJS else "self_attn"
                        seq = self.loras[f"l{li}_{proj}"]
                        ka = f"layers.{li}.{section}.{proj}.lora_a"
                        kb = f"layers.{li}.{section}.{proj}.lora_b"
                        seq[0].weight.copy_(fh.get_tensor(ka).to(self.device))
                        seq[1].weight.copy_(fh.get_tensor(kb).to(self.device))

    def _proj(self, x: torch.Tensor, li: int, proj: str, base_mod: nn.Module) -> torch.Tensor:
        out = base_mod(x)
        lora = self.loras[f"l{li}_{proj}"]
        delta = lora(x.float()) * self.scale
        return out + delta.to(out.dtype)

    def _run_layer(
        self,
        x: torch.Tensor,
        li: int,
        attn_mask: torch.Tensor,
        cu: torch.Tensor,
        su: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_tot, _ = x.shape
        layer = self.inner.layers[li]
        res = x
        hn = layer.input_layernorm(x)
        attn = layer.self_attn
        q = (
            self._proj(hn, li, "q_proj", attn.q_proj)
            .view(bsz, t_tot, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self._proj(hn, li, "k_proj", attn.k_proj)
            .view(bsz, t_tot, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self._proj(hn, li, "v_proj", attn.v_proj)
            .view(bsz, t_tot, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q)
        if getattr(attn, "k_norm", None) is not None:
            k = attn.k_norm(k)
        q = (q * cu) + (_rotate_half(q) * su)
        k = (k * cu) + (_rotate_half(k) * su)
        n_rep = self.n_heads // self.n_kv_heads
        att = F.scaled_dot_product_attention(
            q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), attn_mask=attn_mask
        )
        att = att.transpose(1, 2).contiguous().view(bsz, t_tot, self.n_heads * self.head_dim)
        x = res + self._proj(att, li, "o_proj", attn.o_proj)
        mn = layer.post_attention_layernorm(x)
        g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
        u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
        return x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)

    def _build_mask_and_rope(
        self,
        valid_p: torch.Tensor,
        tail_len: int,
        *,
        non_blocking: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = valid_p.shape[0]
        tail_valid = torch.ones((bsz, tail_len), dtype=torch.bool, device=self.device)
        valid_k = torch.cat([valid_p.to(self.device, non_blocking=non_blocking), tail_valid], dim=1)
        t_tot = valid_k.shape[1]
        ar = torch.arange(t_tot, device=self.device)
        causal = ar.unsqueeze(0) <= ar.unsqueeze(1)
        allow = (causal.unsqueeze(0) & valid_k.unsqueeze(1)) | torch.eye(
            t_tot, dtype=torch.bool, device=self.device
        ).unsqueeze(0)
        attn_mask = torch.where(
            allow.unsqueeze(1),
            torch.zeros(1, dtype=self.act_dtype, device=self.device),
            torch.full((1,), -60000.0, dtype=self.act_dtype, device=self.device),
        )
        pos = (valid_k.long().cumsum(dim=1) - 1).clamp(min=0)
        dummy = torch.empty((bsz, t_tot, self.d_model), dtype=self.act_dtype, device=self.device)
        cos, sin = self.inner.rotary_emb(dummy, pos)
        return attn_mask, cos.unsqueeze(1).to(self.act_dtype), sin.unsqueeze(1).to(self.act_dtype)

    def forward_batch(
        self,
        h_prompt: torch.Tensor,
        valid_p: torch.Tensor,
        sig_ids: torch.Tensor,
        w_inp: torch.Tensor,
        *,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        bsz, p_len, _ = h_prompt.shape
        hp = h_prompt.to(device=self.device, dtype=self.act_dtype, non_blocking=non_blocking)
        se = (self.sig_emb(sig_ids).unsqueeze(1) * self.emb_scale).to(self.act_dtype)
        we = (self.wasm_emb(w_inp) * self.emb_scale).to(self.act_dtype)
        parts = [hp, se]
        if self.think_emb is not None:
            parts.append(
                (self.think_emb.unsqueeze(0).expand(bsz, -1, -1) * self.emb_scale).to(
                    self.act_dtype
                )
            )
        parts.append(we)
        x = torch.cat(parts, dim=1)
        attn_mask, cu, su = self._build_mask_and_rope(
            valid_p, x.shape[1] - p_len, non_blocking=non_blocking
        )
        for li in range(self.layer_split, self.n_layers):
            if self.use_ckpt and self.training:

                def _fn(
                    inp: torch.Tensor,
                    _li: int = li,
                    _m: torch.Tensor = attn_mask,
                    _c: torch.Tensor = cu,
                    _s: torch.Tensor = su,
                ) -> torch.Tensor:
                    return self._run_layer(inp, _li, _m, _c, _s)

                x = grad_ckpt(_fn, x, use_reentrant=False)
            else:
                x = self._run_layer(x, li, attn_mask, cu, su)
        h_w = self.inner.norm(x[:, p_len + 1 + self.num_think :, :]).float()
        return self.wasm_head(h_w)

    def _run_layer_packed(
        self,
        x: torch.Tensor,
        li: int,
        cu: torch.Tensor,
        su: torch.Tensor,
        *,
        backend: str,
        attn_mask: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int = 0,
        varlen_fn: Callable[..., Any] | None = None,
        causal_kwarg: str | None = None,
    ) -> torch.Tensor:
        _, t_tot, _ = x.shape
        layer = self.inner.layers[li]
        res = x
        hn = layer.input_layernorm(x)
        attn = layer.self_attn
        q = (
            self._proj(hn, li, "q_proj", attn.q_proj)
            .view(1, t_tot, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self._proj(hn, li, "k_proj", attn.k_proj)
            .view(1, t_tot, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self._proj(hn, li, "v_proj", attn.v_proj)
            .view(1, t_tot, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q)
        if getattr(attn, "k_norm", None) is not None:
            k = attn.k_norm(k)
        q = (q * cu) + (_rotate_half(q) * su)
        k = (k * cu) + (_rotate_half(k) * su)
        n_rep = self.n_heads // self.n_kv_heads
        k_rep = _repeat_kv(k, n_rep)
        v_rep = _repeat_kv(v, n_rep)
        if backend == "varlen_attn":
            assert varlen_fn is not None and cu_seqlens is not None
            q_v = q.squeeze(0).transpose(0, 1).contiguous()
            k_v = k_rep.squeeze(0).transpose(0, 1).contiguous()
            v_v = v_rep.squeeze(0).transpose(0, 1).contiguous()
            vk_kwargs: dict[str, Any] = (
                {"window_size": (-1, 0)} if causal_kwarg == "window_size" else {"is_causal": True}
            )
            att_v = varlen_fn(
                q_v, k_v, v_v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, **vk_kwargs
            )
            if isinstance(att_v, tuple):
                att_v = att_v[0]
            att = att_v.contiguous().view(1, t_tot, self.n_heads * self.head_dim)
        else:
            assert attn_mask is not None
            att = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask)
            att = att.transpose(1, 2).contiguous().view(1, t_tot, self.n_heads * self.head_dim)
        x = res + self._proj(att, li, "o_proj", attn.o_proj)
        mn = layer.post_attention_layernorm(x)
        g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
        u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
        return x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)

    def forward_batch_packed(
        self,
        h_prompts: list[torch.Tensor],
        sig_ids: torch.Tensor,
        w_inps: list[list[int]],
        layout: Any,
        *,
        backend: str,
        causal_kwarg: str | None = None,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        """Forward a compact packed microbatch with zero padded tokens in linear/MLP layers."""
        from tools.packed_batch import block_causal_mask_2d

        use_pin = bool(non_blocking and self.device.type == "cuda")
        hp_cat_cpu = torch.cat(h_prompts, dim=0)
        if use_pin and hp_cat_cpu.device.type == "cpu":
            hp_cat_cpu = hp_cat_cpu.pin_memory()
        hp_cat = hp_cat_cpu.to(device=self.device, dtype=self.act_dtype, non_blocking=non_blocking)

        se = (self.sig_emb(sig_ids) * self.emb_scale).to(self.act_dtype)
        think_e = (
            (self.think_emb * self.emb_scale).to(self.act_dtype)
            if self.think_emb is not None
            else None
        )
        flat_winp = [tok for seq in w_inps for tok in seq]
        w_inp_cpu = torch.tensor(flat_winp, dtype=torch.long)
        if use_pin:
            w_inp_cpu = w_inp_cpu.pin_memory()
        we_cat = (
            self.wasm_emb(w_inp_cpu.to(device=self.device, non_blocking=non_blocking))
            * self.emb_scale
        ).to(self.act_dtype)

        seq_parts: list[torch.Tensor] = []
        p_off = 0
        w_off = 0
        for i, (lp, lw) in enumerate(zip(layout.prompt_lens, layout.target_lens, strict=True)):
            seq_parts.append(hp_cat[p_off : p_off + lp])
            p_off += lp
            seq_parts.append(se[i : i + 1])
            if think_e is not None:
                seq_parts.append(think_e)
            seq_parts.append(we_cat[w_off : w_off + lw])
            w_off += lw
        x = torch.cat(seq_parts, dim=0).unsqueeze(0)

        pos = torch.as_tensor(layout.position_ids, dtype=torch.long, device=self.device).unsqueeze(
            0
        )
        dummy = torch.empty(
            (1, layout.total_tokens, self.d_model), dtype=self.act_dtype, device=self.device
        )
        cos, sin = self.inner.rotary_emb(dummy, pos)
        cu = cos.unsqueeze(1).to(self.act_dtype)
        su = sin.unsqueeze(1).to(self.act_dtype)

        attn_mask: torch.Tensor | None = None
        cu_seqlens_t: torch.Tensor | None = None
        varlen_fn: Callable[..., Any] | None = None
        if backend == "varlen_attn":
            from torch.nn.attention.varlen import varlen_attn as _varlen_attn

            varlen_fn = _varlen_attn
            cu_seqlens_t = torch.as_tensor(layout.cu_seqlens, dtype=torch.int32, device=self.device)
        elif backend == "block_causal_sdpa":
            allow_2d = torch.as_tensor(
                block_causal_mask_2d(layout.cu_seqlens), dtype=torch.bool, device=self.device
            )
            attn_mask = (
                torch.where(
                    allow_2d,
                    torch.zeros(1, dtype=self.act_dtype, device=self.device),
                    torch.full((1,), -60000.0, dtype=self.act_dtype, device=self.device),
                )
                .unsqueeze(0)
                .unsqueeze(0)
            )
        else:
            raise ValueError(f"Unsupported packed attention backend: {backend!r}")

        for li in range(self.layer_split, self.n_layers):
            if self.use_ckpt and self.training:

                def _fn_packed(
                    inp: torch.Tensor,
                    _li: int = li,
                    _c: torch.Tensor = cu,
                    _s: torch.Tensor = su,
                    _b: str = backend,
                    _m: torch.Tensor | None = attn_mask,
                    _cu: torch.Tensor | None = cu_seqlens_t,
                    _ms: int = int(layout.max_seqlen),
                    _vf: Callable[..., Any] | None = varlen_fn,
                    _ck: str | None = causal_kwarg,
                ) -> torch.Tensor:
                    return self._run_layer_packed(
                        inp,
                        _li,
                        _c,
                        _s,
                        backend=_b,
                        attn_mask=_m,
                        cu_seqlens=_cu,
                        max_seqlen=_ms,
                        varlen_fn=_vf,
                        causal_kwarg=_ck,
                    )

                x = grad_ckpt(_fn_packed, x, use_reentrant=False)
            else:
                x = self._run_layer_packed(
                    x,
                    li,
                    cu,
                    su,
                    backend=backend,
                    attn_mask=attn_mask,
                    cu_seqlens=cu_seqlens_t,
                    max_seqlen=int(layout.max_seqlen),
                    varlen_fn=varlen_fn,
                    causal_kwarg=causal_kwarg,
                )

        gather_idx = torch.as_tensor(
            layout.target_gather_indices, dtype=torch.long, device=self.device
        )
        h_w = self.inner.norm(x[0, gather_idx, :]).float()
        return self.wasm_head(h_w)

    @torch.no_grad()
    def _prefill_kv(
        self,
        h_prompt: torch.Tensor,
        sig_id: int,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], np.ndarray, int]:
        hp = h_prompt.to(device=self.device, dtype=self.act_dtype)
        se = (
            self.sig_emb(torch.tensor([sig_id], device=self.device)).unsqueeze(0) * self.emb_scale
        ).to(self.act_dtype)
        bos = (
            self.wasm_emb(torch.tensor([TYPED_BOS_ID], device=self.device)).unsqueeze(0)
            * self.emb_scale
        ).to(self.act_dtype)
        parts = [hp, se]
        if self.think_emb is not None:
            parts.append((self.think_emb.unsqueeze(0) * self.emb_scale).to(self.act_dtype))
        parts.append(bos)
        x = torch.cat(parts, dim=1)
        t_tot = x.shape[1]
        pos = torch.arange(t_tot, device=self.device).unsqueeze(0)
        cos, sin = self.inner.rotary_emb(x, pos)
        cu, su = cos.unsqueeze(1).to(self.act_dtype), sin.unsqueeze(1).to(self.act_dtype)
        kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li in range(self.layer_split, self.n_layers):
            layer = self.inner.layers[li]
            res = x
            hn = layer.input_layernorm(x)
            attn = layer.self_attn
            q = (
                self._proj(hn, li, "q_proj", attn.q_proj)
                .view(1, t_tot, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                self._proj(hn, li, "k_proj", attn.k_proj)
                .view(1, t_tot, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self._proj(hn, li, "v_proj", attn.v_proj)
                .view(1, t_tot, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            if getattr(attn, "q_norm", None) is not None:
                q = attn.q_norm(q)
            if getattr(attn, "k_norm", None) is not None:
                k = attn.k_norm(k)
            q = (q * cu) + (_rotate_half(q) * su)
            k = (k * cu) + (_rotate_half(k) * su)
            kvs.append((k, v))
            n_rep = self.n_heads // self.n_kv_heads
            att = F.scaled_dot_product_attention(
                q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), is_causal=True
            )
            att = att.transpose(1, 2).contiguous().view(1, t_tot, self.n_heads * self.head_dim)
            x = res + self._proj(att, li, "o_proj", attn.o_proj)
            mn = layer.post_attention_layernorm(x)
            g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
            u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
            x = x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)
        logits0 = self.wasm_head(self.inner.norm(x[:, -1, :]).float())[0].cpu().numpy()
        return kvs, logits0, t_tot

    @torch.no_grad()
    def _decode_from_kv(
        self,
        init_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        logits0: np.ndarray,
        t_tot: int,
        task: dict[str, Any],
        pool: _ManifoldPool,
        *,
        flex_state: _FlexState | None = None,
        n_done: int = 0,
    ) -> tuple[list[int], dict[str, Any] | None]:
        kvs = list(init_kvs)
        logits = logits0
        tok_ids: list[int] = []
        tok_names: list[str] = []
        offset = t_tot
        for step in range(MAX_SEQ_LEN):
            valid_ids, _ = pool.query_mask(task, tok_names, decode=False)
            if not valid_ids:
                break
            eff_logits = (
                flex_state.apply(logits, valid_ids, tok_ids, step, n_done)
                if flex_state is not None
                else logits
            )
            best_id = max(valid_ids, key=lambda v: float(eff_logits[v]))
            tok_ids.append(best_id)
            tname = ACTIVE_VOCAB_NAMES[best_id]
            tok_names.append(tname)
            if tname == "return":
                break
            step_x = (
                self.wasm_emb(torch.tensor([[best_id]], device=self.device)) * self.emb_scale
            ).to(self.act_dtype)
            pos1 = torch.tensor([[offset]], device=self.device)
            c1, s1 = self.inner.rotary_emb(step_x, pos1)
            cu1, su1 = c1.unsqueeze(1).to(self.act_dtype), s1.unsqueeze(1).to(self.act_dtype)
            new_kvs = []
            for idx, li in enumerate(range(self.layer_split, self.n_layers)):
                layer = self.inner.layers[li]
                res = step_x
                hn = layer.input_layernorm(step_x)
                attn = layer.self_attn
                q = (
                    self._proj(hn, li, "q_proj", attn.q_proj)
                    .view(1, 1, self.n_heads, self.head_dim)
                    .transpose(1, 2)
                )
                k = (
                    self._proj(hn, li, "k_proj", attn.k_proj)
                    .view(1, 1, self.n_kv_heads, self.head_dim)
                    .transpose(1, 2)
                )
                v = (
                    self._proj(hn, li, "v_proj", attn.v_proj)
                    .view(1, 1, self.n_kv_heads, self.head_dim)
                    .transpose(1, 2)
                )
                if getattr(attn, "q_norm", None) is not None:
                    q = attn.q_norm(q)
                if getattr(attn, "k_norm", None) is not None:
                    k = attn.k_norm(k)
                q = (q * cu1) + (_rotate_half(q) * su1)
                k = (k * cu1) + (_rotate_half(k) * su1)
                pk, pv = kvs[idx]
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
                new_kvs.append((k, v))
                n_rep = self.n_heads // self.n_kv_heads
                att = F.scaled_dot_product_attention(
                    q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), is_causal=False
                )
                att = att.transpose(1, 2).contiguous().view(1, 1, self.n_heads * self.head_dim)
                step_x = res + self._proj(att, li, "o_proj", attn.o_proj)
                mn = layer.post_attention_layernorm(step_x)
                g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
                u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
                step_x = step_x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)
            kvs = new_kvs
            offset += 1
            logits = self.wasm_head(self.inner.norm(step_x[:, 0, :]).float())[0].cpu().numpy()
        _, mod = pool.query_mask(task, tok_names, decode=True)
        return tok_ids, mod

    @torch.no_grad()
    def _prefill_kv_batch(
        self,
        h_prompts: list[torch.Tensor],
        sig_ids: list[int],
    ) -> tuple[
        list[tuple[torch.Tensor, torch.Tensor]],
        np.ndarray,
        torch.Tensor,
        torch.Tensor,
    ]:
        bsz = len(h_prompts)
        p_lens = [int(h.shape[0]) for h in h_prompts]
        max_p = max(p_lens)
        hp = torch.zeros((bsz, max_p, self.d_model), dtype=self.act_dtype, device=self.device)
        vp = torch.zeros((bsz, max_p), dtype=torch.bool, device=self.device)
        for j, (hj, L) in enumerate(zip(h_prompts, p_lens, strict=True)):
            hp[j, max_p - L :, :] = hj.to(device=self.device, dtype=self.act_dtype)
            vp[j, max_p - L :] = True
        sids = torch.tensor(sig_ids, dtype=torch.long, device=self.device)
        se = (self.sig_emb(sids).unsqueeze(1) * self.emb_scale).to(self.act_dtype)
        bos_ids = torch.full((bsz, 1), TYPED_BOS_ID, dtype=torch.long, device=self.device)
        bos = (self.wasm_emb(bos_ids) * self.emb_scale).to(self.act_dtype)
        parts = [hp, se]
        if self.think_emb is not None:
            parts.append(
                (self.think_emb.unsqueeze(0).expand(bsz, -1, -1) * self.emb_scale).to(
                    self.act_dtype
                )
            )
        parts.append(bos)
        x = torch.cat(parts, dim=1)
        tail_len = x.shape[1] - max_p
        attn_mask, cu, su = self._build_mask_and_rope(vp, tail_len)
        tail_valid = torch.ones((bsz, tail_len), dtype=torch.bool, device=self.device)
        valid_kv = torch.cat([vp, tail_valid], dim=1)
        next_pos = valid_kv.long().sum(dim=1, keepdim=True)
        bsz_cur, t_tot, _ = x.shape
        n_rep = self.n_heads // self.n_kv_heads
        kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li in range(self.layer_split, self.n_layers):
            layer = self.inner.layers[li]
            res = x
            hn = layer.input_layernorm(x)
            attn = layer.self_attn
            q = (
                self._proj(hn, li, "q_proj", attn.q_proj)
                .view(bsz_cur, t_tot, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                self._proj(hn, li, "k_proj", attn.k_proj)
                .view(bsz_cur, t_tot, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self._proj(hn, li, "v_proj", attn.v_proj)
                .view(bsz_cur, t_tot, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            if getattr(attn, "q_norm", None) is not None:
                q = attn.q_norm(q)
            if getattr(attn, "k_norm", None) is not None:
                k = attn.k_norm(k)
            q = (q * cu) + (_rotate_half(q) * su)
            k = (k * cu) + (_rotate_half(k) * su)
            kvs.append((k, v))
            att = F.scaled_dot_product_attention(
                q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), attn_mask=attn_mask
            )
            att = (
                att.transpose(1, 2).contiguous().view(bsz_cur, t_tot, self.n_heads * self.head_dim)
            )
            x = res + self._proj(att, li, "o_proj", attn.o_proj)
            mn = layer.post_attention_layernorm(x)
            g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
            u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
            x = x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)
        logits0 = self.wasm_head(self.inner.norm(x[:, -1, :]).float()).cpu().numpy()
        return kvs, logits0, valid_kv, next_pos

    @torch.no_grad()
    def decode_greedy_batch(
        self,
        h_prompts: list[torch.Tensor],
        sig_ids: list[int],
        tasks: list[dict[str, Any]],
        pool: _ManifoldPool,
        *,
        batch_size: int = 32,
        return_first_logits: bool = False,
    ) -> (
        list[tuple[list[int], dict[str, Any] | None]]
        | tuple[
            list[tuple[list[int], dict[str, Any] | None]],
            list[np.ndarray],
        ]
    ):
        n = len(tasks)
        if n == 0:
            return ([], []) if return_first_logits else []
        eff_bs = max(1, int(batch_size))
        self.eval()
        # Sort by prompt length to minimize left-padding waste inside each chunk.
        sorted_order = sorted(range(n), key=lambda i: int(h_prompts[i].shape[0]))
        tok_ids_out: list[list[int]] = [[] for _ in range(n)]
        tok_names_out: list[list[str]] = [[] for _ in range(n)]
        first_logits_out: list[np.ndarray] = [np.empty(0, dtype=np.float32) for _ in range(n)]
        n_rep = self.n_heads // self.n_kv_heads
        zero_val = torch.zeros(1, dtype=self.act_dtype, device=self.device)
        neg_val = torch.full((1,), -60000.0, dtype=self.act_dtype, device=self.device)

        for start in range(0, n, eff_bs):
            chunk = sorted_order[start : start + eff_bs]
            c_hp = [h_prompts[i] for i in chunk]
            c_sid = [sig_ids[i] for i in chunk]
            kvs, logits, valid_kv, next_pos = self._prefill_kv_batch(c_hp, c_sid)
            if return_first_logits:
                for row_j, orig_i in enumerate(chunk):
                    first_logits_out[orig_i] = logits[row_j].copy()
            active_orig = list(chunk)
            for _step in range(MAX_SEQ_LEN):
                if not active_orig:
                    break
                mask_results = pool.query_mask_batch(
                    [(tasks[oi], tok_names_out[oi], False) for oi in active_orig]
                )
                keep_local: list[int] = []
                next_ids: list[int] = []
                for loc_j, (oi, (valid_ids, _)) in enumerate(
                    zip(active_orig, mask_results, strict=True)
                ):
                    if not valid_ids:
                        continue
                    best_id = max(valid_ids, key=lambda v: float(logits[loc_j, v]))
                    tok_ids_out[oi].append(best_id)
                    tname = ACTIVE_VOCAB_NAMES[best_id]
                    tok_names_out[oi].append(tname)
                    if tname != "return":
                        keep_local.append(loc_j)
                        next_ids.append(best_id)
                if not keep_local:
                    break
                if len(keep_local) < len(active_orig):
                    k_idx = torch.tensor(keep_local, dtype=torch.long, device=self.device)
                    kvs = [(pk.index_select(0, k_idx), pv.index_select(0, k_idx)) for pk, pv in kvs]
                    valid_kv = valid_kv.index_select(0, k_idx)
                    next_pos = next_pos.index_select(0, k_idx)
                    active_orig = [active_orig[j] for j in keep_local]
                b_act = len(active_orig)
                nxt_t = torch.tensor(next_ids, dtype=torch.long, device=self.device).unsqueeze(1)
                step_x = (self.wasm_emb(nxt_t) * self.emb_scale).to(self.act_dtype)
                c1, s1 = self.inner.rotary_emb(step_x, next_pos)
                cu1, su1 = c1.unsqueeze(1).to(self.act_dtype), s1.unsqueeze(1).to(self.act_dtype)
                valid_kv = torch.cat(
                    [valid_kv, torch.ones((b_act, 1), dtype=torch.bool, device=self.device)], dim=1
                )
                step_mask = torch.where(valid_kv[:, None, None, :], zero_val, neg_val)
                new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
                for idx, li in enumerate(range(self.layer_split, self.n_layers)):
                    layer = self.inner.layers[li]
                    res = step_x
                    hn = layer.input_layernorm(step_x)
                    attn = layer.self_attn
                    q = (
                        self._proj(hn, li, "q_proj", attn.q_proj)
                        .view(b_act, 1, self.n_heads, self.head_dim)
                        .transpose(1, 2)
                    )
                    k = (
                        self._proj(hn, li, "k_proj", attn.k_proj)
                        .view(b_act, 1, self.n_kv_heads, self.head_dim)
                        .transpose(1, 2)
                    )
                    v = (
                        self._proj(hn, li, "v_proj", attn.v_proj)
                        .view(b_act, 1, self.n_kv_heads, self.head_dim)
                        .transpose(1, 2)
                    )
                    if getattr(attn, "q_norm", None) is not None:
                        q = attn.q_norm(q)
                    if getattr(attn, "k_norm", None) is not None:
                        k = attn.k_norm(k)
                    q = (q * cu1) + (_rotate_half(q) * su1)
                    k = (k * cu1) + (_rotate_half(k) * su1)
                    pk, pv = kvs[idx]
                    k = torch.cat([pk, k], dim=2)
                    v = torch.cat([pv, v], dim=2)
                    new_kvs.append((k, v))
                    att = F.scaled_dot_product_attention(
                        q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), attn_mask=step_mask
                    )
                    att = (
                        att.transpose(1, 2)
                        .contiguous()
                        .view(b_act, 1, self.n_heads * self.head_dim)
                    )
                    step_x = res + self._proj(att, li, "o_proj", attn.o_proj)
                    mn = layer.post_attention_layernorm(step_x)
                    g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
                    u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
                    step_x = step_x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)
                kvs = new_kvs
                next_pos = next_pos + 1
                logits = self.wasm_head(self.inner.norm(step_x[:, 0, :]).float()).cpu().numpy()

        dec_results = pool.query_mask_batch([(tasks[i], tok_names_out[i], True) for i in range(n)])
        results = [(tok_ids_out[i], dec_results[i][1]) for i in range(n)]
        if return_first_logits:
            return results, first_logits_out
        return results

    @torch.no_grad()
    def decode_greedy_and_flex(
        self,
        h_prompt: torch.Tensor,
        sig_id: int,
        task: dict[str, Any],
        pool: _ManifoldPool,
        *,
        flex_k: int = 8,
        pass_fn: Callable[[dict[str, Any] | None], bool] | None = None,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any] | None], float]:
        self.eval()
        t0 = time.perf_counter()
        init_kvs, logits0, t_tot = self._prefill_kv(h_prompt, sig_id)
        fstate = _FlexState()
        cands: list[dict[str, Any] | None] = []
        g_ids, g_mod = self._decode_from_kv(init_kvs, logits0, t_tot, task, pool)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        greedy_decode_ms = (time.perf_counter() - t0) * 1000.0
        cands.append(g_mod)
        if pass_fn is not None and pass_fn(g_mod):
            return g_mod, cands, greedy_decode_ms
        fstate.record(g_ids)
        for k_i in range(1, flex_k):
            t_ids, t_mod = self._decode_from_kv(
                init_kvs, logits0, t_tot, task, pool, flex_state=fstate, n_done=k_i
            )
            cands.append(t_mod)
            if pass_fn is not None and pass_fn(t_mod):
                break
            fstate.record(t_ids)
        return g_mod, cands, greedy_decode_ms


@torch.no_grad()
def _cache_hidden_states(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    layer_split: int,
    device: torch.device,
    *,
    bsz: int = 32,
    dtype: torch.dtype = torch.bfloat16,
    max_prompt_len: int | None = None,
) -> list[torch.Tensor]:
    eff_max_len = int(max_prompt_len if max_prompt_len is not None else MAX_PROMPT_LEN)
    inner = model.model
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    main_out: list[torch.Tensor] = []
    store_dt = torch.float16 if device.type == "cuda" else torch.float32
    for i in range(0, len(prompts), bsz):
        chunk = prompts[i : i + bsz]
        enc_ids = [tokenizer.encode(p, add_special_tokens=False)[:eff_max_len] for p in chunk]
        max_l = max(len(x) for x in enc_ids)
        inp = torch.tensor([x + [pad_id] * (max_l - len(x)) for x in enc_ids], device=device)
        x = inner.embed_tokens(inp)
        pos = torch.arange(max_l, device=device).unsqueeze(0).expand(len(chunk), -1)
        ar = torch.arange(max_l, device=device)
        causal = ar.unsqueeze(0) <= ar.unsqueeze(1)
        mask4 = torch.where(
            causal.unsqueeze(0).unsqueeze(1),
            torch.zeros(1, dtype=dtype, device=device),
            torch.full((1,), -60000.0, dtype=dtype, device=device),
        ).expand(len(chunk), 1, max_l, max_l)
        pos_emb = inner.rotary_emb(x, pos)
        for li in range(layer_split):
            o = inner.layers[li](
                x, attention_mask=mask4, position_ids=pos, position_embeddings=pos_emb
            )
            x = o[0] if isinstance(o, tuple) else o
        for j, ids_j in enumerate(enc_ids):
            main_out.append(x[j, : len(ids_j), :].to(dtype=store_dt, device="cpu"))
    return main_out


@torch.no_grad()
def _measure_prefill_ms(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    layer_split: int,
    device: torch.device,
) -> list[float]:
    if layer_split == 0:
        return [0.0] * len(prompts)
    inner = model.model
    out_ms: list[float] = []
    for p in prompts:
        ids = tokenizer.encode(p, add_special_tokens=False)[:MAX_PROMPT_LEN] or [0]
        inp = torch.tensor([ids], device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        x = inner.embed_tokens(inp)
        pos = torch.arange(len(ids), device=device).unsqueeze(0)
        pos_emb = inner.rotary_emb(x, pos)
        for li in range(layer_split):
            o = inner.layers[li](
                x, attention_mask=None, position_ids=pos, position_embeddings=pos_emb
            )
            x = o[0] if isinstance(o, tuple) else o
        if device.type == "cuda":
            torch.cuda.synchronize()
        out_ms.append((time.perf_counter() - t0) * 1000.0)
    return out_ms


def _pct(vals: list[float], q: float) -> float:
    return round(float(np.percentile(np.array(vals, dtype=np.float64), q)), 3) if vals else 0.0


def _eval_m2_cohort(
    label: str,
    cohort_dir: Path,
    model: Any,
    tokenizer: Any,
    head: _DepthAwareNativeHead,
    pool: _ManifoldPool,
    layer_split: int,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prompts = [
        json.loads(line)
        for line in (cohort_dir / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    targets = {
        str(obj["request_id"]): obj
        for line in (cohort_dir / "targets.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
        for obj in [json.loads(line)]
    }
    ifaces = [_infer_interface_from_prompt(p["prompt"], iter_locals=4) for p in prompts]
    fmt_prompts = [_format_prompt_for_active_ir(ifc) for ifc in ifaces]
    h_m2 = _cache_hidden_states(model, tokenizer, fmt_prompts, layer_split, device)

    m2_exact = 0
    m2_strict = 0
    m2_total = 0
    by_stratum: dict[str, dict[str, int]] = defaultdict(
        lambda: {"exact": 0, "strict": 0, "valid": 0, "trapped": 0, "total": 0}
    )
    for mi, prow in enumerate(prompts):
        rid = str(prow["request_id"])
        tgt = targets[rid]
        if not tgt.get("is_compute", True):
            continue
        ifc = ifaces[mi]
        init_kvs, logits0, t_tot = head._prefill_kv(h_m2[mi].unsqueeze(0), ifc["sig_id"])
        _, mod = head._decode_from_kv(init_kvs, logits0, t_tot, ifc, pool)
        ok_run, val, trapped = pool.run_single(mod, ifc["typed_args"], ifc["memory_hex"])
        expected_str = str(tgt.get("expected_answer") or "").strip().lower()
        got_str = (
            _format_live_result(val, ifc["output_format"]).strip().lower()
            if ok_run and val is not None
            else ""
        )
        is_exact = ok_run and got_str == expected_str
        hidden_cases = list(tgt.get("hidden_cases") or [])
        hc_ok = (
            pool.eval_cases_detailed(mod, hidden_cases)["all_passed"]
            if (is_exact and mod is not None and hidden_cases)
            else is_exact
        )
        m2_total += 1
        m2_exact += int(is_exact)
        m2_strict += int(hc_ok)
        strat = str(tgt.get("stratum") or "other")
        bs = by_stratum[strat]
        bs["total"] += 1
        bs["valid"] += int(mod is not None)
        bs["trapped"] += int(trapped)
        bs["exact"] += int(is_exact)
        bs["strict"] += int(hc_ok)
        if m2_total % 125 == 0:
            print(
                f"    [{label}] {m2_total} exact={m2_exact} strict={m2_strict} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    del h_m2
    return {
        "compute_total": m2_total,
        "raw_wasm_exact": m2_exact,
        "raw_wasm_acc": round(m2_exact / max(1, m2_total), 5),
        "strict_hidden_exact": m2_strict,
        "strict_hidden_acc": round(m2_strict / max(1, m2_total), 5),
        "eval_seconds": round(time.perf_counter() - t0, 2),
        "by_stratum": dict(by_stratum),
    }


def _run_self_test() -> None:
    import tempfile

    from safetensors import safe_open
    from transformers import Qwen2Config, Qwen2ForCausalLM

    print("Running --self-test on tiny 4-layer synthetic Qwen2Config (CPU)...", flush=True)
    device = torch.device("cpu")
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    base = Qwen2ForCausalLM(cfg).to(device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    head = _DepthAwareNativeHead(
        base,
        layer_split=2,
        rank=4,
        alpha=8.0,
        num_think=2,
        use_ckpt=False,
        device=device,
        act_dtype=torch.float32,
    )
    hp = torch.randn(2, 6, 64)
    vp = torch.tensor([[False, True, True, True, True, True], [True] * 6])
    sids = torch.tensor([1, 2], dtype=torch.long)
    winp = torch.tensor([[1, 127, 159], [1, 148, 2]], dtype=torch.long)
    wtgt = torch.tensor([[127, 159, 2], [148, 2, -100]], dtype=torch.long)
    logits = head.forward_batch(hp, vp, sids, winp)
    assert logits.shape == (2, 3, ACTIVE_VOCAB_SIZE)
    loss = F.cross_entropy(
        logits.reshape(-1, ACTIVE_VOCAB_SIZE), wtgt.reshape(-1), ignore_index=-100
    )
    loss.backward()
    assert torch.isfinite(loss)
    expected_pc = "sig_header_v2" if ACTIVE_IR_VOCAB_VERSION == "v5" else "sig_header_v1"
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "test.safetensors"
        head.save_mlx_compatible_safetensors(sp, source_model="Qwen/Qwen3-test")
        with safe_open(str(sp), framework="pt", device="cpu") as fh:
            meta = fh.metadata()
            assert (
                meta["vocab_size"] == str(ACTIVE_VOCAB_SIZE)
                and meta["ir_vocab_version"] == ACTIVE_IR_VOCAB_VERSION
                and meta["arch"] == "qwen25_native_wasm_head_v1"
            )
            assert fh.get_tensor("wasm_emb.weight").shape == (ACTIVE_VOCAB_SIZE, 64)
            assert fh.get_tensor("layers.2.self_attn.q_proj.lora_a").shape == (4, 64)
            assert fh.get_tensor("layers.2.self_attn.q_proj.lora_b").shape == (64, 4)
            assert fh.get_tensor("layers.3.mlp.down_proj.lora_a").shape == (4, 128)
            assert fh.get_tensor("layers.3.mlp.down_proj.lora_b").shape == (64, 4)
            assert meta["prompt_conditioning"] == expected_pc
        head.load_mlx_compatible_safetensors(sp)
        if ACTIVE_IR_VOCAB_VERSION == "v5":
            # Verify v4 (160) -> v5 (172) vocab expansion copies [:160] exactly.
            prev_ver = ACTIVE_IR_VOCAB_VERSION
            _configure_ir_vocab("v4")
            try:
                head_v4 = _DepthAwareNativeHead(
                    base,
                    layer_split=2,
                    rank=4,
                    alpha=8.0,
                    num_think=2,
                    use_ckpt=False,
                    device=device,
                    act_dtype=torch.float32,
                )
                v4_sp = Path(td) / "v4_160.safetensors"
                head_v4.save_mlx_compatible_safetensors(v4_sp, source_model="Qwen/Qwen3-test")
            finally:
                _configure_ir_vocab(prev_ver)
            try:
                head.load_mlx_compatible_safetensors(v4_sp, allow_vocab_expand=False)
                raise AssertionError("Expected ValueError without allow_vocab_expand=True")
            except ValueError:
                pass
            head.load_mlx_compatible_safetensors(v4_sp, allow_vocab_expand=True)
            with torch.no_grad():
                assert torch.equal(
                    head.wasm_emb.weight[:160].cpu().to(torch.float16),
                    head_v4.wasm_emb.weight.cpu().to(torch.float16),
                )
                assert torch.equal(
                    head.wasm_head.weight[:160].cpu().to(torch.float16),
                    head_v4.wasm_head.weight.cpu().to(torch.float16),
                )
                assert torch.equal(
                    head.wasm_head.bias[:160].cpu().to(torch.float16),
                    head_v4.wasm_head.bias.cpu().to(torch.float16),
                )
                assert torch.all(head.wasm_head.bias[160:] == 0)
                assert torch.isfinite(head.wasm_emb.weight[160:]).all()
                assert torch.isfinite(head.wasm_head.weight[160:]).all()
            req, _, _ = _ManifoldPool._build_mask_req(
                {
                    "prompt": "Hash with 0x811C9DC5 and 65521",
                    "param_types": ["i32"],
                    "result_type": "i32",
                },
                [],
                decode=False,
            )
            assert req["i32_lits"] == [-2128831035, 65521]
            assert req["i64_lits"] == []
            try:
                _ManifoldPool._build_mask_req(
                    {
                        "prompt": "Hash with 65521",
                        "param_types": ["i32"],
                        "result_type": "i32",
                        "i32_lits": [99999],
                        "i64_lits": [],
                    },
                    [],
                    decode=False,
                )
                raise AssertionError("Expected ValueError on mismatched cached i32_lits")
            except ValueError:
                pass
    assert _infer_interface_from_prompt("Compute the 10th Fibonacci number.", iter_locals=4)[
        "locals"
    ] == ["i32", "i32", "i32", "i32"]
    # Verify weighted CE matches unbucketed microbatch-mean CE gradients exactly.
    head.zero_grad(set_to_none=True)
    logits_ref = head.forward_batch(hp, vp, sids, winp)
    loss_ref = F.cross_entropy(
        logits_ref.reshape(-1, ACTIVE_VOCAB_SIZE), wtgt.reshape(-1), ignore_index=-100
    )
    (loss_ref / 2.0).backward()
    ref_grads = {
        k: p.grad.detach().clone()
        for k, p in head.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    head.zero_grad(set_to_none=True)
    active_cnt = int((wtgt != -100).sum().item())
    w_row = 1.0 / float(active_cnt * 2)
    logits_w = head.forward_batch(hp, vp, sids, winp)
    loss_w = _compute_weighted_ce_loss(logits_w, wtgt, [w_row, w_row])
    loss_w.backward()
    max_gdiff = max(
        float((ref_grads[k] - p.grad).abs().max().item())
        for k, p in head.named_parameters()
        if k in ref_grads and p.grad is not None
    )
    assert max_gdiff < 1e-6, f"weighted CE grad diff {max_gdiff}"
    assert _build_skipped_m2()["strict_hidden_exact"] is None
    assert _format_latency_result(None, [1.0, 2.0], prefill_skipped=True)["prefill_p50"] is None
    assert _format_latency_result(None, None, prefill_skipped=True)["decode_skipped"] is True

    # Verify decode_greedy_batch matches single-item _prefill_kv + _decode_from_kv
    # across heterogeneous prompt lengths (3..9) and target lengths (2..7) with compaction.
    class _FakePool:
        def __init__(self) -> None:
            self._seqs = [
                [14, 2],
                [15, 16, 2],
                [14, 15, 16, 17, 2],
                [15, 14, 17, 16, 15, 14, 2],
            ]

        def query_mask_batch(
            self, items: list[tuple[dict[str, Any], list[str], bool]]
        ) -> list[Any]:
            return [self.query_mask(t, p, decode=d) for t, p, d in items]

        def query_mask(
            self, task: dict[str, Any], prefix_names: list[str], *, decode: bool
        ) -> tuple[list[int], dict[str, Any] | None]:
            seq = self._seqs[task["seq_idx"]]
            if decode:
                return [], {"ok": True, "len": len(prefix_names)}
            step = len(prefix_names)
            if step >= len(seq):
                return [], None
            # Allow target token plus distractors so argmax exercises real logits.
            return sorted({seq[step], 14, 15, 16, 17, 2}), None

    fp = _FakePool()
    p_hs = [torch.randn(L, 64) for L in (3, 9, 5, 7)]
    p_sids = [0, 1, 2, 4]
    p_tasks = [{"seq_idx": i} for i in range(4)]
    head.eval()
    single_out = []
    single_l0 = []
    for hi, si, tk in zip(p_hs, p_sids, p_tasks, strict=True):
        ikv, l0, t_tot = head._prefill_kv(hi.unsqueeze(0), si)
        ids_s, mod_s = head._decode_from_kv(ikv, l0, t_tot, tk, fp)
        single_out.append((ids_s, mod_s))
        single_l0.append(l0)
    batch_out, batch_l0 = head.decode_greedy_batch(
        p_hs, p_sids, p_tasks, fp, batch_size=4, return_first_logits=True
    )
    max_l0_diff = max(
        float(np.max(np.abs(a - b))) for a, b in zip(single_l0, batch_l0, strict=True)
    )
    assert max_l0_diff < 1e-4, f"batched prefill logit diff {max_l0_diff}"
    for i, ((s_ids, _), (b_ids, _)) in enumerate(zip(single_out, batch_out, strict=True)):
        assert s_ids == b_ids, f"decode_greedy_batch mismatch item {i}: {s_ids} vs {b_ids}"
    print(
        f"Self-test PASSED (loss={loss.item():.4f}, weighted_gdiff={max_gdiff:.2e}, "
        f"batch_l0_diff={max_l0_diff:.2e}, ir={ACTIVE_IR_VOCAB_VERSION}, "
        f"vocab={ACTIVE_VOCAB_SIZE}, ckpt verified)."
    )


def _rw_suite_result_key(suite_name: str) -> str:
    safe_key = re.sub(r"[^a-z0-9]+", "_", suite_name.lower()).strip("_") or "real_world_bench"
    if safe_key.startswith("realworldbench"):
        safe_key = "real_world_bench" + safe_key[len("realworldbench") :]
    return safe_key


def _build_rw_suite_provenance(rw_path: Path, suite: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw_bytes = rw_path.read_bytes()
    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw_name = str(suite.get("suite") or suite.get("name") or suite.get("suite_name") or "").strip()
    if not raw_name:
        stem = rw_path.stem
        raw_name = rw_path.parent.name if stem == "suite" and rw_path.parent.name else stem
    schema_version = str(suite.get("schema_version") or "unknown")
    tasks = list(suite.get("tasks") or [])
    task_ids = [str(t.get("id") or t.get("task_id") or f"rw_{i}") for i, t in enumerate(tasks)]
    prov = {
        "suite_name": raw_name,
        "schema_version": schema_version,
        "content_sha256": content_sha256,
        "source_path": str(rw_path),
        "task_count": len(tasks),
        "task_ids": task_ids,
    }
    return _rw_suite_result_key(raw_name), prov


def _eval_realworld_suite(
    rw_path: Path,
    model: Any,
    tokenizer: Any,
    head: Any,
    pool: Any,
    layer_split: int,
    device: torch.device,
    *,
    save_outcomes: bool = False,
    eval_batch_size: int = 1,
) -> dict[str, Any]:
    suite = json.loads(rw_path.read_text(encoding="utf-8"))
    _rw_key, rw_prov = _build_rw_suite_provenance(rw_path, suite)
    tasks = list(suite["tasks"])
    rw_prompts = [_format_prompt_for_active_ir(t) for t in tasks]
    h_rw = _cache_hidden_states(model, tokenizer, rw_prompts, layer_split, device)
    solved = 0
    valid = 0
    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"solved": 0, "valid": 0, "total": 0})
    outcomes: dict[str, int] = {}
    if eval_batch_size > 1:
        dec_out = head.decode_greedy_batch(
            list(h_rw),
            [_row_sig_id(t) for t in tasks],
            tasks,
            pool,
            batch_size=eval_batch_size,
        )
        mods: list[dict[str, Any] | None] = [m for _ids, m in dec_out]
    else:
        mods = []
        for ri, t in enumerate(tasks):
            init_kvs, logits0, t_tot = head._prefill_kv(h_rw[ri].unsqueeze(0), _row_sig_id(t))
            _, mod = head._decode_from_kv(init_kvs, logits0, t_tot, t, pool)
            mods.append(mod)
    typed_cases_all: list[list[dict[str, Any]]] = []
    for t in tasks:
        pt = list(t["param_types"])
        rt = str(t["result_type"])
        typed_cases: list[dict[str, Any]] = []
        for c in t["hidden_cases"]:
            tc: dict[str, Any] = {
                "args": [
                    a
                    if isinstance(a, dict)
                    else {
                        "type": pt[i] if i < len(pt) else "i32",
                        "value": float(a) if (pt[i] if i < len(pt) else "i32") == "f32" else int(a),
                    }
                    for i, a in enumerate(c["args"])
                ],
                "expect": c["expect"]
                if isinstance(c["expect"], dict)
                else {"type": rt, "value": float(c["expect"]) if rt == "f32" else int(c["expect"])},
            }
            if c.get("memory_hex") is not None:
                tc["memory_hex"] = c["memory_hex"]
            if c.get("expect_memory_hex") is not None:
                tc["expect_memory_hex"] = c["expect_memory_hex"]
            if c.get("read_memory_len") is not None:
                tc["read_memory_len"] = int(c["read_memory_len"])
            typed_cases.append(tc)
        typed_cases_all.append(typed_cases)
    if eval_batch_size > 1:
        ev_res_all = pool.eval_cases_batch(list(zip(mods, typed_cases_all, strict=True)))
    else:
        ev_res_all = [
            pool.eval_cases_detailed(mod, tc) if mod is not None else {"all_passed": False}
            for mod, tc in zip(mods, typed_cases_all, strict=True)
        ]
    for ri, (t, mod, ev_r) in enumerate(zip(tasks, mods, ev_res_all, strict=True)):
        ok = bool(mod is not None and ev_r["all_passed"])
        valid += int(mod is not None)
        solved += int(ok)
        cm = by_cat[str(t.get("category") or "other")]
        cm["total"] += 1
        cm["valid"] += int(mod is not None)
        cm["solved"] += int(ok)
        if save_outcomes:
            tid = str(t.get("id") or t.get("task_id") or f"rw_{ri}")
            outcomes[tid] = int(ok)
    del h_rw
    cat_summary = {k: f"{v['solved']}/{v['total']}" for k, v in sorted(by_cat.items())}
    print(
        f"  [realworld_40] {solved}/{len(tasks)} valid={valid} "
        f"({100.0 * solved / max(1, len(tasks)):.1f}%) cats={cat_summary}",
        flush=True,
    )
    out_rw: dict[str, Any] = {
        "tasks": len(tasks),
        "valid": valid,
        "solved": solved,
        "solve_rate": round(solved / max(1, len(tasks)), 4),
        "by_category": dict(sorted(by_cat.items())),
        "provenance": rw_prov,
    }
    if save_outcomes:
        out_rw["outcomes"] = outcomes
    return out_rw


def _resolve_git_sha() -> str | None:
    env_sha = os.environ.get("GIT_SHA") or os.environ.get("GITHUB_SHA")
    if env_sha and env_sha.strip():
        return env_sha.strip()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return out or None
    except Exception:
        return None


def _build_skipped_m2() -> dict[str, Any]:
    return {
        "skipped": True,
        "strict_hidden_exact": None,
        "raw_wasm_exact": None,
        "compute_total": None,
    }


def _compute_weighted_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    row_weights: list[float],
    *,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Compute exact per-token weighted cross-entropy preserving microbatch-mean weights."""
    bsz, seq_len, vocab_sz = logits.shape
    per_tok = F.cross_entropy(
        logits.reshape(-1, vocab_sz),
        targets.reshape(-1),
        ignore_index=-100,
        label_smoothing=float(label_smoothing),
        reduction="none",
    ).view(bsz, seq_len)
    w_t = torch.tensor(row_weights, dtype=per_tok.dtype, device=per_tok.device).unsqueeze(1)
    active = (targets != -100).to(per_tok.dtype)
    return (per_tok * active * w_t).sum()


def _format_eval_296_result(
    *,
    eval_296_total: int,
    valid_296: int,
    greedy_296: int,
    flex_296: int | None,
    by_suite: dict[str, dict[str, Any]],
    by_family: dict[str, dict[str, Any]],
    by_len: dict[str, dict[str, Any]],
    flex_skipped: bool,
    skipped: bool = False,
) -> tuple[dict[str, Any], int | None, int | None, int | None, int | None]:
    if skipped:
        return (
            {
                "skipped": True,
                "flex_skipped": True,
                "valid": None,
                "greedy_solved": None,
                "greedy_acc": None,
                "flex_bo8_solved": None,
                "flex_bo8_acc": None,
                "core_256_greedy": None,
                "core_256_flex_bo8": None,
                "ext_40_greedy": None,
                "ext_40_flex_bo8": None,
                "by_suite": {},
                "by_ref_len": {},
                "iter_loops_classic": {},
                "multi_loop_long": {},
            },
            None,
            None,
            None,
            None,
        )
    core_g = sum(int(v["greedy"]) for k, v in by_suite.items() if k != "external_transfer_40")
    ext_g = int(by_suite["external_transfer_40"]["greedy"])
    if flex_skipped or flex_296 is None:
        core_f: int | None = None
        ext_f: int | None = None
        flex_solved_out: int | None = None
        flex_acc_out: float | None = None
    else:
        core_f = sum(int(v["flex"]) for k, v in by_suite.items() if k != "external_transfer_40")
        ext_f = int(by_suite["external_transfer_40"]["flex"])
        flex_solved_out = flex_296
        flex_acc_out = round(flex_296 / max(1, eval_296_total), 5)
    return (
        {
            "skipped": False,
            "flex_skipped": bool(flex_skipped),
            "valid": valid_296,
            "greedy_solved": greedy_296,
            "greedy_acc": round(greedy_296 / max(1, eval_296_total), 5),
            "flex_bo8_solved": flex_solved_out,
            "flex_bo8_acc": flex_acc_out,
            "core_256_greedy": core_g,
            "core_256_flex_bo8": core_f,
            "ext_40_greedy": ext_g,
            "ext_40_flex_bo8": ext_f,
            "by_suite": dict(by_suite),
            "by_ref_len": dict(by_len),
            "iter_loops_classic": dict(by_family.get("iter_loops_classic", {})),
            "multi_loop_long": dict(by_family.get("multi_loop_long", {})),
        },
        core_g,
        core_f,
        ext_g,
        ext_f,
    )


def _format_latency_result(
    prefill_w: list[float] | None,
    decode_w: list[float] | None,
    *,
    prefill_skipped: bool,
) -> dict[str, Any]:
    if decode_w is None:
        return {
            "prefill_skipped": True,
            "decode_skipped": True,
            "prefill_p50": None,
            "prefill_p95": None,
            "wasm_decode_p50": None,
            "wasm_decode_p95": None,
            "total_p50": None,
            "total_p95": None,
        }
    if prefill_skipped or prefill_w is None:
        return {
            "prefill_skipped": True,
            "decode_skipped": False,
            "prefill_p50": None,
            "prefill_p95": None,
            "wasm_decode_p50": _pct(decode_w, 50),
            "wasm_decode_p95": _pct(decode_w, 95),
            "total_p50": None,
            "total_p95": None,
        }
    total_w = [p + d for p, d in zip(prefill_w, decode_w, strict=True)]
    return {
        "prefill_skipped": False,
        "decode_skipped": False,
        "prefill_p50": _pct(prefill_w, 50),
        "prefill_p95": _pct(prefill_w, 95),
        "wasm_decode_p50": _pct(decode_w, 50),
        "wasm_decode_p95": _pct(decode_w, 95),
        "total_p50": _pct(total_w, 50),
        "total_p95": _pct(total_w, 95),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=False, default="Qwen/Qwen3-8B")
    parser.add_argument("--layer-split", type=int, default=18)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--flex-k", type=int, default=8)
    parser.add_argument("--use-ckpt", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("/vcdata"))
    parser.add_argument("--dataset-dir", default="v40")
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--max-train-tokens", type=int, default=0)
    parser.add_argument("--save-task-outcomes", action="store_true")
    parser.add_argument("--realworld-suite", type=Path, default=None)
    parser.add_argument("--skip-heavy-eval", action="store_true")
    parser.add_argument("--eval-mode", choices=["full", "dev", "skip"], default="full")
    parser.add_argument("--dev-val-limit", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument(
        "--length-bucket-mode",
        choices=["none", "same_step", "same_step_token_mean", "windowed"],
        default="none",
    )
    parser.add_argument("--length-bucket-window", type=int, default=32)
    parser.add_argument("--dump-lengths-out", type=Path, default=None)
    parser.add_argument("--profile-steps", action="store_true")
    parser.add_argument("--init-repo", default="")
    parser.add_argument("--init-ckpt", default="")
    parser.add_argument("--train-gate-out", default="")
    parser.add_argument("--hf-model-repo", default="swolf616/vectorcompiler-v13")
    parser.add_argument("--hf-ckpt-path", default="")
    parser.add_argument("--hf-results-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument("--hf-results-path", default="")
    parser.add_argument("--disable-native-accel", action="store_true")
    parser.add_argument("--ir-vocab-version", choices=["v4", "v5"], default="v4")
    parser.add_argument("--native-bin-subdir", default="bin")
    parser.add_argument("--allow-vocab-expand", action="store_true")
    parser.add_argument("--num-think", type=int, default=8)
    parser.add_argument("--max-prompt-len", type=int, default=160)
    parser.add_argument("--allow-think-expand", action="store_true")
    parser.add_argument("--pinned-transfers", action="store_true")
    parser.add_argument("--pack-sequences", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-first", action="store_true")
    args = parser.parse_args()

    num_think_requested = int(args.num_think)
    max_prompt_len_requested = int(args.max_prompt_len)
    global MAX_PROMPT_LEN
    MAX_PROMPT_LEN = max_prompt_len_requested
    max_prompt_len_resolved = int(MAX_PROMPT_LEN)
    _configure_ir_vocab(args.ir_vocab_version)

    if args.self_test:
        _run_self_test()
        return
    if args.self_test_first:
        _run_self_test()
    if not args.hf_ckpt_path or not args.hf_results_path:
        raise ValueError("--hf-ckpt-path and --hf-results-path are required")

    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all0 = time.perf_counter()
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    manifold_bin = Path("/tmp/manifold")
    src_manifold = _resolve_manifold_bin(args.data_dir, args.native_bin_subdir)
    shutil.copy2(src_manifold, manifold_bin)
    manifold_bin.chmod(0o755)
    print(f"Using manifold binary: {src_manifold}", flush=True)
    if not args.disable_native_accel:
        _maybe_install_vc_py_wheel(args.data_dir, bin_subdir=args.native_bin_subdir)
    pool = _ManifoldPool(
        manifold_bin, n_mask=4, n_exec=4, prefer_native=not args.disable_native_accel
    )

    print(
        f"Loading frozen {args.backbone} (split={args.layer_split}, epochs={args.epochs}, "
        f"bsz={args.batch_size}x{args.grad_accum}, ckpt={args.use_ckpt}, "
        f"ir={ACTIVE_IR_VOCAB_VERSION}, vocab={ACTIVE_VOCAB_SIZE}, "
        f"num_think={num_think_requested}, max_prompt_len={max_prompt_len_resolved}, "
        f"pinned_transfers={bool(args.pinned_transfers)}, pack_sequences={bool(args.pack_sequences)}) "
        f"on {torch.cuda.get_device_name(0)}...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForCausalLM.from_pretrained(
        args.backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Load & FREEZE validation split FIRST before loading train split
    val_path = args.val_file or (
        args.data_dir / args.dataset_dir / f"{args.dataset_dir}_sft_val.jsonl"
    )
    val_rows_raw = [
        json.loads(line)
        for line in val_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_rows = [r for r in val_rows_raw if r.get("cases")]
    val_norm_prompts = {_norm_split_prompt(r["prompt"]) for r in val_rows_raw if r.get("prompt")}
    val_new_families = {
        str(r["family"]).strip()
        for r in val_rows_raw
        if r.get("family")
        and (
            str(r["family"]).strip().startswith(("v44", "v81"))
            or str(r.get("source") or "").strip().startswith(("v44", "v81"))
        )
    }
    excl_sft_val_overlap = 0
    excl_sft_val_fam = 0
    if args.epochs > 0:
        train_path = args.train_file or (
            args.data_dir / args.dataset_dir / f"{args.dataset_dir}_sft_train.jsonl"
        )
        train_rows_raw = [
            r
            for line in train_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
            for r in [json.loads(line)]
            if any(2 <= int(x) < ACTIVE_VOCAB_SIZE for x in (r.get("ids") or []))
        ]
        train_rows = []
        for r in train_rows_raw:
            if _norm_split_prompt(r.get("prompt") or "") in val_norm_prompts:
                excl_sft_val_overlap += 1
                continue
            fam = str(r.get("family") or "").strip()
            if fam and fam in val_new_families:
                excl_sft_val_fam += 1
                continue
            train_rows.append(r)
        assert not any(
            _norm_split_prompt(r.get("prompt") or "") in val_norm_prompts for r in train_rows
        ), "SFT split hygiene violation"
        random.Random(args.seed).shuffle(train_rows)
        print(
            f"[split-hygiene] train={train_path} val={val_path} "
            f"sft_excl_val_prompt={excl_sft_val_overlap} sft_excl_val_family={excl_sft_val_fam} "
            f"verified_overlap=0 max_prompt_len={MAX_PROMPT_LEN}",
            flush=True,
        )
    else:
        train_rows = []
    print(f"Loaded v38 train={len(train_rows)}, v38_val_with_cases={len(val_rows)}", flush=True)

    if args.epochs > 0:
        t_c0 = time.perf_counter()
        tr_prompts = [_format_prompt_for_active_ir(r) for r in train_rows]
        h_tr = _cache_hidden_states(model, tokenizer, tr_prompts, args.layer_split, device)
        cache_s = round(time.perf_counter() - t_c0, 2)
        print(f"Cached {len(h_tr)} train prompt states in {cache_s:.1f}s", flush=True)
    else:
        h_tr = []
        cache_s = 0.0
        print("Skipping train hidden-state caching (--epochs 0 eval-only mode)", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    head = _DepthAwareNativeHead(
        model,
        layer_split=args.layer_split,
        rank=32,
        alpha=64.0,
        num_think=int(args.num_think),
        use_ckpt=args.use_ckpt,
        device=device,
        act_dtype=torch.bfloat16,
    )
    if args.init_ckpt:
        init_path = Path(
            hf_hub_download(
                repo_id=(args.init_repo or args.hf_model_repo),
                filename=args.init_ckpt,
                token=os.environ.get("HF_TOKEN"),
            )
        )
        head.load_mlx_compatible_safetensors(
            init_path,
            allow_vocab_expand=bool(args.allow_vocab_expand),
            allow_think_expand=bool(args.allow_think_expand),
        )
        print(
            f"Warm-started from {args.init_repo or args.hf_model_repo}/{args.init_ckpt}", flush=True
        )
    trainable_params = head.trainable_param_count()
    backbone_params = sum(p.numel() for p in model.parameters())
    pct_of_bb = round(100.0 * trainable_params / max(1, backbone_params), 4)
    adapter_mb = head.adapter_size_mb_fp16()
    print(
        f"Trainable params: {trainable_params:,} ({pct_of_bb:.3f}% of backbone, {adapter_mb:.2f} MB fp16)",
        flush=True,
    )

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    eff_bsz = args.batch_size * args.grad_accum
    if args.max_train_tokens > 0 and train_rows:
        mean_toks = sum(
            max(1, min(MAX_SEQ_LEN, sum(2 <= int(x) < ACTIVE_VOCAB_SIZE for x in r["ids"])))
            for r in train_rows
        ) / float(len(train_rows))
        est_opt_steps = max(
            1, math.ceil(float(args.max_train_tokens) / max(1.0, eff_bsz * mean_toks))
        )
    else:
        est_opt_steps = max(1, args.epochs * math.ceil(len(train_rows) / eff_bsz))
    warmup_steps = max(1, int(0.05 * est_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, est_opt_steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    t_tr0 = time.perf_counter()
    opt_steps = 0
    total_train_toks = 0
    epoch_losses: list[float] = []
    padded_positions_total = 0
    useful_positions_total = 0
    allocated_positions_total = 0
    prof_data_pack_ms: list[float] = []
    prof_fwd_bwd_ms: list[float] = []
    prof_opt_step_ms: list[float] = []
    prof_step_ms: list[float] = []

    _mlx_dir = str(Path(__file__).resolve().parent)
    if _mlx_dir not in sys.path:
        sys.path.insert(0, _mlx_dir)

    num_think_resolved = int(head.num_think)
    use_pinned = bool(args.pinned_transfers) and device.type == "cuda"
    packed_causal_kwarg: str | None = None
    if args.pack_sequences:
        from tools.packed_batch import build_packed_batch_layout, probe_packed_attention_backend

        packed_probe = probe_packed_attention_backend(device.type)
        packed_backend = str(packed_probe["selected_backend"])
        packed_causal_kwarg = packed_probe.get("causal_kwarg")
        if packed_backend not in ("varlen_attn", "block_causal_sdpa"):
            raise RuntimeError(
                f"--pack-sequences requested but no packed backend is available: {packed_probe}"
            )
        print(
            f"[pack-sequences] enabled backend={packed_backend} "
            f"causal_kwarg={packed_causal_kwarg} reason={packed_probe['reason']}",
            flush=True,
        )
    else:
        packed_backend = "dense_sdpa"

    if args.dump_lengths_out is not None:
        from tools.batch_audit import dump_length_pairs

        dump_length_pairs(
            h_tr,
            train_rows,
            args.dump_lengths_out,
            max_seq_len=MAX_SEQ_LEN,
            vocab_size=ACTIVE_VOCAB_SIZE,
        )
        print(f"Dumped train length pairs -> {args.dump_lengths_out}", flush=True)

    train_lengths: list[tuple[int, int]] = [
        (
            int(h_tr[i].shape[0]),
            max(
                1,
                min(
                    MAX_SEQ_LEN, sum(2 <= int(x) < ACTIVE_VOCAB_SIZE for x in train_rows[i]["ids"])
                ),
            ),
        )
        for i in range(len(train_rows))
    ]
    use_bucketing = args.length_bucket_mode != "none"
    if use_bucketing:
        from tools.batch_audit import (
            build_same_step_microbatches,
            build_same_step_token_mean_microbatches,
            build_windowed_microbatches,
        )

    for ep in range(1, args.epochs + 1):
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        if args.length_bucket_mode == "same_step":
            microbatches, row_weight_map = build_same_step_microbatches(
                train_lengths, order, args.batch_size, args.grad_accum, rng, think=head.num_think
            )
        elif args.length_bucket_mode == "same_step_token_mean":
            microbatches, row_weight_map = build_same_step_token_mean_microbatches(
                train_lengths, order, args.batch_size, args.grad_accum, rng, think=head.num_think
            )
        elif args.length_bucket_mode == "windowed":
            microbatches, row_weight_map = build_windowed_microbatches(
                train_lengths,
                order,
                args.batch_size,
                args.grad_accum,
                rng,
                window=args.length_bucket_window,
                think=head.num_think,
            )
        else:
            microbatches = [
                order[bi : bi + args.batch_size] for bi in range(0, len(order), args.batch_size)
            ]
            row_weight_map = {}

        head.train()
        opt.zero_grad(set_to_none=True)
        ep_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        n_mb = 0
        micro_count = 0
        t_step_cur = time.perf_counter()
        for mb_i, batch_idx in enumerate(microbatches):
            t_pk0 = time.perf_counter() if args.profile_steps else 0.0
            toks_list = [
                [
                    TYPED_BOS_ID,
                    *[int(x) for x in train_rows[i]["ids"] if 2 <= int(x) < ACTIVE_VOCAB_SIZE][
                        :MAX_SEQ_LEN
                    ],
                ]
                for i in batch_idx
            ]
            if use_pinned:
                sids_cpu = torch.tensor(
                    [_row_sig_id(train_rows[i]) for i in batch_idx],
                    dtype=torch.long,
                    pin_memory=True,
                )
                sids = sids_cpu.to(device, non_blocking=True)
            else:
                sids = torch.tensor(
                    [_row_sig_id(train_rows[i]) for i in batch_idx],
                    dtype=torch.long,
                    device=device,
                )

            if args.pack_sequences:
                h_prompts = [h_tr[idx] for idx in batch_idx]
                prompt_lens = [int(h.shape[0]) for h in h_prompts]
                w_inps = [tk[:-1] for tk in toks_list]
                flat_targets = [tok for tk in toks_list for tok in tk[1:]]
                target_lens = [len(tk) - 1 for tk in toks_list]
                layout = build_packed_batch_layout(
                    prompt_lens, target_lens, num_think=head.num_think
                )
                total_train_toks += len(flat_targets)
                useful_positions_total += layout.total_tokens
                allocated_positions_total += layout.total_tokens
                padded_positions_total = allocated_positions_total
                wtgt_flat_cpu = torch.tensor(flat_targets, dtype=torch.long, pin_memory=use_pinned)
                if args.profile_steps:
                    prof_data_pack_ms.append((time.perf_counter() - t_pk0) * 1000.0)

                t_fb0 = time.perf_counter() if args.profile_steps else 0.0
                logits = head.forward_batch_packed(
                    h_prompts,
                    sids,
                    w_inps,
                    layout,
                    backend=packed_backend,
                    causal_kwarg=packed_causal_kwarg,
                    non_blocking=use_pinned,
                )
                wtgt_dev = wtgt_flat_cpu.to(device, non_blocking=use_pinned)
                if use_bucketing:
                    tok_ws = [
                        row_weight_map[batch_idx[int(sid)]] for sid in layout.target_sample_ids
                    ]
                    per_tok = F.cross_entropy(
                        logits,
                        wtgt_dev,
                        ignore_index=-100,
                        label_smoothing=float(args.label_smoothing),
                        reduction="none",
                    )
                    w_t = torch.tensor(tok_ws, dtype=per_tok.dtype, device=per_tok.device)
                    scaled_loss = (per_tok * w_t).sum()
                    scaled_loss.backward()
                    ep_loss_t.add_(scaled_loss.detach().float() * float(args.grad_accum))
                else:
                    loss = F.cross_entropy(
                        logits,
                        wtgt_dev,
                        ignore_index=-100,
                        label_smoothing=float(args.label_smoothing),
                    )
                    (loss / float(args.grad_accum)).backward()
                    ep_loss_t.add_(loss.detach().float())
            else:
                max_p = max(int(h_tr[i].shape[0]) for i in batch_idx)
                max_w = max(len(t) for t in toks_list)
                hp = torch.zeros(
                    (len(batch_idx), max_p, head.d_model),
                    dtype=torch.float16,
                    pin_memory=use_pinned,
                )
                vp = torch.zeros((len(batch_idx), max_p), dtype=torch.bool, pin_memory=use_pinned)
                winp = torch.zeros(
                    (len(batch_idx), max_w - 1), dtype=torch.long, pin_memory=use_pinned
                )
                wtgt = torch.full(
                    (len(batch_idx), max_w - 1), -100, dtype=torch.long, pin_memory=use_pinned
                )
                for j, idx in enumerate(batch_idx):
                    hj = h_tr[idx]
                    L = int(hj.shape[0])
                    hp[j, max_p - L :, :] = hj
                    vp[j, max_p - L :] = True
                    tk = toks_list[j]
                    wlen = len(tk) - 1
                    winp[j, :wlen] = torch.tensor(tk[:-1], dtype=torch.long)
                    wtgt[j, :wlen] = torch.tensor(tk[1:], dtype=torch.long)
                    total_train_toks += wlen
                    useful_positions_total += L + wlen + head.num_think + 1
                allocated_positions_total += len(batch_idx) * (
                    max_p + max_w - 1 + head.num_think + 1
                )
                padded_positions_total = allocated_positions_total
                if args.profile_steps:
                    prof_data_pack_ms.append((time.perf_counter() - t_pk0) * 1000.0)

                t_fb0 = time.perf_counter() if args.profile_steps else 0.0
                winp_dev = winp.to(device, non_blocking=use_pinned)
                wtgt_dev = wtgt.to(device, non_blocking=use_pinned)
                logits = head.forward_batch(hp, vp, sids, winp_dev, non_blocking=use_pinned)
                if use_bucketing:
                    row_ws = [row_weight_map[idx] for idx in batch_idx]
                    scaled_loss = _compute_weighted_ce_loss(
                        logits,
                        wtgt_dev,
                        row_ws,
                        label_smoothing=float(args.label_smoothing),
                    )
                    scaled_loss.backward()
                    ep_loss_t.add_(scaled_loss.detach().float() * float(args.grad_accum))
                else:
                    loss = F.cross_entropy(
                        logits.reshape(-1, ACTIVE_VOCAB_SIZE),
                        wtgt_dev.reshape(-1),
                        ignore_index=-100,
                        label_smoothing=float(args.label_smoothing),
                    )
                    (loss / float(args.grad_accum)).backward()
                    ep_loss_t.add_(loss.detach().float())
            if args.profile_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                prof_fwd_bwd_ms.append((time.perf_counter() - t_fb0) * 1000.0)
            n_mb += 1
            micro_count += 1
            if micro_count == args.grad_accum or (mb_i + 1) >= len(microbatches):
                t_op0 = time.perf_counter() if args.profile_steps else 0.0
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if args.profile_steps:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    now_t = time.perf_counter()
                    prof_opt_step_ms.append((now_t - t_op0) * 1000.0)
                    prof_step_ms.append((now_t - t_step_cur) * 1000.0)
                    t_step_cur = now_t
                opt_steps += 1
                micro_count = 0
                if args.max_train_tokens > 0 and total_train_toks >= args.max_train_tokens:
                    break
        avg_loss = round(float(ep_loss_t.item()) / max(1, n_mb), 4)
        epoch_losses.append(avg_loss)
        print(f"  ep {ep}/{args.epochs} loss={avg_loss:.4f} toks={total_train_toks}", flush=True)
        if args.max_train_tokens > 0 and total_train_toks >= args.max_train_tokens:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t_tr0, 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0
    )

    if args.epochs > 0:
        avg_loss_fallback = epoch_losses[-1]
        del h_tr
        torch.cuda.empty_cache()
    else:
        epoch_losses = [0.0]
        avg_loss_fallback = 0.0
        train_s = 0.0
        del h_tr
        torch.cuda.empty_cache()

    # CRITICAL: Save & immediately upload MLX-compatible .safetensors checkpoint BEFORE eval!
    token_u = os.environ.get("HF_TOKEN")
    ckpt_upload_s = 0.0
    if args.epochs > 0:
        ckpt_file = Path("/tmp") / Path(args.hf_ckpt_path).name
        head.save_mlx_compatible_safetensors(ckpt_file, source_model=args.backbone)
        if token_u and args.hf_model_repo:
            t_up0 = time.perf_counter()
            print(
                f"Uploading checkpoint immediately -> {args.hf_model_repo}/{args.hf_ckpt_path}",
                flush=True,
            )
            HfApi(token=token_u).upload_file(
                path_or_fileobj=str(ckpt_file),
                path_in_repo=args.hf_ckpt_path,
                repo_id=args.hf_model_repo,
                repo_type="model",
                commit_message=f"feat(ir160): {args.backbone} split={args.layer_split} v40 Macro-IR v4 ({args.epochs}ep, loss={avg_loss_fallback})",
            )
            ckpt_upload_s = round(time.perf_counter() - t_up0, 2)
            print("  [ckpt-upload] OK", flush=True)
    else:
        print("Skipping checkpoint save/upload (--epochs 0 eval-only mode)", flush=True)

    # Evaluation (full | dev | skip; --skip-heavy-eval preserves backward compatibility)
    eff_eval_mode = str(args.eval_mode)
    run_heavy_eval = eff_eval_mode == "full" and not bool(args.skip_heavy_eval)
    try:
        head.eval()
        t_ev0 = time.perf_counter()
        v38_val_result: dict[str, Any]
        eval_296_result: dict[str, Any]
        latency_result: dict[str, Any]
        rw_res: dict[str, Any] | None = None
        m2_c1: dict[str, Any]
        m2_c2: dict[str, Any]
        v38_solved: int | None = None
        greedy_296: int | None = None
        flex_296_out: int | None = None
        core_g: int | None = None
        core_f: int | None = None
        ext_g: int | None = None
        ext_f: int | None = None
        val_eval_rows: list[dict[str, Any]] = []

        if eff_eval_mode == "skip":
            print("Skipping all post-training evaluation (--eval-mode skip)", flush=True)
            v38_val_result = {
                "skipped": True,
                "total": None,
                "valid": None,
                "solved": None,
                "acc": None,
                "by_family": {},
            }
            eval_296_result, core_g, core_f, ext_g, ext_f = _format_eval_296_result(
                eval_296_total=0,
                valid_296=0,
                greedy_296=0,
                flex_296=None,
                by_suite={},
                by_family={},
                by_len={},
                flex_skipped=True,
                skipped=True,
            )
            latency_result = _format_latency_result(None, None, prefill_skipped=True)
            m2_c1 = _build_skipped_m2()
            m2_c2 = _build_skipped_m2()
        else:
            # 1. Held-out v38_val (optionally capped in dev mode)
            if eff_eval_mode == "dev":
                dev_cap = args.dev_val_limit if args.dev_val_limit > 0 else 260
                if len(val_rows) > dev_cap:
                    dev_rng = random.Random(args.seed + 991)
                    idxs = list(range(len(val_rows)))
                    dev_rng.shuffle(idxs)
                    val_eval_rows = [val_rows[i] for i in sorted(idxs[:dev_cap])]
                else:
                    val_eval_rows = list(val_rows)
            else:
                val_eval_rows = list(val_rows)

            v38_prompts = [_format_prompt_for_active_ir(r) for r in val_eval_rows]
            h_v38 = _cache_hidden_states(model, tokenizer, v38_prompts, args.layer_split, device)
            v38_solved = 0
            v38_valid = 0
            v38_by_fam: dict[str, dict[str, int]] = defaultdict(
                lambda: {"solved": 0, "valid": 0, "total": 0}
            )
            v38_val_outcomes: dict[str, int] = {}
            if args.eval_batch_size > 1:
                v38_dec = head.decode_greedy_batch(
                    list(h_v38),
                    [_row_sig_id(r) for r in val_eval_rows],
                    val_eval_rows,
                    pool,
                    batch_size=args.eval_batch_size,
                )
                v38_mods: list[dict[str, Any] | None] = [m for _ids, m in v38_dec]
                v38_evals = pool.eval_cases_batch(
                    [(m, list(r["cases"])) for m, r in zip(v38_mods, val_eval_rows, strict=True)]
                )
                for row, mod, ev_r in zip(val_eval_rows, v38_mods, v38_evals, strict=True):
                    ok_v = bool(mod is not None and ev_r["all_passed"])
                    v38_valid += int(mod is not None)
                    v38_solved += int(ok_v)
                    if args.save_task_outcomes:
                        key_v = hashlib.sha256(
                            _norm_split_prompt(row.get("prompt") or "").encode("utf-8")
                        ).hexdigest()[:12]
                        v38_val_outcomes[key_v] = int(ok_v)
                    fm = v38_by_fam[str(row.get("family") or "other")]
                    fm["total"] += 1
                    fm["valid"] += int(mod is not None)
                    fm["solved"] += int(ok_v)
            else:
                for vi, row in enumerate(val_eval_rows):
                    init_kvs, logits0, t_tot = head._prefill_kv(
                        h_v38[vi].unsqueeze(0), _row_sig_id(row)
                    )
                    _, mod = head._decode_from_kv(init_kvs, logits0, t_tot, row, pool)
                    ok_v = pool.eval_cases_detailed(mod, list(row["cases"]))["all_passed"]
                    v38_valid += int(mod is not None)
                    v38_solved += int(ok_v)
                    if args.save_task_outcomes:
                        key_v = hashlib.sha256(
                            _norm_split_prompt(row.get("prompt") or "").encode("utf-8")
                        ).hexdigest()[:12]
                        v38_val_outcomes[key_v] = int(ok_v)
                    fm = v38_by_fam[str(row.get("family") or "other")]
                    fm["total"] += 1
                    fm["valid"] += int(mod is not None)
                    fm["solved"] += int(ok_v)
            del h_v38
            v38_val_result = {
                "skipped": False,
                "subset": eff_eval_mode == "dev" and len(val_eval_rows) < len(val_rows),
                "total": len(val_eval_rows),
                "valid": v38_valid,
                "solved": v38_solved,
                "acc": round(v38_solved / max(1, len(val_eval_rows)), 5),
                "by_family": dict(sorted(v38_by_fam.items())),
            }
            print(
                f"  [v38_val] {v38_solved}/{len(val_eval_rows)} valid={v38_valid} "
                f"({100.0 * v38_solved / max(1, len(val_eval_rows)):.1f}%)",
                flush=True,
            )

            # 2. ExecutableBench-296 (Greedy; FLEx-Bo8 + prefill timing only in full mode)
            bundle = json.loads(
                (args.data_dir / "benchmarks" / "eval_bundle_296.json").read_text(encoding="utf-8")
            )
            eval_296: list[dict[str, Any]] = []
            for sk, tasks in bundle["suites"].items():
                for t in tasks:
                    tc = dict(t)
                    tc["suite"] = sk
                    eval_296.append(tc)
            ev_prompts = [_format_prompt_for_active_ir(r) for r in eval_296]
            h_ev = _cache_hidden_states(model, tokenizer, ev_prompts, args.layer_split, device)
            if run_heavy_eval:
                prefill_ms_all: list[float] | None = _measure_prefill_ms(
                    model, tokenizer, ev_prompts, args.layer_split, device
                )
            else:
                prefill_ms_all = None

            greedy_296 = 0
            flex_296_cnt = 0
            valid_296 = 0
            by_suite: dict[str, dict[str, Any]] = defaultdict(
                lambda: {
                    "greedy": 0,
                    "flex": (0 if run_heavy_eval else None),
                    "total": 0,
                }
            )
            by_family: dict[str, dict[str, Any]] = defaultdict(
                lambda: {
                    "greedy": 0,
                    "flex": (0 if run_heavy_eval else None),
                    "total": 0,
                }
            )
            by_len: dict[str, dict[str, Any]] = defaultdict(
                lambda: {
                    "greedy": 0,
                    "flex": (0 if run_heavy_eval else None),
                    "total": 0,
                }
            )
            decode_ms_all: list[float] | None = (
                None if (not run_heavy_eval and args.eval_batch_size > 1) else []
            )
            eval_296_outcomes: dict[str, int] = {}
            if not run_heavy_eval and args.eval_batch_size > 1:
                ev_dec = head.decode_greedy_batch(
                    list(h_ev),
                    [_row_sig_id(t) for t in eval_296],
                    eval_296,
                    pool,
                    batch_size=args.eval_batch_size,
                )
                ev_mods: list[dict[str, Any] | None] = [m for _ids, m in ev_dec]
                ev_evals = pool.eval_cases_batch(
                    [
                        (m, list(t.get("cases") or []))
                        for m, t in zip(ev_mods, eval_296, strict=True)
                    ]
                )
                for ei, (task, g_mod, ev_r) in enumerate(
                    zip(eval_296, ev_mods, ev_evals, strict=True)
                ):
                    g_ok = bool(g_mod is not None and ev_r["all_passed"])
                    valid_296 += int(g_mod is not None)
                    greedy_296 += int(g_ok)
                    if args.save_task_outcomes:
                        tid_e = str(
                            task.get("id") or task.get("task_id") or f"{task['suite']}_{ei}"
                        )
                        eval_296_outcomes[tid_e] = int(g_ok)
                    st = by_suite[task["suite"]]
                    st["total"] += 1
                    st["greedy"] += int(g_ok)
                    fam_k = str(task.get("family") or task.get("category") or task["suite"])
                    fm = by_family[fam_k]
                    fm["total"] += 1
                    fm["greedy"] += int(g_ok)
                    lb = "long_gt_48" if task.get("is_long_gt_48") else "len_le_48"
                    by_len[lb]["total"] += 1
                    by_len[lb]["greedy"] += int(g_ok)
                print(
                    f"    [eval_296] {len(eval_296)}/{len(eval_296)} greedy={greedy_296} "
                    f"flex=skipped bs={args.eval_batch_size} elapsed={time.perf_counter() - t_ev0:.1f}s",
                    flush=True,
                )
            else:
                for ei, task in enumerate(eval_296):
                    cases = list(task.get("cases") or [])
                    eval_cache: dict[int, bool] = {}

                    def _pass_fn(
                        mod: dict[str, Any] | None,
                        _cases: list[dict[str, Any]] = cases,
                        _c: dict[int, bool] = eval_cache,
                    ) -> bool:
                        if mod is None:
                            return False
                        key = id(mod)
                        if key not in _c:
                            _c[key] = bool(pool.eval_cases_detailed(mod, _cases)["all_passed"])
                        return _c[key]

                    if not run_heavy_eval:
                        t_d0 = time.perf_counter()
                        init_kvs, logits0, t_tot = head._prefill_kv(
                            h_ev[ei].unsqueeze(0), _row_sig_id(task)
                        )
                        _, g_mod = head._decode_from_kv(init_kvs, logits0, t_tot, task, pool)
                        d_ms = (time.perf_counter() - t_d0) * 1000.0
                        g_ok = _pass_fn(g_mod)
                        f_ok: bool | None = None
                    else:
                        g_mod, cands, d_ms = head.decode_greedy_and_flex(
                            h_ev[ei].unsqueeze(0),
                            _row_sig_id(task),
                            task,
                            pool,
                            flex_k=args.flex_k,
                            pass_fn=_pass_fn,
                        )
                        g_ok = _pass_fn(g_mod)
                        f_ok = g_ok or any(_pass_fn(cm) for cm in cands[1:])
                    assert decode_ms_all is not None
                    decode_ms_all.append(d_ms)
                    valid_296 += int(g_mod is not None)
                    greedy_296 += int(g_ok)
                    if args.save_task_outcomes:
                        tid_e = str(
                            task.get("id") or task.get("task_id") or f"{task['suite']}_{ei}"
                        )
                        eval_296_outcomes[tid_e] = int(g_ok)
                    if f_ok is not None:
                        flex_296_cnt += int(f_ok)
                    st = by_suite[task["suite"]]
                    st["total"] += 1
                    st["greedy"] += int(g_ok)
                    if f_ok is not None:
                        st["flex"] = int(st["flex"]) + int(f_ok)
                    fam_k = str(task.get("family") or task.get("category") or task["suite"])
                    fm = by_family[fam_k]
                    fm["total"] += 1
                    fm["greedy"] += int(g_ok)
                    if f_ok is not None:
                        fm["flex"] = int(fm["flex"]) + int(f_ok)
                    lb = "long_gt_48" if task.get("is_long_gt_48") else "len_le_48"
                    by_len[lb]["total"] += 1
                    by_len[lb]["greedy"] += int(g_ok)
                    if f_ok is not None:
                        by_len[lb]["flex"] = int(by_len[lb]["flex"]) + int(f_ok)
                    if (ei + 1) % 100 == 0 or (ei + 1) == len(eval_296):
                        flex_str = str(flex_296_cnt) if run_heavy_eval else "skipped"
                        print(
                            f"    [eval_296] {ei + 1}/{len(eval_296)} greedy={greedy_296} "
                            f"flex={flex_str} elapsed={time.perf_counter() - t_ev0:.1f}s",
                            flush=True,
                        )
            del h_ev
            flex_296_out = flex_296_cnt if run_heavy_eval else None
            eval_296_result, core_g, core_f, ext_g, ext_f = _format_eval_296_result(
                eval_296_total=len(eval_296),
                valid_296=valid_296,
                greedy_296=greedy_296,
                flex_296=flex_296_out,
                by_suite=dict(by_suite),
                by_family=dict(by_family),
                by_len=dict(by_len),
                flex_skipped=not run_heavy_eval,
                skipped=False,
            )
            latency_result = _format_latency_result(
                prefill_ms_all[5:] if prefill_ms_all is not None else None,
                decode_ms_all[5:] if decode_ms_all is not None else None,
                prefill_skipped=not run_heavy_eval,
            )

            # 3 & 4. M2 sealed_600_cohort_1 and cohort_2 (fixed ordinal parser, iter_locals=4)
            if args.realworld_suite is not None and args.realworld_suite.is_file():
                rw_res = _eval_realworld_suite(
                    args.realworld_suite,
                    model,
                    tokenizer,
                    head,
                    pool,
                    args.layer_split,
                    device,
                    save_outcomes=args.save_task_outcomes,
                    eval_batch_size=args.eval_batch_size,
                )
            if not run_heavy_eval:
                m2_c1 = _build_skipped_m2()
                m2_c2 = _build_skipped_m2()
            else:
                m2_c1 = _eval_m2_cohort(
                    "m2_c1",
                    args.data_dir / "research_v1" / "sealed_600_cohort_1",
                    model,
                    tokenizer,
                    head,
                    pool,
                    args.layer_split,
                    device,
                )
                m2_c2 = _eval_m2_cohort(
                    "m2_c2",
                    args.data_dir / "research_v1" / "sealed_600_cohort_2",
                    model,
                    tokenizer,
                    head,
                    pool,
                    args.layer_split,
                    device,
                )

        eval_s = round(time.perf_counter() - t_ev0, 2)
        manifest_pad_frac = (
            round(1.0 - float(useful_positions_total) / float(allocated_positions_total), 5)
            if allocated_positions_total > 0
            else None
        )
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        gpu_vram_gb = (
            round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
            if device.type == "cuda"
            else 0.0
        )
        run_manifest = {
            "git_sha": _resolve_git_sha(),
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "num_think_requested": num_think_requested,
            "num_think_resolved": num_think_resolved,
            "max_prompt_len_requested": max_prompt_len_requested,
            "max_prompt_len_resolved": max_prompt_len_resolved,
            "pinned_transfers": bool(use_pinned),
            "pack_sequences": bool(args.pack_sequences),
            "packed_attention_backend": packed_backend,
            "useful_positions_total": int(useful_positions_total),
            "allocated_positions_total": int(allocated_positions_total),
            "padding_fraction": manifest_pad_frac,
            "effective_updates": int(opt_steps),
            "non_ignored_target_tokens": int(total_train_toks),
            "backbone": args.backbone,
            "seed": int(args.seed),
            "batch_size": int(args.batch_size),
            "grad_accum": int(args.grad_accum),
            "length_bucket_mode": args.length_bucket_mode,
            "precision": "bfloat16",
        }
        result = {
            "protocol_version": "research_v1",
            "milestone": "flagship_v40_ir160",
            "backbone": args.backbone,
            "n_layers": head.n_layers,
            "layer_split": head.layer_split,
            "n_active_layers": head.n_layers - head.layer_split,
            "active_pct": round(100.0 * (head.n_layers - head.layer_split) / head.n_layers, 2),
            "ir_vocab_version": ACTIVE_IR_VOCAB_VERSION,
            "vocab_size": ACTIVE_VOCAB_SIZE,
            "native_bin_subdir": args.native_bin_subdir,
            "allow_vocab_expand": bool(args.allow_vocab_expand),
            "num_think_tokens_requested": num_think_requested,
            "num_think_tokens_resolved": num_think_resolved,
            "max_prompt_len_requested": max_prompt_len_requested,
            "max_prompt_len_resolved": max_prompt_len_resolved,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "length_bucket_mode": args.length_bucket_mode,
            "length_bucket_window": int(args.length_bucket_window),
            "eval_mode": eff_eval_mode,
            "eval_batch_size": int(args.eval_batch_size),
            "lr": args.lr,
            "label_smoothing": args.label_smoothing,
            "dataset_dir": args.dataset_dir,
            "train_file": (str(train_path) if args.epochs > 0 else None),
            "val_file": str(val_path),
            "use_ckpt": args.use_ckpt,
            "seed": args.seed,
            "iter_locals_m2": 4,
            "train_rows": len(train_rows),
            "train_tokens": total_train_toks,
            "optimizer_steps": opt_steps,
            "epoch_losses": epoch_losses,
            "trainable_params": trainable_params,
            "pct_of_backbone": pct_of_bb,
            "adapter_size_mb_fp16": adapter_mb,
            "peak_vram_gb": peak_vram_gb,
            "cache_seconds": cache_s,
            "train_seconds": train_s,
            "ckpt_upload_seconds": ckpt_upload_s,
            "eval_seconds": eval_s,
            "wall_seconds": round(time.perf_counter() - t_all0, 2),
            "checkpoint_repo": args.hf_model_repo,
            "checkpoint_path": args.hf_ckpt_path,
            "run_manifest": run_manifest,
            "v38_val_greedy": v38_val_result,
            "eval_296": eval_296_result,
            "latency_ms_cuda": latency_result,
            "m2_sealed_600_cohort_1_prompt_only": m2_c1,
            "m2_sealed_600_cohort_2_prompt_only": m2_c2,
        }
        if args.save_task_outcomes and eff_eval_mode != "skip":
            result["task_outcomes"] = {
                "v38_val": v38_val_outcomes,
                "eval_296_greedy": eval_296_outcomes,
                "realworld_40": (rw_res.get("outcomes", {}) if rw_res else {}),
            }
        if args.profile_steps:
            pad_frac = (
                round(1.0 - float(useful_positions_total) / float(padded_positions_total), 5)
                if padded_positions_total > 0
                else None
            )
            result["profile"] = {
                "cache_seconds": cache_s,
                "train_seconds": train_s,
                "ckpt_upload_seconds": ckpt_upload_s,
                "eval_seconds": eval_s,
                "useful_target_toks_per_sec": round(total_train_toks / max(1e-6, train_s), 2)
                if train_s > 0
                else None,
                "padded_positions": padded_positions_total,
                "useful_positions": useful_positions_total,
                "padding_fraction": pad_frac,
                "data_pack_ms_p50": _pct(prof_data_pack_ms, 50) if prof_data_pack_ms else None,
                "data_pack_ms_p95": _pct(prof_data_pack_ms, 95) if prof_data_pack_ms else None,
                "fwd_bwd_ms_p50": _pct(prof_fwd_bwd_ms, 50) if prof_fwd_bwd_ms else None,
                "fwd_bwd_ms_p95": _pct(prof_fwd_bwd_ms, 95) if prof_fwd_bwd_ms else None,
                "opt_step_ms_p50": _pct(prof_opt_step_ms, 50) if prof_opt_step_ms else None,
                "opt_step_ms_p95": _pct(prof_opt_step_ms, 95) if prof_opt_step_ms else None,
                "train_step_ms_p50": _pct(prof_step_ms, 50) if prof_step_ms else None,
                "train_step_ms_p95": _pct(prof_step_ms, 95) if prof_step_ms else None,
            }
        if rw_res is not None:
            rw_prov = rw_res.get("provenance") or {}
            rw_suite_key = _rw_suite_result_key(str(rw_prov.get("suite_name") or ""))
            result["real_world_bench"] = rw_res
            result[rw_suite_key] = rw_res
            result["real_world_bench_v1"] = rw_res
            if rw_suite_key != "real_world_bench_v1":
                result["real_world_bench_v1_legacy_alias_for"] = rw_suite_key
        out_path = Path("/tmp") / Path(args.hf_results_path).name
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        v38_str = f"{v38_solved}/{len(val_eval_rows)}" if v38_solved is not None else "skipped"
        ev_str = (
            f"{greedy_296}/{flex_296_out if flex_296_out is not None else 'skipped'}"
            f" (core={core_g}/{core_f if core_f is not None else 'skipped'}, "
            f"ext={ext_g}/{ext_f if ext_f is not None else 'skipped'})"
            if greedy_296 is not None
            else "skipped"
        )
        m2_c1_str = (
            "skipped"
            if m2_c1.get("skipped")
            else f"{m2_c1['strict_hidden_exact']}s/{m2_c1['raw_wasm_exact']}e/{m2_c1['compute_total']}"
        )
        m2_c2_str = (
            "skipped"
            if m2_c2.get("skipped")
            else f"{m2_c2['strict_hidden_exact']}s/{m2_c2['raw_wasm_exact']}e/{m2_c2['compute_total']}"
        )
        p50_str = (
            f"{latency_result['total_p50']}ms"
            if latency_result.get("total_p50") is not None
            else "skipped"
        )
        print(
            f"[DONE {args.backbone} split={args.layer_split}] "
            f"v38_val={v38_str} | eval_296={ev_str} | "
            f"m2_c1={m2_c1_str} | m2_c2={m2_c2_str} | "
            f"p50={p50_str} train={train_s}s vram={peak_vram_gb}GB",
            flush=True,
        )
        if token_u and args.hf_results_repo:
            HfApi(token=token_u).upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=args.hf_results_path,
                repo_id=args.hf_results_repo,
                repo_type="dataset",
                commit_message=f"feat(ir160): {args.backbone} split={args.layer_split} v40 results ({ev_str})",
            )
            print(
                f"  [results-upload] -> {args.hf_results_repo}/{args.hf_results_path}", flush=True
            )

        # Optional: train FP32 SinglePassLatentGate at args.layer_split (e.g. Qwen3-4B H_18!)
        if args.train_gate_out and token_u and args.hf_model_repo:
            g_rows = [
                ("Explain how a compiler parses syntax trees.", 0, 0),
                ("Summarize the main themes of the industrial revolution.", 0, 0),
                ("Write a brief haiku about autumn rain.", 0, 0),
                ("Compare relational databases and document stores.", 0, 0),
                ("Describe what a JSON object is in web APIs without computing any numbers.", 0, 0),
                (
                    "Describe why hexadecimal notation is convenient for reading memory addresses.",
                    0,
                    0,
                ),
                ("What is the historical origin of Boolean algebra in logic?", 0, 0),
                ("Compare true and false truthiness rules in JavaScript versus Python.", 0, 0),
                ("Why do programmers use even and odd parity bits in serial transmission?", 0, 0),
                ("Summarize what a hexadecimal color code represents in CSS.", 0, 0),
                ("Explain conceptually what a WebAssembly linear memory page is.", 0, 0),
                (
                    "Explain how integer overflow bugs were exploited in early network daemons.",
                    0,
                    0,
                ),
                ("Explain why developers validate JSON schemas before parsing requests.", 0, 0),
                ("Describe conceptually how bitwise XOR ciphers work in textbooks.", 0, 0),
                ("Why do floating-point numbers fail exact equality checks in general?", 0, 0),
                ("Discuss the difference between a JSON array and a C struct conceptually.", 0, 0),
                ("Open the config file and check the logging level.", 0, 1),
                ("Search the repository for deprecated authentication helpers.", 0, 1),
                ("Run git status and summarize uncommitted changes.", 0, 1),
                ("Find where the HTTP server binds its port in the codebase.", 0, 1),
                ("List all Markdown files under the docs directory.", 0, 1),
                ("Inspect the Dockerfile and list exposed ports.", 0, 1),
                ("Compute i32 41 * 29 + 7.", 1, 2),
                ("Compute i32 (18 + 27) * 5.", 1, 2),
                ("Compute the i32 sum of the integer array [4, 8, 15, 16].", 1, 2),
                ("Find the maximum i32 element of [21, 5, 34, 13].", 1, 2),
                ("Compute the 10th Fibonacci number.", 1, 2),
                ("Compute factorial(9).", 1, 2),
                ("Compute gcd(48, 18).", 1, 2),
                ("Compute the sum 1 + 2 + ... + 50 iteratively.", 1, 2),
                ("Count how many set bits are in 1023.", 1, 2),
                ("Compute (4321 & 255) << 8.", 1, 2),
                ("Compute 128 * 9 in hex.", 1, 2),
                ("Compute 512 + 255 in hex.", 1, 2),
                ("Compute XOR of 1024 and 511 in hex.", 1, 2),
                ("Return hexadecimal value of 33 * 17.", 1, 2),
                ("Return JSON object for 51 * 19 with even flag.", 1, 2),
                ("Return JSON object for 88 * 14 with even flag.", 1, 2),
                ("Output JSON with value and even flag for 67 * 23.", 1, 2),
                ("Produce JSON with value and even for 125 + 64.", 1, 2),
                ("Is 812 greater than 305? Answer true or false.", 1, 2),
                ("Is 29 greater than 144? Answer true or false.", 1, 2),
                ("Is 555 equal to 555? Answer true or false.", 1, 2),
                ("Check if 64 is divisible by 8. Answer true or false.", 1, 2),
                ("Determine if 300 > 250. Answer true or false.", 1, 2),
                ("Count Collatz steps from 27 to reach 1.", 1, 2),
                ("Compute the digit sum of 98765.", 1, 2),
                ("Compute 7^13 mod 100.", 1, 2),
            ]
            # Extend with disjoint prompt_only compute/prose examples from train_rows & v37 sets if mounted
            for _src_p in (args.data_dir / "gate_prompts_188.json",):
                if _src_p.is_file():
                    g_rows = [
                        (x["prompt"], int(x["bin"]), int(x["mode"]))
                        for x in json.loads(_src_p.read_text(encoding="utf-8"))
                    ]
                    break
            g_hs = _cache_hidden_states(
                model, tokenizer, [x[0] for x in g_rows], args.layer_split, device
            )
            g_feats = []
            for h_t in g_hs:
                hf = h_t.float()
                feat = torch.cat([hf.mean(dim=0), hf[-1]], dim=0)
                rms = torch.sqrt(torch.mean(feat * feat) + 1e-6)
                g_feats.append(feat / rms)
            gx = torch.stack(g_feats, dim=0).to(device)
            gyb = torch.tensor([x[1] for x in g_rows], dtype=torch.float32, device=device)
            gym = torch.tensor([x[2] for x in g_rows], dtype=torch.long, device=device)
            dm = head.d_model
            hd = 256
            gnw = torch.ones((2 * dm,), device=device, requires_grad=True)
            gw1 = (torch.randn((hd, 2 * dm), device=device) / math.sqrt(2 * dm)).requires_grad_(
                True
            )
            gb1 = torch.zeros((hd,), device=device, requires_grad=True)
            gwb = (torch.randn((1, hd), device=device) / math.sqrt(hd)).requires_grad_(True)
            gbb = torch.zeros((1,), device=device, requires_grad=True)
            gwm = (torch.randn((3, hd), device=device) / math.sqrt(hd)).requires_grad_(True)
            gbm = torch.zeros((3,), device=device, requires_grad=True)
            gopt = torch.optim.AdamW(
                [gnw, gw1, gb1, gwb, gbb, gwm, gbm], lr=3e-3, weight_decay=1e-2
            )
            for _gep in range(60):
                gopt.zero_grad(set_to_none=True)
                gh = F.gelu(F.linear(gx * gnw.unsqueeze(0), gw1, gb1), approximate="tanh")
                lb = F.linear(gh, gwb, gbb).squeeze(-1)
                lm = F.linear(gh, gwm, gbm)
                gl = (
                    F.binary_cross_entropy_with_logits(lb, gyb)
                    + F.cross_entropy(lm, gym)
                    + 1e-3 * (gw1.pow(2).sum() + gwb.pow(2).sum() + gwm.pow(2).sum())
                )
                gl.backward()
                gopt.step()
            g_out = Path("/tmp") / Path(args.train_gate_out).name
            save_file(
                {
                    "pool_q": torch.zeros((dm,), dtype=torch.float32),
                    "norm_w": gnw.detach().cpu().float(),
                    "w1": gw1.detach().cpu().float(),
                    "b1": gb1.detach().cpu().float(),
                    "w_bin": gwb.detach().cpu().float(),
                    "b_bin": gbb.detach().cpu().float(),
                    "w_mode": gwm.detach().cpu().float(),
                    "b_mode": gbm.detach().cpu().float(),
                },
                str(g_out),
                metadata={
                    "arch": "vc_single_pass_gate_v1",
                    "d_model": str(dm),
                    "hidden_dim": str(hd),
                    "threshold": "0.500000",
                    "layer_split": str(args.layer_split),
                    "source_model": args.backbone,
                },
            )
            HfApi(token=token_u).upload_file(
                path_or_fileobj=str(g_out),
                path_in_repo=args.train_gate_out,
                repo_id=args.hf_model_repo,
                repo_type="model",
                commit_message=f"feat(v40): {args.backbone} H_{args.layer_split} single-pass gate ({len(g_rows)} disjoint prompts)",
            )
            print(f"  [gate-upload] {args.train_gate_out} ({len(g_rows)} prompts) OK", flush=True)

    finally:
        pool.close()


if __name__ == "__main__":
    main()
