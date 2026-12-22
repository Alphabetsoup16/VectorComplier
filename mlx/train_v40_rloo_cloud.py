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
"""Option B (`v39`): 2-Wave `FLEx` + Unbiased `RLOO` + Exact Masked KL for 160-Token Macro-IR v4.

Warm-starts from a `qwen25_native_wasm_head_v1` `160`-token checkpoint (default
`qwen3_14b_v39_depth20_ir160_sft.safetensors`), keeps a CPU copy of frozen reference trainable
weights (`ref_state`, zero backbone duplication) for exact analytical masked KL, runs Goldilocks
frontier filtering (`1..7/8` pass) across combined `v38` + `ArtRL` + `template` execution-verified
RL pools, optimizes unbiased `RLOO` with asymmetric Dual-Clip (`0.20 / 0.28`), hard-group gold SFT
anchoring, and continuous SFT retention batches (`0.35`), evaluates greedy masked Wasmtime pass rate
on `rl_val` every `--eval-every` steps (strict non-regression!), and finally runs the full 4-suite
evaluation (`v38_val`, `ExecutableBench-296` with fixed `expect_memory_hex`, `M2 C1`, `M2 C2`).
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
from safetensors import safe_open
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
TYPED_VOCAB_NAMES_V4: tuple[str, ...] = TYPED_VOCAB_NAMES
TYPED_VOCAB_V5_EXTRA: tuple[str, ...] = tuple(
    [f"i32_lit_{i}" for i in range(8)] + [f"i64_lit_{i}" for i in range(4)]
)
TYPED_VOCAB_NAMES_V5: tuple[str, ...] = TYPED_VOCAB_NAMES_V4 + TYPED_VOCAB_V5_EXTRA
ACTIVE_IR_VOCAB_VERSION = "v4"
TYPED_VOCAB_SIZE = len(TYPED_VOCAB_NAMES)
TYPED_NAME_TO_ID = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES)}


def _configure_ir_vocab(version: str) -> None:
    global ACTIVE_IR_VOCAB_VERSION, TYPED_VOCAB_NAMES, TYPED_VOCAB_SIZE, TYPED_NAME_TO_ID
    if version == "v4":
        ACTIVE_IR_VOCAB_VERSION = "v4"
        TYPED_VOCAB_NAMES = TYPED_VOCAB_NAMES_V4
    elif version == "v5":
        ACTIVE_IR_VOCAB_VERSION = "v5"
        TYPED_VOCAB_NAMES = TYPED_VOCAB_NAMES_V5
    else:
        raise ValueError(f"Unsupported ir_vocab_version={version!r}; expected 'v4' or 'v5'")
    TYPED_VOCAB_SIZE = len(TYPED_VOCAB_NAMES)
    TYPED_NAME_TO_ID = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES)}


def _extract_prompt_literals_v5(prompt: str) -> tuple[list[int], list[int]]:
    import sys

    sdk_root = Path(__file__).resolve().parents[1] / "sdk" / "python"
    if sdk_root.is_dir() and str(sdk_root) not in sys.path:
        sys.path.insert(0, str(sdk_root))
    from vectorcompiler.prompt_conditioning import extract_prompt_literals

    i32_l, i64_l = extract_prompt_literals(prompt)
    return [int(v) for v in i32_l], [int(v) for v in i64_l]


def _format_prompt_for_active_ir(row: dict[str, Any]) -> str:
    base = _format_sig_header_v1(row)
    if ACTIVE_IR_VOCAB_VERSION != "v5":
        return base
    i32_lits, i64_lits = _extract_prompt_literals_v5(str(row.get("prompt") or ""))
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


def _distinct_expect_count(cases: list[dict[str, Any]]) -> int:
    vals: set[tuple[str, str]] = set()
    for c in cases:
        ev = c.get("expect")
        sc_key = ""
        if isinstance(ev, dict):
            v = ev.get("value")
            if ev.get("type") == "f32" and isinstance(v, (int, float)):
                sc_key = f"f32:{float(v):.4f}"
            else:
                sc_key = f"{ev.get('type')}:{v}"
        mem_key = str(c["expect_memory_hex"]) if c.get("expect_memory_hex") is not None else ""
        vals.add((sc_key, mem_key))
    return len(vals)


def _prompt_5grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", str(text).lower())
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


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
_EQ_CMP_RE = re.compile(r"(?:==|!=|\bequal to\b)", re.I)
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
    reuse_identical: bool = True,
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
                        "clientInfo": {"name": "vc-v39-rloo", "version": "1.0"},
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
        req = {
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
            i32_lits, i64_lits = _extract_prompt_literals_v5(str(task.get("prompt") or ""))
            req["ir_vocab_version"] = "v5"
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
                    TYPED_NAME_TO_ID[n]
                    for n in (resp.get("valid_token_names") or [])
                    if n in TYPED_NAME_TO_ID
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
                TYPED_NAME_TO_ID[n]
                for n in (res.get("valid_token_names") or [])
                if n in TYPED_NAME_TO_ID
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
                    if scalar_ok and bool(out.get("matched_expect", False)):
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
        flex_alpha: float = 1.8,
        step_beta: float = 0.25,
    ) -> np.ndarray:
        if n_done == 0 or flex_alpha <= 0.0:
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


def _has_spiral_repeat(seq: list[int]) -> bool:
    if len(seq) < 12:
        return False
    for p in (2, 3, 4):
        if len(seq) >= 3 * p and seq[-p:] == seq[-2 * p : -p] == seq[-3 * p : -2 * p]:
            return True
    return False


def _compute_reward(
    res: dict[str, Any], tok_ids: list[int], *, gold_len: int | None = None
) -> float:
    if res["all_passed"] and not res["trapped"]:
        base_len = float(gold_len) if (gold_len and gold_len > 0) else 24.0
        parsimony = max(0.0, min(1.0, (base_len * 1.5 - len(tok_ids)) / max(1.0, base_len)))
        return 1.0 + 0.05 * parsimony
    rew = 0.35 * float(res["pass_rate"])
    if res["trapped"] or _has_spiral_repeat(tok_ids):
        rew -= 0.10
    return rew


def _rloo_advantages(rewards: list[float]) -> list[float]:
    k = len(rewards)
    if k < 2:
        return [0.0] * k
    arr = np.asarray(rewards, dtype=np.float64)
    if float(arr.std()) < 1e-4:
        return [0.0] * k
    mean_r = float(arr.mean())
    scale = float(k) / float(k - 1)
    return [max(-3.0, min(3.0, scale * (r - mean_r))) for r in rewards]


class _DepthAwareNativeHead(nn.Module):
    def __init__(
        self,
        base_model: Any,
        *,
        layer_split: int,
        rank: int = 32,
        alpha: float = 64.0,
        num_think: int = 8,
        use_ckpt: bool = True,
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

        self.wasm_emb = nn.Embedding(TYPED_VOCAB_SIZE, self.d_model)
        self.sig_emb = nn.Embedding(8, self.d_model)
        self.wasm_head = nn.Linear(self.d_model, TYPED_VOCAB_SIZE)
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

    def snapshot_trainable_cpu(self) -> dict[str, torch.Tensor]:
        return {
            k: p.detach().cpu().clone()
            for k, p in self.named_parameters()
            if not k.startswith("inner.")
        }

    def snapshot_trainable_device(self) -> dict[str, torch.Tensor]:
        return {
            k: p.detach().clone() for k, p in self.named_parameters() if not k.startswith("inner.")
        }

    def restore_trainable_cpu(self, state: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            own = dict(self.named_parameters())
            for k, t in state.items():
                if k in own:
                    own[k].copy_(t.to(device=self.device, dtype=own[k].dtype))

    @torch.no_grad()
    def forward_batch_with_ref_state(
        self,
        ref_state_dev: dict[str, torch.Tensor],
        h_prompt: torch.Tensor,
        valid_p: torch.Tensor,
        sig_ids: torch.Tensor,
        w_inp: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass using an on-device frozen adapter dict with zero CPU/GPU copies."""
        saved_data: list[tuple[nn.Parameter, torch.Tensor]] = []
        own = dict(self.named_parameters())
        try:
            for k, ref_t in ref_state_dev.items():
                p = own.get(k)
                if p is not None:
                    saved_data.append((p, p.data))
                    p.data = ref_t
            return self.forward_batch(
                h_prompt, valid_p, sig_ids, w_inp, use_ckpt_override=False
            ).detach()
        finally:
            for p, old_data in saved_data:
                p.data = old_data

    def save_mlx_compatible_safetensors(self, path: Path, *, source_model: str) -> None:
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
                tensors[f"layers.{li}.{section}.{proj}.lora_a"] = (
                    seq[0].weight.detach().to(torch.float16).cpu().contiguous()
                )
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
            "vocab_size": str(TYPED_VOCAB_SIZE),
            "max_sigs": "8",
            "lora_rank": str(self.rank),
            "lora_alpha": str(int(self.alpha)),
            "lora_targets": ",".join(ALL_TARGETS),
            "num_think_tokens": str(self.num_think),
            "prompt_conditioning": (
                "sig_header_v2" if ACTIVE_IR_VOCAB_VERSION == "v5" else "sig_header_v1"
            ),
            "max_prompt_len": str(MAX_PROMPT_LEN),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=meta)

    def load_mlx_compatible_safetensors(self, path: Path) -> None:
        with safe_open(str(path), framework="pt", device="cpu") as fh:
            meta = dict(fh.metadata() or {})
            if int(meta.get("vocab_size", 0)) != TYPED_VOCAB_SIZE:
                raise ValueError(
                    f"Init ckpt vocab_size={meta.get('vocab_size')} != {TYPED_VOCAB_SIZE}"
                )
            if int(meta.get("layer_split", -1)) != self.layer_split:
                raise ValueError(
                    f"Init ckpt layer_split={meta.get('layer_split')} != {self.layer_split}"
                )
            with torch.no_grad():
                self.wasm_emb.weight.copy_(fh.get_tensor("wasm_emb.weight").to(self.device))
                self.sig_emb.weight.copy_(fh.get_tensor("sig_emb.weight").to(self.device))
                self.wasm_head.weight.copy_(fh.get_tensor("wasm_head.weight").to(self.device))
                self.wasm_head.bias.copy_(fh.get_tensor("wasm_head.bias").to(self.device))
                self.emb_scale.copy_(fh.get_tensor("emb_scale").reshape(1).to(self.device))
                if self.think_emb is not None and "think_emb.weight" in fh.keys():  # noqa: SIM118
                    self.think_emb.copy_(fh.get_tensor("think_emb.weight").to(self.device))
                for li in range(self.layer_split, self.n_layers):
                    for proj in ALL_TARGETS:
                        section = "mlp" if proj in MLP_PROJS else "self_attn"
                        seq = self.loras[f"l{li}_{proj}"]
                        seq[0].weight.copy_(
                            fh.get_tensor(f"layers.{li}.{section}.{proj}.lora_a").to(self.device)
                        )
                        seq[1].weight.copy_(
                            fh.get_tensor(f"layers.{li}.{section}.{proj}.lora_b").to(self.device)
                        )

    def _proj(self, x: torch.Tensor, li: int, proj: str, base_mod: nn.Module) -> torch.Tensor:
        out = base_mod(x)
        delta = self.loras[f"l{li}_{proj}"](x.float()) * self.scale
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
        self, valid_p: torch.Tensor, tail_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = valid_p.shape[0]
        tail_valid = torch.ones((bsz, tail_len), dtype=torch.bool, device=self.device)
        valid_k = torch.cat([valid_p.to(self.device), tail_valid], dim=1)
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
        use_ckpt_override: bool | None = None,
    ) -> torch.Tensor:
        bsz, p_len, _ = h_prompt.shape
        hp = h_prompt.to(device=self.device, dtype=self.act_dtype)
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
        attn_mask, cu, su = self._build_mask_and_rope(valid_p, x.shape[1] - p_len)
        do_ckpt = (
            (self.use_ckpt and self.training)
            if use_ckpt_override is None
            else bool(use_ckpt_override)
        )
        for li in range(self.layer_split, self.n_layers):
            if do_ckpt:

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

    @torch.no_grad()
    def _prefill_kv(
        self, h_prompt: torch.Tensor, sig_id: int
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
        temp: float = 0.0,
        rng_np: np.random.Generator | None = None,
        flex_state: _FlexState | None = None,
        n_done: int = 0,
        flex_alpha: float = 1.8,
        record_masks: bool = False,
    ) -> tuple[list[int], dict[str, Any] | None, list[list[int]], list[float]]:
        kvs = list(init_kvs)
        logits = logits0
        tok_ids: list[int] = []
        tok_names: list[str] = []
        valid_hist: list[list[int]] = []
        beh_lps: list[float] = []
        offset = t_tot
        for step in range(MAX_SEQ_LEN):
            valid_ids, _ = pool.query_mask(task, tok_names, decode=False)
            if not valid_ids:
                break
            eff_logits = (
                flex_state.apply(logits, valid_ids, tok_ids, step, n_done, flex_alpha=flex_alpha)
                if flex_state is not None
                else logits
            )
            if temp > 0.0 and len(valid_ids) > 1 and rng_np is not None:
                vals = np.array([float(eff_logits[v]) / temp for v in valid_ids], dtype=np.float64)
                vals -= vals.max()
                probs = np.exp(vals)
                probs /= probs.sum()
                pick_idx = int(rng_np.choice(len(valid_ids), p=probs))
                best_id = valid_ids[pick_idx]
            else:
                best_id = max(valid_ids, key=lambda v: float(eff_logits[v]))
            if record_masks:
                valid_hist.append(list(valid_ids))
                max_lv = max(float(logits[v]) for v in valid_ids)
                raw_v = np.array([float(logits[v]) - max_lv for v in valid_ids], dtype=np.float64)
                lse = math.log(float(np.exp(raw_v).sum()))
                # Exact masked log-prob under unperturbed policy logits
                beh_lps.append(float((float(logits[best_id]) - max_lv) - lse))
            tok_ids.append(best_id)
            tname = TYPED_VOCAB_NAMES[best_id]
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
        return tok_ids, mod, valid_hist, beh_lps

    @torch.no_grad()
    def _decode_batch_from_kv(
        self,
        init_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        logits0: np.ndarray,
        t_tot: int,
        task: dict[str, Any],
        pool: _ManifoldPool,
        *,
        temps: list[float],
        rng_np: np.random.Generator | None = None,
        flex_state: _FlexState | None = None,
        n_done: int = 0,
        flex_alpha: float = 1.8,
        record_masks: bool = False,
        out_prop_lps: list[list[float]] | None = None,
    ) -> list[tuple[list[int], dict[str, Any] | None, list[list[int]], list[float]]]:
        bsz = len(temps)
        if bsz == 0:
            return []
        kvs = [(pk.expand(bsz, -1, -1, -1), pv.expand(bsz, -1, -1, -1)) for pk, pv in init_kvs]
        alive = [True] * bsz
        tok_ids: list[list[int]] = [[] for _ in range(bsz)]
        tok_names: list[list[str]] = [[] for _ in range(bsz)]
        valid_hist: list[list[list[int]]] = [[] for _ in range(bsz)]
        beh_lps: list[list[float]] = [[] for _ in range(bsz)]
        if out_prop_lps is not None:
            out_prop_lps.clear()
            out_prop_lps.extend([[] for _ in range(bsz)])
        logits = np.broadcast_to(logits0[None, :], (bsz, logits0.shape[-1])).copy()
        offset = t_tot
        n_rep = self.n_heads // self.n_kv_heads
        for step in range(MAX_SEQ_LEN):
            if not any(alive):
                break
            next_ids = [0] * bsz
            active_indices = [b for b in range(bsz) if alive[b]]
            mask_results = pool.query_mask_batch(
                [(task, tok_names[b], False) for b in active_indices]
            )
            for b, (valid_ids, _) in zip(active_indices, mask_results, strict=True):
                if not valid_ids:
                    alive[b] = False
                    continue
                eff_logits = (
                    flex_state.apply(
                        logits[b], valid_ids, tok_ids[b], step, n_done, flex_alpha=flex_alpha
                    )
                    if flex_state is not None
                    else logits[b]
                )
                if temps[b] > 0.0 and len(valid_ids) > 1 and rng_np is not None:
                    vals = np.array(
                        [float(eff_logits[v]) / temps[b] for v in valid_ids], dtype=np.float64
                    )
                    vals -= vals.max()
                    probs = np.exp(vals)
                    probs /= probs.sum()
                    pick_idx = int(rng_np.choice(len(valid_ids), p=probs))
                    best_id = valid_ids[pick_idx]
                    prop_lp = float(math.log(max(1e-30, float(probs[pick_idx]))))
                else:
                    best_id = max(valid_ids, key=lambda v: float(eff_logits[v]))
                    prop_lp = 0.0
                if record_masks:
                    valid_hist[b].append(list(valid_ids))
                    max_lv = max(float(logits[b][v]) for v in valid_ids)
                    raw_v = np.array(
                        [float(logits[b][v]) - max_lv for v in valid_ids], dtype=np.float64
                    )
                    lse = math.log(float(np.exp(raw_v).sum()))
                    beh_lps[b].append(float((float(logits[b][best_id]) - max_lv) - lse))
                    if out_prop_lps is not None:
                        out_prop_lps[b].append(prop_lp)
                tok_ids[b].append(best_id)
                tname = TYPED_VOCAB_NAMES[best_id]
                tok_names[b].append(tname)
                if tname == "return":
                    alive[b] = False
                else:
                    next_ids[b] = best_id
            if not any(alive):
                break
            nxt_t = torch.tensor(next_ids, dtype=torch.long, device=self.device).unsqueeze(1)
            step_x = (self.wasm_emb(nxt_t) * self.emb_scale).to(self.act_dtype)
            pos1 = torch.full((bsz, 1), offset, dtype=torch.long, device=self.device)
            c1, s1 = self.inner.rotary_emb(step_x, pos1)
            cu1, su1 = c1.unsqueeze(1).to(self.act_dtype), s1.unsqueeze(1).to(self.act_dtype)
            new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for idx, li in enumerate(range(self.layer_split, self.n_layers)):
                layer = self.inner.layers[li]
                res = step_x
                hn = layer.input_layernorm(step_x)
                attn = layer.self_attn
                q = (
                    self._proj(hn, li, "q_proj", attn.q_proj)
                    .view(bsz, 1, self.n_heads, self.head_dim)
                    .transpose(1, 2)
                )
                k = (
                    self._proj(hn, li, "k_proj", attn.k_proj)
                    .view(bsz, 1, self.n_kv_heads, self.head_dim)
                    .transpose(1, 2)
                )
                v = (
                    self._proj(hn, li, "v_proj", attn.v_proj)
                    .view(bsz, 1, self.n_kv_heads, self.head_dim)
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
                    q, _repeat_kv(k, n_rep), _repeat_kv(v, n_rep), is_causal=False
                )
                att = att.transpose(1, 2).contiguous().view(bsz, 1, self.n_heads * self.head_dim)
                step_x = res + self._proj(att, li, "o_proj", attn.o_proj)
                mn = layer.post_attention_layernorm(step_x)
                g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
                u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
                step_x = step_x + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)
            kvs = new_kvs
            offset += 1
            logits = self.wasm_head(self.inner.norm(step_x[:, 0, :]).float()).cpu().numpy()
        decode_results = pool.query_mask_batch([(task, tok_names[b], True) for b in range(bsz)])
        out: list[tuple[list[int], dict[str, Any] | None, list[list[int]], list[float]]] = []
        for b, (_, mod) in enumerate(decode_results):
            out.append((tok_ids[b], mod, valid_hist[b], beh_lps[b]))
        return out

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
        | tuple[list[tuple[list[int], dict[str, Any] | None]], list[np.ndarray]]
    ):
        n = len(tasks)
        if n == 0:
            return ([], []) if return_first_logits else []
        eff_bs = max(1, int(batch_size))
        self.eval()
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
                    tname = TYPED_VOCAB_NAMES[best_id]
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
        g_ids, g_mod, _, _ = self._decode_from_kv(init_kvs, logits0, t_tot, task, pool)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        greedy_decode_ms = (time.perf_counter() - t0) * 1000.0
        cands.append(g_mod)
        if pass_fn is not None and pass_fn(g_mod):
            return g_mod, cands, greedy_decode_ms
        fstate.record(g_ids)
        for k_i in range(1, flex_k):
            t_ids, t_mod, _, _ = self._decode_from_kv(
                init_kvs, logits0, t_tot, task, pool, flex_state=fstate, n_done=k_i, flex_alpha=2.2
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
) -> list[torch.Tensor]:
    inner = model.model
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    main_out: list[torch.Tensor] = []
    store_dt = torch.float16 if device.type == "cuda" else torch.float32
    for i in range(0, len(prompts), bsz):
        chunk = prompts[i : i + bsz]
        enc_ids = [tokenizer.encode(p, add_special_tokens=False)[:MAX_PROMPT_LEN] for p in chunk]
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
    model: Any, tokenizer: Any, prompts: list[str], layer_split: int, device: torch.device
) -> list[float]:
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
    iface_tens: dict[str, np.ndarray] | None = None,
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
    raw_hs = (
        _cache_hidden_states(model, tokenizer, [p["prompt"] for p in prompts], layer_split, device)
        if iface_tens is not None
        else None
    )
    ifaces = [
        _infer_interface_from_prompt(
            p["prompt"],
            iter_locals=4,
            iface_tens=iface_tens,
            h_split=(raw_hs[i].float().numpy() if raw_hs is not None else None),
        )
        for i, p in enumerate(prompts)
    ]
    del raw_hs
    fmt_prompts = [_format_prompt_for_active_ir(ifc) for ifc in ifaces]
    h_m2 = _cache_hidden_states(model, tokenizer, fmt_prompts, layer_split, device)
    m2_exact = 0
    m2_strict = 0
    m2_total = 0
    by_stratum: dict[str, dict[str, int]] = defaultdict(
        lambda: {"exact": 0, "strict": 0, "valid": 0, "trapped": 0, "total": 0}
    )
    for mi, prow in enumerate(prompts):
        tgt = targets[str(prow["request_id"])]
        if not tgt.get("is_compute", True):
            continue
        ifc = ifaces[mi]
        init_kvs, logits0, t_tot = head._prefill_kv(h_m2[mi].unsqueeze(0), ifc["sig_id"])
        _, mod, _, _ = head._decode_from_kv(init_kvs, logits0, t_tot, ifc, pool)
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
        bs = by_stratum[str(tgt.get("stratum") or "other")]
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


def _masked_kl_and_logp(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    acts: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ml = logits.masked_fill(~valid_mask, -1e9)
    rml = ref_logits.masked_fill(~valid_mask, -1e9)
    lp = F.log_softmax(ml, dim=-1)
    rlp = F.log_softmax(rml, dim=-1)
    tok_lp = lp.gather(-1, acts.unsqueeze(-1)).squeeze(-1)
    p = lp.exp()
    kl = (p * (lp - rlp)).sum(dim=-1).clamp_min(0.0)
    return tok_lp, kl


def _load_jsonl_rows(path: Path, *, require_cases: bool = False) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if require_cases and not r.get("cases"):
            continue
        rows.append(r)
    return rows


def _apply_require_call_gate(
    row: dict[str, Any], tok_ids: list[int], ok: bool, rew: float
) -> tuple[bool, float]:
    """Enforce compositional call usage when `row.get('require_call')` is True."""
    if not bool(row.get("require_call")):
        return ok, rew
    used_call = any(
        0 <= int(t) < len(TYPED_VOCAB_NAMES)
        and TYPED_VOCAB_NAMES[int(t)].startswith(("call_local", "call_import"))
        for t in tok_ids
    )
    if not used_call:
        return False, min(float(rew), 0.25)
    return ok, rew


def _run_self_test() -> None:
    import tempfile

    from transformers import Qwen2Config, Qwen2ForCausalLM

    print("Running v39 RLOO --self-test on tiny 4-layer CPU model...", flush=True)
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
        use_ckpt=True,
        device=device,
        act_dtype=torch.float32,
    )
    adv = _rloo_advantages([1.05, 1.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert abs(sum(adv)) < 1e-6
    hp = torch.randn(2, 6, 64)
    vp = torch.ones((2, 6), dtype=torch.bool)
    sids = torch.tensor([1, 2], dtype=torch.long)
    winp = torch.tensor([[1, 127, 159], [1, 148, 2]], dtype=torch.long)
    acts = torch.tensor([[127, 159, 2], [148, 2, 2]], dtype=torch.long)
    vmask = torch.zeros((2, 3, TYPED_VOCAB_SIZE), dtype=torch.bool)
    vmask[..., :TYPED_VOCAB_SIZE] = True
    head.train()
    logits = head.forward_batch(hp, vp, sids, winp)
    tlp, kl = _masked_kl_and_logp(logits, logits.detach() - 0.01, acts, vmask)
    loss = -(tlp * torch.tensor([1.0, -1.0]).unsqueeze(1)).mean() + 0.06 * kl.mean()
    loss.backward()
    assert torch.isfinite(loss)
    snap = head.snapshot_trainable_cpu()
    head.restore_trainable_cpu(snap)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "rloo.safetensors"
        head.save_mlx_compatible_safetensors(p, source_model="Qwen/Qwen3-test")
        head.load_mlx_compatible_safetensors(p)

    # Verify batched KV decode matches single-stream decode exactly.
    class _DummyPool:
        def query_mask(
            self, _task: dict[str, Any], tok_names: list[str], *, decode: bool = False
        ) -> tuple[list[int], dict[str, Any] | None]:
            if decode:
                return [], {"dummy": len(tok_names)}
            return ([2] if len(tok_names) >= 3 else [14, 15, 25, 2]), None

        def query_mask_batch(
            self, items: list[tuple[dict[str, Any], list[str], bool]]
        ) -> list[tuple[list[int], dict[str, Any] | None]]:
            return [self.query_mask(t, names, decode=dec) for t, names, dec in items]

    head.eval()
    init_kvs, logits0, t_tot = head._prefill_kv(hp[:1], 1)
    dummy_pool = _DummyPool()
    s_ids, _, s_vh, s_lp = head._decode_from_kv(
        init_kvs,
        logits0,
        t_tot,
        {},
        dummy_pool,
        temp=0.0,
        record_masks=True,  # type: ignore[arg-type]
    )
    b_res = head._decode_batch_from_kv(
        init_kvs,
        logits0,
        t_tot,
        {},
        dummy_pool,  # type: ignore[arg-type]
        temps=[0.0, 0.0],
        record_masks=True,
    )
    for b_ids, _, b_vh, b_lp in b_res:
        assert b_ids == s_ids, f"batched ids {b_ids} != single {s_ids}"
        assert b_vh == s_vh
        assert np.allclose(b_lp, s_lp, atol=1e-5), f"batched lps {b_lp} != single {s_lp}"
    # Verify snapshot_trainable_cpu keys match non-inner state_dict keys and
    # forward_batch_with_ref_state matches CPU swap bit-for-bit.
    old_keys = {k for k in head.state_dict() if not k.startswith("inner.")}
    snap_cpu = head.snapshot_trainable_cpu()
    snap_dev = head.snapshot_trainable_device()
    assert set(snap_cpu.keys()) == old_keys and set(snap_dev.keys()) == old_keys
    with torch.no_grad():
        for name, p in head.named_parameters():
            if not name.startswith("inner."):
                p.add_(torch.randn_like(p) * 0.02)
    cur_cpu = head.snapshot_trainable_cpu()
    head.restore_trainable_cpu(snap_cpu)
    head.eval()
    with torch.no_grad():
        ref_log_cpu = head.forward_batch(hp, vp, sids, winp).detach()
    head.restore_trainable_cpu(cur_cpu)
    head.train()
    ref_log_dev = head.forward_batch_with_ref_state(snap_dev, hp, vp, sids, winp)
    assert torch.equal(ref_log_cpu, ref_log_dev), "device shadow ref logits diverged from CPU swap"

    # Verify decode_greedy_batch matches single-item decode with active-row compaction.
    class _VarLenPool:
        def __init__(self) -> None:
            self._seqs = [[14, 2], [15, 16, 2], [14, 15, 16, 17, 2], [15, 14, 17, 16, 15, 2]]

        def query_mask(
            self, task: dict[str, Any], names: list[str], *, decode: bool = False
        ) -> tuple[list[int], dict[str, Any] | None]:
            if decode:
                return [], {"ok": True, "len": len(names)}
            seq = self._seqs[task["idx"]]
            step = len(names)
            return (
                ([], None) if step >= len(seq) else (sorted({seq[step], 14, 15, 16, 17, 2}), None)
            )

        def query_mask_batch(
            self, items: list[tuple[dict[str, Any], list[str], bool]]
        ) -> list[tuple[list[int], dict[str, Any] | None]]:
            return [self.query_mask(t, nm, decode=d) for t, nm, d in items]

    vp_pool = _VarLenPool()
    p_hs = [torch.randn(L, 64) for L in (3, 9, 5, 7)]
    p_sids = [0, 1, 2, 4]
    p_tasks = [{"idx": i} for i in range(4)]
    head.eval()
    s_outs = []
    s_l0s = []
    for hi, si, tk in zip(p_hs, p_sids, p_tasks, strict=True):
        ikv, l0, t_tot = head._prefill_kv(hi.unsqueeze(0), si)
        ids_s, _, _, _ = head._decode_from_kv(ikv, l0, t_tot, tk, vp_pool, temp=0.0)  # type: ignore[arg-type]
        s_outs.append(ids_s)
        s_l0s.append(l0)
    b_outs, b_l0s = head.decode_greedy_batch(
        p_hs,
        p_sids,
        p_tasks,
        vp_pool,
        batch_size=4,
        return_first_logits=True,  # type: ignore[arg-type]
    )
    max_l0_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(s_l0s, b_l0s, strict=True))
    assert max_l0_diff < 1e-4, f"batched prefill logit diff {max_l0_diff}"
    for i, (si_ids, (bi_ids, _)) in enumerate(zip(s_outs, b_outs, strict=True)):
        assert si_ids == bi_ids, f"decode_greedy_batch mismatch item {i}: {si_ids} vs {bi_ids}"

    # Verify require_call anti-cheat gate.
    call_tid = TYPED_NAME_TO_ID["call_local_0"]
    assert _apply_require_call_gate({"require_call": True}, [14, 2], True, 1.05) == (False, 0.25)
    assert _apply_require_call_gate({"require_call": True}, [call_tid, 2], True, 1.05) == (
        True,
        1.05,
    )
    assert _apply_require_call_gate({"require_call": False}, [14, 2], True, 1.05) == (True, 1.05)
    print(
        f"Self-test PASSED (loss={loss.item():.4f}, rloo_sum={sum(adv):.2e}, "
        f"batch_l0_diff={max_l0_diff:.2e}).",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="Qwen/Qwen3-14B")
    parser.add_argument("--layer-split", type=int, default=20)
    parser.add_argument("--init-repo", default="")
    parser.add_argument("--init-ckpt", default="qwen3_14b_v39_depth20_ir160_sft.safetensors")
    parser.add_argument("--soup-repo", default="")
    parser.add_argument("--soup-ckpt", default="")
    parser.add_argument("--soup-alpha", type=float, default=0.50)
    parser.add_argument("--ref-repo", default="")
    parser.add_argument("--ref-ckpt", default="")
    parser.add_argument("--ref-adapter-device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--eval-mode", choices=["full", "dev", "skip"], default="full")
    parser.add_argument("--dev-val-limit", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--save-task-outcomes", action="store_true")
    parser.add_argument("--profile-steps", action="store_true")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--eval-every", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.06)
    parser.add_argument("--retain-sft-weight", type=float, default=0.35)
    parser.add_argument("--hard-gold-weight", type=float, default=0.25)
    parser.add_argument("--retain-label-smoothing", type=float, default=0.0)
    parser.add_argument("--flex-alpha", type=float, default=1.8)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--frontier-filter", action="store_true")
    parser.add_argument("--preserve-partial-var-groups", action="store_true")
    parser.add_argument("--pure-masked-control", action="store_true")
    parser.add_argument("--log-rl-diagnostics", action="store_true")
    parser.add_argument("--exclude-sft-train", action="store_true")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--flex-k", type=int, default=8)
    parser.add_argument("--dataset-dir", default="v40")
    parser.add_argument("--rl-pool-file", type=Path, default=None)
    parser.add_argument("--include-legacy-v17-pools", action="store_true")
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--sft-train-file", type=Path, default=None)
    parser.add_argument("--realworld-suite", type=Path, default=None)
    parser.add_argument("--rl-pool-limit", type=int, default=3000)
    parser.add_argument("--val-sample-size", type=int, default=260)
    parser.add_argument("--interface-extractor-ckpt", default="")
    parser.add_argument("--data-dir", type=Path, default=Path("/vcdata"))
    parser.add_argument("--ir-vocab-version", choices=["v4", "v5"], default="v4")
    parser.add_argument("--native-bin-subdir", default="bin")
    parser.add_argument("--hf-model-repo", default="swolf616/vectorcompiler-v13")
    parser.add_argument("--hf-ckpt-path", default="qwen3_14b_v39_depth20_ir160_rloo.safetensors")
    parser.add_argument("--hf-results-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument(
        "--hf-results-path",
        default="research_v1/flagship_qwen3_14b_v39_depth20_ir160_rloo_results.json",
    )
    parser.add_argument("--disable-native-accel", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-first", action="store_true")
    args = parser.parse_args()
    _configure_ir_vocab(args.ir_vocab_version)

    if args.self_test:
        _run_self_test()
        return
    if args.self_test_first:
        _run_self_test()

    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all0 = time.perf_counter()
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    rng_np = np.random.default_rng(args.seed)

    manifold_bin = Path("/tmp/manifold")
    src_sub = args.data_dir / args.native_bin_subdir
    src_bin = (
        src_sub / "manifold"
        if (src_sub / "manifold").is_file()
        else src_sub / "manifold-linux-x86_64"
    )
    shutil.copy2(src_bin, manifold_bin)
    manifold_bin.chmod(0o755)
    if not args.disable_native_accel:
        _maybe_install_vc_py_wheel(args.data_dir, bin_subdir=args.native_bin_subdir)
    pool = _ManifoldPool(
        manifold_bin, n_mask=4, n_exec=4, prefer_native=not args.disable_native_accel
    )

    print(
        f"Loading {args.backbone} (split={args.layer_split}, init={args.init_ckpt}, "
        f"steps={args.steps}, G={args.group_size}, lr={args.lr}, kl={args.kl_beta})...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForCausalLM.from_pretrained(
        args.backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    head = _DepthAwareNativeHead(
        model,
        layer_split=args.layer_split,
        rank=32,
        alpha=64.0,
        num_think=8,
        use_ckpt=True,
        device=device,
        act_dtype=torch.bfloat16,
    )
    token_u = os.environ.get("HF_TOKEN")
    init_path = Path(
        hf_hub_download(
            repo_id=(args.init_repo or args.hf_model_repo),
            filename=args.init_ckpt,
            token=token_u,
        )
    )
    head.load_mlx_compatible_safetensors(init_path)
    if args.soup_ckpt:
        soup_a = float(args.soup_alpha)
        if not (0.0 <= soup_a <= 1.0):
            raise ValueError(f"--soup-alpha must be in [0, 1], got {soup_a}")
        init_state = head.snapshot_trainable_cpu()
        soup_path = Path(
            hf_hub_download(
                repo_id=(args.soup_repo or args.hf_model_repo),
                filename=args.soup_ckpt,
                token=token_u,
            )
        )
        head.load_mlx_compatible_safetensors(soup_path)
        soup_state = head.snapshot_trainable_cpu()
        blended = {
            k: (soup_a * init_state[k].float() + (1.0 - soup_a) * soup_state[k].float()).to(
                init_state[k].dtype
            )
            for k in init_state
        }
        head.restore_trainable_cpu(blended)
        print(
            f"Blended weight soup: {soup_a:.2f}*{args.init_ckpt} + "
            f"{1.0 - soup_a:.2f}*{args.soup_ckpt}",
            flush=True,
        )
    if args.ref_ckpt:
        cur_init = head.snapshot_trainable_cpu()
        ref_path = Path(
            hf_hub_download(
                repo_id=(args.ref_repo or args.hf_model_repo),
                filename=args.ref_ckpt,
                token=token_u,
            )
        )
        head.load_mlx_compatible_safetensors(ref_path)
        ref_state = head.snapshot_trainable_cpu()
        head.restore_trainable_cpu(cur_init)
        print(f"Loaded independent KL ref_state from {args.ref_ckpt}", flush=True)
    else:
        ref_state = head.snapshot_trainable_cpu()
    ref_state_gpu: dict[str, torch.Tensor] | None = (
        {k: t.to(device=device) for k, t in ref_state.items()}
        if args.ref_adapter_device == "gpu"
        else None
    )
    if ref_state_gpu is not None:
        print(
            f"Loaded init checkpoint {args.init_ckpt} and pinned ref_state on {device}",
            flush=True,
        )
    else:
        # Frozen shadow reference head parameters on CPU, swapped temporarily via forward-only no_grad cache
        print(f"Loaded init checkpoint {args.init_ckpt} and saved CPU ref_state", flush=True)

    # Load & FREEZE validation sets FIRST before constructing RL or SFT-retention pools
    def _norm_split_prompt(text: str) -> str:
        """Operator-preserving prompt normalization (keeps + - * / % & | ^ << >> < > <= >= == !=)."""
        return re.sub(r"\s+", " ", str(text).strip().lower()).rstrip(".").strip()

    pre_artrl_path = args.data_dir / "v17" / "v17_pre_artrl_ood_rl_val.jsonl"
    if pre_artrl_path.exists():
        pre_artrl_val = _load_jsonl_rows(pre_artrl_path, require_cases=True)
    else:
        pre_artrl_val = []
        print(
            "[split] optional pre_artrl_val missing, building rl_val from val_file only",
            flush=True,
        )
    _NEW_SRC_PREFIXES = ("v42_", "v43_", "v44", "v81", "v82", "v83")
    val_path = args.val_file or (
        args.data_dir / args.dataset_dir / f"{args.dataset_dir}_sft_val.jsonl"
    )
    v38_val_raw = _load_jsonl_rows(val_path, require_cases=False)
    v38_val_all = [r for r in v38_val_raw if r.get("cases")]
    val_norm_prompts: set[str] = {
        _norm_split_prompt(r["prompt"]) for r in (*v38_val_raw, *pre_artrl_val) if r.get("prompt")
    }
    val_families: set[str] = {
        str(r.get("family") or "").strip()
        for r in (*v38_val_raw, *pre_artrl_val)
        if str(r.get("family") or "").strip()
    }
    val_5grams: set[tuple[str, ...]] = set()
    for _vr in (*v38_val_raw, *pre_artrl_val):
        if _vr.get("prompt"):
            val_5grams |= _prompt_5grams(_vr["prompt"])

    v_long = [r for r in v38_val_all if len(r.get("ids") or []) > 48]
    v_rest_new = [
        r
        for r in v38_val_all
        if len(r.get("ids") or []) <= 48
        and (
            str(r.get("source") or "").startswith(_NEW_SRC_PREFIXES)
            or str(r.get("family") or "").startswith(_NEW_SRC_PREFIXES)
        )
    ]
    v_rest_base = [
        r
        for r in v38_val_all
        if len(r.get("ids") or []) <= 48
        and not (
            str(r.get("source") or "").startswith(_NEW_SRC_PREFIXES)
            or str(r.get("family") or "").startswith(_NEW_SRC_PREFIXES)
        )
    ]
    rng.shuffle(v_long)
    rng.shuffle(v_rest_new)
    rng.shuffle(v_rest_base)
    v_take = max(0, args.val_sample_size - min(len(pre_artrl_val), 100))
    long_take = min(len(v_long), 40)
    rem = max(0, v_take - long_take)
    new_take = min(len(v_rest_new), rem // 2)
    base_take = min(len(v_rest_base), rem - new_take)
    if new_take + base_take < rem:
        if len(v_rest_new) > new_take:
            new_take = min(len(v_rest_new), rem - base_take)
        else:
            base_take = min(len(v_rest_base), rem - new_take)
    rl_val = (
        pre_artrl_val[:100] + v_long[:long_take] + v_rest_new[:new_take] + v_rest_base[:base_take]
    )

    sft_train_path = args.sft_train_file or (
        args.data_dir / args.dataset_dir / f"{args.dataset_dir}_sft_train.jsonl"
    )
    sft_all_raw = [
        r
        for r in _load_jsonl_rows(sft_train_path)
        if any(2 <= int(x) < TYPED_VOCAB_SIZE for x in (r.get("ids") or []))
    ]
    sft_train_norm_prompts: set[str] = {
        _norm_split_prompt(r["prompt"]) for r in sft_all_raw if r.get("prompt")
    }

    # Load RL pools and HARD-EXCLUDE every validation prompt, family (incl. artrl_ prefixes),
    # high 5-gram overlap on legacy v17 pools, and constant-output / all-zero tasks
    rl_pool_path = args.rl_pool_file or (
        args.data_dir / args.dataset_dir / f"{args.dataset_dir}_rl_pool.jsonl"
    )
    p_v38_rl_raw = _load_jsonl_rows(rl_pool_path, require_cases=True)
    use_legacy_v17 = (args.rl_pool_file is None) or bool(args.include_legacy_v17_pools)
    p_artrl_raw = (
        _load_jsonl_rows(args.data_dir / "v17" / "v17_artrl_ood_rl_pool.jsonl", require_cases=True)
        if use_legacy_v17
        else []
    )
    p_tmpl_raw = (
        _load_jsonl_rows(args.data_dir / "v17" / "v17_template_rl_train.jsonl", require_cases=True)
        if use_legacy_v17
        else []
    )
    excl_rl_prompt = 0
    excl_rl_family = 0
    excl_rl_5gram = 0
    excl_rl_const_out = 0
    excl_rl_in_sft = 0

    def _filter_rl_rows(
        rows: list[dict[str, Any]], *, check_5gram: bool = False
    ) -> list[dict[str, Any]]:
        nonlocal excl_rl_prompt, excl_rl_family, excl_rl_5gram, excl_rl_const_out, excl_rl_in_sft
        kept: list[dict[str, Any]] = []
        for r in rows:
            np_ = _norm_split_prompt(r.get("prompt") or "")
            if not np_ or np_ in val_norm_prompts:
                excl_rl_prompt += 1
                continue
            if args.exclude_sft_train and np_ in sft_train_norm_prompts:
                excl_rl_in_sft += 1
                continue
            fam = str(r.get("family") or "").strip()
            fam_base = re.sub(r"^artrl_(?:zero_fail|saturated)_", "", fam)
            if (fam and fam in val_families) or (fam_base and fam_base in val_families):
                excl_rl_family += 1
                continue
            if check_5gram:
                gs = _prompt_5grams(r.get("prompt") or "")
                if len(gs) >= 3:
                    ov = len(gs & val_5grams)
                    if ov >= 2 and (ov / len(gs)) >= 0.50:
                        excl_rl_5gram += 1
                        continue
            if _distinct_expect_count(r.get("cases") or []) < 2:
                excl_rl_const_out += 1
                continue
            kept.append(r)
        return kept

    p_v38_rl = _filter_rl_rows(p_v38_rl_raw, check_5gram=False)
    p_artrl = _filter_rl_rows(p_artrl_raw, check_5gram=True)
    p_tmpl = _filter_rl_rows(p_tmpl_raw, check_5gram=True)
    rng.shuffle(p_v38_rl)
    rng.shuffle(p_artrl)
    rng.shuffle(p_tmpl)
    p_new_first = [
        r
        for r in p_v38_rl
        if str(r.get("source") or "").startswith(_NEW_SRC_PREFIXES)
        or str(r.get("family") or "").startswith(_NEW_SRC_PREFIXES)
    ]
    p_v40_rest = [
        r
        for r in p_v38_rl
        if not (
            str(r.get("source") or "").startswith(_NEW_SRC_PREFIXES)
            or str(r.get("family") or "").startswith(_NEW_SRC_PREFIXES)
        )
    ]
    base_target = min(len(p_v40_rest), int(args.rl_pool_limit * 0.70))
    new_cap = min(
        len(p_new_first),
        max(int(args.rl_pool_limit * 0.30), args.rl_pool_limit - base_target),
    )
    v40_cap = min(len(p_v40_rest), max(0, args.rl_pool_limit - new_cap))
    seen_p: set[str] = set()
    rl_pool: list[dict[str, Any]] = []
    for src_rows, cap in (
        (p_new_first, new_cap),
        (p_v40_rest, v40_cap),
        (p_artrl, 200),
        (p_tmpl, 120),
    ):
        taken = 0
        for r in src_rows:
            k = hashlib.sha256(_norm_split_prompt(r["prompt"]).encode("utf-8")).hexdigest()
            if k in seen_p:
                continue
            seen_p.add(k)
            rl_pool.append(r)
            taken += 1
            if taken >= cap:
                break

    excl_sft_prompt = 0
    sft_all: list[dict[str, Any]] = []
    for r in sft_all_raw:
        if _norm_split_prompt(r.get("prompt") or "") in val_norm_prompts:
            excl_sft_prompt += 1
            continue
        sft_all.append(r)
    rng.shuffle(sft_all)
    sft_retain = sft_all[:4000]

    # Hard runtime split-hygiene assertions (zero val prompt or family leakage into RL)
    rl_prompt_ov = sum(1 for r in rl_pool if _norm_split_prompt(r["prompt"]) in val_norm_prompts)
    rl_fam_ov = sum(
        1
        for r in rl_pool
        if str(r.get("family") or "").strip() and str(r.get("family") or "").strip() in val_families
    )
    sft_prompt_ov = sum(
        1 for r in sft_retain if _norm_split_prompt(r["prompt"]) in val_norm_prompts
    )
    rl_in_sft_ov = sum(
        1 for r in rl_pool if _norm_split_prompt(r["prompt"]) in sft_train_norm_prompts
    )
    assert rl_prompt_ov == 0, f"Split hygiene violation: {rl_prompt_ov} RL prompts in val"
    assert rl_fam_ov == 0, f"Split hygiene violation: {rl_fam_ov} RL families in val"
    assert sft_prompt_ov == 0, f"Split hygiene violation: {sft_prompt_ov} SFT retain prompts in val"
    if args.exclude_sft_train:
        assert rl_in_sft_ov == 0, f"Unseen-RL violation: {rl_in_sft_ov} RL prompts in sft_train"

    def _manifest_sha(rows: list[dict[str, Any]]) -> str:
        h = hashlib.sha256()
        for r in rows:
            h.update(_norm_split_prompt(r.get("prompt") or "").encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()[:16]

    rl_pool_by_source: dict[str, int] = defaultdict(int)
    for _r in rl_pool:
        rl_pool_by_source[str(_r.get("source") or "unknown")[:16]] += 1
    split_hygiene: dict[str, Any] = {
        "max_prompt_len": MAX_PROMPT_LEN,
        "frozen_val_total": len(v38_val_raw) + len(pre_artrl_val),
        "frozen_val_norm_prompts": len(val_norm_prompts),
        "frozen_val_families": len(val_families),
        "excluded_rl_prompt_overlap": excl_rl_prompt,
        "excluded_rl_family_overlap": excl_rl_family,
        "excluded_rl_5gram_overlap": excl_rl_5gram,
        "excluded_rl_const_output": excl_rl_const_out,
        "excluded_rl_in_sft_train": excl_rl_in_sft,
        "excluded_sft_retain_prompt_overlap": excl_sft_prompt,
        "rl_pool_val_prompt_overlap": rl_prompt_ov,
        "rl_pool_val_family_overlap": rl_fam_ov,
        "rl_pool_in_sft_train_overlap": rl_in_sft_ov,
        "sft_retain_val_prompt_overlap": sft_prompt_ov,
        "rl_pool_new_count": sum(
            1
            for r in rl_pool
            if str(r.get("source") or "").startswith(_NEW_SRC_PREFIXES)
            or str(r.get("family") or "").startswith(_NEW_SRC_PREFIXES)
        ),
        "rl_pool_by_source": dict(sorted(rl_pool_by_source.items())),
        "rl_pool_manifest_sha256": _manifest_sha(rl_pool),
        "rl_val_manifest_sha256": _manifest_sha(rl_val),
    }
    print(
        f"[split-hygiene] excluded rl_prompt={excl_rl_prompt} rl_family={excl_rl_family} "
        f"rl_5gram={excl_rl_5gram} rl_const_out={excl_rl_const_out} rl_in_sft={excl_rl_in_sft} "
        f"sft_retain_prompt={excl_sft_prompt} | verified overlap=0/0/0 in_sft_train={rl_in_sft_ov} | "
        f"max_prompt_len={MAX_PROMPT_LEN} | "
        f"rl_pool_sha={split_hygiene['rl_pool_manifest_sha256']} rl_val_sha={split_hygiene['rl_val_manifest_sha256']}",
        flush=True,
    )
    print(
        f"Pools: rl_candidates={len(rl_pool)} (new={split_hygiene['rl_pool_new_count']}), "
        f"rl_val={len(rl_val)}, v38_val_full={len(v38_val_all)}, sft_retain={len(sft_retain)}",
        flush=True,
    )

    t_c0 = time.perf_counter()
    h_rl = _cache_hidden_states(
        model,
        tokenizer,
        [_format_prompt_for_active_ir(r) for r in rl_pool],
        args.layer_split,
        device,
    )
    h_rl_val = _cache_hidden_states(
        model,
        tokenizer,
        [_format_prompt_for_active_ir(r) for r in rl_val],
        args.layer_split,
        device,
    )
    h_sft = _cache_hidden_states(
        model,
        tokenizer,
        [_format_prompt_for_active_ir(r) for r in sft_retain],
        args.layer_split,
        device,
    )
    cache_s = round(time.perf_counter() - t_c0, 2)
    print(f"Cached RL/val/retain prompt states in {cache_s:.1f}s", flush=True)

    def _eval_rl_val() -> tuple[int, float]:
        head.eval()
        hits = 0
        if args.eval_batch_size > 1:
            dec_out = head.decode_greedy_batch(
                list(h_rl_val),
                [_row_sig_id(r) for r in rl_val],
                rl_val,
                pool,
                batch_size=args.eval_batch_size,
            )
            ev_res = pool.eval_cases_batch(
                [(m, list(r["cases"])) for (_ids, m), r in zip(dec_out, rl_val, strict=True)]
            )
            hits = sum(
                1
                for (_ids, m), er in zip(dec_out, ev_res, strict=True)
                if m is not None and er["all_passed"]
            )
        else:
            for vi, row in enumerate(rl_val):
                init_kvs, logits0, t_tot = head._prefill_kv(
                    h_rl_val[vi].unsqueeze(0), _row_sig_id(row)
                )
                _, mod, _, _ = head._decode_from_kv(init_kvs, logits0, t_tot, row, pool)
                if pool.eval_cases_detailed(mod, list(row["cases"]))["all_passed"]:
                    hits += 1
        return hits, round(hits / max(1, len(rl_val)), 4)

    _mlx_dir = str(Path(__file__).resolve().parent)
    if _mlx_dir not in sys.path:
        sys.path.insert(0, _mlx_dir)
    from tools.rl_diagnostics import (
        RLDiagnosticsTracker,
        build_rollout_schedule,
        should_retire_all_fail_group,
    )

    rl_diag = RLDiagnosticsTracker() if args.log_rl_diagnostics else None

    def _rollout_group(row_idx: int) -> list[dict[str, Any]]:
        row = rl_pool[row_idx]
        t_pf0 = time.perf_counter() if args.profile_steps else 0.0
        init_kvs, logits0, t_tot = head._prefill_kv(h_rl[row_idx].unsqueeze(0), _row_sig_id(row))
        if args.profile_steps:
            prof_acc["prefill_ms"].append((time.perf_counter() - t_pf0) * 1000.0)
        cases = list(row["cases"])
        gold_ids = [int(x) for x in (row.get("ids") or []) if 2 <= int(x) < TYPED_VOCAB_SIZE]
        gold_len = len(gold_ids) if gold_ids else None
        temps1, temps2, use_flex = build_rollout_schedule(
            args.group_size,
            args.temperature,
            pure_masked_control=args.pure_masked_control,
        )
        fstate = _FlexState()
        trajs: list[dict[str, Any]] = []
        wave1_trajs: list[dict[str, Any]] = []
        wave2_trajs: list[dict[str, Any]] = []

        t_w10 = time.perf_counter() if args.profile_steps else 0.0
        w1_prop_lps: list[list[float]] | None = [] if rl_diag is not None else None
        wave1 = head._decode_batch_from_kv(
            init_kvs,
            logits0,
            t_tot,
            row,
            pool,
            temps=temps1,
            rng_np=rng_np,
            flex_state=None,
            record_masks=True,
            out_prop_lps=w1_prop_lps,
        )
        if args.profile_steps:
            prof_acc["rollout_decode_ms"].append((time.perf_counter() - t_w10) * 1000.0)
        t_e10 = time.perf_counter() if args.profile_steps else 0.0
        wave1_res = pool.eval_cases_batch([(mod, cases) for _t, mod, _v, _l in wave1])
        if args.profile_steps:
            prof_acc["wasm_exec_ms"].append((time.perf_counter() - t_e10) * 1000.0)
        for wi, ((t_ids, _mod, vhist, blps), res) in enumerate(zip(wave1, wave1_res, strict=True)):
            rew = _compute_reward(res, t_ids, gold_len=gold_len) + (
                0.05 if ((gold_len or 0) > 48 and res["all_passed"] and not res["trapped"]) else 0.0
            )
            ok = bool(res["all_passed"] and not res["trapped"])
            ok, rew = _apply_require_call_gate(row, t_ids, ok, rew)
            pkind = "greedy" if temps1[wi] <= 0.0 else "temp"
            t_rec: dict[str, Any] = {
                "row_idx": row_idx,
                "tok_ids": t_ids,
                "valid_hist": vhist,
                "beh_lps": blps,
                "reward": rew,
                "all_passed": ok,
                "proposal_kind": pkind,
            }
            if w1_prop_lps is not None:
                t_rec["prop_lps"] = w1_prop_lps[wi]
            trajs.append(t_rec)
            wave1_trajs.append(t_rec)
            if not ok and use_flex:
                fstate.record(t_ids)

        if temps2:
            n_done = max(1, sum(1 for t in trajs if not t["all_passed"]))
            t_w20 = time.perf_counter() if args.profile_steps else 0.0
            w2_prop_lps: list[list[float]] | None = [] if rl_diag is not None else None
            wave2 = head._decode_batch_from_kv(
                init_kvs,
                logits0,
                t_tot,
                row,
                pool,
                temps=temps2,
                rng_np=rng_np,
                flex_state=(fstate if use_flex else None),
                n_done=n_done,
                flex_alpha=args.flex_alpha,
                record_masks=True,
                out_prop_lps=w2_prop_lps,
            )
            if args.profile_steps:
                prof_acc["rollout_decode_ms"].append((time.perf_counter() - t_w20) * 1000.0)
            t_e20 = time.perf_counter() if args.profile_steps else 0.0
            wave2_res = pool.eval_cases_batch([(mod, cases) for _t, mod, _v, _l in wave2])
            if args.profile_steps:
                prof_acc["wasm_exec_ms"].append((time.perf_counter() - t_e20) * 1000.0)
            for wi, ((t_ids, _mod, vhist, blps), res) in enumerate(
                zip(wave2, wave2_res, strict=True)
            ):
                rew = _compute_reward(res, t_ids, gold_len=gold_len) + (
                    0.05
                    if ((gold_len or 0) > 48 and res["all_passed"] and not res["trapped"])
                    else 0.0
                )
                ok = bool(res["all_passed"] and not res["trapped"])
                ok, rew = _apply_require_call_gate(row, t_ids, ok, rew)
                t_rec = {
                    "row_idx": row_idx,
                    "tok_ids": t_ids,
                    "valid_hist": vhist,
                    "beh_lps": blps,
                    "reward": rew,
                    "all_passed": ok,
                    "proposal_kind": "flex" if use_flex else "temp",
                }
                if w2_prop_lps is not None:
                    t_rec["prop_lps"] = w2_prop_lps[wi]
                trajs.append(t_rec)
                wave2_trajs.append(t_rec)
        if rl_diag is not None:
            rl_diag.record_group(
                family=str(row.get("family") or "other"),
                gold_len=gold_len,
                wave1_trajs=wave1_trajs,
                wave2_trajs=wave2_trajs,
            )
        return trajs

    prof_acc: dict[str, list[float]] = defaultdict(list)

    def _compute_ref_logits_for_batch(
        hp: torch.Tensor, vp: torch.Tensor, sids: torch.Tensor, winp: torch.Tensor
    ) -> torch.Tensor:
        if ref_state_gpu is not None:
            return head.forward_batch_with_ref_state(ref_state_gpu, hp, vp, sids, winp)
        cur_state = head.snapshot_trainable_cpu()
        head.restore_trainable_cpu(ref_state)
        head.eval()
        with torch.no_grad():
            rlog = head.forward_batch(hp, vp, sids, winp).detach()
        head.restore_trainable_cpu(cur_state)
        head.train()
        return rlog

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = max(5, int(args.steps * 0.05))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return 0.1 + 0.9 * (float(step) / float(warmup))
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    t_rl0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    try:
        base_hits, base_acc = _eval_rl_val()
        best_acc = base_acc
        best_hits = base_hits
        best_step = 0
        best_state = head.snapshot_trainable_cpu()
        print(f"[eval step=000] rl_val={base_hits}/{len(rl_val)} ({base_acc:.4f})", flush=True)
        history.append(
            {"step": 0, "rl_val_hits": base_hits, "rl_val_acc": base_acc, "is_best": True}
        )

        active_indices = list(range(len(rl_pool)))
        retired: set[int] = set()
        retired_sat = 0
        retired_zero = 0
        frontier_stats: dict[str, Any] = {
            "enabled": bool(args.frontier_filter),
            "mode": "online_goldilocks_retirement" if args.frontier_filter else "disabled",
            "total_pool": len(rl_pool),
        }
        ckpt_file = Path("/tmp") / Path(args.hf_ckpt_path).name
        last_uploaded_step = -1

        def _upload_ckpt(step_tag: int, hits_tag: int) -> None:
            nonlocal last_uploaded_step
            if not (token_u and args.hf_model_repo):
                return
            try:
                head.save_mlx_compatible_safetensors(ckpt_file, source_model=args.backbone)
                print(
                    f"Uploading best RLOO ckpt (step={step_tag}) -> "
                    f"{args.hf_model_repo}/{args.hf_ckpt_path}",
                    flush=True,
                )
                HfApi(token=token_u).upload_file(
                    path_or_fileobj=str(ckpt_file),
                    path_in_repo=args.hf_ckpt_path,
                    repo_id=args.hf_model_repo,
                    repo_type="model",
                    commit_message=(
                        f"feat(v40-rloo): {args.backbone} split={args.layer_split} "
                        f"best_step={step_tag} rl_val={hits_tag}/{len(rl_val)}"
                    ),
                )
                last_uploaded_step = step_tag
                print(f"  [ckpt-upload step={step_tag}] OK", flush=True)
            except Exception as exc:
                print(f"  [ckpt-upload step={step_tag}] WARN: {exc}", flush=True)

        # Online RLOO training loop
        rl_order: list[int] = []
        sft_cursor = 0
        for step in range(1, args.steps + 1):
            head.eval()
            all_trajs: list[dict[str, Any]] = []
            hard_gold_ris: list[int] = []
            collected = 0
            draws = 0
            max_draws = args.batch_size * 6
            while collected < args.batch_size and draws < max_draws:
                if not rl_order:
                    avail = [i for i in active_indices if i not in retired]
                    if len(avail) < args.batch_size:
                        retired.clear()
                        avail = list(active_indices)
                    rl_order = avail
                    rng.shuffle(rl_order)
                ri = rl_order.pop()
                if ri in retired:
                    continue
                draws += 1
                trs = _rollout_group(ri)
                rews = [t["reward"] for t in trs]
                advs = _rloo_advantages(rews)
                has_gold = bool(rl_pool[ri].get("ids"))
                use_hg = bool(args.hard_gold_weight > 0.0 and has_gold)
                has_var = any(
                    abs(a) > 1e-6 and bool(t["tok_ids"]) for t, a in zip(trs, advs, strict=True)
                )
                if args.frontier_filter:
                    if all(t["all_passed"] for t in trs):
                        retired.add(ri)
                        retired_sat += 1
                        continue
                    if max(rews) < 1.0 and should_retire_all_fail_group(
                        max(rews),
                        has_var,
                        use_hg,
                        rng.random(),
                        preserve_partial_var=args.preserve_partial_var_groups,
                    ):
                        retired.add(ri)
                        retired_zero += 1
                        continue
                if max(rews) < 1.0 and use_hg:
                    hard_gold_ris.append(ri)
                if has_var or (max(rews) < 1.0 and use_hg):
                    collected += 1
                    for t, a in zip(trs, advs, strict=True):
                        if abs(a) > 1e-6 and t["tok_ids"]:
                            t["adv"] = a
                            all_trajs.append(t)

            head.train()
            opt.zero_grad(set_to_none=True)
            did_grad = False
            step_kl_vals: list[float] = []
            step_pg_vals: list[float] = []

            # Policy gradient + analytical masked KL with global active-token normalization
            if all_trajs:
                mb_sz = 4
                total_active_toks = float(max(1, sum(len(t["tok_ids"]) for t in all_trajs)))
                step_pg_acc = 0.0
                step_kl_acc = 0.0
                for ci in range(0, len(all_trajs), mb_sz):
                    sub = all_trajs[ci : ci + mb_sz]
                    max_p = max(int(h_rl[t["row_idx"]].shape[0]) for t in sub)
                    max_w = max(len(t["tok_ids"]) for t in sub)
                    hp = torch.zeros((len(sub), max_p, head.d_model), dtype=torch.float16)
                    vp = torch.zeros((len(sub), max_p), dtype=torch.bool)
                    winp = torch.zeros((len(sub), max_w), dtype=torch.long)
                    acts = torch.zeros((len(sub), max_w), dtype=torch.long)
                    valid_m = torch.zeros((len(sub), max_w, TYPED_VOCAB_SIZE), dtype=torch.bool)
                    seq_m = torch.zeros((len(sub), max_w), dtype=torch.float32)
                    beh_t = torch.zeros((len(sub), max_w), dtype=torch.float32)
                    adv_t = torch.zeros((len(sub), 1), dtype=torch.float32)
                    sids = torch.tensor(
                        [_row_sig_id(rl_pool[t["row_idx"]]) for t in sub],
                        dtype=torch.long,
                        device=device,
                    )
                    for j, t in enumerate(sub):
                        hj = h_rl[t["row_idx"]]
                        L = int(hj.shape[0])
                        hp[j, max_p - L :, :] = hj
                        vp[j, max_p - L :] = True
                        ids_j = t["tok_ids"]
                        wl = len(ids_j)
                        winp[j, 0] = TYPED_BOS_ID
                        if wl > 1:
                            winp[j, 1:wl] = torch.tensor(ids_j[:-1], dtype=torch.long)
                        acts[j, :wl] = torch.tensor(ids_j, dtype=torch.long)
                        beh_t[j, :wl] = torch.tensor(t["beh_lps"], dtype=torch.float32)
                        seq_m[j, :wl] = 1.0
                        adv_t[j, 0] = float(t["adv"])
                        for st_i, vids in enumerate(t["valid_hist"]):
                            for vid in vids:
                                valid_m[j, st_i, vid] = True
                    # Avoid -inf softmax rows on padded positions
                    valid_m[~seq_m.bool(), 0] = True

                    winp_d = winp.to(device)
                    acts_d = acts.to(device)
                    vm_d = valid_m.to(device)
                    sm_d = seq_m.to(device)
                    beh_d = beh_t.to(device)
                    adv_d = adv_t.to(device)

                    t_ref0 = time.perf_counter() if args.profile_steps else 0.0
                    ref_log = _compute_ref_logits_for_batch(hp, vp, sids, winp_d)
                    if args.profile_steps:
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        prof_acc["ref_logits_ms"].append((time.perf_counter() - t_ref0) * 1000.0)
                    t_pol0 = time.perf_counter() if args.profile_steps else 0.0
                    cur_log = head.forward_batch(hp, vp, sids, winp_d)
                    tlp, kl = _masked_kl_and_logp(cur_log, ref_log, acts_d, vm_d)
                    ratio = (tlp - beh_d).clamp(-4.0, 4.0).exp()
                    if rl_diag is not None:
                        r_cpu = ratio.detach().cpu().numpy()
                        m_cpu = seq_m.numpy().astype(bool)
                        r_vals: list[float] = []
                        r_kinds: list[str] = []
                        for j, t in enumerate(sub):
                            kj = str(t.get("proposal_kind") or "unknown")
                            row_rs = r_cpu[j][m_cpu[j]]
                            r_vals.extend(float(x) for x in row_rs)
                            r_kinds.extend([kj] * int(row_rs.size))
                        rl_diag.record_update_ratios(r_vals, r_kinds)
                    obj1 = ratio * adv_d
                    obj2 = ratio.clamp(0.80, 1.28) * adv_d
                    pg_sum = -(torch.minimum(obj1, obj2) * sm_d).sum()
                    kl_sum = (kl * sm_d).sum()
                    loss = (pg_sum + args.kl_beta * kl_sum) / total_active_toks
                    loss.backward()
                    if args.profile_steps:
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        prof_acc["policy_fwd_bwd_ms"].append(
                            (time.perf_counter() - t_pol0) * 1000.0
                        )
                    did_grad = True
                    step_pg_acc += float(pg_sum.item()) / total_active_toks
                    step_kl_acc += float(kl_sum.item()) / total_active_toks
                step_pg_vals.append(step_pg_acc)
                step_kl_vals.append(step_kl_acc)

            # Hard-group gold SFT anchor (disabled when --hard-gold-weight 0.0 for pure RLOO)
            if hard_gold_ris and args.hard_gold_weight > 0.0:
                hg_sub = hard_gold_ris[:4]
                max_p = max(int(h_rl[ri].shape[0]) for ri in hg_sub)
                tlist = [
                    [
                        TYPED_BOS_ID,
                        *[int(x) for x in rl_pool[ri]["ids"] if 2 <= int(x) < TYPED_VOCAB_SIZE][
                            :MAX_SEQ_LEN
                        ],
                    ]
                    for ri in hg_sub
                ]
                max_w = max(len(t) for t in tlist)
                hp = torch.zeros((len(hg_sub), max_p, head.d_model), dtype=torch.float16)
                vp = torch.zeros((len(hg_sub), max_p), dtype=torch.bool)
                winp = torch.zeros((len(hg_sub), max_w - 1), dtype=torch.long)
                wtgt = torch.full((len(hg_sub), max_w - 1), -100, dtype=torch.long)
                sids = torch.tensor(
                    [_row_sig_id(rl_pool[ri]) for ri in hg_sub],
                    dtype=torch.long,
                    device=device,
                )
                for j, ri in enumerate(hg_sub):
                    hj = h_rl[ri]
                    L = int(hj.shape[0])
                    hp[j, max_p - L :, :] = hj
                    vp[j, max_p - L :] = True
                    tk = tlist[j]
                    wl = len(tk) - 1
                    winp[j, :wl] = torch.tensor(tk[:-1], dtype=torch.long)
                    wtgt[j, :wl] = torch.tensor(tk[1:], dtype=torch.long)
                lg = head.forward_batch(hp, vp, sids, winp.to(device))
                hloss = float(args.hard_gold_weight) * F.cross_entropy(
                    lg.reshape(-1, TYPED_VOCAB_SIZE),
                    wtgt.to(device).reshape(-1),
                    ignore_index=-100,
                    label_smoothing=float(args.retain_label_smoothing),
                )
                hloss.backward()
                did_grad = True

            # Continuous SFT retention batch when RL or hard-gold step runs
            if args.retain_sft_weight > 0.0 and sft_retain and (all_trajs or hard_gold_ris):
                ret_sub = [(sft_cursor + k) % len(sft_retain) for k in range(4)]
                sft_cursor = (sft_cursor + 4) % len(sft_retain)
                max_p = max(int(h_sft[ri].shape[0]) for ri in ret_sub)
                tlist = [
                    [
                        TYPED_BOS_ID,
                        *[int(x) for x in sft_retain[ri]["ids"] if 2 <= int(x) < TYPED_VOCAB_SIZE][
                            :MAX_SEQ_LEN
                        ],
                    ]
                    for ri in ret_sub
                ]
                max_w = max(len(t) for t in tlist)
                hp = torch.zeros((len(ret_sub), max_p, head.d_model), dtype=torch.float16)
                vp = torch.zeros((len(ret_sub), max_p), dtype=torch.bool)
                winp = torch.zeros((len(ret_sub), max_w - 1), dtype=torch.long)
                wtgt = torch.full((len(ret_sub), max_w - 1), -100, dtype=torch.long)
                sids = torch.tensor(
                    [_row_sig_id(sft_retain[ri]) for ri in ret_sub],
                    dtype=torch.long,
                    device=device,
                )
                for j, ri in enumerate(ret_sub):
                    hj = h_sft[ri]
                    L = int(hj.shape[0])
                    hp[j, max_p - L :, :] = hj
                    vp[j, max_p - L :] = True
                    tk = tlist[j]
                    wl = len(tk) - 1
                    winp[j, :wl] = torch.tensor(tk[:-1], dtype=torch.long)
                    wtgt[j, :wl] = torch.tensor(tk[1:], dtype=torch.long)
                t_ret0 = time.perf_counter() if args.profile_steps else 0.0
                lg = head.forward_batch(hp, vp, sids, winp.to(device))
                rloss = args.retain_sft_weight * F.cross_entropy(
                    lg.reshape(-1, TYPED_VOCAB_SIZE),
                    wtgt.to(device).reshape(-1),
                    ignore_index=-100,
                    label_smoothing=float(args.retain_label_smoothing),
                )
                rloss.backward()
                if args.profile_steps:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    prof_acc["retain_sft_ms"].append((time.perf_counter() - t_ret0) * 1000.0)
                did_grad = True

            if did_grad:
                t_op0 = time.perf_counter() if args.profile_steps else 0.0
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                sched.step()
                if args.profile_steps:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    prof_acc["opt_step_ms"].append((time.perf_counter() - t_op0) * 1000.0)
            opt.zero_grad(set_to_none=True)

            if step % 10 == 0:
                print(
                    f"  [step {step:03d}/{args.steps}] active_trajs={len(all_trajs)} "
                    f"retired={len(retired)} (sat={retired_sat}, zero={retired_zero}) "
                    f"pg={np.mean(step_pg_vals) if step_pg_vals else 0.0:.4f} "
                    f"kl={np.mean(step_kl_vals) if step_kl_vals else 0.0:.4f} "
                    f"elapsed={time.perf_counter() - t_rl0:.1f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                t_ev_step0 = time.perf_counter() if args.profile_steps else 0.0
                hits, acc = _eval_rl_val()
                if args.profile_steps:
                    prof_acc["val_eval_ms"].append((time.perf_counter() - t_ev_step0) * 1000.0)
                is_best = acc > best_acc
                if is_best:
                    best_acc = acc
                    best_hits = hits
                    best_step = step
                    best_state = head.snapshot_trainable_cpu()
                print(
                    f"[eval step={step:03d}] rl_val={hits}/{len(rl_val)} ({acc:.4f}) "
                    f"best={best_hits}/{len(rl_val)}@{best_step} ({'NEW BEST' if is_best else 'keep'})",
                    flush=True,
                )
                history.append(
                    {"step": step, "rl_val_hits": hits, "rl_val_acc": acc, "is_best": is_best}
                )
                if is_best:
                    _upload_ckpt(best_step, best_hits)
                step_kl_avg = float(np.mean(step_kl_vals)) if step_kl_vals else 0.0
                if step_kl_avg > 0.35 and acc < base_acc - 0.02:
                    print(
                        f"[early-stop] KL drift ({step_kl_avg:.4f} > 0.35) + "
                        f"rl_val regression ({acc:.4f} < {base_acc - 0.02:.4f})",
                        flush=True,
                    )
                    break

        # Free RL prompt caches, restore BEST checkpoint, finalize frontier stats
        h_rl.clear()
        h_rl_val.clear()
        h_sft.clear()
        torch.cuda.empty_cache()
        head.restore_trainable_cpu(best_state)
        rl_seconds = round(time.perf_counter() - t_rl0, 2)
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        frontier_stats["retired_total"] = len(retired)
        frontier_stats["retired_saturated"] = retired_sat
        frontier_stats["retired_zero_no_gold"] = retired_zero

        def _profile_summary() -> dict[str, Any]:
            return {f"{k}_p50": _pct(v, 50) for k, v in sorted(prof_acc.items()) if v} | {
                f"{k}_p95": _pct(v, 95) for k, v in sorted(prof_acc.items()) if v
            }

        eff_eval_mode = str(args.eval_mode)
        if best_step == 0 and not args.soup_ckpt:
            result = {
                "protocol_version": "research_v1",
                "milestone": "flagship_v39_ir160_rloo",
                "backbone": args.backbone,
                "layer_split": args.layer_split,
                "vocab_size": TYPED_VOCAB_SIZE,
                "init_ckpt": args.init_ckpt,
                "soup_ckpt": args.soup_ckpt,
                "soup_alpha": float(args.soup_alpha) if args.soup_ckpt else None,
                "ref_ckpt": args.ref_ckpt or args.init_ckpt,
                "ref_adapter_device": args.ref_adapter_device,
                "eval_mode": eff_eval_mode,
                "retain_label_smoothing": float(args.retain_label_smoothing),
                "checkpoint_repo": args.hf_model_repo,
                "checkpoint_path": args.init_ckpt,
                "best_step": 0,
                "skipped_full_eval_reason": "best_step_0_matches_init_ckpt",
                "rl_val_total": len(rl_val),
                "rl_val_baseline": base_hits,
                "rl_val_best": best_hits,
                "rl_val_best_acc": best_acc,
                "split_hygiene": split_hygiene,
                "frontier_filter": frontier_stats,
                "history": history,
                "cache_seconds": cache_s,
                "rl_seconds": rl_seconds,
                "eval_seconds": 0.0,
                "wall_seconds": round(time.perf_counter() - t_all0, 2),
                "peak_vram_gb": peak_vram_gb,
            }
            if args.profile_steps:
                result["profile"] = _profile_summary()
            if rl_diag is not None:
                result["rl_diagnostics"] = rl_diag.summary()
            out_path = Path("/tmp") / Path(args.hf_results_path).name
            out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(
                f"[DONE RLOO {args.backbone} best_step=0] "
                f"rl_val={base_hits}->{best_hits}/{len(rl_val)} (skipped redundant 4-suite eval) "
                f"vram={peak_vram_gb}GB",
                flush=True,
            )
            if token_u and args.hf_results_repo:
                HfApi(token=token_u).upload_file(
                    path_or_fileobj=str(out_path),
                    path_in_repo=args.hf_results_path,
                    repo_id=args.hf_results_repo,
                    repo_type="dataset",
                    commit_message=(
                        f"feat(v40-rloo): {args.backbone} split={args.layer_split} "
                        f"best_step=0 (no rl_val gain over init)"
                    ),
                )
                print(
                    f"  [results-upload] -> {args.hf_results_repo}/{args.hf_results_path}",
                    flush=True,
                )
            return

        if last_uploaded_step != best_step:
            head.save_mlx_compatible_safetensors(ckpt_file, source_model=args.backbone)
            _upload_ckpt(best_step, best_hits)

        if eff_eval_mode == "skip":
            result = {
                "protocol_version": "research_v1",
                "milestone": "flagship_v39_ir160_rloo",
                "backbone": args.backbone,
                "layer_split": args.layer_split,
                "vocab_size": TYPED_VOCAB_SIZE,
                "init_ckpt": args.init_ckpt,
                "soup_ckpt": args.soup_ckpt,
                "soup_alpha": float(args.soup_alpha) if args.soup_ckpt else None,
                "ref_ckpt": args.ref_ckpt or args.init_ckpt,
                "ref_adapter_device": args.ref_adapter_device,
                "eval_mode": eff_eval_mode,
                "retain_label_smoothing": float(args.retain_label_smoothing),
                "checkpoint_repo": args.hf_model_repo,
                "checkpoint_path": args.hf_ckpt_path,
                "best_step": best_step,
                "skipped_full_eval_reason": "eval_mode_skip",
                "rl_val_total": len(rl_val),
                "rl_val_baseline": base_hits,
                "rl_val_best": best_hits,
                "rl_val_best_acc": best_acc,
                "split_hygiene": split_hygiene,
                "frontier_filter": frontier_stats,
                "history": history,
                "cache_seconds": cache_s,
                "rl_seconds": rl_seconds,
                "eval_seconds": 0.0,
                "wall_seconds": round(time.perf_counter() - t_all0, 2),
                "peak_vram_gb": peak_vram_gb,
                "v38_val_greedy": {
                    "skipped": True,
                    "total": None,
                    "valid": None,
                    "solved": None,
                    "acc": None,
                    "by_family": {},
                },
                "eval_296": {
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
                "latency_ms_cuda": {
                    "prefill_skipped": True,
                    "decode_skipped": True,
                    "prefill_p50": None,
                    "prefill_p95": None,
                    "wasm_decode_p50": None,
                    "wasm_decode_p95": None,
                    "total_p50": None,
                    "total_p95": None,
                },
                "m2_sealed_600_cohort_1_prompt_only": {
                    "skipped": True,
                    "strict_hidden_exact": None,
                    "raw_wasm_exact": None,
                    "compute_total": None,
                },
                "m2_sealed_600_cohort_2_prompt_only": {
                    "skipped": True,
                    "strict_hidden_exact": None,
                    "raw_wasm_exact": None,
                    "compute_total": None,
                },
            }
            if args.profile_steps:
                result["profile"] = _profile_summary()
            if rl_diag is not None:
                result["rl_diagnostics"] = rl_diag.summary()
            out_path = Path("/tmp") / Path(args.hf_results_path).name
            out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(
                f"[DONE RLOO {args.backbone} best_step={best_step}] "
                f"rl_val={base_hits}->{best_hits}/{len(rl_val)} (--eval-mode skip) "
                f"vram={peak_vram_gb}GB",
                flush=True,
            )
            if token_u and args.hf_results_repo:
                HfApi(token=token_u).upload_file(
                    path_or_fileobj=str(out_path),
                    path_in_repo=args.hf_results_path,
                    repo_id=args.hf_results_repo,
                    repo_type="dataset",
                    commit_message=(
                        f"feat(v40-rloo): {args.backbone} split={args.layer_split} "
                        f"best_step={best_step} (eval-mode skip)"
                    ),
                )
            return

        # Full or Dev evaluation on BEST checkpoint
        run_heavy_eval = eff_eval_mode == "full"
        head.eval()
        t_ev0 = time.perf_counter()
        if eff_eval_mode == "dev":
            dev_cap = args.dev_val_limit if args.dev_val_limit > 0 else 260
            if len(v38_val_all) > dev_cap:
                dev_rng = random.Random(args.seed + 991)
                idxs = list(range(len(v38_val_all)))
                dev_rng.shuffle(idxs)
                v38_eval_rows = [v38_val_all[i] for i in sorted(idxs[:dev_cap])]
            else:
                v38_eval_rows = list(v38_val_all)
        else:
            v38_eval_rows = list(v38_val_all)
        h_v38 = _cache_hidden_states(
            model,
            tokenizer,
            [_format_prompt_for_active_ir(r) for r in v38_eval_rows],
            args.layer_split,
            device,
        )
        v38_solved = 0
        v38_valid = 0
        v38_by_fam: dict[str, dict[str, int]] = defaultdict(
            lambda: {"solved": 0, "valid": 0, "total": 0}
        )
        v38_val_outcomes: dict[str, int] = {}
        if args.eval_batch_size > 1:
            v38_dec = head.decode_greedy_batch(
                list(h_v38),
                [_row_sig_id(r) for r in v38_eval_rows],
                v38_eval_rows,
                pool,
                batch_size=args.eval_batch_size,
            )
            v38_mods = [m for _ids, m in v38_dec]
            v38_evals = pool.eval_cases_batch(
                [(m, list(r["cases"])) for m, r in zip(v38_mods, v38_eval_rows, strict=True)]
            )
            for row, mod, ev_r in zip(v38_eval_rows, v38_mods, v38_evals, strict=True):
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
            for vi, row in enumerate(v38_eval_rows):
                init_kvs, logits0, t_tot = head._prefill_kv(
                    h_v38[vi].unsqueeze(0), _row_sig_id(row)
                )
                _, mod, _, _ = head._decode_from_kv(init_kvs, logits0, t_tot, row, pool)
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
        print(f"  [v38_val] {v38_solved}/{len(v38_eval_rows)} valid={v38_valid}", flush=True)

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
        prefill_ms_all: list[float] | None = (
            _measure_prefill_ms(model, tokenizer, ev_prompts, args.layer_split, device)
            if run_heavy_eval
            else None
        )

        greedy_296 = 0
        flex_296_cnt = 0
        valid_296 = 0
        by_suite: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"greedy": 0, "flex": (0 if run_heavy_eval else None), "total": 0}
        )
        by_family: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"greedy": 0, "flex": (0 if run_heavy_eval else None), "total": 0}
        )
        by_len: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"greedy": 0, "flex": (0 if run_heavy_eval else None), "total": 0}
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
            ev_mods = [m for _ids, m in ev_dec]
            ev_evals = pool.eval_cases_batch(
                [(m, list(t.get("cases") or [])) for m, t in zip(ev_mods, eval_296, strict=True)]
            )
            for ei, (task, g_mod, ev_r) in enumerate(zip(eval_296, ev_mods, ev_evals, strict=True)):
                g_ok = bool(g_mod is not None and ev_r["all_passed"])
                valid_296 += int(g_mod is not None)
                greedy_296 += int(g_ok)
                if args.save_task_outcomes:
                    tid_e = str(task.get("id") or task.get("task_id") or f"{task['suite']}_{ei}")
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

                if run_heavy_eval:
                    g_mod, cands, d_ms = head.decode_greedy_and_flex(
                        h_ev[ei].unsqueeze(0),
                        _row_sig_id(task),
                        task,
                        pool,
                        flex_k=args.flex_k,
                        pass_fn=_pass_fn,
                    )
                    g_ok = _pass_fn(g_mod)
                    f_ok: bool | None = g_ok or any(_pass_fn(cm) for cm in cands[1:])
                else:
                    t_d0 = time.perf_counter()
                    init_kvs, logits0, t_tot = head._prefill_kv(
                        h_ev[ei].unsqueeze(0), _row_sig_id(task)
                    )
                    _, g_mod, _, _ = head._decode_from_kv(init_kvs, logits0, t_tot, task, pool)
                    d_ms = (time.perf_counter() - t_d0) * 1000.0
                    g_ok = _pass_fn(g_mod)
                    f_ok = None
                assert decode_ms_all is not None
                decode_ms_all.append(d_ms)
                valid_296 += int(g_mod is not None)
                greedy_296 += int(g_ok)
                if args.save_task_outcomes:
                    tid_e = str(task.get("id") or task.get("task_id") or f"{task['suite']}_{ei}")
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
                        f"    [eval_296] {ei + 1}/{len(eval_296)} greedy={greedy_296} flex={flex_str} "
                        f"elapsed={time.perf_counter() - t_ev0:.1f}s",
                        flush=True,
                    )
        del h_ev

        iface_tens_opt = None
        if run_heavy_eval and args.interface_extractor_ckpt:
            _ip = Path(
                hf_hub_download(
                    repo_id=args.hf_model_repo,
                    filename=args.interface_extractor_ckpt,
                    token=token_u,
                )
            )
            iface_tens_opt, _ = _load_iface_extractor_np(_ip)
            print(f"Loaded neural interface extractor {args.interface_extractor_ckpt}", flush=True)
        rw_res: dict[str, Any] | None = None
        rw_outcomes: dict[str, int] = {}
        if args.realworld_suite is not None and args.realworld_suite.is_file():
            rw_suite = json.loads(args.realworld_suite.read_text(encoding="utf-8"))
            rw_tasks = list(rw_suite["tasks"])
            rw_raw_name = str(
                rw_suite.get("suite") or rw_suite.get("name") or rw_suite.get("suite_name") or ""
            ).strip()
            if not rw_raw_name:
                rw_stem = args.realworld_suite.stem
                rw_raw_name = (
                    args.realworld_suite.parent.name
                    if rw_stem == "suite" and args.realworld_suite.parent.name
                    else rw_stem
                )
            rw_suite_key = (
                re.sub(r"[^a-z0-9]+", "_", rw_raw_name.lower()).strip("_") or "real_world_bench"
            )
            if rw_suite_key.startswith("realworldbench"):
                rw_suite_key = "real_world_bench" + rw_suite_key[len("realworldbench") :]
            rw_prov: dict[str, Any] = {
                "suite_name": rw_raw_name,
                "schema_version": str(rw_suite.get("schema_version") or "unknown"),
                "content_sha256": hashlib.sha256(args.realworld_suite.read_bytes()).hexdigest(),
                "source_path": str(args.realworld_suite),
                "task_count": len(rw_tasks),
                "task_ids": [
                    str(t.get("id") or t.get("task_id") or f"rw_{i}")
                    for i, t in enumerate(rw_tasks)
                ],
            }
            h_rw = _cache_hidden_states(
                model,
                tokenizer,
                [_format_prompt_for_active_ir(t) for t in rw_tasks],
                args.layer_split,
                device,
            )
            rw_solved = 0
            rw_valid = 0
            rw_by_cat: dict[str, dict[str, int]] = defaultdict(
                lambda: {"solved": 0, "valid": 0, "total": 0}
            )
            if args.eval_batch_size > 1:
                rw_dec = head.decode_greedy_batch(
                    list(h_rw),
                    [_row_sig_id(t) for t in rw_tasks],
                    rw_tasks,
                    pool,
                    batch_size=args.eval_batch_size,
                )
                rw_mods: list[dict[str, Any] | None] = [m for _ids, m in rw_dec]
            else:
                rw_mods = []
                for ri, t in enumerate(rw_tasks):
                    init_kvs, logits0, t_tot = head._prefill_kv(
                        h_rw[ri].unsqueeze(0), _row_sig_id(t)
                    )
                    _, mod, _, _ = head._decode_from_kv(init_kvs, logits0, t_tot, t, pool)
                    rw_mods.append(mod)
            rw_cases_all: list[list[dict[str, Any]]] = []
            for t in rw_tasks:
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
                                "value": float(a)
                                if (pt[i] if i < len(pt) else "i32") == "f32"
                                else int(a),
                            }
                            for i, a in enumerate(c["args"])
                        ],
                        "expect": c["expect"]
                        if isinstance(c["expect"], dict)
                        else {
                            "type": rt,
                            "value": float(c["expect"]) if rt == "f32" else int(c["expect"]),
                        },
                    }
                    if c.get("memory_hex") is not None:
                        tc["memory_hex"] = c["memory_hex"]
                    if c.get("expect_memory_hex") is not None:
                        tc["expect_memory_hex"] = c["expect_memory_hex"]
                    if c.get("read_memory_len") is not None:
                        tc["read_memory_len"] = int(c["read_memory_len"])
                    typed_cases.append(tc)
                rw_cases_all.append(typed_cases)
            if args.eval_batch_size > 1:
                rw_evals = pool.eval_cases_batch(list(zip(rw_mods, rw_cases_all, strict=True)))
            else:
                rw_evals = [
                    pool.eval_cases_detailed(mod, tc) if mod is not None else {"all_passed": False}
                    for mod, tc in zip(rw_mods, rw_cases_all, strict=True)
                ]
            for ri, (t, mod, er) in enumerate(zip(rw_tasks, rw_mods, rw_evals, strict=True)):
                ok = bool(mod is not None and er["all_passed"])
                rw_valid += int(mod is not None)
                rw_solved += int(ok)
                cm = rw_by_cat[str(t.get("category") or "other")]
                cm["total"] += 1
                cm["valid"] += int(mod is not None)
                cm["solved"] += int(ok)
                if args.save_task_outcomes:
                    tid = str(t.get("id") or t.get("task_id") or f"rw_{ri}")
                    rw_outcomes[tid] = int(ok)
            del h_rw
            rw_res = {
                "tasks": len(rw_tasks),
                "valid": rw_valid,
                "solved": rw_solved,
                "solve_rate": round(rw_solved / max(1, len(rw_tasks)), 4),
                "by_category": dict(sorted(rw_by_cat.items())),
                "provenance": rw_prov,
            }
            cat_summary = {k: f"{v['solved']}/{v['total']}" for k, v in sorted(rw_by_cat.items())}
            print(
                f"  [realworld_40] {rw_solved}/{len(rw_tasks)} valid={rw_valid} "
                f"({100.0 * rw_solved / max(1, len(rw_tasks)):.1f}%) cats={cat_summary}",
                flush=True,
            )
        if run_heavy_eval:
            m2_c1 = _eval_m2_cohort(
                "m2_c1",
                args.data_dir / "research_v1" / "sealed_600_cohort_1",
                model,
                tokenizer,
                head,
                pool,
                args.layer_split,
                device,
                iface_tens=iface_tens_opt,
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
                iface_tens=iface_tens_opt,
            )
        else:
            m2_c1 = {
                "skipped": True,
                "strict_hidden_exact": None,
                "raw_wasm_exact": None,
                "compute_total": None,
            }
            m2_c2 = dict(m2_c1)
        eval_s = round(time.perf_counter() - t_ev0, 2)
        if decode_ms_all is None:
            lat_obj: dict[str, Any] = {
                "prefill_skipped": True,
                "decode_skipped": True,
                "prefill_p50": None,
                "prefill_p95": None,
                "wasm_decode_p50": None,
                "wasm_decode_p95": None,
                "total_p50": None,
                "total_p95": None,
            }
        elif prefill_ms_all is not None:
            decode_w = decode_ms_all[5:]
            prefill_w = prefill_ms_all[5:]
            total_w = [p + d for p, d in zip(prefill_w, decode_w, strict=True)]
            lat_obj = {
                "prefill_skipped": False,
                "decode_skipped": False,
                "prefill_p50": _pct(prefill_w, 50),
                "prefill_p95": _pct(prefill_w, 95),
                "wasm_decode_p50": _pct(decode_w, 50),
                "wasm_decode_p95": _pct(decode_w, 95),
                "total_p50": _pct(total_w, 50),
                "total_p95": _pct(total_w, 95),
            }
        else:
            decode_w = decode_ms_all[5:]
            lat_obj = {
                "prefill_skipped": True,
                "decode_skipped": False,
                "prefill_p50": None,
                "prefill_p95": None,
                "wasm_decode_p50": _pct(decode_w, 50),
                "wasm_decode_p95": _pct(decode_w, 95),
                "total_p50": None,
                "total_p95": None,
            }
        core_g = sum(int(v["greedy"]) for k, v in by_suite.items() if k != "external_transfer_40")
        ext_g = int(by_suite["external_transfer_40"]["greedy"])
        core_f: int | None = (
            sum(int(v["flex"]) for k, v in by_suite.items() if k != "external_transfer_40")
            if run_heavy_eval
            else None
        )
        ext_f: int | None = (
            int(by_suite["external_transfer_40"]["flex"]) if run_heavy_eval else None
        )
        flex_296_out: int | None = flex_296_cnt if run_heavy_eval else None

        result = {
            "protocol_version": "research_v1",
            "milestone": "flagship_v39_ir160_rloo",
            "backbone": args.backbone,
            "layer_split": args.layer_split,
            "vocab_size": TYPED_VOCAB_SIZE,
            "init_ckpt": args.init_ckpt,
            "soup_ckpt": args.soup_ckpt,
            "soup_alpha": float(args.soup_alpha) if args.soup_ckpt else None,
            "ref_ckpt": args.ref_ckpt or args.init_ckpt,
            "ref_adapter_device": args.ref_adapter_device,
            "eval_mode": eff_eval_mode,
            "eval_batch_size": int(args.eval_batch_size),
            "rl_pool_file": str(rl_pool_path),
            "val_file": str(val_path),
            "sft_train_file": str(sft_train_path),
            "retain_label_smoothing": float(args.retain_label_smoothing),
            "checkpoint_repo": args.hf_model_repo,
            "checkpoint_path": args.hf_ckpt_path,
            "best_step": best_step,
            "rl_val_total": len(rl_val),
            "rl_val_baseline": base_hits,
            "rl_val_best": best_hits,
            "rl_val_best_acc": best_acc,
            "split_hygiene": split_hygiene,
            "frontier_filter": frontier_stats,
            "history": history,
            "cache_seconds": cache_s,
            "rl_seconds": rl_seconds,
            "eval_seconds": eval_s,
            "wall_seconds": round(time.perf_counter() - t_all0, 2),
            "peak_vram_gb": peak_vram_gb,
            "v38_val_greedy": {
                "skipped": False,
                "subset": eff_eval_mode == "dev" and len(v38_eval_rows) < len(v38_val_all),
                "total": len(v38_eval_rows),
                "valid": v38_valid,
                "solved": v38_solved,
                "acc": round(v38_solved / max(1, len(v38_eval_rows)), 5),
                "by_family": dict(sorted(v38_by_fam.items())),
            },
            "eval_296": {
                "skipped": False,
                "flex_skipped": not run_heavy_eval,
                "valid": valid_296,
                "greedy_solved": greedy_296,
                "greedy_acc": round(greedy_296 / len(eval_296), 5),
                "flex_bo8_solved": flex_296_out,
                "flex_bo8_acc": (
                    round(flex_296_out / len(eval_296), 5) if flex_296_out is not None else None
                ),
                "core_256_greedy": core_g,
                "core_256_flex_bo8": core_f,
                "ext_40_greedy": ext_g,
                "ext_40_flex_bo8": ext_f,
                "by_suite": dict(by_suite),
                "by_ref_len": dict(by_len),
                "iter_loops_classic": dict(by_family.get("iter_loops_classic", {})),
                "multi_loop_long": dict(by_family.get("multi_loop_long", {})),
            },
            "latency_ms_cuda": lat_obj,
            "m2_sealed_600_cohort_1_prompt_only": m2_c1,
            "m2_sealed_600_cohort_2_prompt_only": m2_c2,
        }
        if args.profile_steps:
            result["profile"] = _profile_summary()
        if rl_diag is not None:
            result["rl_diagnostics"] = rl_diag.summary()
        if rw_res is not None:
            result["real_world_bench"] = rw_res
            result[rw_suite_key] = rw_res
            result["real_world_bench_v1"] = rw_res
            if rw_suite_key != "real_world_bench_v1":
                result["real_world_bench_v1_legacy_alias_for"] = rw_suite_key
        if args.save_task_outcomes:
            result["task_outcomes"] = {
                "v38_val": v38_val_outcomes,
                "eval_296_greedy": eval_296_outcomes,
                "realworld_40": rw_outcomes,
            }
        out_path = Path("/tmp") / Path(args.hf_results_path).name
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        flex_disp = str(flex_296_out) if flex_296_out is not None else "skipped"
        c1_disp = (
            "skipped"
            if m2_c1.get("skipped")
            else f"{m2_c1['strict_hidden_exact']}s/{m2_c1['raw_wasm_exact']}e/500"
        )
        c2_disp = (
            "skipped"
            if m2_c2.get("skipped")
            else f"{m2_c2['strict_hidden_exact']}s/{m2_c2['raw_wasm_exact']}e/500"
        )
        p50_disp = f"{lat_obj['total_p50']}ms" if lat_obj["total_p50"] is not None else "skipped"
        print(
            f"[DONE RLOO {args.backbone} best_step={best_step}] "
            f"rl_val={base_hits}->{best_hits}/{len(rl_val)} | "
            f"v38_val={v38_solved}/{len(v38_eval_rows)} | "
            f"eval_296={greedy_296}/{flex_disp} (core={core_g}/{core_f if core_f is not None else 'skipped'}, "
            f"ext={ext_g}/{ext_f if ext_f is not None else 'skipped'}) | "
            f"m2_c1={c1_disp} | m2_c2={c2_disp} | "
            f"p50={p50_disp} vram={peak_vram_gb}GB",
            flush=True,
        )
        if token_u and args.hf_results_repo:
            HfApi(token=token_u).upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=args.hf_results_path,
                repo_id=args.hf_results_repo,
                repo_type="dataset",
                commit_message=(
                    f"feat(v40-rloo): {args.backbone} split={args.layer_split} "
                    f"({greedy_296}/{flex_disp} /296, best_step={best_step})"
                ),
            )
            print(
                f"  [results-upload] -> {args.hf_results_repo}/{args.hf_results_path}", flush=True
            )
    finally:
        pool.close()


if __name__ == "__main__":
    main()
