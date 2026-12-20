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
"""Methodical Layer-Depth & Multi-Layer Tap Fusion Ablation (`Qwen/Qwen3-8B`, `bf16`).

Tests whether adapting/tapping only the top 8 layers (`layer_split=28/36`) leaves accuracy
on the table under strictly matched data, hyperparameters, LoRA rank, and optimizer steps.

Supported arms (`--arms`):
  - `split30_6l`          : layer_split=30 (6 active upper layers 30..35, 16.7%)
  - `split28_8l`          : layer_split=28 (8 active upper layers 28..35, 22.2%, baseline)
  - `split28_8l_multitap` : layer_split=28 + RMSNorm-gated residual fusion of [H_12, H_20, H_28]
  - `split24_12l`         : layer_split=24 (12 active upper layers 24..35, 33.3%)
  - `split18_18l`         : layer_split=18 (18 active upper layers 18..35, 50.0%, ckpt)
  - `split0_36l_full`     : layer_split=0  (all 36 layers 0..35 adapted, 100.0%, ckpt)

All arms share:
  - Identical deduplicated `v17/v17_sft_train.jsonl` (23,181 unique tasks, shuffle seed 11)
  - `epochs=4`, effective `batch_size=32`, `rank=32`, `alpha=64`, all 7 proj targets
  - `lr=2.5e-4`, cosine schedule with 5% warmup, `think=8`, `sig_header_v1`, `seed=11`
  - Exact evaluation: `ExecutableBench-296` Greedy + `FLEx-Bo8`, CUDA prefill/decode latency
    breakdown (5 warmups excluded), and leak-free `M2` `sealed_600_cohort_1` (`prompt_only`).
  - Per-arm incremental upload to `research_v1/layer_depth_qwen3_8b_{arm}.json`.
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
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
)
TYPED_VOCAB_SIZE = len(TYPED_VOCAB_NAMES)
TYPED_NAME_TO_ID = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES)}
MAX_SEQ_LEN = 128
MAX_PROMPT_LEN = 96
ALL_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class ArmSpec:
    name: str
    layer_split: int
    tap_layers: tuple[int, ...]
    batch_size: int
    grad_accum: int
    use_ckpt: bool


ARM_SPECS: dict[str, ArmSpec] = {
    "split30_6l": ArmSpec("split30_6l", 30, (), 32, 1, False),
    "split28_8l": ArmSpec("split28_8l", 28, (), 32, 1, False),
    "split28_8l_multitap": ArmSpec("split28_8l_multitap", 28, (12, 20, 28), 32, 1, False),
    "split24_12l": ArmSpec("split24_12l", 24, (), 32, 1, True),
    "split18_18l": ArmSpec("split18_18l", 18, (), 16, 2, False),
    "split0_36l_full": ArmSpec("split0_36l_full", 0, (), 16, 2, False),
}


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


# Exact syntactic prompt_only interface inference matching single_stack_runner.py v2
def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


_ITERATIVE_HINT_RE = re.compile(
    r"\b("
    r"loop|iterate|iterations?|iterative|factorial|fibonacci|gcd|greatest common divisor|lcm|"
    r"popcount|set bits|1-bits|bit count|collatz|divisor|divisors|prime|triangular|series|"
    r"double sum|nested|product of|sum of integers|sum 1|from\s+\d+\s+to|power|exponent|"
    r"sqrt|square root|digits|steps|reach 1|recurrence"
    r")\b|\.\.\.|<=.*\bi\b|\bi\s*<=|\bfor\s+\w+\s+in\b|\^[23]\b|\*\*\s*\d",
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
_TYPE_DIM_SUFFIX_RE = re.compile(r"^(?:-bit|x2|x3|-way|-input|-element|st|nd|rd|th)\b", re.I)


def _is_syntactic_literal_constant(prompt: str, tok: str, start: int, end: int) -> bool:
    before_2 = prompt[max(0, start - 2) : start]
    before_4 = prompt[max(0, start - 4) : start]
    before_16 = prompt[max(0, start - 16) : start].lower()
    after_12 = prompt[end : end + 12]
    if before_2.endswith("^") or before_2.endswith("**"):
        return True
    if tok in _SMALL_COEFF_TOKS and re.match(r"\s*\*", after_12):
        return True
    if _BITWISE_PREFIX_RE.search(before_4) or re.search(r"\bmod\s+$", before_16):
        return True
    if _TYPE_DIM_SUFFIX_RE.match(after_12):
        return True
    if tok == "1" and before_4.rstrip().endswith("-") and after_12.lstrip().startswith(")"):
        return True
    if re.match(r"\s*\+\s*2\s*\+", after_12) and tok == "1":
        return True
    if tok == "2" and re.match(r"\s*\+\s*\.\.\.", after_12):
        return True
    if tok in ("0", "1") and before_16.endswith("from ") and re.match(r"\s+to\b", after_12, re.I):
        return True
    return tok in _ANCHOR_LITERAL_TOKS and bool(_ANCHOR_PREFIX_RE.search(before_16))


def _substitute_args(
    prompt: str, token_matches: list[re.Match[str]], *, skip_literals: bool
) -> tuple[str, list[int]]:
    arg_vals: list[int] = []
    var_names = ["a", "b", "c", "d"]
    val_to_var: dict[str, str] = {}
    rebuilt_parts: list[str] = []
    cursor = 0
    for m in token_matches:
        tok = m.group(1)
        start, end = m.span(1)
        if skip_literals and _is_syntactic_literal_constant(prompt, tok, start, end):
            continue
        if tok in val_to_var:
            vname = val_to_var[tok]
        elif len(arg_vals) < len(var_names):
            vname = var_names[len(arg_vals)]
            val_to_var[tok] = vname
            arg_vals.append(int(tok))
        else:
            continue
        rebuilt_parts.append(prompt[cursor:start])
        rebuilt_parts.append(vname)
        cursor = end
    rebuilt_parts.append(prompt[cursor:])
    return "".join(rebuilt_parts), arg_vals


def _infer_interface_from_prompt(prompt: str) -> dict[str, Any]:
    low = prompt.lower()
    if "json" in low and "even" in low:
        out_fmt = "json_even"
    elif "in hex" in low or "hexadecimal" in low:
        out_fmt = "hex"
    elif "true or false" in low:
        out_fmt = "bool"
    else:
        out_fmt = "int"

    arr_match = re.search(r"\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]", prompt)
    if arr_match:
        elems = [int(x.strip()) for x in arr_match.group(1).split(",")]
        mem_hex = b"".join(struct.pack("<i", _i32(v)) for v in elems).hex()
        cleaned = re.sub(r"\[\s*-?\d+(?:\s*,\s*-?\d+)*\s*\]", "i32 slice (ptr, len)", prompt)
        return {
            "prompt": f"Return i32 result for: {cleaned}",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": True,
            "sig_id": 2,
            "typed_args": [{"type": "i32", "value": 0}, {"type": "i32", "value": len(elems)}],
            "memory_hex": mem_hex,
            "output_format": out_fmt,
        }

    token_matches = list(re.finditer(r"(?<![A-Za-z0-9_])(-?\d+)(?![A-Za-z0-9_])", prompt))
    symbolic, arg_vals = _substitute_args(prompt, token_matches, skip_literals=True)
    if not arg_vals and token_matches:
        symbolic, arg_vals = _substitute_args(prompt, token_matches, skip_literals=False)
    symbolic = re.sub(r"\s*Answer true or false\.?", "", symbolic, flags=re.IGNORECASE)
    symbolic = re.sub(r"\s*in hex\.?", "", symbolic, flags=re.IGNORECASE)
    symbolic = re.sub(
        r"Return JSON object for\s+(.+?)\s+with even flag\.?",
        r"Return i32 \1.",
        symbolic,
        flags=re.IGNORECASE,
    )
    if not arg_vals:
        arg_vals = [0, 0]
    param_types = ["i32"] * len(arg_vals)
    locs = ["i32", "i32", "i32"] if _ITERATIVE_HINT_RE.search(prompt) else []
    sig_id = {1: 1, 2: 2, 3: 3, 4: 4}.get(len(param_types), 2)
    return {
        "prompt": symbolic.strip(),
        "param_types": param_types,
        "result_type": "i32",
        "locals": locs,
        "has_memory": False,
        "sig_id": sig_id,
        "typed_args": [{"type": "i32", "value": _i32(v)} for v in arg_vals],
        "memory_hex": None,
        "output_format": out_fmt,
    }


def _format_live_result(val: int, output_format: str) -> str:
    v32 = _i32(val)
    if output_format == "hex":
        return hex(v32 & 0xFFFFFFFF)
    if output_format == "bool":
        return "true" if v32 != 0 else "false"
    if output_format == "json_even":
        return json.dumps({"value": v32, "even": (v32 % 2 == 0)}, separators=(",", ":"))
    return str(v32)


class _ManifoldPool:
    def __init__(self, binary: Path, *, n_mask: int = 4, n_exec: int = 4) -> None:
        self._mask_procs: list[subprocess.Popen[str]] = []
        self._exec_procs: list[subprocess.Popen[str]] = []
        self._mask_q: queue.Queue[subprocess.Popen[str]] = queue.Queue()
        self._exec_q: queue.Queue[subprocess.Popen[str]] = queue.Queue()
        env = {**os.environ, "RUST_LOG": "error"}
        for _ in range(n_mask):
            p = subprocess.Popen(
                [str(binary), "mask-server"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
            )
            self._mask_procs.append(p)
            self._mask_q.put(p)
        for _ in range(n_exec):
            p = subprocess.Popen(
                [str(binary), "mcp"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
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
                            "clientInfo": {"name": "vc-depth", "version": "1.0"},
                        },
                    }
                )
                + "\n"
            )
            p.stdin.flush()
            p.stdout.readline()
            p.stdin.write(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            )
            p.stdin.flush()
            self._exec_procs.append(p)
            self._exec_q.put(p)

    def close(self) -> None:
        for p in (*self._mask_procs, *self._exec_procs):
            try:
                if p.stdin:
                    p.stdin.close()
                p.wait(timeout=3)
            except Exception:
                p.kill()

    def query_mask(
        self, task: dict[str, Any], prefix_names: list[str], *, decode: bool
    ) -> tuple[list[int], dict[str, Any] | None]:
        proc = self._mask_q.get()
        try:
            assert proc.stdin is not None and proc.stdout is not None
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

    def eval_cases_detailed(
        self, mod: dict[str, Any] | None, cases: list[dict[str, Any]]
    ) -> dict[str, Any]:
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
                if c.get("read_memory_len") is not None:
                    payload["read_memory_len"] = int(c["read_memory_len"])
                if c.get("expect_memory_hex") is not None:
                    payload["expect_memory_hex"] = str(c["expect_memory_hex"])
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
                if c.get("expect_memory_hex") is not None:
                    if (
                        str(out.get("memory_hex") or "").lower()
                        == str(c["expect_memory_hex"]).lower()
                    ):
                        passed += 1
                    continue
                got = out.get("result_scalar") or {}
                want = c.get("expect")
                gv = got.get("value")
                if gv is None:
                    continue
                if isinstance(want, dict):
                    ty, wv = want.get("type"), want.get("value")
                    if (
                        got.get("type") == ty
                        and wv is not None
                        and (
                            (ty in ("i32", "i64") and int(gv) == int(wv))
                            or (ty not in ("i32", "i64") and abs(float(gv) - float(wv)) <= 1e-5)
                        )
                    ):
                        passed += 1
                elif gv == want:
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
            return True, int(sc["value"]), False
        finally:
            self._exec_q.put(proc)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, nkv, t, hd = x.shape
    return x[:, :, None, :, :].expand(b, nkv, n_rep, t, hd).reshape(b, nkv * n_rep, t, hd)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(var + self.eps) * self.weight.float()).to(x.dtype)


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
    """Unified trainable native Wasm head supporting arbitrary `layer_split` incl. `0` (full depth)
    and optional RMSNorm-gated multi-layer residual tap fusion (`tap_layers`)."""

    def __init__(
        self,
        base_model: Any,
        *,
        layer_split: int,
        tap_layers: tuple[int, ...] = (),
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
        self.tap_layers = tuple(int(t) for t in tap_layers)
        self.n_layers = int(base_model.config.num_hidden_layers)
        self.d_model = int(base_model.config.hidden_size)
        self.n_heads = int(base_model.config.num_attention_heads)
        self.n_kv_heads = int(base_model.config.num_key_value_heads)
        self.head_dim = int(getattr(base_model.config, "head_dim", self.d_model // self.n_heads))
        self.num_think = int(num_think)
        self.scale = float(alpha) / float(rank)
        self.use_ckpt = bool(use_ckpt)
        self.device = device
        self.act_dtype = act_dtype

        self.wasm_emb = nn.Embedding(TYPED_VOCAB_SIZE, self.d_model)
        self.sig_emb = nn.Embedding(8, self.d_model)
        self.wasm_head = nn.Linear(self.d_model, TYPED_VOCAB_SIZE)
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

        # Optional multi-layer residual tap fusion (zero-initialized => starts bit-exact to H_split)
        if self.tap_layers:
            self.tap_norms = nn.ModuleList([_RMSNorm(self.d_model) for _ in self.tap_layers])
            self.tap_gates = nn.Parameter(torch.zeros(len(self.tap_layers)))
        else:
            self.tap_norms = nn.ModuleList()
            self.tap_gates = None

        self.loras = nn.ModuleDict()
        for li in range(self.layer_split, self.n_layers):
            layer = self.inner.layers[li]
            for proj in ALL_TARGETS:
                mod = getattr(
                    layer.mlp if proj in ("gate_proj", "up_proj", "down_proj") else layer.self_attn,
                    proj,
                )
                a = nn.Linear(mod.in_features, rank, bias=False)
                b = nn.Linear(rank, mod.out_features, bias=False)
                nn.init.normal_(a.weight, std=0.02)
                nn.init.zeros_(b.weight)
                self.loras[f"l{li}_{proj}"] = nn.Sequential(a, b)
        self.to(device)

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def adapter_size_mb_fp16(self) -> float:
        return round(self.trainable_param_count() * 2.0 / (1024 * 1024), 2)

    def _fuse_taps(self, h_main: torch.Tensor, h_taps: list[torch.Tensor]) -> torch.Tensor:
        if not self.tap_layers or self.tap_gates is None:
            return h_main
        acc = h_main.float()
        for k, (norm_k, hk) in enumerate(zip(self.tap_norms, h_taps, strict=True)):
            acc = acc + self.tap_gates[k].float() * norm_k(hk.to(self.device)).float()
        return acc.to(self.act_dtype)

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
        h_taps: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        bsz, p_len, _ = h_prompt.shape
        hp = h_prompt.to(device=self.device, dtype=self.act_dtype)
        if h_taps:
            hp = self._fuse_taps(hp, h_taps)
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

    @torch.no_grad()
    def _prefill_kv(
        self,
        h_prompt: torch.Tensor,
        sig_id: int,
        *,
        h_taps: list[torch.Tensor] | None = None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], np.ndarray, int]:
        hp = h_prompt.to(device=self.device, dtype=self.act_dtype)
        if h_taps:
            hp = self._fuse_taps(hp, h_taps)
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
        return tok_ids, mod

    @torch.no_grad()
    def decode_greedy_and_flex(
        self,
        h_prompt: torch.Tensor,
        sig_id: int,
        task: dict[str, Any],
        pool: _ManifoldPool,
        *,
        h_taps: list[torch.Tensor] | None = None,
        flex_k: int = 8,
        pass_fn: Callable[[dict[str, Any] | None], bool] | None = None,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any] | None], float]:
        self.eval()
        t0 = time.perf_counter()
        init_kvs, logits0, t_tot = self._prefill_kv(h_prompt, sig_id, h_taps=h_taps)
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
    tap_layers: tuple[int, ...],
    device: torch.device,
    *,
    bsz: int = 32,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[torch.Tensor], dict[int, list[torch.Tensor]]]:
    inner = model.model
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    want_taps = set(tap_layers)
    main_out: list[torch.Tensor] = []
    taps_out: dict[int, list[torch.Tensor]] = {t: [] for t in tap_layers}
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
            if (li + 1) in want_taps:
                for j, ids_j in enumerate(enc_ids):
                    taps_out[li + 1].append(x[j, : len(ids_j), :].to(dtype=store_dt, device="cpu"))
        for j, ids_j in enumerate(enc_ids):
            main_out.append(x[j, : len(ids_j), :].to(dtype=store_dt, device="cpu"))
    return main_out, taps_out


@torch.no_grad()
def _measure_prefill_ms(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    layer_split: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.bfloat16,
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


def _run_self_test() -> None:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    print("Running --self-test on tiny 4-layer synthetic Qwen2Config (CPU)...")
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

    for label, ls, taps, ckpt in (
        ("split3", 3, (), False),
        ("split2", 2, (), False),
        ("split2_multitap", 2, (1, 2), False),
        ("split0_full", 0, (), True),
    ):
        head = _DepthAwareNativeHead(
            base,
            layer_split=ls,
            tap_layers=taps,
            rank=4,
            alpha=8.0,
            num_think=2,
            use_ckpt=ckpt,
            device=device,
            act_dtype=torch.float32,
        )
        hp = torch.randn(2, 6, 64)
        vp = torch.tensor([[False, True, True, True, True, True], [True] * 6])
        htaps = [torch.randn(2, 6, 64) for _ in taps] if taps else None
        sids = torch.tensor([1, 2], dtype=torch.long)
        winp = torch.tensor([[1, 3, 4], [1, 5, 2]], dtype=torch.long)
        wtgt = torch.tensor([[3, 4, 2], [5, 2, -100]], dtype=torch.long)
        logits = head.forward_batch(hp, vp, sids, winp, h_taps=htaps)
        loss = F.cross_entropy(
            logits.reshape(-1, TYPED_VOCAB_SIZE), wtgt.reshape(-1), ignore_index=-100
        )
        loss.backward()
        assert torch.isfinite(loss), f"{label} produced non-finite loss"
        if taps:
            assert head.tap_gates is not None and head.tap_gates.grad is not None
        # Check _prefill_kv runs cleanly
        kvs, logits0, t_tot = head._prefill_kv(
            hp[0:1, 1:, :], 1, h_taps=[t[0:1, 1:, :] for t in htaps] if htaps else None
        )
        assert (
            len(kvs) == 4 - ls and logits0.shape == (TYPED_VOCAB_SIZE,) and t_tot == 5 + 1 + 2 + 1
        )
        print(
            f"  [OK] {label:16s} params={head.trainable_param_count():7d} "
            f"loss={loss.item():.4f} kvs={len(kvs)}"
        )
    print("Self-test PASSED (all 4 depth/multitap configs verified).")


def _pct(vals: list[float], q: float) -> float:
    return round(float(np.percentile(np.array(vals, dtype=np.float64), q)), 3) if vals else 0.0


def _run_arm(
    arm: ArmSpec,
    *,
    model: Any,
    tokenizer: Any,
    dedup_train: list[dict[str, Any]],
    eval_296: list[dict[str, Any]],
    m2_prompts: list[dict[str, Any]],
    m2_targets: dict[str, dict[str, Any]],
    pool: _ManifoldPool,
    device: torch.device,
    epochs: int,
    seed: int,
    flex_k: int,
    hf_push_repo: str,
    hf_push_prefix: str,
) -> dict[str, Any]:
    print(
        f"\n================ ARM: {arm.name} (split={arm.layer_split}, taps={arm.tap_layers}, "
        f"bsz={arm.batch_size}x{arm.grad_accum}, ckpt={arm.use_ckpt}) ================",
        flush=True,
    )
    t_arm0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Prepare cached prompt embeddings (split=0 uses frozen embed_tokens!)
    t_c0 = time.perf_counter()
    tr_prompts = [_format_sig_header_v1(r) for r in dedup_train]
    ev_prompts = [_format_sig_header_v1(r) for r in eval_296]
    m2_ifaces = [_infer_interface_from_prompt(p["prompt"]) for p in m2_prompts]
    m2_fmt_prompts = [_format_sig_header_v1(ifc) for ifc in m2_ifaces]

    if arm.layer_split == 0:
        inner = model.model
        h_tr = [
            inner.embed_tokens(
                torch.tensor(
                    [tokenizer.encode(p, add_special_tokens=False)[:MAX_PROMPT_LEN] or [0]],
                    device=device,
                )
            )[0].to(dtype=torch.float16, device="cpu")
            for p in tr_prompts
        ]
        h_ev = [
            inner.embed_tokens(
                torch.tensor(
                    [tokenizer.encode(p, add_special_tokens=False)[:MAX_PROMPT_LEN] or [0]],
                    device=device,
                )
            )[0].to(dtype=torch.float16, device="cpu")
            for p in ev_prompts
        ]
        h_m2 = [
            inner.embed_tokens(
                torch.tensor(
                    [tokenizer.encode(p, add_special_tokens=False)[:MAX_PROMPT_LEN] or [0]],
                    device=device,
                )
            )[0].to(dtype=torch.float16, device="cpu")
            for p in m2_fmt_prompts
        ]
        t_tr, t_ev, t_m2 = {}, {}, {}
    else:
        h_tr, t_tr = _cache_hidden_states(
            model, tokenizer, tr_prompts, arm.layer_split, arm.tap_layers, device
        )
        h_ev, t_ev = _cache_hidden_states(
            model, tokenizer, ev_prompts, arm.layer_split, arm.tap_layers, device
        )
        h_m2, t_m2 = _cache_hidden_states(
            model, tokenizer, m2_fmt_prompts, arm.layer_split, arm.tap_layers, device
        )
    cache_s = round(time.perf_counter() - t_c0, 2)
    print(f"  Cached prompts in {cache_s:.1f}s", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    head = _DepthAwareNativeHead(
        model,
        layer_split=arm.layer_split,
        tap_layers=arm.tap_layers,
        rank=32,
        alpha=64.0,
        num_think=8,
        use_ckpt=arm.use_ckpt,
        device=device,
        act_dtype=torch.bfloat16,
    )
    trainable_params = head.trainable_param_count()
    backbone_params = sum(p.numel() for p in model.parameters())
    pct_of_bb = round(100.0 * trainable_params / max(1, backbone_params), 4)
    adapter_mb = head.adapter_size_mb_fp16()
    print(
        f"  Trainable params: {trainable_params:,} ({pct_of_bb:.3f}% of backbone, {adapter_mb:.2f} MB fp16)",
        flush=True,
    )

    opt = torch.optim.AdamW(head.parameters(), lr=2.5e-4, weight_decay=0.01)
    eff_bsz = arm.batch_size * arm.grad_accum
    est_opt_steps = max(1, epochs * math.ceil(len(dedup_train) / eff_bsz))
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
    for ep in range(1, epochs + 1):
        order = list(range(len(dedup_train)))
        rng.shuffle(order)
        head.train()
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        n_mb = 0
        micro_count = 0
        for bi in range(0, len(order), arm.batch_size):
            batch_idx = order[bi : bi + arm.batch_size]
            max_p = max(int(h_tr[i].shape[0]) for i in batch_idx)
            toks_list = [
                [
                    TYPED_BOS_ID,
                    *[int(x) for x in dedup_train[i]["ids"] if 2 <= int(x) < TYPED_VOCAB_SIZE][
                        :MAX_SEQ_LEN
                    ],
                ]
                for i in batch_idx
            ]
            max_w = max(len(t) for t in toks_list)
            hp = torch.zeros((len(batch_idx), max_p, head.d_model), dtype=torch.float16)
            vp = torch.zeros((len(batch_idx), max_p), dtype=torch.bool)
            tap_tensors: list[torch.Tensor] | None = None
            if arm.tap_layers:
                tap_tensors = [
                    torch.zeros((len(batch_idx), max_p, head.d_model), dtype=torch.float16)
                    for _ in arm.tap_layers
                ]
            winp = torch.zeros((len(batch_idx), max_w - 1), dtype=torch.long)
            wtgt = torch.full((len(batch_idx), max_w - 1), -100, dtype=torch.long)
            sids = torch.tensor(
                [min(7, max(0, int(dedup_train[i].get("sig_id", 2)))) for i in batch_idx],
                dtype=torch.long,
                device=device,
            )
            for j, idx in enumerate(batch_idx):
                hj = h_tr[idx]
                L = int(hj.shape[0])
                hp[j, max_p - L :, :] = hj
                vp[j, max_p - L :] = True
                if tap_tensors is not None:
                    for tk_i, tl in enumerate(arm.tap_layers):
                        tap_tensors[tk_i][j, max_p - L :, :] = t_tr[tl][idx]
                tk = toks_list[j]
                wlen = len(tk) - 1
                winp[j, :wlen] = torch.tensor(tk[:-1], dtype=torch.long)
                wtgt[j, :wlen] = torch.tensor(tk[1:], dtype=torch.long)
                total_train_toks += wlen

            logits = head.forward_batch(hp, vp, sids, winp.to(device), h_taps=tap_tensors)
            loss = F.cross_entropy(
                logits.reshape(-1, TYPED_VOCAB_SIZE),
                wtgt.to(device).reshape(-1),
                ignore_index=-100,
            )
            (loss / float(arm.grad_accum)).backward()
            ep_loss += float(loss.item())
            n_mb += 1
            micro_count += 1
            if micro_count == arm.grad_accum or (bi + arm.batch_size) >= len(order):
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
                micro_count = 0
        print(f"    ep {ep}/{epochs} loss={ep_loss / max(1, n_mb):.4f}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t_tr0, 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0
    )

    tap_gate_vals = (
        [round(float(v), 5) for v in head.tap_gates.detach().cpu().tolist()]
        if head.tap_gates is not None
        else None
    )
    if tap_gate_vals is not None:
        print(f"  Learned tap_gates ({arm.tap_layers}): {tap_gate_vals}", flush=True)

    # Real CUDA prefill timing (excluding first 5 warmups)
    t_ev0 = time.perf_counter()
    prefill_ms_all = _measure_prefill_ms(model, tokenizer, ev_prompts, arm.layer_split, device)

    greedy_296 = 0
    flex_296 = 0
    valid_296 = 0
    by_suite: dict[str, dict[str, int]] = defaultdict(lambda: {"greedy": 0, "flex": 0, "total": 0})
    by_family: dict[str, dict[str, int]] = defaultdict(lambda: {"greedy": 0, "flex": 0, "total": 0})
    by_len: dict[str, dict[str, int]] = defaultdict(lambda: {"greedy": 0, "flex": 0, "total": 0})
    decode_ms_all: list[float] = []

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

        ht = [t_ev[tl][ei].unsqueeze(0) for tl in arm.tap_layers] if arm.tap_layers else None
        g_mod, cands, d_ms = head.decode_greedy_and_flex(
            h_ev[ei].unsqueeze(0),
            int(task.get("sig_id", 2)),
            task,
            pool,
            h_taps=ht,
            flex_k=flex_k,
            pass_fn=_pass_fn,
        )
        decode_ms_all.append(d_ms)
        g_ok = _pass_fn(g_mod)
        f_ok = g_ok or any(_pass_fn(cm) for cm in cands[1:])
        valid_296 += int(g_mod is not None)
        greedy_296 += int(g_ok)
        flex_296 += int(f_ok)
        st = by_suite[task["suite"]]
        st["total"] += 1
        st["greedy"] += int(g_ok)
        st["flex"] += int(f_ok)
        fam_k = str(task.get("family") or task.get("category") or task["suite"])
        fm = by_family[fam_k]
        fm["total"] += 1
        fm["greedy"] += int(g_ok)
        fm["flex"] += int(f_ok)
        lb = "long_gt_48" if task.get("is_long_gt_48") else "len_le_48"
        by_len[lb]["total"] += 1
        by_len[lb]["greedy"] += int(g_ok)
        by_len[lb]["flex"] += int(f_ok)
        if (ei + 1) % 100 == 0 or (ei + 1) == len(eval_296):
            print(
                f"    [eval_296] {ei + 1}/{len(eval_296)} greedy={greedy_296} flex={flex_296} "
                f"elapsed={time.perf_counter() - t_ev0:.1f}s",
                flush=True,
            )

    # Leak-free M2 sealed_600_cohort_1 (prompt_only, 500 compute tasks)
    m2_exact = 0
    m2_strict = 0
    m2_total = 0
    m2_by_stratum: dict[str, dict[str, int]] = defaultdict(
        lambda: {"exact": 0, "strict": 0, "valid": 0, "trapped": 0, "total": 0}
    )
    for mi, prow in enumerate(m2_prompts):
        rid = str(prow["request_id"])
        tgt = m2_targets[rid]
        if not tgt.get("is_compute", True):
            continue
        ifc = m2_ifaces[mi]
        ht = [t_m2[tl][mi].unsqueeze(0) for tl in arm.tap_layers] if arm.tap_layers else None
        init_kvs, logits0, t_tot = head._prefill_kv(h_m2[mi].unsqueeze(0), ifc["sig_id"], h_taps=ht)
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
        bs = m2_by_stratum[strat]
        bs["total"] += 1
        bs["valid"] += int(mod is not None)
        bs["trapped"] += int(trapped)
        bs["exact"] += int(is_exact)
        bs["strict"] += int(hc_ok)
        if m2_total % 125 == 0:
            print(
                f"    [m2_c1] {m2_total} exact={m2_exact} strict={m2_strict} "
                f"elapsed={time.perf_counter() - t_ev0:.1f}s",
                flush=True,
            )

    eval_s = round(time.perf_counter() - t_ev0, 2)
    prefill_w = prefill_ms_all[5:]
    decode_w = decode_ms_all[5:]
    total_w = [p + d for p, d in zip(prefill_w, decode_w, strict=True)]

    core_g = sum(v["greedy"] for k, v in by_suite.items() if k != "external_transfer_40")
    core_f = sum(v["flex"] for k, v in by_suite.items() if k != "external_transfer_40")
    ext_g = by_suite["external_transfer_40"]["greedy"]
    ext_f = by_suite["external_transfer_40"]["flex"]

    result = {
        "protocol_version": "research_v1",
        "milestone": "M5_qwen3_8b_layer_depth_ablation",
        "arm": arm.name,
        "backbone": "Qwen/Qwen3-8B",
        "n_layers": 36,
        "layer_split": arm.layer_split,
        "n_active_layers": 36 - arm.layer_split,
        "active_pct": round(100.0 * (36 - arm.layer_split) / 36.0, 2),
        "tap_layers": list(arm.tap_layers),
        "tap_gates_learned": tap_gate_vals,
        "batch_size": arm.batch_size,
        "grad_accum": arm.grad_accum,
        "use_ckpt": arm.use_ckpt,
        "epochs": epochs,
        "seed": seed,
        "unique_tasks": len(dedup_train),
        "train_tokens": total_train_toks,
        "optimizer_steps": opt_steps,
        "trainable_params": trainable_params,
        "pct_of_backbone": pct_of_bb,
        "adapter_size_mb_fp16": adapter_mb,
        "peak_vram_gb": peak_vram_gb,
        "cache_seconds": cache_s,
        "train_seconds": train_s,
        "eval_seconds": eval_s,
        "wall_seconds": round(time.perf_counter() - t_arm0, 2),
        "eval_296": {
            "valid": valid_296,
            "greedy_solved": greedy_296,
            "greedy_acc": round(greedy_296 / len(eval_296), 5),
            "flex_bo8_solved": flex_296,
            "flex_bo8_acc": round(flex_296 / len(eval_296), 5),
            "core_256_greedy": core_g,
            "core_256_flex_bo8": core_f,
            "ext_40_greedy": ext_g,
            "ext_40_flex_bo8": ext_f,
            "by_suite": dict(by_suite),
            "by_ref_len": dict(by_len),
            "iter_loops_classic": dict(by_family.get("iter_loops_classic", {})),
            "multi_loop_long": dict(by_family.get("multi_loop_long", {})),
        },
        "latency_ms_cuda": {
            "prefill_p50": _pct(prefill_w, 50),
            "prefill_p95": _pct(prefill_w, 95),
            "wasm_decode_p50": _pct(decode_w, 50),
            "wasm_decode_p95": _pct(decode_w, 95),
            "total_p50": _pct(total_w, 50),
            "total_p95": _pct(total_w, 95),
        },
        "m2_sealed_600_cohort_1_prompt_only": {
            "compute_total": m2_total,
            "raw_wasm_exact": m2_exact,
            "raw_wasm_acc": round(m2_exact / max(1, m2_total), 5),
            "strict_hidden_exact": m2_strict,
            "strict_hidden_acc": round(m2_strict / max(1, m2_total), 5),
            "by_stratum": dict(m2_by_stratum),
        },
    }
    print(
        f"  [DONE {arm.name}] greedy={greedy_296}/296 (core={core_g}, ext={ext_g}) "
        f"flex={flex_296}/296 | m2_c1={m2_strict}s/{m2_exact}e/{m2_total} "
        f"(loops={m2_by_stratum['loops_and_recurrences']['strict']}s/{m2_by_stratum['loops_and_recurrences']['exact']}e/{m2_by_stratum['loops_and_recurrences']['total']}) "
        f"| p50={result['latency_ms_cuda']['total_p50']}ms train={train_s}s vram={peak_vram_gb}GB",
        flush=True,
    )

    out_path = Path(f"/tmp/layer_depth_qwen3_8b_{arm.name}.json")
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    token_u = os.environ.get("HF_TOKEN")
    if token_u and hf_push_repo:
        from huggingface_hub import HfApi

        repo_path = f"{hf_push_prefix}_{arm.name}.json"
        HfApi(token=token_u).upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=repo_path,
            repo_id=hf_push_repo,
            repo_type="dataset",
            commit_message=f"M5 layer-depth ablation Qwen3-8B {arm.name}: {greedy_296}/{flex_296} /296",
        )
        print(f"  [hf-upload] -> {hf_push_repo}/{repo_path}", flush=True)

    del head, opt, h_tr, h_ev, h_m2, t_tr, t_ev, t_m2
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="Qwen/Qwen3-8B")
    parser.add_argument("--data-dir", type=Path, default=Path("/data"))
    parser.add_argument("--arms", default="split28_8l")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--flex-k", type=int, default=8)
    parser.add_argument("--hf-push-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument("--hf-push-prefix", default="research_v1/layer_depth_qwen3_8b")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-first", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return
    if args.self_test_first:
        _run_self_test()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    for name in selected:
        if name not in ARM_SPECS:
            raise ValueError(f"Unknown arm {name!r}; choices={sorted(ARM_SPECS)}")

    device = torch.device("cuda")
    manifold_bin = Path("/tmp/manifold")
    shutil.copy2(args.data_dir / "bin" / "manifold-linux-x86_64", manifold_bin)
    manifold_bin.chmod(0o755)
    pool = _ManifoldPool(manifold_bin, n_mask=4, n_exec=4)

    print(f"Loading frozen {args.backbone} on {torch.cuda.get_device_name(0)}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForCausalLM.from_pretrained(
        args.backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Identical dedup hash & shuffle seed as M4 scaling runs
    raw_train = [
        json.loads(line)
        for line in (args.data_dir / "v17" / "v17_sft_train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    seen_hashes: set[str] = set()
    dedup_train: list[dict[str, Any]] = []
    for r in raw_train:
        r_ids = r.get("ids") or r.get("tokens") or []
        if not r_ids:
            continue
        r["ids"] = r_ids
        h = hashlib.sha256(
            (str(r["prompt"]).strip() + "|" + json.dumps(r_ids)).encode("utf-8")
        ).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            dedup_train.append(r)
    random.Random(11).shuffle(dedup_train)
    print(f"Loaded dedup v17_sft_train: {len(raw_train)} -> {len(dedup_train)}", flush=True)

    bundle = json.loads(
        (args.data_dir / "benchmarks" / "eval_bundle_296.json").read_text(encoding="utf-8")
    )
    eval_296: list[dict[str, Any]] = []
    for sk, tasks in bundle["suites"].items():
        for t in tasks:
            tc = dict(t)
            tc["suite"] = sk
            eval_296.append(tc)

    c1_dir = args.data_dir / "research_v1" / "sealed_600_cohort_1"
    m2_prompts = [
        json.loads(line)
        for line in (c1_dir / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    m2_targets = {
        str(obj["request_id"]): obj
        for line in (c1_dir / "targets.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
        for obj in [json.loads(line)]
    }

    try:
        for name in selected:
            _run_arm(
                ARM_SPECS[name],
                model=model,
                tokenizer=tokenizer,
                dedup_train=dedup_train,
                eval_296=eval_296,
                m2_prompts=m2_prompts,
                m2_targets=m2_targets,
                pool=pool,
                device=device,
                epochs=args.epochs,
                seed=args.seed,
                flex_k=args.flex_k,
                hf_push_repo=args.hf_push_repo,
                hf_push_prefix=args.hf_push_prefix,
            )
    finally:
        pool.close()


if __name__ == "__main__":
    main()
