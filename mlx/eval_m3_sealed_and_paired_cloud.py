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
"""Priority 3: Complete M3 Paired CIs, Left-Padded Concurrency, & Leak-Free M2 Sealed Cohorts.

Improvements over `eval_m3_matched_baselines_cloud.py`:
  1. Left-padded (`tokenizer.padding_side = "left"`) batched CUDA concurrency 1 / 4 / 16
     with masked RoPE-aligned native batched prefill (ZERO right-padding warnings!).
  2. Exact per-task paired bootstrap 95% CIs, exact two-sided McNemar p-values, and
     explicit Issue #9 claim-threshold verification on the 136-task paired suite.
  3. 100% leak-free `prompt_only` `infer_interface_from_prompt(raw_prompt)` on BOTH
     `sealed_600_cohort_1` & `sealed_600_cohort_2` (ZERO peeking at `hidden_cases` or
     `loop_depth`!), comparing `native_wasm_head_rloo` + `deterministic_calc` (all 500)
     and a stratified 60-task 1-per-family slice across `native_wasm_head_rloo`,
     `raw_python`, `lora_wasm_text_constrained`, and `schema_tool_caller`.
  4. Incremental HF dataset JSON upload after EVERY stage so nothing is ever lost.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import queue
import random
import re
import shutil
import signal
import struct
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    "i32_div_s",
    "i32_rem_s",
    "i32_div_u",
    "i32_rem_u",
    "local_get_4",
    "local_set_4",
    "local_get_5",
    "local_set_5",
    "for_l1_lt_p0",
    "for_l1_lt_p1",
    "for_l2_lt_p0",
    "for_l2_lt_p1",
    "for_l3_lt_p0",
    "for_l3_lt_p1",
    "load_u8_p0_l1",
    "load_i32_p0_l1",
    "load_i32_p0_l2",
    "load_i64_p0_l1",
    "store_u8_p0_l1",
    "acc_add_l1",
    "acc_add_l2",
    "acc_xor_l1",
    "acc_xor_l2",
)
TYPED_NAME_TO_ID = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES)}
MAX_SEQ_LEN = 128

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


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _sig_id_for(param_types: list[str], result_type: str) -> int:
    n = len(param_types)
    if param_types == ["i32"] * n and result_type == "i32":
        return {1: 1, 2: 2, 3: 3, 4: 4}.get(n, 2)
    return 2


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


@dataclass(frozen=True)
class InferredInterface:
    spec_prompt: str
    param_types: list[str]
    result_type: str
    locs: list[str]
    has_memory: bool
    sig_id: int
    typed_args: list[dict[str, Any]]
    memory_hex: str | None
    output_format: str


def infer_interface_from_prompt(prompt: str) -> InferredInterface:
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
        return InferredInterface(
            spec_prompt=f"Return i32 result for: {cleaned}",
            param_types=["i32", "i32"],
            result_type="i32",
            locs=["i32", "i32"],
            has_memory=True,
            sig_id=2,
            typed_args=[{"type": "i32", "value": 0}, {"type": "i32", "value": len(elems)}],
            memory_hex=mem_hex,
            output_format=out_fmt,
        )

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
    return InferredInterface(
        spec_prompt=symbolic.strip(),
        param_types=param_types,
        result_type="i32",
        locs=locs,
        has_memory=False,
        sig_id=_sig_id_for(param_types, "i32"),
        typed_args=[{"type": "i32", "value": _i32(v)} for v in arg_vals],
        memory_hex=None,
        output_format=out_fmt,
    )


def _format_live_result(val: int, out_fmt: str) -> str:
    v32 = _i32(val)
    if out_fmt == "hex":
        return hex(v32 & 0xFFFFFFFF)
    if out_fmt == "bool":
        return "true" if v32 != 0 else "false"
    if out_fmt == "json_even":
        return json.dumps({"value": v32, "even": (v32 % 2 == 0)}, separators=(",", ":"))
    return str(v32)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return round(s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))], 3)


def _family_bootstrap_ci(
    items: list[tuple[str, float]], *, n_resamples: int = 2000, seed: int = 11
) -> dict[str, float]:
    if not items:
        return {"micro_mean": 0.0, "micro_ci95_low": 0.0, "micro_ci95_high": 0.0, "macro_mean": 0.0}
    by_fam: dict[str, list[float]] = defaultdict(list)
    for fam, v in items:
        by_fam[fam].append(v)
    fams = sorted(by_fam.keys())
    k = len(fams)
    micro = sum(v for _, v in items) / len(items)
    macro = sum(sum(by_fam[f]) / len(by_fam[f]) for f in fams) / k
    rng = random.Random(seed)
    bm, bmac = [], []
    for _ in range(n_resamples):
        chosen = [fams[rng.randrange(k)] for _ in range(k)]
        vs = [v for f in chosen for v in by_fam[f]]
        fms = [sum(by_fam[f]) / len(by_fam[f]) for f in chosen]
        bm.append(sum(vs) / len(vs))
        bmac.append(sum(fms) / len(fms))
    bm.sort()
    bmac.sort()
    lo, hi = int(0.025 * n_resamples), min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "micro_mean": round(micro, 5),
        "micro_ci95_low": round(bm[lo], 5),
        "micro_ci95_high": round(bm[hi], 5),
        "macro_mean": round(macro, 5),
        "macro_ci95_low": round(bmac[lo], 5),
        "macro_ci95_high": round(bmac[hi], 5),
        "n_items": len(items),
        "n_families": k,
    }


def _mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    ao = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    bo = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = ao + bo
    if n == 0:
        p = 1.0
    else:
        k = min(ao, bo)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))
    return {"a_only_wins": ao, "b_only_wins": bo, "exact_p": round(p, 6)}


def _paired_acc_delta_ci(
    fams: list[str], a: list[bool], b: list[bool], *, n_resamples: int = 2000, seed: int = 11
) -> dict[str, float]:
    by_fam: dict[str, list[float]] = defaultdict(list)
    for f, x, y in zip(fams, a, b, strict=True):
        by_fam[f].append((1.0 if x else 0.0) - (1.0 if y else 0.0))
    flist = sorted(by_fam.keys())
    k = len(flist)
    point = sum((1.0 if x else 0.0) - (1.0 if y else 0.0) for x, y in zip(a, b, strict=True)) / max(
        1, len(a)
    )
    rng = random.Random(seed)
    boots = []
    for _ in range(n_resamples):
        chosen = [flist[rng.randrange(k)] for _ in range(k)]
        vals = [v for f in chosen for v in by_fam[f]]
        boots.append(sum(vals) / len(vals))
    boots.sort()
    return {
        "delta_pp": round(point * 100.0, 3),
        "ci95_low_pp": round(boots[int(0.025 * n_resamples)] * 100.0, 3),
        "ci95_high_pp": round(boots[min(n_resamples - 1, int(0.975 * n_resamples))] * 100.0, 3),
    }


def _paired_latency_ratio_ci(
    base_ms: list[float], cand_ms: list[float], *, n_resamples: int = 2000, seed: int = 11
) -> dict[str, float]:
    def _med(xs: list[float]) -> float:
        s = sorted(xs)
        n = len(s)
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    n = len(base_ms)
    denom = _med(cand_ms)
    point = (_med(base_ms) / denom) if denom > 0 else 0.0
    rng = random.Random(seed)
    ratios = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        bm = _med([base_ms[i] for i in idxs])
        cm = _med([cand_ms[i] for i in idxs])
        ratios.append(bm / cm if cm > 0 else 0.0)
    ratios.sort()
    return {
        "ratio": round(point, 4),
        "ci95_low": round(ratios[int(0.025 * n_resamples)], 4),
        "ci95_high": round(ratios[min(n_resamples - 1, int(0.975 * n_resamples))], 4),
    }


def _format_sig_header_v1(
    prompt: str,
    *,
    param_types: list[str],
    result_type: str,
    locs: list[str] | None = None,
    has_memory: bool = False,
    helpers: list[dict[str, Any]] | None = None,
    imports: list[dict[str, Any]] | None = None,
) -> str:
    ptypes = [str(p) for p in param_types]
    parts = [f"fn({','.join(ptypes)})->{result_type}"]
    eff_locs = [str(x) for x in (locs or [])]
    if eff_locs:
        parts.append(f"loc[{len(ptypes)}..{len(ptypes) + len(eff_locs) - 1}]:{','.join(eff_locs)}")
    if has_memory:
        parts.append("mem")
    if helpers:
        hp_list = []
        for idx, h in enumerate(helpers):
            sig = h["sig"] if isinstance(h.get("sig"), dict) else h
            hp = ",".join(str(x) for x in (sig.get("params") or []))
            hr = str((sig.get("results") or ["i32"])[0])
            hp_list.append(f"h{idx}({hp})->{hr}")
        parts.append("help:" + ";".join(hp_list))
    if imports:
        ip_list = []
        for idx, imp in enumerate(imports):
            sig = imp.get("sig")
            if isinstance(sig, dict):
                ip = ",".join(str(x) for x in (sig.get("params") or []))
                ir = str((sig.get("results") or ["i32"])[0])
            else:
                ip = ",".join(["i32"] * int(imp.get("params", 1)))
                ir = str(imp.get("result", "i32"))
            ip_list.append(f"i{idx}:{imp.get('name') or f'i{idx}'}({ip})->{ir}")
        parts.append("imp:" + ";".join(ip_list))
    return f"[{' '.join(parts)}] {prompt.strip()}"


class _ManifoldPool:
    def __init__(self, binary: Path, *, n_mask: int = 2, n_exec: int = 2) -> None:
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
                            "clientInfo": {"name": "m3-p3", "version": "1.0"},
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

    def _call_mcp(
        self, proc: subprocess.Popen[str], req_id: int, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            return {"ok": False}
        res = json.loads(line).get("result") or {}
        sc = res.get("structuredContent")
        if isinstance(sc, dict):
            return sc
        for item in res.get("content") or []:
            if isinstance(item, dict) and item.get("type") == "text":
                try:
                    return json.loads(item["text"])
                except Exception:
                    pass
        return {"ok": False}

    def decompile_python(self, mod: dict[str, Any]) -> str | None:
        proc = self._exec_q.get()
        try:
            out = self._call_mcp(proc, 7, "manifold_decompile", {"ir": mod, "lang": "python"})
            src = out.get("source") or out.get("code")
            return str(src) if src else None
        finally:
            self._exec_q.put(proc)

    def run_single(
        self,
        mod: dict[str, Any] | None,
        typed_args: list[dict[str, Any]],
        *,
        memory_hex: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(mod, dict):
            return {"ok": False}
        proc = self._exec_q.get()
        try:
            payload: dict[str, Any] = {"ir": mod, "typed_args": typed_args, "fuel": 200_000}
            if memory_hex is not None:
                payload["memory_hex"] = memory_hex
            return self._call_mcp(proc, 9, "manifold_run", payload)
        finally:
            self._exec_q.put(proc)

    def eval_wasm_cases(self, mod: dict[str, Any] | None, cases: list[dict[str, Any]]) -> bool:
        if not isinstance(mod, dict) or not cases:
            return False
        proc = self._exec_q.get()
        try:
            has_imp = bool(mod.get("imports"))
            for ci, c in enumerate(cases, start=10):
                t_args = [
                    a if isinstance(a, dict) and "type" in a else {"type": "i32", "value": int(a)}
                    for a in c["args"]
                ]
                payload: dict[str, Any] = {
                    "ir": mod,
                    "typed_args": t_args,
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
                out = self._call_mcp(proc, ci, "manifold_run", payload)
                if not out.get("ok") or out.get("trapped"):
                    return False
                if (
                    exp_mem is not None
                    and not out.get("matched_expect", False)
                    and not str(out.get("memory_hex") or "")
                    .lower()
                    .startswith(str(exp_mem).lower())
                ):
                    return False
                got = out.get("result_scalar") or {}
                want = c.get("expect")
                if want is None and exp_mem is not None:
                    continue
                gv = got.get("value")
                if gv is None:
                    return False
                if isinstance(want, dict):
                    ty, wv = want.get("type"), want.get("value")
                    if got.get("type") != ty or wv is None:
                        return False
                    if ty in ("i32", "i64"):
                        if int(gv) != int(wv):
                            return False
                    else:
                        if abs(float(gv) - float(wv)) > 1e-5:
                            return False
                else:
                    if gv != want:
                        return False
            return True
        finally:
            self._exec_q.put(proc)


_SAFE_BUILTINS = {
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "range": range,
    "int": int,
    "float": float,
    "bool": bool,
    "bin": bin,
    "pow": pow,
    "sorted": sorted,
    "enumerate": enumerate,
    "zip": zip,
}


def _eval_python_candidate(code: str, cases: list[dict[str, Any]]) -> tuple[bool, bool]:
    m = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.DOTALL | re.IGNORECASE)
    src = (m.group(1) if m else code.split("```")[0]).strip()
    if "def run" not in src:
        return False, False
    src = src[src.find("def run") :]
    lines = src.splitlines()
    kept = [lines[0]]
    for ln in lines[1:]:
        if ln.strip() == "" or ln.startswith((" ", "\t", "#")):
            kept.append(ln)
        else:
            break
    src = "\n".join(kept).strip()
    try:
        compile(src, "<cand>", "exec")
    except SyntaxError:
        return False, False
    ns: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS}
    try:
        exec(src, ns, ns)
    except Exception:
        return True, False
    fn = ns.get("run")
    if not callable(fn):
        return False, False

    def _to(_s: int, _f: Any) -> None:
        raise TimeoutError("python timeout")

    old = signal.signal(signal.SIGALRM, _to)
    try:
        for c in cases:
            signal.alarm(1)
            if c.get("memory_hex") is not None or c.get("expect_memory_hex") is not None:
                try:
                    raw = bytes.fromhex(str(c["memory_hex"]))
                    arr = [struct.unpack("<i", raw[i : i + 4])[0] for i in range(0, len(raw), 4)]
                    res = fn(arr)
                except Exception:
                    return True, False
            else:
                args_v = [a["value"] if isinstance(a, dict) else a for a in c["args"]]
                try:
                    res = fn(*args_v)
                except Exception:
                    return True, False
            want = c.get("expect")
            if isinstance(want, dict):
                ty, wv = want.get("type"), want.get("value")
                if ty in ("i32", "i64"):
                    if not isinstance(res, (int, bool)):
                        return True, False
                    gv = _i32(int(res)) if ty == "i32" else int(res)
                    if gv != int(wv):
                        return True, False
                else:
                    if abs(float(res) - float(wv)) > 1e-5:
                        return True, False
            else:
                if not isinstance(res, (int, bool)):
                    return True, False
                if _i32(int(res)) != int(want):
                    return True, False
        return True, True
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _eval_concrete_python(code: str, out_fmt: str, expected_answer: str) -> tuple[bool, bool]:
    m = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.DOTALL | re.IGNORECASE)
    src = (m.group(1) if m else code.split("```")[0]).strip()
    if "def run" not in src:
        return False, False
    src = src[src.find("def run") :]
    lines = src.splitlines()
    kept = [lines[0]]
    for ln in lines[1:]:
        if ln.strip() == "" or ln.startswith((" ", "\t", "#")):
            kept.append(ln)
        else:
            break
    src = "\n".join(kept).strip()
    try:
        compile(src, "<cand>", "exec")
    except SyntaxError:
        return False, False
    ns: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS}

    def _to(_s: int, _f: Any) -> None:
        raise TimeoutError("python timeout")

    old = signal.signal(signal.SIGALRM, _to)
    try:
        signal.alarm(1)
        exec(src, ns, ns)
        fn = ns.get("run")
        if not callable(fn):
            return False, False
        res = fn()
        if isinstance(res, dict):
            ans = json.dumps(res, separators=(",", ":"))
        elif isinstance(res, bool):
            ans = "true" if res else "false"
        elif isinstance(res, int):
            ans = _format_live_result(res, out_fmt)
        else:
            ans = str(res).strip()
        return True, (ans.strip().lower() == expected_answer.strip().lower())
    except Exception:
        return True, False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _deterministic_calc_eval(prompt: str, expected_answer: str) -> tuple[bool, bool]:
    low = prompt.lower()
    if any(
        k in low
        for k in ("[", "array", "loop", "fibonacci", "gcd", "collatz", "divisor", "factorial")
    ):
        return False, False
    expr_m = re.search(
        r"([(\-~]*-?\d+(?:\s*[\+\-\*\&\|\^]|<<|>>)\s*[\(\-~0-9\s\+\-\*\&\|\^<>]+)", prompt
    )
    if not expr_m:
        return False, False
    expr = expr_m.group(1).strip().rstrip(".,?")
    try:
        tree = ast.parse(expr, mode="eval")
        allowed = (
            ast.Expression,
            ast.BinOp,
            ast.UnaryOp,
            ast.Constant,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.BitAnd,
            ast.BitOr,
            ast.BitXor,
            ast.LShift,
            ast.RShift,
            ast.USub,
            ast.UAdd,
            ast.Invert,
        )
        if not all(isinstance(n, allowed) for n in ast.walk(tree)):
            return False, False
        val = _i32(int(eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, {})))
    except Exception:
        return False, False
    if "in hex" in low or "hexadecimal" in low:
        out = hex(val & 0xFFFFFFFF)
    elif "json" in low and "even" in low:
        out = json.dumps({"value": val, "even": (val % 2 == 0)}, separators=(",", ":"))
    else:
        out = str(val)
    return True, (out.strip() == expected_answer.strip())


class _LoraLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scale = float(alpha) / float(rank)
        self.lora_a = nn.Parameter(torch.empty(base.in_features, rank, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(rank, base.out_features, dtype=torch.float32))
        nn.init.normal_(self.lora_a, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (x.float() @ self.lora_a) @ self.lora_b
        return out + (delta * self.scale).to(out.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, nkv, t, hd = x.shape
    return x[:, :, None, :, :].expand(b, nkv, n_rep, t, hd).reshape(b, nkv * n_rep, t, hd)


class _NativeHeadEval(nn.Module):
    def __init__(self, base_model: Any, ckpt_path: Path, device: torch.device) -> None:
        super().__init__()
        self.device = device
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        self.layer_split = int(meta["layer_split"])
        self.n_think = int(meta.get("num_think_tokens", 0))
        self.lora_rank = int(meta["lora_rank"])
        self.lora_alpha = float(meta["lora_alpha"])
        self.d_model = int(base_model.config.hidden_size)
        self.n_layers = int(base_model.config.num_hidden_layers)
        self.n_heads = int(base_model.config.num_attention_heads)
        self.n_kv_heads = int(base_model.config.num_key_value_heads)
        self.head_dim = int(getattr(base_model.config, "head_dim", self.d_model // self.n_heads))
        self.wasm_emb = tensors["wasm_emb.weight"].to(device=device, dtype=torch.bfloat16)
        self.sig_emb = tensors["sig_emb.weight"].to(device=device, dtype=torch.bfloat16)
        self.wasm_head_w = tensors["wasm_head.weight"].to(device=device, dtype=torch.float32)
        self.wasm_head_b = tensors["wasm_head.bias"].to(device=device, dtype=torch.float32)
        self.emb_scale = tensors["emb_scale"].to(device=device, dtype=torch.bfloat16).reshape(1)
        self.think_emb = (
            tensors["think_emb.weight"].to(device=device, dtype=torch.bfloat16)
            if self.n_think > 0
            else None
        )
        self.loras: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        scale = self.lora_alpha / self.lora_rank
        for k, v in tensors.items():
            if k.startswith("layers.") and k.endswith(".lora_a"):
                parts = k.split(".")
                li, proj = int(parts[1]), parts[3]
                self.loras[(li, proj)] = (
                    v.T.contiguous().to(device=device, dtype=torch.bfloat16),
                    tensors[k[:-1] + "b"].T.contiguous().to(device=device, dtype=torch.bfloat16)
                    * scale,
                )
        self.inner = base_model.model

    def _proj(self, x: torch.Tensor, li: int, proj: str, mod: nn.Module) -> torch.Tensor:
        out = mod(x)
        pair = self.loras.get((li, proj))
        if pair is not None:
            out = out + (x @ pair[0]) @ pair[1]
        return out

    @torch.no_grad()
    def decode_greedy(
        self, h_split: torch.Tensor, sig_id: int, task: dict[str, Any], pool: _ManifoldPool
    ) -> tuple[list[int], dict[str, Any] | None]:
        se = self.sig_emb[sig_id : sig_id + 1].unsqueeze(0) * self.emb_scale
        bos = self.wasm_emb[TYPED_BOS_ID : TYPED_BOS_ID + 1].unsqueeze(0) * self.emb_scale
        parts = [h_split.to(torch.bfloat16), se]
        if self.think_emb is not None:
            parts.append(self.think_emb.unsqueeze(0) * self.emb_scale)
        parts.append(bos)
        x = torch.cat(parts, dim=1)
        t_tot = int(x.shape[1])
        pos = torch.arange(t_tot, device=self.device).unsqueeze(0)
        cos, sin = self.inner.rotary_emb(x, pos)
        cu, su = cos.unsqueeze(1).to(x.dtype), sin.unsqueeze(1).to(x.dtype)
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
        logits = (
            (self.inner.norm(x[:, -1, :]).float() @ self.wasm_head_w.T + self.wasm_head_b)[0]
            .cpu()
            .numpy()
        )
        tok_ids: list[int] = []
        tok_names: list[str] = []
        offset = t_tot
        for _ in range(MAX_SEQ_LEN):
            valid_ids, _ = pool.query_mask(task, tok_names, decode=False)
            if not valid_ids:
                break
            best_id = max(valid_ids, key=lambda vid: float(logits[vid]))
            tok_ids.append(best_id)
            tname = TYPED_VOCAB_NAMES[best_id]
            tok_names.append(tname)
            if tname == "return":
                break
            sx = self.wasm_emb[best_id : best_id + 1].unsqueeze(0) * self.emb_scale
            pos1 = torch.tensor([[offset]], device=self.device)
            c1, s1 = self.inner.rotary_emb(sx, pos1)
            cu1, su1 = c1.unsqueeze(1).to(sx.dtype), s1.unsqueeze(1).to(sx.dtype)
            new_kvs = []
            for idx, li in enumerate(range(self.layer_split, self.n_layers)):
                layer = self.inner.layers[li]
                res = sx
                hn = layer.input_layernorm(sx)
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
                sx = res + self._proj(att, li, "o_proj", attn.o_proj)
                mn = layer.post_attention_layernorm(sx)
                g = F.silu(self._proj(mn, li, "gate_proj", layer.mlp.gate_proj))
                u = self._proj(mn, li, "up_proj", layer.mlp.up_proj)
                sx = sx + self._proj(g * u, li, "down_proj", layer.mlp.down_proj)
            kvs = new_kvs
            offset += 1
            logits = (
                (self.inner.norm(sx[:, 0, :]).float() @ self.wasm_head_w.T + self.wasm_head_b)[0]
                .cpu()
                .numpy()
            )
        _, mod = pool.query_mask(task, tok_names, decode=True)
        return tok_ids, mod


@torch.no_grad()
def _extract_h_split_masked(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    layer_split: int,
) -> torch.Tensor:
    inner = model.model
    x = inner.embed_tokens(input_ids)
    bsz, t_len, _ = x.shape
    ar = torch.arange(t_len, device=x.device)
    causal = ar.unsqueeze(0) <= ar.unsqueeze(1)
    if attention_mask is None:
        pos = ar.unsqueeze(0).expand(bsz, -1)
        allow = causal.unsqueeze(0)
    else:
        valid_k = attention_mask.bool()
        pos = (valid_k.long().cumsum(dim=1) - 1).clamp(min=0)
        allow = (causal.unsqueeze(0) & valid_k.unsqueeze(1)) | torch.eye(
            t_len, dtype=torch.bool, device=x.device
        ).unsqueeze(0)
    mask4 = torch.where(
        allow.unsqueeze(1),
        torch.zeros(1, dtype=x.dtype, device=x.device),
        torch.full((1,), -60000.0, dtype=x.dtype, device=x.device),
    )
    pos_emb = inner.rotary_emb(x, pos)
    for li in range(layer_split):
        out = inner.layers[li](
            x, attention_mask=mask4, position_ids=pos, position_embeddings=pos_emb
        )
        x = out[0] if isinstance(out, tuple) else out
    return x


def _train_text_lora(
    model: Any,
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    *,
    layer_split: int,
    steps: int,
    rank: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    inner = model.model
    wrapped: list[tuple[Any, str, nn.Linear, _LoraLinear]] = []
    params: list[nn.Parameter] = []
    for li in range(layer_split, int(model.config.num_hidden_layers)):
        layer = inner.layers[li]
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(layer.self_attn, pname)
            ll = _LoraLinear(orig, rank=rank, alpha=rank * 2).to(device)
            setattr(layer.self_attn, pname, ll)
            wrapped.append((layer.self_attn, pname, orig, ll))
            params.extend([ll.lora_a, ll.lora_b])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.eval()
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    t0 = time.perf_counter()
    for _ in range(steps):
        batch = [pairs[rng.randrange(len(pairs))] for _ in range(4)]
        fids, labs = [], []
        for p_txt, t_txt in batch:
            pi = tokenizer.encode(p_txt, add_special_tokens=False)[:96]
            ti = [*tokenizer.encode(t_txt, add_special_tokens=False)[:120], tokenizer.eos_token_id]
            fids.append(pi + ti)
            labs.append([-100] * len(pi) + ti)
        ml = max(len(x) for x in fids)
        inp = torch.tensor([x + [pad_id] * (ml - len(x)) for x in fids], device=device)
        att = torch.tensor([[1] * len(x) + [0] * (ml - len(x)) for x in fids], device=device)
        lbl = torch.tensor([x + [-100] * (ml - len(x)) for x in labs], device=device)
        opt.zero_grad(set_to_none=True)
        model(input_ids=inp, attention_mask=att, labels=lbl, use_cache=False).loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    _sync()
    print(
        f"  Trained matched LoRA ({steps} steps, {len(pairs)} pairs) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    saved = {
        f"{id(pa)}:{pn}": (ll.lora_a.detach().clone(), ll.lora_b.detach().clone())
        for pa, pn, _orig, ll in wrapped
    }
    for pa, pn, orig, _ll in wrapped:
        setattr(pa, pn, orig)
    return saved


def _apply_saved_lora(
    model: Any, saved: dict[str, tuple[torch.Tensor, torch.Tensor]], layer_split: int, rank: int
) -> list[tuple[Any, str, nn.Linear]]:
    restores = []
    for li in range(layer_split, int(model.config.num_hidden_layers)):
        layer = model.model.layers[li]
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            key = f"{id(layer.self_attn)}:{pname}"
            if key in saved:
                orig = getattr(layer.self_attn, pname)
                ll = _LoraLinear(orig, rank=rank, alpha=rank * 2).to(orig.weight.device)
                ll.lora_a.data.copy_(saved[key][0])
                ll.lora_b.data.copy_(saved[key][1])
                setattr(layer.self_attn, pname, ll)
                restores.append((layer.self_attn, pname, orig))
    return restores


def _restore_lora(restores: list[tuple[Any, str, nn.Linear]]) -> None:
    for pa, pn, orig in restores:
        setattr(pa, pn, orig)


@torch.no_grad()
def _decode_wasm_text_constrained(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    task: dict[str, Any],
    pool: _ManifoldPool,
    device: torch.device,
) -> tuple[list[str], dict[str, Any] | None, int]:
    inp_ids = tokenizer.encode(prompt_text, add_special_tokens=False)[:96]
    out = model(input_ids=torch.tensor([inp_ids], device=device), use_cache=True)
    past = out.past_key_values
    next_logp = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
    tok_bpe = {
        vid: tokenizer.encode(" " + name, add_special_tokens=False)
        for vid, name in enumerate(TYPED_VOCAB_NAMES)
        if vid >= 2
    }
    names: list[str] = []
    bpe_gen = 0
    for _ in range(48):
        valid_ids, _ = pool.query_mask(task, names, decode=False)
        if not valid_ids:
            break
        active = list(valid_ids)
        pos_in_op = 0
        chosen_vid: int | None = None
        while active:
            allowed: dict[int, list[int]] = {}
            for vid in active:
                seq = tok_bpe[vid]
                if pos_in_op < len(seq):
                    allowed.setdefault(seq[pos_in_op], []).append(vid)
            if not allowed:
                chosen_vid = active[0]
                break
            best_bpe = max(allowed.keys(), key=lambda tid: float(next_logp[tid].item()))
            bpe_gen += 1
            out = model(
                input_ids=torch.tensor([[best_bpe]], device=device),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            next_logp = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
            nxt = allowed[best_bpe]
            pos_in_op += 1
            finished = [vid for vid in nxt if len(tok_bpe[vid]) == pos_in_op]
            longer = [vid for vid in nxt if len(tok_bpe[vid]) > pos_in_op]
            if finished:
                chosen_vid = finished[0]
                break
            active = longer
        if chosen_vid is None:
            break
        tn = TYPED_VOCAB_NAMES[chosen_vid]
        names.append(tn)
        if tn == "return":
            break
    _, mod = pool.query_mask(task, names, decode=True)
    return names, mod, bpe_gen


def _parse_wasm_text_tokens(text: str) -> list[str]:
    toks = re.findall(r"[a-zA-Z0-9_\-]+", text)
    out = [t for t in toks if t in TYPED_NAME_TO_ID and TYPED_NAME_TO_ID[t] >= 2]
    if "return" in out:
        out = out[: out.index("return") + 1]
    return out[:MAX_SEQ_LEN]


@torch.no_grad()
def _run_schema_tool_caller(
    model: Any, tokenizer: Any, prompt: str, expected_answer: str, device: torch.device
) -> tuple[bool, bool, int]:
    sys_p = (
        '<|im_start|>user\nOutput ONLY a single JSON object {"expr": "<python expression>"} '
        f"computing the answer. No explanation.\nRequest: {prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n{"
    )
    ids = tokenizer.encode(sys_p, add_special_tokens=False)[:160]
    gen = model.generate(
        torch.tensor([ids], device=device),
        max_new_tokens=48,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_toks = gen[0, len(ids) :]
    txt = "{" + tokenizer.decode(new_toks, skip_special_tokens=True).strip()
    m = re.search(r"\{.*?\}", txt, flags=re.DOTALL)
    if not m:
        return False, False, len(new_toks)

    def _to(_s: int, _f: Any) -> None:
        raise TimeoutError("schema eval timeout")

    old = signal.signal(signal.SIGALRM, _to)
    try:
        signal.alarm(1)
        obj = json.loads(m.group(0))
        expr = str(obj.get("expr") or "")
        val = _i32(int(eval(expr, {"__builtins__": _SAFE_BUILTINS}, {})))
    except Exception:
        return False, False, len(new_toks)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)

    low = prompt.lower()
    if "in hex" in low or "hexadecimal" in low:
        ans = hex(val & 0xFFFFFFFF)
    elif "true or false" in low:
        ans = "true" if val != 0 else "false"
    elif "json" in low and "even" in low:
        ans = json.dumps({"value": val, "even": (val % 2 == 0)}, separators=(",", ":"))
    else:
        ans = str(val)
    return True, (ans.strip() == expected_answer.strip()), len(new_toks)


def _upload_report(report: dict[str, Any], repo: str, path_in_repo: str) -> None:
    out_path = Path("/tmp/m3_sealed_and_paired_results.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    token = os.environ.get("HF_TOKEN")
    if token and repo:
        try:
            HfApi(token=token).upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=path_in_repo,
                repo_id=repo,
                repo_type="dataset",
                commit_message="Update M3 paired-CI, left-padded concurrency & M2 sealed cohort results",
            )
            print(f"[hf-upload] {repo}/{path_in_repo}", flush=True)
        except Exception as exc:
            print(f"[hf-upload-warn] {exc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="Qwen/Qwen3-4B")
    parser.add_argument("--data-dir", type=Path, default=Path("/vcdata"))
    parser.add_argument("--models-dir", type=Path, default=Path("/vcmodels"))
    parser.add_argument("--lora-steps", type=int, default=450)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--hf-push-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument(
        "--hf-push-path", default="research_v1/m3_sealed_and_paired_qwen3_4b_results.json"
    )
    args = parser.parse_args()

    t_job0 = time.perf_counter()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    manifold_bin = Path("/tmp/manifold")
    shutil.copy2(args.data_dir / "bin" / "manifold-linux-x86_64", manifold_bin)
    manifold_bin.chmod(0o755)
    pool = _ManifoldPool(manifold_bin, n_mask=2, n_exec=2)

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    layer_split = 28

    bundle = json.loads(
        (args.data_dir / "benchmarks" / "eval_bundle_296.json").read_text(encoding="utf-8")
    )
    eval_296: list[dict[str, Any]] = []
    for sk, tasks in bundle["suites"].items():
        for t in tasks:
            tc = dict(t)
            tc["suite"] = sk
            tc["family"] = f"{sk}::{t.get('family', 'default')}"
            eval_296.append(tc)
    eval_136 = [t for t in eval_296 if t["suite"] != "algo_160"]

    # Prepare matched LoRA splits from identical v17_sft_train.jsonl
    v17_rows = [
        json.loads(line)
        for line in (args.data_dir / "v17" / "v17_sft_train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    random.Random(args.seed).shuffle(v17_rows)
    wasm_text_pairs, py_text_pairs = [], []
    for row in v17_rows[:2500]:
        ptypes = list(row.get("param_types") or ["i32"])
        rtype = str(row.get("result_type") or "i32")
        locs = list(row.get("locals") or [])
        has_mem = bool(row.get("has_memory")) or (row.get("memory_pages") is not None)
        cond = _format_sig_header_v1(
            str(row["prompt"]),
            param_types=ptypes,
            result_type=rtype,
            locs=locs,
            has_memory=has_mem,
            helpers=row.get("helpers"),
            imports=row.get("imports"),
        )
        toks = [
            TYPED_VOCAB_NAMES[int(tid)]
            for tid in (row.get("ids") or row.get("tokens") or [])
            if 2 <= int(tid) < len(TYPED_VOCAB_NAMES)
        ]
        if toks:
            wasm_text_pairs.append((f"Macro-IR:\n{cond}\nTokens:", " " + " ".join(toks)))
        if (
            len(py_text_pairs) < 1200
            and not has_mem
            and not row.get("helpers")
            and not row.get("imports")
        ):
            _, mod = pool.query_mask(
                {
                    "param_types": ptypes,
                    "result_type": rtype,
                    "locals": locs,
                    "has_memory": has_mem,
                },
                toks,
                decode=True,
            )
            if mod is not None:
                py_src = pool.decompile_python(mod)
                if py_src and "def run" in py_src:
                    py_text_pairs.append(
                        (
                            f"Write Python function `def run(...)`:\n{cond}\n```python\n",
                            py_src + "\n```",
                        )
                    )

    lora_wasm_w = _train_text_lora(
        model,
        tokenizer,
        wasm_text_pairs,
        layer_split=layer_split,
        steps=args.lora_steps,
        rank=32,
        lr=2e-4,
        seed=args.seed,
        device=device,
    )
    lora_py_w = _train_text_lora(
        model,
        tokenizer,
        py_text_pairs,
        layer_split=layer_split,
        steps=args.lora_steps,
        rank=32,
        lr=2e-4,
        seed=args.seed + 1,
        device=device,
    )

    native_rloo = _NativeHeadEval(model, args.models_dir / "qwen3_4b_exec_rloo.safetensors", device)
    native_sft = _NativeHeadEval(model, args.models_dir / "qwen3_4b_exec_sft.safetensors", device)

    def _eval_arm(arm_name: str, tasks: list[dict[str, Any]]) -> dict[str, Any]:
        restores = []
        if arm_name in ("lora_wasm_text_unconstrained", "lora_wasm_text_constrained"):
            restores = _apply_saved_lora(model, lora_wasm_w, layer_split, 32)
        elif arm_name == "lora_python":
            restores = _apply_saved_lora(model, lora_py_w, layer_split, 32)
        solved_f, valid_f, lats, t_toks, ir_toks, fams = [], [], [], [], [], []
        try:
            for idx, task in enumerate(tasks[:5] + tasks):
                is_w = idx < 5
                cond = _format_sig_header_v1(
                    str(task["prompt"]),
                    param_types=list(task["param_types"]),
                    result_type=str(task["result_type"]),
                    locs=list(task.get("locals") or []),
                    has_memory=bool(task.get("has_memory"))
                    or (task.get("memory_pages") is not None),
                    helpers=task.get("helpers"),
                    imports=task.get("imports"),
                )
                cases = list(task.get("cases") or [])
                _sync()
                t0 = time.perf_counter()
                valid = solved = False
                nt = ni = 0
                if arm_name in ("native_wasm_head_rloo", "native_wasm_head_sft"):
                    head = native_rloo if arm_name == "native_wasm_head_rloo" else native_sft
                    ids = tokenizer.encode(cond, add_special_tokens=False)[:96]
                    h_s = _extract_h_split_masked(
                        model, torch.tensor([ids], device=device), None, layer_split
                    )
                    tids, mod = head.decode_greedy(h_s, int(task.get("sig_id", 2)), task, pool)
                    ni, valid = len(tids), (mod is not None)
                    solved = pool.eval_wasm_cases(mod, cases) if valid else False
                elif arm_name == "lora_wasm_text_constrained":
                    names, mod, nt = _decode_wasm_text_constrained(
                        model, tokenizer, f"Macro-IR:\n{cond}\nTokens:", task, pool, device
                    )
                    ni, valid = len(names), (mod is not None)
                    solved = pool.eval_wasm_cases(mod, cases) if valid else False
                elif arm_name == "lora_wasm_text_unconstrained":
                    p_txt = f"Macro-IR:\n{cond}\nTokens:"
                    ids = tokenizer.encode(p_txt, add_special_tokens=False)[:120]
                    with torch.no_grad():
                        gen = model.generate(
                            torch.tensor([ids], device=device),
                            max_new_tokens=64,
                            do_sample=False,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    new_ids = gen[0, len(ids) :]
                    nt = len(new_ids)
                    names = _parse_wasm_text_tokens(
                        tokenizer.decode(new_ids, skip_special_tokens=True)
                    )
                    ni = len(names)
                    _, mod = pool.query_mask(task, names, decode=True) if names else ([], None)
                    valid = mod is not None
                    solved = pool.eval_wasm_cases(mod, cases) if valid else False
                elif arm_name in ("raw_python", "lora_python"):
                    if arm_name == "lora_python":
                        p_txt = f"Write Python function `def run(...)`:\n{cond}\n```python\n"
                    else:
                        p_txt = (
                            "<|im_start|>user\nWrite ONLY a concise Python function `def run(...)` "
                            f"implementing: {cond}\nReturn the result directly.<|im_end|>\n"
                            "<|im_start|>assistant\n<think>\n\n</think>\n```python\ndef run"
                        )
                    ids = tokenizer.encode(p_txt, add_special_tokens=False)[:160]
                    with torch.no_grad():
                        gen = model.generate(
                            torch.tensor([ids], device=device),
                            max_new_tokens=112,
                            do_sample=False,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    new_ids = gen[0, len(ids) :]
                    nt = len(new_ids)
                    raw_dec = tokenizer.decode(new_ids, skip_special_tokens=True)
                    txt = ("def run" + raw_dec) if arm_name == "raw_python" else raw_dec
                    valid, solved = _eval_python_candidate(txt, cases)
                _sync()
                ms = (time.perf_counter() - t0) * 1000.0
                if not is_w:
                    solved_f.append(solved)
                    valid_f.append(valid)
                    lats.append(ms)
                    t_toks.append(nt)
                    ir_toks.append(ni)
                    fams.append(str(task["family"]))
        finally:
            _restore_lora(restores)
        n_sol = sum(solved_f)
        n_tot = len(solved_f)
        res = {
            "arm": arm_name,
            "solved": n_sol,
            "valid": sum(valid_f),
            "total": n_tot,
            "accuracy_ci95": _family_bootstrap_ci(
                list(zip(fams, [1.0 if s else 0.0 for s in solved_f], strict=True))
            ),
            "p50_ms": _percentile(lats, 0.50),
            "p95_ms": _percentile(lats, 0.95),
            "p99_ms": _percentile(lats, 0.99),
            "mean_text_tokens": round(sum(t_toks) / max(1, n_tot), 2),
            "mean_ir_tokens": round(sum(ir_toks) / max(1, n_tot), 2),
            "_solved": solved_f,
            "_lats": lats,
            "_fams": fams,
        }
        print(
            f"  [M3 136] {arm_name:28s} {n_sol:3d}/{n_tot} valid={sum(valid_f):3d} "
            f"p50={res['p50_ms']:6.2f}ms p95={res['p95_ms']:6.2f}ms",
            flush=True,
        )
        return res

    arm_order = [
        "native_wasm_head_rloo",
        "native_wasm_head_sft",
        "lora_wasm_text_constrained",
        "lora_wasm_text_unconstrained",
        "lora_python",
        "raw_python",
    ]
    random.Random(args.seed).shuffle(arm_order)
    arms_136 = {arm: _eval_arm(arm, eval_136) for arm in arm_order}
    nat = arms_136["native_wasm_head_rloo"]
    paired_vs_native: dict[str, Any] = {}
    for arm, r in arms_136.items():
        if arm == "native_wasm_head_rloo":
            continue
        acc_d = _paired_acc_delta_ci(nat["_fams"], nat["_solved"], r["_solved"])
        lat_r = _paired_latency_ratio_ci(r["_lats"], nat["_lats"])
        mcn = _mcnemar_exact(nat["_solved"], r["_solved"])
        paired_vs_native[arm] = {
            "acc_delta_native_minus_baseline_pp": acc_d,
            "latency_ratio_baseline_over_native": lat_r,
            "mcnemar": mcn,
            "p95_no_regression": nat["p95_ms"] <= r["p95_ms"],
            "passes_m3_claim_threshold": (
                acc_d["ci95_low_pp"] > -2.0
                and lat_r["ci95_low"] > 1.5
                and nat["p95_ms"] <= r["p95_ms"]
            ),
        }

    # Left-padded concurrency 1 / 4 / 16 (zero right-padding warnings!)
    conc_results: dict[str, Any] = {}
    sample_prompts = [
        _format_sig_header_v1(
            str(t["prompt"]),
            param_types=list(t["param_types"]),
            result_type=str(t["result_type"]),
            locs=list(t.get("locals") or []),
            has_memory=bool(t.get("has_memory")),
        )
        for t in eval_296[:32]
    ]
    for bsz in (1, 4, 16):
        n_batches = 32 // bsz
        _sync()
        t0 = time.perf_counter()
        for bi in range(n_batches):
            chunk = sample_prompts[bi * bsz : (bi + 1) * bsz]
            enc = tokenizer(
                chunk, padding=True, truncation=True, max_length=96, return_tensors="pt"
            ).to(device)
            h_b = _extract_h_split_masked(
                model, enc["input_ids"], enc["attention_mask"], layer_split
            )
            for j in range(bsz):
                t_obj = eval_296[bi * bsz + j]
                valid_len = int(enc["attention_mask"][j].sum().item())
                native_rloo.decode_greedy(
                    h_b[j : j + 1, -valid_len:, :], int(t_obj.get("sig_id", 2)), t_obj, pool
                )
        _sync()
        nat_s = time.perf_counter() - t0

        _sync()
        t1 = time.perf_counter()
        with torch.no_grad():
            for bi in range(n_batches):
                chunk = [
                    f"Macro-IR:\n{p}\nTokens:" for p in sample_prompts[bi * bsz : (bi + 1) * bsz]
                ]
                enc = tokenizer(
                    chunk, padding=True, truncation=True, max_length=120, return_tensors="pt"
                ).to(device)
                model.generate(
                    **enc, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.eos_token_id
                )
        _sync()
        txt_s = time.perf_counter() - t1
        conc_results[f"concurrency_{bsz}"] = {
            "padding_side": tokenizer.padding_side,
            "native_req_per_sec": round(32.0 / max(1e-6, nat_s), 3),
            "text_gen_req_per_sec": round(32.0 / max(1e-6, txt_s), 3),
            "throughput_ratio_native_over_text": round(txt_s / max(1e-6, nat_s), 3),
            "native_total_s": round(nat_s, 3),
            "text_total_s": round(txt_s, 3),
        }
        print(
            f"  [Left-Pad Concurrency {bsz:2d}] native={conc_results[f'concurrency_{bsz}']['native_req_per_sec']} vs "
            f"text={conc_results[f'concurrency_{bsz}']['text_gen_req_per_sec']} "
            f"({conc_results[f'concurrency_{bsz}']['throughput_ratio_native_over_text']}x)",
            flush=True,
        )

    report: dict[str, Any] = {
        "protocol_version": "research_v1",
        "milestone": "M3_paired_cis_left_padded_and_sealed_cohorts",
        "backbone": args.backbone,
        "precision": "bf16",
        "gpu": torch.cuda.get_device_name(0),
        "padding_side": "left",
        "warmup_requests_excluded": 5,
        "randomized_arm_order": arm_order,
        "seed": args.seed,
        "lora_train_steps": args.lora_steps,
        "executable_bench_136_paired_1shot_greedy": {
            k: {ak: av for ak, av in v.items() if not ak.startswith("_")}
            for k, v in arms_136.items()
        },
        "paired_vs_native_rloo_136": paired_vs_native,
        "cuda_concurrency_sweep_left_padded": conc_results,
        "sealed_cohorts_m2_prompt_only": {},
        "wall_seconds": round(time.perf_counter() - t_job0, 2),
    }
    _upload_report(report, args.hf_push_repo, args.hf_push_path)

    # Stage 2: Leak-free prompt_only M2 Sealed Cohorts 1 & 2 (ZERO peeking at hidden_cases or loop_depth!)
    for cid in (1, 2):
        cname = f"sealed_cohort_{cid}"
        cdir = args.data_dir / "research_v1" / f"sealed_600_cohort_{cid}"
        pmap = {
            str(json.loads(line)["request_id"]): str(json.loads(line)["prompt"])
            for line in (cdir / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        ctasks = []
        for line in (cdir / "targets.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            if not t.get("is_compute", True):
                continue
            raw_p = pmap[str(t["request_id"])]
            # STRICTLY prompt_only interface inference!
            iface = infer_interface_from_prompt(raw_p)
            ctasks.append(
                {
                    "raw_prompt": raw_p,
                    "iface": iface,
                    "task_spec": {
                        "param_types": iface.param_types,
                        "result_type": iface.result_type,
                        "locals": iface.locs,
                        "has_memory": iface.has_memory,
                        "sig_id": iface.sig_id,
                    },
                    "cases": t["hidden_cases"],
                    "expected_answer": str(t["expected_answer"]),
                    "family": str(t["family"]),
                    "stratum": str(t.get("stratum", "unknown")),
                }
            )
        print(
            f"Evaluating leak-free prompt_only {cname} ({len(ctasks)} compute tasks)...", flush=True
        )
        nat_strict, nat_ans, nat_lat, det_sup, det_ok, fams_c = [], [], [], [], [], []
        by_stratum: dict[str, dict[str, int]] = defaultdict(
            lambda: {"native_strict": 0, "native_ans": 0, "det": 0, "total": 0}
        )
        for item in ctasks:
            iface = item["iface"]
            cond = _format_sig_header_v1(
                iface.spec_prompt,
                param_types=iface.param_types,
                result_type=iface.result_type,
                locs=iface.locs,
                has_memory=iface.has_memory,
            )
            _sync()
            t0 = time.perf_counter()
            ids = tokenizer.encode(cond, add_special_tokens=False)[:96]
            h_s = _extract_h_split_masked(
                model, torch.tensor([ids], device=device), None, layer_split
            )
            _, mod = native_rloo.decode_greedy(h_s, iface.sig_id, item["task_spec"], pool)
            run_out = pool.run_single(mod, iface.typed_args, memory_hex=iface.memory_hex)
            _sync()
            nat_lat.append((time.perf_counter() - t0) * 1000.0)
            raw_ans_ok = False
            if run_out.get("ok") and not run_out.get("trapped"):
                gv = (run_out.get("result_scalar") or {}).get("value")
                if gv is not None:
                    raw_ans_ok = (
                        _format_live_result(int(gv), iface.output_format).strip().lower()
                        == item["expected_answer"].strip().lower()
                    )
            hid_ok = pool.eval_wasm_cases(mod, item["cases"]) if mod is not None else False
            strict_ok = raw_ans_ok and hid_ok
            nat_strict.append(strict_ok)
            nat_ans.append(raw_ans_ok)
            sup, ok_d = _deterministic_calc_eval(item["raw_prompt"], item["expected_answer"])
            det_sup.append(sup)
            det_ok.append(ok_d)
            fams_c.append(item["family"])
            st = by_stratum[item["stratum"]]
            st["total"] += 1
            st["native_strict"] += int(strict_ok)
            st["native_ans"] += int(raw_ans_ok)
            st["det"] += int(ok_d)

        # Stratified 60-task paired slice (1 per family)
        seen_f: set[str] = set()
        slice_idx: list[int] = []
        for i, item in enumerate(ctasks):
            if item["family"] not in seen_f:
                seen_f.add(item["family"])
                slice_idx.append(i)
            if len(slice_idx) >= 60:
                break

        cwasm_f, cwasm_lat = [], []
        restores_c = _apply_saved_lora(model, lora_wasm_w, layer_split, 32)
        try:
            for si in slice_idx:
                item = ctasks[si]
                iface = item["iface"]
                cond = _format_sig_header_v1(
                    iface.spec_prompt,
                    param_types=iface.param_types,
                    result_type=iface.result_type,
                    locs=iface.locs,
                    has_memory=iface.has_memory,
                )
                _sync()
                t0 = time.perf_counter()
                _, mod_c, _ = _decode_wasm_text_constrained(
                    model, tokenizer, f"Macro-IR:\n{cond}\nTokens:", item["task_spec"], pool, device
                )
                ok_c = pool.eval_wasm_cases(mod_c, item["cases"]) if mod_c is not None else False
                _sync()
                cwasm_lat.append((time.perf_counter() - t0) * 1000.0)
                cwasm_f.append(ok_c)
        finally:
            _restore_lora(restores_c)

        tool_f, tool_lat = [], []
        py_f, py_lat = [], []
        for si in slice_idx:
            item = ctasks[si]
            _sync()
            t0 = time.perf_counter()
            _, ok_tool, _ = _run_schema_tool_caller(
                model, tokenizer, item["raw_prompt"], item["expected_answer"], device
            )
            _sync()
            tool_lat.append((time.perf_counter() - t0) * 1000.0)
            tool_f.append(ok_tool)

            p_py = (
                "<|im_start|>user\nWrite ONLY a zero-argument Python function `def run():` "
                f"that computes and returns the exact answer for: {item['raw_prompt']}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n```python\ndef run():"
            )
            ids_py = tokenizer.encode(p_py, add_special_tokens=False)[:160]
            _sync()
            t1 = time.perf_counter()
            with torch.no_grad():
                gen_py = model.generate(
                    torch.tensor([ids_py], device=device),
                    max_new_tokens=96,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            txt_py = "def run():" + tokenizer.decode(
                gen_py[0, len(ids_py) :], skip_special_tokens=True
            )
            _, ok_py = _eval_concrete_python(
                txt_py, item["iface"].output_format, item["expected_answer"]
            )
            _sync()
            py_lat.append((time.perf_counter() - t1) * 1000.0)
            py_f.append(ok_py)

        nat_sl_strict = [nat_strict[si] for si in slice_idx]
        nat_sl_ans = [nat_ans[si] for si in slice_idx]
        nat_sl_lat = [nat_lat[si] for si in slice_idx]
        fams_sl = [fams_c[si] for si in slice_idx]
        report["sealed_cohorts_m2_prompt_only"][cname] = {
            "total_compute_tasks": len(ctasks),
            "native_rloo_full_500": {
                "strict_solved": sum(nat_strict),
                "answer_exact": sum(nat_ans),
                "strict_ci95": _family_bootstrap_ci(
                    list(zip(fams_c, [1.0 if x else 0.0 for x in nat_strict], strict=True))
                ),
                "answer_ci95": _family_bootstrap_ci(
                    list(zip(fams_c, [1.0 if x else 0.0 for x in nat_ans], strict=True))
                ),
                "p50_ms": _percentile(nat_lat, 0.50),
                "p95_ms": _percentile(nat_lat, 0.95),
                "by_stratum": dict(by_stratum),
            },
            "deterministic_calc_full_500": {
                "supported_tasks": sum(det_sup),
                "solved_full": sum(det_ok),
                "native_ans_on_det_supported": sum(
                    1 for s, n in zip(det_sup, nat_ans, strict=True) if s and n
                ),
            },
            "paired_60_slice_1_per_family": {
                "n_tasks": len(slice_idx),
                "native_rloo_strict_solved": sum(nat_sl_strict),
                "native_rloo_ans_solved": sum(nat_sl_ans),
                "native_rloo_p50_ms": _percentile(nat_sl_lat, 0.50),
                "raw_python_solved": sum(py_f),
                "raw_python_p50_ms": _percentile(py_lat, 0.50),
                "lora_wasm_constrained_solved": sum(cwasm_f),
                "lora_wasm_constrained_p50_ms": _percentile(cwasm_lat, 0.50),
                "schema_tool_caller_solved": sum(tool_f),
                "schema_tool_caller_p50_ms": _percentile(tool_lat, 0.50),
                "native_strict_vs_cwasm_delta_pp": _paired_acc_delta_ci(
                    fams_sl, nat_sl_strict, cwasm_f
                ),
                "native_vs_cwasm_latency_ratio": _paired_latency_ratio_ci(cwasm_lat, nat_sl_lat),
                "native_ans_vs_tool_delta_pp": _paired_acc_delta_ci(fams_sl, nat_sl_ans, tool_f),
                "native_vs_tool_latency_ratio": _paired_latency_ratio_ci(tool_lat, nat_sl_lat),
                "native_ans_vs_raw_py_delta_pp": _paired_acc_delta_ci(fams_sl, nat_sl_ans, py_f),
                "native_vs_raw_py_latency_ratio": _paired_latency_ratio_ci(py_lat, nat_sl_lat),
            },
        }
        print(
            f"  [{cname}] native strict={sum(nat_strict)}/500 ans={sum(nat_ans)}/500 | "
            f"det={sum(det_ok)}/500 (sup={sum(det_sup)}) | slice60: nat_ans={sum(nat_sl_ans)} "
            f"py={sum(py_f)} cwasm={sum(cwasm_f)} tool={sum(tool_f)}",
            flush=True,
        )
        report["wall_seconds"] = round(time.perf_counter() - t_job0, 2)
        _upload_report(report, args.hf_push_repo, args.hf_push_path)

    pool.close()
    print(f"Completed P3 M3 sealed+paired run in {report['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
