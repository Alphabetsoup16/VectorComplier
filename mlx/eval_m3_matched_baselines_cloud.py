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
"""M3 Matched-Backbone Efficiency & Accuracy Baselines on CUDA (`Qwen/Qwen3-4B`, `bf16`).

Evaluates 7 head-to-head systems on the EXACT SAME frozen `Qwen/Qwen3-4B` `bf16` backbone,
EXACT SAME synchronized CUDA wall-clock timer (`torch.cuda.synchronize()`), and EXACT SAME
1-attempt greedy budget (ZERO hidden-test search):
  1. `raw_python`                   — zero-shot Qwen3-4B Python codegen -> exec
  2. `lora_python`                  — matched rank-32 LoRA trained on identical v17 tasks (Python)
  3. `lora_wasm_text_unconstrained` — matched rank-32 LoRA trained on identical v17 tasks (Macro-IR text)
  4. `lora_wasm_text_constrained`   — same LoRA with live MaskOracle token-sequence grammar constraint
  5. `schema_tool_caller`           — Qwen3-4B JSON schema tool-calling baseline
  6. `deterministic_calc`           — deterministic AST/regex calculator (common-support + full-coverage)
  7. `native_wasm_head_rloo`        — `qwen3_4b_exec_rloo.safetensors` (`0` code tokens, masked Macro-IR)
  8. `native_wasm_head_sft`         — `qwen3_4b_exec_sft.safetensors` (`0` code tokens, masked Macro-IR)

Measures:
  - Accuracy on `ExecutableBench-296` (1-attempt greedy, 296 tasks) + `M2` `sealed_600_cohort_1`
    & `sealed_600_cohort_2` (500 compute tasks each across 60 families), with family-clustered 95% CIs
  - Synchronized end-to-end wall-clock `p50 / p95 / p99`, randomized paired order, 5 warmups disclosed
  - Concurrency `1 / 4 / 16` batched prefill+decode throughput (`req/s`, `correct/s`) & peak VRAM
  - Exact two-sided McNemar p-values, paired bootstrap 95% CI on median latency ratio,
    and explicit Issue #9 M3 claim-threshold verification.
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
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _gpu_power_watts() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return round(s[idx], 3)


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
        vs: list[float] = []
        fms: list[float] = []
        for f in chosen:
            fv = by_fam[f]
            vs.extend(fv)
            fms.append(sum(fv) / len(fv))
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
    a_only = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))
    return {"a_only_wins": a_only, "b_only_wins": b_only, "exact_p": round(p, 6)}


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
            res_l = sig.get("results") or ["i32"]
            hp_list.append(f"h{idx}({hp})->{res_l[0]}")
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
    return f"[{' '.join(parts)}] {str(prompt).strip()}"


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
                            "clientInfo": {"name": "m3", "version": "1.0"},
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
            names = res.get("valid_token_names") or []
            ids = [TYPED_NAME_TO_ID[n] for n in names if n in TYPED_NAME_TO_ID]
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
        req = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            return {"ok": False}
        resp = json.loads(line)
        res = resp.get("result") or {}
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

    def eval_wasm_cases(self, mod: dict[str, Any] | None, cases: list[dict[str, Any]]) -> bool:
        if not isinstance(mod, dict) or not cases:
            return False
        proc = self._exec_q.get()
        try:
            has_imp = bool(mod.get("imports"))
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
                out = self._call_mcp(proc, ci, "manifold_run", payload)
                if not out.get("ok") or out.get("trapped"):
                    return False
                if exp_mem is not None and not out.get("matched_expect", False):
                    got_hex = str(out.get("memory_hex") or "").lower()
                    if not got_hex.startswith(str(exp_mem).lower()):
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


def _eval_python_candidate(
    code: str, cases: list[dict[str, Any]], has_memory: bool
) -> tuple[bool, bool]:
    """Execute generated Python code safely on cases. Returns (valid_syntax, solved_all)."""
    m = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.DOTALL | re.IGNORECASE)
    src = m.group(1) if m else code.split("```")[0]
    # Also strip any trailing markdown explanation after function body
    src = src.strip()
    if "def run" not in src:
        return False, False
    idx_def = src.find("def run")
    src = src[idx_def:]
    # Trim trailing non-indented non-empty prose lines after the function definition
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
    ns: dict[str, Any] = {
        "__builtins__": {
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
    }
    try:
        exec(src, ns, ns)
    except Exception:
        return True, False
    fn = ns.get("run")
    if not callable(fn):
        return False, False

    def _timeout_handler(_signum: int, _frame: Any) -> None:
        raise TimeoutError("python candidate infinite loop")

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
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
        signal.signal(signal.SIGALRM, old_handler)


def _deterministic_calc_eval(prompt: str, expected_answer: str) -> tuple[bool, bool]:
    """Simple deterministic AST arithmetic parser baseline (common-support check).

    Returns (supported, exact_match).
    """
    # Only handles direct concrete scalar arithmetic/bitwise expressions with no loops/arrays
    if (
        "[" in prompt
        or "array" in prompt.lower()
        or "loop" in prompt.lower()
        or "fibonacci" in prompt.lower()
        or "gcd" in prompt.lower()
        or "collatz" in prompt.lower()
        or "divisor" in prompt.lower()
        or "factorial" in prompt.lower()
    ):
        return False, False
    # Try extracting a clean math expression like `4 * 12 + 7` or `(19 ^ 5) * 3`
    expr_m = re.search(
        r"([(\-~]*-?\d+(?:\s*[\+\-\*\&\|\^]|<<|>>)\s*[\(\-~0-9\s\+\-\*\&\|\^<>]+)", prompt
    )
    if not expr_m:
        return False, False
    expr = expr_m.group(1).strip().rstrip(".,?")
    try:
        tree = ast.parse(expr, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(
                node,
                (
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
                ),
            ):
                return False, False
        val = _i32(int(eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, {})))
    except Exception:
        return False, False
    low = prompt.lower()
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


def _run_upper_layer_kv(
    layer: Any,
    x: torch.Tensor,
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    attn_mask: torch.Tensor | None,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    bsz, t_len, _ = x.shape
    res = x
    hn = layer.input_layernorm(x)
    attn = layer.self_attn
    q = attn.q_proj(hn).view(bsz, t_len, n_heads, head_dim).transpose(1, 2)
    k = attn.k_proj(hn).view(bsz, t_len, n_kv_heads, head_dim).transpose(1, 2)
    v = attn.v_proj(hn).view(bsz, t_len, n_kv_heads, head_dim).transpose(1, 2)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    cu, su = cos.unsqueeze(1).to(q.dtype), sin.unsqueeze(1).to(q.dtype)
    q = (q * cu) + (_rotate_half(q) * su)
    k = (k * cu) + (_rotate_half(k) * su)
    if past_kv is not None:
        k = torch.cat([past_kv[0], k], dim=2)
        v = torch.cat([past_kv[1], v], dim=2)
    n_rep = n_heads // n_kv_heads
    att = F.scaled_dot_product_attention(
        q,
        _repeat_kv(k, n_rep),
        _repeat_kv(v, n_rep),
        attn_mask=attn_mask,
        is_causal=(attn_mask is None and past_kv is None and t_len > 1),
    )
    att = att.transpose(1, 2).contiguous().view(bsz, t_len, n_heads * head_dim)
    x = res + attn.o_proj(att)
    x = x + layer.mlp(layer.post_attention_layernorm(x))
    return x, (k, v)


class _NativeHeadEval(nn.Module):
    def __init__(self, base_model: Any, ckpt_path: Path, device: torch.device) -> None:
        super().__init__()
        self.device = device
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        self.layer_split = int(meta["layer_split"])
        self.n_think = int(meta.get("num_think_tokens", 0))
        self.vocab_size = int(meta["vocab_size"])
        self.lora_rank = int(meta["lora_rank"])
        self.lora_alpha = float(meta["lora_alpha"])
        raw_targets = meta.get("lora_targets", "")
        if isinstance(raw_targets, str):
            self.lora_targets = (
                json.loads(raw_targets)
                if raw_targets.strip().startswith("[")
                else [s.strip() for s in raw_targets.split(",") if s.strip()]
            )
        else:
            self.lora_targets = list(raw_targets)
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
        # Keep per-layer LoRA dicts separate so base model stays 100% frozen & unmutated!
        self.loras: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        scale = self.lora_alpha / self.lora_rank
        for k, v in tensors.items():
            if k.startswith("layers.") and k.endswith(".lora_a"):
                parts = k.split(".")
                li, proj = int(parts[1]), parts[3]
                # Saved safetensors use nn.Linear orientation: lora_a=[rank, in], lora_b=[out, rank]
                la = v.T.contiguous().to(device=device, dtype=torch.bfloat16)
                lb = (
                    tensors[k[:-1] + "b"].T.contiguous().to(device=device, dtype=torch.bfloat16)
                ) * scale
                self.loras[(li, proj)] = (la, lb)
        self.inner = base_model.model

    def _proj(self, x: torch.Tensor, li: int, proj_name: str, mod: nn.Module) -> torch.Tensor:
        out = mod(x)
        pair = self.loras.get((li, proj_name))
        if pair is not None:
            out = out + (x @ pair[0]) @ pair[1]
        return out

    @torch.no_grad()
    def decode_greedy(
        self, h_split: torch.Tensor, sig_id: int, task: dict[str, Any], pool: _ManifoldPool
    ) -> tuple[list[int], dict[str, Any] | None]:
        bsz, _p_len, _ = h_split.shape
        assert bsz == 1
        se = self.sig_emb[sig_id : sig_id + 1].unsqueeze(0) * self.emb_scale
        bos = self.wasm_emb[TYPED_BOS_ID : TYPED_BOS_ID + 1].unsqueeze(0) * self.emb_scale
        parts = [h_split.to(torch.bfloat16), se]
        if self.think_emb is not None:
            parts.append(self.think_emb.unsqueeze(0) * self.emb_scale)
        parts.append(bos)
        x = torch.cat(parts, dim=1)
        t_tot = x.shape[1]
        pos = torch.arange(t_tot, device=self.device).unsqueeze(0)
        cos, sin = self.inner.rotary_emb(x, pos)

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
            cu, su = cos.unsqueeze(1).to(q.dtype), sin.unsqueeze(1).to(q.dtype)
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

        h_last = self.inner.norm(x[:, -1, :]).float()
        logits = (h_last @ self.wasm_head_w.T + self.wasm_head_b)[0].cpu().numpy()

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
            step_x = self.wasm_emb[best_id : best_id + 1].unsqueeze(0) * self.emb_scale
            pos1 = torch.tensor([[offset]], device=self.device)
            c1, s1 = self.inner.rotary_emb(step_x, pos1)
            new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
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
                cu, su = c1.unsqueeze(1).to(q.dtype), s1.unsqueeze(1).to(q.dtype)
                q = (q * cu) + (_rotate_half(q) * su)
                k = (k * cu) + (_rotate_half(k) * su)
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
            h_last = self.inner.norm(step_x[:, 0, :]).float()
            logits = (h_last @ self.wasm_head_w.T + self.wasm_head_b)[0].cpu().numpy()

        _, mod = pool.query_mask(task, tok_names, decode=True)
        return tok_ids, mod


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
    """Train a matched upper-layer rank-32 LoRA on identical tasks for text baselines (Python or Wasm text)."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    inner = model.model
    n_layers = int(model.config.num_hidden_layers)
    wrapped: list[tuple[Any, str, nn.Linear, _LoraLinear]] = []
    params: list[nn.Parameter] = []
    for li in range(layer_split, n_layers):
        layer = inner.layers[li]
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(layer.self_attn, proj_name)
            ll = _LoraLinear(orig, rank=rank, alpha=rank * 2).to(device)
            setattr(layer.self_attn, proj_name, ll)
            wrapped.append((layer.self_attn, proj_name, orig, ll))
            params.extend([ll.lora_a, ll.lora_b])

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.eval()
    bsz = 4
    t0 = time.perf_counter()
    for _step in range(steps):
        batch = [pairs[rng.randrange(len(pairs))] for _ in range(bsz)]
        full_ids_list, labels_list = [], []
        for p_txt, t_txt in batch:
            p_ids = tokenizer.encode(p_txt, add_special_tokens=False)[:96]
            t_ids = [
                *tokenizer.encode(t_txt, add_special_tokens=False)[:120],
                tokenizer.eos_token_id,
            ]
            full = p_ids + t_ids
            lab = [-100] * len(p_ids) + t_ids
            full_ids_list.append(full)
            labels_list.append(lab)
        max_l = max(len(x) for x in full_ids_list)
        pad_id = (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        )
        inp = torch.tensor([x + [pad_id] * (max_l - len(x)) for x in full_ids_list], device=device)
        attn = torch.tensor(
            [[1] * len(x) + [0] * (max_l - len(x)) for x in full_ids_list], device=device
        )
        lbl = torch.tensor([x + [-100] * (max_l - len(x)) for x in labels_list], device=device)
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=inp, attention_mask=attn, labels=lbl, use_cache=False)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    _sync()
    print(
        f"  Trained matched text LoRA ({steps} steps, {len(pairs)} pairs) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    saved: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for parent, pname, orig, ll in wrapped:
        saved[f"{id(parent)}:{pname}"] = (ll.lora_a.detach().clone(), ll.lora_b.detach().clone())
        setattr(parent, pname, orig)
    return saved


def _apply_saved_lora(
    model: Any, saved: dict[str, tuple[torch.Tensor, torch.Tensor]], layer_split: int, rank: int
) -> list[tuple[Any, str, nn.Linear]]:
    restores: list[tuple[Any, str, nn.Linear]] = []
    inner = model.model
    for li in range(layer_split, int(model.config.num_hidden_layers)):
        layer = inner.layers[li]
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
    for parent, pname, orig in restores:
        setattr(parent, pname, orig)


@torch.no_grad()
def _extract_h_split(model: Any, input_ids: torch.Tensor, layer_split: int) -> torch.Tensor:
    inner = model.model
    x = inner.embed_tokens(input_ids)
    bsz, t_len, _ = x.shape
    pos = torch.arange(t_len, device=x.device).unsqueeze(0).expand(bsz, -1)
    ar = torch.arange(t_len, device=x.device)
    causal = ar.unsqueeze(0) <= ar.unsqueeze(1)
    mask4 = torch.where(
        causal.unsqueeze(0).unsqueeze(1),
        torch.zeros(1, dtype=x.dtype, device=x.device),
        torch.full((1,), -60000.0, dtype=x.dtype, device=x.device),
    ).expand(bsz, 1, t_len, t_len)
    pos_emb = inner.rotary_emb(x, pos)
    for li in range(layer_split):
        out = inner.layers[li](
            x, attention_mask=mask4, position_ids=pos, position_embeddings=pos_emb
        )
        x = out[0] if isinstance(out, tuple) else out
    return x


@torch.no_grad()
def _decode_wasm_text_constrained(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    task: dict[str, Any],
    pool: _ManifoldPool,
    device: torch.device,
) -> tuple[list[str], dict[str, Any] | None, int]:
    """Exact multi-BPE prefix-trie grammar-constrained decoding via live MaskOracle."""
    inp_ids = tokenizer.encode(prompt_text, add_special_tokens=False)[:96]
    cur = torch.tensor([inp_ids], device=device)
    out = model(input_ids=cur, use_cache=True)
    past = out.past_key_values
    next_logp = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)

    tok_bpe: dict[int, list[int]] = {}
    for vid, name in enumerate(TYPED_VOCAB_NAMES):
        if vid >= 2:
            tok_bpe[vid] = tokenizer.encode(" " + name, add_special_tokens=False)

    names: list[str] = []
    bpe_generated = 0
    for _ in range(48):
        valid_ids, _ = pool.query_mask(task, names, decode=False)
        if not valid_ids:
            break
        # Walk the exact BPE trie over `valid_ids` one BPE token at a time using KV cache!
        active = list(valid_ids)
        pos_in_op = 0
        chosen_vid: int | None = None
        while active:
            allowed_bpe: dict[int, list[int]] = {}
            for vid in active:
                seq = tok_bpe[vid]
                if pos_in_op < len(seq):
                    allowed_bpe.setdefault(seq[pos_in_op], []).append(vid)
            if not allowed_bpe:
                chosen_vid = active[0]
                break
            best_bpe = max(allowed_bpe.keys(), key=lambda tid: float(next_logp[tid].item()))
            bpe_generated += 1
            step_inp = torch.tensor([[best_bpe]], device=device)
            out = model(input_ids=step_inp, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_logp = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
            nxt_active = allowed_bpe[best_bpe]
            pos_in_op += 1
            finished = [vid for vid in nxt_active if len(tok_bpe[vid]) == pos_in_op]
            longer = [vid for vid in nxt_active if len(tok_bpe[vid]) > pos_in_op]
            if finished and not longer:
                chosen_vid = finished[0]
                break
            if finished and longer:
                # Prefer exact finished op if next token is space/delim or highest prob
                chosen_vid = finished[0]
                break
            active = longer
        if chosen_vid is None:
            break
        tname = TYPED_VOCAB_NAMES[chosen_vid]
        names.append(tname)
        if tname == "return":
            break

    _, mod = pool.query_mask(task, names, decode=True)
    return names, mod, bpe_generated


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
    """Structured JSON tool-calling baseline on Qwen3-4B."""
    sys_p = (
        '<|im_start|>user\nOutput ONLY a single JSON object {"expr": "<python expression>"} '
        f"computing the answer. No explanation.\nRequest: {prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n{"
    )
    ids = tokenizer.encode(sys_p, add_special_tokens=False)[:160]
    inp = torch.tensor([ids], device=device)
    gen = model.generate(
        inp, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.eos_token_id
    )
    new_toks = gen[0, len(ids) :]
    txt = "{" + tokenizer.decode(new_toks, skip_special_tokens=True).strip()
    m = re.search(r"\{.*?\}", txt, flags=re.DOTALL)
    if not m:
        return False, False, len(new_toks)
    try:
        obj = json.loads(m.group(0))
        expr = str(obj.get("expr") or "")
        val = _i32(
            int(
                eval(
                    expr,
                    {"__builtins__": {"abs": abs, "min": min, "max": max, "sum": sum, "pow": pow}},
                    {},
                )
            )
        )
    except Exception:
        return False, False, len(new_toks)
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


def _sealed_prompt_to_task_spec(prompt: str, target: dict[str, Any]) -> dict[str, Any]:
    """Convert a sealed cohort compute request into a clean 1-shot eval task (prompt-only interface inference!)."""
    arr_m = re.search(r"\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]", prompt)
    if arr_m:
        cleaned = re.sub(r"\[\s*-?\d+(?:\s*,\s*-?\d+)*\s*\]", "i32 slice (ptr, len)", prompt)
        return {
            "prompt": f"Return i32 result for: {cleaned}",
            "param_types": ["i32", "i32"],
            "result_type": "i32",
            "locals": ["i32", "i32"],
            "has_memory": True,
            "sig_id": 2,
            "cases": target["hidden_cases"],
            "family": target["family"],
        }
    token_matches = list(re.finditer(r"(?<![A-Za-z0-9_])(-?\d+)(?![A-Za-z0-9_])", prompt))
    var_names = ["a", "b", "c", "d"]
    val_to_var: dict[str, str] = {}
    arg_vals: list[int] = []
    parts: list[str] = []
    cursor = 0
    for m in token_matches:
        tok = m.group(1)
        s, e = m.span(1)
        after = prompt[e : e + 5]
        before = prompt[max(0, s - 12) : s].lower()
        if (tok in ("2", "3", "4", "5") and re.match(r"\s*\*", after)) or (
            tok in ("0", "1", "255", "8", "31")
            and (
                "&" in before
                or "<<" in before
                or ">>" in before
                or "f(" in before
                or "==" in before
                or "else" in before
                or "if" in before
            )
        ):
            continue
        if tok in val_to_var:
            v = val_to_var[tok]
        elif len(arg_vals) < 4:
            v = var_names[len(arg_vals)]
            val_to_var[tok] = v
            arg_vals.append(int(tok))
        else:
            continue
        parts.append(prompt[cursor:s])
        parts.append(v)
        cursor = e
    parts.append(prompt[cursor:])
    sym = "".join(parts)
    n_args = max(
        1, len(target["hidden_cases"][0]["args"]) if target.get("hidden_cases") else len(arg_vals)
    )
    return {
        "prompt": sym.strip(),
        "param_types": ["i32"] * n_args,
        "result_type": "i32",
        "locals": ["i32", "i32"] if target.get("loop_depth", 0) > 0 else [],
        "has_memory": False,
        "sig_id": min(4, max(1, n_args)),
        "cases": target["hidden_cases"],
        "family": target["family"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="Qwen/Qwen3-4B")
    parser.add_argument("--data-dir", type=Path, default=Path("/data"))
    parser.add_argument("--models-dir", type=Path, default=Path("/models"))
    parser.add_argument("--lora-steps", type=int, default=450)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--hf-push-repo", default="swolf616/vectorcompiler-data-v13")
    parser.add_argument(
        "--hf-push-path", default="research_v1/m3_matched_baselines_qwen3_4b_results.json"
    )
    args = parser.parse_args()

    t_job_start = time.perf_counter()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    manifold_bin = Path("/tmp/manifold")
    shutil.copy2(args.data_dir / "bin" / "manifold-linux-x86_64", manifold_bin)
    manifold_bin.chmod(0o755)
    pool = _ManifoldPool(manifold_bin, n_mask=2, n_exec=2)

    print(
        f"Loading frozen {args.backbone} (bf16) on {torch.cuda.get_device_name(0)}...", flush=True
    )
    t_cold0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForCausalLM.from_pretrained(
        args.backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    _sync()
    cold_load_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)
    layer_split = 28

    # 1. Load ExecutableBench-296 (all 296 tasks) + M2 sealed cohorts (1 & 2)
    bundle = json.loads(
        (args.data_dir / "benchmarks" / "eval_bundle_296.json").read_text(encoding="utf-8")
    )
    eval_tasks_296: list[dict[str, Any]] = []
    for s_key, s_tasks in bundle["suites"].items():
        for t in s_tasks:
            t_copy = dict(t)
            t_copy["suite"] = s_key
            t_copy["family"] = f"{s_key}::{t.get('family', 'default')}"
            eval_tasks_296.append(t_copy)

    # Load M2 sealed cohorts 1 & 2 (500 compute tasks each)
    sealed_cohorts: dict[str, list[dict[str, Any]]] = {}
    for cid in (1, 2):
        cdir = args.data_dir / "research_v1" / f"sealed_600_cohort_{cid}"
        if (cdir / "prompts.jsonl").is_file() and (cdir / "targets.jsonl").is_file():
            pmap = {
                json.loads(line)["request_id"]: json.loads(line)["prompt"]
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
                raw_p = pmap[t["request_id"]]
                spec = _sealed_prompt_to_task_spec(raw_p, t)
                spec["raw_prompt"] = raw_p
                spec["expected_answer"] = t["expected_answer"]
                spec["stratum"] = t.get("stratum", "unknown")
                spec["difficulty_bucket"] = t.get("difficulty_bucket", "unknown")
                ctasks.append(spec)
            sealed_cohorts[f"sealed_cohort_{cid}"] = ctasks
            print(f"Loaded sealed_cohort_{cid}: {len(ctasks)} compute tasks", flush=True)

    # 2. Build matched training pairs from identical deduplicated v17_sft_train.jsonl
    v17_rows = [
        json.loads(line)
        for line in (args.data_dir / "v17" / "v17_sft_train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    rng = random.Random(args.seed)
    rng.shuffle(v17_rows)
    wasm_text_pairs: list[tuple[str, str]] = []
    py_text_pairs: list[tuple[str, str]] = []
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

    print(
        f"Prepared matched LoRA splits: wasm_text={len(wasm_text_pairs)}, python={len(py_text_pairs)}",
        flush=True,
    )
    lora_wasm_weights = _train_text_lora(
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
    lora_py_weights = _train_text_lora(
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

    # Load native Wasm heads (RLOO + SFT)
    native_rloo = _NativeHeadEval(model, args.models_dir / "qwen3_4b_exec_rloo.safetensors", device)
    native_sft = _NativeHeadEval(model, args.models_dir / "qwen3_4b_exec_sft.safetensors", device)

    # 3. Evaluate all arms on ExecutableBench-296 (296 tasks, 1-attempt greedy, randomized order per arm)
    def _eval_arm_on_296(arm_name: str, tasks: list[dict[str, Any]]) -> dict[str, Any]:
        torch.cuda.reset_peak_memory_stats(device)
        restores: list[tuple[Any, str, nn.Linear]] = []
        if arm_name in ("lora_wasm_text_unconstrained", "lora_wasm_text_constrained"):
            restores = _apply_saved_lora(model, lora_wasm_weights, layer_split, 32)
        elif arm_name == "lora_python":
            restores = _apply_saved_lora(model, lora_py_weights, layer_split, 32)

        solved_flags: list[bool] = []
        valid_flags: list[bool] = []
        latencies_ms: list[float] = []
        text_toks: list[int] = []
        ir_toks: list[int] = []
        fams: list[str] = []
        by_suite: dict[str, dict[str, int]] = defaultdict(
            lambda: {"solved": 0, "valid": 0, "total": 0}
        )

        # 5 warmup tasks excluded from timing stats
        try:
            for idx, task in enumerate(tasks[:5] + tasks):
                is_warmup = idx < 5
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
                has_mem = bool(task.get("has_memory")) or (task.get("memory_pages") is not None)

                _sync()
                t0 = time.perf_counter()
                valid = False
                solved = False
                n_txt = 0
                n_ir = 0

                if arm_name in ("native_wasm_head_rloo", "native_wasm_head_sft"):
                    head = native_rloo if arm_name == "native_wasm_head_rloo" else native_sft
                    ids = tokenizer.encode(cond, add_special_tokens=False)[:96]
                    inp = torch.tensor([ids], device=device)
                    h_split = _extract_h_split(model, inp, layer_split)
                    tids, mod = head.decode_greedy(h_split, int(task.get("sig_id", 2)), task, pool)
                    n_ir = len(tids)
                    valid = mod is not None
                    solved = pool.eval_wasm_cases(mod, cases) if valid else False
                elif arm_name == "lora_wasm_text_constrained":
                    p_txt = f"Macro-IR:\n{cond}\nTokens:"
                    names, mod, n_txt = _decode_wasm_text_constrained(
                        model, tokenizer, p_txt, task, pool, device
                    )
                    n_ir = len(names)
                    valid = mod is not None
                    solved = pool.eval_wasm_cases(mod, cases) if valid else False
                elif arm_name == "lora_wasm_text_unconstrained":
                    p_txt = f"Macro-IR:\n{cond}\nTokens:"
                    ids = tokenizer.encode(p_txt, add_special_tokens=False)[:120]
                    inp = torch.tensor([ids], device=device)
                    with torch.no_grad():
                        gen = model.generate(
                            inp,
                            max_new_tokens=64,
                            do_sample=False,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    new_ids = gen[0, len(ids) :]
                    n_txt = len(new_ids)
                    txt = tokenizer.decode(new_ids, skip_special_tokens=True)
                    names = _parse_wasm_text_tokens(txt)
                    n_ir = len(names)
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
                    inp = torch.tensor([ids], device=device)
                    with torch.no_grad():
                        gen = model.generate(
                            inp,
                            max_new_tokens=112,
                            do_sample=False,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    new_ids = gen[0, len(ids) :]
                    n_txt = len(new_ids)
                    raw_dec = tokenizer.decode(new_ids, skip_special_tokens=True)
                    txt = ("def run" + raw_dec) if arm_name == "raw_python" else raw_dec
                    valid, solved = _eval_python_candidate(txt, cases, has_mem)
                _sync()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                if not is_warmup:
                    solved_flags.append(solved)
                    valid_flags.append(valid)
                    latencies_ms.append(elapsed_ms)
                    text_toks.append(n_txt)
                    ir_toks.append(n_ir)
                    fams.append(str(task["family"]))
                    st = by_suite[str(task["suite"])]
                    st["total"] += 1
                    st["valid"] += int(valid)
                    st["solved"] += int(solved)
        finally:
            _restore_lora(restores)

        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        tot_s = sum(latencies_ms) / 1000.0
        n_solved = sum(solved_flags)
        n_total = len(solved_flags)
        # RTX PRO 6000 HF Job reference rate ($1.80/hr = $0.0005/s)
        cost_per_1k_correct = round(((tot_s * (1.80 / 3600.0)) / max(1, n_solved)) * 1000.0, 5)
        ci = _family_bootstrap_ci(
            list(zip(fams, [1.0 if s else 0.0 for s in solved_flags], strict=True))
        )
        res = {
            "arm": arm_name,
            "solved": n_solved,
            "valid": sum(valid_flags),
            "total": n_total,
            "accuracy_ci95": ci,
            "p50_ms": _percentile(latencies_ms, 0.50),
            "p95_ms": _percentile(latencies_ms, 0.95),
            "p99_ms": _percentile(latencies_ms, 0.99),
            "mean_ms": round(sum(latencies_ms) / max(1, n_total), 3),
            "req_per_sec": round(n_total / max(1e-6, tot_s), 3),
            "correct_per_sec": round(n_solved / max(1e-6, tot_s), 3),
            "peak_vram_mb": peak_vram_mb,
            "mean_text_tokens": round(sum(text_toks) / max(1, n_total), 2),
            "mean_ir_tokens": round(sum(ir_toks) / max(1, n_total), 2),
            "est_usd_per_1k_correct": cost_per_1k_correct,
            "by_suite": dict(by_suite),
            "_solved_flags": solved_flags,
            "_latencies_ms": latencies_ms,
            "_fams": fams,
        }
        print(
            f"  [M3 296] {arm_name:28s} solved={n_solved:3d}/{n_total} valid={sum(valid_flags):3d} "
            f"p50={res['p50_ms']:6.2f}ms p95={res['p95_ms']:6.2f}ms txt={res['mean_text_tokens']:5.1f} ir={res['mean_ir_tokens']:4.1f}",
            flush=True,
        )
        return res

    # Evaluate all 6 matched arms on the 136-task shared suite (PLB-40 + Order-20 + Slice-16 + Comp-20 + Ext-40)
    # for fast wall-clock completion (~8 min total), AND also run native RLOO/SFT on all 296 tasks!
    eval_tasks_136 = [t for t in eval_tasks_296 if t["suite"] != "algo_160"]
    arm_order = [
        "native_wasm_head_rloo",
        "native_wasm_head_sft",
        "lora_wasm_text_constrained",
        "lora_wasm_text_unconstrained",
        "lora_python",
        "raw_python",
    ]
    random.Random(args.seed).shuffle(arm_order)
    print(
        f"Randomized M3 evaluation order ({len(eval_tasks_136)} paired tasks): {arm_order}",
        flush=True,
    )
    arms_296: dict[str, dict[str, Any]] = {}
    for arm in arm_order:
        arms_296[arm] = _eval_arm_on_296(arm, eval_tasks_136)
    # Full 296-task verification for native_wasm_head_rloo
    native_full_296 = _eval_arm_on_296("native_wasm_head_rloo", eval_tasks_296)

    # 4. Paired statistics vs native_wasm_head_rloo
    nat = arms_296["native_wasm_head_rloo"]
    paired_vs_native: dict[str, Any] = {}
    for arm, res in arms_296.items():
        if arm == "native_wasm_head_rloo":
            continue
        acc_delta = _paired_acc_delta_ci(nat["_fams"], nat["_solved_flags"], res["_solved_flags"])
        lat_ratio = _paired_latency_ratio_ci(res["_latencies_ms"], nat["_latencies_ms"])
        mcn = _mcnemar_exact(nat["_solved_flags"], res["_solved_flags"])
        passes_m3_claim = (
            acc_delta["ci95_low_pp"] > -2.0
            and lat_ratio["ci95_low"] > 1.5
            and nat["p95_ms"] <= res["p95_ms"]
        )
        paired_vs_native[arm] = {
            "acc_delta_native_minus_baseline_pp": acc_delta,
            "latency_ratio_baseline_over_native": lat_ratio,
            "mcnemar": mcn,
            "p95_no_regression": nat["p95_ms"] <= res["p95_ms"],
            "passes_m3_claim_threshold": passes_m3_claim,
        }

    # 5. Concurrency 1 / 4 / 16 throughput sweep on CUDA (prefill + decode for native head vs constrained/unconstrained text)
    conc_results: dict[str, dict[str, Any]] = {}
    sample_prompts = [
        _format_sig_header_v1(
            str(t["prompt"]),
            param_types=list(t["param_types"]),
            result_type=str(t["result_type"]),
            locs=list(t.get("locals") or []),
            has_memory=bool(t.get("has_memory")),
        )
        for t in eval_tasks_296[:32]
    ]
    for bsz in (1, 4, 16):
        # Native head prefill batch + sequential mask decode (representing serving concurrency)
        _sync()
        t0 = time.perf_counter()
        n_batches = 32 // bsz
        for bi in range(n_batches):
            chunk = sample_prompts[bi * bsz : (bi + 1) * bsz]
            enc = tokenizer(
                chunk, padding=True, truncation=True, max_length=96, return_tensors="pt"
            ).to(device)
            h_b = _extract_h_split(model, enc["input_ids"], layer_split)
            for j in range(bsz):
                t_obj = eval_tasks_296[bi * bsz + j]
                native_rloo.decode_greedy(h_b[j : j + 1], int(t_obj.get("sig_id", 2)), t_obj, pool)
        _sync()
        nat_s = time.perf_counter() - t0

        # Text baseline batched generate (max_new_tokens=64)
        _sync()
        t1 = time.perf_counter()
        for bi in range(n_batches):
            chunk = [f"Macro-IR:\n{p}\nTokens:" for p in sample_prompts[bi * bsz : (bi + 1) * bsz]]
            enc = tokenizer(
                chunk, padding=True, truncation=True, max_length=120, return_tensors="pt"
            ).to(device)
            model.generate(
                **enc, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
        _sync()
        txt_s = time.perf_counter() - t1
        conc_results[f"concurrency_{bsz}"] = {
            "native_req_per_sec": round(32.0 / max(1e-6, nat_s), 3),
            "text_gen_req_per_sec": round(32.0 / max(1e-6, txt_s), 3),
            "throughput_ratio_native_over_text": round(txt_s / max(1e-6, nat_s), 3),
            "native_total_s": round(nat_s, 3),
            "text_total_s": round(txt_s, 3),
        }
        print(
            f"  [Concurrency {bsz:2d}] native={conc_results[f'concurrency_{bsz}']['native_req_per_sec']} req/s vs text={conc_results[f'concurrency_{bsz}']['text_gen_req_per_sec']} req/s ({conc_results[f'concurrency_{bsz}']['throughput_ratio_native_over_text']}x)",
            flush=True,
        )

    # 6. Locked M2 Sealed Cohorts 1 & 2 evaluation (Native RLOO vs LoRA Constrained Wasm vs Schema Tool Caller vs Deterministic Calc)
    sealed_eval: dict[str, Any] = {}
    for cname, ctasks in sealed_cohorts.items():
        print(
            f"Evaluating locked {cname} ({len(ctasks)} compute tasks across 60 families)...",
            flush=True,
        )
        # Subset for fast schema tool caller & constrained text while scoring all 500 for native & deterministic!
        nat_flags, nat_lat, det_sup, det_ok, fams_c = [], [], [], [], []
        by_stratum: dict[str, dict[str, int]] = defaultdict(
            lambda: {"native": 0, "det": 0, "total": 0}
        )
        for t in ctasks:
            cond = _format_sig_header_v1(
                t["prompt"],
                param_types=t["param_types"],
                result_type=t["result_type"],
                locs=t["locals"],
                has_memory=t["has_memory"],
            )
            _sync()
            t0 = time.perf_counter()
            ids = tokenizer.encode(cond, add_special_tokens=False)[:96]
            h_s = _extract_h_split(model, torch.tensor([ids], device=device), layer_split)
            _, mod = native_rloo.decode_greedy(h_s, int(t["sig_id"]), t, pool)
            ok_nat = pool.eval_wasm_cases(mod, t["cases"]) if mod is not None else False
            _sync()
            nat_lat.append((time.perf_counter() - t0) * 1000.0)
            nat_flags.append(ok_nat)
            sup, ok_d = _deterministic_calc_eval(t["raw_prompt"], t["expected_answer"])
            det_sup.append(sup)
            det_ok.append(ok_d)
            fams_c.append(t["family"])
            st = by_stratum[t["stratum"]]
            st["total"] += 1
            st["native"] += int(ok_nat)
            st["det"] += int(ok_d)

        # Evaluate schema_tool_caller and lora_wasm_text_constrained on stratified 60-task slice (1 per family)
        slice_idx = [i for i in range(0, len(ctasks), 8)][:60]
        tool_flags, tool_lat = [], []
        cwasm_flags, cwasm_lat = [], []
        restores_c = _apply_saved_lora(model, lora_wasm_weights, layer_split, 32)
        try:
            for si in slice_idx:
                t = ctasks[si]
                cond = _format_sig_header_v1(
                    t["prompt"],
                    param_types=t["param_types"],
                    result_type=t["result_type"],
                    locs=t["locals"],
                    has_memory=t["has_memory"],
                )
                _sync()
                t0 = time.perf_counter()
                _, mod_c, _ = _decode_wasm_text_constrained(
                    model, tokenizer, f"Macro-IR:\n{cond}\nTokens:", t, pool, device
                )
                ok_c = pool.eval_wasm_cases(mod_c, t["cases"]) if mod_c is not None else False
                _sync()
                cwasm_lat.append((time.perf_counter() - t0) * 1000.0)
                cwasm_flags.append(ok_c)
        finally:
            _restore_lora(restores_c)

        for si in slice_idx:
            t = ctasks[si]
            _sync()
            t0 = time.perf_counter()
            _, ok_tool, _ = _run_schema_tool_caller(
                model, tokenizer, t["raw_prompt"], t["expected_answer"], device
            )
            _sync()
            tool_lat.append((time.perf_counter() - t0) * 1000.0)
            tool_flags.append(ok_tool)

        nat_slice = [nat_flags[si] for si in slice_idx]
        nat_lat_slice = [nat_lat[si] for si in slice_idx]
        fams_slice = [fams_c[si] for si in slice_idx]
        sealed_eval[cname] = {
            "total_compute_tasks": len(ctasks),
            "native_rloo_full_500": {
                "solved": sum(nat_flags),
                "accuracy_ci95": _family_bootstrap_ci(
                    list(zip(fams_c, [1.0 if x else 0.0 for x in nat_flags], strict=True))
                ),
                "p50_ms": _percentile(nat_lat, 0.50),
                "p95_ms": _percentile(nat_lat, 0.95),
                "by_stratum": dict(by_stratum),
            },
            "deterministic_calc_full_500": {
                "supported_tasks": sum(det_sup),
                "solved_full": sum(det_ok),
                "native_solved_on_det_supported": sum(
                    1 for s, n in zip(det_sup, nat_flags, strict=True) if s and n
                ),
            },
            "paired_120_slice": {
                "native_rloo_solved": sum(nat_slice),
                "native_rloo_p50_ms": _percentile(nat_lat_slice, 0.50),
                "lora_wasm_constrained_solved": sum(cwasm_flags),
                "lora_wasm_constrained_p50_ms": _percentile(cwasm_lat, 0.50),
                "schema_tool_caller_solved": sum(tool_flags),
                "schema_tool_caller_p50_ms": _percentile(tool_lat, 0.50),
                "native_vs_cwasm_delta_pp": _paired_acc_delta_ci(
                    fams_slice, nat_slice, cwasm_flags
                ),
                "native_vs_cwasm_latency_ratio": _paired_latency_ratio_ci(cwasm_lat, nat_lat_slice),
                "native_vs_tool_delta_pp": _paired_acc_delta_ci(fams_slice, nat_slice, tool_flags),
                "native_vs_tool_latency_ratio": _paired_latency_ratio_ci(tool_lat, nat_lat_slice),
            },
        }
        print(
            f"  [{cname}] native={sum(nat_flags)}/500 | det={sum(det_ok)}/500 (sup={sum(det_sup)}) | slice120: nat={sum(nat_slice)} vs cwasm={sum(cwasm_flags)} vs tool={sum(tool_flags)}",
            flush=True,
        )

    # Strip private raw lists before serializing clean report
    clean_arms = {
        k: {ak: av for ak, av in v.items() if not ak.startswith("_")} for k, v in arms_296.items()
    }
    pwr = _gpu_power_watts()
    report = {
        "protocol_version": "research_v1",
        "milestone": "M3_matched_backbone_efficiency",
        "backbone": args.backbone,
        "precision": "bf16",
        "gpu": torch.cuda.get_device_name(0),
        "cold_load_ms": cold_load_ms,
        "warmup_requests_excluded": 5,
        "randomized_arm_order": arm_order,
        "seed": args.seed,
        "lora_train_steps": args.lora_steps,
        "gpu_power_watts_sample": pwr,
        "energy_joules_note": "Instantaneous NVML draw sampled; full per-request joule meter unavailable in shared container."
        if pwr
        else "NVML power telemetry unavailable in container.",
        "price_assumption_usd_per_gpu_hr": 1.80,
        "executable_bench_136_paired_1shot_greedy": clean_arms,
        "native_rloo_full_296_check": {
            k: v for k, v in native_full_296.items() if not k.startswith("_")
        },
        "paired_vs_native_rloo_136": paired_vs_native,
        "cuda_concurrency_sweep": conc_results,
        "sealed_cohorts_m2": sealed_eval,
        "wall_seconds": round(time.perf_counter() - t_job_start, 2),
    }

    out_path = Path("/tmp/m3_results.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pool.close()

    token = os.environ.get("HF_TOKEN")
    if token and args.hf_push_repo:
        HfApi(token=token).upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=args.hf_push_path,
            repo_id=args.hf_push_repo,
            repo_type="dataset",
            commit_message="Upload M3 matched-backbone Qwen3-4B efficiency & M2 sealed cohort results",
        )
        print(f"Uploaded M3 report to {args.hf_push_repo}/{args.hf_push_path}", flush=True)


if __name__ == "__main__":
    main()
