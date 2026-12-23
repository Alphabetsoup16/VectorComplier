"""PyTorch execution head, constrained decoding and evaluation utilities."""

from __future__ import annotations

import json
import math
import os
import queue
import re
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

TYPED_NAME_TO_ID = {n: i for i, n in enumerate(TYPED_VOCAB_NAMES)}

TYPED_VOCAB_NAMES_V4 = TYPED_VOCAB_NAMES

TYPED_VOCAB_V5_EXTRA: tuple[str, ...] = tuple(
    [f"i32_lit_{i}" for i in range(8)] + [f"i64_lit_{i}" for i in range(4)]
)

TYPED_VOCAB_NAMES_V5: tuple[str, ...] = TYPED_VOCAB_NAMES_V4 + TYPED_VOCAB_V5_EXTRA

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
